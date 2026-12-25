import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import mlx_lm_ssd
from .causal_conv1d import causal_conv1d_fn, mlx_causal_conv1d
from .experiments import diagnostic_inputs, environment, write_new
from .metal import mamba_chunk_scan_combined, selective_state_update, ssd_forward
from .mlx_ops import mlx_chunk_scan_combined, mlx_selective_state_update, mlx_ssd_forward
from .reference import chunked_ssd
from .selective_scan import mlx_selective_scan, selective_scan_fn
from .workloads import model_config


def measure(call, repeats):
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    return (time.perf_counter() - start) * 1000 / repeats


def measure_block(call, repeats, minimum_ms):
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    elapsed = (time.perf_counter() - start) * 1000
    while elapsed < minimum_ms:
        call()
        repeats += 1
        elapsed = (time.perf_counter() - start) * 1000
    return elapsed / repeats, repeats, elapsed


def run_session(args):
    import mlx.core as mx

    cfg = model_config(args.model)
    inp = diagnostic_inputs(args.batch, args.length, cfg["nheads"], 64, 128, 1, args.seed)
    gpu = {k: v.to("mps").requires_grad_(args.mode == "forward_backward") for k, v in inp.items()}
    mlx = [mx.array(v.numpy()) for v in inp.values()]
    gen = torch.Generator().manual_seed(args.seed + 1)
    dy = torch.randn(inp["x"].shape, generator=gen) * 0.1
    ds = torch.randn(inp["initial_states"].shape, generator=gen) * 0.1
    cot_mps = [dy.to("mps"), ds.to("mps")]
    cot_mlx = [mx.array(dy.numpy()), mx.array(ds.numpy())]
    mx.eval(*mlx, *cot_mlx)
    torch.mps.synchronize()
    mx.synchronize()

    def baseline():
        fn = lambda *v: list(mlx_lm_ssd(*v, chunk_size=256))
        if args.mode == "forward_backward":
            y, grads = mx.vjp(fn, mlx, cot_mlx)
            mx.eval(*y, *grads)
            result = tuple(y) + tuple(grads)
        else:
            result = tuple(fn(*mlx))
            mx.eval(*result)
        mx.synchronize()
        return result

    def mlx_metal():
        fn = lambda *v: list(
            mlx_ssd_forward(
                v[0],
                v[1],
                v[2],
                v[3],
                v[4],
                D=v[5],
                z=v[6],
                dt_bias=v[7],
                initial_states=v[8],
                dt_softplus=True,
                chunk_size=args.matrix_chunk_size,
            )
        )
        if args.mode == "forward_backward":
            y, grads = mx.vjp(fn, mlx, cot_mlx)
            mx.eval(*y, *grads)
            result = tuple(y) + tuple(grads)
        else:
            result = tuple(fn(*mlx))
            mx.eval(*result)
        mx.synchronize()
        return result

    def mps(algorithm, reduction):
        with torch.set_grad_enabled(args.mode == "forward_backward"):
            y, s = ssd_forward(
                **gpu,
                dt_softplus=True,
                algorithm=algorithm,
                reduction=reduction,
                checkpoint_stride=args.matrix_chunk_size if algorithm == "matrix" else 32,
            )
            if args.mode == "forward_backward":
                grads = torch.autograd.grad((y, s), tuple(gpu.values()), tuple(cot_mps))
            else:
                grads = ()
        torch.mps.synchronize()
        return (y, s, *grads)

    calls = {
        "mlx_lm_graph": baseline,
        "mlx_metal_matrix": mlx_metal,
        "metal_recurrent_atomic": lambda: mps("recurrent", "atomic"),
        "metal_matrix_deterministic": lambda: mps("matrix", "deterministic"),
        "metal_matrix_deterministic_serial": lambda: mps("matrix", "deterministic_serial"),
        "metal_matrix_deterministic_chunks": lambda: mps("matrix", "deterministic_chunks"),
        "metal_matrix_deterministic_bc": lambda: mps("matrix", "deterministic_matrix_bc"),
        "metal_matrix_deterministic_full": lambda: mps("matrix", "deterministic_matrix"),
        "metal_matrix_row_prefix_native": lambda: mps("matrix", "deterministic_row_prefix_native"),
    }
    cpu = {k: v.double().requires_grad_(args.mode == "forward_backward") for k, v in inp.items()}
    cy, cs = chunked_ssd(**cpu, dt_softplus=True, chunk_size=64)
    if args.mode == "forward_backward":
        cg = torch.autograd.grad((cy, cs), tuple(cpu.values()), (dy.double(), ds.double()))
    else:
        cg = ()
    expected = [v.detach().numpy() for v in (cy, cs, *cg)]
    correctness = {}
    for name, call in calls.items():
        actual = call()
        errors = []
        for value, ref in zip(actual, expected):
            value = (
                value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.array(value)
            )
            np.testing.assert_allclose(value, ref, rtol=3e-4, atol=3e-4, err_msg=name)
            errors.append(float(np.max(np.abs(value - ref))))
        correctness[name] = {
            "max_abs_per_tensor": errors,
            "rtol": 3e-4,
            "atol": 3e-4,
            "scope": "diagnostic_for_this_benchmark_shape_only",
        }
    del cpu, cy, cs, cg, expected, actual
    warmup = {}
    for name, call in calls.items():
        times = []
        stable = False
        for _ in range(args.warmup_max):
            times.append(measure(call, 1))
            if len(times) >= args.warmup_min:
                last = np.asarray(times[-args.warmup_min :])
                stable = float(last.std() / last.mean()) <= args.warmup_cv
                if stable:
                    break
        warmup[name] = {"samples_ms": times, "stable": stable}
    reps = {
        name: max(1, math.ceil(args.min_block_ms / np.median(r["samples_ms"][-args.warmup_min :])))
        for name, r in warmup.items()
    }
    rng = np.random.default_rng(args.seed + args.session_index)
    blocks = []
    for i in range(args.blocks):
        order = rng.permutation(list(calls)).tolist()
        measured = {
            name: measure_block(calls[name], reps[name], args.min_block_ms) for name in order
        }
        blocks.append(
            {
                "block": i,
                "order": order,
                "milliseconds": {name: values[0] for name, values in measured.items()},
                "repetitions": {name: values[1] for name, values in measured.items()},
                "block_wall_ms": {name: values[2] for name, values in measured.items()},
            }
        )
    source = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.rglob("*")
        if p.suffix in {".py", ".metal"} and p.is_file() and not p.name.startswith("._")
    }
    report = {
        "schema_version": 2,
        "session": args.session_index,
        "config": cfg,
        "batch": args.batch,
        "length": args.length,
        "mode": args.mode,
        "matrix_chunk_size": args.matrix_chunk_size,
        "seed": args.seed,
        "environment": environment(),
        "warmup": warmup,
        "correctness": correctness,
        "initial_repetitions_per_block": reps,
        "minimum_block_ms": args.min_block_ms,
        "blocks": blocks,
        "source_sha256": source,
        "input_sha256": {
            k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in inp.items()
        },
        "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
        "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        "mlx_peak_memory_bytes": mx.get_peak_memory(),
        "timing_boundary": "resident_inputs_synchronized_operator_wall_with_output_allocations",
        "deterministic_strategies": {
            "metal_matrix_deterministic": "parallel_heads_fixed_order_reduction",
            "metal_matrix_deterministic_serial": "serial_heads_compensated_reduction",
            "metal_matrix_deterministic_chunks": "parallel_heads_and_chunks_fixed_order_reduction",
            "metal_matrix_deterministic_bc": "matrix_bc_and_chunk_parallel_channel_replay",
            "metal_matrix_deterministic_full": "matrix_bc_group_dcb_and_direct_decay_adjoint",
            "metal_matrix_row_prefix_native": "matrix_bc_group_dcb_and_row_prefix_decay_adjoint",
            "mlx_metal_matrix": "mlx_metal_simdgroup_matrix_bc_group_dcb_and_row_prefix",
            "parallel_head_partial_bytes": 2 * args.batch * args.length * cfg["nheads"] * 128 * 4,
        },
        "limitations": [
            "One layer, not full model or optimizer.",
            "MPS snapshot is not peak live memory.",
            "MLX graph adapter includes A-to-A_log conversion.",
            "Only FP32 in this comparison.",
        ],
    }
    write_new(args.output, report)
    print(
        json.dumps(
            {
                "session": args.session_index,
                "output": args.output,
                "repeats": reps,
                "stable": {k: v["stable"] for k, v in warmup.items()},
            }
        ),
        flush=True,
    )


def _median_mps(fn, *, warmup=5, blocks=5, minimum_ms=100.0):
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.mps.synchronize()
    est = max((time.perf_counter() - t0) * 1000.0, 0.05)
    reps = max(1, math.ceil(minimum_ms / est))
    samples = []
    for _ in range(blocks):
        torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.mps.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0 / reps)
    return float(np.median(samples))


def _median_mlx(fn, *, warmup=5, blocks=5, minimum_ms=100.0):
    import mlx.core as mx

    def step():
        out = fn()
        if isinstance(out, (tuple, list)):
            mx.eval(*out)
        else:
            mx.eval(out)

    for _ in range(warmup):
        step()
    mx.synchronize()
    t0 = time.perf_counter()
    step()
    mx.synchronize()
    est = max((time.perf_counter() - t0) * 1000.0, 0.05)
    reps = max(1, math.ceil(minimum_ms / est))
    samples = []
    for _ in range(blocks):
        mx.synchronize()
        start = time.perf_counter()
        for _ in range(reps):
            step()
        mx.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0 / reps)
    return float(np.median(samples))


def _vjp_flat(fn, primals, cotangents):
    import mlx.core as mx

    y, grads = mx.vjp(fn, primals, cotangents)
    return (y, *grads)


def _measure_decode_batch(b_dec, *, nl, h, p_dim, g, n, opts):
    import mlx.core as mx

    states = [
        torch.randn(b_dec, h, p_dim, n, device="mps", dtype=torch.bfloat16) for _ in range(nl)
    ]
    xs = [torch.randn(b_dec, h, p_dim, device="mps", dtype=torch.bfloat16) for _ in range(nl)]
    dts = [torch.randn(b_dec, h, device="mps", dtype=torch.bfloat16) for _ in range(nl)]
    as_l = [-torch.exp(torch.randn(h, device="mps", dtype=torch.float32)) for _ in range(nl)]
    bs_l = [torch.randn(b_dec, g, n, device="mps", dtype=torch.bfloat16) for _ in range(nl)]
    cs_l = [torch.randn(b_dec, g, n, device="mps", dtype=torch.bfloat16) for _ in range(nl)]
    ds_l = [torch.randn(h, device="mps", dtype=torch.float32) for _ in range(nl)]
    zs_l = [torch.randn(b_dec, h, p_dim, device="mps", dtype=torch.bfloat16) for _ in range(nl)]
    dbs_l = [torch.randn(h, device="mps", dtype=torch.float32) for _ in range(nl)]

    def unfused_mps():
        outs = []
        for idx in range(nl):
            dv = F.softplus(dts[idx].float() + dbs_l[idx])
            da = torch.exp(dv.unsqueeze(-1).unsqueeze(-1) * as_l[idx].view(1, h, 1, 1))
            dbx = (dv.unsqueeze(-1) * xs[idx].float()).unsqueeze(-1) * bs_l[
                idx
            ].float().unsqueeze(2)
            ns = states[idx].float() * da + dbx
            states[idx].copy_(ns.to(torch.bfloat16))
            yv = (ns * cs_l[idx].float().unsqueeze(2)).sum(-1) + xs[idx].float() * ds_l[idx].view(
                1, h, 1
            )
            outs.append((yv * F.silu(zs_l[idx].float())).to(torch.bfloat16))
        return outs

    def fused_mps():
        return [
            selective_state_update(
                states[idx],
                xs[idx],
                dts[idx],
                as_l[idx],
                bs_l[idx],
                cs_l[idx],
                D=ds_l[idx],
                z=zs_l[idx],
                dt_bias=dbs_l[idx],
                dt_softplus=True,
            )
            for idx in range(nl)
        ]

    def token_step_mps(call):
        for _ in range(5):
            call()
        torch.mps.synchronize()
        samples = []
        for _ in range(max(opts["blocks"], 7)):
            torch.mps.synchronize()
            start = time.perf_counter()
            call()
            torch.mps.synchronize()
            samples.append((time.perf_counter() - start) * 1e6 / nl)
        return float(np.median(samples))

    def token_step_mlx(call):
        for _ in range(5):
            mx.eval(*call())
        mx.synchronize()
        samples = []
        for _ in range(max(opts["blocks"], 7)):
            mx.synchronize()
            start = time.perf_counter()
            mx.eval(*call())
            mx.synchronize()
            samples.append((time.perf_counter() - start) * 1e6 / nl)
        return float(np.median(samples))

    unfused_us = token_step_mps(unfused_mps)
    mps_us = token_step_mps(fused_mps)

    m_states = [mx.random.normal((b_dec, h, p_dim, n)).astype(mx.bfloat16) for _ in range(nl)]
    m_xs = [mx.random.normal((b_dec, h, p_dim)).astype(mx.bfloat16) for _ in range(nl)]
    m_dts = [mx.random.normal((b_dec, h)).astype(mx.bfloat16) for _ in range(nl)]
    m_as = [-mx.exp(mx.random.normal((h,))) for _ in range(nl)]
    m_bs = [mx.random.normal((b_dec, g, n)).astype(mx.bfloat16) for _ in range(nl)]
    m_cs = [mx.random.normal((b_dec, g, n)).astype(mx.bfloat16) for _ in range(nl)]
    m_ds = [mx.random.normal((h,)) for _ in range(nl)]
    m_zs = [mx.random.normal((b_dec, h, p_dim)).astype(mx.bfloat16) for _ in range(nl)]
    m_dbs = [mx.random.normal((h,)) for _ in range(nl)]
    mx.eval(*m_states, *m_xs, *m_dts, *m_as, *m_bs, *m_cs, *m_ds, *m_zs, *m_dbs)

    def fused_mlx():
        res = []
        for idx in range(nl):
            yv, ns = mlx_selective_state_update(
                m_states[idx],
                m_xs[idx],
                m_dts[idx],
                m_as[idx],
                m_bs[idx],
                m_cs[idx],
                D=m_ds[idx],
                z=m_zs[idx],
                dt_bias=m_dbs[idx],
                dt_softplus=True,
            )
            res.extend((yv, ns))
        return res

    mlx_us = token_step_mlx(fused_mlx)
    return {
        "shape": {"B": b_dec, "T": 1, "H": h, "P": p_dim, "G": g, "N": n, "layers": nl},
        "us_per_layer": {
            "baseline_unfused_mps": unfused_us,
            "mps_selective_state_update": mps_us,
            "mlx_selective_state_update": mlx_us,
        },
    }


def _run_bf16_operator_case(case, *, blocks, min_block_ms, seed):
    import mlx.core as mx
    from mlx import nn

    torch.manual_seed(seed)
    mx.random.seed(seed)
    opts = {"blocks": blocks, "minimum_ms": min_block_ms}

    if case == "mamba2":
        bs, t_len, h, p_dim, g, n = 2, 2048, 64, 64, 1, 128
        x = torch.randn(bs, t_len, h, p_dim, device="mps", dtype=torch.bfloat16)
        dt = torch.randn(bs, t_len, h, device="mps", dtype=torch.bfloat16)
        a = -torch.exp(torch.randn(h, device="mps", dtype=torch.float32))
        b_mat = torch.randn(bs, t_len, g, n, device="mps", dtype=torch.bfloat16)
        c_mat = torch.randn(bs, t_len, g, n, device="mps", dtype=torch.bfloat16)
        d_skip = torch.randn(h, device="mps", dtype=torch.float32)
        z = torch.randn(bs, t_len, h, p_dim, device="mps", dtype=torch.bfloat16)
        dt_bias = torch.randn(h, device="mps", dtype=torch.float32)
        dy = torch.randn_like(x)

        xm = mx.random.normal((bs, t_len, h, p_dim)).astype(mx.bfloat16)
        dtm = mx.random.normal((bs, t_len, h)).astype(mx.bfloat16)
        am = -mx.exp(mx.random.normal((h,)))
        bm = mx.random.normal((bs, t_len, g, n)).astype(mx.bfloat16)
        cm = mx.random.normal((bs, t_len, g, n)).astype(mx.bfloat16)
        dm = mx.random.normal((h,))
        zm = mx.random.normal((bs, t_len, h, p_dim)).astype(mx.bfloat16)
        dbm = mx.random.normal((h,))
        dym = mx.random.normal((bs, t_len, h, p_dim)).astype(mx.bfloat16)
        mx.eval(xm, dtm, am, bm, cm, dm, zm, dbm, dym)

        mps_fwd = _median_mps(
            lambda: mamba_chunk_scan_combined(
                x,
                dt,
                a,
                b_mat,
                c_mat,
                chunk_size=64,
                D=d_skip,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=True,
            ),
            **opts,
        )
        xg, dtg, ag, bg, cg, dg, zg, dbg = [
            v.detach().clone().requires_grad_(True)
            for v in (x, dt, a, b_mat, c_mat, d_skip, z, dt_bias)
        ]

        def mps_fb_call():
            y = mamba_chunk_scan_combined(
                xg, dtg, ag, bg, cg, chunk_size=64, D=dg, z=zg, dt_bias=dbg, dt_softplus=True
            )
            return torch.autograd.grad(y, (xg, dtg, ag, bg, cg, dg, zg, dbg), dy)

        mps_fb = _median_mps(mps_fb_call, **opts)
        mlx_fwd = _median_mlx(
            lambda: mlx_chunk_scan_combined(
                xm, dtm, am, bm, cm, chunk_size=64, D=dm, z=zm, dt_bias=dbm, dt_softplus=True
            ),
            **opts,
        )

        def mlx_loss_fn(*vals):
            return mlx_chunk_scan_combined(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                chunk_size=64,
                D=vals[5],
                z=vals[6],
                dt_bias=vals[7],
                dt_softplus=True,
            )

        primals_m2 = [xm, dtm, am, bm, cm, dm, zm, dbm]
        mlx_fb = _median_mlx(lambda: _vjp_flat(mlx_loss_fn, primals_m2, [dym]), **opts)
        base_fwd = _median_mlx(
            lambda: mlx_lm_ssd(xm, dtm, am, bm, cm, dm, zm, dbm, None, chunk_size=256)[0],
            **opts,
        )

        def base_fn(*vals):
            return mlx_lm_ssd(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                vals[5],
                vals[6],
                vals[7],
                None,
                chunk_size=256,
            )[0]

        base_fb = _median_mlx(lambda: _vjp_flat(base_fn, primals_m2, [dym]), **opts)
        return {
            "shape": {"B": bs, "T": t_len, "H": h, "P": p_dim, "G": g, "N": n},
            "forward_ms": {
                "baseline_mlx_lm_step256": base_fwd,
                "mps_chunk_size_64": mps_fwd,
                "mlx_chunk_size_64": mlx_fwd,
            },
            "forward_backward_ms": {
                "baseline_mlx_lm_step256": base_fb,
                "mps_chunk_size_64": mps_fb,
                "mlx_chunk_size_64": mlx_fb,
            },
        }

    if case == "mamba1":
        bs, d_dim, seqlen, n = 2, 2048, 2048, 16
        u = torch.randn(bs, d_dim, seqlen, device="mps", dtype=torch.bfloat16)
        delta = torch.randn(bs, d_dim, seqlen, device="mps", dtype=torch.bfloat16)
        a = -torch.exp(torch.randn(d_dim, n, device="mps", dtype=torch.float32))
        b_mat = torch.randn(bs, n, seqlen, device="mps", dtype=torch.bfloat16)
        c_mat = torch.randn(bs, n, seqlen, device="mps", dtype=torch.bfloat16)
        d_skip = torch.randn(d_dim, device="mps", dtype=torch.float32)
        z = torch.randn(bs, d_dim, seqlen, device="mps", dtype=torch.bfloat16)
        dbias = torch.randn(d_dim, device="mps", dtype=torch.float32)
        dout = torch.randn_like(u)

        mps_fwd = _median_mps(
            lambda: selective_scan_fn(
                u, delta, a, b_mat, c_mat, D=d_skip, z=z, delta_bias=dbias, delta_softplus=True
            ),
            **opts,
        )
        ug, dg, ag, bg, cg, dsg, zg, dbg = [
            v.detach().clone().requires_grad_(True)
            for v in (u, delta, a, b_mat, c_mat, d_skip, z, dbias)
        ]

        def m1_mps_fb():
            y = selective_scan_fn(
                ug, dg, ag, bg, cg, D=dsg, z=zg, delta_bias=dbg, delta_softplus=True
            )
            return torch.autograd.grad(y, (ug, dg, ag, bg, cg, dsg, zg, dbg), dout)

        mps_fb = _median_mps(m1_mps_fb, **opts)

        um = mx.random.normal((bs, d_dim, seqlen)).astype(mx.bfloat16)
        dm = mx.random.normal((bs, d_dim, seqlen)).astype(mx.bfloat16)
        am = -mx.exp(mx.random.normal((d_dim, n)))
        bm = mx.random.normal((bs, n, seqlen)).astype(mx.bfloat16)
        cm = mx.random.normal((bs, n, seqlen)).astype(mx.bfloat16)
        dsm = mx.random.normal((d_dim,))
        zm = mx.random.normal((bs, d_dim, seqlen)).astype(mx.bfloat16)
        dbm = mx.random.normal((d_dim,))
        dout_m = mx.random.normal((bs, d_dim, seqlen)).astype(mx.bfloat16)
        mx.eval(um, dm, am, bm, cm, dsm, zm, dbm, dout_m)

        mlx_fwd = _median_mlx(
            lambda: mlx_selective_scan(
                um, dm, am, bm, cm, D=dsm, z=zm, delta_bias=dbm, delta_softplus=True
            ),
            **opts,
        )

        def m1_mlx_fn(*vals):
            return mlx_selective_scan(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                D=vals[5],
                z=vals[6],
                delta_bias=vals[7],
                delta_softplus=True,
            )

        primals_m1 = [um, dm, am, bm, cm, dsm, zm, dbm]
        mlx_fb = _median_mlx(lambda: _vjp_flat(m1_mlx_fn, primals_m1, [dout_m]), **opts)

        def pure_mlx_hs(u_i, d_i, a_i, b_i, c_i, ds_i, z_i, db_i):
            dt_v = nn.softplus(d_i.astype(mx.float32) + db_i[None, :, None])
            log_a = dt_v[:, :, None, :] * a_i[None, :, :, None]
            b_val = (dt_v * u_i.astype(mx.float32))[:, :, None, :] * b_i[:, None, :, :].astype(
                mx.float32
            )
            for s_idx in range(math.ceil(math.log2(seqlen))):
                off = 1 << s_idx
                la_r, la_l = log_a[:, :, :, off:], log_a[:, :, :, :-off]
                b_r, b_l = b_val[:, :, :, off:], b_val[:, :, :, :-off]
                log_a = mx.concatenate([log_a[:, :, :, :off], la_r + la_l], axis=-1)
                b_val = mx.concatenate([b_val[:, :, :, :off], mx.exp(la_r) * b_l + b_r], axis=-1)
            y_v = (
                mx.sum(b_val * c_i[:, None, :, :].astype(mx.float32), axis=2)
                + u_i.astype(mx.float32) * ds_i[None, :, None]
            )
            zf = z_i.astype(mx.float32)
            return (y_v * zf * mx.sigmoid(zf)).astype(u_i.dtype)

        base_fwd = _median_mlx(
            lambda: pure_mlx_hs(um, dm, am, bm, cm, dsm, zm, dbm),
            warmup=2,
            blocks=max(2, min(blocks, 3)),
            minimum_ms=min_block_ms,
        )
        base_fb = _median_mlx(
            lambda: _vjp_flat(pure_mlx_hs, primals_m1, [dout_m]),
            warmup=1,
            blocks=max(1, min(blocks, 2)),
            minimum_ms=min_block_ms,
        )
        return {
            "shape": {"B": bs, "D": d_dim, "L": seqlen, "N": n},
            "forward_ms": {
                "baseline_pure_mlx_parallel_scan": base_fwd,
                "mps_selective_scan_fn": mps_fwd,
                "mlx_selective_scan": mlx_fwd,
            },
            "forward_backward_ms": {
                "baseline_pure_mlx_parallel_scan": base_fb,
                "mps_selective_scan_fn": mps_fb,
                "mlx_selective_scan": mlx_fb,
            },
        }

    if case == "conv1d":
        bs, d_dim, seqlen, width = 2, 4096, 2048, 4
        x_cl = torch.randn(bs, seqlen, d_dim, device="mps", dtype=torch.bfloat16)
        x_view = x_cl.transpose(1, 2)
        x_contig = x_view.contiguous()
        cw = torch.randn(d_dim, width, device="mps", dtype=torch.bfloat16)
        cw_3d = cw.unsqueeze(1).contiguous()
        cb = torch.randn(d_dim, device="mps", dtype=torch.bfloat16)
        dout = torch.randn_like(x_contig)

        base_view_fwd = _median_mps(
            lambda: F.silu(F.conv1d(F.pad(x_view, (width - 1, 0)), cw_3d, cb, groups=d_dim)),
            **opts,
        )
        base_contig_fwd = _median_mps(
            lambda: F.silu(F.conv1d(F.pad(x_contig, (width - 1, 0)), cw_3d, cb, groups=d_dim)),
            **opts,
        )
        mps_view_fwd = _median_mps(
            lambda: causal_conv1d_fn(x_view, cw, bias=cb, activation="silu"), **opts
        )
        mps_contig_fwd = _median_mps(
            lambda: causal_conv1d_fn(x_contig, cw, bias=cb, activation="silu"), **opts
        )

        x_cl_g = x_cl.detach().clone().requires_grad_(True)
        x_cg = x_contig.detach().clone().requires_grad_(True)
        cw_3dg = cw_3d.detach().clone().requires_grad_(True)
        cwg = cw.detach().clone().requires_grad_(True)
        cbg = cb.detach().clone().requires_grad_(True)

        base_view_fb = _median_mps(
            lambda: torch.autograd.grad(
                F.silu(
                    F.conv1d(
                        F.pad(x_cl_g.transpose(1, 2), (width - 1, 0)), cw_3dg, cbg, groups=d_dim
                    )
                ),
                (x_cl_g, cw_3dg, cbg),
                dout,
            ),
            **opts,
        )
        base_contig_fb = _median_mps(
            lambda: torch.autograd.grad(
                F.silu(F.conv1d(F.pad(x_cg, (width - 1, 0)), cw_3dg, cbg, groups=d_dim)),
                (x_cg, cw_3dg, cbg),
                dout,
            ),
            **opts,
        )
        mps_view_fb = _median_mps(
            lambda: torch.autograd.grad(
                causal_conv1d_fn(x_cl_g.transpose(1, 2), cwg, bias=cbg, activation="silu"),
                (x_cl_g, cwg, cbg),
                dout,
            ),
            **opts,
        )
        mps_contig_fb = _median_mps(
            lambda: torch.autograd.grad(
                causal_conv1d_fn(x_cg, cwg, bias=cbg, activation="silu"),
                (x_cg, cwg, cbg),
                dout,
            ),
            **opts,
        )

        xm = mx.random.normal((bs, d_dim, seqlen)).astype(mx.bfloat16)
        cwm = mx.random.normal((d_dim, width)).astype(mx.bfloat16)
        cbm = mx.random.normal((d_dim,)).astype(mx.bfloat16)
        dout_m = mx.random.normal((bs, d_dim, seqlen)).astype(mx.bfloat16)
        mx.eval(xm, cwm, cbm, dout_m)
        mlx_fwd = _median_mlx(
            lambda: mlx_causal_conv1d(xm, cwm, bias=cbm, activation="silu"), **opts
        )
        conv_fn = lambda a_i, b_i, c_i: mlx_causal_conv1d(a_i, b_i, bias=c_i, activation="silu")
        mlx_fb = _median_mlx(lambda: _vjp_flat(conv_fn, [xm, cwm, cbm], [dout_m]), **opts)
        return {
            "shape": {"B": bs, "D": d_dim, "L": seqlen, "W": width},
            "forward_ms": {
                "baseline_f_conv1d_view": base_view_fwd,
                "baseline_f_conv1d_contiguous": base_contig_fwd,
                "mps_causal_conv1d_view": mps_view_fwd,
                "mps_causal_conv1d_contiguous": mps_contig_fwd,
                "mlx_causal_conv1d_contiguous": mlx_fwd,
            },
            "forward_backward_ms": {
                "baseline_f_conv1d_view": base_view_fb,
                "baseline_f_conv1d_contiguous": base_contig_fb,
                "mps_causal_conv1d_view": mps_view_fb,
                "mps_causal_conv1d_contiguous": mps_contig_fb,
                "mlx_causal_conv1d_contiguous": mlx_fb,
            },
        }

    nl, h, p_dim, g, n = 48, 64, 64, 1, 128
    return {
        f"batch_{b_dec}": _measure_decode_batch(
            b_dec, nl=nl, h=h, p_dim=p_dim, g=g, n=n, opts=opts
        )
        for b_dec in (1, 16)
    }


def _run_bf16_suite(args):
    if min(args.blocks, args.min_block_ms) <= 0:
        raise ValueError("blocks and min_block_ms must be positive")
    if args.operator_case is not None:
        res = _run_bf16_operator_case(
            args.operator_case,
            blocks=args.blocks,
            min_block_ms=args.min_block_ms,
            seed=args.seed,
        )
        print(json.dumps(res), flush=True)
        return
    if args.output is not None and Path(args.output).exists():
        raise FileExistsError(args.output)
    cases = {}
    for case in ("mamba2", "mamba1", "conv1d", "decode"):
        cmd = [
            sys.executable,
            "-m",
            "mamba_ssd.benchmark",
            "--suite",
            "operators-bf16",
            "--operator-case",
            case,
            "--blocks",
            str(args.blocks),
            "--min-block-ms",
            str(args.min_block_ms),
            "--seed",
            str(args.seed),
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        cases[case] = json.loads(proc.stdout.strip().splitlines()[-1])
    report = {
        "suite": "operators-bf16",
        "dtype": "bfloat16",
        "blocks": args.blocks,
        "minimum_block_ms": args.min_block_ms,
        "seed": args.seed,
        "environment": environment(),
        "operators": cases,
    }
    if args.output is not None:
        write_new(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--suite",
        choices=["ssd-fp32", "operators-bf16"],
        default="ssd-fp32",
    )
    p.add_argument(
        "--operator-case",
        choices=["mamba2", "mamba1", "conv1d", "decode"],
    )
    p.add_argument("--model", choices=["130m", "370m", "780m", "1.3b", "2.7b"])
    p.add_argument("--batch", type=int)
    p.add_argument("--length", type=int)
    p.add_argument("--mode", choices=["forward", "forward_backward"])
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--matrix-chunk-size", type=int, default=64)
    p.add_argument("--sessions", type=int, default=5)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--min-block-ms", type=float, default=100.0)
    p.add_argument("--warmup-min", type=int, default=5)
    p.add_argument("--warmup-max", type=int, default=30)
    p.add_argument("--warmup-cv", type=float, default=0.1)
    p.add_argument("--session-index", type=int)
    p.add_argument("--output")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.suite == "operators-bf16":
        if min(args.blocks, args.min_block_ms) <= 0:
            p.error("blocks and min-block-ms must be positive")
        _run_bf16_suite(args)
        return
    missing = [
        flag
        for flag, val in (
            ("--model", args.model),
            ("--batch", args.batch),
            ("--length", args.length),
            ("--mode", args.mode),
            ("--output", args.output),
        )
        if val is None
    ]
    if missing:
        p.error(f"the following arguments are required for --suite ssd-fp32: {', '.join(missing)}")
    if (
        min(args.batch, args.length, args.sessions, args.blocks, args.warmup_min, args.min_block_ms)
        <= 0
    ):
        p.error("shape, sessions, blocks and timing parameters must be positive")
    if args.warmup_max < args.warmup_min:
        p.error("warmup max must be at least its minimum")
    if (
        args.matrix_chunk_size < 8
        or args.matrix_chunk_size > 8192
        or args.matrix_chunk_size % 8
    ):
        p.error("matrix chunk size must be a multiple of 8 between 8 and 8192")
    if args.session_index is not None:
        run_session(args)
        return
    root = Path(args.output)
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    sessions = []
    for i in range(args.sessions):
        target = root.with_name(root.stem + f"-session{i}" + root.suffix)
        command = [sys.executable, "-m", "mamba_ssd.benchmark", *sys.argv[1:]]
        j = command.index("--output")
        command[j + 1] = str(target)
        command += ["--session-index", str(i)]
        subprocess.run(command, check=True)
        sessions.append(json.loads(target.read_text()))
    names = list(sessions[0]["blocks"][0]["milliseconds"])
    base = "mlx_lm_graph"
    comparisons = {}
    rng = np.random.default_rng(args.seed)
    for name in names:
        if name == base:
            continue
        log_means = np.array(
            [
                np.mean(
                    [np.log(b["milliseconds"][base] / b["milliseconds"][name]) for b in s["blocks"]]
                )
                for s in sessions
            ]
        )
        boot = rng.choice(log_means, size=(10000, len(sessions)), replace=True).mean(axis=1)
        comparisons[name] = {
            "geometric_speed_ratio": float(np.exp(log_means.mean())),
            "session_cluster_bootstrap_95ci": np.exp(np.quantile(boot, [0.025, 0.975])).tolist(),
        }
    write_new(
        root,
        {
            "experiment": "E1_paired_operator_baselines",
            "schema_version": 2,
            "model": args.model,
            "batch": args.batch,
            "length": args.length,
            "mode": args.mode,
            "matrix_chunk_size": args.matrix_chunk_size,
            "sessions": args.sessions,
            "paired_blocks": args.sessions * args.blocks,
            "minimum_measured_block_wall_ms": min(
                value
                for s in sessions
                for b in s["blocks"]
                for value in b["block_wall_ms"].values()
            ),
            "comparisons": comparisons,
            "latency_ms": {
                name: {
                    "median": float(
                        np.median([b["milliseconds"][name] for s in sessions for b in s["blocks"]])
                    ),
                    "p95": float(
                        np.percentile(
                            [b["milliseconds"][name] for s in sessions for b in s["blocks"]], 95
                        )
                    ),
                }
                for name in names
            },
            "session_files": [
                str(root.with_name(root.stem + f"-session{i}" + root.suffix))
                for i in range(args.sessions)
            ],
            "release_gate": "not_full_matrix_or_full_model",
            "bootstrap_seed": args.seed,
            "warmup_stable_all": all(w["stable"] for s in sessions for w in s["warmup"].values()),
        },
    )
    print(json.dumps({"output": str(root), "comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    main()

