import numpy as np
import pytest
import torch
from test_reference import inputs

from mamba_ssd import (
    mamba_chunk_scan_combined,
    mlx_chunk_scan_combined,
    mlx_ops,
    mlx_selective_state_update,
    mlx_ssd_forward,
    mlx_ssm_step,
    selective_state_update,
    ssd_forward,
    ssm_step,
)
from mamba_ssd import matrix as mtx
from mamba_ssd.baselines import torch_to_mlx
from mamba_ssd.reference import chunked_ssd, recurrent_ssd, tiled_ssd_vjp


def _mlx_to_double(arr):
    import mlx.core as mx

    return torch.from_numpy(np.array(arr.astype(mx.float32))).double()


def _assert_close_to_fp64(actual_double, ideal_double, storage_dtype):
    tol = max(torch.finfo(storage_dtype).eps, 3e-5)
    torch.testing.assert_close(
        actual_double,
        ideal_double.to(storage_dtype).double(),
        rtol=tol,
        atol=3e-5 if storage_dtype == torch.float32 else tol,
    )


@pytest.mark.parametrize("seqlen,chunk_size", [(1, 8), (7, 8), (16, 8), (19, 8), (35, 16)])
def test_reference_chunked_and_tiled_vjp_support_multi_reset_seq_idx(seqlen, chunk_size):
    inp = {k: v.double().requires_grad_() for k, v in inputs(seqlen, 2, torch.float32).items()}
    inp["D"] = inp["D"][:, None].expand(4, 3).clone().detach().requires_grad_()
    row0 = [0] * seqlen
    row1 = [0] * seqlen
    cur0, cur1 = 0, 1
    for t in range(seqlen):
        if t in {2, 3, 7, 8, 13, 16, 24}:
            cur0 += 1
        if t in {1, 5, 8, 9, 15, 17, 31}:
            cur1 += 1
        row0[t] = cur0
        row1[t] = cur1
    seq_idx = torch.tensor([row0, row1], dtype=torch.int32)
    opts = {"dt_softplus": True, "dt_limit": (0.02, 1.5)}

    y_ref, st_ref = recurrent_ssd(**inp, seq_idx=seq_idx, **opts)
    y_chk, st_chk = chunked_ssd(**inp, chunk_size=chunk_size, seq_idx=seq_idx, **opts)
    torch.testing.assert_close(y_chk, y_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(st_chk, st_ref, rtol=1e-11, atol=1e-11)

    gen = torch.Generator().manual_seed(1234 + seqlen)
    dy = torch.randn(y_ref.shape, generator=gen, dtype=torch.float64)
    ds = torch.randn(st_ref.shape, generator=gen, dtype=torch.float64)
    expected_grads = torch.autograd.grad((y_ref, st_ref), tuple(inp.values()), (dy, ds))
    vjp_inputs = {k: v.detach() for k, v in inp.items()}
    vjp_inputs["seq_idx"] = seq_idx
    vjp_res = tiled_ssd_vjp(
        vjp_inputs,
        dy,
        ds,
        head_tile=2,
        time_block=chunk_size,
        **opts,
    )
    torch.testing.assert_close(vjp_res["y"], y_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(vjp_res["final_state"], st_ref, rtol=1e-11, atol=1e-11)
    for name, target_g in zip(inp.keys(), expected_grads):
        torch.testing.assert_close(vjp_res["grad_" + name], target_g, rtol=1e-11, atol=1e-11, msg=name)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("seqlen,chunk_size", [(1, 8), (7, 8), (19, 8), (33, 16)])
@pytest.mark.parametrize("return_final_states", (False, True))
def test_mamba_chunk_scan_combined_multi_reset_and_tail_chunks(
    dtype, seqlen, chunk_size, return_final_states
):
    data = {"x", "dt", "B", "C", "z"}
    base = {
        k: v.to(dtype if k in data else torch.float32)
        for k, v in inputs(seqlen, 2, torch.float32).items()
    }
    row0, row1 = [], []
    c0, c1 = 0, 2
    for t in range(seqlen):
        if t in {1, 3, 8, 9, 15, 16, 25}:
            c0 += 1
        if t in {2, 7, 8, 12, 16, 17, 32}:
            c1 += 1
        row0.append(c0)
        row1.append(c1)
    seq_idx = torch.tensor([row0, row1], dtype=torch.int32)
    opts = {"dt_softplus": True, "dt_limit": (0.01, 1.2)}

    cpu = {k: v.double().requires_grad_() for k, v in base.items()}
    gpu = {k: v.to("mps").requires_grad_() for k, v in base.items()}
    y_ref, st_ref = recurrent_ssd(**cpu, seq_idx=seq_idx, **opts)
    res = mamba_chunk_scan_combined(
        gpu["x"],
        gpu["dt"],
        gpu["A"],
        gpu["B"],
        gpu["C"],
        chunk_size=chunk_size,
        D=gpu["D"],
        z=gpu["z"],
        dt_bias=gpu["dt_bias"],
        initial_states=gpu["initial_states"],
        seq_idx=seq_idx.to("mps"),
        return_final_states=return_final_states,
        **opts,
    )
    if return_final_states:
        y_act, st_act = res
        assert st_act.dtype == torch.float32
        _assert_close_to_fp64(st_act.detach().cpu().double(), st_ref, torch.float32)
    else:
        y_act = res
    assert y_act.dtype == dtype
    _assert_close_to_fp64(y_act.detach().cpu().double(), y_ref, dtype)

    gen = torch.Generator().manual_seed(777 + seqlen)
    dy = torch.randn(y_ref.shape, generator=gen).to(dtype)
    if return_final_states:
        ds = torch.randn(st_ref.shape, generator=gen)
        ref_grads = torch.autograd.grad((y_ref, st_ref), tuple(cpu.values()), (dy.double(), ds.double()))
        act_grads = torch.autograd.grad((y_act, st_act), tuple(gpu.values()), (dy.to("mps"), ds.to("mps")))
    else:
        ref_grads = torch.autograd.grad(y_ref, tuple(cpu.values()), dy.double(), allow_unused=True)
        act_grads = torch.autograd.grad(y_act, tuple(gpu.values()), dy.to("mps"))
    for (name, orig), act_g, ref_g in zip(base.items(), act_grads, ref_grads):
        assert act_g.dtype == orig.dtype
        if ref_g is None:
            ref_g = torch.zeros_like(cpu[name])
        _assert_close_to_fp64(act_g.detach().cpu().double(), ref_g, orig.dtype)


def test_dynamic_shape_shader_cache_avoids_recompilation_across_bs_and_seqlen():
    def make_gpu(bs, seqlen):
        gen = torch.Generator().manual_seed(100 + bs * 31 + seqlen)
        x = torch.randn((bs, seqlen, 4, 8), generator=gen, dtype=torch.bfloat16).to("mps").requires_grad_()
        dt = torch.randn((bs, seqlen, 4), generator=gen, dtype=torch.bfloat16).to("mps").requires_grad_()
        A = (-torch.exp(torch.randn((4,), generator=gen))).to("mps").requires_grad_()
        B = torch.randn((bs, seqlen, 2, 16), generator=gen, dtype=torch.bfloat16).to("mps").requires_grad_()
        C = torch.randn((bs, seqlen, 2, 16), generator=gen, dtype=torch.bfloat16).to("mps").requires_grad_()
        return x, dt, A, B, C

    args0 = make_gpu(1, 16)
    y0, st0 = mamba_chunk_scan_combined(*args0, chunk_size=16, dt_softplus=True, return_final_states=True)
    (y0.float().sum() + st0.sum()).backward()
    args1 = make_gpu(1, 32)
    y1, st1 = mamba_chunk_scan_combined(*args1, chunk_size=16, dt_softplus=True, return_final_states=True)
    (y1.float().sum() + st1.sum()).backward()
    torch.mps.synchronize()

    misses_before = mtx._compiled_kernel.cache_info().misses
    for bs, seqlen in [(2, 21), (3, 48), (4, 65), (1, 9)]:
        args = make_gpu(bs, seqlen)
        y, st = mamba_chunk_scan_combined(*args, chunk_size=16, dt_softplus=True, return_final_states=True)
        (y.float().sum() + st.sum()).backward()
    torch.mps.synchronize()
    misses_after = mtx._compiled_kernel.cache_info().misses
    assert misses_after == misses_before, f"expected 0 shader recompilations, got {misses_after - misses_before}"


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("squeeze_3d", (True, False))
def test_selective_state_update_inplace_decode_matches_chunk_scan(dtype, squeeze_3d):
    data = {"x", "dt", "B", "C", "z"}
    inp = {
        k: v.to(dtype if k in data else torch.float32).to("mps")
        for k, v in inputs(11, 2, torch.float32).items()
    }
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.9)}
    with torch.no_grad():
        y_chunk, st_chunk = mamba_chunk_scan_combined(
            inp["x"],
            inp["dt"],
            inp["A"],
            inp["B"],
            inp["C"],
            chunk_size=8,
            D=inp["D"],
            z=inp["z"],
            dt_bias=inp["dt_bias"],
            initial_states=inp["initial_states"],
            return_final_states=True,
            **opts,
        )
        state = inp["initial_states"].clone()
        orig_ptr = state.data_ptr()
        ys = []
        for t in range(11):
            xt = inp["x"][:, t] if squeeze_3d else inp["x"][:, t : t + 1]
            dtt = inp["dt"][:, t] if squeeze_3d else inp["dt"][:, t : t + 1]
            Bt = inp["B"][:, t] if squeeze_3d else inp["B"][:, t : t + 1]
            Ct = inp["C"][:, t] if squeeze_3d else inp["C"][:, t : t + 1]
            zt = inp["z"][:, t] if squeeze_3d else inp["z"][:, t : t + 1]
            yt = selective_state_update(
                state,
                xt,
                dtt,
                inp["A"],
                Bt,
                Ct,
                D=inp["D"],
                z=zt,
                dt_bias=inp["dt_bias"],
                **opts,
            )
            assert state.data_ptr() == orig_ptr
            assert yt.ndim == (3 if squeeze_3d else 4)
            assert yt.dtype == dtype
            ys.append(yt.unsqueeze(1) if squeeze_3d else yt)
        y_steps = torch.cat(ys, dim=1)
        tol = max(torch.finfo(dtype).eps, 3e-5)
        torch.testing.assert_close(y_steps.float(), y_chunk.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(state, st_chunk, rtol=3e-5, atol=3e-5)


def test_differentiable_ssm_step_preserves_backward_graph():
    inp = {k: v.to("mps").requires_grad_() for k, v in inputs(1, 2, torch.float32).items()}
    cpu = {k: v.detach().cpu().double().requires_grad_() for k, v in inp.items()}
    y_gpu, st_gpu = ssm_step(**inp, dt_softplus=True)
    y_cpu, st_cpu = recurrent_ssd(**cpu, dt_softplus=True)
    dy = torch.randn_like(y_cpu)
    ds = torch.randn_like(st_cpu)
    g_cpu = torch.autograd.grad((y_cpu, st_cpu), tuple(cpu.values()), (dy, ds))
    g_gpu = torch.autograd.grad((y_gpu, st_gpu), tuple(inp.values()), (dy.float().to("mps"), ds.float().to("mps")))
    for ag, rg in zip(g_gpu, g_cpu):
        torch.testing.assert_close(ag.cpu().double(), rg, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("groups", (1, 2, 4))
@pytest.mark.parametrize("scenario", ("continuous_minimal", "packed_full", "reset_nan_initial"))
@pytest.mark.parametrize("loss", ("output", "state", "both"))
def test_mlx_ssd_forward_values_and_all_vjp_gradients(dtype, groups, scenario, loss):
    import mlx.core as mx

    data = {"x", "dt", "B", "C", "z"}
    base = {
        k: v.to(dtype if k in data else torch.float32)
        for k, v in inputs(19, groups, torch.float32).items()
    }
    ids = torch.tensor(
        [[0] * 3 + [1] * 2 + [2] * 3 + [3] * 8 + [4] * 3, [0] * 8 + [1] * 1 + [2] * 7 + [3] * 3],
        dtype=torch.int32,
    )
    if scenario == "continuous_minimal":
        ids = None
        for name in ("D", "z", "dt_bias"):
            base.pop(name)
    elif scenario == "reset_nan_initial":
        ids = ids + torch.tensor([[2], [5]], dtype=torch.int32)
        base["D"] = base["D"][:, None].expand(4, 3).clone()
        base.pop("z")

    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.85)}
    cpu = {k: v.double().requires_grad_() for k, v in base.items()}
    y_ref, st_ref = recurrent_ssd(**cpu, seq_idx=ids, **opts)

    mx_inputs = {k: torch_to_mlx(v) for k, v in base.items()}
    mx_seq = torch_to_mlx(ids) if ids is not None else None
    if scenario == "reset_nan_initial":
        nan_s0 = mx.full(mx_inputs["initial_states"].shape, float("nan"), dtype=mx.float32)
        y_nan, st_nan = mlx_ssd_forward(
            mx_inputs["x"],
            mx_inputs["dt"],
            mx_inputs["A"],
            mx_inputs["B"],
            mx_inputs["C"],
            D=mx_inputs.get("D"),
            z=mx_inputs.get("z"),
            dt_bias=mx_inputs.get("dt_bias"),
            initial_states=nan_s0,
            seq_idx=mx_seq,
            chunk_size=8,
            **opts,
        )
        mx.eval(y_nan, st_nan)
        assert bool(mx.all(mx.isfinite(y_nan))) and bool(mx.all(mx.isfinite(st_nan)))

    keys = list(base.keys())
    primals = [mx_inputs[k] for k in keys]
    gen = torch.Generator().manual_seed(2026)
    dy = torch.randn(y_ref.shape, generator=gen).to(dtype)
    ds = torch.randn(st_ref.shape, generator=gen)

    if loss == "output":
        def fwd_fn(*vals):
            kw = dict(zip(keys, vals))
            return mlx_chunk_scan_combined(
                kw["x"],
                kw["dt"],
                kw["A"],
                kw["B"],
                kw["C"],
                chunk_size=8,
                D=kw.get("D"),
                z=kw.get("z"),
                dt_bias=kw.get("dt_bias"),
                initial_states=kw.get("initial_states"),
                seq_idx=mx_seq,
                return_final_states=False,
                **opts,
            )

        (y_mx,), mx_grads = mx.vjp(fwd_fn, primals, [torch_to_mlx(dy)])
        mx.eval(y_mx, *mx_grads)
        _assert_close_to_fp64(_mlx_to_double(y_mx), y_ref, dtype)
        ref_grads = torch.autograd.grad(y_ref, tuple(cpu.values()), dy.double(), allow_unused=True)
    elif loss == "state":
        def fwd_fn(*vals):
            kw = dict(zip(keys, vals))
            _, st = mlx_ssd_forward(
                kw["x"],
                kw["dt"],
                kw["A"],
                kw["B"],
                kw["C"],
                D=kw.get("D"),
                z=kw.get("z"),
                dt_bias=kw.get("dt_bias"),
                initial_states=kw.get("initial_states"),
                seq_idx=mx_seq,
                chunk_size=8,
                **opts,
            )
            return st

        (st_mx,), mx_grads = mx.vjp(fwd_fn, primals, [torch_to_mlx(ds)])
        mx.eval(st_mx, *mx_grads)
        _assert_close_to_fp64(_mlx_to_double(st_mx), st_ref, torch.float32)
        ref_grads = torch.autograd.grad(st_ref, tuple(cpu.values()), ds.double(), allow_unused=True)
    else:
        def fwd_fn(*vals):
            kw = dict(zip(keys, vals))
            return mlx_ssd_forward(
                kw["x"],
                kw["dt"],
                kw["A"],
                kw["B"],
                kw["C"],
                D=kw.get("D"),
                z=kw.get("z"),
                dt_bias=kw.get("dt_bias"),
                initial_states=kw.get("initial_states"),
                seq_idx=mx_seq,
                chunk_size=8,
                **opts,
            )

        (y_mx, st_mx), mx_grads = mx.vjp(fwd_fn, primals, [torch_to_mlx(dy), torch_to_mlx(ds)])
        mx.eval(y_mx, st_mx, *mx_grads)
        _assert_close_to_fp64(_mlx_to_double(y_mx), y_ref, dtype)
        _assert_close_to_fp64(_mlx_to_double(st_mx), st_ref, torch.float32)
        ref_grads = torch.autograd.grad((y_ref, st_ref), tuple(cpu.values()), (dy.double(), ds.double()))

    for name, mg, rg in zip(keys, mx_grads, ref_grads):
        assert mg.dtype == mx_inputs[name].dtype
        if rg is None:
            rg = torch.zeros_like(cpu[name])
        _assert_close_to_fp64(_mlx_to_double(mg), rg, base[name].dtype)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_mlx_ssm_step_autoregressive_decode_and_dynamic_cache(dtype):
    import mlx.core as mx

    data = {"x", "dt", "B", "C", "z"}
    inp = {
        k: torch_to_mlx(v.to(dtype if k in data else torch.float32))
        for k, v in inputs(9, 2, torch.float32).items()
    }
    ids = torch.tensor([[0, 0, 1, 1, 1, 2, 2, 2, 3], [0, 1, 1, 2, 2, 2, 2, 3, 3]], dtype=torch.int32)
    mx_ids = torch_to_mlx(ids)
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.9)}

    y_chunk, st_chunk = mlx_chunk_scan_combined(
        inp["x"],
        inp["dt"],
        inp["A"],
        inp["B"],
        inp["C"],
        chunk_size=8,
        D=inp["D"],
        z=inp["z"],
        dt_bias=inp["dt_bias"],
        initial_states=inp["initial_states"],
        seq_idx=mx_ids,
        return_final_states=True,
        **opts,
    )
    mx.eval(y_chunk, st_chunk)

    state = inp["initial_states"]
    ys = []
    for t in range(9):
        prev = ids[:, t - 1] if t else torch.zeros(2, dtype=torch.int32)
        reset = torch_to_mlx((ids[:, t] != prev).to(torch.int32)[:, None])
        yt, state = mlx_ssm_step(
            inp["x"][:, t : t + 1],
            inp["dt"][:, t : t + 1],
            inp["A"],
            inp["B"][:, t : t + 1],
            inp["C"][:, t : t + 1],
            D=inp["D"],
            z=inp["z"][:, t : t + 1],
            dt_bias=inp["dt_bias"],
            initial_states=state,
            seq_idx=reset,
            **opts,
        )
        ys.append(yt)
    y_steps = mx.concatenate(ys, axis=1)
    mx.eval(y_steps, state)
    tol = max(torch.finfo(dtype).eps, 3e-5)
    torch.testing.assert_close(_mlx_to_double(y_steps), _mlx_to_double(y_chunk), rtol=tol, atol=tol)
    torch.testing.assert_close(_mlx_to_double(state), _mlx_to_double(st_chunk), rtol=3e-5, atol=3e-5)

    y2, st2 = mlx_chunk_scan_combined(
        mx.concatenate([inp["x"], inp["x"]], axis=1),
        mx.concatenate([inp["dt"], inp["dt"]], axis=1),
        inp["A"],
        mx.concatenate([inp["B"], inp["B"]], axis=1),
        mx.concatenate([inp["C"], inp["C"]], axis=1),
        chunk_size=8,
        return_final_states=True,
    )
    mx.eval(y2, st2)
    misses_before = mlx_ops._mlx_stage_kernel.cache_info().misses
    for rep_b, rep_t in [(1, 13), (3, 21)]:
        xb = mx.repeat(inp["x"][:1], rep_b, axis=0)
        dtb = mx.repeat(inp["dt"][:1], rep_b, axis=0)
        Bb = mx.repeat(inp["B"][:1], rep_b, axis=0)
        Cb = mx.repeat(inp["C"][:1], rep_b, axis=0)
        xt = mx.concatenate([xb, xb, xb], axis=1)[:, :rep_t]
        dtt = mx.concatenate([dtb, dtb, dtb], axis=1)[:, :rep_t]
        Bt = mx.concatenate([Bb, Bb, Bb], axis=1)[:, :rep_t]
        Ct = mx.concatenate([Cb, Cb, Cb], axis=1)[:, :rep_t]
        yo = mlx_chunk_scan_combined(xt, dtt, inp["A"], Bt, Ct, chunk_size=8)
        mx.eval(yo)
    assert mlx_ops._mlx_stage_kernel.cache_info().misses == misses_before


def test_mlx_validation_rejects_invalid_inputs():
    import mlx.core as mx

    inp = {k: torch_to_mlx(v) for k, v in inputs(8, 2, torch.float32).items()}
    with pytest.raises(ValueError, match="chunk_size"):
        mlx_ssd_forward(inp["x"], inp["dt"], inp["A"], inp["B"], inp["C"], chunk_size=7)
    with pytest.raises(ValueError, match="nondecreasing"):
        bad_seq = mx.array([[0, 1, 0, 1, 1, 1, 2, 2], [0] * 8], dtype=mx.int32)
        mlx_ssd_forward(inp["x"], inp["dt"], inp["A"], inp["B"], inp["C"], seq_idx=bad_seq, chunk_size=8)
    with pytest.raises(ValueError, match="mlx_ssm_step"):
        mlx_ssm_step(inp["x"], inp["dt"], inp["A"], inp["B"], inp["C"])


def test_packed_sequence_reset_nan_isolation_forward_and_backward_mps_and_mlx():
    import mlx.core as mx

    gen = torch.Generator().manual_seed(4242)
    t_len = 11
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.int32)
    x_base = torch.randn(1, t_len, 2, 8, generator=gen)
    dt_base = torch.randn(1, t_len, 2, generator=gen) - 2.0
    A_base = -torch.exp(torch.randn(2, generator=gen))
    B_base = torch.randn(1, t_len, 1, 16, generator=gen)
    C_base = torch.randn(1, t_len, 1, 16, generator=gen)
    s0_base = torch.randn(1, 2, 8, 16, generator=gen)

    x_nan = x_base.clone()
    x_nan[:, 0] = float("nan")
    y_ref, st_ref = recurrent_ssd(x_nan, dt_base, A_base, B_base, C_base, seq_idx=seq_idx, dt_softplus=True)
    y_mps, st_mps = mamba_chunk_scan_combined(
        x_nan.to("mps"),
        dt_base.to("mps"),
        A_base.to("mps"),
        B_base.to("mps"),
        C_base.to("mps"),
        chunk_size=16,
        seq_idx=seq_idx.to("mps"),
        dt_softplus=True,
        return_final_states=True,
    )
    assert torch.isfinite(y_mps[:, 3:]).all() and torch.isfinite(st_mps).all()
    torch.testing.assert_close(y_mps[:, 3:].cpu(), y_ref[:, 3:], rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(st_mps.cpu(), st_ref, rtol=3e-5, atol=3e-5)

    y_mx, st_mx = mlx_ssd_forward(
        torch_to_mlx(x_nan),
        torch_to_mlx(dt_base),
        torch_to_mlx(A_base),
        torch_to_mlx(B_base),
        torch_to_mlx(C_base),
        seq_idx=torch_to_mlx(seq_idx),
        chunk_size=16,
        dt_softplus=True,
    )
    mx.eval(y_mx, st_mx)
    assert bool(mx.all(mx.isfinite(y_mx[:, 3:]))) and bool(mx.all(mx.isfinite(st_mx)))

    for alg, red in [
        ("matrix", "deterministic_row_prefix_native"),
        ("matrix", "deterministic_chunks"),
        ("recurrent", "atomic"),
        ("recurrent", "deterministic"),
    ]:
        xg = x_base.to("mps").requires_grad_()
        dtg = dt_base.to("mps").requires_grad_()
        Ag = A_base.to("mps").requires_grad_()
        Bg = B_base.to("mps").requires_grad_()
        Cg = C_base.to("mps").requires_grad_()
        s0g = s0_base.to("mps").requires_grad_()
        yg, stg = ssd_forward(
            xg,
            dtg,
            Ag,
            Bg,
            Cg,
            initial_states=s0g,
            seq_idx=seq_idx.to("mps"),
            dt_softplus=True,
            algorithm=alg,
            reduction=red,
            checkpoint_stride=16,
        )
        dy = torch.ones_like(yg)
        dy[:, 5] = float("nan")
        ds = torch.zeros_like(stg)
        dx, ddt, _da, db, dc, ds0 = torch.autograd.grad((yg, stg), (xg, dtg, Ag, Bg, Cg, s0g), (dy, ds))
        assert torch.isfinite(dx[:, :3]).all(), f"{alg}/{red} dx leaked NaN"
        assert torch.isfinite(ddt[:, :3]).all(), f"{alg}/{red} ddt leaked NaN"
        assert torch.isfinite(db[:, :3]).all(), f"{alg}/{red} dB leaked NaN"
        assert torch.isfinite(dc[:, :3]).all(), f"{alg}/{red} dC leaked NaN"
        assert torch.isfinite(ds0).all(), f"{alg}/{red} ds0 leaked NaN"

    B_nan = B_base.clone()
    B_nan[:, 0] = float("nan")
    xg = x_base.to("mps").requires_grad_()
    dtg = dt_base.to("mps").requires_grad_()
    Ag = A_base.to("mps").requires_grad_()
    Bg = B_nan.to("mps").requires_grad_()
    Cg = C_base.to("mps").requires_grad_()
    yg, stg = mamba_chunk_scan_combined(
        xg, dtg, Ag, Bg, Cg, chunk_size=16, seq_idx=seq_idx.to("mps"), dt_softplus=True, return_final_states=True
    )
    dy = torch.zeros_like(yg)
    dy[:, 3:] = 1.0
    dx, ddt, _da, db, dc = torch.autograd.grad((yg, stg), (xg, dtg, Ag, Bg, Cg), (dy, torch.ones_like(stg)))
    assert torch.isfinite(dc[:, 3:]).all() and torch.isfinite(db[:, 3:]).all()
    assert torch.isfinite(dx[:, 3:]).all() and torch.isfinite(ddt[:, 3:]).all()

    C_nan = C_base.clone()
    C_nan[:, 5] = float("nan")
    Cg2 = C_nan.to("mps").requires_grad_()
    Bg2 = B_base.to("mps").requires_grad_()
    yg2, stg2 = mamba_chunk_scan_combined(
        xg, dtg, Ag, Bg2, Cg2, chunk_size=16, seq_idx=seq_idx.to("mps"), dt_softplus=True, return_final_states=True
    )
    dy2 = torch.zeros_like(yg2)
    dy2[:, :3] = 1.0
    dx2, ddt2, _da2, db2, dc2 = torch.autograd.grad((yg2, stg2), (xg, dtg, Ag, Bg2, Cg2), (dy2, torch.zeros_like(stg2)))
    assert torch.isfinite(db2[:, :3]).all() and torch.isfinite(dc2[:, :3]).all()
    assert torch.isfinite(dx2[:, :3]).all() and torch.isfinite(ddt2[:, :3]).all()


@pytest.mark.parametrize("state_dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_selective_state_update_upstream_mamba2_and_mamba1_shapes_and_paged_slots(state_dtype):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(31415)
    cache_bs, bs, h, p, g, n = 5, 3, 4, 8, 2, 16
    slots = torch.tensor([3, -1, 1], dtype=torch.int32, device="mps")

    state_init = torch.randn(cache_bs, h, p, n, generator=gen, dtype=state_dtype)
    x = torch.randn(bs, h, p, generator=gen, dtype=state_dtype)
    dt_2d = torch.randn(bs, h, generator=gen, dtype=state_dtype) - 1.5
    dt_3d = dt_2d.unsqueeze(-1).expand(bs, h, p).contiguous()
    A_1d = -torch.exp(torch.randn(h, generator=gen))
    A_3d = A_1d.view(h, 1, 1).expand(h, p, n).contiguous()
    B_t = torch.randn(bs, g, n, generator=gen, dtype=state_dtype)
    C_t = torch.randn(bs, g, n, generator=gen, dtype=state_dtype)
    D_1d = torch.randn(h, generator=gen)
    D_2d = D_1d.unsqueeze(-1).expand(h, p).contiguous()
    z = torch.randn(bs, h, p, generator=gen, dtype=state_dtype)
    bias_1d = torch.randn(h, generator=gen, dtype=state_dtype)
    bias_2d = bias_1d.unsqueeze(-1).expand(h, p).contiguous()

    state_mps = state_init.to("mps")
    orig_ptr = state_mps.data_ptr()
    y_mps = selective_state_update(
        state_mps,
        x.to("mps"),
        dt_3d.to("mps"),
        A_3d.to("mps"),
        B_t.to("mps"),
        C_t.to("mps"),
        D_2d.to("mps"),
        z=z.to("mps"),
        dt_bias=bias_2d.to("mps"),
        dt_softplus=True,
        state_batch_indices=slots,
        dt_limit=(0.01, 1.2),
    )
    assert state_mps.data_ptr() == orig_ptr
    assert y_mps.shape == (bs, h, p) and y_mps.dtype == state_dtype
    assert (y_mps[1] == 0).all()
    for untouched in (0, 2, 4):
        torch.testing.assert_close(state_mps[untouched].cpu(), state_init[untouched], rtol=0, atol=0)

    for b_idx, slot in [(0, 3), (2, 1)]:
        y_ref, st_ref = recurrent_ssd(
            x[b_idx : b_idx + 1, None].double(),
            dt_2d[b_idx : b_idx + 1, None].double(),
            A_1d.double(),
            B_t[b_idx : b_idx + 1, None].double(),
            C_t[b_idx : b_idx + 1, None].double(),
            D=D_1d.double(),
            z=z[b_idx : b_idx + 1, None].double(),
            dt_bias=bias_1d.double(),
            initial_states=state_init[slot : slot + 1].double(),
            dt_softplus=True,
            dt_limit=(0.01, 1.2),
        )
        tol = max(torch.finfo(state_dtype).eps, 3e-5)
        torch.testing.assert_close(y_mps[b_idx].cpu().double(), y_ref[0, 0].to(state_dtype).double(), rtol=tol, atol=tol)
        torch.testing.assert_close(state_mps[slot].cpu().double(), st_ref[0].to(state_dtype).double(), rtol=tol, atol=tol)

    mx_state_orig = torch_to_mlx(state_init)
    y_mx, next_mx_state = mlx_selective_state_update(
        mx_state_orig,
        torch_to_mlx(x),
        torch_to_mlx(dt_3d),
        torch_to_mlx(A_3d),
        torch_to_mlx(B_t),
        torch_to_mlx(C_t),
        torch_to_mlx(D_2d),
        z=torch_to_mlx(z),
        dt_bias=torch_to_mlx(bias_2d),
        dt_softplus=True,
        state_batch_indices=mx.array([3, -1, 1], dtype=mx.int32),
        dt_limit=(0.01, 1.2),
    )
    mx.eval(y_mx, next_mx_state, mx_state_orig)
    tol = max(torch.finfo(state_dtype).eps, 3e-5)
    torch.testing.assert_close(_mlx_to_double(mx_state_orig), state_init.double(), rtol=0, atol=0)
    torch.testing.assert_close(_mlx_to_double(y_mx), y_mps.cpu().double(), rtol=tol, atol=tol)
    torch.testing.assert_close(_mlx_to_double(next_mx_state), state_mps.cpu().double(), rtol=tol, atol=tol)

    s3 = torch.randn(2, p, n, generator=gen, dtype=state_dtype).to("mps")
    x2 = torch.randn(2, p, generator=gen, dtype=state_dtype).to("mps")
    dt2 = (torch.randn(2, p, generator=gen, dtype=state_dtype) - 1.0).to("mps")
    a2 = (-torch.exp(torch.randn(p, n, generator=gen))).to("mps")
    b2 = torch.randn(2, n, generator=gen, dtype=state_dtype).to("mps")
    c2 = torch.randn(2, n, generator=gen, dtype=state_dtype).to("mps")
    d1 = torch.randn(p, generator=gen).to("mps")
    y2 = selective_state_update(s3, x2, dt2, a2, b2, c2, d1, dt_softplus=True)
    assert y2.shape == (2, p) and y2.dtype == state_dtype


@pytest.mark.parametrize("state_dtype", (None, torch.float32, torch.bfloat16))
def test_mamba_and_mlx_chunk_scan_combined_varlen_states(state_dtype):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(2718)
    cu_list = [0, 5, 19, 35]
    t_len = cu_list[-1]
    seq_ids = []
    for s_id in range(len(cu_list) - 1):
        seq_ids.extend([s_id] * (cu_list[s_id + 1] - cu_list[s_id]))
    seq_idx = torch.tensor([seq_ids], dtype=torch.int32)
    cu_seqlens = torch.tensor(cu_list, dtype=torch.int32)

    x = torch.randn(1, t_len, 4, 8, generator=gen, dtype=torch.bfloat16)
    dt = torch.randn(1, t_len, 4, generator=gen, dtype=torch.bfloat16) - 1.5
    A = -torch.exp(torch.randn(4, generator=gen))
    B = torch.randn(1, t_len, 2, 16, generator=gen, dtype=torch.bfloat16)
    C = torch.randn(1, t_len, 2, 16, generator=gen, dtype=torch.bfloat16)
    D = torch.randn(4, generator=gen)
    bias = torch.randn(4, generator=gen)
    s0 = torch.randn(1, 4, 8, 16, generator=gen)
    opts = {"dt_softplus": True, "dt_limit": (0.01, 1.0)}

    y_mps, final_mps, varlen_mps = mamba_chunk_scan_combined(
        x.to("mps"),
        dt.to("mps"),
        A.to("mps"),
        B.to("mps"),
        C.to("mps"),
        chunk_size=8,
        D=D.to("mps"),
        dt_bias=bias.to("mps"),
        initial_states=s0.to("mps"),
        seq_idx=seq_idx.to("mps"),
        cu_seqlens=cu_seqlens.to("mps"),
        return_final_states=True,
        return_varlen_states=True,
        state_dtype=state_dtype,
        **opts,
    )
    exp_dtype = torch.float32 if state_dtype is None else state_dtype
    assert varlen_mps.shape == (3, 4, 8, 16) and varlen_mps.dtype == exp_dtype
    assert final_mps.dtype == exp_dtype

    mx_sdtype = None if state_dtype is None else (mx.float32 if state_dtype == torch.float32 else mx.bfloat16)
    y_mx, final_mx, varlen_mx = mlx_chunk_scan_combined(
        torch_to_mlx(x),
        torch_to_mlx(dt),
        torch_to_mlx(A),
        torch_to_mlx(B),
        torch_to_mlx(C),
        chunk_size=8,
        D=torch_to_mlx(D),
        dt_bias=torch_to_mlx(bias),
        initial_states=torch_to_mlx(s0),
        seq_idx=torch_to_mlx(seq_idx),
        cu_seqlens=torch_to_mlx(cu_seqlens),
        return_final_states=True,
        return_varlen_states=True,
        state_dtype=mx_sdtype,
        **opts,
    )
    mx.eval(y_mx, final_mx, varlen_mx)

    for s_id in range(3):
        a_idx, b_idx = cu_list[s_id], cu_list[s_id + 1]
        expected_y, expected_st = recurrent_ssd(
            x[:, a_idx:b_idx].double(),
            dt[:, a_idx:b_idx].double(),
            A.double(),
            B[:, a_idx:b_idx].double(),
            C[:, a_idx:b_idx].double(),
            D=D.double(),
            dt_bias=bias.double(),
            initial_states=s0.double() if s_id == 0 else None,
            **opts,
        )
        _assert_close_to_fp64(y_mps[:, a_idx:b_idx].cpu().double(), expected_y, torch.bfloat16)
        _assert_close_to_fp64(_mlx_to_double(y_mx[:, a_idx:b_idx]), expected_y, torch.bfloat16)
        _assert_close_to_fp64(varlen_mps[s_id].cpu().double(), expected_st[0], exp_dtype)
        _assert_close_to_fp64(_mlx_to_double(varlen_mx[s_id]), expected_st[0], exp_dtype)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_mlx_ssm_step_differentiable_vjp_and_mx_compile_packed(dtype):
    import mlx.core as mx

    data = {"x", "dt", "B", "C", "z"}
    base = {k: v.to(dtype if k in data else torch.float32) for k, v in inputs(1, 2, torch.float32).items()}
    cpu = {k: v.double().requires_grad_() for k, v in base.items()}
    mx_in = {k: torch_to_mlx(v) for k, v in base.items()}
    keys = list(base.keys())
    primals = [mx_in[k] for k in keys]
    gen = torch.Generator().manual_seed(909)
    dy = torch.randn(base["x"].shape, generator=gen).to(dtype)
    ds = torch.randn(base["initial_states"].shape, generator=gen)

    y_ref, st_ref = recurrent_ssd(**cpu, dt_softplus=True)
    ref_grads = torch.autograd.grad((y_ref, st_ref), tuple(cpu.values()), (dy.double(), ds.double()))

    def step_fn(*vals):
        kw = dict(zip(keys, vals))
        return mlx_ssm_step(
            kw["x"],
            kw["dt"],
            kw["A"],
            kw["B"],
            kw["C"],
            D=kw["D"],
            z=kw["z"],
            dt_bias=kw["dt_bias"],
            initial_states=kw["initial_states"],
            dt_softplus=True,
        )

    (y_mx, st_mx), mx_grads = mx.vjp(step_fn, primals, [torch_to_mlx(dy), torch_to_mlx(ds)])
    mx.eval(y_mx, st_mx, *mx_grads)
    _assert_close_to_fp64(_mlx_to_double(y_mx), y_ref, dtype)
    _assert_close_to_fp64(_mlx_to_double(st_mx), st_ref, torch.float32)
    for name, mg, rg in zip(keys, mx_grads, ref_grads):
        assert mg.dtype == mx_in[name].dtype
        _assert_close_to_fp64(_mlx_to_double(mg), rg, base[name].dtype)

    packed_in = {k: torch_to_mlx(v.to(dtype if k in data else torch.float32)) for k, v in inputs(16, 2, torch.float32).items()}
    seq_mx = mx.array([[0] * 8 + [1] * 8, [0] * 5 + [1] * 11], dtype=mx.int32)
    compiled_fwd = mx.compile(
        lambda x_, dt_, a_, b_, c_, s_: mlx_chunk_scan_combined(
            x_, dt_, a_, b_, c_, seq_idx=s_, chunk_size=8, dt_softplus=True
        )
    )
    yc = compiled_fwd(packed_in["x"], packed_in["dt"], packed_in["A"], packed_in["B"], packed_in["C"], seq_mx)
    ye = mlx_chunk_scan_combined(
        packed_in["x"], packed_in["dt"], packed_in["A"], packed_in["B"], packed_in["C"],
        seq_idx=seq_mx, chunk_size=8, dt_softplus=True,
    )
    mx.eval(yc, ye)
    torch.testing.assert_close(_mlx_to_double(yc), _mlx_to_double(ye), rtol=0, atol=0)


def test_matrix_chunk_size_bounds_and_type_validation_mps_and_mlx():
    import mlx.core as mx

    base = inputs(16, 2, torch.bfloat16)
    mps_in = {k: v.to("mps") for k, v in base.items()}
    mlx_in = {k: torch_to_mlx(v) for k, v in base.items()}

    for bad_cs in (0, -8, 7, 256.0, True):
        with pytest.raises(ValueError, match="chunk_size"):
            mamba_chunk_scan_combined(
                mps_in["x"], mps_in["dt"], mps_in["A"], mps_in["B"], mps_in["C"], chunk_size=bad_cs
            )
        with pytest.raises(ValueError, match="chunk_size"):
            mlx_chunk_scan_combined(
                mlx_in["x"], mlx_in["dt"], mlx_in["A"], mlx_in["B"], mlx_in["C"], chunk_size=bad_cs
            )

    with pytest.raises(NotImplementedError, match="8192"):
        mamba_chunk_scan_combined(
            mps_in["x"], mps_in["dt"], mps_in["A"], mps_in["B"], mps_in["C"], chunk_size=8200
        )
    with pytest.raises(NotImplementedError, match="8192"):
        mlx_chunk_scan_combined(
            mlx_in["x"], mlx_in["dt"], mlx_in["A"], mlx_in["B"], mlx_in["C"], chunk_size=8200
        )

    y_mps = mamba_chunk_scan_combined(
        mps_in["x"], mps_in["dt"], mps_in["A"], mps_in["B"], mps_in["C"], chunk_size=8192
    )
    y_mlx = mlx_chunk_scan_combined(
        mlx_in["x"], mlx_in["dt"], mlx_in["A"], mlx_in["B"], mlx_in["C"], chunk_size=8192
    )
    mx.eval(y_mlx)
    torch.testing.assert_close(y_mps.cpu().double(), _mlx_to_double(y_mlx), rtol=1e-2, atol=1e-2)


