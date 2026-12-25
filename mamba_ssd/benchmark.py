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

from .baselines import mlx_lm_ssd
from .experiments import diagnostic_inputs, environment, write_new
from .metal import ssd_forward
from .mlx_ops import mlx_ssd_forward
from .reference import chunked_ssd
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["130m", "370m", "780m", "1.3b", "2.7b"])
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--mode", choices=["forward", "forward_backward"], required=True)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--matrix-chunk-size", type=int, default=64)
    p.add_argument("--sessions", type=int, default=5)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--min-block-ms", type=float, default=100.0)
    p.add_argument("--warmup-min", type=int, default=5)
    p.add_argument("--warmup-max", type=int, default=30)
    p.add_argument("--warmup-cv", type=float, default=0.1)
    p.add_argument("--session-index", type=int)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    if (
        min(args.batch, args.length, args.sessions, args.blocks, args.warmup_min, args.min_block_ms)
        <= 0
    ):
        p.error("shape, sessions, blocks and timing parameters must be positive")
    if args.warmup_max < args.warmup_min:
        p.error("warmup max must be at least its minimum")
    if args.matrix_chunk_size < 8 or args.matrix_chunk_size % 8:
        p.error("matrix chunk size must be positive and divisible by 8")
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

