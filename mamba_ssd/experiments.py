import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .fixtures import save_fixture
from .metal import configuration, mlx_ssd_raw, ssd_forward, standalone_source
from .native import NativeRunner
from .reference import recurrent_ssd
from .workloads import manifest


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def environment():
    import mlx.core as mx

    return {
        "os": platform.platform(),
        "device": mx.device_info(),
        "packages": {p: importlib.metadata.version(p) for p in ["torch", "mlx", "numpy"]},
        "xcode": subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).strip(),
        "cpu_threads": torch.get_num_threads(),
        "mps_math_mode": "framework_default_not_yet_verified",
        "mlx_math_mode": "safe",
        "native_fast_math": False,
    }


def diagnostic_inputs(batch, length, heads, channels, state_size, groups, seed):
    gen = torch.Generator().manual_seed(seed)
    rand = lambda s: torch.randn(s, generator=gen, dtype=torch.float32)
    return {
        "x": rand((batch, length, heads, channels)),
        "dt": rand((batch, length, heads)) - 4,
        "A": -torch.exp(torch.rand(heads, generator=gen)),
        "B": rand((batch, length, groups, state_size)),
        "C": rand((batch, length, groups, state_size)),
        "D": rand((heads,)),
        "z": rand((batch, length, heads, channels)),
        "dt_bias": rand((heads,)),
        "initial_states": rand((batch, heads, channels, state_size)),
    }


def host_smoke(args):
    import mlx.core as mx

    inp = diagnostic_inputs(
        args.batch, args.length, args.heads, args.channels, args.state_size, args.groups, args.seed
    )
    cpu64 = {k: v.double() for k, v in inp.items()}
    with torch.no_grad():
        expected, expected_state = recurrent_ssd(**cpu64, dt_softplus=True)
    gpu = {k: v.to("mps") for k, v in inp.items()}
    arrays = [v.numpy() for v in inp.values()]
    arrays += [np.zeros((1,), np.int32), np.array([0.0, float("inf")], np.float32)]
    mlx = [mx.array(v) for v in arrays]
    cfg = configuration(
        inp["x"].shape, inp["B"].shape, args.checkpoint_stride, True, 1, True, True, False
    )
    cfg_hash = hashlib.sha256(standalone_source(cfg).encode()).hexdigest()
    checked, samples = {}, {h: [] for h in ["mps", "mlx", "native"]}
    compiled = {}
    start = time.perf_counter()
    runner = NativeRunner(arrays, cfg)
    compiled["native_create_seconds"] = time.perf_counter() - start
    try:
        for host in samples:
            start = time.perf_counter()
            if host == "mps":
                actual = ssd_forward(
                    **gpu, dt_softplus=True, checkpoint_stride=args.checkpoint_stride
                )
                torch.mps.synchronize()
                actual = [v.detach().cpu().numpy() for v in actual]
            elif host == "mlx":
                actual = mlx_ssd_raw(mlx, cfg)
                mx.eval(*actual)
                actual = [np.array(v) for v in actual[:2]]
            else:
                runner.run()
                actual = runner.outputs()[:2]
            compiled[host + "_first_run_seconds"] = time.perf_counter() - start
            for a, e in zip(actual, [expected.numpy(), expected_state.numpy()]):
                np.testing.assert_allclose(a, e, rtol=3e-5, atol=3e-5)
            checked[host] = {
                "max_abs_y": float(np.max(np.abs(actual[0] - expected.numpy()))),
                "max_abs_state": float(np.max(np.abs(actual[1] - expected_state.numpy()))),
            }
        rng = np.random.default_rng(args.seed)
        order = []
        for block in range(args.samples):
            hosts = rng.permutation(list(samples)).tolist()
            order.append(hosts)
            for host in hosts:
                start = time.perf_counter()
                if host == "native":
                    timing = runner.run()
                elif host == "mps":
                    result = ssd_forward(
                        **gpu, dt_softplus=True, checkpoint_stride=args.checkpoint_stride
                    )
                    torch.mps.synchronize()
                    timing = {"wall_ms": (time.perf_counter() - start) * 1000, "gpu_ms": None}
                    del result
                else:
                    result = mlx_ssd_raw(mlx, cfg)
                    mx.eval(*result)
                    mx.synchronize()
                    timing = {"wall_ms": (time.perf_counter() - start) * 1000, "gpu_ms": None}
                    del result
                samples[host].append({"block": block, **timing})
    finally:
        runner.close()
    report = {
        "schema_version": 1,
        "experiment": "E2_host_diagnostic",
        "release_gate": "not_evaluated",
        "config": cfg,
        "seed": args.seed,
        "source_sha256": cfg_hash,
        "environment": environment(),
        "correctness": checked,
        "compile": compiled,
        "samples": samples,
        "order": order,
        "summary": {
            h: {
                "median_wall_ms": float(np.median([r["wall_ms"] for r in s])),
                "p95_wall_ms": float(np.percentile([r["wall_ms"] for r in s], 95)),
            }
            for h, s in samples.items()
        },
        "limitations": [
            "One session; no stabilized warmup or release confidence interval.",
            "Native buffers preallocated; framework outputs allocated per call.",
            "MPS compiler math defaults not yet verified; cannot isolate host overhead conclusively.",
            "Diagnostic FP32 bounds are not CUDA-calibrated release budgets.",
        ],
    }
    write_new(args.output, report)
    print(json.dumps({"output": args.output, "correctness": checked, "summary": report["summary"]}))


def decode_stress(args):
    from .metal import ssm_step

    inp = diagnostic_inputs(
        args.batch, args.length, args.heads, args.channels, args.state_size, args.groups, args.seed
    )
    gpu = {k: v.to("mps") for k, v in inp.items()}
    timings = {}
    with torch.no_grad():
        start = time.perf_counter()
        y, state = recurrent_ssd(**{k: v.double() for k, v in inp.items()}, dt_softplus=True)
        timings["cpu_fp64_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        ym, sm = ssd_forward(**gpu, dt_softplus=True, checkpoint_stride=args.checkpoint_stride)
        torch.mps.synchronize()
        timings["scan_including_compile_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        current = gpu["initial_states"]
        ys = []
        for t in range(args.length):
            part = {
                k: v[:, t : t + 1] if k in {"x", "dt", "B", "C", "z"} else v for k, v in gpu.items()
            }
            part["initial_states"] = current
            yt, current = ssm_step(
                **part, dt_softplus=True, checkpoint_stride=args.checkpoint_stride
            )
            ys.append(yt)
        steps = torch.cat(ys, 1)
        torch.mps.synchronize()
        timings["steps_including_compile_seconds"] = time.perf_counter() - start
        checks = {}
        for name, a, e in [
            ("scan_y", ym.cpu().double(), y),
            ("scan_state", sm.cpu().double(), state),
            ("steps_y", steps.cpu().double(), y),
            ("steps_state", current.cpu().double(), state),
        ]:
            error = a - e
            scale = e.square().mean().sqrt()
            checks[name] = {
                "max_abs": error.abs().max().item(),
                "normalized_rms": (error.square().mean().sqrt() / scale).item() if scale else None,
            }
            torch.testing.assert_close(a, e, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(ym, steps, rtol=0, atol=0)
        torch.testing.assert_close(sm, current, rtol=0, atol=0)
    report = {
        "experiment": "E3_decode_stress_diagnostic",
        "release_gate": "not_evaluated",
        "shape": list(inp["x"].shape),
        "state_size": args.state_size,
        "groups": args.groups,
        "seed": args.seed,
        "input_sha256": {
            k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in inp.items()
        },
        "checks": checks,
        "scan_vs_steps": "bitwise_equal",
        "timings": timings,
        "environment": environment(),
        "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
        "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        "limitations": [
            "Diagnostic FP32 tolerance; CUDA calibration pending.",
            "One shape, batch, seed and dtype; not the full decode matrix.",
        ],
    }
    write_new(args.output, report)
    print(json.dumps({"output": args.output, "checks": checks, "timings": timings}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("manifest")
    p.add_argument("--output", required=True)
    for command, length in [("host-smoke", 1), ("decode-stress", 4096)]:
        p = sub.add_parser(command, help="Explicit diagnostic; not a release benchmark")
        for key, default in [
            ("batch", 1),
            ("length", length),
            ("heads", 24),
            ("channels", 64),
            ("state-size", 128),
            ("groups", 1),
            ("seed", 71),
            ("samples", 10),
            ("checkpoint-stride", 32),
        ]:
            p.add_argument("--" + key, type=int, default=default)
        p.add_argument("--output", required=True)
    p = sub.add_parser("fixture", help="CPU diagnostic fixture, distinct from official CUDA inputs")
    p.add_argument("--directory", required=True)
    p.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "manifest":
        doc = manifest()
        write_new(args.output, doc)
        print(json.dumps(doc["counts"]))
    elif args.command in {"host-smoke", "decode-stress"}:
        if (
            min(
                args.batch,
                args.length,
                args.heads,
                args.channels,
                args.state_size,
                args.groups,
                args.samples,
                args.checkpoint_stride,
            )
            < 1
        ):
            parser.error("shape, sample count and checkpoint stride must be positive")
        (host_smoke if args.command == "host-smoke" else decode_stress)(args)
    else:
        inp = diagnostic_inputs(2, 7, 4, 3, 5, 2, args.seed)
        oracle = {k: v.double().requires_grad_() for k, v in inp.items()}
        y, state = recurrent_ssd(**oracle, dt_softplus=True, dt_limit=(0.01, 0.8))
        grad = torch.autograd.grad(y.sum() + state.sum(), tuple(oracle.values()))
        save_fixture(
            args.directory,
            {
                **inp,
                "y_fp64": y,
                "state_fp64": state,
                **{"grad_" + k: v for k, v in zip(inp, grad)},
            },
            {
                "origin": "cpu_diagnostic",
                "seed": args.seed,
                "dt_softplus": True,
                "dt_limit": [0.01, 0.8],
                "cotangents": "ones_for_y_and_final_state",
            },
        )
        print(args.directory)


if __name__ == "__main__":
    main()

