import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .experiments import write_new
from .metal import ALL_REDUCTIONS, ssd_forward
from .reference import chunked_ssd, recurrent_ssd
from .workloads import UPSTREAM


def error_metrics(actual, expected):
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape or not np.isfinite(a).all() or not np.isfinite(e).all():
        raise ValueError("shape or nonfinite error in CUDA validation")
    d = a - e
    rms = np.sqrt(np.mean(e * e))
    return {
        "max_abs": float(np.max(np.abs(d))),
        "normalized_rms": float(np.sqrt(np.mean(d * d)) / rms) if rms else float(np.max(np.abs(d))),
    }


def verified_arrays(directory, receipt):
    path = directory / receipt["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError(f"CUDA archive checksum mismatch: {directory}")
    arrays = {}
    with np.load(path, allow_pickle=False) as npz:
        if set(npz.files) != set(receipt["arrays"]):
            raise ValueError("CUDA fixture array set mismatch")
        for key, spec in receipt["arrays"].items():
            a = npz[key]
            if list(a.shape) != spec["shape"] or str(a.dtype) != spec["dtype"]:
                raise ValueError(f"CUDA fixture shape/dtype mismatch: {key}")
            if hashlib.sha256(a.tobytes()).hexdigest() != spec["sha256_c_order"]:
                raise ValueError(f"CUDA tensor checksum mismatch: {key}")
            arrays[key] = a.copy()
    return arrays


def validate_cuda(
    directory,
    output,
    budgets_output=None,
    *,
    budgets_existing=None,
    reduction="atomic",
    algorithm="recurrent",
    checkpoint_stride=32,
):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["commit"] != UPSTREAM or manifest["schema"] != "official-mamba2-cuda-fixtures/v1":
        raise ValueError("unexpected CUDA source revision/schema")
    runner_hash = hashlib.sha256(
        (directory / "reference_runner.executed.py").read_bytes()
    ).hexdigest()
    if runner_hash != manifest["runner_sha256"]:
        raise ValueError("executed CUDA runner checksum mismatch")
    config = json.loads((directory / "config.json").read_text())
    cases, calibration = [], {}
    array_count = 0
    for row in manifest["rows"]:
        if row["status"] != "passed":
            raise ValueError(f"upstream row is not passed: {row['name']}")
        values = verified_arrays(directory / row["name"], row["fixture"])
        array_count += len(values)
        inputs = {
            k.removeprefix("input_"): torch.from_numpy(v).double().requires_grad_()
            for k, v in values.items()
            if k.startswith("input_")
        }
        minimal = row["kind"] == "source_minimal"
        opts = {
            "dt_softplus": not minimal,
            "dt_limit": (0.0, float("inf")) if minimal else tuple(config["dt_limit"]),
        }
        oracle = chunked_ssd if minimal else recurrent_ssd
        y, state = oracle(**inputs, **opts)
        grads = torch.autograd.grad(
            (y, state),
            tuple(inputs.values()),
            (
                torch.from_numpy(values["cotangent_y"]).double(),
                torch.from_numpy(values["cotangent_final_state"]).double(),
            ),
        )
        expected = {
            "y": y.detach().numpy(),
            "final_state": state.detach().numpy(),
            **{"grad_" + k: v.detach().numpy() for k, v in zip(inputs, grads)},
        }
        regime = "source_minimal" if minimal else "tiny"
        baseline_errors = {}
        for key, value in expected.items():
            cuda_error = error_metrics(values[key + "_cuda"], value)
            floor = error_metrics(value.astype(np.float32), value)
            baseline_errors[key] = cuda_error
            ck = regime + ":" + key
            budget = calibration.setdefault(ck, {"max_abs": 0.0, "normalized_rms": 0.0})
            for metric in budget:
                budget[metric] = max(budget[metric], floor[metric], 2 * cuda_error[metric])
            if key + "_cpu_fp64" in values:
                np.testing.assert_allclose(value, values[key + "_cpu_fp64"], rtol=1e-10, atol=1e-10)
        cases.append((row["name"], regime, values, opts, expected, baseline_errors))
    budgets = {
        "schema_version": 1,
        "source_commit": UPSTREAM,
        "calibration_fixture_manifest_sha256": hashlib.sha256(
            (directory / "manifest.json").read_bytes()
        ).hexdigest(),
        "method": "max(dtype_rounding_floor,2*CUDA_error), per regime and tensor across source fixtures",
        "metrics": calibration,
        "limitations": [
            "FP32, these 13 fixture cases only; held-out and other dtype regimes require separate evaluation.",
            "Known subnormal stress case is outside this calibration set and remains a failing gate.",
        ],
    }
    if budgets_existing is not None:
        frozen = json.loads(Path(budgets_existing).read_text())
        for key in ["source_commit", "calibration_fixture_manifest_sha256", "metrics"]:
            if frozen[key] != budgets[key]:
                raise ValueError(f"frozen calibration mismatch: {key}")
        calibration = frozen["metrics"]
    else:
        if budgets_output is None:
            raise ValueError("a new or existing budgets file is required")
        write_new(budgets_output, budgets)
    rows = []
    for name, regime, values, opts, expected, baseline_errors in cases:
        gpu = {
            k.removeprefix("input_"): torch.from_numpy(v).to("mps").requires_grad_()
            for k, v in values.items()
            if k.startswith("input_")
        }
        y, state = ssd_forward(
            **gpu,
            **opts,
            reduction=reduction,
            algorithm=algorithm,
            checkpoint_stride=checkpoint_stride,
        )
        grads = torch.autograd.grad(
            (y, state),
            tuple(gpu.values()),
            (
                torch.from_numpy(values["cotangent_y"]).to("mps"),
                torch.from_numpy(values["cotangent_final_state"]).to("mps"),
            ),
        )
        actual = {
            "y": y.detach().cpu().numpy(),
            "final_state": state.detach().cpu().numpy(),
            **{"grad_" + k: v.detach().cpu().numpy() for k, v in zip(gpu, grads)},
        }
        comparisons = {}
        for key, result in actual.items():
            error = error_metrics(result, expected[key])
            budget = calibration[regime + ":" + key]
            comparisons[key] = {
                "metal_vs_fp64": error,
                "cuda_vs_fp64": baseline_errors[key],
                "metal_vs_cuda": error_metrics(result, values[key + "_cuda"]),
                "budget": budget,
                "passed": all(error[k] <= budget[k] for k in error),
                "factor1_sensitivity_pass": all(error[k] <= budget[k] / 2 for k in error),
            }
        rows.append(
            {
                "name": name,
                "status": "passed" if all(r["passed"] for r in comparisons.values()) else "failed",
                "comparisons": comparisons,
            }
        )
    report = {
        "schema_version": 1,
        "experiment": "E0_official_CUDA_to_Metal_FP32",
        "fixture_rows": len(cases),
        "arrays_verified": array_count,
        "budgets_file": str(budgets_existing or budgets_output),
        "reduction": reduction,
        "algorithm": algorithm,
        "checkpoint_stride": checkpoint_stride,
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.rglob("*")
            if p.is_file() and p.suffix in {".py", ".metal"} and not p.name.startswith("._")
        },
        "rows": rows,
        "counts": {
            "passed": sum(r["status"] == "passed" for r in rows),
            "failed": sum(r["status"] == "failed" for r in rows),
        },
        "release_gate": "partial_fixture_coverage_not_full_release",
    }
    write_new(output, report)
    print(
        json.dumps(
            {"output": str(output), "arrays_verified": array_count, "counts": report["counts"]}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--output", required=True)
    budget_args = parser.add_mutually_exclusive_group(required=True)
    budget_args.add_argument("--budgets-output")
    budget_args.add_argument("--budgets-existing")
    parser.add_argument(
        "--reduction",
        choices=sorted(ALL_REDUCTIONS),
        default="atomic",
    )
    parser.add_argument("--algorithm", choices=["recurrent", "matrix"], default="recurrent")
    parser.add_argument("--checkpoint-stride", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    validate_cuda(
        args.directory,
        args.output,
        args.budgets_output,
        budgets_existing=args.budgets_existing,
        reduction=args.reduction,
        algorithm=args.algorithm,
        checkpoint_stride=args.checkpoint_stride,
    )

