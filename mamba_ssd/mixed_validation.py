import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .cuda_validation import error_metrics
from .experiments import write_new
from .fixtures import file_sha, load_fixture
from .reference import tiled_ssd_vjp
from .workloads import UPSTREAM


def sha(path):
    return file_sha(path)


def metrics(actual, expected):
    return error_metrics(actual.detach().double().numpy(), expected.detach().double().numpy())


def snapshot(directory):
    root = Path(directory)
    data = json.loads((root / "snapshot.json").read_text())
    if data["schema"] != "mamba2-mixed-stream-snapshot/v1" or data["commit"] != UPSTREAM:
        raise ValueError("unexpected mixed snapshot schema/revision")
    declared = json.loads((root / "declared_manifest.json").read_text())
    if [r["id"] for r in data["rows"]] != [r["id"] for r in declared["rows"]]:
        raise ValueError("mixed snapshot declaration changed")
    if len({r["id"] for r in data["rows"]}) != len(data["rows"]):
        raise ValueError("duplicate mixed row identity")
    for name, digest in data["producer_files_sha256"].items():
        if sha(root / name) != digest:
            raise ValueError("mixed producer checksum mismatch: " + name)
    before = json.loads((root / "source_before.json").read_text())
    observed = json.loads((root / "source_observed.json").read_text())
    if not observed["matches_source_before"] or observed["files"] != {
        k: v["sha256"] for k, v in before["files"].items()
    }:
        raise ValueError("upstream source observation mismatch")
    if before["commit"] != UPSTREAM:
        raise ValueError("upstream source revision mismatch")
    expected = {
        "declared": len(data["rows"]),
        "available": sum(r["snapshot_status"] == "available" for r in data["rows"]),
        "pending_at_snapshot": sum(
            r["snapshot_status"] == "pending_at_snapshot" for r in data["rows"]
        ),
    }
    if (
        data["counts"] != expected
        or expected["declared"] != expected["available"] + expected["pending_at_snapshot"]
    ):
        raise ValueError("mixed snapshot rows not reconciled")
    return root, data


def load_row(root, row):
    path = (root / row["fixture"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("fixture escapes mixed snapshot")
    if sha(path / "tensors.npz") != row["archive_sha256"]:
        raise ValueError("snapshot/archive checksum mismatch")
    tensors, meta = load_fixture(path)
    if (
        len(tensors) != row["tensor_count"]
        or meta["source_commit"] != UPSTREAM
        or meta["shape"] != row["shape"]
    ):
        raise ValueError("mixed row metadata mismatch")
    worker = json.loads((path / "result.json").read_text())
    if any(worker["stages"][s] != "passed" for s in ("cuda", "archive", "reference")):
        raise ValueError("CUDA/archive/reference stage is incomplete")
    inputs = {k.removeprefix("input_"): v for k, v in tensors.items() if k.startswith("input_")}
    if set(inputs) != set(meta["present_inputs"]):
        raise ValueError("mixed input set mismatch")
    effective = tensors["cotangent_y"].to(tensors["y_cuda"].dtype)
    exported = tensors["effective_cotangent_y_cuda"]
    if exported.dtype != effective.dtype or not torch.equal(exported, effective):
        raise ValueError("effective output cotangent differs from autograd dtype cast")
    opts = {
        "dt_softplus": meta["kwargs"]["dt_softplus"],
        "dt_limit": tuple(
            float("inf") if x == "infinity" else x for x in meta["kwargs"]["dt_limit"]
        ),
    }
    return tensors, inputs, meta, worker, opts


def calibrate(directory, output, *, head_tile=4, time_block=16, previous_budgets=None):
    root, data = snapshot(directory)
    previous = json.loads(Path(previous_budgets).read_text()) if previous_budgets else None
    if previous and (
        previous["policy"] != POLICY
        or previous["reference_controls"] != {"head_tile": head_tile, "time_block": time_block}
    ):
        raise ValueError("cannot extend different mixed calibration policy/controls")
    rows = []
    array_count = 0
    for row in data["rows"]:
        entry = {"id": row["id"], "kind": row["kind"], "dtype": row["dtype"], "shape": row["shape"]}
        if row["snapshot_status"] != "available":
            rows.append({**entry, "status": "pending", "reason": "archive pending at snapshot"})
            continue
        start = time.perf_counter()
        tensors, inputs, _meta, worker, opts = load_row(root, row)
        array_count += len(tensors)
        raw = tiled_ssd_vjp(
            inputs,
            tensors["cotangent_y"],
            tensors["cotangent_final_state"],
            head_tile=head_tile,
            time_block=time_block,
            **opts,
        )
        raw_errors = {}
        for name, value in raw.items():
            exported = tensors[name + "_cpu_fp64"]
            torch.testing.assert_close(value, exported, rtol=1e-10, atol=1e-10, msg=name)
            raw_errors[name] = metrics(tensors[name + "_cuda"], value)
        del raw
        effective = tiled_ssd_vjp(
            inputs,
            tensors["effective_cotangent_y_cuda"],
            tensors["cotangent_final_state"].to(tensors["final_state_cuda"].dtype),
            head_tile=head_tile,
            time_block=time_block,
            **opts,
        )
        budgets = {}
        for name, value in effective.items():
            cuda = tensors[name + "_cuda"]
            observed = metrics(cuda, value)
            floor = metrics(value.to(cuda.dtype).double(), value)
            budgets[name] = {
                "logical_dtype": str(cuda.dtype).removeprefix("torch."),
                "cuda_error": observed,
                "rounding_floor": floor,
                "budget": {k: max(floor[k], 2 * observed[k]) for k in observed},
            }
        entry.update(
            status="calibrated",
            fixture=row["fixture"],
            archive_sha256=row["archive_sha256"],
            fixture_manifest_sha256=sha(root / row["fixture"] / "manifest.json"),
            worker_status=worker["status"],
            worker_stages=worker["stages"],
            raw_loss_cuda_error=raw_errors,
            tensors=budgets,
            reference_seconds=time.perf_counter() - start,
        )
        if previous:
            old = next(
                (
                    r
                    for r in previous["rows"]
                    if r["id"] == row["id"] and r["status"] == "calibrated"
                ),
                None,
            )
            if old and (
                entry["archive_sha256"] != old["archive_sha256"]
                or entry["tensors"] != old["tensors"]
            ):
                raise ValueError("existing mixed calibration changed: " + row["id"])
        rows.append(entry)
        print(
            json.dumps({"calibrated": row["id"], "seconds": entry["reference_seconds"]}), flush=True
        )
    if previous:
        covered = {r["id"] for r in rows if r["status"] == "calibrated"}
        if not {r["id"] for r in previous["rows"] if r["status"] == "calibrated"} <= covered:
            raise ValueError("mixed snapshot extension lost calibrated rows")
    report = {
        "schema": "mamba2-mixed-budgets/v1",
        "source_commit": UPSTREAM,
        "policy": POLICY,
        "reference_controls": {"head_tile": head_tile, "time_block": time_block},
        "snapshot_sha256": sha(root / "snapshot.json"),
        "source_files_verified": len(
            json.loads((root / "source_observed.json").read_text())["files"]
        ),
        "arrays_verified": array_count,
        "rows": rows,
        "counts": {
            "declared": len(rows),
            "calibrated": sum(r["status"] == "calibrated" for r in rows),
            "pending": sum(r["status"] == "pending" for r in rows),
        },
        "previous_budgets_sha256": sha(previous_budgets) if previous_budgets else None,
        "candidate_evaluated": False,
    }
    write_new(output, report)
    print(
        json.dumps(
            {"output": str(output), "counts": report["counts"], "arrays_verified": array_count}
        ),
        flush=True,
    )


def apple_values(variant, inputs, tensors, opts, checkpoint_stride):
    if variant in {"mps_matrix", "mps_row_prefix_native"}:
        from .metal import ssd_forward

        reduction = (
            "deterministic_row_prefix_native"
            if variant == "mps_row_prefix_native"
            else "deterministic_matrix"
        )
        gpu = {k: v.to("mps").requires_grad_() for k, v in inputs.items()}
        y, state = ssd_forward(
            **gpu,
            **opts,
            algorithm="matrix",
            reduction=reduction,
            checkpoint_stride=checkpoint_stride,
        )
        loss = (y.float() * tensors["cotangent_y"].to("mps").float()).sum() + (
            state.float() * tensors["cotangent_final_state"].to("mps").float()
        ).sum()
        gradients = torch.autograd.grad(loss, tuple(gpu.values()))
        return {
            name: value.detach().cpu()
            for name, value in zip(
                ("y", "final_state", *("grad_" + k for k in inputs)), (y, state, *gradients)
            )
        }
    import mlx.core as mx

    from .baselines import mlx_lm_ssd, torch_to_mlx
    from .mlx_ops import mlx_ssd_forward

    arrays = [torch_to_mlx(v) for v in inputs.values()]

    def fn(*values):
        v = dict(zip(inputs, values))
        if variant == "mlx_metal":
            return list(
                mlx_ssd_forward(
                    v["x"],
                    v["dt"],
                    v["A"],
                    v["B"],
                    v["C"],
                    D=v.get("D"),
                    z=v.get("z"),
                    dt_bias=v.get("dt_bias"),
                    initial_states=v.get("initial_states"),
                    dt_softplus=opts["dt_softplus"],
                    dt_limit=opts["dt_limit"],
                    chunk_size=checkpoint_stride,
                )
            )
        return list(
            mlx_lm_ssd(
                v["x"],
                v["dt"],
                v["A"],
                v["B"],
                v["C"],
                v.get("D"),
                v.get("z"),
                v.get("dt_bias"),
                v.get("initial_states"),
                dt_limit=opts["dt_limit"],
                chunk_size=checkpoint_stride,
                accumulation="native" if variant == "mlx_native" else "float32",
            )
        )

    outputs, grads = mx.vjp(
        fn,
        arrays,
        [
            torch_to_mlx(tensors["effective_cotangent_y_cuda"]),
            torch_to_mlx(tensors["cotangent_final_state"].to(tensors["final_state_cuda"].dtype)),
        ],
    )
    mx.eval(*outputs, *grads)
    mx.synchronize()
    result = {}
    names = ("y", "final_state", *("grad_" + k for k in inputs))
    for name, value in zip(names, (*outputs, *grads)):
        logical = str(value.dtype).removeprefix("mlx.core.")
        result[name] = torch.from_numpy(np.array(value.astype(mx.float32))).to(
            getattr(torch, logical)
        )
    return result


def evaluate(
    directory, budgets_file, output, *, checkpoint_stride=None, head_tile=4, time_block=16
):
    root, data = snapshot(directory)
    budgets = json.loads(Path(budgets_file).read_text())
    if (
        budgets["schema"] != "mamba2-mixed-budgets/v1"
        or budgets["source_commit"] != UPSTREAM
        or budgets["policy"] != POLICY
    ):
        raise ValueError("mixed calibration policy/revision mismatch")
    if budgets["snapshot_sha256"] != sha(root / "snapshot.json") or budgets[
        "reference_controls"
    ] != {"head_tile": head_tile, "time_block": time_block}:
        raise ValueError("mixed calibration data/reference controls differ")
    if [r["id"] for r in budgets["rows"]] != [r["id"] for r in data["rows"]]:
        raise ValueError("mixed calibrated row identities differ")
    rows = []
    array_count = 0
    variants = (
        "mps_matrix",
        "mps_row_prefix_native",
        "mlx_metal",
        "mlx_native",
        "mlx_float32",
    )
    for row, cal in zip(data["rows"], budgets["rows"]):
        entry = {"id": row["id"], "dtype": row["dtype"], "kind": row["kind"], "shape": row["shape"]}
        if cal["status"] != "calibrated":
            rows.append(
                {**entry, "status": "pending", "reason": "no frozen budget for this pending row"}
            )
            continue
        tensors, inputs, _meta, worker, opts = load_row(root, row)
        array_count += len(tensors)
        if cal["archive_sha256"] != row["archive_sha256"] or cal["fixture_manifest_sha256"] != sha(
            root / row["fixture"] / "manifest.json"
        ):
            raise ValueError("mixed fixture changed since calibration")
        refs = tiled_ssd_vjp(
            inputs,
            tensors["effective_cotangent_y_cuda"],
            tensors["cotangent_final_state"].to(tensors["final_state_cuda"].dtype),
            head_tile=head_tile,
            time_block=time_block,
            **opts,
        )
        for name, value in refs.items():
            if metrics(tensors[name + "_cuda"], value) != cal["tensors"][name]["cuda_error"]:
                raise ValueError("mixed FP64 reference changed after budget freeze")
        q = checkpoint_stride or row["shape"]["Q"]
        outcomes = {}
        for variant in variants:
            try:
                actual = apple_values(variant, inputs, tensors, opts, q)
                comparisons = {}
                for name, reference in refs.items():
                    spec = cal["tensors"][name]
                    value = actual[name]
                    error = metrics(value, reference)
                    dtype = str(value.dtype).removeprefix("torch.")
                    passed = dtype == spec["logical_dtype"] and all(
                        error[m] <= spec["budget"][m] for m in error
                    )
                    comparisons[name] = {
                        "logical_dtype": dtype,
                        "expected_dtype": spec["logical_dtype"],
                        "error": error,
                        "budget": spec["budget"],
                        "vs_cuda": metrics(value, tensors[name + "_cuda"]),
                        "raw_loss_error": metrics(value, tensors[name + "_cpu_fp64"]),
                        "passed": passed,
                        "factor1_sensitivity_pass": all(
                            error[m] <= max(spec["rounding_floor"][m], spec["cuda_error"][m])
                            for m in error
                        ),
                    }
                outcomes[variant] = {
                    "status": "passed"
                    if all(c["passed"] for c in comparisons.values())
                    else "failed",
                    "comparisons": comparisons,
                }
            except NotImplementedError as exc:
                outcomes[variant] = {"status": "unsupported", "reason": str(exc)}
            except (RuntimeError, ValueError, SyntaxError) as exc:
                outcomes[variant] = {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "reason": str(exc),
                }
            if variant in {"mps_matrix", "mps_row_prefix_native"}:
                torch.mps.empty_cache()
            else:
                import mlx.core as mx

                mx.clear_cache()
        rows.append(
            {
                **entry,
                "status": "evaluated",
                "checkpoint_stride": q,
                "worker_status": worker["status"],
                "variants": outcomes,
            }
        )
        print(
            json.dumps(
                {"evaluated": row["id"], "variants": {k: v["status"] for k, v in outcomes.items()}}
            ),
            flush=True,
        )
    report = {
        "schema": "mamba2-mixed-apple-evaluation/v1",
        "source_commit": UPSTREAM,
        "budgets_sha256": sha(budgets_file),
        "snapshot_sha256": sha(root / "snapshot.json"),
        "source_sha256": {
            str(p): sha(p)
            for p in Path(__file__).parent.rglob("*")
            if p.is_file() and p.suffix in {".py", ".metal"} and not p.name.startswith("._")
        },
        "arrays_verified": array_count,
        "device_cache_policy": "release process-owned caches between validation variants",
        "rows": rows,
        "counts": {
            "declared": len(rows),
            "evaluated": sum(r["status"] == "evaluated" for r in rows),
            "pending": sum(r["status"] == "pending" for r in rows),
        },
        "variant_counts": {
            v: {
                s: sum(r["status"] == "evaluated" and r["variants"][v]["status"] == s for r in rows)
                for s in ("passed", "failed", "unsupported")
            }
            for v in variants
        },
        "limitations": [
            "Streamed diagnostic snapshot; all pending rows retained.",
            "No performance, peak memory or full-model claim.",
            "MPS uses FP32 intermediates; default CUDA rounds selected internal states/operands.",
        ],
    }
    write_new(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "counts": report["counts"],
                "variants": report["variant_counts"],
            }
        ),
        flush=True,
    )


POLICY = {
    "primary_reference": "FP64 operator VJP with exported effective output cotangent",
    "worker_reference": "raw-loss FP64 verified independently and CUDA errors retained",
    "budget": "per-row/per-tensor max(logical-dtype rounding floor,2*CUDA error)",
    "metrics": ["max_abs", "normalized_rms"],
    "margin": 2,
    "no_candidate_inputs": True,
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    p.add_argument("--output", required=True)
    p.add_argument("--head-tile", type=int, default=4)
    p.add_argument("--time-block", type=int, default=16)
    p.add_argument("--previous-budgets")
    p.add_argument("--budgets", help="Evaluate Apple variants using an already frozen calibration")
    p.add_argument(
        "--checkpoint-stride", type=int, help="Apple chunk; defaults to each source row chunk"
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    if min(args.head_tile, args.time_block) < 1:
        p.error("reference tiles must be positive")
    if args.budgets:
        if args.previous_budgets:
            p.error("previous-budgets is calibration-only")
        if args.checkpoint_stride is not None and (
            args.checkpoint_stride < 8 or args.checkpoint_stride % 8
        ):
            p.error("matrix checkpoint stride must be divisible by 8")
        evaluate(
            args.directory,
            args.budgets,
            args.output,
            checkpoint_stride=args.checkpoint_stride,
            head_tile=args.head_tile,
            time_block=args.time_block,
        )
    else:
        if args.checkpoint_stride is not None:
            p.error("checkpoint-stride is evaluation-only")
        calibrate(
            args.directory,
            args.output,
            head_tile=args.head_tile,
            time_block=args.time_block,
            previous_budgets=args.previous_budgets,
        )


if __name__ == "__main__":
    main()

