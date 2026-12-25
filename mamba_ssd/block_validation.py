import argparse
import json
from pathlib import Path

import torch

from .block_reference import load_inputs
from .cuda_validation import error_metrics
from .experiments import write_new
from .fixtures import file_sha, load_fixture
from .workloads import UPSTREAM

BRANCH = {
    "causal_conv1d_fn": None,
    "causal_conv1d_update": None,
    "use_mem_eff_path": False,
    "rmsnorm": True,
    "norm_before_gate": False,
    "dt_limit": [0.0, "inf"],
    "layer_idx": 0,
}
POLICY = {
    "reference": "frozen independent ideal FP64 block; effective-VJP gradients, raw-loss scalar",
    "budget": "per-row/per-tensor max(logical-dtype floor,2*CUDA error)",
    "metrics": ["max_abs", "normalized_rms"],
    "margin": 2,
    "candidate_inputs": False,
    "cuda_accuracy_review": "required before release; calibration alone is not correctness",
}


def read(path):
    return json.loads(Path(path).read_text())


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("block fixture path escapes snapshot")
    return path


def metrics(actual, expected):
    return error_metrics(
        actual.detach().cpu().double().numpy(), expected.detach().cpu().double().numpy()
    )


def identical(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    storage = []
    for value in (actual, expected):
        value = value.contiguous().reshape(-1)
        if value.stride(0) != 1:
            value = value.clone(memory_format=torch.contiguous_format)
        storage.append(value.view(torch.uint8))
    return torch.equal(*storage)


def comparison_keys(row):
    if row["kind"] == "train":
        return {
            "y_cuda": "y_fp64",
            "loss_cuda": "loss_raw_fp64",
            **{
                "grad_" + k + "_cuda": "grad_" + k + "_fp64"
                for k in ("hidden", *row["parameter_names"])
            },
        }
    return {
        k + "_cuda": k + "_fp64"
        for k in (
            "prefill_y",
            "prefill_conv_state",
            "prefill_ssm_state",
            "step_y",
            "conv_state_history",
            "ssm_state_history",
        )
    }


def reference_values(directory, receipt, declaration):
    path = inside(directory, receipt["fixture"])
    if (
        file_sha(path / "manifest.json") != receipt["fixture_manifest_sha256"]
        or file_sha(path / "tensors.npz") != receipt["archive_sha256"]
    ):
        raise ValueError("block FP64 reference checksum mismatch")
    values, meta = load_fixture(path)
    if (
        meta["id"] != declaration["id"]
        or meta["parameter_names"] != declaration["parameter_names"]
        or meta["source_commit"] != UPSTREAM
    ):
        raise ValueError("block FP64 reference identity mismatch")
    if len(values) != receipt["tensor_count"] or not all(
        torch.isfinite(v).all() for v in values.values()
    ):
        raise ValueError("block FP64 reference count/nonfinite mismatch")
    return values


def cuda_values(root, row, declaration, inputs, refs):
    path = inside(root, row["fixture"])
    if (
        file_sha(path / "manifest.json") != row["fixture_manifest_sha256"]
        or file_sha(path / "tensors.npz") != row["archive_sha256"]
        or file_sha(path / "result.json") != row["result_sha256"]
    ):
        raise ValueError("block CUDA archive/receipt checksum mismatch")
    values, meta = load_fixture(path)
    worker = read(path / "result.json")
    if (
        meta["original_row"] != declaration
        or meta["source_commit"] != UPSTREAM
        or meta["branch"] != BRANCH
    ):
        raise ValueError("block CUDA identity/branch mismatch")
    if (
        worker["id"] != declaration["id"]
        or worker["status"] != "passed"
        or any(
            worker["stages"][k] != "passed"
            for k in ("input", "load", "cuda", "archive", "verification")
        )
    ):
        raise ValueError("block CUDA stages are incomplete")
    if (
        not worker["weights_unchanged"]
        or worker["parameter_load"]["count"] != 8
        or not worker["parameter_load"]["all_exact_bytes"]
    ):
        raise ValueError("block CUDA parameter load/immutability mismatch")
    for name, value in inputs.items():
        if name not in values or not identical(values[name], value):
            raise ValueError("block CUDA shared input bits/dtype mismatch: " + name)
    keys = comparison_keys(declaration)
    extra = {"effective_output_cotangent_cuda"} if declaration["kind"] == "train" else set()
    if set(values) != set(inputs) | set(keys) | extra:
        raise ValueError("block CUDA output/gradient set mismatch")
    for name, reference in keys.items():
        dtype = (
            inputs[name.removeprefix("grad_").removesuffix("_cuda")].dtype
            if name.startswith("grad_")
            else (torch.float32 if name == "loss_cuda" else inputs["hidden"].dtype)
        )
        if values[name].shape != refs[reference].shape or values[name].dtype != dtype:
            raise ValueError("block CUDA output shape/dtype mismatch: " + name)
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite block CUDA archive")
    if declaration["kind"] == "train":
        effective = inputs["raw_output_cotangent"].to(inputs["hidden"].dtype)
        if not identical(values["effective_output_cotangent_cuda"], effective) or not identical(
            refs["effective_output_cotangent"], effective
        ):
            raise ValueError("block CUDA effective cotangent bits/dtype mismatch")
        if (
            worker["gradients"] != 9
            or not worker["cotangent_hook_exact_cast"]
            or any(worker["stages"][k] != "passed" for k in ("forward", "backward"))
        ):
            raise ValueError("block CUDA training gradient contract mismatch")
    elif worker["decode_steps"] != declaration["updates"] or any(
        worker["stages"][k] != "passed" for k in ("prefill", "decode")
    ):
        raise ValueError("block CUDA decode history incomplete")
    return values


def context(directory, input_directory, reference_directory):
    root, inputs, refs = Path(directory), Path(input_directory), Path(reference_directory)
    data = read(root / "block_snapshot.json")
    declaration = read(inputs / "input_manifest.json")
    reference = read(refs / "reference_manifest.json")
    if data["schema"] != "mamba2-block-cuda-snapshot/v1" or data["source_commit"] != UPSTREAM:
        raise ValueError("unexpected block snapshot schema/source")
    if (
        declaration["schema"] != "mamba2-block-inputs/v1"
        or declaration["source_commit"] != UPSTREAM
        or reference["schema"] != "mamba2-block-FP64-references/v1"
        or reference["source_commit"] != UPSTREAM
    ):
        raise ValueError("block declaration/reference schema or source revision differs")
    if data["input_manifest_sha256"] != file_sha(inputs / "input_manifest.json") or data[
        "reference_manifest_sha256"
    ] != file_sha(refs / "reference_manifest.json"):
        raise ValueError("block snapshot inputs/reference manifest checksum mismatch")
    ids = [r["id"] for r in declaration["rows"]]
    if (
        ids != [r["id"] for r in data["rows"]]
        or ids != [r["id"] for r in reference["rows"]]
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("block snapshot/reference declarations differ")
    if (
        reference["counts"] != {"declared": len(ids), "passed": len(ids), "failed": 0}
        or reference["input_manifest_sha256"] != data["input_manifest_sha256"]
    ):
        raise ValueError("block independent references incomplete or differently initialized")
    for name, digest in reference["source_sha256"].items():
        if file_sha(inside(refs / "executed_sources", name)) != digest:
            raise ValueError("block executed FP64 source checksum mismatch")
    for name, digest in data["producer_files_sha256"].items():
        if file_sha(inside(root, name)) != digest:
            raise ValueError("block CUDA producer checksum mismatch")
    observations = [
        name
        for name in data["producer_files_sha256"]
        if Path(name).name.startswith("parent-observation-")
    ]
    if len(observations) != 1:
        raise ValueError("block snapshot requires one archived observation")
    observation = read(root / observations[0])
    run = Path(observations[0]).parent
    expected_rows = [
        {**r, "fixture": str(run / r["id"]) if r["snapshot_status"] == "available" else None}
        for r in observation["rows"]
    ]
    counts = {
        "declared": len(ids),
        "available": sum(r["snapshot_status"] == "available" for r in data["rows"]),
        "pending_at_snapshot": sum(
            r["snapshot_status"] == "pending_at_snapshot" for r in data["rows"]
        ),
    }
    if (
        data["rows"] != expected_rows
        or data["counts"] != counts
        or observation["counts"] != counts
        or counts["declared"] != counts["available"] + counts["pending_at_snapshot"]
    ):
        raise ValueError("block snapshot counts/rows differ from archived observation")
    before = read(root / run / "source_before.json")
    if (
        observation["source_files"] != {k: v["sha256"] for k, v in before["files"].items()}
        or data["source_files_verified"] != len(before["files"])
        or observation["producer_files"] != data["producer_code_sha256"]
    ):
        raise ValueError("block snapshot source/producer observation differs")
    return root, data, declaration, reference


def make_snapshot(
    directory, input_directory, reference_directory, *, observation_file, trusted_source_receipt
):
    root, inputs, refs = Path(directory), Path(input_directory), Path(reference_directory)
    if (root / "block_snapshot.json").exists():
        raise FileExistsError(root / "block_snapshot.json")
    observed = read(inside(root, observation_file))
    run = Path(observation_file).parent
    original = read(inputs / "input_manifest.json")
    reference = read(refs / "reference_manifest.json")
    before = read(root / run / "source_before.json")
    trusted = read(trusted_source_receipt)
    expected = {k: v["sha256"] for k, v in trusted["files"].items()}
    if (
        trusted["commit"] != UPSTREAM
        or before["commit"] != UPSTREAM
        or len(expected) != 107
        or expected != {k: v["sha256"] for k, v in before["files"].items()}
        or expected != observed["source_files"]
        or not observed["source_matches_before"]
    ):
        raise ValueError("block original/current/trusted source hashes differ")
    if observed["commit"] != UPSTREAM or observed["schema"] != "mamba2-block-parent-observation/v1":
        raise ValueError("unexpected block CUDA observation")
    if (
        observed["input_manifest_sha256"] != file_sha(inputs / "input_manifest.json")
        or file_sha(root / run / "input_manifest_frozen.json") != observed["input_manifest_sha256"]
        or read(root / run / "declared_manifest.json")["rows"] != original["rows"]
    ):
        raise ValueError("block original CUDA declaration differs")
    if [r["id"] for r in observed["rows"]] != [r["id"] for r in original["rows"]]:
        raise ValueError("block CUDA observation lost/reordered identities")
    producer = read(root / run / "executed_code_hashes.json")
    if producer != observed["producer_files"] or not observed["producer_matches_executed"]:
        raise ValueError("block executed CUDA producer hashes differ")
    runtime = read(root / run / "runtime_bindings.json")
    if (
        runtime["controlled_branch"] != BRANCH
        or read(root / run / "contract.json")["branch"] != BRANCH
        or not all(
            runtime[k]
            for k in ("model_real", "ssd_real", "rmsnorm_real", "selective_state_update_real")
        )
    ):
        raise ValueError("block runtime branch/operator mismatch")
    for binding in runtime["bindings"].values():
        relative = binding["file"].replace("\\", "/").split("/upstream/", 1)[-1]
        if expected.get(relative) != binding["sha256"]:
            raise ValueError("block runtime binding source checksum mismatch")
    math = read(root / run / "environment.json")["math"]
    if (
        math["matmul_precision"] != "highest"
        or math["matmul_tf32"]
        or math["cudnn_tf32"]
        or math["autocast"]
        or not math["deterministic"]
    ):
        raise ValueError("block CUDA math policy mismatch")
    counts = {
        "declared": len(original["rows"]),
        "available": sum(r["snapshot_status"] == "available" for r in observed["rows"]),
        "pending_at_snapshot": sum(
            r["snapshot_status"] == "pending_at_snapshot" for r in observed["rows"]
        ),
    }
    if (
        counts != observed["counts"]
        or counts["declared"] != counts["available"] + counts["pending_at_snapshot"]
    ):
        raise ValueError("block snapshot counts not reconciled")
    files = dict(producer)
    for name in (
        "executed_code_hashes.json",
        "source_before.json",
        "source_prior_comparison.json",
        "runtime_bindings.json",
        "environment.json",
        "input_sha_receipt.json",
    ):
        files[str(run / name)] = file_sha(root / run / name)
    files[observation_file] = file_sha(root / observation_file)
    for name, digest in files.items():
        if file_sha(inside(root, name)) != digest:
            raise ValueError("block CUDA producer checksum mismatch")
    rows, verified_inputs = [], 0
    for row, observation, ref in zip(original["rows"], observed["rows"], reference["rows"]):
        values = load_inputs(inputs, row)
        verified_inputs += len(values)
        entry = {
            **observation,
            "fixture": str(run / row["id"])
            if observation["snapshot_status"] == "available"
            else None,
        }
        if entry["snapshot_status"] == "available":
            oracle = reference_values(refs, ref, row)
            cuda_values(root, entry, row, values, oracle)
        rows.append(entry)
    data = {
        "schema": "mamba2-block-cuda-snapshot/v1",
        "source_commit": UPSTREAM,
        "input_manifest_sha256": file_sha(inputs / "input_manifest.json"),
        "reference_manifest_sha256": file_sha(refs / "reference_manifest.json"),
        "trusted_source_receipt_sha256": file_sha(trusted_source_receipt),
        "source_files_verified": len(expected),
        "producer_files_sha256": files,
        "producer_code_sha256": producer,
        "input_arrays_verified": verified_inputs,
        "rows": rows,
        "counts": counts,
        "limitations": [
            "Incremental block diagnostics; pending rows retained.",
            "Snapshot captures per-row block calibration state prior to full-model evaluation.",
        ],
    }
    write_new(root / "block_snapshot.json", data)
    context(root, inputs, refs)
    return data


def calibrate(directory, input_directory, reference_directory, output, *, previous_budgets=None):
    root, data, declarations, references = context(directory, input_directory, reference_directory)
    previous = read(previous_budgets) if previous_budgets else None
    if previous and (
        previous["schema"] != "mamba2-block-budgets/v1" or previous["source_commit"] != UPSTREAM
    ):
        raise ValueError("cannot extend block budget schema/source revision")
    if previous and any(
        previous[k] != v
        for k, v in (
            ("policy", POLICY),
            ("input_manifest_sha256", data["input_manifest_sha256"]),
            ("reference_manifest_sha256", data["reference_manifest_sha256"]),
            ("producer_code_sha256", data["producer_code_sha256"]),
        )
    ):
        raise ValueError(
            "cannot extend different block calibration policy/inputs/reference/producer"
        )
    rows, arrays = [], 0
    for row, declaration, ref in zip(data["rows"], declarations["rows"], references["rows"]):
        entry = {"id": row["id"], "kind": declaration["kind"], "dtype": declaration["dtype"]}
        if row["snapshot_status"] != "available":
            rows.append({**entry, "status": "pending"})
            continue
        inputs = load_inputs(Path(input_directory), declaration)
        oracle = reference_values(Path(reference_directory), ref, declaration)
        cuda = cuda_values(root, row, declaration, inputs, oracle)
        arrays += len(cuda)
        tensors = {}
        for name, ref_name in comparison_keys(declaration).items():
            observed = metrics(cuda[name], oracle[ref_name])
            floor = metrics(oracle[ref_name].to(cuda[name].dtype), oracle[ref_name])
            tensors[name] = {
                "logical_dtype": str(cuda[name].dtype).removeprefix("torch."),
                "cuda_error": observed,
                "rounding_floor": floor,
                "budget": {k: max(floor[k], 2 * observed[k]) for k in observed},
            }
        entry.update(status="calibrated", archive_sha256=row["archive_sha256"], tensors=tensors)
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
                old["tensors"] != tensors or old["archive_sha256"] != row["archive_sha256"]
            ):
                raise ValueError("existing block budget changed: " + row["id"])
        rows.append(entry)
    if previous and not {r["id"] for r in previous["rows"] if r["status"] == "calibrated"} <= {
        r["id"] for r in rows if r["status"] == "calibrated"
    }:
        raise ValueError("block calibration extension lost a prior row")
    report = {
        "schema": "mamba2-block-budgets/v1",
        "source_commit": UPSTREAM,
        "policy": POLICY,
        "snapshot_sha256": file_sha(root / "block_snapshot.json"),
        **{
            k: data[k]
            for k in ("input_manifest_sha256", "reference_manifest_sha256", "producer_code_sha256")
        },
        "rows": rows,
        "arrays_verified": arrays,
        "candidate_evaluated": False,
        "previous_budgets_sha256": file_sha(previous_budgets) if previous_budgets else None,
        "counts": {
            "declared": len(rows),
            "calibrated": sum(r["status"] == "calibrated" for r in rows),
            "pending": sum(r["status"] == "pending" for r in rows),
        },
    }
    write_new(output, report)
    return report


def apple_values(
    inputs, row, checkpoint_stride, *, norm_mode="native", ssd_reduction="deterministic_matrix"
):
    from .model import Mamba2Mixer

    model = Mamba2Mixer(**row["model_args"], dtype=inputs["hidden"].dtype)
    weights = {name: inputs[key] for key, name in row["parameter_names"].items()}
    model.load_state_dict(weights, strict=True)
    if any(not identical(value, weights[name]) for name, value in model.state_dict().items()):
        raise ValueError("Apple model parameter load changed dtype/bits")
    model = model.to("mps")
    options = {
        "conv_mode": "fallback",
        "state_precision": "model",
        "chunk_size": checkpoint_stride or row["model_args"]["chunk_size"],
    }
    if norm_mode != "native":
        options["norm_mode"] = norm_mode
    if ssd_reduction != "deterministic_matrix":
        options["ssd_reduction"] = ssd_reduction
    hidden = inputs["hidden"].to("mps")
    if row["kind"] == "train":
        hidden.requires_grad_()
        y = model(hidden, **options)
        incoming = []
        y.register_hook(lambda g: incoming.append(g.detach().cpu()))
        loss = (y.float() * inputs["raw_output_cotangent"].to("mps")).sum()
        named = dict(model.named_parameters())
        gradients = torch.autograd.grad(
            loss, (hidden, *(named[name] for name in row["parameter_names"].values()))
        )
        if len(incoming) != 1 or not identical(
            incoming[0], inputs["raw_output_cotangent"].to(y.dtype)
        ):
            raise ValueError("Apple incoming cotangent bits differ from CUDA contract")
        return {
            "y_cuda": y.detach().cpu(),
            "loss_cuda": loss.detach().cpu(),
            **{
                "grad_" + k + "_cuda": v.detach().cpu()
                for k, v in zip(("hidden", *row["parameter_names"]), gradients)
            },
        }
    with torch.no_grad():
        y, cache = model(hidden, return_cache=True, **options)
        result = {
            "prefill_y_cuda": y.cpu(),
            "prefill_conv_state_cuda": cache.conv_state.cpu(),
            "prefill_ssm_state_cuda": cache.ssm_state.cpu(),
        }
        outputs, conv, state = [], [], []
        steps = inputs["step_inputs"].to("mps")
        for i in range(row["updates"]):
            y, cache = model(steps[:, i : i + 1], cache=cache, return_cache=True, **options)
            outputs.append(y[:, 0].cpu())
            conv.append(cache.conv_state.cpu())
            state.append(cache.ssm_state.cpu())
        return {
            **result,
            "step_y_cuda": torch.stack(outputs, 1),
            "conv_state_history_cuda": torch.stack(conv, 1),
            "ssm_state_history_cuda": torch.stack(state, 1),
        }


def evaluate(
    directory,
    input_directory,
    reference_directory,
    budgets_file,
    output,
    *,
    checkpoint_stride=None,
    temporal_budgets=None,
    norm_mode="native",
    ssd_reduction="deterministic_matrix",
):
    if norm_mode not in {"native", "paired_fp32"}:
        raise ValueError("norm_mode must be native or paired_fp32")
    if ssd_reduction not in {"deterministic_matrix", "deterministic_parallel_time",
                             "deterministic_parallel_native", "deterministic_row_prefix_time",
                             "deterministic_row_prefix_native"}:
        raise ValueError("ssd_reduction must be deterministic_matrix, deterministic_parallel_time "
                         "or deterministic_parallel_native, deterministic_row_prefix_time "
                         "or deterministic_row_prefix_native")
    from .block_temporal import (
        load_temporal,
        requires_temporal,
        score_temporal_row,
        verify_temporal_row,
    )

    root, data, declarations, references = context(directory, input_directory, reference_directory)
    budgets = read(budgets_file)
    if (
        budgets["schema"] != "mamba2-block-budgets/v1"
        or budgets["policy"] != POLICY
        or budgets["snapshot_sha256"] != file_sha(root / "block_snapshot.json")
    ):
        raise ValueError("block frozen budget policy/snapshot mismatch")
    if budgets["source_commit"] != UPSTREAM or any(
        budgets[k] != data[k]
        for k in ("input_manifest_sha256", "reference_manifest_sha256", "producer_code_sha256")
    ):
        raise ValueError("block frozen budget source/input/reference/producer identity differs")
    if [r["id"] for r in budgets["rows"]] != [r["id"] for r in data["rows"]]:
        raise ValueError("block frozen budget identities differ")
    if not temporal_budgets and requires_temporal(declarations["rows"], budgets["rows"]):
        raise ValueError(
            "longer-sequence/decode evaluation requires independently frozen per-position budgets"
        )
    temporal = (
        load_temporal(temporal_budgets, data, budgets_file, budgets) if temporal_budgets else None
    )
    torch.set_float32_matmul_precision("highest")
    rows = []
    for row_index, (row, declaration, ref, cal) in enumerate(
        zip(data["rows"], declarations["rows"], references["rows"], budgets["rows"])
    ):
        entry = {"id": row["id"], "kind": declaration["kind"], "dtype": declaration["dtype"]}
        if cal["status"] != "calibrated":
            rows.append({**entry, "status": "pending"})
            continue
        inputs = load_inputs(Path(input_directory), declaration)
        oracle = reference_values(Path(reference_directory), ref, declaration)
        cuda = cuda_values(root, row, declaration, inputs, oracle)
        if row["archive_sha256"] != cal["archive_sha256"]:
            raise ValueError("block CUDA archive changed after budget freeze")
        for name, ref_name in comparison_keys(declaration).items():
            spec = cal["tensors"][name]
            observed, floor = (
                metrics(cuda[name], oracle[ref_name]),
                metrics(oracle[ref_name].to(cuda[name].dtype), oracle[ref_name]),
            )
            if (
                observed != spec["cuda_error"]
                or floor != spec["rounding_floor"]
                or spec["budget"] != {k: max(floor[k], 2 * observed[k]) for k in observed}
            ):
                raise ValueError("block frozen calibration values changed")
        position_tensors = (
            verify_temporal_row(
                temporal["rows"][row_index], declaration, cuda, oracle, row["archive_sha256"]
            )
            if temporal
            else None
        )
        try:
            with torch.autocast("mps", enabled=False):
                options = {"norm_mode": norm_mode} if norm_mode != "native" else {}
                if ssd_reduction != "deterministic_matrix":
                    options["ssd_reduction"] = ssd_reduction
                actual = apple_values(inputs, declaration, checkpoint_stride, **options)
            comparisons = {}
            for name, ref_name in comparison_keys(declaration).items():
                value, spec = actual[name], cal["tensors"][name]
                error = metrics(value, oracle[ref_name])
                dtype = str(value.dtype).removeprefix("torch.")
                comparisons[name] = {
                    "logical_dtype": dtype,
                    "error": error,
                    "budget": spec["budget"],
                    "vs_cuda": metrics(value, cuda[name]),
                    "passed": dtype == spec["logical_dtype"]
                    and all(error[k] <= spec["budget"][k] for k in error),
                    "factor1_sensitivity_pass": all(
                        error[k] <= max(spec["rounding_floor"][k], spec["cuda_error"][k])
                        for k in error
                    ),
                }
            temporal_comparisons = (
                score_temporal_row(actual, oracle, declaration, position_tensors)
                if position_tensors
                else {}
            )
            primary_pass = all(v["passed"] for v in comparisons.values())
            temporal_pass = all(
                p["passed"] for positions in temporal_comparisons.values() for p in positions
            )
            entry.update(
                status="passed" if primary_pass and temporal_pass else "failed",
                comparisons=comparisons,
                temporal_comparisons=temporal_comparisons,
            )
        except NotImplementedError as exc:
            entry.update(status="unsupported", reason=str(exc))
        except (RuntimeError, ValueError, SyntaxError) as exc:
            entry.update(status="failed", error_type=type(exc).__name__, reason=str(exc))
        torch.mps.empty_cache()
        rows.append(entry)
        print(json.dumps({"id": row["id"], "status": entry["status"]}), flush=True)
    report = {
        "schema": "mamba2-block-apple-evaluation/v1",
        "source_commit": UPSTREAM,
        "snapshot_sha256": file_sha(root / "block_snapshot.json"),
        "budgets_sha256": file_sha(budgets_file),
        "temporal_budgets_sha256": file_sha(temporal_budgets) if temporal_budgets else None,
        "temporal_counts": {
            "positions_calibrated": temporal["positions_calibrated"] if temporal else 0,
            "positions_compared": sum(
                len(positions)
                for r in rows
                for positions in r.get("temporal_comparisons", {}).values()
            ),
            "positions_failed": sum(
                not p["passed"]
                for r in rows
                for positions in r.get("temporal_comparisons", {}).values()
                for p in positions
            ),
        },
        "checkpoint_stride": checkpoint_stride,
        "conv_mode": "fallback",
        "state_precision": "model",
        "math": {"matmul_precision": torch.get_float32_matmul_precision(), "autocast": False},
        "rows": rows,
        "counts": {
            "declared": len(rows),
            **{
                s: sum(r["status"] == s for r in rows)
                for s in ("passed", "failed", "unsupported", "pending")
            },
        },
        "source_sha256": {
            str(p): file_sha(p)
            for p in Path(__file__).parent.rglob("*")
            if p.is_file() and p.suffix in {".py", ".metal", ".mm"} and not p.name.startswith("._")
        },
        "release_gate": "partial_block_diagnostics_not_release_or_full_model",
    }
    if norm_mode != "native":
        report["norm_mode"] = norm_mode
    if ssd_reduction != "deterministic_matrix":
        report["ssd_reduction"] = ssd_reduction
    write_new(output, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("snapshot", "calibrate", "evaluate"))
    p.add_argument("directory")
    p.add_argument("--inputs", required=True)
    p.add_argument("--references", required=True)
    p.add_argument("--observation-file")
    p.add_argument("--trusted-source")
    p.add_argument("--output")
    p.add_argument("--previous-budgets")
    p.add_argument("--budgets")
    p.add_argument("--temporal-budgets")
    p.add_argument("--checkpoint-stride", type=int)
    p.add_argument("--norm-mode", choices=("native", "paired_fp32"), default="native")
    p.add_argument("--ssd-reduction", choices=("deterministic_matrix", "deterministic_parallel_time",
                                             "deterministic_parallel_native", "deterministic_row_prefix_time",
                                             "deterministic_row_prefix_native"),
                   default="deterministic_matrix")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.mode == "snapshot":
        if not args.observation_file or not args.trusted_source:
            p.error("snapshot requires --observation-file and --trusted-source")
        report = make_snapshot(
            args.directory,
            args.inputs,
            args.references,
            observation_file=args.observation_file,
            trusted_source_receipt=args.trusted_source,
        )
    elif args.mode == "calibrate":
        if not args.output:
            p.error("calibrate requires --output")
        report = calibrate(
            args.directory,
            args.inputs,
            args.references,
            args.output,
            previous_budgets=args.previous_budgets,
        )
    else:
        if not args.budgets or not args.output:
            p.error("evaluate requires --budgets and --output")
        report = evaluate(
            args.directory,
            args.inputs,
            args.references,
            args.budgets,
            args.output,
            checkpoint_stride=args.checkpoint_stride,
            temporal_budgets=args.temporal_budgets,
            norm_mode=args.norm_mode,
            ssd_reduction=args.ssd_reduction,
        )
    print(json.dumps({"counts": report["counts"]}), flush=True)
    if report["counts"].get("failed", 0) or report["counts"].get("unsupported", 0):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

