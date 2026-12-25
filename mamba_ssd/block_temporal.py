import argparse
from pathlib import Path

import torch

from .block_reference import load_inputs
from .block_validation import POLICY as PRIMARY_POLICY
from .block_validation import comparison_keys, context, cuda_values, metrics, read, reference_values
from .experiments import write_new
from .fixtures import file_sha
from .workloads import UPSTREAM

POLICY = {
    "axis": 1,
    "margin": 2,
    "budget": "max(logical-dtype rounding floor,2*CUDA error) at every position",
    "candidate_inputs": False,
}


def sequence_keys(row):
    return (
        ("y_cuda", "grad_hidden_cuda")
        if row["kind"] == "train"
        else ("prefill_y_cuda", "step_y_cuda", "conv_state_history_cuda", "ssm_state_history_cuda")
    )


def requires_temporal(declarations, calibrated_rows):
    return any(
        cal["status"] == "calibrated" and (row["kind"] == "decode" or row["length"] > 1)
        for row, cal in zip(declarations, calibrated_rows)
    )


def position_bounds(cuda, ideal):
    if cuda.shape != ideal.shape or ideal.ndim < 2 or ideal.shape[1] < 1:
        raise ValueError("per-position shape/time axis mismatch")
    positions = []
    for index in range(ideal.shape[1]):
        expected = ideal.select(1, index)
        error = metrics(cuda.select(1, index), expected)
        floor = metrics(expected.to(cuda.dtype), expected)
        positions.append(
            {
                "index": index,
                "cuda_error": error,
                "rounding_floor": floor,
                "budget": {k: max(floor[k], 2 * error[k]) for k in error},
            }
        )
    return {
        "axis": 1,
        "logical_dtype": str(cuda.dtype).removeprefix("torch."),
        "positions": positions,
    }


def score_positions(actual, ideal, bounds):
    if (
        actual.shape != ideal.shape
        or bounds["axis"] != 1
        or len(bounds["positions"]) != ideal.shape[1]
    ):
        raise ValueError("per-position candidate shape/count mismatch")
    result = []
    for index, spec in enumerate(bounds["positions"]):
        if spec["index"] != index:
            raise ValueError("per-position index order mismatch")
        error = metrics(actual.select(1, index), ideal.select(1, index))
        result.append(
            {
                "index": index,
                "error": error,
                "budget": spec["budget"],
                "passed": str(actual.dtype).removeprefix("torch.") == bounds["logical_dtype"]
                and all(error[k] <= spec["budget"][k] for k in error),
                "factor1_sensitivity_pass": all(
                    error[k] <= max(spec["rounding_floor"][k], spec["cuda_error"][k]) for k in error
                ),
            }
        )
    return result


def primary_identity(primary, data):
    if (
        primary["schema"] != "mamba2-block-budgets/v1"
        or primary["source_commit"] != UPSTREAM
        or primary["policy"] != PRIMARY_POLICY
    ):
        raise ValueError("temporal primary budget policy/source mismatch")
    if any(
        primary[k] != data[k]
        for k in ("input_manifest_sha256", "reference_manifest_sha256", "producer_code_sha256")
    ):
        raise ValueError("temporal primary input/reference/producer identity mismatch")
    if [r["id"] for r in primary["rows"]] != [r["id"] for r in data["rows"]]:
        raise ValueError("temporal primary row identities differ")
    if any(
        (r["status"] == "calibrated") != (s["snapshot_status"] == "available")
        for r, s in zip(primary["rows"], data["rows"])
    ):
        raise ValueError("temporal primary/snapshot availability differs")


def calibrate_temporal(
    directory, input_directory, reference_directory, primary_file, output, *, previous_budgets=None
):
    root, data, declarations, references = context(directory, input_directory, reference_directory)
    primary = read(primary_file)
    primary_identity(primary, data)
    if primary["snapshot_sha256"] != file_sha(root / "block_snapshot.json"):
        raise ValueError("temporal primary snapshot checksum mismatch")
    previous = read(previous_budgets) if previous_budgets else None
    if previous and (
        previous["schema"] != "mamba2-block-position-budgets/v1"
        or previous["source_commit"] != UPSTREAM
        or previous["policy"] != POLICY
        or any(
            previous[k] != data[k] for k in ("input_manifest_sha256", "reference_manifest_sha256")
        )
    ):
        raise ValueError("cannot extend different temporal policy/source/inputs/references")
    rows, position_count = [], 0
    for row, declaration, ref, cal in zip(
        data["rows"], declarations["rows"], references["rows"], primary["rows"]
    ):
        entry = {"id": row["id"], "kind": declaration["kind"], "dtype": declaration["dtype"]}
        if cal["status"] != "calibrated":
            rows.append({**entry, "status": "pending"})
            continue
        inputs = load_inputs(Path(input_directory), declaration)
        ideal = reference_values(Path(reference_directory), ref, declaration)
        cuda = cuda_values(root, row, declaration, inputs, ideal)
        if row["archive_sha256"] != cal["archive_sha256"]:
            raise ValueError("temporal CUDA archive differs from primary calibration")
        keys = comparison_keys(declaration)
        tensors = {
            name: position_bounds(cuda[name], ideal[keys[name]])
            for name in sequence_keys(declaration)
        }
        position_count += sum(len(s["positions"]) for s in tensors.values())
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
                raise ValueError("existing per-position budget changed")
        rows.append(entry)
    if previous and not {r["id"] for r in previous["rows"] if r["status"] == "calibrated"} <= {
        r["id"] for r in rows if r["status"] == "calibrated"
    }:
        raise ValueError("temporal extension lost a calibrated row")
    report = {
        "schema": "mamba2-block-position-budgets/v1",
        "source_commit": UPSTREAM,
        "policy": POLICY,
        "snapshot_sha256": file_sha(root / "block_snapshot.json"),
        "primary_budgets_sha256": file_sha(primary_file),
        **{k: data[k] for k in ("input_manifest_sha256", "reference_manifest_sha256")},
        "rows": rows,
        "positions_calibrated": position_count,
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


def load_temporal(path, data, primary_file, primary):
    document = read(path)
    primary_identity(primary, data)
    if (
        document["schema"] != "mamba2-block-position-budgets/v1"
        or document["source_commit"] != UPSTREAM
        or document["policy"] != POLICY
    ):
        raise ValueError("unexpected per-position budget schema/source/policy")
    if (
        document["primary_budgets_sha256"] != file_sha(primary_file)
        or document["snapshot_sha256"] != primary["snapshot_sha256"]
        or any(
            document[k] != data[k] for k in ("input_manifest_sha256", "reference_manifest_sha256")
        )
    ):
        raise ValueError("per-position primary/snapshot/input/reference checksum mismatch")
    if [r["id"] for r in document["rows"]] != [r["id"] for r in primary["rows"]] or any(
        r["status"] != p["status"] for r, p in zip(document["rows"], primary["rows"])
    ):
        raise ValueError("per-position row identity/availability mismatch")
    counts = {
        "declared": len(document["rows"]),
        "calibrated": sum(r["status"] == "calibrated" for r in document["rows"]),
        "pending": sum(r["status"] == "pending" for r in document["rows"]),
    }
    total = sum(
        len(s["positions"])
        for r in document["rows"]
        if r["status"] == "calibrated"
        for s in r["tensors"].values()
    )
    if document["counts"] != counts or document["positions_calibrated"] != total:
        raise ValueError("per-position counts do not reconcile")
    return document


def verify_temporal_row(entry, declaration, cuda, ideal, archive_sha256):
    if (
        entry["status"] != "calibrated"
        or entry["id"] != declaration["id"]
        or entry["archive_sha256"] != archive_sha256
    ):
        raise ValueError("per-position row/archive identity differs")
    keys = comparison_keys(declaration)
    expected = {
        name: position_bounds(cuda[name], ideal[keys[name]]) for name in sequence_keys(declaration)
    }
    if entry["tensors"] != expected:
        raise ValueError("frozen per-position calibration values changed")
    return entry["tensors"]


def score_temporal_row(actual, ideal, declaration, tensors):
    keys = comparison_keys(declaration)
    return {
        name: score_positions(actual[name], ideal[keys[name]], bounds)
        for name, bounds in tensors.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--primary-budgets", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--previous-budgets")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = calibrate_temporal(
        args.directory,
        args.inputs,
        args.references,
        args.primary_budgets,
        args.output,
        previous_budgets=args.previous_budgets,
    )
    print(report["counts"], "positions", report["positions_calibrated"])


if __name__ == "__main__":
    main()

