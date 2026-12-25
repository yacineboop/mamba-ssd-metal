import json
import shutil
from pathlib import Path

import pytest
import torch

from mamba_ssd.block_reference import load_inputs
from mamba_ssd.block_temporal import (
    calibrate_temporal,
    position_bounds,
    requires_temporal,
    score_positions,
    verify_temporal_row,
)
from mamba_ssd.block_validation import (
    calibrate,
    context,
    cuda_values,
    evaluate,
    make_snapshot,
    reference_values,
)
from mamba_ssd.fixtures import file_sha, load_fixture, save_fixture

PROJECT = Path(__file__).resolve().parents[1]
INPUTS = PROJECT / "fixtures/cuda-block-inputs-20261113"
REFERENCES = PROJECT / "fixtures/block-fp64-reference-20261113-v2"
RAW = PROJECT / "fixtures/cuda-block-stream-20261113-v1"
TRUSTED = PROJECT / "fixtures/cuda-mixed-stream-20261113-v4/source_before.json"
OBSERVATION = "outputs/20261113T125441_279Z_block/parent-observation-stream-v1.json"


def copy_raw(tmp_path, name="raw"):
    if not all(p.exists() for p in (RAW, INPUTS, REFERENCES, TRUSTED)):
        pytest.skip("CUDA fixture archive not present")
    return Path(
        shutil.copytree(RAW, tmp_path / name, ignore=shutil.ignore_patterns("block_snapshot.json"))
    )


def prepare(root):
    return make_snapshot(
        root, INPUTS, REFERENCES, observation_file=OBSERVATION, trusted_source_receipt=TRUSTED
    )


def test_real_cuda_snapshot_calibrates_four_and_retains_all_pending(tmp_path):
    root = copy_raw(tmp_path)
    snapshot = prepare(root)
    assert snapshot["counts"] == {"declared": 39, "available": 4, "pending_at_snapshot": 35}
    assert snapshot["input_arrays_verified"] == 390
    report = calibrate(root, INPUTS, REFERENCES, tmp_path / "budgets.json")
    assert report["counts"] == {"declared": 39, "calibrated": 4, "pending": 35}
    assert report["arrays_verified"] == 88
    assert sum(len(r.get("tensors", {})) for r in report["rows"]) == 44
    assert report["candidate_evaluated"] is False
    row = next(
        r for r in report["rows"] if r["status"] == "calibrated" and r["dtype"] == "bfloat16"
    )
    assert row["tensors"]["grad_parameter_2_cuda"]["logical_dtype"] == "float32"
    assert row["tensors"]["grad_hidden_cuda"]["logical_dtype"] == "bfloat16"
    with pytest.raises(FileExistsError):
        prepare(root)


def test_budget_extension_keeps_existing_literal_values(tmp_path):
    partial = copy_raw(tmp_path, "one")
    path = partial / OBSERVATION
    observation = json.loads(path.read_text())
    seen = False
    for row in observation["rows"]:
        if row["snapshot_status"] == "available":
            if seen:
                row["snapshot_status"] = "pending_at_snapshot"
            seen = True
    observation["counts"] = {"declared": 39, "available": 1, "pending_at_snapshot": 38}
    path.write_text(json.dumps(observation))
    prepare(partial)
    first = calibrate(partial, INPUTS, REFERENCES, tmp_path / "first.json")
    full = copy_raw(tmp_path, "four")
    prepare(full)
    second = calibrate(
        full, INPUTS, REFERENCES, tmp_path / "second.json", previous_budgets=tmp_path / "first.json"
    )
    prior = next(r for r in first["rows"] if r["status"] == "calibrated")
    current = next(r for r in second["rows"] if r["id"] == prior["id"])
    assert prior["tensors"] == current["tensors"]
    assert prior["archive_sha256"] == current["archive_sha256"]
    assert second["counts"]["calibrated"] == 4


def test_corrupted_cuda_archive_is_rejected(tmp_path):
    root = copy_raw(tmp_path)
    data = json.loads((root / OBSERVATION).read_text())
    row = next(r for r in data["rows"] if r["snapshot_status"] == "available")
    path = root / Path(OBSERVATION).parent / row["id"] / "tensors.npz"
    path.write_bytes(b"corrupt CUDA archive")
    with pytest.raises(ValueError, match="checksum"):
        prepare(root)


def test_snapshot_counts_cannot_detach_from_archived_observation(tmp_path):
    root = copy_raw(tmp_path)
    prepare(root)
    path = root / "block_snapshot.json"
    data = json.loads(path.read_text())
    data["counts"]["available"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="counts|observation"):
        calibrate(root, INPUTS, REFERENCES, tmp_path / "budgets.json")


def test_previous_budget_revision_must_match(tmp_path):
    root = copy_raw(tmp_path)
    prepare(root)
    previous = calibrate(root, INPUTS, REFERENCES, tmp_path / "first.json")
    previous["source_commit"] = "wrong revision"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match="revision|source|policy"):
        calibrate(root, INPUTS, REFERENCES, tmp_path / "second.json", previous_budgets=path)


def test_real_fp16_cuda_fallback_rounding_boundary_matches_model_silu_input(monkeypatch):
    from torch.nn import functional as F

    from mamba_ssd.block_validation import identical
    from mamba_ssd.model import Mamba2Mixer

    directory = (
        PROJECT
        / "fixtures/cuda-block-stages-complete-20261113-v1/attempt_004/tiny_train_B2_T1_D32_N5_P16_G1_float16"
    )
    if not directory.exists():
        pytest.skip("CUDA fixture archive not present")
    values, metadata = load_fixture(directory)
    row = metadata["original_row"]
    model = Mamba2Mixer(**row["model_args"], dtype=torch.float16).to("mps")
    model.load_state_dict({name: values[key] for key, name in row["parameter_names"].items()})
    observed = []
    original = F.silu

    def observe(value, *args, **kwargs):
        observed.append(value.detach().cpu())
        return original(value, *args, **kwargs)

    monkeypatch.setattr(F, "silu", observe)
    with torch.no_grad():
        model(values["hidden"].to("mps"), conv_mode="fallback")
    assert len(observed) == 2
    expected = values["stage_conv_full_preactivation_cuda"][:, :, : row["length"]]
    assert identical(observed[0], expected), "CUDA FP16 fallback rounds convolution before bias"


def test_per_position_gate_catches_early_error_hidden_by_global_budget():
    from mamba_ssd.block_validation import metrics

    ideal = torch.ones(2, 3, 4, dtype=torch.float64)
    cuda = ideal.float()
    cuda[:, 2] += 0.1
    candidate = ideal.float()
    candidate[:, 0] += 0.15
    observed, actual = metrics(cuda, ideal), metrics(candidate, ideal)
    assert all(actual[k] <= 2 * observed[k] for k in observed)
    positions = score_positions(candidate, ideal, position_bounds(cuda, ideal))
    assert [p["passed"] for p in positions] == [False, True, True]


def test_real_t1_position_budgets_equal_primary_without_changing_it(tmp_path):
    root = copy_raw(tmp_path)
    prepare(root)
    primary_path = tmp_path / "primary.json"
    primary = calibrate(root, INPUTS, REFERENCES, primary_path)
    before = file_sha(primary_path)
    report = calibrate_temporal(root, INPUTS, REFERENCES, primary_path, tmp_path / "temporal.json")
    assert report["counts"] == {"declared": 39, "calibrated": 4, "pending": 35}
    assert report["positions_calibrated"] == 8
    assert report["candidate_evaluated"] is False
    assert report["primary_budgets_sha256"] == before == file_sha(primary_path)
    for row, old in zip(report["rows"], primary["rows"]):
        if row["status"] != "calibrated":
            continue
        assert set(row["tensors"]) == {"y_cuda", "grad_hidden_cuda"}
        for name, spec in row["tensors"].items():
            assert len(spec["positions"]) == 1
            for key in ("cuda_error", "rounding_floor", "budget"):
                assert spec["positions"][0][key] == old["tensors"][name][key]


def test_longer_and_decode_cases_require_temporal_budgets():
    calibrated, pending = [{"status": "calibrated"}], [{"status": "pending"}]
    assert not requires_temporal([{"kind": "train", "length": 1}], calibrated)
    assert requires_temporal([{"kind": "train", "length": 7}], calibrated)
    assert requires_temporal([{"kind": "decode", "length": 1}], calibrated)
    assert not requires_temporal([{"kind": "decode", "length": 7}], pending)


def test_changed_temporal_primary_identity_rejected_at_evaluation(tmp_path):
    root = copy_raw(tmp_path)
    prepare(root)
    primary_path, temporal_path = tmp_path / "primary.json", tmp_path / "temporal.json"
    calibrate(root, INPUTS, REFERENCES, primary_path)
    temporal = calibrate_temporal(root, INPUTS, REFERENCES, primary_path, temporal_path)
    temporal["primary_budgets_sha256"] = "wrong"
    invalid = tmp_path / "invalid-temporal.json"
    invalid.write_text(json.dumps(temporal))
    with pytest.raises(ValueError, match="checksum"):
        evaluate(
            root,
            INPUTS,
            REFERENCES,
            primary_path,
            tmp_path / "never-written.json",
            temporal_budgets=invalid,
        )
    assert not (tmp_path / "never-written.json").exists()


def test_changed_position_budget_rejected_against_real_cuda_reference(tmp_path):
    root = copy_raw(tmp_path)
    prepare(root)
    primary_path = tmp_path / "primary.json"
    calibrate(root, INPUTS, REFERENCES, primary_path)
    temporal = calibrate_temporal(
        root, INPUTS, REFERENCES, primary_path, tmp_path / "temporal.json"
    )
    _root, snapshot, declarations, refs = context(root, INPUTS, REFERENCES)
    row, declaration, ref = snapshot["rows"][0], declarations["rows"][0], refs["rows"][0]
    entry = temporal["rows"][0]
    entry["tensors"]["y_cuda"]["positions"][0]["budget"]["max_abs"] += 1.0
    inputs = load_inputs(INPUTS, declaration)
    ideal = reference_values(REFERENCES, ref, declaration)
    cuda = cuda_values(root, row, declaration, inputs, ideal)
    with pytest.raises(ValueError, match="calibration values changed"):
        verify_temporal_row(entry, declaration, cuda, ideal, row["archive_sha256"])


@pytest.mark.parametrize("mutation", ["D_gradient_dtype", "effective_cotangent"])
def test_checksum_valid_invalid_cuda_contract_is_rejected(tmp_path, mutation):
    root = copy_raw(tmp_path)
    observation_path = root / OBSERVATION
    observation = json.loads(observation_path.read_text())
    row = next(r for r in observation["rows"] if r["snapshot_status"] == "available")
    directory = root / Path(OBSERVATION).parent / row["id"]
    values, metadata = load_fixture(directory)
    if mutation == "D_gradient_dtype":
        values["grad_parameter_2_cuda"] = values["grad_parameter_2_cuda"].half()
    else:
        values["effective_output_cotangent_cuda"].flatten()[0] += 0.125
    replacement = tmp_path / "replacement"
    save_fixture(replacement, values, metadata)
    for name in ("manifest.json", "tensors.npz"):
        shutil.copyfile(replacement / name, directory / name)
    row["archive_sha256"] = file_sha(directory / "tensors.npz")
    row["fixture_manifest_sha256"] = file_sha(directory / "manifest.json")
    observation_path.write_text(json.dumps(observation))
    with pytest.raises(ValueError, match="dtype|cotangent"):
        prepare(root)

