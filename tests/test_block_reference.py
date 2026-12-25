import json

import pytest
import torch

from mamba_ssd.block_fixtures import declarations
from mamba_ssd.block_reference import export_references
from mamba_ssd.fixtures import file_sha, load_fixture, save_fixture
from mamba_ssd.model import Mamba2Mixer
from mamba_ssd.workloads import UPSTREAM


def input_fixtures(root):
    root.mkdir()
    rows = []
    for spec in (declarations()[2], declarations()[32]):
        torch.manual_seed(7)
        model = Mamba2Mixer(**spec["model_args"], dtype=getattr(torch, spec["dtype"]))
        names = {f"parameter_{i}": name for i, name in enumerate(model.state_dict())}
        tensors = {key: model.state_dict()[name] for key, name in names.items()}
        tensors["hidden"] = torch.randn(2, spec["length"], 32).to(torch.bfloat16)
        if spec["kind"] == "train":
            tensors["raw_output_cotangent"] = torch.randn_like(tensors["hidden"].float())
        else:
            tensors["step_inputs"] = torch.randn(2, 100, 32).to(torch.bfloat16)
        meta = {
            **spec,
            "source_commit": UPSTREAM,
            "parameter_names": names,
            "dt_limit": [0.0, "inf"],
        }
        receipt = save_fixture(root / spec["id"], tensors, meta)
        rows.append(
            {
                **meta,
                "fixture": spec["id"],
                "tensor_count": len(tensors),
                "archive_sha256": receipt["archive_sha256"],
                "fixture_manifest_sha256": file_sha(root / spec["id"] / "manifest.json"),
            }
        )
    manifest = {
        "schema": "mamba2-block-inputs/v1",
        "source_commit": UPSTREAM,
        "rows": rows,
        "counts": {"declared": 2, "train": 1, "decode": 1, "arrays": 20},
    }
    (root / "input_manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_export_roundtrip_all_rows_gradients_and_full_cache_histories(tmp_path):
    source = tmp_path / "inputs"
    before = input_fixtures(source)
    report = export_references(source, tmp_path / "oracle", time_block=3)
    assert report["counts"] == {"declared": 2, "passed": 2, "failed": 0}
    assert report["input_arrays_verified"] == 20
    assert report["reference_arrays"] == 19
    for name, digest in report["source_sha256"].items():
        assert file_sha(tmp_path / "oracle" / "executed_sources" / name) == digest
    assert report["environment"]["torch"] == torch.__version__
    for row in report["rows"]:
        values, meta = load_fixture(tmp_path / "oracle" / row["fixture"])
        assert meta["source_commit"] == UPSTREAM
        assert row["status"] == "passed"
        assert all(
            v.dtype == torch.float64 for k, v in values.items() if k != "effective_output_cotangent"
        )
        if row["kind"] == "train":
            assert len([k for k in values if k.startswith("grad_")]) == 9
            assert values["effective_output_cotangent"].dtype == torch.bfloat16
            raw, _ = load_fixture(source / row["id"])
            torch.testing.assert_close(
                values["effective_output_cotangent"],
                raw["raw_output_cotangent"].bfloat16(),
                rtol=0,
                atol=0,
            )
        else:
            assert values["step_y_fp64"].shape == (2, 100, 32)
            assert values["conv_state_history_fp64"].shape[1] == 100
            assert values["ssm_state_history_fp64"].shape[1] == 100
    assert before == json.loads((source / "input_manifest.json").read_text())
    assert all(
        file_sha(source / r["fixture"] / "tensors.npz") == r["archive_sha256"]
        for r in before["rows"]
    )
    with pytest.raises(FileExistsError):
        export_references(source, tmp_path / "oracle")


def test_corrupted_input_is_failed_and_other_declared_row_survives(tmp_path):
    source = tmp_path / "inputs"
    original = input_fixtures(source)
    bad = source / original["rows"][0]["fixture"] / "tensors.npz"
    bad.write_bytes(b"corrupted")
    report = export_references(source, tmp_path / "oracle")
    assert report["counts"] == {"declared": 2, "passed": 1, "failed": 1}
    assert [r["id"] for r in report["rows"]] == [r["id"] for r in original["rows"]]
    assert report["rows"][0]["status"] == "failed"
    assert "checksum" in report["rows"][0]["exception"]
    assert report["rows"][1]["status"] == "passed"
    assert report["input_arrays_verified"] == 10


@pytest.mark.parametrize("tensor", ["hidden", "parameter_2", "raw_output_cotangent"])
def test_checksum_valid_wrong_logical_dtype_is_rejected(tmp_path, tensor):
    source = tmp_path / "inputs"
    original = input_fixtures(source)
    row = original["rows"][0]
    values, meta = load_fixture(source / row["fixture"])
    values[tensor] = values[tensor].float() if tensor == "hidden" else values[tensor].bfloat16()
    modified = source / "wrong-logical-dtype"
    receipt = save_fixture(modified, values, meta)
    row.update(
        fixture=modified.name,
        archive_sha256=receipt["archive_sha256"],
        fixture_manifest_sha256=file_sha(modified / "manifest.json"),
    )
    (source / "input_manifest.json").write_text(json.dumps(original))
    report = export_references(source, tmp_path / "oracle")
    assert report["counts"] == {"declared": 2, "passed": 1, "failed": 1}
    assert "dtype" in report["rows"][0]["exception"]


def test_checksum_valid_wrong_declared_shape_is_rejected(tmp_path):
    source = tmp_path / "inputs"
    original = input_fixtures(source)
    row = original["rows"][0]
    values, meta = load_fixture(source / row["fixture"])
    values["hidden"] = values["hidden"][:, :, :-1]
    modified = source / "wrong-declared-shape"
    receipt = save_fixture(modified, values, meta)
    row.update(
        fixture=modified.name,
        archive_sha256=receipt["archive_sha256"],
        fixture_manifest_sha256=file_sha(modified / "manifest.json"),
    )
    (source / "input_manifest.json").write_text(json.dumps(original))
    report = export_references(source, tmp_path / "oracle")
    assert report["counts"] == {"declared": 2, "passed": 1, "failed": 1}
    assert "shape" in report["rows"][0]["exception"]

