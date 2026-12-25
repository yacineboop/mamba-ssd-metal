import hashlib
import json

import numpy as np
import pytest
import torch

from mamba_ssd.fixtures import load_fixture, save_fixture
from mamba_ssd.workloads import MODELS, manifest


def test_fixture_bits_and_corruption(tmp_path):
    tensors = {
        "x": torch.tensor([1.0, -0.0, 1.003, float("inf")]).bfloat16(),
        "ids": torch.arange(3, dtype=torch.int32),
        "scalar": torch.tensor(-0.0),
        "empty": torch.empty(0),
    }
    target = tmp_path / "fixture"
    save_fixture(target, tensors, {"origin": "test"})
    loaded, meta = load_fixture(target)
    torch.testing.assert_close(loaded["x"].view(torch.uint16), tensors["x"].view(torch.uint16))
    torch.testing.assert_close(loaded["ids"], tensors["ids"])
    torch.testing.assert_close(
        loaded["scalar"].view(torch.int32), tensors["scalar"].view(torch.int32)
    )
    assert loaded["empty"].shape == tensors["empty"].shape
    assert meta["origin"] == "test"
    with pytest.raises(FileExistsError):
        save_fixture(target, tensors, {})
    archive = target / "tensors.npz"
    archive.write_bytes(archive.read_bytes() + b"damage")
    with pytest.raises(ValueError, match="archive checksum"):
        load_fixture(target)


@pytest.mark.parametrize("fortran", [False, True])
def test_fixture_arrays_survive_handle_close_and_mutation_does_not_change_archive(
    tmp_path, fortran
):
    target = tmp_path / "fixture"
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_fixture(target, {"x": expected}, {})
    archive = target / "tensors.npz"
    if fortran:
        np.savez(archive, x=np.asfortranarray(expected.numpy()))
        path = target / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest))
    first, _ = load_fixture(target)
    assert first["x"].is_contiguous()
    torch.testing.assert_close(first["x"], expected, rtol=0, atol=0)
    first["x"].fill_(99)
    second, _ = load_fixture(target)
    torch.testing.assert_close(second["x"], expected, rtol=0, atol=0)


def test_manifest_retains_every_model_and_declared_row():
    doc = manifest()
    assert set(doc["models"]) == set(MODELS)
    rows = doc["rows"]
    assert len(rows) == 724
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["status"] == "not_run" for r in rows)
    assert doc["counts"]["planned"] == doc["counts"]["not_run"]
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    for size in MODELS:
        cfg = doc["models"][size]
        assert cfg["nheads"] * cfg["headdim"] == cfg["d_inner"]
        assert cfg["padded_vocab_size"] % 16 == 0

