import numpy as np
import pytest
import torch
from test_reference import inputs

from mamba_ssd import native
from mamba_ssd.metal import configuration
from mamba_ssd.native import NativeRunner
from mamba_ssd.reference import recurrent_ssd


def test_native_identical_arithmetic():
    inp = inputs(33, 2, torch.float32)
    arrays = [
        inp[k].numpy() for k in ["x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_states"]
    ]
    arrays += [np.zeros((1,), np.int32), np.array([0.01, 0.8], np.float32)]
    cfg = configuration(inp["x"].shape, inp["B"].shape, 32, True, 1, True, True, False)
    with NativeRunner(arrays, cfg) as runner:
        timing = runner.run()
        y, state, checkpoints = runner.outputs()
    expected, se = recurrent_ssd(**inp, dt_softplus=True, dt_limit=(0.01, 0.8))
    np.testing.assert_allclose(y, expected.numpy(), rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(state, se.numpy(), rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(checkpoints[:, -1], state)
    assert timing["gpu_ms"] > 0 and timing["wall_ms"] > 0


def test_native_rejects_typed_configuration_before_submission():
    inp = inputs(1, 2, torch.float32)
    arrays = [
        inp[k].numpy() for k in ("x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_states")
    ]
    arrays += [np.zeros((1,), np.int32), np.array([0.0, float("inf")], np.float32)]
    cfg = configuration(inp["x"].shape, inp["B"].shape, 32, True, 1, True, True, False)
    cfg["TYPE_X"] = 1
    with pytest.raises(NotImplementedError, match="typed MPS host"):
        NativeRunner(arrays, cfg)


def test_native_cache_dir_falls_back_outside_repo_checkout(tmp_path, monkeypatch):
    fake_sp = tmp_path / "site_packages" / "mamba_ssd"
    fake_sp.mkdir(parents=True)
    cache_target = tmp_path / "xdg_cache"
    monkeypatch.delenv("MAMBA_SSD_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_target))
    monkeypatch.setattr(native, "__file__", str(fake_sp / "native.py"))
    resolved = native._cache_dir()
    assert resolved == cache_target / "mamba_ssd"
    assert resolved.is_dir()

