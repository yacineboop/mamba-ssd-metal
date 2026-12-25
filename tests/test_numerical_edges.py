import numpy as np
import pytest
import torch

from mamba_ssd.metal import configuration, ssd_forward
from mamba_ssd.native import NativeRunner
from mamba_ssd.reference import recurrent_ssd


def scalar_inputs(dt=0.0, x=1.0, a=0.0, b=1.0, c=1.0, state=0.0):
    return {
        "x": torch.tensor([[[[x]]]], dtype=torch.float64),
        "dt": torch.tensor([[[dt]]], dtype=torch.float64),
        "A": torch.tensor([a], dtype=torch.float64),
        "B": torch.tensor([[[[b]]]], dtype=torch.float64),
        "C": torch.tensor([[[[c]]]], dtype=torch.float64),
        "initial_states": torch.tensor([[[[state]]]], dtype=torch.float64),
    }


@pytest.mark.parametrize("bound", [0.0, 0.8])
def test_cuda_inclusive_clamp_subgradient(bound):
    cpu = {k: v.requires_grad_() for k, v in scalar_inputs(dt=bound).items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    y, s = recurrent_ssd(**cpu, dt_limit=(0.0, 0.8))
    yg, sg = ssd_forward(**gpu, dt_limit=(0.0, 0.8))
    expected = torch.autograd.grad(y.sum() + s.sum(), cpu["dt"])[0]
    actual = torch.autograd.grad(yg.sum() + sg.sum(), gpu["dt"])[0]
    assert expected.item() == 2.0
    torch.testing.assert_close(actual.cpu().double(), expected)


def test_nan_time_delta_is_not_sanitized():
    inp = scalar_inputs(dt=float("nan"))
    y, s = ssd_forward(**{k: v.float().to("mps") for k, v in inp.items()})
    assert torch.isnan(y).all() and torch.isnan(s).all()


@pytest.mark.parametrize("reduction", ["atomic", "deterministic_matrix"])
def test_large_finite_cotangent_does_not_overflow_intermediate(reduction):
    cpu = {
        k: v.requires_grad_()
        for k, v in scalar_inputs(dt=10.0, x=0.0, a=-1.0, b=0.0, c=0.0, state=1.0).items()
    }
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    _, s = recurrent_ssd(**cpu)
    _, sg = ssd_forward(
        **gpu, reduction=reduction, algorithm="matrix" if reduction != "atomic" else "recurrent"
    )
    expected = torch.autograd.grad(
        s, tuple(cpu.values()), torch.full_like(s, 1e38), allow_unused=True
    )
    actual = torch.autograd.grad(sg, tuple(gpu.values()), torch.full_like(sg, 1e38))
    for name, a, e in zip(cpu, actual, expected):
        e = torch.zeros_like(a.cpu()).double() if e is None else e
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


def test_raw_native_rejects_wrong_dtype_before_gpu_submission():
    cfg = configuration((1, 1, 1, 1), (1, 1, 1, 1), 32, False, 0, False, False, False)
    arrays = [
        np.ones((1, 1, 1, 1), np.float32),
        np.ones((1, 1, 1), np.float32),
        np.zeros((1,), np.float32),
        np.ones((1, 1, 1, 1), np.float32),
        np.ones((1, 1, 1, 1), np.float32),
        np.zeros((1,), np.float32),
        np.zeros((1,), np.float32),
        np.zeros((1,), np.float32),
        np.zeros((1, 1, 1, 1), np.float32),
        np.zeros((1,), np.int32),
        np.array([0.0, float("inf")], np.float32),
    ]
    arrays[0] = arrays[0].astype(np.float64)
    with pytest.raises(ValueError, match="dtype"):
        NativeRunner(arrays, cfg)


def test_packed_initial_state_belongs_to_sequence_zero():
    inp = scalar_inputs(dt=1.0, x=0.0, a=0.0, b=0.0, c=1.0, state=4.0)
    cpu = {k: v.requires_grad_() for k, v in inp.items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    ids = torch.tensor([[1]], dtype=torch.int32)
    y, s = recurrent_ssd(**cpu, seq_idx=ids)
    yg, sg = ssd_forward(**gpu, seq_idx=ids.to("mps"))
    assert y.item() == s.item() == yg.item() == sg.item() == 0.0
    assert torch.autograd.grad(yg.sum() + sg.sum(), gpu["initial_states"])[0].item() == 0.0


def test_reused_packed_ids_are_rejected():
    from test_reference import inputs

    inp = inputs(3, 2, torch.float32)
    ids = torch.tensor([[0, 1, 0], [0, 1, 0]], dtype=torch.int32)
    with pytest.raises(ValueError, match="nondecreasing"):
        ssd_forward(**{k: v.to("mps") for k, v in inp.items()}, seq_idx=ids.to("mps"))


@pytest.mark.parametrize(
    "values",
    [
        {"dt": 10.0, "x": 0.0, "b": 1e38, "c": 0.0, "a": 0.0, "state": 0.0},
        {"dt": 10.0, "x": 0.0, "b": 0.0, "c": 0.0, "a": 0.0, "state": 1e38},
        {"dt": 0.0, "x": 1e20, "b": 1e20, "c": 0.0, "a": 0.0, "state": 0.0},
        {"dt": 0.0, "x": 0.0, "b": 0.0, "c": 0.0, "a": -10.0, "state": 1e38},
    ],
)
@pytest.mark.parametrize("reduction", ["atomic", "deterministic_matrix"])
def test_large_primal_factors_with_small_cotangent(values, reduction):
    cpu = {k: v.requires_grad_() for k, v in scalar_inputs(**values).items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    _, s = recurrent_ssd(**cpu)
    _, sg = ssd_forward(
        **gpu, reduction=reduction, algorithm="matrix" if reduction != "atomic" else "recurrent"
    )
    expected = torch.autograd.grad(
        s, tuple(cpu.values()), torch.full_like(s, 1e-37), allow_unused=True
    )
    actual = torch.autograd.grad(sg, tuple(gpu.values()), torch.full_like(sg, 1e-37))
    for name, a, e in zip(cpu, actual, expected):
        e = torch.zeros_like(a.cpu()).double() if e is None else e
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


@pytest.mark.parametrize("algorithm", ["recurrent", "matrix"])
def test_subnormal_delta_times_large_input(algorithm):
    inp = scalar_inputs(dt=-89.0, x=1e38, a=-1.0)
    y, s = recurrent_ssd(**{k: v.float() for k, v in inp.items()}, dt_softplus=True)
    yg, sg = ssd_forward(
        **{k: v.float().to("mps") for k, v in inp.items()},
        dt_softplus=True,
        algorithm=algorithm,
        reduction="deterministic",
    )
    torch.testing.assert_close(yg.cpu(), y, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sg.cpu(), s, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("raw_dt", [-80.0, -87.0, -88.0, -89.0, -90.0, -100.0, -104.0])
@pytest.mark.parametrize(
    "algorithm,reduction",
    [
        ("recurrent", "deterministic"),
        ("matrix", "deterministic"),
        ("matrix", "deterministic_chunks"),
        ("matrix", "deterministic_matrix_bc"),
        ("matrix", "deterministic_matrix"),
    ],
)
def test_scaled_time_step_signal_and_gradients(raw_dt, algorithm, reduction):
    cpu = {
        k: v.float().requires_grad_() for k, v in scalar_inputs(dt=raw_dt, x=1e38, a=-1.0).items()
    }
    gpu = {k: v.detach().to("mps").requires_grad_() for k, v in cpu.items()}
    y, s = recurrent_ssd(**cpu, dt_softplus=True)
    yg, sg = ssd_forward(**gpu, dt_softplus=True, algorithm=algorithm, reduction=reduction)
    expected = torch.autograd.grad(y + s, tuple(cpu.values()))
    actual = torch.autograd.grad(yg + sg, tuple(gpu.values()))
    torch.testing.assert_close(yg.cpu(), y, rtol=3e-5, atol=0)
    torch.testing.assert_close(sg.cpu(), s, rtol=3e-5, atol=0)
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu(), e, rtol=3e-5, atol=0, msg=name)

