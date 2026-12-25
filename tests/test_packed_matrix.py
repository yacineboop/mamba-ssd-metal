import pytest
import torch
from test_reference import inputs

from mamba_ssd.metal import ssd_forward
from mamba_ssd.reference import recurrent_ssd


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("groups", (1, 2, 4))
@pytest.mark.parametrize("scenario", ("continuous", "packed", "reset_initial"))
@pytest.mark.parametrize("loss", ("output", "state", "both"))
def test_packed_matrix_values_and_all_gradients(dtype, groups, scenario, loss):
    data = {"x", "dt", "B", "C", "z"}
    inp = {
        name: value.to(dtype if name in data else torch.float32)
        for name, value in inputs(19, groups, torch.float32).items()
    }
    ids = torch.tensor(
        [[0] * 4 + [1] * 6 + [2] * 9, [0] * 8 + [1] * 9 + [2] * 2], dtype=torch.int32
    )
    if scenario == "continuous":
        ids.zero_()
        for name in ("D", "z", "dt_bias"):
            inp.pop(name)
    elif scenario == "reset_initial":
        ids += torch.tensor([[3], [7]], dtype=torch.int32)
        inp["D"] = inp["D"][:, None].expand(4, 3).clone()
        inp.pop("z")
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    cpu = {name: value.double().requires_grad_() for name, value in inp.items()}
    gpu = {name: value.to("mps").requires_grad_() for name, value in inp.items()}
    originals = {name: value.detach().clone() for name, value in gpu.items()}
    y, state = recurrent_ssd(**cpu, seq_idx=ids, **opts)
    actual_y, actual_state = ssd_forward(
        **gpu, seq_idx=ids.to("mps"), **opts, algorithm="matrix",
        reduction="deterministic_parallel_native", checkpoint_stride=8,
    )

    def close(actual, ideal, storage_dtype):
        torch.testing.assert_close(
            actual.cpu().double(), ideal.to(storage_dtype).double(),
            rtol=max(torch.finfo(storage_dtype).eps, 3e-5), atol=3e-5,
        )

    assert actual_y.dtype == dtype and actual_state.dtype == torch.float32
    close(actual_y, y, dtype)
    close(actual_state, state, torch.float32)
    generator = torch.Generator().manual_seed(961)
    dy = torch.randn(y.shape, generator=generator).to(dtype)
    ds = torch.randn(state.shape, generator=generator)
    if loss == "state":
        cpu_outputs, gpu_outputs, cotangents = (state,), (actual_state,), (ds,)
    elif loss == "output":
        cpu_outputs, gpu_outputs, cotangents = (y,), (actual_y,), (dy,)
    else:
        cpu_outputs, gpu_outputs, cotangents = (y, state), (actual_y, actual_state), (dy, ds)
    expected = torch.autograd.grad(
        cpu_outputs, tuple(cpu.values()), tuple(v.double() for v in cotangents), allow_unused=True
    )
    actual = torch.autograd.grad(
        gpu_outputs, tuple(gpu.values()), tuple(v.to("mps") for v in cotangents)
    )
    for name, value, target in zip(inp, actual, expected):
        assert value.dtype == inp[name].dtype, name
        if target is None:
            target = torch.zeros_like(cpu[name])
        close(value, target, inp[name].dtype)
    for name, value in gpu.items():
        torch.testing.assert_close(value, originals[name], rtol=0, atol=0)


def test_packed_reset_discards_nonfinite_initial_state_without_mutation():
    inp = {name: value.to("mps") for name, value in inputs(9, 2, torch.float32).items()}
    inp["initial_states"].fill_(float("nan"))
    ids = torch.ones((2, 9), dtype=torch.int32, device="mps")
    with torch.no_grad():
        y, state = ssd_forward(
            **inp, seq_idx=ids, dt_softplus=True, algorithm="matrix",
            reduction="deterministic_parallel_native", checkpoint_stride=8,
        )
    assert torch.isfinite(y).all() and torch.isfinite(state).all()
    assert torch.isnan(inp["initial_states"]).all()

