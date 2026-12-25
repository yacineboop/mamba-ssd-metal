import pytest
import torch

from mamba_ssd.experiments import diagnostic_inputs
from mamba_ssd.metal import ssd_forward
from mamba_ssd.reference import recurrent_ssd

DATA = {"x", "dt", "B", "C", "z"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp32_loss_rounds_incoming_operator_cotangent(dtype):
    inp = rounded_inputs(dtype, 7, 2)
    gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
    y, state = ssd_forward(
        **gpu, dt_softplus=True, algorithm="matrix", reduction="deterministic_matrix"
    )
    gen = torch.Generator().manual_seed(937)
    raw_dy = torch.randn(y.shape, generator=gen)
    raw_ds = torch.randn(state.shape, generator=gen)
    seen = []
    handle = y.register_hook(lambda value: seen.append(value.detach().cpu()))
    loss = (y.float() * raw_dy.to("mps")).sum() + (state * raw_ds.to("mps")).sum()
    actual = torch.autograd.grad(loss, tuple(gpu.values()))
    handle.remove()
    assert len(seen) == 1 and seen[0].dtype == dtype
    torch.testing.assert_close(seen[0], raw_dy.to(dtype), rtol=0, atol=0)
    assert not torch.equal(raw_dy.to(dtype).float(), raw_dy)
    cpu = {k: v.double().requires_grad_() for k, v in inp.items()}
    yr, sr = recurrent_ssd(**cpu, dt_softplus=True)
    expected = torch.autograd.grad(
        (yr, sr), tuple(cpu.values()), (raw_dy.to(dtype).double(), raw_ds.double())
    )
    for name, a, e in zip(inp, actual, expected):
        torch.testing.assert_close(
            a.cpu().double(),
            e.to(inp[name].dtype).double(),
            rtol=max(torch.finfo(inp[name].dtype).eps, 3e-5),
            atol=3e-5,
            msg=name,
        )


def rounded_inputs(dtype, length, groups, *, dt_float=False, partial=False):
    inp = diagnostic_inputs(2, length, 4, 35 if partial else 3, 65 if partial else 5, groups, 42)
    if partial:
        inp["D"] = inp["D"][:, None].expand(4, 35).clone()
    return {
        k: v.to(dtype if k in DATA and not (k == "dt" and dt_float) else torch.float32)
        for k, v in inp.items()
    }


def check(inp, *, noncontiguous=False):
    cpu = {k: v.double().requires_grad_() for k, v in inp.items()}
    gpu = {k: v.to("mps") for k, v in inp.items()}
    if noncontiguous:
        for k in DATA:
            gpu[k] = gpu[k].transpose(1, -1).contiguous().transpose(1, -1)
        assert not gpu["x"].is_contiguous()
    gpu = {k: v.requires_grad_() for k, v in gpu.items()}
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, s = recurrent_ssd(**cpu, **opts)
    yg, sg = ssd_forward(
        **gpu, **opts, algorithm="matrix", reduction="deterministic_matrix", checkpoint_stride=16
    )
    assert yg.dtype == inp["x"].dtype and sg.dtype == torch.float32

    def close(a, e, dtype):
        eps = max(torch.finfo(dtype).eps, 3e-5)
        torch.testing.assert_close(a.cpu().double(), e.to(dtype).double(), rtol=eps, atol=3e-5)

    close(yg, y, inp["x"].dtype)
    close(sg, s, torch.float32)
    gen = torch.Generator().manual_seed(43)
    dy = torch.randn(y.shape, generator=gen).to(inp["x"].dtype)
    ds = torch.randn(s.shape, generator=gen)
    expected = torch.autograd.grad((y, s), tuple(cpu.values()), (dy.double(), ds.double()))
    actual = torch.autograd.grad((yg, sg), tuple(gpu.values()), (dy.to("mps"), ds.to("mps")))
    for name, a, e in zip(inp, actual, expected):
        assert a.dtype == inp[name].dtype, name
        close(a, e, inp[name].dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dt_float", [False, True])
@pytest.mark.parametrize("length", [1, 7, 33, 65])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_mixed_all_gradients_state_and_tails(dtype, dt_float, length, groups):
    check(rounded_inputs(dtype, length, groups, dt_float=dt_float))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_partial_tiles_noncontiguous_and_fp32_bc_gate(dtype):
    inp = rounded_inputs(dtype, 33, 2, partial=True)
    for k in ("B", "C", "z"):
        inp[k] = inp[k].float()
    check(inp, noncontiguous=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_recurrent_forward_packed_resets(dtype):
    inp = rounded_inputs(dtype, 7, 2)
    ids = torch.tensor([[0, 0, 1, 1, 1, 2, 2]] * 2, dtype=torch.int32)
    with torch.no_grad():
        y, s = recurrent_ssd(
            **{k: v.double() for k, v in inp.items()}, seq_idx=ids, dt_softplus=True
        )
        yg, sg = ssd_forward(
            **{k: v.to("mps") for k, v in inp.items()}, seq_idx=ids.to("mps"), dt_softplus=True
        )
    torch.testing.assert_close(
        yg.cpu().double(), y.to(dtype).double(), rtol=torch.finfo(dtype).eps, atol=3e-5
    )
    torch.testing.assert_close(sg.cpu().double(), s, rtol=3e-5, atol=3e-5)


def test_mixed_unimplemented_backward_and_parameter_dtypes_are_explicit():
    inp = {k: v.to("mps").requires_grad_() for k, v in rounded_inputs(torch.float16, 7, 2).items()}
    with pytest.raises(NotImplementedError, match="mixed-precision backward requires"):
        ssd_forward(**inp)
    inp["A"] = inp["A"].half()
    with pytest.raises(NotImplementedError, match="A currently requires FP32"):
        ssd_forward(**inp, algorithm="matrix", reduction="deterministic_matrix")


@pytest.mark.parametrize("dtype,x", [(torch.float16, 65504.0), (torch.bfloat16, 1e38)])
def test_mixed_tiny_delta_signal_and_rounded_gradients(dtype, x):
    inp = {
        "x": torch.tensor([[[[x]]]], dtype=dtype),
        "dt": torch.tensor([[[-89.0]]], dtype=dtype),
        "A": torch.tensor([-1.0]),
        "B": torch.ones(1, 1, 1, 1, dtype=dtype),
        "C": torch.ones(1, 1, 1, 1, dtype=dtype),
        "initial_states": torch.zeros(1, 1, 1, 1),
    }
    cpu = {k: v.requires_grad_() for k, v in inp.items()}
    gpu = {k: v.detach().to("mps").requires_grad_() for k, v in inp.items()}
    y, s = recurrent_ssd(**cpu, dt_softplus=True)
    yg, sg = ssd_forward(
        **gpu, dt_softplus=True, algorithm="matrix", reduction="deterministic_matrix"
    )
    torch.testing.assert_close(yg.cpu().float(), y.float(), rtol=3e-5, atol=0)
    torch.testing.assert_close(sg.cpu(), s, rtol=3e-5, atol=0)
    expected = torch.autograd.grad(y.float().sum() + s.sum(), tuple(cpu.values()))
    actual = torch.autograd.grad(yg.float().sum() + sg.sum(), tuple(gpu.values()))
    for name, a, e in zip(inp, actual, expected):
        torch.testing.assert_close(a.cpu().float(), e.float(), rtol=3e-5, atol=0, msg=name)

