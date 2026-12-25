import numpy as np
import pytest
import torch
from test_reference import inputs

from mamba_ssd.metal import configuration, mlx_ssd_raw, ssd_forward
from mamba_ssd.reference import recurrent_ssd

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal required")


@pytest.mark.parametrize("length", [1, 7, 33, 65])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_mps_forward_and_all_gradients(length, groups):
    cpu = {k: v.requires_grad_() for k, v in inputs(length, groups).items()}
    mps = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, state = recurrent_ssd(**cpu, **opts)
    ym, sm = ssd_forward(**mps, **opts)
    torch.testing.assert_close(ym.cpu().double(), y, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(sm.cpu().double(), state, rtol=3e-5, atol=3e-5)
    gen = torch.Generator().manual_seed(4)
    dy = torch.randn(y.shape, generator=gen, dtype=torch.float64)
    ds = torch.randn(state.shape, generator=gen, dtype=torch.float64)
    expected = torch.autograd.grad((y, state), tuple(cpu.values()), (dy, ds))
    actual = torch.autograd.grad(
        (ym, sm), tuple(mps.values()), (dy.float().to("mps"), ds.float().to("mps"))
    )
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


def test_mlx_identical_source_forward_and_backward():
    import mlx.core as mx

    inp = inputs(7, 2, torch.float32)
    ordered = [inp[k] for k in ["x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_states"]]
    arrays = [mx.array(a.numpy()) for a in ordered] + [
        mx.zeros((1,), mx.int32),
        mx.array([0.01, 0.8]),
    ]
    cfg = configuration(inp["x"].shape, inp["B"].shape, 32, True, 1, True, True, False)
    y, final, checkpoints = mlx_ssd_raw(arrays, cfg)
    expected, se = recurrent_ssd(**inp, dt_softplus=True, dt_limit=(0.01, 0.8))
    np.testing.assert_allclose(np.array(y), expected.numpy(), rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(np.array(final), se.numpy(), rtol=3e-5, atol=3e-5)
    dy, ds = mx.ones_like(y), mx.ones_like(final)
    grads = mlx_ssd_raw(arrays + [checkpoints, dy, ds], cfg, backward=True)
    cpu = {k: v.requires_grad_() for k, v in inp.items()}
    yc, sc = recurrent_ssd(**cpu, dt_softplus=True, dt_limit=(0.01, 0.8))
    expected_grads = torch.autograd.grad(yc.sum() + sc.sum(), tuple(cpu.values()))
    for a, e in zip(grads, expected_grads):
        np.testing.assert_allclose(np.array(a), e.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("state_size", [32, 65, 128])
def test_multiple_state_tiles_resets_and_noncontiguous(state_size):
    gen = torch.Generator().manual_seed(807)
    b, t, h, p, g, n = 1, 35, 4, 8, 2, state_size
    rand = lambda shape: torch.randn(shape, generator=gen, dtype=torch.float64)
    cpu = {
        "x": rand((b, t, h, p * 2))[..., ::2],
        "dt": rand((b, t, h)) - 3,
        "A": -torch.exp(rand((h,))),
        "B": rand((b, t, g, n)),
        "C": rand((b, t, g, n)),
        "D": rand((h, p)),
        "z": rand((b, t, h, p)),
        "dt_bias": rand((h,)),
        "initial_states": rand((b, h, p, n)),
    }
    cpu = {k: v.requires_grad_() for k, v in cpu.items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    ids = torch.tensor([[0] * 9 + [1] * 24 + [2] * 2], dtype=torch.int32)
    opts = {"dt_softplus": True, "dt_limit": (0.001, 0.5)}
    y, state = recurrent_ssd(**cpu, seq_idx=ids, **opts)
    yg, sg = ssd_forward(**gpu, seq_idx=ids.to("mps"), **opts)
    torch.testing.assert_close(yg.cpu().double(), y, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(sg.cpu().double(), state, rtol=3e-5, atol=3e-5)
    expected = torch.autograd.grad(y.sum() + state.sum(), tuple(cpu.values()))
    actual = torch.autograd.grad(yg.sum() + sg.sum(), tuple(gpu.values()))
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


def test_only_final_state_loss_and_functional_decode():
    from mamba_ssd.metal import ssm_step

    cpu = {k: v.requires_grad_() for k, v in inputs(4, 2).items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    _, s = recurrent_ssd(**cpu, dt_softplus=True)
    yg, sg = ssd_forward(**gpu, dt_softplus=True)
    expected = torch.autograd.grad(s.sum(), tuple(cpu.values()), allow_unused=True)
    actual = torch.autograd.grad(sg.sum(), tuple(gpu.values()))
    for a, e in zip(actual, expected):
        e = torch.zeros_like(a.cpu()).double() if e is None else e
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4)
    state = gpu["initial_states"].detach().clone()
    original = state.clone()
    ys = []
    for t in range(4):
        part = {
            k: v[:, t : t + 1] if k in {"x", "dt", "B", "C", "z"} else v for k, v in gpu.items()
        }
        part["initial_states"] = state
        y, state = ssm_step(**part, dt_softplus=True)
        ys.append(y)
    torch.testing.assert_close(torch.cat(ys, 1), yg)
    torch.testing.assert_close(state, sg)
    torch.testing.assert_close(gpu["initial_states"], original)


def test_optional_arguments_and_extreme_softplus():
    inp = inputs(7, 2, torch.float32)
    inp = {k: inp[k] for k in ["x", "dt", "A", "B", "C"]}
    inp["dt"][0, :, 0] = torch.tensor([-80.0, -20.0, -1.0, 0.0, 1.0, 20.0, 80.0])
    expected, state = recurrent_ssd(**inp, dt_softplus=True)
    y, sg = ssd_forward(**{k: v.to("mps") for k, v in inp.items()}, dt_softplus=True)
    torch.testing.assert_close(y.cpu(), expected, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(sg.cpu(), state, rtol=3e-5, atol=3e-5)


def test_sequence_ids_cannot_be_silently_narrowed():
    inp = {k: v.to("mps") for k, v in inputs(2, 2, torch.float32).items()}
    for dtype in [torch.int64, torch.float32]:
        ids = torch.tensor([[0, 2**32], [0, 2**32]], dtype=dtype, device="mps")
        with pytest.raises(ValueError, match="int32"):
            ssd_forward(**inp, seq_idx=ids)


def test_kernel_allocations_do_not_follow_global_default_dtype():
    inp = {k: v.to("mps") for k, v in inputs(2, 2, torch.float32).items()}
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        y, state = ssd_forward(**inp, dt_softplus=True)
        assert y.dtype == state.dtype == torch.float32
        torch.mps.synchronize()
    finally:
        torch.set_default_dtype(old)

