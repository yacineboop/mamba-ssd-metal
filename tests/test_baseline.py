import numpy as np
import pytest
import torch
from test_reference import inputs

from mamba_ssd.baselines import mlx_lm_ssd, torch_to_mlx
from mamba_ssd.reference import recurrent_ssd


@pytest.mark.parametrize("optional_mask", range(16))
def test_mlx_optional_inputs_forward_and_state_gradients(optional_mask):
    import mlx.core as mx

    optional = ("D", "z", "dt_bias", "initial_states")
    absent = {name for i, name in enumerate(optional) if optional_mask & (1 << i)}
    inp = {k: v.float().requires_grad_() for k, v in inputs(5, 2).items() if k not in absent}
    order = ("x", "dt", "A", "B", "C", *optional)
    arrays = [torch_to_mlx(v) for v in inp.values()]

    def fn(*args):
        values = dict(zip(inp, args))
        return list(mlx_lm_ssd(*(values.get(k) for k in order), chunk_size=4))

    y, state = recurrent_ssd(**inp, dt_softplus=True)
    dy, ds = torch.ones_like(y), torch.ones_like(state)
    outputs, grads = mx.vjp(fn, arrays, [torch_to_mlx(dy), torch_to_mlx(ds)])
    mx.eval(*outputs, *grads)
    expected = torch.autograd.grad((y, state), tuple(inp.values()), (dy, ds))
    for name, actual, ref in zip(("y", "state", *inp), (*outputs, *grads), (y, state, *expected)):
        np.testing.assert_allclose(
            np.array(actual), ref.detach().numpy(), rtol=1e-4, atol=1e-4, err_msg=name
        )


def test_pinned_mlx_lm_forward_and_gradients():
    import mlx.core as mx

    inp = {k: v.requires_grad_() for k, v in inputs(9, 2).items()}
    order = ["x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_states"]
    arrays = [mx.array(inp[k].detach().float().numpy()) for k in order]
    opts = {"dt_limit": (0.01, 0.8), "chunk_size": 4}
    y, state = mlx_lm_ssd(*arrays, **opts)
    ye, se = recurrent_ssd(**inp, dt_softplus=True, dt_limit=opts["dt_limit"])
    np.testing.assert_allclose(np.array(y), ye.detach().numpy(), rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(np.array(state), se.detach().numpy(), rtol=3e-5, atol=3e-5)

    def loss(*args):
        y, s = mlx_lm_ssd(*args, **opts)
        return y.sum() + s.sum()

    actual = mx.grad(loss, argnums=tuple(range(9)))(*arrays)
    expected = torch.autograd.grad(ye.sum() + se.sum(), [inp[k] for k in order])
    for name, a, e in zip(order, actual, expected):
        np.testing.assert_allclose(np.array(a), e.numpy(), rtol=1e-4, atol=1e-4, err_msg=name)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mlx_fp32_accumulation_mixed_data_all_gradients(dtype):
    import mlx.core as mx

    inp = {
        k: v.float().to(dtype if k in {"x", "dt", "B", "C", "z"} else torch.float32)
        for k, v in inputs(9, 2).items()
    }
    cpu = {k: v.double().requires_grad_() for k, v in inp.items()}
    arrays = [torch_to_mlx(v) for v in inp.values()]
    fn = lambda *v: list(mlx_lm_ssd(*v, chunk_size=4, accumulation="float32"))
    out, grads = mx.vjp(fn, arrays, [mx.ones_like(arrays[0]), mx.ones_like(arrays[-1])])
    mx.eval(*out, *grads)
    y, s = recurrent_ssd(**cpu, dt_softplus=True)
    expected = torch.autograd.grad(y.sum() + s.sum(), tuple(cpu.values()))
    for actual, ref, logical in zip(
        (*out, *grads),
        (y, s, *expected),
        (inp["x"].dtype, torch.float32, *(v.dtype for v in inp.values())),
    ):
        expected_type = {
            torch.float32: mx.float32,
            torch.float16: mx.float16,
            torch.bfloat16: mx.bfloat16,
        }[logical]
        assert actual.dtype == expected_type
        np.testing.assert_allclose(
            np.array(actual.astype(mx.float32)),
            ref.detach().to(logical).float().numpy(),
            rtol=max(torch.finfo(logical).eps, 3e-5),
            atol=3e-5,
        )

