import pytest
import torch
from test_reference import inputs

from mamba_ssd.reference import recurrent_ssd, tiled_ssd_vjp


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("head_tile", [1, 3, 4])
@pytest.mark.parametrize("optional", [False, True])
def test_tiled_reference_covers_all_heads_and_tied_bc_gradients(groups, head_tile, optional):
    inp = inputs(33, groups)
    if not optional:
        inp = {k: v for k, v in inp.items() if k in {"x", "dt", "A", "B", "C"}}
    else:
        inp["D"] = inp["D"][:, None].expand(4, 3).clone()
    cpu = {k: v.requires_grad_() for k, v in inp.items()}
    options = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, s = recurrent_ssd(**cpu, **options)
    gen = torch.Generator().manual_seed(23)
    dy = torch.randn(y.shape, dtype=torch.float64, generator=gen)
    ds = torch.randn(s.shape, dtype=torch.float64, generator=gen)
    grads = torch.autograd.grad((y, s), tuple(cpu.values()), (dy, ds))
    expected = {"y": y, "final_state": s, **{"grad_" + k: v for k, v in zip(cpu, grads)}}
    actual = tiled_ssd_vjp(inp, dy, ds, head_tile=head_tile, time_block=8, **options)
    assert set(actual) == set(expected)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=2e-11, atol=2e-11, msg=name)

