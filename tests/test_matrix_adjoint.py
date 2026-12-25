import pytest
import torch
import torch.nn.functional as F
from test_reference import inputs

from mamba_ssd.reference import matrix_bc_adjoint, matrix_decay_adjoint, prepare_dt, recurrent_ssd


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("length", [1, 7, 33, 65])
@pytest.mark.parametrize("zero_initial", [False, True])
def test_matrix_adjoints_against_recurrence_autograd(groups, length, zero_initial):
    inp = {k: v.requires_grad_() for k, v in inputs(length, groups).items()}
    if zero_initial:
        inp["initial_states"] = torch.zeros_like(inp["initial_states"]).requires_grad_()
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, final = recurrent_ssd(**inp, **opts)
    gen = torch.Generator().manual_seed(489)
    dy = torch.randn(y.shape, dtype=torch.float64, generator=gen)
    ds = torch.randn(final.shape, dtype=torch.float64, generator=gen)
    expected = torch.autograd.grad((y, final), (inp["B"], inp["C"]), (dy, ds))
    with torch.no_grad():
        delta = prepare_dt(inp["dt"], inp["dt_bias"], True, opts["dt_limit"], torch.float64)
        effective_dy = dy * F.silu(inp["z"])
        alpha = torch.exp(delta * inp["A"])
        group = torch.arange(4) // (4 // groups)
        state = inp["initial_states"].clone()
        checkpoints, after = [state.clone()], {}
        q = 16
        for t in range(length):
            state = (
                alpha[:, t, :, None, None] * state
                + (delta[:, t, :, None] * inp["x"][:, t])[..., None]
                * inp["B"][:, t, group, None, :]
            )
            if (t + 1) % q == 0 or t == length - 1:
                checkpoints.append(state.clone())
        adj = ds.clone()
        bdot = torch.empty_like(delta)
        for t in reversed(range(length)):
            if (t + 1) % q == 0 or t == length - 1:
                after[t // q] = adj.clone()
            adj += effective_dy[:, t, :, :, None] * inp["C"][:, t, group, None, :]
            bdot[:, t] = (adj * inp["B"][:, t, group, None, :] * inp["x"][:, t, :, :, None]).sum(
                (-1, -2)
            )
            adj *= alpha[:, t, :, None, None]
        actual = matrix_bc_adjoint(
            inp["x"],
            delta,
            inp["A"],
            inp["B"],
            inp["C"],
            effective_dy,
            torch.stack(checkpoints, 1),
            torch.stack([after[i] for i in sorted(after)], 1),
            q,
        )
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=1e-11, atol=1e-11)
        k = matrix_decay_adjoint(
            inp["x"],
            delta,
            inp["A"],
            inp["B"],
            inp["C"],
            effective_dy,
            torch.stack(checkpoints, 1),
            torch.stack([after[i] for i in sorted(after)], 1),
            q,
        )
    d = delta.detach().requires_grad_()
    a = inp["A"].detach().requires_grad_()
    direct = {**inp, "dt": d, "A": a, "dt_bias": None}
    yt, st = recurrent_ssd(**direct)
    ed, ea = torch.autograd.grad((yt, st), (d, a), (dy, ds))
    torch.testing.assert_close(k * a + bdot, ed, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close((delta * k).sum((0, 1)), ea, rtol=1e-11, atol=1e-11)

