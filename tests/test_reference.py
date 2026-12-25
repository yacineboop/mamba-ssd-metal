import pytest
import torch

from mamba_ssd.reference import chunked_ssd, recurrent_ssd


def inputs(length=7, groups=1, dtype=torch.float64):
    gen = torch.Generator().manual_seed(71)
    b, h, p, n = 2, 4, 3, 5
    rand = lambda shape: torch.randn(shape, generator=gen, dtype=dtype)
    return {
        "x": rand((b, length, h, p)),
        "dt": rand((b, length, h)) - 3,
        "A": -torch.exp(rand((h,))),
        "B": rand((b, length, groups, n)),
        "C": rand((b, length, groups, n)),
        "D": rand((h,)),
        "z": rand((b, length, h, p)),
        "dt_bias": rand((h,)),
        "initial_states": rand((b, h, p, n)),
    }


@pytest.mark.parametrize("length", [1, 3, 4, 5, 9])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_chunked_matches_recurrence_and_all_gradients(length, groups):
    inp = {k: v.requires_grad_() for k, v in inputs(length, groups).items()}
    options = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, state = recurrent_ssd(**inp, **options)
    yc, sc = chunked_ssd(**inp, chunk_size=4, **options)
    torch.testing.assert_close(yc, y, rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(sc, state, rtol=2e-12, atol=2e-12)
    dy, ds = torch.randn_like(y), torch.randn_like(state)
    gradients = torch.autograd.grad((y, state), tuple(inp.values()), (dy, ds))
    chunk_gradients = torch.autograd.grad((yc, sc), tuple(inp.values()), (dy, ds))
    for actual, expected in zip(chunk_gradients, gradients):
        torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-11)


def test_recurrence_gradcheck_includes_final_state():
    inp = {k: v.requires_grad_() for k, v in inputs(2, 2).items()}
    fn = lambda *args: recurrent_ssd(**dict(zip(inp, args)), dt_softplus=True)
    assert torch.autograd.gradcheck(fn, tuple(inp.values()), fast_mode=True)


def test_partition_and_per_channel_skip():
    inp = inputs(9, 2)
    inp["D"] = inp["D"][:, None].expand(4, 3).clone()
    expected, final = recurrent_ssd(**inp, dt_softplus=True)
    ys = []
    state = inp["initial_states"]
    for start, stop in [(0, 1), (1, 6), (6, 9)]:
        part = {
            k: v[:, start:stop] if k in {"x", "dt", "B", "C", "z"} else v for k, v in inp.items()
        }
        part["initial_states"] = state
        y, state = recurrent_ssd(**part, dt_softplus=True)
        ys.append(y)
    torch.testing.assert_close(torch.cat(ys, 1), expected)
    torch.testing.assert_close(state, final)


def test_sequence_resets_and_invalid_contract():
    inp = inputs(7, 2)
    ids = torch.tensor([[0, 0, 1, 1, 1, 2, 2]]).expand(2, -1)
    y, state = recurrent_ssd(**inp, dt_softplus=True, seq_idx=ids)
    for start, stop in [(0, 2), (2, 5), (5, 7)]:
        part = {
            k: v[:, start:stop] if k in {"x", "dt", "B", "C", "z"} else v for k, v in inp.items()
        }
        if start:
            part["initial_states"] = torch.zeros_like(inp["initial_states"])
        yp, sp = recurrent_ssd(**part, dt_softplus=True)
        torch.testing.assert_close(yp, y[:, start:stop])
    torch.testing.assert_close(sp, state)
    inp["B"] = inp["B"][:, :, :1]
    with pytest.raises(ValueError, match="B and C"):
        recurrent_ssd(**inp)

