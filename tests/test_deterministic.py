import pytest
import torch
from test_reference import inputs

from mamba_ssd.metal import ssd_forward
from mamba_ssd.reference import recurrent_ssd


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("length", [1, 7, 33, 65])
def test_deterministic_all_gradients_and_repeated_results(groups, length):
    cpu = {k: v.requires_grad_() for k, v in inputs(length, groups).items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, state = recurrent_ssd(**cpu, **opts)
    gen = torch.Generator().manual_seed(91)
    dy = torch.randn(y.shape, generator=gen, dtype=torch.float64)
    ds = torch.randn(state.shape, generator=gen, dtype=torch.float64)
    expected = torch.autograd.grad((y, state), tuple(cpu.values()), (dy, ds))
    runs = []
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for _ in range(2):
            yg, sg = ssd_forward(**gpu, **opts, reduction="deterministic")
            actual = torch.autograd.grad(
                (yg, sg), tuple(gpu.values()), (dy.float().to("mps"), ds.float().to("mps"))
            )
            runs.append([a.cpu() for a in actual])
        for name, a, e in zip(cpu, runs[0], expected):
            torch.testing.assert_close(a.double(), e, rtol=1e-4, atol=1e-4, msg=name)
        for a, b in zip(*runs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize(
    "algorithm,reduction",
    [
        ("recurrent", "deterministic"),
        ("recurrent", "deterministic_serial"),
        ("matrix", "deterministic"),
        ("matrix", "deterministic_serial"),
        ("matrix", "deterministic_chunks"),
        ("matrix", "deterministic_matrix_bc"),
        ("matrix", "deterministic_matrix"),
    ],
)
def test_deterministic_partial_channel_state_tiles_and_per_channel_skip(algorithm, reduction):
    gen = torch.Generator().manual_seed(345)
    rand = lambda shape: torch.randn(shape, generator=gen, dtype=torch.float64)
    b, t, h, p, g, n = 1, 65, 4, 35, 2, 65
    inp = {
        "x": rand((b, t, h, p)),
        "dt": rand((b, t, h)) - 3,
        "A": -torch.exp(rand((h,))),
        "B": rand((b, t, g, n)),
        "C": rand((b, t, g, n)),
        "D": rand((h, p)),
        "z": rand((b, t, h, p)),
        "dt_bias": rand((h,)),
        "initial_states": rand((b, h, p, n)),
    }
    cpu = {k: v.requires_grad_() for k, v in inp.items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in inp.items()}
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    if algorithm == "recurrent":
        ids = torch.tensor([[0] * 17 + [1] * (t - 17)], dtype=torch.int32)
        y, s = recurrent_ssd(**cpu, **opts, seq_idx=ids)
        yg, sg = ssd_forward(
            **gpu,
            **opts,
            seq_idx=ids.to("mps"),
            checkpoint_stride=16,
            reduction=reduction,
            algorithm=algorithm,
        )
    else:
        y, s = recurrent_ssd(**cpu, **opts)
        yg, sg = ssd_forward(
            **gpu,
            **opts,
            checkpoint_stride=16,
            reduction=reduction,
            algorithm=algorithm,
        )
    expected = torch.autograd.grad(y.sum() + s.sum(), tuple(cpu.values()))
    actual = torch.autograd.grad(yg.sum() + sg.sum(), tuple(gpu.values()))
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


@pytest.mark.parametrize("algorithm", ["recurrent", "matrix"])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("length", [7, 65])
def test_parallel_schedules_preserve_serial_gradients(algorithm, groups, length):
    inp = {k: v.float().to("mps").requires_grad_() for k, v in inputs(length, groups).items()}
    gen = torch.Generator().manual_seed(237)
    dy = torch.randn(inp["x"].shape, generator=gen).to("mps")
    ds = torch.randn(inp["initial_states"].shape, generator=gen).to("mps")
    runs = []
    schedules = ["deterministic_serial", "deterministic", "deterministic"]
    if algorithm == "matrix":
        schedules += ["deterministic_chunks", "deterministic_chunks"]
    for reduction in schedules:
        y, s = ssd_forward(
            **inp,
            dt_softplus=True,
            algorithm=algorithm,
            reduction=reduction,
            checkpoint_stride=16,
        )
        grads = torch.autograd.grad((y, s), tuple(inp.values()), (dy, ds))
        runs.append(tuple(v.cpu() for v in grads))
    for schedule, expected in zip(schedules[1:], runs[1:]):
        for name, a, b in zip(inp, runs[0], expected):
            tolerance = (
                2e-6 if schedule == "deterministic_chunks" and name in {"A", "D", "dt_bias"} else 0
            )
            torch.testing.assert_close(a, b, rtol=tolerance, atol=tolerance, msg=name)
    for a, b in zip(runs[-2], runs[-1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_chunk_parallel_requires_matrix_checkpoints():
    inp = {k: v.float().to("mps") for k, v in inputs(7, 2).items()}
    with pytest.raises(ValueError, match="requires matrix"):
        ssd_forward(**inp, reduction="deterministic_chunks")

