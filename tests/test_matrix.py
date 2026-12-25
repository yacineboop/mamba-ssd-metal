import pytest
import torch
from test_reference import inputs

from mamba_ssd.metal import ssd_forward
from mamba_ssd.reference import recurrent_ssd


def test_chunk_carry_preserves_normal_signal_after_strong_decay():
    inp = {
        "x": torch.zeros(1, 32, 1, 1),
        "dt": torch.full((1, 32, 1), 6.25),
        "A": -torch.ones(1),
        "B": torch.zeros(1, 32, 1, 1),
        "C": torch.ones(1, 32, 1, 1),
        "initial_states": torch.full((1, 1, 1, 1), 1e38),
    }
    with torch.no_grad():
        expected, _ = recurrent_ssd(**{k: v.double() for k, v in inp.items()})
        actual, _ = ssd_forward(
            **{k: v.to("mps") for k, v in inp.items()},
            algorithm="matrix",
            reduction="deterministic_matrix",
            checkpoint_stride=8,
        )
    torch.testing.assert_close(
        actual[0, 16, 0, 0].cpu().double(), expected[0, 16, 0, 0], rtol=3e-5, atol=0
    )


def test_skip_product_retains_finite_gated_order_when_ungated_product_overflows():
    inp = {
        "x": torch.full((1, 1, 1, 1), 1e38),
        "dt": torch.ones(1, 1, 1),
        "A": -torch.ones(1),
        "B": torch.zeros(1, 1, 1, 1),
        "C": torch.zeros(1, 1, 1, 1),
        "z": torch.full((1, 1, 1, 1), 1e-3),
        "D": torch.zeros(1),
    }
    gpu = {k: v.to("mps") for k, v in inp.items()}
    gpu["D"].requires_grad_()
    y, _ = ssd_forward(**gpu, algorithm="matrix", reduction="deterministic_matrix")
    (actual,) = torch.autograd.grad(y, (gpu["D"],), torch.full_like(y, 100.0))
    z, x = inp["z"].double(), inp["x"].double()
    expected = (100.0 * x * z * torch.sigmoid(z)).sum().reshape(1)
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=3e-5, atol=0)


@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("reduction_region", ["batch", "simd", "lane"])
def test_skip_gradient_survives_large_term_cancellation(per_channel, reduction_region):
    if reduction_region == "batch":
        values = torch.tensor([1e8, 1.0, -1e8, 1.0]).reshape(4, 1, 1, 1)
    elif reduction_region == "simd":
        values = torch.tensor([1e8, -1e8, 1.0, 1.0]).reshape(1, 4, 1, 1)
    else:
        values = torch.zeros(1, 65, 1, 1)
        values[0, [0, 32, 64, 1], 0, 0] = torch.tensor([1e8, 1.0, -1e8, 1.0])
    b, t = values.shape[:2]
    inp = {
        "x": values,
        "dt": torch.ones(b, t, 1),
        "A": -torch.ones(1),
        "B": torch.zeros_like(values),
        "C": torch.zeros_like(values),
        "D": torch.zeros((1, 1) if per_channel else (1,)),
    }
    gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
    y, _ = ssd_forward(
        **gpu, algorithm="matrix", reduction="deterministic_matrix", checkpoint_stride=128
    )
    (gradient,) = torch.autograd.grad(y.sum(), (gpu["D"],))
    torch.testing.assert_close(gradient.cpu(), torch.full_like(inp["D"], 2.0), rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 7, 33, 65])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize(
    "reduction,chunk_size",
    [
        ("deterministic", 32),
        ("deterministic_matrix_bc", 32),
        ("deterministic_matrix", 16),
        ("deterministic_matrix", 32),
        ("deterministic_matrix", 64),
        ("deterministic_matrix", 256),
    ],
)
def test_matrix_outputs_states_and_gradients(length, groups, reduction, chunk_size):
    cpu = {k: v.requires_grad_() for k, v in inputs(length, groups).items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    y, s = recurrent_ssd(**cpu, **opts)
    ym, sm = ssd_forward(
        **gpu, **opts, algorithm="matrix", checkpoint_stride=chunk_size, reduction=reduction
    )
    torch.testing.assert_close(ym.cpu().double(), y, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(sm.cpu().double(), s, rtol=3e-5, atol=3e-5)
    gen = torch.Generator().manual_seed(321)
    dy = torch.randn(y.shape, generator=gen, dtype=torch.float64)
    ds = torch.randn(s.shape, generator=gen, dtype=torch.float64)
    expected = torch.autograd.grad((y, s), tuple(cpu.values()), (dy, ds))
    actual = torch.autograd.grad(
        (ym, sm), tuple(gpu.values()), (dy.float().to("mps"), ds.float().to("mps"))
    )
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


@pytest.mark.parametrize("output", ["y", "state"])
def test_full_matrix_missing_cotangent_and_bitwise_repeatability(output):
    cpu = {k: v.requires_grad_() for k, v in inputs(65, 2).items()}
    gpu = {k: v.detach().float().to("mps").requires_grad_() for k, v in cpu.items()}
    y, s = recurrent_ssd(**cpu, dt_softplus=True)
    expected = torch.autograd.grad(
        (y if output == "y" else s).sum(), tuple(cpu.values()), allow_unused=True
    )
    previous = torch.are_deterministic_algorithms_enabled()
    runs = []
    try:
        torch.use_deterministic_algorithms(True)
        for _ in range(2):
            ym, sm = ssd_forward(
                **gpu,
                dt_softplus=True,
                algorithm="matrix",
                reduction="deterministic_matrix",
                checkpoint_stride=16,
            )
            actual = torch.autograd.grad((ym if output == "y" else sm).sum(), tuple(gpu.values()))
            runs.append([a.cpu() for a in actual])
        for name, a, e in zip(cpu, runs[0], expected):
            e = torch.zeros_like(a, dtype=torch.float64) if e is None else e
            torch.testing.assert_close(a.double(), e, rtol=1e-4, atol=1e-4, msg=name)
        for a, b in zip(*runs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("strong", [False, True])
@pytest.mark.parametrize("reduction", ["deterministic", "deterministic_matrix"])
def test_matrix_stable_decay_segments(strong, reduction):
    dt = [1.0] * 9 if strong else [1.0, 1e-7, 1e-7, 1e-7]
    x = [1.0] * 9 if strong else [0.0, 1e7, 0.0, 0.0]
    t = len(dt)
    inp = {
        "x": torch.tensor(x, dtype=torch.float32).reshape(1, t, 1, 1),
        "dt": torch.tensor(dt, dtype=torch.float32).reshape(1, t, 1),
        "A": torch.tensor([-1e38 if strong else -1e8], dtype=torch.float32),
        "B": torch.ones((1, t, 1, 1)),
        "C": torch.ones((1, t, 1, 1)),
    }
    cpu = {k: v.double().requires_grad_() for k, v in inp.items()}
    gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
    y, s = recurrent_ssd(**cpu)
    ym, sm = ssd_forward(
        **gpu,
        algorithm="matrix",
        checkpoint_stride=32,
        reduction=reduction,
    )
    torch.testing.assert_close(ym.cpu().double(), y, rtol=3e-5, atol=1e-8)
    torch.testing.assert_close(sm.cpu().double(), s, rtol=3e-5, atol=1e-8)
    expected = torch.autograd.grad(y.sum() + s.sum(), tuple(cpu.values()))
    actual = torch.autograd.grad(ym.sum() + sm.sum(), tuple(gpu.values()))
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=0, msg=name)


def test_long_prefix_preserves_last_segment_remainder():
    dt = torch.ones(1, 256, 1)
    dt[:, 255] = 0.1
    x = torch.zeros(1, 256, 1, 1)
    x[:, 254] = 1
    inp = {"x": x, "dt": dt, "A": -torch.ones(1), "B": torch.ones_like(x), "C": torch.ones_like(x)}
    cpu = {k: v.double().requires_grad_() for k, v in inp.items()}
    gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
    y, s = recurrent_ssd(**cpu)
    ym, sm = ssd_forward(
        **gpu, algorithm="matrix", reduction="deterministic_matrix", checkpoint_stride=256
    )
    torch.testing.assert_close(ym.cpu().double(), y, rtol=1e-7, atol=0)
    torch.testing.assert_close(sm.cpu().double(), s, rtol=1e-7, atol=0)
    expected = torch.autograd.grad(y.sum() + s.sum(), tuple(cpu.values()))
    actual = torch.autograd.grad(ym.sum() + sm.sum(), tuple(gpu.values()))
    for name, a, e in zip(cpu, actual, expected):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-5, atol=1e-7, msg=name)

