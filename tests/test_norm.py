import pytest
import torch

from mamba_ssd.model import Mamba2Mixer, RMSNorm


def oracle(x, z, weight, group, eps):
    value = x * z / (1 + torch.exp(-z))
    grouped = value.reshape(*value.shape[:-1], -1, group)
    rms = (grouped.square().sum(-1, keepdim=True) / group + eps).sqrt()
    return (grouped / rms).reshape(value.shape) * weight


@pytest.mark.parametrize("width,group", [(7, 7), (39, 13), (64, 16), (129, 43)])
@pytest.mark.parametrize("strided", [False, True])
def test_paired_norm_group_tails_strides_and_all_vjps_match_fp64(width, group, strided):
    generator = torch.Generator().manual_seed(581)
    step = 2 if strided else 1
    x = torch.randn(2, 3, width * step, generator=generator).to("mps")[..., ::step]
    z = torch.randn(2, 3, width * step, generator=generator).to("mps")[..., ::step]
    dy = torch.randn(2, 3, width * step, generator=generator).to("mps")[..., ::step]
    norm = RMSNorm(width, group_size=group, eps=1e-5).to("mps")
    norm.weight = torch.nn.Parameter(torch.randn(width * step, generator=generator).to("mps")[::step])
    with torch.no_grad():
        norm.weight.copy_(torch.randn(width, generator=generator).to("mps"))
    x.requires_grad_()
    z.requires_grad_()
    args = (x, z, norm.weight)
    refs = tuple(v.detach().cpu().double().requires_grad_() for v in args)
    expected = oracle(*refs, group, norm.eps)
    expected_grads = torch.autograd.grad(expected, refs, dy.cpu().double())
    actual = norm(x, z, norm_mode="paired_fp32")
    grads = torch.autograd.grad(actual, args, dy)
    for value, reference in zip((actual, *grads), (expected, *expected_grads)):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value.cpu().double(), reference, rtol=3e-6, atol=3e-6)
    assert torch.equal(actual, norm(x, z))


@pytest.mark.parametrize("eps,scale", [(1e-5, 1.0), (3e-4, 1e-3)])
def test_paired_norm_cancellation_and_epsilon_are_preserved(eps, scale):
    norm = RMSNorm(39, group_size=13, eps=eps).to("mps")
    x = torch.full((2, 3, 39), scale, device="mps", requires_grad=True)
    z = torch.ones_like(x, requires_grad=True)
    incoming = torch.ones_like(x)
    refs = tuple(v.detach().cpu().double().requires_grad_() for v in (x, z, norm.weight))
    expected = oracle(*refs, 13, norm.eps)
    expected_grads = torch.autograd.grad(expected, refs, incoming.cpu().double())
    actual = norm(x, z, norm_mode="paired_fp32", output_dtype=torch.float16)
    grads = torch.autograd.grad(actual, (x, z, norm.weight), incoming.half())
    torch.testing.assert_close(actual.cpu(), expected.half(), rtol=0, atol=0)
    for value, reference in zip(grads, expected_grads):
        torch.testing.assert_close(value.cpu().double(), reference, rtol=3e-6, atol=3e-6)


def test_norm_policy_rejects_invalid_or_non_mps_requests_before_fallback():
    norm = RMSNorm(16)
    x = torch.ones(2, 16)
    with pytest.raises(ValueError, match="norm_mode"):
        norm(x, x, norm_mode="typo")
    with pytest.raises(ValueError, match="MPS"):
        norm(x, x, norm_mode="paired_fp32")
    mixer = Mamba2Mixer(32, d_state=5, headdim=16)
    with pytest.raises(ValueError, match="norm_mode.*metal"):
        mixer(torch.ones(1, 1, 32), backend="reference", norm_mode="paired_fp32")


def test_experimental_norm_keeps_module_hooks_and_parameter_identity():
    mixer = Mamba2Mixer(32, d_state=5, headdim=16).to("mps")
    parameter = mixer.norm.weight
    observed = []
    handle = mixer.norm.register_forward_hook(lambda _module, _args, result: observed.append(result))
    try:
        output = mixer(torch.ones(1, 1, 32, device="mps"), chunk_size=16,
                       conv_mode="fallback", norm_mode="paired_fp32")
    finally:
        handle.remove()
    assert len(observed) == 1 and observed[0].shape == (1, 1, 64)
    assert mixer.norm.weight is parameter and output.shape == (1, 1, 32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paired_policy_explicitly_keeps_low_precision_mixer_native(dtype):
    torch.manual_seed(117)
    mixer = Mamba2Mixer(32, d_state=5, headdim=16, dtype=dtype).to("mps")
    hidden = torch.randn(1, 1, 32).to(device="mps", dtype=dtype)
    for options in ({}, {"norm_mode": "paired_fp32"}):
        mixer.zero_grad(set_to_none=True)
        output = mixer(hidden, chunk_size=16, conv_mode="fallback", **options)
        output.float().sum().backward()
        values = [output.detach().clone(), *(p.grad.clone() for p in mixer.parameters())]
        if not options:
            native = values
        else:
            assert all(torch.equal(a, b) for a, b in zip(values, native))

