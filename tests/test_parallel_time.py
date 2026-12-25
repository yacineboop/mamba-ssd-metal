import pytest
import torch
from test_mixed_precision import rounded_inputs

from mamba_ssd.metal import ssd_forward
from mamba_ssd.model import Mamba2LMHeadModel, Mamba2Mixer, language_model_loss
from mamba_ssd.reference import recurrent_ssd

STRATEGY = "deterministic_parallel_time"
NATIVE_STRATEGY = "deterministic_parallel_native"
CONFIG = {"d_model": 32, "n_layer": 2, "padded_vocab_size": 32, "vocab_size": 29,
          "dstate": 5, "headdim": 16, "ngroups": 2, "chunk_size": 16}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reverse_backward", [False, True])
def test_single_step_source_rounding_is_per_autograd_context(dtype, reverse_backward):
    value = 1.0 + torch.finfo(dtype).eps
    inp = {
        "x": torch.ones(1, 1, 1, 1, device="mps", dtype=dtype, requires_grad=True),
        "dt": torch.full((1, 1, 1), 0.5, device="mps", requires_grad=True),
        "A": torch.tensor([-1.0], device="mps", requires_grad=True),
        "B": torch.full((1, 1, 1, 1), value, device="mps", dtype=dtype, requires_grad=True),
        "C": torch.full((1, 1, 1, 1), value, device="mps", dtype=dtype, requires_grad=True),
        "dt_bias": torch.zeros(1, device="mps", requires_grad=True),
    }
    policies = ("deterministic_matrix", STRATEGY, NATIVE_STRATEGY)
    outputs = {mode: ssd_forward(**inp, algorithm="matrix", reduction=mode,
                               checkpoint_stride=16)[0] for mode in policies}
    assert torch.equal(outputs[policies[0]], outputs[policies[1]])
    product = torch.tensor(value * value)
    expected = {policies[0]: product, STRATEGY: product.to(dtype).float(),
                NATIVE_STRATEGY: product}
    assert not torch.equal(expected[policies[0]], expected[STRATEGY])
    for mode in (policies[::-1] if reverse_backward else policies):
        gradients = torch.autograd.grad(outputs[mode].sum(), (inp["dt"], inp["dt_bias"]))
        for grad in gradients:
            torch.testing.assert_close(grad.cpu().reshape(()), expected[mode], rtol=0, atol=0)


@pytest.mark.parametrize("strategy,dtype,gated", [
    (STRATEGY, torch.float32, False), (STRATEGY, torch.float32, True),
    (STRATEGY, torch.float16, True), (STRATEGY, torch.bfloat16, True),
    *[(NATIVE_STRATEGY, dtype, gated) for dtype in
      (torch.float32, torch.float16, torch.bfloat16) for gated in (False, True)],
])
@pytest.mark.parametrize("chunk", [16, 64])
def test_optin_retains_accurate_fp32_and_direct_gate(strategy, dtype, gated, chunk):
    inp = rounded_inputs(dtype, 65, 2)
    if not gated:
        inp.pop("z")
    generator = torch.Generator().manual_seed(173)
    dy = torch.randn(inp["x"].shape, generator=generator).to(dtype).to("mps")
    ds = torch.randn(inp["initial_states"].shape, generator=generator).to("mps")
    results = []
    for mode in ("deterministic_matrix", strategy):
        gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
        y, state = ssd_forward(**gpu, dt_softplus=True, dt_limit=(0.01, 0.8),
            algorithm="matrix", reduction=mode, checkpoint_stride=chunk)
        grads = torch.autograd.grad((y, state), tuple(gpu.values()), (dy, ds))
        results.append([v.detach().cpu() for v in (y, state, *grads)])
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(*results))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length,chunk", [(7, 16), (65, 64)])
@pytest.mark.parametrize("strategy", [STRATEGY, NATIVE_STRATEGY])
def test_nonzero_state_only_vjp_and_tail_match_independent_fp64(dtype, length, chunk, strategy):
    inp = rounded_inputs(dtype, length, 2)
    inp.pop("z")
    for name in ("x", "B", "C", "D"):
        inp[name].zero_()
    cpu = {k: v.double().requires_grad_() for k, v in inp.items()}
    gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
    _, expected_state = recurrent_ssd(**cpu, dt_softplus=True, dt_limit=(0.01, 0.8))
    _, state = ssd_forward(**gpu, dt_softplus=True, dt_limit=(0.01, 0.8),
        algorithm="matrix", reduction=strategy, checkpoint_stride=chunk)
    expected = torch.autograd.grad(expected_state.sum(), tuple(cpu.values()), allow_unused=True)
    actual = torch.autograd.grad(state.sum(), tuple(gpu.values()))
    torch.testing.assert_close(state.cpu().double(), expected_state, rtol=3e-5, atol=3e-5)
    for name, value, reference in zip(inp, actual, expected):
        reference = torch.zeros_like(inp[name], dtype=torch.float64) if reference is None else reference
        torch.testing.assert_close(value.cpu().double(), reference.to(inp[name].dtype).double(),
            rtol=max(torch.finfo(inp[name].dtype).eps, 3e-5), atol=3e-5, msg=name)


@pytest.mark.parametrize("strategy", [STRATEGY, NATIVE_STRATEGY])
def test_parallel_reduction_requires_matrix_and_explicit_model_backend(strategy):
    inp = {k: v.to("mps") for k, v in rounded_inputs(torch.float16, 7, 2).items()}
    with pytest.raises(ValueError, match="requires matrix"):
        ssd_forward(**inp, reduction=strategy)
    mixer = Mamba2Mixer(32, d_state=5, headdim=16)
    with pytest.raises(ValueError, match="ssd_reduction.*metal"):
        mixer(torch.ones(1, 1, 32), backend="reference", ssd_reduction=strategy)
    with pytest.raises(ValueError, match="ssd_reduction"):
        mixer(torch.ones(1, 1, 32), backend="reference", ssd_reduction="typo")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strategy", [STRATEGY, NATIVE_STRATEGY])
def test_real_lm_forwards_strategy_and_keeps_ties_forward_and_gradients(dtype, strategy):
    torch.manual_seed(175)
    model = Mamba2LMHeadModel(CONFIG, dtype=dtype).to("mps")
    tokens = torch.randint(0, CONFIG["vocab_size"], (2, 8),
        generator=torch.Generator().manual_seed(176)).to("mps")
    assert model.lm_head.weight is model.backbone.embedding.weight
    default = model(tokens[:, :-1], conv_mode="fallback").logits
    chosen = model(tokens[:, :-1], conv_mode="fallback", ssd_reduction=strategy).logits
    assert torch.equal(default, chosen)
    language_model_loss(chosen, tokens[:, 1:]).backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    if strategy == NATIVE_STRATEGY:
        chosen_gradients = [p.grad.detach().clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        language_model_loss(default, tokens[:, 1:]).backward()
        assert all(torch.equal(a.view(torch.uint8), p.grad.view(torch.uint8))
                   for a, p in zip(chosen_gradients, model.parameters()))
    with pytest.raises(ValueError, match="ssd_reduction"):
        model(tokens[:, :-1], conv_mode="fallback", ssd_reduction="typo")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strategy", [STRATEGY, NATIVE_STRATEGY])
def test_optin_does_not_change_prefill_or_cached_recurrent_decode(dtype, strategy):
    torch.manual_seed(177)
    model = Mamba2LMHeadModel(CONFIG, dtype=dtype).to("mps").eval()
    tokens = torch.randint(0, CONFIG["vocab_size"], (2, 8),
        generator=torch.Generator().manual_seed(178)).to("mps")
    with torch.no_grad():
        original, old_cache = model(tokens[:, :-1], return_cache=True, conv_mode="fallback")
        selected, new_cache = model(tokens[:, :-1], return_cache=True, conv_mode="fallback", ssd_reduction=strategy)
        assert torch.equal(original.logits, selected.logits)
        original, old_cache = model(tokens[:, -1:], caches=old_cache, return_cache=True, conv_mode="fallback")
        selected, new_cache = model(tokens[:, -1:], caches=new_cache, return_cache=True,
            conv_mode="fallback", ssd_reduction=strategy)
        assert torch.equal(original.logits, selected.logits)
        for a, b in zip(old_cache, new_cache):
            assert torch.equal(a.conv_state, b.conv_state) and torch.equal(a.ssm_state, b.ssm_state)

