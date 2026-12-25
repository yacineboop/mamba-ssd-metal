import pytest
import torch
from test_mixed_precision import rounded_inputs
from test_model_training import (
    test_parallel_runner_first_step_and_fresh_model_resume_match_public_model as _check_runner,
)
from test_model_training import (
    test_ssd_runner_rejects_changed_resume_strategy_before_model_load as _check_resume_identity,
)
from test_parallel_time import CONFIG

from mamba_ssd import matrix
from mamba_ssd.metal import ssd_forward
from mamba_ssd.model import Mamba2LMHeadModel, Mamba2Mixer
from mamba_ssd.model_training import run_fixture
from mamba_ssd.reference import recurrent_ssd

NATIVE = "deterministic_row_prefix_native"
COMPATIBLE = "deterministic_row_prefix_time"
POLICIES = (NATIVE, COMPATIBLE)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reverse", [False, True])
def test_source_rounding_and_policy_selection_are_per_graph(dtype, reverse):
    value = 1+torch.finfo(dtype).eps
    inputs = {"x": torch.ones(1, 1, 1, 1, device="mps", dtype=dtype, requires_grad=True),
        "dt": torch.full((1, 1, 1), .5, device="mps", requires_grad=True),
        "A": torch.tensor([-1.], device="mps", requires_grad=True),
        "B": torch.full((1, 1, 1, 1), value, device="mps", dtype=dtype, requires_grad=True),
        "C": torch.full((1, 1, 1, 1), value, device="mps", dtype=dtype, requires_grad=True),
        "dt_bias": torch.zeros(1, device="mps", requires_grad=True)}
    policies = ("deterministic_parallel_native", "deterministic_parallel_time", NATIVE, COMPATIBLE)
    outputs = {p: ssd_forward(**inputs, algorithm="matrix", reduction=p, checkpoint_stride=16)[0]
               for p in policies}
    product = torch.tensor(value*value, dtype=torch.float32)
    rounded = product.to(dtype).float()
    assert not torch.equal(product, rounded)
    for policy in (policies[::-1] if reverse else policies):
        expected = rounded if policy in {"deterministic_parallel_time", COMPATIBLE} else product
        gradients = torch.autograd.grad(outputs[policy].sum(), (inputs["dt"], inputs["dt_bias"]))
        for gradient in gradients:
            torch.testing.assert_close(gradient.cpu().reshape(()), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("chunk", [16, 64])
def test_native_prefix_full_vjp_matches_rounded_input_fp64_diagnostic(dtype, gated, chunk):
    inputs = rounded_inputs(dtype, 65, 2)
    if not gated:
        inputs.pop("z")
    gen = torch.Generator().manual_seed(173)
    dy = torch.randn(inputs["x"].shape, generator=gen).to(dtype)
    ds = torch.randn(inputs["initial_states"].shape, generator=gen)
    cpu = {k: v.double().requires_grad_() for k, v in inputs.items()}
    gpu = {k: v.to("mps").requires_grad_() for k, v in inputs.items()}
    options = {"dt_softplus": True, "dt_limit": (.01, .8)}
    y, state = recurrent_ssd(**cpu, **options)
    expected = torch.autograd.grad((y, state), tuple(cpu.values()), (dy.double(), ds.double()))
    actual_y, actual_state = ssd_forward(**gpu, **options, algorithm="matrix", reduction=NATIVE,
        checkpoint_stride=chunk)
    actual = torch.autograd.grad((actual_y, actual_state), tuple(gpu.values()), (dy.to("mps"), ds.to("mps")))
    for value, reference, original_dtype in ((actual_y, y, dtype), (actual_state, state, torch.float32),
            *((a, e, inputs[k].dtype) for k, a, e in zip(inputs, actual, expected))):
        assert value.dtype == original_dtype
        torch.testing.assert_close(value.cpu().double(), reference.detach().to(original_dtype).double(),
            rtol=max(torch.finfo(original_dtype).eps, 3e-5), atol=3e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("length,chunk", [(7, 16), (65, 64)])
def test_prefix_final_state_only_gradient_and_tail(dtype, policy, length, chunk):
    inputs = rounded_inputs(dtype, length, 2)
    inputs.pop("z")
    for name in ("x", "B", "C", "D"):
        inputs[name].zero_()
    cpu = {k: v.double().requires_grad_() for k, v in inputs.items()}
    gpu = {k: v.to("mps").requires_grad_() for k, v in inputs.items()}
    options = {"dt_softplus": True, "dt_limit": (.01, .8)}
    _, reference_state = recurrent_ssd(**cpu, **options)
    _, state = ssd_forward(**gpu, **options, algorithm="matrix", reduction=policy, checkpoint_stride=chunk)
    expected = torch.autograd.grad(reference_state.sum(), tuple(cpu.values()), allow_unused=True)
    actual = torch.autograd.grad(state.sum(), tuple(gpu.values()))
    for name, value, reference in zip(inputs, actual, expected):
        reference = torch.zeros_like(inputs[name], dtype=torch.float64) if reference is None else reference
        torch.testing.assert_close(value.cpu().double(), reference.to(inputs[name].dtype).double(),
            rtol=max(torch.finfo(inputs[name].dtype).eps, 3e-5), atol=3e-5, msg=name)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("policy,legacy", [(NATIVE, "deterministic_parallel_native"),
                                          (COMPATIBLE, "deterministic_parallel_time")])
def test_real_ineligible_group_uses_original_public_vjp(monkeypatch, dtype, policy, legacy):
    inputs = rounded_inputs(dtype, 1, 2)
    inputs.pop("z")
    actual_prepare, groups = matrix._row_prefix_kernel, []

    def record(config, stage):
        library, group = actual_prepare(config, stage)
        groups.append(group)
        assert library is matrix._kernel(config, stage)
        assert ((dict(config)["Q"]+31)//32)*32 > library.ssd.max_threads_per_threadgroup
        return library, group

    monkeypatch.setattr(matrix, "_row_prefix_kernel", record)
    results = []
    for reduction in (legacy, policy):
        gpu = {k: v.to("mps").requires_grad_() for k, v in inputs.items()}
        y, state = ssd_forward(**gpu, dt_softplus=True, algorithm="matrix", reduction=reduction,
            checkpoint_stride=1032)
        gradients = torch.autograd.grad((y.sum()+state.sum()), tuple(gpu.values()))
        results.append([v.detach().cpu() for v in (y, state, *gradients)])
    assert groups == [32]
    assert all(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
               for a, b in zip(*results))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("policy", POLICIES)
def test_prefix_keeps_lm_prefill_and_cached_decode(dtype, policy):
    torch.manual_seed(177)
    model = Mamba2LMHeadModel(CONFIG, dtype=dtype).to("mps").eval()
    tokens = torch.randint(0, CONFIG["vocab_size"], (2, 8), generator=torch.Generator().manual_seed(178)).to("mps")
    with torch.no_grad():
        old, old_cache = model(tokens[:, :-1], return_cache=True, conv_mode="fallback")
        new, new_cache = model(tokens[:, :-1], return_cache=True, conv_mode="fallback", ssd_reduction=policy)
        assert torch.equal(old.logits, new.logits)
        old, old_cache = model(tokens[:, -1:], caches=old_cache, return_cache=True, conv_mode="fallback")
        new, new_cache = model(tokens[:, -1:], caches=new_cache, return_cache=True, conv_mode="fallback", ssd_reduction=policy)
        assert torch.equal(old.logits, new.logits)
        for a, b in zip(old_cache, new_cache):
            assert torch.equal(a.conv_state, b.conv_state) and torch.equal(a.ssm_state, b.ssm_state)


@pytest.mark.parametrize("policy", POLICIES)
def test_prefix_requires_explicit_matrix_metal_before_loading(tmp_path, policy):
    inputs = {k: v.to("mps") for k, v in rounded_inputs(torch.float16, 7, 2).items()}
    with pytest.raises(ValueError, match="requires matrix"):
        ssd_forward(**inputs, reduction=policy)
    mixer = Mamba2Mixer(32, d_state=5, headdim=16)
    with pytest.raises(ValueError, match="requires the metal backend"):
        mixer(torch.ones(1, 1, 32), backend="reference", ssd_reduction=policy)
    with pytest.raises(ValueError, match="ssd_reduction"):
        run_fixture(tmp_path / "missing", tmp_path / "rejected", device="cpu", backend="reference",
            conv_mode="fallback", before_step=lambda _: None, ssd_reduction=policy)
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("policy", POLICIES)
def test_prefix_model_first_update_and_fresh_resume(tmp_path, dtype, policy):
    _check_runner(tmp_path, dtype, policy)


@pytest.mark.parametrize("saved,other", [(a, b) for a in POLICIES for b in
    ("deterministic_matrix", "deterministic_parallel_native", "deterministic_parallel_time", *POLICIES) if a != b])
def test_prefix_checkpoint_identity_rejects_a_changed_policy(tmp_path, saved, other):
    _check_resume_identity(tmp_path, saved, other)

