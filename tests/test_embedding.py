import pytest
import torch
from torch.nn import functional as F

from mamba_ssd.embedding import deterministic_embedding


@pytest.fixture
def strict_mode():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


def bytes_equal(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and torch.equal(
        left.contiguous().reshape(-1).view(torch.uint8),
        right.contiguous().reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pattern", ["unique", "duplicates", "all_same"])
def test_full_gradient_matches_fp64_reference_and_repeats(dtype, pattern, strict_mode):
    gen = torch.Generator().manual_seed(741)
    vocabulary, width = 37, 19
    length = {"unique": 13, "duplicates": 257, "all_same": 129}[pattern]
    ids = (torch.arange(length) if pattern == "unique" else
           torch.randint(0, vocabulary, (length,), generator=gen) if pattern == "duplicates"
           else torch.full((length,), 7)).reshape(1, length)
    weight = torch.randn(vocabulary, width, generator=gen).to(dtype)
    dy = torch.randn(1, length, width, generator=gen).to(dtype)
    reference = weight.double().requires_grad_()
    expected, = torch.autograd.grad(F.embedding(ids, reference), reference, dy.double())
    parameter = weight.to("mps").requires_grad_()
    index, incoming = ids.to("mps"), dy.to("mps")
    gradients = []
    for _ in range(3):
        value = deterministic_embedding(parameter, index)
        assert bytes_equal(value.cpu(), F.embedding(ids, weight))
        gradient, = torch.autograd.grad(value, parameter, incoming)
        gradients.append(gradient.cpu())
    assert all(bytes_equal(g, expected.to(dtype)) for g in gradients)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fixed_order_compensation_preserves_cancellation(dtype, strict_mode):
    large = 2**11 if dtype == torch.float16 else 2**24
    incoming = torch.tensor([large, 1, -large], dtype=dtype).reshape(1, 3, 1)
    weight = torch.zeros(11, 1, dtype=dtype, device="mps", requires_grad=True)
    ids = torch.full((1, 3), 7, dtype=torch.int32, device="mps")
    gradient, = torch.autograd.grad(deterministic_embedding(weight, ids), weight, incoming.to("mps"))
    expected = torch.zeros_like(weight, device="cpu")
    expected[7] = 1
    assert bytes_equal(gradient.cpu(), expected)


def test_noncontiguous_weights_indices_and_cotangent(strict_mode):
    gen = torch.Generator().manual_seed(801)
    weight = torch.randn(19, 37, generator=gen).T
    ids = torch.randint(0, 37, (3, 5), generator=gen).T
    dy = torch.randn(5, 3, 38, generator=gen)[..., ::2]
    reference = weight.double().requires_grad_()
    expected, = torch.autograd.grad(F.embedding(ids, reference), reference, dy.double())
    parameter = weight.to("mps").requires_grad_()
    indices = ids.T.contiguous().to("mps").T
    incoming = torch.stack((dy, torch.zeros_like(dy)), -1).flatten(-2).to("mps")[..., ::2]
    assert not parameter.is_contiguous() and not indices.is_contiguous() and not incoming.is_contiguous()
    gradient, = torch.autograd.grad(deterministic_embedding(parameter, indices), parameter, incoming)
    assert bytes_equal(gradient.cpu(), expected.float())


def test_empty_input_returns_full_zero_gradient(strict_mode):
    weight = torch.randn(37, 19, device="mps", requires_grad=True)
    value = deterministic_embedding(weight, torch.empty(0, 3, device="mps", dtype=torch.int64))
    assert value.shape == (0, 3, 19)
    gradient, = torch.autograd.grad(value.sum(), weight)
    assert bytes_equal(gradient.cpu(), torch.zeros(37, 19))


def test_tied_output_weight_accumulates_both_paths_once(strict_mode):
    weight = torch.nn.Parameter(torch.ones(37, 19, device="mps"))
    ids = torch.tensor([[1, 1, 2, 7]], device="mps")
    selected = deterministic_embedding(weight, ids)
    output = F.linear(torch.ones(1, 19, device="mps"), weight)
    (selected.sum() + output.sum()).backward()
    expected = torch.ones(37, 19)
    expected[1] += 2
    expected[2] += 1
    expected[7] += 1
    assert bytes_equal(weight.grad.cpu(), expected)


@pytest.mark.parametrize("invalid", [-1, 37])
def test_invalid_indices_raise_before_gradient_dispatch(invalid):
    weight = torch.ones(37, 19, device="mps", requires_grad=True)
    with pytest.raises(IndexError, match="index"):
        deterministic_embedding(weight, torch.tensor([invalid], device="mps"))


def test_cpu_is_rejected_without_fallback():
    with pytest.raises(ValueError, match="MPS"):
        deterministic_embedding(torch.ones(37, 19), torch.tensor([1, 2]))


def test_no_grad_forward_preserves_native_bits():
    weight = torch.randn(37, 19, device="mps")
    ids = torch.tensor([1, 4, 4], device="mps")
    with torch.no_grad():
        assert bytes_equal(deterministic_embedding(weight, ids).cpu(), F.embedding(ids, weight).cpu())


def test_model_mode_preserves_weights_alias_and_forward_and_supports_strict_backward(strict_mode):
    from mamba_ssd.model import Mamba2LMHeadModel

    config = {"d_model": 32, "n_layer": 2, "padded_vocab_size": 32, "vocab_size": 29,
              "dstate": 5, "headdim": 16, "ngroups": 2, "chunk_size": 16}
    model = Mamba2LMHeadModel(config, device="mps")
    ids = torch.tensor([[1, 1, 2, 7, 2, 1, 7]], device="mps")
    before = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
    native = model(ids, conv_mode="fallback").logits
    value = model(ids, conv_mode="fallback", embedding_mode="deterministic").logits
    assert bytes_equal(native.detach().cpu(), value.detach().cpu())
    value.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.lm_head.weight is model.backbone.embedding.weight
    assert all(bytes_equal(before[n], p.detach().cpu()) for n, p in model.state_dict().items())


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_tiny_model_training_resume_is_bitwise_in_strict_mode(tmp_path, dtype, strict_mode):
    from mamba_ssd.model_training import create_fixture, run_fixture

    config = {"d_model": 32, "n_layer": 2, "padded_vocab_size": 32, "vocab_size": 29,
              "dstate": 5, "headdim": 16, "ngroups": 2, "chunk_size": 16}
    create_fixture(tmp_path / "inputs", config, batch=1, seqlen=7, steps=4, seed=139,
        dtype=dtype, optimizer={"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        workload_id="tiny_deterministic_embedding_resume", scope="unit_diagnostic")
    options = {"device": "mps", "backend": "metal", "conv_mode": "fallback",
               "embedding_mode": "deterministic", "before_step": lambda _: None}
    run_fixture(tmp_path / "inputs", tmp_path / "full", **options, checkpoint_steps=(2,))
    resumed = run_fixture(tmp_path / "inputs", tmp_path / "resumed", **options,
                          resume_from=tmp_path / "full/checkpoint-2.pt")
    a = torch.load(tmp_path / "full/final_checkpoint.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/final_checkpoint.pt", weights_only=True)

    def same(left, right):
        if isinstance(left, torch.Tensor):
            assert bytes_equal(left, right)
        elif isinstance(left, dict):
            assert set(left) == set(right)
            for key, value in left.items():
                same(value, right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for first, second in zip(left, right):
                same(first, second)
        else:
            assert left == right

    for key in ("losses", "model", "optimizer"):
        same(a[key], b[key])
    assert resumed["executed_steps"] == 2
    assert a["determinism"] == {"algorithms": True, "warn_only": False}

