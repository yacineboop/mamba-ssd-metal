import ast
import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from mamba_ssd.block_reference import mixer_fp64
from mamba_ssd.model import Mamba2LMHeadModel, Mamba2Mixer, MixerCache, RMSNorm, language_model_loss
from mamba_ssd.workloads import MODELS, model_config


def official_constructor():
    root = Path(__file__).resolve().parents[1] / "third_party" / "mamba_reference"
    provenance = json.loads((root / "provenance.json").read_text())
    source = (root / "mamba2.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == provenance["files"]["mamba2.py"]["sha256"]
    module = ast.parse(source)
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Mamba2")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    constructor = ast.ClassDef(
        name="OfficialConstructor",
        bases=[
            ast.Attribute(value=ast.Name(id="nn", ctx=ast.Load()), attr="Module", ctx=ast.Load())
        ],
        keywords=[],
        body=[init],
        decorator_list=[],
    )
    tree = ast.fix_missing_locations(ast.Module(body=[constructor], type_ignores=[]))

    def norm_factory(width, *, eps, device, dtype, **_unused):
        return nn.RMSNorm(width, eps=eps, device=device, dtype=dtype)

    scope = {"nn": nn, "torch": torch, "math": math, "RMSNormGated": norm_factory}
    exec(compile(tree, str(root / "mamba2.py"), "exec"), scope)
    return scope["OfficialConstructor"]


def official_model_constructor():
    root = Path(__file__).resolve().parents[1] / "third_party" / "mamba_reference"
    provenance = json.loads((root / "provenance.json").read_text())
    scope = {
        "nn": nn,
        "torch": torch,
        "math": math,
        "copy": copy,
        "partial": partial,
        "dataclass": dataclass,
        "field": field,
        "RMSNorm": nn.RMSNorm,
        "Mamba2": official_constructor(),
    }

    def unavailable(*_args, **_kwargs):
        raise AssertionError(
            "constructor test may not invoke a substituted forward or model family"
        )

    scope.update(
        {
            name: unavailable
            for name in ("Mamba", "Mamba3", "MHA", "GatedMLP", "layer_norm_fn", "rms_norm_fn")
        }
    )
    selections = {
        "config_mamba.py": {"MambaConfig": None},
        "block.py": {"Block": {"__init__"}},
        "mixer_seq_simple.py": {
            "create_block": None,
            "_init_weights": None,
            "MixerModel": {"__init__"},
            "MambaLMHeadModel": {"__init__", "tie_weights"},
        },
    }
    for filename, names in selections.items():
        source = (root / filename).read_bytes()
        assert hashlib.sha256(source).hexdigest() == provenance["files"][filename]["sha256"]
        body = []
        for node in ast.parse(source).body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name not in names:
                continue
            methods = names[node.name]
            if methods is not None:
                node.body = [
                    n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods
                ]
                node.bases = [
                    ast.Attribute(
                        value=ast.Name(id="nn", ctx=ast.Load()), attr="Module", ctx=ast.Load()
                    )
                ]
            body.append(node)
        tree = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
        exec(compile(tree, str(root / filename), "exec"), scope)
    return scope["MambaLMHeadModel"], scope["MambaConfig"]


def official_config(config, constructor):
    return constructor(
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        vocab_size=config["vocab_size"],
        ssm_cfg={
            "layer": "Mamba2",
            "d_state": config["dstate"],
            "headdim": config["headdim"],
            "ngroups": config["ngroups"],
            "d_conv": config["d_conv"],
        },
        pad_vocab_size_multiple=16,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mixer_initializer_and_checkpoint_names_match_pinned_constructor(dtype):
    ctor = official_constructor()
    opts = {"d_state": 5, "headdim": 16, "ngroups": 2, "dtype": dtype}
    torch.manual_seed(117)
    expected = ctor(32, **opts)
    torch.manual_seed(117)
    actual = Mamba2Mixer(32, **opts)
    assert list(actual.state_dict()) == list(expected.state_dict())
    for name, value in actual.state_dict().items():
        ref = expected.state_dict()[name]
        assert value.dtype == ref.dtype, name
        torch.testing.assert_close(value, ref, rtol=0, atol=0, msg=name)
    assert actual.D.dtype == torch.float32
    assert all(p._no_weight_decay for p in (actual.D, actual.dt_bias, actual.A_log))


def independent_mixer(weights, hidden, heads, groups, state_size, conv_width, cache=None):
    batch, length = hidden.shape[:2]
    inner, channels = weights["out_proj.weight"].shape[1], weights["conv1d.weight"].shape[0]
    p = inner // heads
    projected = hidden @ weights["in_proj.weight"].T
    z, raw, dt = torch.split(projected, [inner, channels, heads], dim=-1)
    history = hidden.new_zeros(batch, channels, conv_width) if cache is None else cache.conv_state
    state = hidden.new_zeros(batch, heads, p, state_size) if cache is None else cache.ssm_state
    group = torch.arange(heads) // (heads // groups)
    outputs = []
    for t in range(length):
        history = torch.cat((history[:, :, 1:], raw[:, t, :, None]), dim=-1)
        conv = sum(history[:, :, j] * weights["conv1d.weight"][:, 0, j] for j in range(conv_width))
        conv = conv + weights["conv1d.bias"]
        activated = conv * torch.sigmoid(conv)
        x, b, c = torch.split(activated, [inner, groups * state_size, groups * state_size], -1)
        x = x.reshape(batch, heads, p)
        b = b.reshape(batch, groups, state_size)[:, group]
        c = c.reshape(batch, groups, state_size)[:, group]
        delta = F.softplus(dt[:, t] + weights["dt_bias"])
        a = -torch.exp(weights["A_log"])
        state = (
            torch.exp(delta * a)[:, :, None, None] * state
            + (delta[:, :, None] * x)[:, :, :, None] * b[:, :, None]
        )
        y = (state * c[:, :, None]).sum(-1) + weights["D"][None, :, None] * x
        gated = y.flatten(1) * z[:, t] * torch.sigmoid(z[:, t])
        grouped = gated.reshape(batch, groups, inner // groups)
        normalized = F.rms_norm(grouped, (inner // groups,), eps=1e-5).reshape(batch, inner)
        outputs.append((normalized * weights["norm.weight"]) @ weights["out_proj.weight"].T)
    return torch.stack(outputs, 1), MixerCache(history, state)


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("nonzero_cache", [False, True])
def test_mps_full_mixer_outputs_all_gradients_and_cache_against_independent_fp64(
    groups, nonzero_cache
):
    torch.manual_seed(19)
    model = Mamba2Mixer(32, d_state=5, headdim=16, ngroups=groups).to("mps")
    hidden = torch.randn(2, 7, 32).to("mps").requires_grad_()
    weights = {
        name: value.detach().cpu().double().requires_grad_()
        for name, value in model.named_parameters()
    }
    cpu_input = hidden.detach().cpu().double().requires_grad_()
    gen = torch.Generator().manual_seed(20)
    cache = model.allocate_cache(2)
    if nonzero_cache:
        cache = MixerCache(
            torch.randn(cache.conv_state.shape, generator=gen).to("mps"),
            torch.randn(cache.ssm_state.shape, generator=gen).to("mps"),
        )
    cache = MixerCache(*(v.requires_grad_() for v in (cache.conv_state, cache.ssm_state)))
    cpu_cache = MixerCache(
        *(v.detach().cpu().double().requires_grad_() for v in (cache.conv_state, cache.ssm_state))
    )
    actual, next_cache = model(hidden, chunk_size=16, cache=cache, return_cache=True)
    expected, expected_cache = independent_mixer(weights, cpu_input, 4, groups, 5, 4, cpu_cache)
    dy, dc, ds = [
        torch.randn(v.shape, generator=gen)
        for v in (actual, next_cache.conv_state, next_cache.ssm_state)
    ]
    gpu_variables = (hidden, *model.parameters(), cache.conv_state, cache.ssm_state)
    cpu_variables = (cpu_input, *weights.values(), cpu_cache.conv_state, cpu_cache.ssm_state)
    expected_grad = torch.autograd.grad(
        (expected, expected_cache.conv_state, expected_cache.ssm_state),
        cpu_variables,
        (dy.double(), dc.double(), ds.double()),
    )
    actual_grad = torch.autograd.grad(
        (actual, next_cache.conv_state, next_cache.ssm_state),
        gpu_variables,
        tuple(v.to("mps") for v in (dy, dc, ds)),
    )
    for name, a, e in zip(
        ("output", "conv_cache", "ssm_cache"),
        (actual, next_cache.conv_state, next_cache.ssm_state),
        (expected, expected_cache.conv_state, expected_cache.ssm_state),
    ):
        torch.testing.assert_close(a.cpu().double(), e, rtol=3e-5, atol=3e-5, msg=name)
    for name, a, e in zip(
        ("input", *weights, "conv_initial", "ssm_initial"), actual_grad, expected_grad
    ):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4, msg=name)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("conv_mode", ["fused", "fallback"])
def test_mixed_mixer_gradients_and_explicit_state_storage(dtype, conv_mode):
    torch.manual_seed(71)
    model = Mamba2Mixer(32, d_state=5, headdim=16, ngroups=2, dtype=dtype).to("mps")
    hidden = torch.randn(2, 9, 32).to("mps", dtype).requires_grad_()
    y, model_cache = model(hidden, chunk_size=16, conv_mode=conv_mode, return_cache=True)
    y32, fp32_cache = model(
        hidden, chunk_size=16, conv_mode=conv_mode, return_cache=True, state_precision="fp32"
    )
    assert y.dtype == dtype and model_cache.conv_state.dtype == dtype
    assert model_cache.ssm_state.dtype == dtype and fp32_cache.ssm_state.dtype == torch.float32
    torch.testing.assert_close(y, y32, rtol=0, atol=0)
    torch.testing.assert_close(
        model_cache.ssm_state, fp32_cache.ssm_state.to(dtype), rtol=0, atol=0
    )
    gradients = torch.autograd.grad(
        y.float().square().sum() + fp32_cache.ssm_state.square().sum(),
        (hidden, *model.parameters()),
    )
    for name, grad, parameter in zip(
        ("input", *(n for n, _ in model.named_parameters())),
        gradients,
        (hidden, *model.parameters()),
    ):
        assert grad.dtype == parameter.dtype and torch.isfinite(grad).all(), name


def test_fp32_partitioned_mixer_cache_and_no_history_alias():
    torch.manual_seed(41)
    model = Mamba2Mixer(32, d_state=5, headdim=16, ngroups=2).to("mps")
    x = torch.randn(2, 17, 32).to("mps")
    with torch.no_grad():
        expected, full_cache = model(x, chunk_size=16, return_cache=True)
        cache, parts = model.allocate_cache(2), []
        for start, end in ((0, 1), (1, 3), (3, 10), (10, 17)):
            old = MixerCache(cache.conv_state.clone(), cache.ssm_state.clone())
            out, new = model(x[:, start:end], cache=cache, chunk_size=16, return_cache=True)
            torch.testing.assert_close(cache.conv_state, old.conv_state, rtol=0, atol=0)
            torch.testing.assert_close(cache.ssm_state, old.ssm_state, rtol=0, atol=0)
            assert new.conv_state.is_contiguous()
            assert (
                new.conv_state.untyped_storage().nbytes()
                == new.conv_state.numel() * new.conv_state.element_size()
            )
            parts.append(out)
            cache = new
    torch.testing.assert_close(torch.cat(parts, 1), expected, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(cache.conv_state, full_cache.conv_state, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(cache.ssm_state, full_cache.ssm_state, rtol=3e-5, atol=3e-5)


def tiny_config():
    return {
        "d_model": 32,
        "n_layer": 2,
        "vocab_size": 31,
        "padded_vocab_size": 32,
        "dstate": 5,
        "headdim": 16,
        "ngroups": 2,
        "d_conv": 4,
    }


def test_tied_model_input_target_counts_and_optimizer_update():
    torch.manual_seed(42)
    cpu = Mamba2LMHeadModel(tiny_config())
    gpu = copy.deepcopy(cpu).to("mps")
    assert gpu.lm_head.weight is gpu.backbone.embedding.weight
    ids = torch.randint(0, 31, (2, 8))
    optimizers = [
        torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0, foreach=False)
        for model in (cpu, gpu)
    ]
    losses = []
    for model, optimizer, device, backend in zip(
        (cpu, gpu), optimizers, ("cpu", "mps"), ("reference", "metal")
    ):
        logits = model(ids[:, :-1].to(device), backend=backend, chunk_size=16).logits
        assert logits.shape == (2, 7, 32)
        loss = language_model_loss(logits, ids[:, 1:].to(device))
        loss.backward()
        optimizer.step()
        losses.append(loss.detach().cpu())
    torch.testing.assert_close(*losses, rtol=1e-5, atol=1e-5)
    for (name, actual), expected in zip(gpu.named_parameters(), cpu.parameters()):
        torch.testing.assert_close(
            actual.detach().cpu(), expected.detach(), rtol=1e-4, atol=1e-5, msg=name
        )


@pytest.mark.parametrize("size", list(MODELS))
def test_all_five_model_parameter_counts_without_large_allocations(size):
    cfg = model_config(size)
    model = Mamba2LMHeadModel.from_model_size(size, device="meta", dtype=torch.bfloat16)
    official = official_constructor()(cfg["d_model"], device="meta", dtype=torch.bfloat16)
    per_mixer = sum(p.numel() for p in official.parameters())
    expected = (
        cfg["padded_vocab_size"] * cfg["d_model"]
        + cfg["n_layer"] * (per_mixer + cfg["d_model"])
        + cfg["d_model"]
    )
    assert sum(p.numel() for p in model.parameters()) == expected
    assert len(model.backbone.layers) == cfg["n_layer"]
    assert model.lm_head.weight is model.backbone.embedding.weight
    source_model, config_constructor = official_model_constructor()
    expected_model = source_model(
        official_config(cfg, config_constructor), device="meta", dtype=torch.bfloat16
    )
    assert list(model.state_dict()) == list(expected_model.state_dict())
    for name, value in model.state_dict().items():
        assert value.shape == expected_model.state_dict()[name].shape, name
        assert value.dtype == expected_model.state_dict()[name].dtype, name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_whole_model_initializer_padding_names_and_tying_match_pinned_source(dtype):
    source_model, config_constructor = official_model_constructor()
    config = tiny_config()
    torch.manual_seed(211)
    expected = source_model(official_config(config, config_constructor), dtype=dtype)
    torch.manual_seed(211)
    actual = Mamba2LMHeadModel(config, dtype=dtype)
    assert list(actual.state_dict()) == list(expected.state_dict())
    assert actual.backbone.embedding.weight.shape == (32, 32)
    assert expected.lm_head.weight is expected.backbone.embedding.weight
    assert actual.lm_head.weight is actual.backbone.embedding.weight
    for name, value in actual.state_dict().items():
        ref = expected.state_dict()[name]
        assert value.dtype == ref.dtype, name
        torch.testing.assert_close(value, ref, rtol=0, atol=0, msg=name)


def test_fused_residual_norm_avoids_extra_model_dtype_rounding():
    norm = RMSNorm(4, dtype=torch.bfloat16)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    residual = torch.tensor([[0.002, -0.002, 0.006, -0.006]], dtype=torch.float32)
    total = x.float() + residual
    actual = norm(total, output_dtype=torch.bfloat16)
    expected = F.rms_norm(total, (4,), norm.weight.float(), eps=1e-5).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, norm(total.bfloat16()))


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("nonzero_cache", [False, True])
def test_chunked_block_oracle_against_token_loop_all_gradients(groups, nonzero_cache):
    torch.manual_seed(87)
    source = Mamba2Mixer(32, d_state=5, headdim=16, ngroups=groups)
    weights = {k: v.detach().double().requires_grad_() for k, v in source.state_dict().items()}
    hidden = torch.randn(2, 7, 32, dtype=torch.float64, requires_grad=True)
    old_cache = source.allocate_cache(2)
    cache = MixerCache(
        *(
            torch.randn_like(v.double()) if nonzero_cache else v.double()
            for v in (old_cache.conv_state, old_cache.ssm_state)
        )
    )
    cache = MixerCache(*(v.requires_grad_() for v in (cache.conv_state, cache.ssm_state)))
    actual, (conv, state) = mixer_fp64(
        weights,
        hidden,
        d_state=5,
        headdim=16,
        ngroups=groups,
        cache=(cache.conv_state, cache.ssm_state),
        time_block=3,
    )
    expected, expected_cache = independent_mixer(weights, hidden, 4, groups, 5, 4, cache)
    actual_values = (actual, conv, state)
    expected_values = (expected, expected_cache.conv_state, expected_cache.ssm_state)
    cotangents = tuple(torch.randn_like(v) for v in actual_values)
    variables = (hidden, *weights.values(), cache.conv_state, cache.ssm_state)
    actual_grad = torch.autograd.grad(actual_values, variables, cotangents)
    expected_grad = torch.autograd.grad(expected_values, variables, cotangents)
    for a, e in zip((*actual_values, *actual_grad), (*expected_values, *expected_grad)):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend,device", [("reference", "cpu"), ("metal", "mps")])
def test_full_model_cached_tokens_and_partitions_match_prefill(backend, device):
    torch.manual_seed(63)
    model = Mamba2LMHeadModel(tiny_config()).to(device).eval()
    tokens = torch.randint(0, 31, (2, 17)).to(device)
    with torch.no_grad():
        full, expected_cache = model(tokens, backend=backend, chunk_size=16, return_cache=True)
        cache = model.allocate_inference_cache(2)
        pieces = []
        for start, stop in ((0, 7), (7, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17)):
            piece, cache = model(
                tokens[:, start:stop],
                backend=backend,
                chunk_size=16,
                caches=cache,
                return_cache=True,
            )
            pieces.append(piece.logits)
        last = model(tokens, backend=backend, chunk_size=16, num_last_tokens=1).logits
    torch.testing.assert_close(torch.cat(pieces, 1), full.logits, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(last, full.logits[:, -1:], rtol=3e-5, atol=3e-5)
    assert len(cache) == len(model.backbone.layers)
    for observed, expected in zip(cache, expected_cache):
        torch.testing.assert_close(observed.conv_state, expected.conv_state, rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(observed.ssm_state, expected.ssm_state, rtol=3e-5, atol=3e-5)

