import io

import pytest
import torch


def control(parameters):
    from mamba_ssd.training import MasterAdamW

    return MasterAdamW(parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)


def test_fp16_zero_gradient_uses_float32_optimizer_arithmetic():
    native = torch.nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float16))
    native.grad = torch.zeros_like(native)
    baseline = torch.optim.AdamW([native], lr=1e-3, eps=1e-8, weight_decay=0.0, foreach=False)
    baseline.step()
    assert torch.isnan(native).all()
    parameter = torch.nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float16))
    before = parameter.detach().clone()
    optimizer = control([("weight", parameter)])
    parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    assert torch.equal(parameter, before)
    assert torch.isfinite(parameter).all()
    state = optimizer.optimizer.state[optimizer.masters[0]]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_updates_match_standard_float32_adamw_with_exact_rounded_gradients(dtype, device):
    from mamba_ssd.training import MasterAdamW

    parameter = torch.nn.Parameter(torch.tensor([0.125, -0.375, 1.5], dtype=dtype, device=device))
    expected = torch.nn.Parameter(parameter.detach().float().clone())
    options = {"lr": 0.003, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.02}
    optimizer = MasterAdamW([("weight", parameter)], **options)
    reference = torch.optim.AdamW([expected], **options, foreach=False, fused=False)
    for index in range(6):
        optimizer.zero_grad()
        gradient = torch.tensor([index * 1e-4, -0.2, 0.0], dtype=dtype, device=device)
        parameter.grad = gradient
        reference.zero_grad(set_to_none=True)
        expected.grad = gradient.float().clone()
        reference.step()
        optimizer.step()
        torch.testing.assert_close(optimizer.masters[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(parameter, expected.to(dtype), rtol=0, atol=0)
        assert parameter.dtype == dtype and torch.equal(parameter.grad, gradient)
        if dtype == torch.float32:
            assert optimizer.masters[0] is parameter


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_serialized_resume_keeps_unrounded_masters_and_moments(dtype, device):
    parameter = torch.nn.Parameter(torch.tensor([0.125, -0.375, 1.5], dtype=dtype, device=device))
    optimizer = control([("weight", parameter)])
    for _ in range(3):
        optimizer.zero_grad()
        parameter.grad = torch.tensor([0.05, -0.02, 0.001], dtype=dtype, device=device)
        optimizer.step()
    assert not torch.equal(optimizer.masters[0], parameter.float())
    stream = io.BytesIO()
    torch.save(optimizer.state_dict(), stream)
    stream.seek(0)
    restored = torch.nn.Parameter(torch.zeros_like(parameter))
    resumed = control([("weight", restored)])
    resumed.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
    for _ in range(4):
        for weight, opt in ((parameter, optimizer), (restored, resumed)):
            opt.zero_grad()
            weight.grad = torch.tensor([0.001, -0.04, -0.02], dtype=dtype, device=device)
            opt.step()
        torch.testing.assert_close(restored, parameter, rtol=0, atol=0)
        torch.testing.assert_close(resumed.masters[0], optimizer.masters[0], rtol=0, atol=0)
        for name in ("step", "exp_avg", "exp_avg_sq"):
            a = resumed.optimizer.state[resumed.masters[0]][name]
            b = optimizer.optimizer.state[optimizer.masters[0]][name]
            torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)


def test_none_gradient_clears_stale_master_gradient_and_skips_update():
    parameters = [
        torch.nn.Parameter(torch.tensor([value], dtype=torch.float16)) for value in (1, 2)
    ]
    optimizer = control(zip(("left", "right"), parameters))
    for p in parameters:
        p.grad = torch.ones_like(p)
    optimizer.step()
    before = optimizer.masters[1].detach().clone()
    step = optimizer.optimizer.state[optimizer.masters[1]]["step"].clone()
    parameters[1].grad = None
    optimizer.step()
    torch.testing.assert_close(optimizer.masters[1], before, rtol=0, atol=0)
    assert torch.equal(optimizer.optimizer.state[optimizer.masters[1]]["step"], step)


def test_tied_parameter_gets_one_master_and_duplicate_aliases_are_rejected():
    from mamba_ssd.training import MasterAdamW

    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(4, 4, dtype=torch.float16)
    model.output = torch.nn.Linear(4, 4, bias=False, dtype=torch.float16)
    model.output.weight = model.embedding.weight
    optimizer = control(model.named_parameters())
    assert len(optimizer.masters) == 1
    output = model.output(model.embedding(torch.tensor([0, 1, 3])))
    output.float().square().sum().backward()
    optimizer.step()
    assert model.output.weight is model.embedding.weight
    assert torch.isfinite(model.embedding.weight).all()
    with pytest.raises(ValueError, match="duplicate"):
        MasterAdamW(
            model.named_parameters(remove_duplicate=False),
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0,
        )


def test_resume_rejects_different_parameter_identity():
    source = control([("weight", torch.nn.Parameter(torch.ones(2, dtype=torch.float16)))])
    other = control([("bias", torch.nn.Parameter(torch.ones(2, dtype=torch.float16)))])
    with pytest.raises(ValueError, match="identity"):
        other.load_state_dict(source.state_dict())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_tensor_payload_estimate_matches_allocated_state_and_deduplicates_aliases(dtype, device):
    parameters = [
        torch.nn.Parameter(torch.ones(3, dtype=dtype, device=device)),
        torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=device)),
    ]
    optimizer = control(zip(("weight", "D"), parameters))
    for p in parameters:
        p.grad = torch.ones_like(p)
    optimizer.step()
    tensors = [*parameters, *optimizer.masters]
    tensors += [p.grad for p in tensors]
    tensors += [
        optimizer.optimizer.state[p][name]
        for p in optimizer.masters
        for name in ("exp_avg", "exp_avg_sq")
    ]
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    report = optimizer.tensor_storage_estimate()
    assert report["tensor_payload_training_bytes"] == sum(storage.values())
    assert report["parameter_count"] == 5
    assert report["unique_parameter_tensors"] == 2
    assert report["extra_master_parameters_bytes"] == (0 if dtype == torch.float32 else 12)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tiny_metal_model_100_steps_and_checkpoint_resume_are_exact(dtype):
    from mamba_ssd.model import Mamba2LMHeadModel, language_model_loss

    config = {
        "d_model": 32,
        "n_layer": 2,
        "dstate": 5,
        "headdim": 16,
        "ngroups": 2,
        "chunk_size": 16,
        "padded_vocab_size": 32,
    }
    torch.manual_seed(571)
    tokens = torch.randint(1, 32, (2, 8)).to("mps")
    model = Mamba2LMHeadModel(config, dtype=dtype).to("mps")
    optimizer = control(model.named_parameters())
    models = [(model, optimizer)]
    for index in range(100):
        losses = []
        for current, opt in models:
            opt.zero_grad()
            loss = language_model_loss(current(tokens[:, :-1]).logits, tokens[:, 1:])
            assert torch.isfinite(loss)
            loss.backward()
            gradients = [p.grad for p in current.parameters()]
            assert all(g is not None for g in gradients)
            assert torch.isfinite(
                torch.cat([g.detach().flatten().float() for g in gradients])
            ).all()
            opt.step()
            values = [*opt.masters]
            values += [
                opt.optimizer.state[p][name]
                for p in opt.masters
                for name in ("exp_avg", "exp_avg_sq")
            ]
            assert torch.isfinite(torch.cat([v.detach().flatten() for v in values])).all()
            losses.append(loss.detach())
        if len(models) == 2:
            assert torch.equal(losses[0], losses[1])
            for left, right in zip(optimizer.masters, models[1][1].masters):
                assert torch.equal(left, right)
            for left, right in zip(model.parameters(), models[1][0].parameters()):
                assert torch.equal(left, right)
        if index == 49:
            stream = io.BytesIO()
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, stream)
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
            resumed = Mamba2LMHeadModel(config, dtype=dtype).to("mps")
            resumed.load_state_dict(saved["model"], strict=True)
            resumed_optimizer = control(resumed.named_parameters())
            resumed_optimizer.load_state_dict(saved["optimizer"])
            assert resumed.lm_head.weight is resumed.backbone.embedding.weight
            models.append((resumed, resumed_optimizer))

