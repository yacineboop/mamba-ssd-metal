import json

import pytest
import torch

from mamba_ssd.model import Mamba2LMHeadModel, language_model_loss
from mamba_ssd.training import MasterAdamW

CONFIG = {"d_model": 32, "n_layer": 2, "padded_vocab_size": 32, "vocab_size": 29,
          "dstate": 5, "headdim": 16, "ngroups": 2, "chunk_size": 16}
OPTIMIZER = {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}


def fixture(path, dtype="float32", steps=3):
    from mamba_ssd.model_training import create_fixture

    return create_fixture(path, CONFIG, batch=2, seqlen=7, steps=steps, seed=137,
                          dtype=dtype, optimizer=OPTIMIZER,
                          workload_id="tiny_fixture_boundary", scope="unit_diagnostic")


def test_fixture_freezes_shared_weights_tokens_shift_and_cpu_rng(tmp_path):
    from mamba_ssd.model_training import load_fixture

    state = torch.random.get_rng_state().clone()
    first, second = tmp_path / "first", tmp_path / "second"
    fixture(first, dtype="bfloat16")
    assert torch.equal(torch.random.get_rng_state(), state)
    fixture(second, dtype="bfloat16")
    spec, weights, tokens = load_fixture(first)
    _, other_weights, other_tokens = load_fixture(second)
    assert tokens.shape == (3, 2, 8) and tokens.dtype == torch.int64
    assert torch.equal(tokens, other_tokens) and int(tokens.max()) < CONFIG["vocab_size"]
    assert all(torch.equal(weights[k], other_weights[k]) for k in weights)
    assert weights["lm_head.weight"].data_ptr() == weights["backbone.embedding.weight"].data_ptr()
    assert weights["backbone.layers.0.mixer.D"].dtype == torch.float32
    assert spec["scored_tokens"] == 3 * 2 * 7
    assert spec["target_policy"] == "tokens[step,:,1:] for inputs tokens[step,:,:-1]"
    with pytest.raises(FileExistsError):
        fixture(first)


@pytest.mark.parametrize("name", ["weights.pt", "tokens.pt"])
def test_training_fixture_rejects_changed_complete_artifact_bytes(tmp_path, name):
    from mamba_ssd.model_training import load_fixture

    fixture(tmp_path / "fixture")
    target = tmp_path / "fixture" / name
    with target.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_fixture(tmp_path / "fixture")


def test_runner_matches_independent_all_step_reference_and_first_step_update(tmp_path):
    from mamba_ssd.model_training import load_fixture, run_fixture

    source, output = tmp_path / "fixture", tmp_path / "run"
    fixture(source)
    spec, weights, tokens = load_fixture(source)
    model = Mamba2LMHeadModel(CONFIG)
    model.load_state_dict(weights)
    optimizer = MasterAdamW(model.named_parameters(), **OPTIMIZER)
    expected_losses = []
    for step in range(3):
        optimizer.zero_grad()
        logits = model(tokens[step, :, :-1], backend="reference", conv_mode="fallback").logits
        loss = language_model_loss(logits, tokens[step, :, 1:])
        loss.backward()
        expected_losses.append(float(loss.detach()))
        if step == 0:
            first_logits = logits.detach().clone()
            first_gradients = {n: p.grad.clone() for n, p in model.named_parameters()}
        optimizer.step()
        if step == 0:
            first_weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    events = []
    report = run_fixture(source, output, device="cpu", backend="reference",
                         conv_mode="fallback", before_step=events.append)
    assert events == ["load_model", "step_0", "step_1", "step_2"]
    assert report["status"] == "diagnostic_completed"
    assert report["counts"] == {"declared_steps": 3, "completed_steps": 3,
                                "failed_steps": 0, "not_run_steps": 0, "scored_tokens": 42}
    assert [r["loss"] for r in report["rows"]] == expected_losses
    actual = torch.load(output / "first_step.pt", weights_only=True)
    assert torch.equal(actual["logits"], first_logits)
    assert set(actual["gradients"]) == set(first_gradients)
    for name, gradient in first_gradients.items():
        assert torch.equal(actual["gradients"][name], gradient)
        assert torch.equal(actual["updated_parameters"][name], first_weights[name])
    final = torch.load(output / "final_checkpoint.pt", weights_only=True)
    assert final["fixture_sha256"] == report["fixture_sha256"]
    assert final["completed_steps"] == spec["steps"]
    restored = Mamba2LMHeadModel(CONFIG)
    restored.load_state_dict(final["model"])
    resumed = MasterAdamW(restored.named_parameters(), **OPTIMIZER)
    resumed.load_state_dict(final["optimizer"])
    for (name, parameter), master, restored_master in zip(
            model.named_parameters(), optimizer.masters, resumed.masters):
        assert torch.equal(final["model"][name], parameter)
        assert torch.equal(master, restored_master)
    with pytest.raises(FileExistsError):
        run_fixture(source, output, device="cpu", backend="reference",
                    conv_mode="fallback", before_step=events.append)


def test_fixture_records_lossless_token_and_parameter_counts(tmp_path):
    fixture(tmp_path / "fixture", steps=1)
    spec = json.loads((tmp_path / "fixture/manifest.json").read_text())
    meta = Mamba2LMHeadModel(CONFIG, device="meta")
    assert spec["parameter_count"] == sum(p.numel() for p in meta.parameters())
    assert spec["stream_tokens"] == 2 * 8 and spec["scored_tokens"] == 2 * 7
    assert spec["optimizer"] == OPTIMIZER


def test_runner_checkpoint_resume_replays_exact_suffix_and_preserves_all_rows(tmp_path):
    from mamba_ssd.model_training import run_fixture

    source = tmp_path / "fixture"
    fixture(source, dtype="bfloat16", steps=6)
    full = run_fixture(source, tmp_path / "full", device="cpu", backend="reference",
                       conv_mode="fallback", before_step=lambda _: None, checkpoint_steps=(3,))
    events = []
    resumed = run_fixture(source, tmp_path / "resume", device="cpu", backend="reference",
                          conv_mode="fallback", before_step=events.append,
                          resume_from=tmp_path / "full/checkpoint-3.pt")
    assert events == ["load_model", "step_3", "step_4", "step_5"]
    assert resumed["counts"] == full["counts"] and resumed["executed_steps"] == 3
    assert [r["loss"] for r in resumed["rows"]] == [r["loss"] for r in full["rows"]]
    a = torch.load(tmp_path / "full/final_checkpoint.pt", weights_only=True)
    b = torch.load(tmp_path / "resume/final_checkpoint.pt", weights_only=True)

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            assert torch.equal(left, right)
        elif isinstance(left, dict):
            assert set(left) == set(right)
            for name in left:
                equal(left[name], right[name])
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right)
            for first, second in zip(left, right):
                equal(first, second)
        else:
            assert left == right

    for name in ("losses", "model", "optimizer"):
        equal(a[name], b[name])


def test_runner_resume_rejects_other_fixture_and_changed_execution_options(tmp_path):
    from mamba_ssd.model_training import run_fixture

    source = tmp_path / "fixture"
    fixture(source, steps=2)
    run_fixture(source, tmp_path / "full", device="cpu", backend="reference",
                conv_mode="fallback", before_step=lambda _: None, checkpoint_steps=(1,))
    other = tmp_path / "other"
    fixture(other, steps=3)
    for path, conv in ((other, "fallback"), (source, "fused")):
        with pytest.raises(ValueError, match="checkpoint.*identity"):
            run_fixture(path, tmp_path / "rejected", device="cpu", backend="reference",
                        conv_mode=conv, before_step=lambda _: None,
                        resume_from=tmp_path / "full/checkpoint-1.pt")


def test_runner_resume_rejects_changed_global_deterministic_mode(tmp_path):
    from mamba_ssd.model_training import run_fixture

    source = tmp_path / "fixture"
    fixture(source, steps=2)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        run_fixture(source, tmp_path / "full", device="cpu", backend="reference",
                    conv_mode="fallback", before_step=lambda _: None, checkpoint_steps=(1,))
        torch.use_deterministic_algorithms(True)
        with pytest.raises(ValueError, match="checkpoint source/runtime identity"):
            run_fixture(source, tmp_path / "rejected", device="cpu", backend="reference",
                        conv_mode="fallback", before_step=lambda _: None,
                        resume_from=tmp_path / "full/checkpoint-1.pt")
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


def test_experimental_norm_checkpoint_records_policy_and_replays_exact_suffix(tmp_path):
    from mamba_ssd.model_training import run_fixture

    source = tmp_path / "fixture"
    fixture(source, steps=4)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    options = {"device": "mps", "backend": "metal", "conv_mode": "fallback",
               "embedding_mode": "deterministic", "norm_mode": "paired_fp32"}
    try:
        torch.use_deterministic_algorithms(True)
        report = run_fixture(source, tmp_path / "full", before_step=lambda _: None,
                             checkpoint_steps=(2,), **options)
        events = []
        run_fixture(source, tmp_path / "resumed", before_step=events.append,
                    resume_from=tmp_path / "full/checkpoint-2.pt", **options)
        assert events == ["load_model", "step_2", "step_3"]
        a = torch.load(tmp_path / "full/final_checkpoint.pt", weights_only=True)
        b = torch.load(tmp_path / "resumed/final_checkpoint.pt", weights_only=True)
        launch = json.loads((tmp_path / "full/launch.json").read_text())
        assert a["options"]["norm_mode"] == launch["options"]["norm_mode"] == "paired_fp32"
        assert report["counts"]["completed_steps"] == 4 and report["counts"]["failed_steps"] == 0

        def identical(left, right):
            if isinstance(left, torch.Tensor):
                assert torch.equal(left, right)
            elif isinstance(left, dict):
                assert set(left) == set(right)
                for name in left:
                    identical(left[name], right[name])
            elif isinstance(left, (tuple, list)):
                assert len(left) == len(right)
                for first, second in zip(left, right):
                    identical(first, second)
            else:
                assert left == right

        for name in ("losses", "model", "optimizer"):
            identical(a[name], b[name])
        with pytest.raises(ValueError, match="checkpoint fixture/execution/progress identity"):
            run_fixture(source, tmp_path / "rejected", before_step=events.append,
                        resume_from=tmp_path / "full/checkpoint-2.pt",
                        **{**options, "norm_mode": "native"})
        assert events == ["load_model", "step_2", "step_3"]
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


@pytest.mark.parametrize("norm_mode", ["typo", "paired_fp32"])
def test_norm_runner_rejects_invalid_cpu_policy_before_loading(tmp_path, norm_mode):
    from mamba_ssd.model_training import run_fixture

    with pytest.raises(ValueError, match="norm_mode"):
        run_fixture(tmp_path / "missing", tmp_path / "rejected", device="cpu",
                    backend="reference", conv_mode="fallback", before_step=lambda _: None,
                    norm_mode=norm_mode)


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                           right.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for name in left:
            assert_tree_equal(left[name], right[name])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("strategy", ["deterministic_parallel_time", "deterministic_parallel_native"])
def test_parallel_runner_first_step_and_fresh_model_resume_match_public_model(tmp_path, dtype, strategy):
    from mamba_ssd.model_training import load_fixture, run_fixture

    source = tmp_path / "fixture"
    fixture(source, dtype=dtype, steps=4)
    _, weights, tokens = load_fixture(source)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        model = Mamba2LMHeadModel(CONFIG, dtype=getattr(torch, dtype))
        model.load_state_dict(weights)
        model = model.to("mps")
        optimizer = MasterAdamW(model.named_parameters(), **OPTIMIZER)
        options = {"conv_mode": "fallback", "embedding_mode": "deterministic",
                   "ssd_reduction": strategy}
        logits = model(tokens[0, :, :-1].to("mps"), **options).logits
        loss = language_model_loss(logits, tokens[0, :, 1:].to("mps"))
        loss.backward()
        expected_logits = logits.detach().cpu()
        expected_gradients = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}
        optimizer.step()
        expected_weights = {n: p.detach().cpu() for n, p in model.named_parameters()}

        full = run_fixture(source, tmp_path / "full", device="mps", backend="metal",
                           before_step=lambda _: None, checkpoint_steps=(2,), **options)
        events = []
        resumed = run_fixture(source, tmp_path / "resumed", device="mps", backend="metal",
                              before_step=events.append,
                              resume_from=tmp_path / "full/checkpoint-2.pt", **options)
        first = torch.load(tmp_path / "full/first_step.pt", weights_only=True)
        assert_tree_equal(first["logits"], expected_logits)
        assert_tree_equal(first["gradients"], expected_gradients)
        assert_tree_equal(first["updated_parameters"], expected_weights)
        a = torch.load(tmp_path / "full/final_checkpoint.pt", weights_only=True)
        b = torch.load(tmp_path / "resumed/final_checkpoint.pt", weights_only=True)
        assert full["counts"]["completed_steps"] == resumed["counts"]["completed_steps"] == 4
        assert resumed["executed_steps"] == 2 and events == ["load_model", "step_2", "step_3"]
        for name in ("losses", "model", "optimizer"):
            assert_tree_equal(a[name], b[name])
        launch = json.loads((tmp_path / "full/launch.json").read_text())
        assert launch["options"]["ssd_reduction"] == a["options"]["ssd_reduction"] == strategy
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


@pytest.mark.parametrize("ssd_reduction", ["typo", "deterministic_parallel_time", "deterministic_parallel_native"])
def test_ssd_runner_rejects_invalid_cpu_policy_before_loading(tmp_path, ssd_reduction):
    from mamba_ssd.model_training import run_fixture

    with pytest.raises(ValueError, match="ssd_reduction"):
        run_fixture(tmp_path / "missing", tmp_path / "rejected", device="cpu",
                    backend="reference", conv_mode="fallback", before_step=lambda _: None,
                    ssd_reduction=ssd_reduction)
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("saved,other", [
    (a, b) for a in ("deterministic_matrix", "deterministic_parallel_time", "deterministic_parallel_native")
    for b in ("deterministic_matrix", "deterministic_parallel_time", "deterministic_parallel_native") if a != b
])
def test_ssd_runner_rejects_changed_resume_strategy_before_model_load(tmp_path, saved, other):
    from mamba_ssd.model_training import run_fixture

    source = tmp_path / "fixture"
    fixture(source, dtype="float16", steps=2)
    options = {"device": "mps", "backend": "metal", "conv_mode": "fallback",
               "embedding_mode": "deterministic", "ssd_reduction": saved}
    run_fixture(source, tmp_path / "full", before_step=lambda _: None, checkpoint_steps=(1,), **options)
    checkpoint = torch.load(tmp_path / "full/checkpoint-1.pt", weights_only=True)
    if saved == "deterministic_matrix":
        assert "ssd_reduction" not in checkpoint["options"]
    else:
        assert checkpoint["options"]["ssd_reduction"] == saved
    events = []
    with pytest.raises(ValueError, match="checkpoint fixture/execution/progress identity"):
        run_fixture(source, tmp_path / "rejected", before_step=events.append,
                    resume_from=tmp_path / "full/checkpoint-1.pt", **{**options, "ssd_reduction": other})
    assert not events and not (tmp_path / "rejected").exists()

