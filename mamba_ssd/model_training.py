import json
import platform
import time
from pathlib import Path

import torch

from .experiments import write_new
from .fixtures import file_sha
from .model import Mamba2LMHeadModel, language_model_loss
from .training import MasterAdamW
from .workloads import UPSTREAM


def _save(path, value):
    with Path(path).open("xb") as stream:
        torch.save(value, stream)
    return {"sha256": file_sha(path), "bytes": Path(path).stat().st_size}


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(item) for item in value)
    return value


def create_fixture(path, config, *, batch, seqlen, steps, seed, dtype, optimizer,
                   workload_id, scope):
    if min(batch, seqlen, steps) < 1:
        raise ValueError("training dimensions and steps must be positive")
    if dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError("training fixture requires FP32/FP16/BF16 storage")
    if not 0 < config["vocab_size"] <= config["padded_vocab_size"]:
        raise ValueError("invalid real/padded vocabulary")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Mamba2LMHeadModel(config, dtype=getattr(torch, dtype))
    gen = torch.Generator().manual_seed(seed + 1)
    tokens = torch.randint(0, config["vocab_size"], (steps, batch, seqlen + 1),
                           generator=gen, dtype=torch.int64)
    parameters = dict(model.named_parameters())
    MasterAdamW([("contract", torch.nn.Parameter(torch.empty(0)))], **optimizer)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    weights = _save(path / "weights.pt", model.state_dict())
    inputs = _save(path / "tokens.pt", tokens)
    spec = {"schema": "mamba2-shared-model-training-fixture/v1", "scope": scope,
        "workload_id": workload_id, "source_commit": UPSTREAM, "config": config,
        "dtype": dtype, "batch": batch, "seqlen": seqlen, "steps": steps,
        "initialization_seed": seed, "tokens_seed": seed + 1,
        "initialization_framework": "torch_CPU", "torch": str(torch.__version__),
        "token_distribution": {"kind": "uniform_integer", "low_inclusive": 0,
                               "high_exclusive": config["vocab_size"]},
        "target_policy": "tokens[step,:,1:] for inputs tokens[step,:,:-1]",
        "stream_tokens": steps * batch * (seqlen + 1),
        "scored_tokens": steps * batch * seqlen,
        "optimizer": optimizer, "clipping": None, "loss_scaling": None, "autocast": False,
        "parameter_count": sum(p.numel() for p in parameters.values()),
        "unique_parameters": {name: {"shape": list(p.shape), "dtype": str(p.dtype)}
                              for name, p in parameters.items()},
        "weight_tying": model.lm_head.weight is model.backbone.embedding.weight,
        "files": {"weights.pt": weights, "tokens.pt": inputs},
        "generator_source_sha256": file_sha(__file__)}
    write_new(path / "manifest.json", spec)
    return spec


def load_fixture(path):
    path = Path(path)
    spec = json.loads((path / "manifest.json").read_text())
    if spec["schema"] != "mamba2-shared-model-training-fixture/v1":
        raise ValueError("unsupported model-training fixture schema")
    for name in ("weights.pt", "tokens.pt"):
        if file_sha(path / name) != spec["files"][name]["sha256"]:
            raise ValueError(f"training fixture checksum mismatch: {name}")
    weights = torch.load(path / "weights.pt", weights_only=True, map_location="cpu")
    tokens = torch.load(path / "tokens.pt", weights_only=True, map_location="cpu")
    if (list(tokens.shape) != [spec["steps"], spec["batch"], spec["seqlen"] + 1]
            or tokens.dtype != torch.int64 or int(tokens.min()) < 0
            or int(tokens.max()) >= spec["config"]["vocab_size"]):
        raise ValueError("training token shape/dtype/vocabulary mismatch")
    return spec, weights, tokens


def _finite(values):
    devices = {}
    for value in values:
        devices.setdefault(value.device, []).append(torch.isfinite(value).all())
    return all(bool(torch.stack(flags).all().item()) for flags in devices.values())


def _synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def _memory(device):
    if device == "mps":
        return {"current_allocated_bytes": torch.mps.current_allocated_memory(),
                "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
                "measurement": "snapshot_not_peak"}
    return {"measurement": "not_measured_CPU"}


def run_fixture(fixture, output, *, device, backend, conv_mode, before_step,
                checkpoint_steps=(), resume_from=None, embedding_mode="native", norm_mode="native",
                ssd_reduction="deterministic_matrix"):
    if (device, backend) not in {("cpu", "reference"), ("mps", "metal")}:
        raise ValueError("training diagnostic supports CPU/reference or MPS/metal")
    if conv_mode not in {"fused", "fallback"}:
        raise ValueError("convolution mode must be explicit fused or fallback")
    if embedding_mode not in {"native", "deterministic"}:
        raise ValueError("embedding_mode must be native or deterministic")
    if embedding_mode == "deterministic" and device != "mps":
        raise ValueError("deterministic embedding mode requires MPS; no CPU fallback")
    if norm_mode not in {"native", "paired_fp32"}:
        raise ValueError("norm_mode must be native or paired_fp32")
    if norm_mode != "native" and device != "mps":
        raise ValueError("norm_mode paired_fp32 requires MPS; no CPU fallback")
    if ssd_reduction not in {"deterministic_matrix", "deterministic_parallel_time",
                             "deterministic_parallel_native", "deterministic_row_prefix_time",
                             "deterministic_row_prefix_native"}:
        raise ValueError("ssd_reduction must be deterministic_matrix, deterministic_parallel_time "
                         "or deterministic_parallel_native, deterministic_row_prefix_time "
                         "or deterministic_row_prefix_native")
    if ssd_reduction != "deterministic_matrix" and device != "mps":
        raise ValueError(f"ssd_reduction {ssd_reduction} requires MPS; no CPU fallback")
    fixture, output = Path(fixture), Path(output)
    spec, weights, tokens = load_fixture(fixture)
    fixture_sha = file_sha(fixture / "manifest.json")
    options = {"backend": backend, "conv_mode": conv_mode}
    if embedding_mode != "native":
        options["embedding_mode"] = embedding_mode
    if norm_mode != "native":
        options["norm_mode"] = norm_mode
    if ssd_reduction != "deterministic_matrix":
        options["ssd_reduction"] = ssd_reduction
    determinism = {"algorithms": torch.are_deterministic_algorithms_enabled(),
                   "warn_only": torch.is_deterministic_algorithms_warn_only_enabled()}
    if (len(set(checkpoint_steps)) != len(checkpoint_steps)
            or any(not isinstance(step, int) or not 0 < step < spec["steps"]
                   for step in checkpoint_steps)):
        raise ValueError("checkpoint positions must be unique intermediate completed-step counts")
    resumed, resume_sha, start_step = None, None, 0
    if resume_from is not None:
        resume_sha = file_sha(resume_from)
        resumed = torch.load(resume_from, weights_only=True, map_location="cpu")
        start_step = resumed["completed_steps"]
        if (resumed["schema"] != "mamba2-model-training-checkpoint/v1"
                or resumed["fixture_sha256"] != fixture_sha or resumed["options"] != options
                or not 0 < start_step < spec["steps"]
                or len(resumed["rows"]) != spec["steps"]
                or resumed["losses"].shape != (start_step,)
                or any(r["step"] != i or r["status"] !=
                       ("completed" if i < start_step else "not_run")
                       for i, r in enumerate(resumed["rows"]))):
            raise ValueError("training checkpoint fixture/execution/progress identity differs")
    output.mkdir(parents=True, exist_ok=False)
    sources = [
        p
        for p in (
            *Path(__file__).parent.glob("*.py"),
            *Path(__file__).parent.joinpath("kernels").glob("*.metal"),
        )
        if not p.name.startswith("._")
    ]
    hashes = {}
    for source in sorted(sources):
        name = str(source.relative_to(Path(__file__).parent))
        hashes[name] = file_sha(source)
        destination = output / "executed_sources" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(source.read_bytes())
    if resumed is not None and (resumed["source_sha256"] != hashes
            or resumed["torch"] != str(torch.__version__)
            or resumed["matmul_precision"] != torch.get_float32_matmul_precision()
            or resumed.get("determinism") != determinism):
        raise ValueError("training checkpoint source/runtime identity differs")
    rows = resumed["rows"] if resumed is not None else [
        {"step": step, "status": "not_run"} for step in range(spec["steps"])]
    write_new(output / "launch.json", {"fixture": str(fixture), "fixture_sha256": fixture_sha,
        "device": device, "options": options, "source_sha256": hashes,
        "determinism": determinism,
        "scope": spec["scope"], "declared_steps": spec["steps"],
        "resume_sha256": resume_sha, "start_step": start_step,
        "checkpoint_steps": list(checkpoint_steps),
        "timing": "compilation_inclusive_compute_diagnostic_not_benchmark",
        "torch": str(torch.__version__), "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(), "matmul_precision": torch.get_float32_matmul_precision()})
    before_step("load_model")
    model = Mamba2LMHeadModel(spec["config"], dtype=getattr(torch, spec["dtype"]))
    native = model.state_dict()
    if (set(native) != set(weights)
            or any(p.shape != weights[n].shape or p.dtype != weights[n].dtype
                   for n, p in native.items())):
        raise ValueError("shared model parameter shape/dtype/set differs")
    model.load_state_dict(weights, strict=True)
    if any(not torch.equal(p, weights[n]) for n, p in model.state_dict().items()):
        raise ValueError("shared model load changed values")
    if resumed is not None:
        if (set(resumed["model"]) != set(native)
                or any(p.shape != resumed["model"][n].shape or p.dtype != resumed["model"][n].dtype
                       for n, p in native.items())):
            raise ValueError("training checkpoint model identity differs")
        model.load_state_dict(resumed["model"], strict=True)
    del native, weights
    model = model.to(device)
    optimizer = MasterAdamW(model.named_parameters(), **spec["optimizer"])
    observed_losses = list(resumed["losses"].unbind()) if resumed is not None else []
    if resumed is not None:
        optimizer.load_state_dict(resumed["optimizer"])
        del resumed
    artifacts = {}

    def checkpoint():
        return {"schema": "mamba2-model-training-checkpoint/v1", "fixture_sha256": fixture_sha,
            "completed_steps": sum(r["status"] == "completed" for r in rows),
            "model": _cpu(model.state_dict()), "optimizer": _cpu(optimizer.state_dict()),
            "rows": rows, "options": options, "losses": torch.stack(observed_losses),
            "source_sha256": hashes, "torch": str(torch.__version__),
            "determinism": determinism,
            "matmul_precision": torch.get_float32_matmul_precision()}

    with (output / "events.jsonl").open("x", buffering=1) as log:
        for row in rows[start_step:]:
            step = row["step"]
            before_step("step_" + str(step))
            batch = tokens[step].to(device)
            optimizer.zero_grad()
            _synchronize(device)
            start = time.perf_counter()
            logits = model(batch[:, :-1], **options).logits
            loss = language_model_loss(logits, batch[:, 1:])
            loss.backward()
            _synchronize(device)
            row["forward_backward_ms"] = (time.perf_counter() - start) * 1000
            row["after_backward_memory"] = _memory(device)
            observed_losses.append(_cpu(loss))
            row["scored_tokens"] = spec["batch"] * spec["seqlen"]
            parameters = dict(model.named_parameters())
            missing = [n for n, p in parameters.items() if p.grad is None]
            finite = not missing and _finite([loss, logits, *(p.grad for p in parameters.values())])
            row.update(missing_gradients=missing, finite_loss_logits_gradients=finite)
            row["loss"] = float(loss.detach()) if bool(torch.isfinite(loss).item()) else None
            row["loss_nonfinite"] = str(float(loss.detach())) if row["loss"] is None else None
            first = {"logits": _cpu(logits), "loss": _cpu(loss),
                     "gradients": {n: _cpu(p.grad) for n, p in parameters.items() if p.grad is not None}} if step == 0 else None
            if finite:
                _synchronize(device)
                start = time.perf_counter()
                optimizer.step()
                _synchronize(device)
                row["optimizer_ms"] = (time.perf_counter() - start) * 1000
                moments = [v for state in optimizer.optimizer.state.values()
                           for v in state.values() if isinstance(v, torch.Tensor)]
                row["finite_parameters_masters_moments"] = _finite(
                    [*parameters.values(), *optimizer.masters, *moments])
                finite = row["finite_parameters_masters_moments"]
                if first is not None:
                    first["updated_parameters"] = {n: _cpu(p) for n, p in parameters.items()}
            if first is not None:
                artifacts["first_step.pt"] = _save(output / "first_step.pt", first)
                del first
            row.update(status="completed" if finite else "failed_nonfinite_or_missing_gradient",
                       after_update_memory=_memory(device))
            log.write(json.dumps(row, allow_nan=False) + "\n")
            del logits, loss, batch
            if not finite:
                break
            if step + 1 in checkpoint_steps:
                name = f"checkpoint-{step + 1}.pt"
                artifacts[name] = _save(output / name, checkpoint())
    completed = sum(r["status"] == "completed" for r in rows)
    artifacts["final_checkpoint.pt"] = _save(output / "final_checkpoint.pt", checkpoint())
    assert file_sha(fixture / "manifest.json") == fixture_sha
    assert all(file_sha(fixture / name) == item["sha256"] for name, item in spec["files"].items())
    assert resume_from is None or file_sha(resume_from) == resume_sha
    assert all(file_sha(Path(__file__).parent / name) == digest for name, digest in hashes.items())
    report = {"schema": "mamba2-model-training-diagnostic/v1",
        "status": "diagnostic_completed" if completed == spec["steps"] else "diagnostic_failed",
        "fixture_sha256": fixture_sha, "scope": spec["scope"], "workload_id": spec["workload_id"],
        "resume_sha256": resume_sha, "executed_steps": len(observed_losses) - start_step,
        "counts": {"declared_steps": spec["steps"], "completed_steps": completed,
            "failed_steps": sum(r["status"].startswith("failed") for r in rows),
            "not_run_steps": sum(r["status"] == "not_run" for r in rows),
            "scored_tokens": sum(r.get("scored_tokens", 0) for r in rows)},
        "parameter_count": spec["parameter_count"], "rows": rows, "artifacts": artifacts,
        "source_sha256": hashes, "memory": _memory(device),
        "limitations": ["No CUDA/reference-calibrated full-model acceptance gate evaluated.",
                        "Compilation-inclusive compute timings are not performance acceptance.",
                        "Allocator snapshots are not measured peak memory."]}
    write_new(output / "report.json", report)
    return report

