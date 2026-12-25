import argparse
import importlib.metadata
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.nn import functional as F

from .experiments import write_new
from .fixtures import file_sha, load_fixture, save_fixture
from .reference import chunked_ssd
from .workloads import UPSTREAM


def mixer_fp64(
    weights,
    hidden,
    *,
    d_state,
    headdim,
    ngroups,
    d_conv=4,
    dt_limit=(0.0, float("inf")),
    norm_epsilon=1e-5,
    time_block=16,
    cache=None,
):
    tensors = (hidden, *weights.values(), *(cache if cache is not None else ()))
    if any(v.device.type != "cpu" or not v.is_floating_point() for v in tensors):
        raise ValueError("block FP64 oracle requires floating-point CPU tensors")
    w = {name: value.double() for name, value in weights.items()}
    x = hidden.double()
    batch, length = x.shape[:2]
    inner = w["out_proj.weight"].shape[1]
    heads, channels = inner // headdim, inner + 2 * ngroups * d_state
    projected = F.linear(x, w["in_proj.weight"])
    z, raw, dt = torch.split(projected, (inner, channels, heads), dim=-1)
    raw = raw.transpose(1, 2)
    initial_state = None if cache is None else cache[1].double()
    history = (
        F.pad(raw, (d_conv - 1, 0))
        if cache is None
        else torch.cat((cache[0].double()[:, :, 1:], raw), dim=-1)
    )
    convolved = F.silu(
        F.conv1d(history, w["conv1d.weight"], w["conv1d.bias"], groups=channels)
    ).transpose(1, 2)
    value, b, c = torch.split(convolved, (inner, ngroups * d_state, ngroups * d_state), -1)
    value, state = chunked_ssd(
        x=value.reshape(batch, length, heads, headdim),
        dt=dt,
        A=-w["A_log"].exp(),
        B=b.reshape(batch, length, ngroups, d_state),
        C=c.reshape(batch, length, ngroups, d_state),
        D=w["D"],
        dt_bias=w["dt_bias"],
        dt_softplus=True,
        dt_limit=dt_limit,
        initial_states=initial_state,
        chunk_size=time_block,
    )
    gated = value.flatten(2) * F.silu(z)
    group_size = inner // ngroups
    normed = F.rms_norm(
        gated.reshape(batch, length, ngroups, group_size), (group_size,), eps=norm_epsilon
    ).reshape(batch, length, inner)
    output = F.linear(normed * w["norm.weight"], w["out_proj.weight"])
    history = raw if cache is None else torch.cat((cache[0].double(), raw), dim=-1)
    next_conv = F.pad(history, (max(d_conv - history.shape[-1], 0), 0))[:, :, -d_conv:].clone(
        memory_format=torch.contiguous_format
    )
    return output, (next_conv, state)


def reference_tensors(tensors, row, *, time_block):
    names = row["parameter_names"]
    weights = {
        name: tensors[key].detach().double().requires_grad_(row["kind"] == "train")
        for key, name in names.items()
    }
    hidden = tensors["hidden"].detach().double().requires_grad_(row["kind"] == "train")
    options = {key: row["model_args"][key] for key in ("d_state", "headdim", "ngroups", "d_conv")}
    options.update(
        time_block=time_block,
        dt_limit=tuple(float("inf") if x == "inf" else x for x in row["dt_limit"]),
    )
    if row["kind"] == "train":
        with torch.enable_grad():
            y, _cache = mixer_fp64(weights, hidden, **options)
            raw = tensors["raw_output_cotangent"]
            effective = raw.to(tensors["hidden"].dtype)
            loss = (y * effective.double()).sum()
            gradients = torch.autograd.grad(loss, (hidden, *weights.values()))
        return {
            "y_fp64": y,
            "loss_raw_fp64": (y.detach() * raw.double()).sum(),
            "loss_effective_fp64": loss,
            "effective_output_cotangent": effective,
            **{"grad_" + key + "_fp64": value for key, value in zip(("hidden", *names), gradients)},
        }
    if row["kind"] != "decode":
        raise ValueError("unknown block reference row kind")
    with torch.no_grad():
        y, cache = mixer_fp64(weights, hidden, **options)
        result = {
            "prefill_y_fp64": y,
            "prefill_conv_state_fp64": cache[0],
            "prefill_ssm_state_fp64": cache[1],
        }
        outputs, conv, state = [], [], []
        for index in range(row["updates"]):
            value, cache = mixer_fp64(
                weights, tensors["step_inputs"][:, index : index + 1], cache=cache, **options
            )
            outputs.append(value[:, 0])
            conv.append(cache[0])
            state.append(cache[1])
        return {
            **result,
            "step_y_fp64": torch.stack(outputs, 1),
            "conv_state_history_fp64": torch.stack(conv, 1),
            "ssm_state_history_fp64": torch.stack(state, 1),
        }


def load_inputs(root, row):
    path = (root / row["fixture"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("block input fixture escapes directory")
    if (
        file_sha(path / "manifest.json") != row["fixture_manifest_sha256"]
        or file_sha(path / "tensors.npz") != row["archive_sha256"]
    ):
        raise ValueError("block input manifest/archive checksum mismatch")
    tensors, meta = load_fixture(path)
    if row["source_commit"] != UPSTREAM:
        raise ValueError("block input source revision differs")
    for key in (
        "id",
        "kind",
        "dtype",
        "model_args",
        "parameter_names",
        "source_commit",
        "dt_limit",
    ):
        if meta[key] != row[key]:
            raise ValueError("block input metadata differs: " + key)
    names = row["parameter_names"]
    required = {
        *names,
        "hidden",
        "raw_output_cotangent" if row["kind"] == "train" else "step_inputs",
    }
    if len(names) != 8 or len(set(names.values())) != 8 or set(tensors) != required:
        raise ValueError("block input tensor/parameter set differs")
    args = row["model_args"]
    width, n, p, g, conv_width = (
        args[k] for k in ("d_model", "d_state", "headdim", "ngroups", "d_conv")
    )
    inner, heads, channels = 2 * width, 2 * width // p, 2 * width + 2 * g * n
    parameter_shapes = {
        "dt_bias": (heads,),
        "A_log": (heads,),
        "D": (heads,),
        "in_proj.weight": (inner + channels + heads, width),
        "conv1d.weight": (channels, 1, conv_width),
        "conv1d.bias": (channels,),
        "norm.weight": (inner,),
        "out_proj.weight": (width, inner),
    }
    if set(names.values()) != set(parameter_shapes):
        raise ValueError("block input parameter names differ from selected source family")
    if row["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("unexpected block input model dtype")
    dtype = getattr(torch, row["dtype"])
    expected = {
        key: (parameter_shapes[name], torch.float32 if name == "D" else dtype)
        for key, name in names.items()
    }
    expected["hidden"] = ((row["batch"], row["length"], width), dtype)
    if row["kind"] == "train":
        expected["raw_output_cotangent"] = (expected["hidden"][0], torch.float32)
    else:
        expected["step_inputs"] = ((row["batch"], row["updates"], width), dtype)
    for name, (shape, logical_dtype) in expected.items():
        if tuple(tensors[name].shape) != shape or tensors[name].dtype != logical_dtype:
            raise ValueError("block input declared shape/dtype mismatch: " + name)
    if len(tensors) != row["tensor_count"] or not all(
        torch.isfinite(v).all() for v in tensors.values()
    ):
        raise ValueError("block input count/nonfinite mismatch")
    if row["kind"] == "decode" and tensors["step_inputs"].shape[1] != row["updates"]:
        raise ValueError("block input decode step count differs")
    return tensors


def export_references(input_directory, output_directory, *, time_block=16):
    if time_block < 1:
        raise ValueError("reference time_block must be positive")
    root, destination = Path(input_directory), Path(output_directory)
    declaration_path = root / "input_manifest.json"
    declaration_sha = file_sha(declaration_path)
    declaration = json.loads(declaration_path.read_text())
    rows = declaration["rows"]
    expected_counts = {
        "declared": len(rows),
        "train": sum(r["kind"] == "train" for r in rows),
        "decode": sum(r["kind"] == "decode" for r in rows),
        "arrays": sum(r["tensor_count"] for r in rows),
    }
    if (
        declaration["schema"] != "mamba2-block-inputs/v1"
        or declaration["source_commit"] != UPSTREAM
        or declaration["counts"] != expected_counts
        or expected_counts["declared"] != expected_counts["train"] + expected_counts["decode"]
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("unexpected block input revision/schema/counts/identities")
    destination.mkdir(parents=True, exist_ok=False)
    source_files = [
        Path(__file__),
        Path(__file__).with_name("reference.py"),
        Path(__file__).with_name("fixtures.py"),
        Path(__file__).with_name("experiments.py"),
        Path(__file__).with_name("workloads.py"),
    ]
    sources = {p.name: file_sha(p) for p in source_files}
    executed = destination / "executed_sources"
    executed.mkdir()
    for path in source_files:
        with (executed / path.name).open("xb") as copy:
            copy.write(path.read_bytes())
    write_new(destination / "declarations.json", declaration)
    outcomes, input_arrays, output_arrays = [], 0, 0
    for row in rows:
        start = time.perf_counter()
        entry = {"id": row["id"], "kind": row["kind"], "dtype": row["dtype"], "fixture": row["id"]}
        try:
            tensors = load_inputs(root, row)
            input_arrays += len(tensors)
            values = reference_tensors(tensors, row, time_block=time_block)
            if not all(torch.isfinite(v).all() for v in values.values()):
                raise ValueError("nonfinite block reference result")
            metadata = {
                **row,
                "oracle": "independent_functional_FP64_chunked_SSD",
                "time_block": time_block,
                "input_manifest_sha256": declaration_sha,
            }
            receipt = save_fixture(destination / row["id"], values, metadata)
            restored, _meta = load_fixture(destination / row["id"])
            for name, value in values.items():
                torch.testing.assert_close(restored[name], value.detach(), rtol=0, atol=0)
            output_arrays += len(values)
            entry.update(
                status="passed",
                tensor_count=len(values),
                archive_sha256=receipt["archive_sha256"],
                fixture_manifest_sha256=file_sha(destination / row["id"] / "manifest.json"),
            )
            del values, restored, tensors
        except Exception:
            entry.update(status="failed", exception=traceback.format_exc())
        entry["seconds"] = time.perf_counter() - start
        write_new(destination / row["id"] / "result.json", entry)
        outcomes.append(entry)
        print(
            json.dumps({"id": row["id"], "status": entry["status"], "seconds": entry["seconds"]}),
            flush=True,
        )
    if file_sha(declaration_path) != declaration_sha or sources != {
        p.name: file_sha(p) for p in source_files
    }:
        raise ValueError("block declaration/reference source changed during export")
    report = {
        "schema": "mamba2-block-FP64-references/v1",
        "source_commit": UPSTREAM,
        "input_manifest_sha256": declaration_sha,
        "source_sha256": sources,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": importlib.metadata.version("numpy"),
            "platform": platform.platform(),
            "cpu_math_threads": torch.get_num_threads(),
        },
        "reference_controls": {"time_block": time_block},
        "input_arrays_verified": input_arrays,
        "reference_arrays": output_arrays,
        "rows": outcomes,
        "counts": {
            "declared": len(rows),
            "passed": sum(r["status"] == "passed" for r in outcomes),
            "failed": sum(r["status"] == "failed" for r in outcomes),
        },
        "candidate_evaluated": False,
        "limitations": [
            "Ideal FP64 arithmetic; intermediate/cache rounding is measured separately against CUDA.",
            "Added block diagnostics do not replace full-model training/generation or the724-row ledger.",
        ],
    }
    write_new(destination / "reference_manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory")
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--time-block", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = export_references(
        args.input_directory, args.output_directory, time_block=args.time_block
    )
    print(json.dumps({"counts": report["counts"], "reference_arrays": report["reference_arrays"]}))
    if report["counts"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

