import argparse
import json
from itertools import product
from pathlib import Path

import torch

from .experiments import write_new
from .fixtures import file_sha, save_fixture
from .model import Mamba2Mixer
from .workloads import UPSTREAM, model_config


def declarations():
    rows = []
    for length, groups, dtype in product((1, 7, 33), (1, 2, 4), ("float32", "float16", "bfloat16")):
        rows.append(
            {
                "id": f"tiny_train_B2_T{length}_D32_N5_P16_G{groups}_{dtype}",
                "kind": "train",
                "scope": "added_tiny",
                "batch": 2,
                "length": length,
                "dtype": dtype,
                "model_args": {
                    "d_model": 32,
                    "d_state": 5,
                    "headdim": 16,
                    "ngroups": groups,
                    "d_conv": 4,
                    "chunk_size": 64,
                },
            }
        )
    cfg = model_config("130m")
    for dtype in ("float32", "float16", "bfloat16"):
        rows.append(
            {
                "id": f"model_derived_130m_mixer_B1_T512_{dtype}",
                "kind": "train",
                "scope": "model_derived_mixer_not_full_model",
                "batch": 1,
                "length": 512,
                "dtype": dtype,
                "model_args": {
                    "d_model": cfg["d_model"],
                    "d_state": cfg["dstate"],
                    "headdim": cfg["headdim"],
                    "ngroups": cfg["ngroups"],
                    "d_conv": cfg["d_conv"],
                    "chunk_size": cfg["chunk_size"],
                },
            }
        )
    for groups, dtype in product((1, 2, 4), ("float32", "float16", "bfloat16")):
        rows.append(
            {
                "id": f"decode_B2_prefill7_updates100_D32_N5_P16_G{groups}_{dtype}",
                "kind": "decode",
                "scope": "added_block_decode_not_source_generation",
                "batch": 2,
                "length": 7,
                "updates": 100,
                "dtype": dtype,
                "model_args": {
                    "d_model": 32,
                    "d_state": 5,
                    "headdim": 16,
                    "ngroups": groups,
                    "d_conv": 4,
                    "chunk_size": 64,
                },
            }
        )
    return rows


def create(directory, seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, spec in enumerate(declarations()):
        dtype = getattr(torch, spec["dtype"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + index)
            model = Mamba2Mixer(**spec["model_args"], dtype=dtype)
        names = {f"parameter_{i}": name for i, name in enumerate(model.state_dict())}
        tensors = {key: model.state_dict()[name] for key, name in names.items()}
        gen = torch.Generator().manual_seed(seed + 1000 + index)
        shape = (spec["batch"], spec["length"], spec["model_args"]["d_model"])
        tensors["hidden"] = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
        if spec["kind"] == "train":
            tensors["raw_output_cotangent"] = torch.randn(shape, generator=gen) * 0.1
        else:
            tensors["step_inputs"] = torch.randn(
                (spec["batch"], spec["updates"], shape[-1]), generator=gen
            ).to(dtype)
        metadata = {
            **spec,
            "source_commit": UPSTREAM,
            "parameter_names": names,
            "parameter_seed": seed + index,
            "input_seed": seed + 1000 + index,
            "dt_limit": [0.0, "inf"],
            "norm_before_gate": False,
            "rmsnorm": True,
            "conv_reference_policy": "controlled_source_torch_fallback; native causal-conv variant separately reported",
            "state_precision": "model",
        }
        fixture = save_fixture(directory / spec["id"], tensors, metadata)
        rows.append(
            {
                **metadata,
                "fixture": spec["id"],
                "archive_sha256": fixture["archive_sha256"],
                "tensor_count": len(tensors),
                "fixture_manifest_sha256": file_sha(directory / spec["id"] / "manifest.json"),
                "status": "inputs_frozen",
            }
        )
        print(json.dumps({"frozen": spec["id"], "arrays": len(tensors)}), flush=True)
    manifest = {
        "schema": "mamba2-block-inputs/v1",
        "source_commit": UPSTREAM,
        "seed": seed,
        "rows": rows,
        "counts": {
            "declared": len(rows),
            "train": sum(r["kind"] == "train" for r in rows),
            "decode": sum(r["kind"] == "decode" for r in rows),
            "arrays": sum(r["tensor_count"] for r in rows),
        },
        "source_sha256": {
            str(p): file_sha(p)
            for p in Path(__file__).parent.rglob("*")
            if p.is_file() and p.suffix in {".py", ".metal"} and not p.name.startswith("._")
        },
        "limitations": [
            "Inputs only: no CUDA or Apple candidate evaluated here.",
            "Covers mixer block forward, backward, and decode cache states; full-model evaluation is separate.",
            "Both controlled fallback and native-convolution availability must be explicit in CUDA receipts.",
        ],
    }
    write_new(directory / "input_manifest.json", manifest)
    print(json.dumps({"directory": str(directory), "counts": manifest["counts"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True)
    p.add_argument("--seed", type=int, default=900)
    args = p.parse_args()
    torch.set_num_threads(4)
    create(args.directory, args.seed)


if __name__ == "__main__":
    main()

