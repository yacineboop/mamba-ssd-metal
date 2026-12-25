import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .cuda_validation import error_metrics, verified_arrays
from .experiments import write_new
from .metal import ALL_REDUCTIONS, MATRIX_REDUCTIONS, ssd_forward
from .reference import recurrent_ssd
from .workloads import UPSTREAM


def validate(
    directory,
    output,
    algorithms=("recurrent", "matrix"),
    reduction="deterministic",
    checkpoint_stride=64,
):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["commit"] == UPSTREAM
    assert manifest["schema"] == "official-mamba2-cuda-edge/v1"
    before = json.loads((directory / "source_before.json").read_text())
    after = json.loads((directory / "source_after.json").read_text())
    assert before["files"] == after["files"]
    rows = []
    count = 0
    for row in manifest["rows"]:
        arrays = verified_arrays(directory / row["name"], row["fixture"])
        count += len(arrays)
        inputs = {
            k.removeprefix("input_"): torch.from_numpy(v.copy())
            for k, v in arrays.items()
            if k.startswith("input_")
        }
        floats = {k: v.requires_grad_() for k, v in inputs.items() if v.is_floating_point()}
        ints = {k: v for k, v in inputs.items() if not v.is_floating_point()}
        opts = {
            "dt_softplus": row["operator_kwargs"]["dt_softplus"],
            "dt_limit": (0.0, float("inf")),
        }
        y, s = recurrent_ssd(**floats, **ints, **opts)
        dy = torch.from_numpy(arrays["cotangent_y"])
        ds = torch.from_numpy(arrays["cotangent_final_state"])
        grads = torch.autograd.grad((y, s), tuple(floats.values()), (dy, ds))
        expected = {
            "y": y.detach().numpy(),
            "final_state": s.detach().numpy(),
            **{"grad_" + k: v.detach().numpy() for k, v in zip(floats, grads)},
        }
        for key, value in expected.items():
            np.testing.assert_allclose(value, arrays[key + "_cpu_fp32"], rtol=3e-5, atol=0)
        variants = {}
        for algorithm in algorithms:
            alg_reduction = (
                "deterministic"
                if algorithm == "recurrent"
                and reduction
                in {"deterministic_chunks", "deterministic_matrix_bc", *MATRIX_REDUCTIONS}
                else reduction
            )
            gpu = {k: v.detach().to("mps").requires_grad_() for k, v in floats.items()}
            yg, sg = ssd_forward(
                **gpu,
                **{k: v.to("mps") for k, v in ints.items()},
                **opts,
                algorithm=algorithm,
                reduction=alg_reduction,
                checkpoint_stride=checkpoint_stride,
            )
            gg = torch.autograd.grad((yg, sg), tuple(gpu.values()), (dy.to("mps"), ds.to("mps")))
            actual = {
                "y": yg.detach().cpu().numpy(),
                "final_state": sg.detach().cpu().numpy(),
                **{"grad_" + k: v.detach().cpu().numpy() for k, v in zip(gpu, gg)},
            }
            errors = {}
            for key, value in actual.items():
                np.testing.assert_allclose(value, expected[key], rtol=3e-5, atol=0, err_msg=key)
                errors[key] = {
                    "metal_vs_cpu32": error_metrics(value, expected[key]),
                    "metal_vs_cpu64": error_metrics(value, arrays[key + "_cpu_fp64"]),
                    "cuda_vs_cpu64": error_metrics(
                        arrays[key + "_cuda"], arrays[key + "_cpu_fp64"]
                    ),
                }
            variants[algorithm] = {"status": "passed", "comparisons": errors}
        rows.append(
            {
                "name": row["name"],
                "raw_dt": row["raw_dt"],
                "variants": variants,
                "cpu32_loses_fp64_output_signal": bool(
                    np.any((arrays["y_cpu_fp32"] == 0) & (arrays["y_cpu_fp64"] != 0))
                ),
            }
        )
    assert count == manifest["verified_arrays"]
    report = {
        "experiment": "E0_CUDA_edge_vs_Metal",
        "source_commit": UPSTREAM,
        "algorithms": list(algorithms),
        "reduction": reduction,
        "checkpoint_stride": checkpoint_stride,
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.rglob("*")
            if p.is_file() and p.suffix in {".py", ".metal"} and not p.name.startswith("._")
        },
        "arrays_verified": count,
        "input_manifest_sha256": hashlib.sha256(
            (directory / "manifest.json").read_bytes()
        ).hexdigest(),
        "acceptance": "CPU FP32 policy, rtol 3e-5, atol 0; preserves subnormal gradients",
        "rows": rows,
        "limitations": [
            "FP32 control underflow at -104 remains visible against FP64.",
            "Both recurrent and matrix packed paths tested natively in Metal.",
        ],
    }
    write_new(output, report)
    print(
        json.dumps(
            {
                "output": output,
                "rows": len(rows),
                "arrays_verified": count,
                "passed_variants": sum(
                    v["status"] == "passed" for r in rows for v in r["variants"].values()
                ),
                "unsupported_variants": sum(
                    v["status"] == "unsupported" for r in rows for v in r["variants"].values()
                ),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--algorithm", choices=["both", "recurrent", "matrix"], default="both")
    parser.add_argument(
        "--reduction",
        choices=sorted(ALL_REDUCTIONS - {"atomic"}),
        default="deterministic",
    )
    parser.add_argument("--checkpoint-stride", type=int, default=64)
    args = parser.parse_args()
    if (
        args.reduction
        in {"deterministic_chunks", "deterministic_matrix_bc", *MATRIX_REDUCTIONS}
        and args.algorithm == "recurrent"
    ):
        parser.error(f"{args.reduction} requires --algorithm matrix or both")
    torch.set_num_threads(4)
    validate(
        args.directory,
        args.output,
        ("recurrent", "matrix") if args.algorithm == "both" else (args.algorithm,),
        args.reduction,
        args.checkpoint_stride,
    )

