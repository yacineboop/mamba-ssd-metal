import argparse
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import deterministic, matrix
from .experiments import diagnostic_inputs, environment, write_new
from .metal import ALL_REDUCTIONS, ssd_forward
from .workloads import model_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["130m", "370m", "780m", "1.3b", "2.7b"])
    p.add_argument("--batch", required=True, type=int)
    p.add_argument("--length", required=True, type=int)
    p.add_argument("--samples", default=10, type=int)
    p.add_argument("--seed", default=71, type=int)
    p.add_argument("--checkpoint-stride", default=64, type=int)
    p.add_argument(
        "--reduction",
        required=True,
        choices=sorted(ALL_REDUCTIONS - {"atomic"}),
    )
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if min(args.batch, args.length, args.samples, args.checkpoint_stride) < 1:
        p.error("shapes, samples and stride must be positive")
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    cfg = model_config(args.model)
    inp = diagnostic_inputs(args.batch, args.length, cfg["nheads"], 64, 128, 1, args.seed)
    gpu = {k: v.to("mps").requires_grad_() for k, v in inp.items()}
    gen = torch.Generator().manual_seed(args.seed + 1)
    dy = (torch.randn(inp["x"].shape, generator=gen) * 0.1).to("mps")
    ds = (torch.randn(inp["initial_states"].shape, generator=gen) * 0.1).to("mps")

    def run():
        y, s = ssd_forward(
            **gpu,
            dt_softplus=True,
            algorithm="matrix",
            reduction=args.reduction,
            checkpoint_stride=args.checkpoint_stride,
        )
        torch.autograd.grad((y, s), tuple(gpu.values()), (dy, ds))
        torch.mps.synchronize()

    run()
    samples, totals = {}, []
    originals = {module: module._kernel for module in (matrix, deterministic)}

    def instrument(module, original):
        def factory(config, stage):
            shader = original(config, stage)

            def dispatch(*a, **kw):
                torch.mps.synchronize()
                start = time.perf_counter()
                result = shader.ssd(*a, **kw)
                torch.mps.synchronize()
                samples.setdefault(module.__name__ + "." + stage, []).append(
                    (time.perf_counter() - start) * 1000
                )
                return result

            return SimpleNamespace(ssd=dispatch)

        return factory

    try:
        for module, original in originals.items():
            module._kernel = instrument(module, original)
        for _ in range(args.samples):
            start = time.perf_counter()
            run()
            totals.append((time.perf_counter() - start) * 1000)
    finally:
        for module, original in originals.items():
            module._kernel = original
    stages = {
        name: {
            "samples_ms": values,
            "observations": len(values),
            "median_ms": float(np.median(values)),
            "sum_ms_per_run": sum(values) / args.samples,
        }
        for name, values in samples.items()
    }
    write_new(
        args.output,
        {
            "experiment": "E6_synchronized_stage_profile",
            "config": vars(args),
            "shape": list(inp["x"].shape),
            "state_size": 128,
            "groups": 1,
            "total_ms": totals,
            "stages": stages,
            "environment": environment(),
            "source_sha256": {
                str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in Path(__file__).parent.rglob("*")
                if f.suffix in {".py", ".metal"} and not f.name.startswith("._")
            },
            "input_sha256": {
                k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in inp.items()
            },
            "limitations": [
                "Synchronization inserted between stages changes execution timing.",
                "Shader wall time includes submission and wait; not GPU-only counters.",
                "One compile/allocation warmup; not a release performance comparison.",
            ],
        },
    )
    print({name: value["sum_ms_per_run"] for name, value in stages.items()})


if __name__ == "__main__":
    main()

