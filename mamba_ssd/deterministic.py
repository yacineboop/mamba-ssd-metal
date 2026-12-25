from functools import lru_cache
from pathlib import Path

import torch

from .metal import BWD_INPUTS, DYNAMIC_DIMS, kernel_source, static_config_key

STAGES = {
    "channels": (
        BWD_INPUTS + ("AdjCheckpoints",),
        ("DX", "DtPart", "APart", "DPart", "DZ", "BiasPart", "DS0"),
    ),
    "states": (BWD_INPUTS + ("AdjCheckpoints",), ("DB", "DC", "DBError", "DCError")),
    "reduce": (
        ("DtPart", "APart", "DPart", "BiasPart", "DBHeads", "DCHeads"),
        ("DDt", "DA", "DD", "DBias", "DB", "DC"),
    ),
}


@lru_cache(maxsize=256)
def _compiled_kernel(static_key, stage):
    cfg = dict(static_key)
    header, _ = kernel_source(cfg)
    header += """
inline void ssd_kahan(thread float& total, thread float& error, float value) {
    float adjusted=value-error, next=total+adjusted;
    error=(next-total)-adjusted; total=next;
}
"""
    inputs, outputs = STAGES[stage]
    args = [
        f"device const {'int' if name == 'Seq' else 'float'}* {name} [[buffer({i})]]"
        for i, name in enumerate(inputs)
    ]
    args += [f"device float* {name} [[buffer({i})]]" for i, name in enumerate(outputs, len(inputs))]
    base_idx = len(inputs) + len(outputs)
    for offset, dim_name in enumerate(DYNAMIC_DIMS):
        args.append(f"constant uint& {dim_name} [[buffer({base_idx + offset})]]")
    args += ["uint3 thread_position_in_grid [[thread_position_in_grid]]"]
    body = (Path(__file__).parent / "kernels" / f"backward_{stage}.metal").read_text()
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + header
    source += "\nkernel void ssd(" + ",\n".join(args) + "){\n" + body + "\n}"
    return torch.mps.compile_shader(source)


def _kernel(key, stage):
    return _compiled_kernel(static_config_key(key), stage)


def backward(
    config,
    arrays,
    dy,
    ds,
    matrix_adjoint=False,
    head_parallel=True,
    chunk_parallel=False,
    matrix_bc=False,
):
    cfg = dict(config)
    bs, t, h, p, n, g, k = (cfg[v] for v in ("BS", "T", "H", "P", "N", "G", "K"))
    if matrix_adjoint:
        from .matrix import reverse_adjoint

        matrix_dx, adj_checkpoints, delta, prefix, effective_dy, _ = reverse_adjoint(
            config, arrays, dy, ds
        )
    else:
        adj_checkpoints = torch.zeros(1, device=dy.device, dtype=torch.float32)
    kernel_config = tuple(
        {
            **cfg,
            "REVERSE_CHECKPOINTS": int(matrix_adjoint),
            "HEAD_PARALLEL": int(head_parallel),
            "CHUNK_PARALLEL": int(chunk_parallel),
        }.items()
    )
    args = [*arrays, dy.contiguous(), ds.contiguous(), adj_checkpoints]
    zeros = lambda shape: torch.zeros(shape, device=arrays[0].device, dtype=torch.float32)
    nc = k - 1 if chunk_parallel else 1
    xshape, channel_shape = (bs, t, h, p), (bs, h, nc, p)
    dx, dtpart, apart, dpart, dz, biaspart, ds0 = [
        zeros(s)
        for s in [
            xshape,
            xshape,
            channel_shape,
            channel_shape,
            arrays[6].shape,
            channel_shape,
            (bs, h, p, n),
        ]
    ]
    _kernel(kernel_config, "channels").ssd(
        *args,
        dx,
        dtpart,
        apart,
        dpart,
        dz,
        biaspart,
        ds0,
        bs,
        t,
        k,
        threads=(32, p, bs * h * nc),
        group_size=(32, 1, 1),
    )
    db, dc = [zeros((bs, t, g, n)) for _ in range(2)]
    if matrix_bc:
        from .matrix import bc_adjoint

        db_heads, dc_heads, _, _, _ = bc_adjoint(
            config, arrays, adj_checkpoints, delta, prefix, effective_dy
        )
    elif head_parallel:
        db_heads, dc_heads = [zeros((bs, t, h, n)) for _ in range(2)]
        db_error, dc_error = zeros(1), zeros(1)
        state_outputs = (db_heads, dc_heads, db_error, dc_error)
    else:
        db_heads, dc_heads = zeros(1), zeros(1)
        db_error, dc_error = [zeros((bs, t, g, n)) for _ in range(2)]
        state_outputs = (db, dc, db_error, dc_error)
    if not matrix_bc:
        _kernel(kernel_config, "states").ssd(
            *args,
            *state_outputs,
            bs,
            t,
            k,
            threads=(32, n, bs * (h if head_parallel else g) * nc),
            group_size=(32, 1, 1),
        )
    ddt, da, dd, dbias = [torch.zeros_like(arrays[i]) for i in [1, 2, 5, 7]]
    _kernel(kernel_config, "reduce").ssd(
        dtpart,
        apart,
        dpart,
        biaspart,
        db_heads,
        dc_heads,
        ddt,
        da,
        dd,
        dbias,
        db,
        dc,
        bs,
        t,
        k,
        threads=(max(bs * t * h, h * p, bs * t * g * n if head_parallel else 0), 1, 1),
        group_size=(128, 1, 1),
    )
    return matrix_dx if matrix_adjoint else dx, ddt, da, db, dc, dd, dz, dbias, ds0

