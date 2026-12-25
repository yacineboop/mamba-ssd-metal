import ctypes as c
from functools import lru_cache
from pathlib import Path

import torch

from .dtypes import TYPE_CODES, buffer_arguments
from .metal import DYNAMIC_DIMS, kernel_source, static_config_key

_SOURCE_OPERAND_ROUNDING = """
inline float source_operand_round(float value,uint kind) {
    if (kind==1) return float(half(value));
    if (kind==2) {
        uint bits=as_type<uint>(value);
        uint rounded=(bits&0x7fffffffu)>0x7f800000u ? (bits>>16)|0x0040u
            : (bits+0x7fffu+((bits>>16)&1u))>>16;
        return as_type<float>(rounded<<16);
    }
    return value;
}
"""

_ROW_PREFIX_ARITHMETIC = """
inline float2 ssd_row_two_sum(float a,float b) {
    float s=a+b,v=s-a;
    return float2(s,(a-(s-v))+(b-v));
}
inline float2 ssd_row_add2(float2 x,float2 y) {
    float2 z=ssd_row_two_sum(x.x,y.x);
    float e=z.y+(x.y+y.y);
    return ssd_row_two_sum(z.x,e);
}
"""

STAGES = {
    "preprocess": (("Dt", "A", "Bias", "Limits", "Seq"), ("Delta", "Prefix")),
    "cb": (("B", "C", "Seq"), ("CB",)),
    "states": (("X", "B", "A", "Delta", "Prefix", "Seq"), ("U",)),
    "carry": (("S0", "U", "Prefix", "Seq"), ("Checkpoints", "Final")),
    "output": (
        ("X", "C", "A", "D", "Z", "Delta", "Prefix", "CB", "Checkpoints", "Seq"),
        ("Y", "PreGate"),
    ),
    "varlen_states": (
        ("X", "B", "A", "Delta", "Prefix", "Checkpoints", "Seq", "CuSeqlens", "NumSeqs"),
        ("VarlenStates",),
    ),
    "bwd_gate": (("X", "DY", "Z", "PreGate"), ("EffectiveDY", "DPart", "DZ")),
    "bwd_dstates": (("EffectiveDY", "C", "Prefix", "Seq"), ("DStatesLocal",)),
    "bwd_state_passing": (("DS", "DStatesLocal", "Prefix", "Seq"), ("DStates", "DS0")),
    "bwd_dx": (
        ("CB", "EffectiveDY", "B", "DStates", "Delta", "Prefix", "A", "D", "Seq"),
        ("DX", "Acc"),
    ),
    "bwd_xy": (("X", "EffectiveDY", "A", "Delta", "Prefix", "Seq"), ("WeightedXY",)),
    "bwd_dcb": (("WeightedXY",), ("DCB",)),
    "bwd_bc_group": (("B", "C", "DCB", "Seq"), ("DBLocal", "DCLocal")),
    "bwd_bc_carry": (
        (
            "X",
            "B",
            "C",
            "A",
            "Delta",
            "Prefix",
            "EffectiveDY",
            "DBLocal",
            "DCLocal",
            "Checkpoints",
            "DStates",
            "Seq",
        ),
        ("DBHeads", "DCHeads", "BoundaryB", "BoundaryC"),
    ),
    "bwd_bc": (
        (
            "X",
            "B",
            "C",
            "A",
            "Delta",
            "Prefix",
            "EffectiveDY",
            "WeightedXY",
            "Checkpoints",
            "DStates",
            "Seq",
        ),
        ("DBHeads", "DCHeads", "BoundaryB", "BoundaryC"),
    ),
    "bwd_time": (
        (
            "X",
            "Dt",
            "A",
            "Bias",
            "Limits",
            "Delta",
            "Prefix",
            "WeightedXY",
            "CB",
            "BoundaryB",
            "BoundaryC",
            "Checkpoints",
            "DStates",
            "Acc",
            "Seq",
        ),
        ("DDt", "APart", "BiasPart"),
    ),
    "bwd_reduce": (
        ("APart", "BiasPart", "DPart", "DBHeads", "DCHeads"),
        ("DA", "DBias", "DD", "DB", "DC"),
    ),
}
STAGES["bwd_time_parallel"] = (
    (*STAGES["bwd_time"][0], "EffectiveDY"),
    ("DDt", "TimeA", "TimeBias"),
)
STAGES["bwd_time_parts"] = (("TimeA", "TimeBias"), ("APart", "BiasPart"))
STAGES["bwd_time_parallel_native"] = STAGES["bwd_time_parallel"]
_ROW_PREFIX_BASE = {
    "bwd_time_row_prefix": "bwd_time_parallel",
    "bwd_time_row_prefix_native": "bwd_time_parallel_native",
}
for _stage, _base in _ROW_PREFIX_BASE.items():
    STAGES[_stage] = STAGES[_base]


def stage_source(config, stage, *, dynamic_shapes=False):
    cfg = dict(config)
    if dynamic_shapes:
        cfg = {k: v for k, v in cfg.items() if k not in DYNAMIC_DIMS}
    header, _ = kernel_source(cfg)
    header += """
inline void ssd_kahan(thread float& total, thread float& error, float value) {
    float adjusted=value-error, next=total+adjusted;
    error=(next-total)-adjusted; total=next;
}
inline void ssd_neumaier(thread float& total, thread float& error, float value) {
    float next=total+value;
    error+=abs(total)>=abs(value) ? (total-next)+value : (value-next)+total;
    total=next;
}
inline float ssd_prefix_decay(device const float* Prefix,uint row,uint i,uint bs,uint k_dim) {
    uint index=row*Q+i;
    float high=Prefix[index],error=Prefix[bs*(k_dim-1)*H*Q+index];
    float correction=exp(-error);
    if (!isfinite(high) || !isfinite(correction) || correction==0.0f)
        return exp(high-error);
    return exp(high)*correction;
}
#define ssd_prefix_decay(Prefix,row,i) ssd_prefix_decay(Prefix,row,i,BS,K)
inline float ssd_segment_decay(device const float* Delta, device const float* Prefix,
                               device const float* A, uint row,uint b,uint h,
                               uint begin,uint end,uint bs,uint t_dim,uint k_dim) {
    if (begin==end) return 1.0f;
    float a=Prefix[row*Q+end], prev=Prefix[row*Q+begin];
    uint offset=bs*(k_dim-1)*H*Q+row*Q;
    float difference=(a-prev)-(Prefix[offset+end]-Prefix[offset+begin]);
    if (isfinite(difference) && abs(difference)>16.0f*1.1920928955078125e-7f*(abs(a)+abs(prev)))
        return exp(difference);
    uint chunk=(row/H)%(k_dim-1);
    float total=0.0f,error=0.0f;
    for (uint j=begin+1;j<=end;++j) {
        uint t=chunk*Q+j;
        float increment=t<t_dim ? ssd_mul(Delta[(b*t_dim+t)*H+h],A[h]) : 0.0f;
        float adjusted=increment-error,next=total+adjusted;
        error=isfinite(next) ? (next-total)-adjusted : 0.0f;total=next;
    }
    return exp(total);
}
#define ssd_segment_decay(Delta,Prefix,A,row,b,h,begin,end) ssd_segment_decay(Delta,Prefix,A,row,b,h,begin,end,BS,T,K)
"""
    if stage in _ROW_PREFIX_BASE:
        header += _ROW_PREFIX_ARITHMETIC
    if stage in {"bwd_time_parallel", "bwd_time_parts", "bwd_time_row_prefix"}:
        header += _SOURCE_OPERAND_ROUNDING
    if stage in {"bwd_time_parallel", "bwd_time_parallel_native", *_ROW_PREFIX_BASE}:
        header += f"\n#define SSD_SOURCE_CB {int(stage in {'bwd_time_parallel', 'bwd_time_row_prefix'})}\n"
    ins, outs = STAGES[stage]
    views, args, bindings = buffer_arguments(cfg, ins, outs)
    if dynamic_shapes:
        base_idx = len(ins) + len(outs)
        for offset, dim_name in enumerate(DYNAMIC_DIMS):
            args.append(f"constant uint& {dim_name} [[buffer({base_idx + offset})]]")
    args += ["uint3 thread_position_in_grid [[thread_position_in_grid]]"]
    if stage == "bwd_time_parallel_native":
        body_stage = "bwd_time_parallel"
    elif stage in _ROW_PREFIX_BASE:
        body_stage = "bwd_time_row_prefix"
    else:
        body_stage = stage
    body = (Path(__file__).parent / "kernels" / f"matrix_{body_stage}.metal").read_text()
    source = (
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
        + header
        + views
    )
    source += "\nkernel void ssd(" + ",\n".join(args) + "){\n" + bindings + body + "\n}"
    return source


@lru_cache(maxsize=512)
def _compiled_kernel(static_key, stage):
    return torch.mps.compile_shader(stage_source(static_key, stage, dynamic_shapes=True))


def _kernel(config, stage):
    return _compiled_kernel(static_config_key(config), stage)


@lru_cache(maxsize=1)
def _threadgroup_memory_limit():
    metal = c.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    metal.MTLCreateSystemDefaultDevice.argtypes, metal.MTLCreateSystemDefaultDevice.restype = [], c.c_void_p
    objc.sel_registerName.argtypes, objc.sel_registerName.restype = [c.c_char_p], c.c_void_p
    send = c.CFUNCTYPE(c.c_size_t, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    release = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p)(("objc_msgSend", objc))
    device = metal.MTLCreateSystemDefaultDevice()
    if not device:
        raise RuntimeError("No default Metal device")
    try:
        return send(device, objc.sel_registerName(b"maxThreadgroupMemoryLength"))
    finally:
        release(device, objc.sel_registerName(b"release"))


@lru_cache(maxsize=256)
def _row_prefix_capability(static_key, base_stage):
    original = _compiled_kernel(static_key, base_stage)
    threads = ((dict(static_key)["Q"] + 31) // 32) * 32
    if (
        original.ssd.thread_execution_width != 32
        or threads > original.ssd.max_threads_per_threadgroup
    ):
        return base_stage, 32
    stage = base_stage.replace("parallel", "row_prefix")
    candidate = _compiled_kernel(static_key, stage)
    function = candidate.ssd
    if (
        function.thread_execution_width != 32
        or threads > function.max_threads_per_threadgroup
        or function.static_thread_group_memory_length > _threadgroup_memory_limit()
    ):
        return base_stage, 32
    return stage, threads


def _row_prefix_kernel(config, base_stage):
    chosen_stage, threads = _row_prefix_capability(static_config_key(config), base_stage)
    return _kernel(config, chosen_stage), threads


def forward_grids(bs, nc, h, p, g, n, q):
    qt = (q + 31) // 32
    pt = (p + 31) // 32
    nt = (n + 31) // 32
    grids = (
        (32, 1, bs * nc * h),
        (128 * qt, qt, bs * nc * g),
        (128 * pt, nt, bs * nc * h),
        (32, p, bs * h),
        (128 * qt, pt, bs * nc * h),
    )
    groups = (32, 128, 128, 32, 128)
    return grids, groups


def forward(config, arrays, *, return_intermediates=False):
    cfg = dict(config)
    if cfg["Q"] < 8 or cfg["Q"] % 8:
        raise ValueError("matrix chunk size must be divisible by 8")
    if cfg["Q"] > 8192:
        raise NotImplementedError("Metal matrix chunk_size supports up to 8192")
    bs, t, h, p, g, n, q, k = (cfg[v] for v in ("BS", "T", "H", "P", "G", "N", "Q", "K"))
    nc = k - 1
    device = arrays[0].device
    empty = lambda shape: torch.empty(shape, device=device, dtype=torch.float32)
    delta, prefix = empty((bs, t, h)), empty((2, bs, nc, h, q))
    cb, u = empty((bs, nc, g, q, q)), empty((bs, nc, h, p, n))
    checkpoints, final = empty((bs, k, h, p, n)), empty((bs, h, p, n))
    y = torch.empty_like(arrays[0])
    pre_gate = empty((bs, t, h, p) if cfg["SAVE_PRE_GATE"] else (1,))
    x, dt, a, b, c_mat, d, z, bias, s0, seq, limits = arrays
    grids, groups = forward_grids(bs, nc, h, p, g, n, q)
    _kernel(config, "preprocess").ssd(
        dt, a, bias, limits, seq, delta, prefix, bs, t, k, threads=grids[0], group_size=(groups[0], 1, 1)
    )
    _kernel(config, "cb").ssd(
        b, c_mat, seq, cb, bs, t, k, threads=grids[1], group_size=(groups[1], 1, 1)
    )
    _kernel(config, "states").ssd(
        x, b, a, delta, prefix, seq, u, bs, t, k, threads=grids[2], group_size=(groups[2], 1, 1)
    )
    _kernel(config, "carry").ssd(
        s0, u, prefix, seq, checkpoints, final, bs, t, k, threads=grids[3], group_size=(groups[3], 1, 1)
    )
    _kernel(config, "output").ssd(
        x,
        c_mat,
        a,
        d,
        z,
        delta,
        prefix,
        cb,
        checkpoints,
        seq,
        y,
        pre_gate,
        bs,
        t,
        k,
        threads=grids[4],
        group_size=(groups[4], 1, 1),
    )
    if return_intermediates:
        return y, final, checkpoints, pre_gate, delta, prefix, cb
    return y, final, checkpoints, pre_gate


def compute_varlen_states(
    config, arrays, checkpoints, delta, prefix, cu_seqlens, *, out_dtype=torch.float32
):
    cfg = dict(config)
    bs, t, h, p, n, k = (cfg[v] for v in ("BS", "T", "H", "P", "N", "K"))
    device = arrays[0].device
    num_seqs = int(cu_seqlens.shape[0]) - 1
    if num_seqs == 0:
        return torch.empty((0, h, p, n), device=device, dtype=out_dtype)
    cfg["TYPE_VARLEN_STATE"] = TYPE_CODES[out_dtype]
    varlen_out = torch.empty((num_seqs, h, p, n), device=device, dtype=out_dtype)
    cu_i32 = (
        cu_seqlens.contiguous()
        if cu_seqlens.dtype == torch.int32
        else cu_seqlens.to(torch.int32).contiguous()
    )
    num_seqs_t = torch.tensor([num_seqs], device=device, dtype=torch.int32)
    p_grid = ((p + 3) // 4) * 4
    _kernel(tuple(cfg.items()), "varlen_states").ssd(
        arrays[0],
        arrays[3],
        arrays[2],
        delta,
        prefix,
        checkpoints,
        arrays[9],
        cu_i32,
        num_seqs_t,
        varlen_out,
        bs,
        t,
        k,
        threads=(32, p_grid, num_seqs * h),
        group_size=(32, 4, 1),
    )
    return varlen_out


def reverse_adjoint(config, arrays, dy, ds, *, pre_gate=None, saved_fwd=None):
    cfg = dict(config)
    bs, t, h, p, g, n, q, k = (cfg[v] for v in ("BS", "T", "H", "P", "G", "N", "Q", "K"))
    nc = k - 1
    qt, pt, nt = (q + 31) // 32, (p + 31) // 32, (n + 31) // 32
    device = dy.device
    empty = lambda shape: torch.empty(shape, device=device, dtype=torch.float32)
    x, dt, a, b, c_mat, d, z, bias, _s0, seq, limits = arrays[:11]
    dy_c = dy.contiguous()
    ds_c = ds.contiguous()

    if saved_fwd is not None:
        delta, prefix, cb = saved_fwd
    else:
        delta, prefix = empty((bs, t, h)), empty((2, bs, nc, h, q))
        _kernel(config, "preprocess").ssd(
            dt, a, bias, limits, seq, delta, prefix, bs, t, k, threads=(32, 1, bs * nc * h), group_size=(32, 1, 1)
        )
        cb = empty((bs, nc, g, q, q))
        _kernel(config, "cb").ssd(
            b, c_mat, seq, cb, bs, t, k, threads=(128 * qt, qt, bs * nc * g), group_size=(128, 1, 1)
        )

    effective_dy = empty((bs, t, h, p))
    if cfg["SAVE_PRE_GATE"]:
        dpart = empty((2, bs, h, nc, p))
        dz = torch.zeros_like(z)
        pg = pre_gate
    else:
        dummy = empty((1,))
        dpart, dz, pg = dummy, torch.zeros(1, device=device, dtype=z.dtype), dummy
    _kernel(config, "bwd_gate").ssd(
        x, dy_c, z, pg, effective_dy, dpart, dz, bs, t, k, threads=(32, p, bs * nc * h), group_size=(32, 1, 1)
    )

    dstates_local = empty((bs, nc, h, p, n))
    _kernel(config, "bwd_dstates").ssd(
        effective_dy,
        c_mat,
        prefix,
        seq,
        dstates_local,
        bs,
        t,
        k,
        threads=(128 * pt, nt, bs * nc * h),
        group_size=(128, 1, 1),
    )
    dstates = empty((bs, nc, h, p, n))
    ds0 = empty((bs, h, p, n))
    _kernel(config, "bwd_state_passing").ssd(
        ds_c, dstates_local, prefix, seq, dstates, ds0, bs, t, k, threads=(32, p, bs * h), group_size=(32, 1, 1)
    )

    dx = torch.empty_like(dy_c)
    acc = empty((bs, t, h, p))
    _kernel(config, "bwd_dx").ssd(
        cb,
        effective_dy,
        b,
        dstates,
        delta,
        prefix,
        a,
        d,
        seq,
        dx,
        acc,
        bs,
        t,
        k,
        threads=(128 * qt, pt, bs * nc * h),
        group_size=(128, 1, 1),
    )
    if cfg["SAVE_PRE_GATE"]:
        return dx, dstates, ds0, delta, prefix, effective_dy, acc, cb, dpart, dz
    return dx, dstates, delta, prefix, effective_dy, acc


def bc_adjoint(config, arrays, dstates, delta, prefix, effective_dy, *, reduce_buckets=False):
    cfg = dict(config)
    bs, t, h, g, n, q, k = (cfg[v] for v in ("BS", "T", "H", "G", "N", "Q", "K"))
    nc = k - 1
    qt, nt = (q + 31) // 32, (n + 31) // 32
    device = arrays[0].device
    bc_buckets = g * min(h // g, 8) if (reduce_buckets and h > g) else h
    bc_cfg = (
        tuple({**cfg, "BC_BUCKETS": bc_buckets}.items())
        if bc_buckets != cfg.get("BC_BUCKETS", h)
        else config
    )
    weighted = torch.empty((bs, nc, h, q, q), device=device, dtype=torch.float32)
    db, dc = [
        torch.empty((bs, t, bc_buckets, n), device=device, dtype=torch.float32) for _ in range(2)
    ]
    boundary_b, boundary_c = [
        torch.empty(
            (bs, t, h, (n + 7) // 8) if cfg["SAVE_PRE_GATE"] else (1,),
            device=device,
            dtype=torch.float32,
        )
        for _ in range(2)
    ]
    _kernel(config, "bwd_xy").ssd(
        arrays[0],
        effective_dy,
        arrays[2],
        delta,
        prefix,
        arrays[9],
        weighted,
        bs,
        t,
        k,
        threads=(128 * qt, qt, bs * nc * h),
        group_size=(128, 1, 1),
    )
    if h > g:
        dcb = torch.empty((bs, nc, g, q, q), device=device, dtype=torch.float32)
        qx, qy = ((q + 31) // 32) * 32, ((q + 3) // 4) * 4
        _kernel(config, "bwd_dcb").ssd(
            weighted,
            dcb,
            bs,
            t,
            k,
            threads=(qx, qy, bs * nc * g),
            group_size=(32, 4, 1),
        )
        db_local = torch.empty((bs, t, g, n), device=device, dtype=torch.float32)
        dc_local = torch.empty((bs, t, g, n), device=device, dtype=torch.float32)
        _kernel(config, "bwd_bc_group").ssd(
            arrays[3],
            arrays[4],
            dcb,
            arrays[9],
            db_local,
            dc_local,
            bs,
            t,
            k,
            threads=(128 * qt, nt, bs * nc * g),
            group_size=(128, 1, 1),
        )
        _kernel(bc_cfg, "bwd_bc_carry").ssd(
            arrays[0],
            arrays[3],
            arrays[4],
            arrays[2],
            delta,
            prefix,
            effective_dy,
            db_local,
            dc_local,
            arrays[11],
            dstates,
            arrays[9],
            db,
            dc,
            boundary_b,
            boundary_c,
            bs,
            t,
            k,
            threads=(128 * qt, nt, bs * nc * bc_buckets),
            group_size=(128, 1, 1),
        )
    else:
        _kernel(config, "bwd_bc").ssd(
            arrays[0],
            arrays[3],
            arrays[4],
            arrays[2],
            delta,
            prefix,
            effective_dy,
            weighted,
            arrays[11],
            dstates,
            arrays[9],
            db,
            dc,
            boundary_b,
            boundary_c,
            bs,
            t,
            k,
            threads=(128 * qt, nt, bs * nc * h),
            group_size=(128, 1, 1),
        )
    return db, dc, weighted, boundary_b, boundary_c


def full_backward(
    config,
    arrays,
    pre_gate,
    dy,
    ds,
    *,
    parallel_time=False,
    native_time=False,
    row_prefix=False,
    saved_fwd=None,
):
    cfg = dict(config)
    bs, t, h, p, g, n, q, k = (cfg[v] for v in ("BS", "T", "H", "P", "G", "N", "Q", "K"))
    nc = k - 1
    empty = lambda shape: torch.empty(shape, device=dy.device, dtype=torch.float32)
    dx, dstates, ds0, delta, prefix, effective_dy, acc, cb, dpart, dz = reverse_adjoint(
        config, arrays, dy, ds, pre_gate=pre_gate, saved_fwd=saved_fwd
    )
    dbh, dch, weighted, boundary_b, boundary_c = bc_adjoint(
        config, arrays, dstates, delta, prefix, effective_dy, reduce_buckets=True
    )
    ddt, apart, biaspart = (
        torch.empty_like(arrays[1]),
        empty((bs, h, nc)),
        empty((bs, h, nc)),
    )
    time_inputs = (
        arrays[0],
        arrays[1],
        arrays[2],
        arrays[7],
        arrays[10],
        delta,
        prefix,
        weighted,
        cb,
        boundary_b,
        boundary_c,
        arrays[11],
        dstates,
        acc,
        arrays[9],
    )
    if native_time or (parallel_time and cfg["TYPE_X"] and not cfg["HAS_Z"]):
        time_a, time_bias = empty((bs, t, h)), empty((bs, t, h))
        stage = "bwd_time_parallel_native" if native_time else "bwd_time_parallel"
        library, group = (
            _row_prefix_kernel(config, stage) if row_prefix else (_kernel(config, stage), 32)
        )
        library.ssd(
            *time_inputs,
            effective_dy,
            ddt,
            time_a,
            time_bias,
            bs,
            t,
            k,
            threads=(((q + 31) // 32) * 32, 1, bs * nc * h),
            group_size=(group, 1, 1),
        )
        _kernel(config, "bwd_time_parts").ssd(
            time_a,
            time_bias,
            apart,
            biaspart,
            bs,
            t,
            k,
            threads=(32, 1, bs * nc * h),
            group_size=(32, 1, 1),
        )
    else:
        _kernel(config, "bwd_time").ssd(
            *time_inputs,
            ddt,
            apart,
            biaspart,
            bs,
            t,
            k,
            threads=(32, 1, bs * nc * h),
            group_size=(32, 1, 1),
        )
    bc_buckets = g * min(h // g, 8) if h > g else h
    red_cfg = (
        tuple({**cfg, "BC_BUCKETS": bc_buckets}.items())
        if bc_buckets != cfg.get("BC_BUCKETS", h)
        else config
    )
    da, dd, dbias = [torch.zeros_like(arrays[i]) for i in (2, 5, 7)]
    db, dc = torch.empty_like(arrays[3]), torch.empty_like(arrays[4])
    _kernel(red_cfg, "bwd_reduce").ssd(
        apart,
        biaspart,
        dpart,
        dbh,
        dch,
        da,
        dbias,
        dd,
        db,
        dc,
        bs,
        t,
        k,
        threads=(max(bs * t * g * n, h * p), 1, 1),
        group_size=(128, 1, 1),
    )
    return dx, ddt, da, db, dc, dd, dz, dbias, ds0

