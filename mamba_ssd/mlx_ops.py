from functools import lru_cache
from pathlib import Path

from .matrix import (
    _ROW_PREFIX_ARITHMETIC,
    _ROW_PREFIX_BASE,
    _SOURCE_OPERAND_ROUNDING,
    STAGES,
    forward_grids,
)
from .metal import (
    DYNAMIC_DIMS,
    INPUTS,
    STEP_OUTPUTS,
    configuration,
    kernel_source,
    normalize_state_update_shapes,
    static_config_key,
)

_MLX_WRITE_VIEWS = """
template<typename T> struct SSDMLXRef {
    device T* p;
    void operator=(float v) { *p = static_cast<T>(v); }
};
template<> struct SSDMLXRef<bfloat16_t> {
    device bfloat16_t* p;
    void operator=(float v) {
        uint bits = as_type<uint>(v);
        uint rounded = (bits & 0x7fffffffu) > 0x7f800000u ? (bits >> 16) | 0x0040u
            : (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
        *reinterpret_cast<device ushort*>(p) = ushort(rounded);
    }
};
template<typename T> struct SSDMLXWrite {
    device T* p;
    SSDMLXRef<T> operator[](uint i) const { return {p + i}; }
};
template<typename T> inline SSDMLXWrite<T> ssd_mlx_out(device T* p) { return {p}; }
"""

_MATRIX_HELPERS = """
inline void ssd_kahan(thread float& total, thread float& error, float value) {
    float adjusted=value-error, next=total+adjusted;
    error=(next-total)-adjusted; total=next;
}
inline void ssd_neumaier(thread float& total, thread float& error, float value) {
    float next=total+value;
    error+=abs(total)>=abs(value) ? (total-next)+value : (value-next)+total;
    total=next;
}
template<typename PP>
inline float ssd_prefix_decay(PP Prefix,uint row,uint i,uint bs,uint k_dim) {
    uint index=row*Q+i;
    float high=Prefix[index],error=Prefix[bs*(k_dim-1)*H*Q+index];
    float correction=exp(-error);
    if (!isfinite(high) || !isfinite(correction) || correction==0.0f)
        return exp(high-error);
    return exp(high)*correction;
}
#define ssd_prefix_decay(Prefix,row,i) ssd_prefix_decay(Prefix,row,i,BS,K)
template<typename PD, typename PP, typename PA>
inline float ssd_segment_decay(PD Delta, PP Prefix,
                               PA A, uint row,uint b,uint h,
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


def _mlx_type_codes():
    import mlx.core as mx

    return {mx.float32: 0, mx.float16: 1, mx.bfloat16: 2}


def _validate_mlx(x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit):
    import mlx.core as mx

    codes = _mlx_type_codes()
    if x.ndim != 4 or min(x.shape) < 1:
        raise ValueError("x must have nonempty shape [batch,time,heads,channels]")
    bs, t, h, p = x.shape
    if B.ndim != 4 or B.shape != C.shape or B.shape[:2] != (bs, t):
        raise ValueError("B and C must have equal shape [batch,time,groups,state]")
    g, n = B.shape[2:]
    if g < 1 or n < 1 or h % g:
        raise ValueError("heads must be divisible by the nonempty B/C group count")
    if dt.shape != (bs, t, h) or A.shape != (h,):
        raise ValueError("dt must be [batch,time,heads] and A must be [heads]")
    if D is not None and D.shape not in {(h,), (h, p)}:
        raise ValueError("D must be [heads] or [heads,channels]")
    if z is not None and z.shape != x.shape:
        raise ValueError("z must match x")
    if dt_bias is not None and dt_bias.shape != (h,):
        raise ValueError("dt_bias must be [heads]")
    if initial_states is not None and initial_states.shape != (bs, h, p, n):
        raise ValueError("initial_states must be [batch,heads,channels,state]")
    if seq_idx is not None:
        if seq_idx.shape != (bs, t):
            raise ValueError("seq_idx must be [batch,time]")
        if seq_idx.dtype != mx.int32:
            raise ValueError("MLX Metal seq_idx must be int32")
        if t > 1:
            try:
                bad = bool(mx.any(seq_idx[:, 1:] < seq_idx[:, :-1]).item())
            except ValueError as exc:
                if "[eval]" not in str(exc):
                    raise
                bad = False
            if bad:
                raise ValueError("packed seq_idx must be nondecreasing; reused IDs are unsupported")
    if not 0 <= dt_limit[0] <= dt_limit[1]:
        raise ValueError("dt_limit must satisfy 0 <= minimum <= maximum")
    for name, val in {"x": x, "dt": dt, "B": B, "C": C, "z": z}.items():
        if val is not None and val.dtype not in codes:
            raise NotImplementedError(f"MLX Metal {name} requires float32, float16 or bfloat16")
    for name, val in {"A": A, "D": D, "dt_bias": dt_bias, "initial_states": initial_states}.items():
        if val is not None and val.dtype != mx.float32:
            raise NotImplementedError(f"MLX Metal {name} requires float32")
    return bs, t, h, p, g, n


@lru_cache(maxsize=512)
def _mlx_stage_kernel(static_key, stage):
    import mlx.core as mx

    cfg = {k: v for k, v in dict(static_key).items() if k not in DYNAMIC_DIMS}
    header_base, _ = kernel_source(cfg)
    header = "#include <metal_simdgroup_matrix>\n" + header_base + _MLX_WRITE_VIEWS + _MATRIX_HELPERS
    if stage in _ROW_PREFIX_BASE:
        header += _ROW_PREFIX_ARITHMETIC
        base = _ROW_PREFIX_BASE[stage]
    else:
        base = stage
    if base in {"bwd_time_parallel", "bwd_time_parts"}:
        header += _SOURCE_OPERAND_ROUNDING
    if base in {"bwd_time_parallel", "bwd_time_parallel_native"}:
        header += f"\n#define SSD_SOURCE_CB {int(base == 'bwd_time_parallel')}\n"

    ins, outs = STAGES[stage]
    out_names = tuple(name + "_out" for name in outs)
    if stage == "bwd_time_parallel_native":
        body_stage = "bwd_time_parallel"
    elif stage in _ROW_PREFIX_BASE:
        body_stage = "bwd_time_row_prefix"
    else:
        body_stage = stage
    raw_body = (Path(__file__).parent / "kernels" / f"matrix_{body_stage}.metal").read_text()

    prelude = "const uint BS = ShapeParams[0], T = ShapeParams[1], K = ShapeParams[2];\n"
    prelude += "\n".join(f"auto {name} = ssd_mlx_out({name}_out);" for name in outs) + "\n"
    return mx.fast.metal_kernel(
        name=f"ssd_mlx_{stage}",
        input_names=[*ins, "ShapeParams"],
        output_names=list(out_names),
        header=header,
        source=prelude + raw_body,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=128)
def _mlx_step_kernel(static_key):
    import mlx.core as mx

    cfg = {k: v for k, v in dict(static_key).items() if k not in DYNAMIC_DIMS}
    header_base, raw_body = kernel_source(cfg, kernel_name="step")
    header = header_base + _MLX_WRITE_VIEWS
    out_names = [name + "_out" for name in STEP_OUTPUTS]
    prelude = "const uint BS = ShapeParams[0], T = ShapeParams[1], K = ShapeParams[2];\n"
    prelude += "\n".join(f"auto {name} = ssd_mlx_out({name}_out);" for name in STEP_OUTPUTS) + "\n"
    return mx.fast.metal_kernel(
        name="ssd_mlx_step",
        input_names=[*INPUTS, "ShapeParams"],
        output_names=out_names,
        header=header,
        source=prelude + raw_body,
        compile_options={"math_mode": "safe"},
    )


def _mlx_matrix_forward(cfg, arrays, shape_params):
    import mlx.core as mx

    bs, t, h, p, g, n, q, k = (cfg[v] for v in ("BS", "T", "H", "P", "G", "N", "Q", "K"))
    nc = k - 1
    skey = static_config_key(cfg)
    x, dt, a, b, c_mat, d, z, bias, s0, seq, limits = arrays
    grids, groups = forward_grids(bs, nc, h, p, g, n, q)

    delta, prefix = _mlx_stage_kernel(skey, "preprocess")(
        inputs=[dt, a, bias, limits, seq, shape_params],
        grid=grids[0],
        threadgroup=(groups[0], 1, 1),
        output_shapes=[(bs, t, h), (2, bs, nc, h, q)],
        output_dtypes=[mx.float32, mx.float32],
    )
    (cb,) = _mlx_stage_kernel(skey, "cb")(
        inputs=[b, c_mat, seq, shape_params],
        grid=grids[1],
        threadgroup=(groups[1], 1, 1),
        output_shapes=[(bs, nc, g, q, q)],
        output_dtypes=[mx.float32],
    )
    (u,) = _mlx_stage_kernel(skey, "states")(
        inputs=[x, b, a, delta, prefix, seq, shape_params],
        grid=grids[2],
        threadgroup=(groups[2], 1, 1),
        output_shapes=[(bs, nc, h, p, n)],
        output_dtypes=[mx.float32],
    )
    checkpoints, final = _mlx_stage_kernel(skey, "carry")(
        inputs=[s0, u, prefix, seq, shape_params],
        grid=grids[3],
        threadgroup=(groups[3], 1, 1),
        output_shapes=[(bs, k, h, p, n), (bs, h, p, n)],
        output_dtypes=[mx.float32, mx.float32],
    )
    pg_shape = (bs, t, h, p) if cfg["SAVE_PRE_GATE"] else (1,)
    y, pre_gate = _mlx_stage_kernel(skey, "output")(
        inputs=[x, c_mat, a, d, z, delta, prefix, cb, checkpoints, seq, shape_params],
        grid=grids[4],
        threadgroup=(groups[4], 1, 1),
        output_shapes=[(bs, t, h, p), pg_shape],
        output_dtypes=[x.dtype, mx.float32],
    )
    return y, final, checkpoints, pre_gate, delta, prefix, cb


def _mlx_matrix_backward(
    cfg, arrays, checkpoints, pre_gate, delta, prefix, cb, dy, ds, shape_params, *, row_prefix=True, source_cb=False
):
    import mlx.core as mx

    bs, t, h, p, g, n, q, k = (cfg[v] for v in ("BS", "T", "H", "P", "G", "N", "Q", "K"))
    nc = k - 1
    qt, pt, nt = (q + 31) // 32, (p + 31) // 32, (n + 31) // 32
    skey = static_config_key(cfg)
    x, dt, a, b, c_mat, d, z, bias, _s0, seq, limits = arrays
    effective_dy, dpart, dz = _mlx_stage_kernel(skey, "bwd_gate")(
        inputs=[x, dy, z, pre_gate, shape_params],
        grid=(32, p, bs * nc * h),
        threadgroup=(32, 1, 1),
        output_shapes=[(bs, t, h, p), (2, bs, h, nc, p), z.shape],
        output_dtypes=[mx.float32, mx.float32, z.dtype],
        init_value=0,
    )
    (dstates_local,) = _mlx_stage_kernel(skey, "bwd_dstates")(
        inputs=[effective_dy, c_mat, prefix, seq, shape_params],
        grid=(128 * pt, nt, bs * nc * h),
        threadgroup=(128, 1, 1),
        output_shapes=[(bs, nc, h, p, n)],
        output_dtypes=[mx.float32],
    )
    dstates, ds0 = _mlx_stage_kernel(skey, "bwd_state_passing")(
        inputs=[ds, dstates_local, prefix, seq, shape_params],
        grid=(32, p, bs * h),
        threadgroup=(32, 1, 1),
        output_shapes=[(bs, nc, h, p, n), (bs, h, p, n)],
        output_dtypes=[mx.float32, mx.float32],
    )
    dx, acc = _mlx_stage_kernel(skey, "bwd_dx")(
        inputs=[cb, effective_dy, b, dstates, delta, prefix, a, d, seq, shape_params],
        grid=(128 * qt, pt, bs * nc * h),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape, (bs, t, h, p)],
        output_dtypes=[x.dtype, mx.float32],
    )
    (weighted,) = _mlx_stage_kernel(skey, "bwd_xy")(
        inputs=[x, effective_dy, a, delta, prefix, seq, shape_params],
        grid=(128 * qt, qt, bs * nc * h),
        threadgroup=(128, 1, 1),
        output_shapes=[(bs, nc, h, q, q)],
        output_dtypes=[mx.float32],
    )
    nt_blocks = (n + 7) // 8
    bc_buckets = g * min(h // g, 8) if h > g else h
    bc_skey = (
        static_config_key({**cfg, "BC_BUCKETS": bc_buckets})
        if bc_buckets != cfg.get("BC_BUCKETS", h)
        else skey
    )
    if h > g:
        qx, qy = ((q + 31) // 32) * 32, ((q + 3) // 4) * 4
        (dcb,) = _mlx_stage_kernel(skey, "bwd_dcb")(
            inputs=[weighted, shape_params],
            grid=(qx, qy, bs * nc * g),
            threadgroup=(32, 4, 1),
            output_shapes=[(bs, nc, g, q, q)],
            output_dtypes=[mx.float32],
        )
        db_local, dc_local = _mlx_stage_kernel(skey, "bwd_bc_group")(
            inputs=[b, c_mat, dcb, seq, shape_params],
            grid=(128 * qt, nt, bs * nc * g),
            threadgroup=(128, 1, 1),
            output_shapes=[(bs, t, g, n), (bs, t, g, n)],
            output_dtypes=[mx.float32, mx.float32],
        )
        dbh, dch, boundary_b, boundary_c = _mlx_stage_kernel(bc_skey, "bwd_bc_carry")(
            inputs=[
                x,
                b,
                c_mat,
                a,
                delta,
                prefix,
                effective_dy,
                db_local,
                dc_local,
                checkpoints,
                dstates,
                seq,
                shape_params,
            ],
            grid=(128 * qt, nt, bs * nc * bc_buckets),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (bs, t, bc_buckets, n),
                (bs, t, bc_buckets, n),
                (bs, t, h, nt_blocks),
                (bs, t, h, nt_blocks),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )
    else:
        dbh, dch, boundary_b, boundary_c = _mlx_stage_kernel(skey, "bwd_bc")(
            inputs=[x, b, c_mat, a, delta, prefix, effective_dy, weighted, checkpoints, dstates, seq, shape_params],
            grid=(128 * qt, nt, bs * nc * h),
            threadgroup=(128, 1, 1),
            output_shapes=[(bs, t, h, n), (bs, t, h, n), (bs, t, h, nt_blocks), (bs, t, h, nt_blocks)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )

    time_threads = ((q + 31) // 32) * 32
    use_source_cb = source_cb and cfg["TYPE_X"] != 0 and not cfg["HAS_Z"]
    base_time_stage = "bwd_time_parallel" if use_source_cb else "bwd_time_parallel_native"
    if row_prefix and time_threads <= 1024:
        time_stage = base_time_stage.replace("parallel", "row_prefix")
        time_group = time_threads
    else:
        time_stage = base_time_stage
        time_group = 32
    ddt, time_a, time_bias = _mlx_stage_kernel(skey, time_stage)(
        inputs=[
            x,
            dt,
            a,
            bias,
            limits,
            delta,
            prefix,
            weighted,
            cb,
            boundary_b,
            boundary_c,
            checkpoints,
            dstates,
            acc,
            seq,
            effective_dy,
            shape_params,
        ],
        grid=(time_threads, 1, bs * nc * h),
        threadgroup=(time_group, 1, 1),
        output_shapes=[dt.shape, (bs, t, h), (bs, t, h)],
        output_dtypes=[dt.dtype, mx.float32, mx.float32],
    )
    apart, biaspart = _mlx_stage_kernel(skey, "bwd_time_parts")(
        inputs=[time_a, time_bias, shape_params],
        grid=(32, 1, bs * nc * h),
        threadgroup=(32, 1, 1),
        output_shapes=[(bs, h, nc), (bs, h, nc)],
        output_dtypes=[mx.float32, mx.float32],
    )
    da, dbias, dd, db, dc = _mlx_stage_kernel(bc_skey, "bwd_reduce")(
        inputs=[apart, biaspart, dpart, dbh, dch, shape_params],
        grid=(max(bs * t * g * n, h * p), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[a.shape, bias.shape, d.shape, b.shape, c_mat.shape],
        output_dtypes=[mx.float32, mx.float32, mx.float32, b.dtype, c_mat.dtype],
        init_value=0,
    )
    return dx, ddt, da, db, dc, dd, dz, dbias, ds0


def mlx_ssd_forward(
    x,
    dt,
    A,
    B,
    C,
    *,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    chunk_size=256,
    row_prefix=True,
    source_cb=False,
):
    import mlx.core as mx

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 8 or chunk_size % 8:
        raise ValueError("MLX matrix chunk_size must be positive and divisible by 8")
    if chunk_size > 8192:
        raise NotImplementedError("MLX Metal matrix chunk_size supports up to 8192")
    bs, t, h, p, _g, n = _validate_mlx(
        x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit
    )
    codes = _mlx_type_codes()
    dummy = mx.zeros((1,), dtype=mx.float32)
    d_arr = D if D is not None else dummy
    z_arr = z if z is not None else dummy
    bias_arr = dt_bias if dt_bias is not None else dummy
    s0_arr = (
        initial_states
        if initial_states is not None
        else mx.zeros((bs, h, p, n), dtype=mx.float32)
    )
    seq_arr = seq_idx if seq_idx is not None else mx.zeros((1,), dtype=mx.int32)
    limits_arr = mx.array([float(dt_limit[0]), float(dt_limit[1])], dtype=mx.float32)

    cfg = configuration(
        x.shape,
        B.shape,
        chunk_size,
        dt_softplus,
        0 if D is None else D.ndim,
        z is not None,
        dt_bias is not None,
        seq_idx is not None,
    )
    cfg["SAVE_PRE_GATE"] = 1
    for role, arr in {"X": x, "DT": dt, "B": B, "C": C, "Z": z_arr}.items():
        cfg["TYPE_" + role] = codes[arr.dtype]
    shape_params = mx.array([bs, t, cfg["K"]], dtype=mx.uint32)

    @mx.custom_function
    def _op(x_in, dt_in, a_in, b_in, c_in, d_in, z_in, bias_in, s0_in):
        arrays = (x_in, dt_in, a_in, b_in, c_in, d_in, z_in, bias_in, s0_in, seq_arr, limits_arr)
        return _mlx_matrix_forward(cfg, arrays, shape_params)

    @_op.vjp
    def _op_vjp(primals, cotangents, outputs):
        dy, ds = cotangents[0], cotangents[1]
        if dy is None:
            dy = mx.zeros_like(primals[0])
        if ds is None:
            ds = mx.zeros_like(primals[8])
        arrays = (*primals, seq_arr, limits_arr)
        return _mlx_matrix_backward(
            cfg,
            arrays,
            outputs[2],
            outputs[3],
            outputs[4],
            outputs[5],
            outputs[6],
            dy,
            ds,
            shape_params,
            row_prefix=row_prefix,
            source_cb=source_cb,
        )

    out = _op(x, dt, A, B, C, d_arr, z_arr, bias_arr, s0_arr)
    return out[0], out[1]


def mlx_chunk_scan_combined(
    x,
    dt,
    A,
    B,
    C,
    chunk_size=256,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    cu_seqlens=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    return_varlen_states=False,
    state_dtype=None,
):
    import mlx.core as mx

    codes = _mlx_type_codes()
    if state_dtype is not None and state_dtype not in codes:
        raise NotImplementedError("MLX Metal state_dtype requires float32, float16 or bfloat16")
    for name, val in {
        "A": A,
        "D": D,
        "dt_bias": dt_bias,
        "initial_states": initial_states,
    }.items():
        if val is not None and val.dtype not in codes:
            raise NotImplementedError(f"MLX Metal {name} requires float32, float16 or bfloat16")
    A_f32 = A if A.dtype == mx.float32 else A.astype(mx.float32)
    D_f32 = None if D is None else (D if D.dtype == mx.float32 else D.astype(mx.float32))
    bias_f32 = (
        None
        if dt_bias is None
        else (dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32))
    )
    s0_f32 = (
        None
        if initial_states is None
        else (
            initial_states
            if initial_states.dtype == mx.float32
            else initial_states.astype(mx.float32)
        )
    )
    if not return_varlen_states:
        y, final_state = mlx_ssd_forward(
            x,
            dt,
            A_f32,
            B,
            C,
            D=D_f32,
            z=z,
            dt_bias=bias_f32,
            initial_states=s0_f32,
            seq_idx=seq_idx,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            chunk_size=chunk_size,
        )
        if state_dtype is not None:
            final_state = final_state.astype(state_dtype)
        return (y, final_state) if return_final_states else y

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 8 or chunk_size % 8:
        raise ValueError("MLX matrix chunk_size must be positive and divisible by 8")
    if chunk_size > 8192:
        raise NotImplementedError("MLX Metal matrix chunk_size supports up to 8192")
    if cu_seqlens is None:
        raise ValueError("cu_seqlens must be provided if return_varlen_states is True")
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("passing cu_seqlens with return_varlen_states requires batch dimension 1")
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.shape[0] < 1
        or cu_seqlens.dtype not in {mx.int32, mx.int64}
    ):
        raise ValueError("cu_seqlens must be a nonempty 1D int32 or int64 array")
    bs, t, h, p, _g, n = _validate_mlx(
        x, dt, A_f32, B, C, D_f32, z, bias_f32, s0_f32, seq_idx, dt_limit
    )
    try:
        bad_cu = (
            int(cu_seqlens[0].item()) != 0
            or int(cu_seqlens[-1].item()) != t
            or (
                cu_seqlens.shape[0] > 1
                and bool(mx.any(cu_seqlens[1:] < cu_seqlens[:-1]).item())
            )
        )
    except ValueError as exc:
        if "[eval]" not in str(exc):
            raise
        bad_cu = False
    if bad_cu:
        raise ValueError("cu_seqlens must be nondecreasing from 0 to seqlen")

    dummy = mx.zeros((1,), dtype=mx.float32)
    d_arr = D_f32 if D_f32 is not None else dummy
    z_arr = z if z is not None else dummy
    bias_arr = bias_f32 if bias_f32 is not None else dummy
    s0_arr = (
        s0_f32
        if s0_f32 is not None
        else mx.zeros((bs, h, p, n), dtype=mx.float32)
    )
    seq_arr = seq_idx if seq_idx is not None else mx.zeros((1,), dtype=mx.int32)
    limits_arr = mx.array([float(dt_limit[0]), float(dt_limit[1])], dtype=mx.float32)
    cfg = configuration(
        x.shape,
        B.shape,
        chunk_size,
        dt_softplus,
        0 if D is None else D.ndim,
        z is not None,
        dt_bias is not None,
        seq_idx is not None,
    )
    for role, arr in {"X": x, "DT": dt, "B": B, "C": C, "Z": z_arr}.items():
        cfg["TYPE_" + role] = codes[arr.dtype]
    shape_params = mx.array([bs, t, cfg["K"]], dtype=mx.uint32)
    arrays = (x, dt, A_f32, B, C, d_arr, z_arr, bias_arr, s0_arr, seq_arr, limits_arr)
    y, final_state, checkpoints, _pre_gate, delta, prefix, _cb = _mlx_matrix_forward(
        cfg, arrays, shape_params
    )
    num_seqs = int(cu_seqlens.shape[0]) - 1
    out_state_dtype = state_dtype if state_dtype is not None else mx.float32
    if num_seqs == 0:
        varlen_states = mx.zeros((0, h, p, n), dtype=out_state_dtype)
    else:
        v_cfg = dict(cfg)
        v_cfg["TYPE_VARLEN_STATE"] = codes[out_state_dtype]
        cu_i32 = cu_seqlens if cu_seqlens.dtype == mx.int32 else cu_seqlens.astype(mx.int32)
        num_seqs_arr = mx.array([num_seqs], dtype=mx.int32)
        p_grid = ((p + 3) // 4) * 4
        (varlen_states,) = _mlx_stage_kernel(static_config_key(v_cfg), "varlen_states")(
            inputs=[
                x,
                B,
                A_f32,
                delta,
                prefix,
                checkpoints,
                seq_arr,
                cu_i32,
                num_seqs_arr,
                shape_params,
            ],
            grid=(32, p_grid, num_seqs * h),
            threadgroup=(32, 4, 1),
            output_shapes=[(num_seqs, h, p, n)],
            output_dtypes=[out_state_dtype],
        )
    if state_dtype is not None:
        final_state = final_state.astype(state_dtype)
    return (y, final_state, varlen_states) if return_final_states else (y, varlen_states)


def mlx_ssm_step(
    x,
    dt,
    A,
    B,
    C,
    *,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
):
    import mlx.core as mx

    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError("mlx_ssm_step requires x of shape [batch, 1, heads, channels]")
    bs, _t, h, p, _g, n = _validate_mlx(
        x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit
    )
    codes = _mlx_type_codes()
    dummy = mx.zeros((1,), dtype=mx.float32)
    d_arr = D if D is not None else dummy
    z_arr = z if z is not None else dummy
    bias_arr = dt_bias if dt_bias is not None else dummy
    s0_arr = (
        initial_states
        if initial_states is not None
        else mx.zeros((bs, h, p, n), dtype=mx.float32)
    )
    seq_arr = seq_idx if seq_idx is not None else mx.zeros((1,), dtype=mx.int32)
    limits_arr = mx.array([float(dt_limit[0]), float(dt_limit[1])], dtype=mx.float32)
    cfg = configuration(
        x.shape,
        B.shape,
        32,
        dt_softplus,
        0 if D is None else D.ndim,
        z is not None,
        dt_bias is not None,
        seq_idx is not None,
    )
    for role, arr in {"X": x, "DT": dt, "B": B, "C": C, "Z": z_arr}.items():
        cfg["TYPE_" + role] = codes[arr.dtype]
    shape_params = mx.array([bs, 1, cfg["K"]], dtype=mx.uint32)
    p_grid = ((p + 3) // 4) * 4
    skey = static_config_key(cfg)

    @mx.custom_function
    def _step_op(x_in, dt_in, a_in, b_in, c_in, d_in, z_in, bias_in, s0_in):
        return tuple(
            _mlx_step_kernel(skey)(
                inputs=[
                    x_in,
                    dt_in,
                    a_in,
                    b_in,
                    c_in,
                    d_in,
                    z_in,
                    bias_in,
                    s0_in,
                    seq_arr,
                    limits_arr,
                    shape_params,
                ],
                grid=(32, p_grid, bs * h),
                threadgroup=(32, 4, 1),
                output_shapes=[(bs, 1, h, p), (bs, h, p, n)],
                output_dtypes=[x_in.dtype, mx.float32],
            )
        )

    @_step_op.vjp
    def _step_op_vjp(primals, cotangents, _outputs):
        dy, ds = cotangents[0], cotangents[1]
        if dy is None:
            dy = mx.zeros_like(primals[0])
        if ds is None:
            ds = mx.zeros_like(primals[8])
        bwd_cfg = {**cfg, "Q": 8, "K": 2, "SAVE_PRE_GATE": 1}
        bwd_shape = mx.array([bs, 1, 2], dtype=mx.uint32)
        arrays = (*primals, seq_arr, limits_arr)
        fwd_outs = _mlx_matrix_forward(bwd_cfg, arrays, bwd_shape)
        return _mlx_matrix_backward(
            bwd_cfg,
            arrays,
            fwd_outs[2],
            fwd_outs[3],
            fwd_outs[4],
            fwd_outs[5],
            fwd_outs[6],
            dy,
            ds,
            bwd_shape,
        )

    return _step_op(x, dt, A, B, C, d_arr, z_arr, bias_arr, s0_arr)


_MLX_STATE_UPDATE_INPUTS = (
    "StateIn",
    "X",
    "Dt",
    "A",
    "B",
    "C",
    "D",
    "Z",
    "Bias",
    "BatchIdx",
    "Limits",
)
_MLX_STATE_UPDATE_OUTPUTS = ("StateOut", "Y")


@lru_cache(maxsize=128)
def _mlx_selective_state_update_kernel(static_key):
    import mlx.core as mx

    cfg = dict(static_key)
    header_base, raw_body = kernel_source(cfg, kernel_name="selective_state_update")
    header = header_base + _MLX_WRITE_VIEWS
    out_names = [name + "_out" for name in _MLX_STATE_UPDATE_OUTPUTS]
    prelude = "const uint BS = ShapeParams[0], CACHE_BS = ShapeParams[1];\n"
    prelude += (
        "\n".join(f"auto {name} = ssd_mlx_out({name}_out);" for name in _MLX_STATE_UPDATE_OUTPUTS)
        + "\n"
    )
    return mx.fast.metal_kernel(
        name="ssd_mlx_selective_state_update",
        input_names=[*_MLX_STATE_UPDATE_INPUTS, "ShapeParams"],
        output_names=out_names,
        header=header,
        source=prelude + raw_body,
        compile_options={"math_mode": "safe"},
    )


def mlx_selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    dt_limit=(0.0, float("inf")),
):
    import mlx.core as mx

    codes = _mlx_type_codes()
    if not 0 <= dt_limit[0] <= dt_limit[1]:
        raise ValueError("dt_limit must satisfy 0 <= minimum <= maximum")
    for name, val in {
        "state": state,
        "x": x,
        "dt": dt,
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "z": z,
        "dt_bias": dt_bias,
    }.items():
        if val is not None and val.dtype not in codes:
            raise NotImplementedError(f"MLX Metal {name} requires float32, float16 or bfloat16")
    if state_batch_indices is not None and state_batch_indices.dtype not in {mx.int32, mx.int64}:
        raise ValueError("state_batch_indices must use int32 or int64 integer indices")

    meta = normalize_state_update_shapes(
        tuple(state.shape),
        tuple(x.shape),
        tuple(dt.shape),
        tuple(A.shape),
        tuple(B.shape),
        tuple(C.shape),
        None if D is None else tuple(D.shape),
        None if z is None else tuple(z.shape),
        None if dt_bias is None else tuple(dt_bias.shape),
        None if state_batch_indices is None else tuple(state_batch_indices.shape),
    )
    bs, cache_bs, h, p, g, n = (
        meta["bs"],
        meta["cache_bs"],
        meta["h"],
        meta["p"],
        meta["g"],
        meta["n"],
    )
    dummy = mx.zeros((1,), dtype=mx.float32)
    dummy_idx = mx.zeros((1,), dtype=mx.int32)
    d_arr = D if D is not None else dummy
    z_arr = z if z is not None else dummy
    bias_arr = dt_bias if dt_bias is not None else dummy
    limits_arr = mx.array([float(dt_limit[0]), float(dt_limit[1])], dtype=mx.float32)

    if state_batch_indices is not None:
        idx_i32 = (
            state_batch_indices
            if state_batch_indices.dtype == mx.int32
            else state_batch_indices.astype(mx.int32)
        )
        valid = (idx_i32 >= 0) & (idx_i32 < cache_bs)
        safe_idx = mx.where(valid, idx_i32, 0)
        state_in = state[safe_idx]
        run_cache_bs = bs
    else:
        state_in = state
        run_cache_bs = cache_bs

    static_cfg = (
        ("H", h),
        ("P", p),
        ("G", g),
        ("N", n),
        ("R", (n + 31) // 32),
        ("SOFTPLUS", int(dt_softplus)),
        ("DT_MODE", meta["dt_mode"]),
        ("A_MODE", meta["a_mode"]),
        ("D_MODE", meta["d_mode"]),
        ("BIAS_MODE", meta["bias_mode"]),
        ("HAS_Z", int(z is not None)),
        ("HAS_BATCH_IDX", 0),
    )
    shape_params = mx.array([bs, run_cache_bs], dtype=mx.uint32)
    p_grid = ((p + 3) // 4) * 4
    state_rows, y_raw = _mlx_selective_state_update_kernel(static_cfg)(
        inputs=[
            state_in,
            x,
            dt,
            A,
            B,
            C,
            d_arr,
            z_arr,
            bias_arr,
            dummy_idx,
            limits_arr,
            shape_params,
        ],
        grid=(32, p_grid, bs * h),
        threadgroup=(32, 4, 1),
        output_shapes=[state_in.shape, x.shape],
        output_dtypes=[state.dtype, x.dtype],
    )
    if state_batch_indices is None:
        return y_raw, state_rows

    y_mask = valid.reshape((bs,) + (1,) * (y_raw.ndim - 1))
    y_out = mx.where(y_mask, y_raw, mx.zeros_like(y_raw))
    slots = mx.arange(cache_bs, dtype=mx.int32)
    match = slots[:, None] == idx_i32[None, :]
    any_match = mx.any(match, axis=1)
    which_b = mx.argmax(match.astype(mx.int32), axis=1)
    s_mask = any_match.reshape((cache_bs,) + (1,) * (state.ndim - 1))
    next_state = mx.where(s_mask, state_rows[which_b], state)
    return y_out, next_state

