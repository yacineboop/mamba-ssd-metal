import math
from functools import lru_cache
from pathlib import Path

import torch

from .dtypes import METAL_TYPES, TYPE_CODES, buffer_arguments
from .reference import validate

INPUTS = ("X", "Dt", "A", "B", "C", "D", "Z", "Bias", "S0", "Seq", "Limits")
OUTPUTS = ("Y", "Final", "Checkpoints")
STEP_OUTPUTS = ("Y", "Final")
BWD_INPUTS = INPUTS + ("Checkpoints", "DY", "DS")
GRADS = ("DX", "DDt", "DA", "DB", "DC", "DD", "DZ", "DBias", "DS0")
DYNAMIC_DIMS = ("BS", "T", "K")

MATRIX_REDUCTIONS = {
    "deterministic_matrix",
    "deterministic_parallel_time",
    "deterministic_parallel_native",
    "deterministic_row_prefix_time",
    "deterministic_row_prefix_native",
}
ALL_REDUCTIONS = {
    "atomic",
    "deterministic",
    "deterministic_serial",
    "deterministic_chunks",
    "deterministic_matrix_bc",
    *MATRIX_REDUCTIONS,
}


def static_config_key(config):
    return tuple((k, v) for k, v in dict(config).items() if k not in DYNAMIC_DIMS)


def configuration(shape, bc_shape, chunk_size, dt_softplus, d_mode, has_z, has_bias, has_seq):
    bs, length, heads, channels = shape
    _, _, groups, state = bc_shape
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("checkpoint_stride must be positive")
    return {
        "BS": bs,
        "T": length,
        "H": heads,
        "P": channels,
        "G": groups,
        "BC_BUCKETS": heads,
        "N": state,
        "Q": chunk_size,
        "K": (length + chunk_size - 1) // chunk_size + 1,
        "R": (state + 31) // 32,
        "SOFTPLUS": int(dt_softplus),
        "D_MODE": d_mode,
        "HAS_Z": int(has_z),
        "HAS_BIAS": int(has_bias),
        "HAS_SEQ": int(has_seq),
        "DISCRETE_DRIVE": 0,
        "SAVE_PRE_GATE": 0,
        "TYPE_X": 0,
        "TYPE_DT": 0,
        "TYPE_B": 0,
        "TYPE_C": 0,
        "TYPE_Z": 0,
    }


def kernel_source(config, backward=False, *, kernel_name=None):
    name = kernel_name if kernel_name is not None else ("backward" if backward else "recurrent")
    header = "\n".join(f"constant uint {k} = {v};" for k, v in config.items())
    header += """
inline float ssd_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -87.3365447505531f) {
        float scaled=exp(x+44.3614195558365f);
        return as_type<float>(uint(rint(scaled*0x1p85f)));
    }
    float e = exp(x), u = 1.0f + e;
    return u == 1.0f ? e : log(u) * (e / (u - 1.0f));
}
inline float ssd_clamp(float x, float low, float high) {
    uint bits=as_type<uint>(x), lo=as_type<uint>(low)&0x7fffffffu, hi=as_type<uint>(high)&0x7fffffffu;
    if ((bits&0x7f800000u)==0x7f800000u && (bits&0x007fffffu)) return x;
    if (bits&0x80000000u) return as_type<float>(lo);
    return as_type<float>(min(max(bits,lo),hi));
}
inline bool ssd_in_limits(float x, float low, float high) {
    uint bits=as_type<uint>(x), ax=bits&0x7fffffffu;
    if (ax>0x7f800000u) return false;
    uint lo=as_type<uint>(low)&0x7fffffffu, hi=as_type<uint>(high)&0x7fffffffu;
    if (bits&0x80000000u) return ax==0u && lo==0u;
    return ax>=lo && ax<=hi;
}
inline float ssd_mul(float a,float b) {
    uint aa=as_type<uint>(a)&0x7fffffffu, bb=as_type<uint>(b)&0x7fffffffu;
    bool sub_a=aa>0 && aa<0x00800000u, sub_b=bb>0 && bb<0x00800000u;
    if (sub_a || sub_b) {
        float tiny=sub_a ? a : b, other=sub_a ? b : a;
        uint bits=as_type<uint>(tiny);
        float normalized=float(bits&0x007fffffu)*0x1p-23f;
        if (bits&0x80000000u) normalized=-normalized;
        float scaled=normalized*other;
        if (!isfinite(scaled)) return scaled;
        if (abs(scaled)>=1.0f) return scaled*0x1p-126f;
        uint result=uint(rint(abs(scaled)*0x1p23f));
        return as_type<float>((as_type<uint>(scaled)&0x80000000u)|result);
    }
    return a*b;
}
inline float ssd_sigmoid(float x) {
    if (x < -87.3365447505531f) return ssd_softplus(x);
    float e=exp(-abs(x));
    return x>=0.0f ? 1.0f/(1.0f+e) : e/(1.0f+e);
}
inline bool ssd_is_subnormal(float x) {
    uint ax=as_type<uint>(x)&0x7fffffffu;
    return ax>0u && ax<0x00800000u;
}
inline float ssd_scale_up_126(float x) {
    uint bits=as_type<uint>(x), ax=bits&0x7fffffffu;
    if (ax==0u) return x;
    if (ax<0x00800000u) {
        float norm=float(ax)*0x1p-23f;
        return (bits&0x80000000u) ? -norm : norm;
    }
    return x*0x1p126f;
}
inline float ssd_scale_down_126(float scaled) {
    if (!isfinite(scaled)) return scaled;
    if (abs(scaled)>=1.0f) return scaled*0x1p-126f;
    uint result=uint(rint(abs(scaled)*0x1p23f));
    return as_type<float>((as_type<uint>(scaled)&0x80000000u)|result);
}
inline float ssd_add(float a,float b) {
    uint aa=as_type<uint>(a)&0x7fffffffu, bb=as_type<uint>(b)&0x7fffffffu;
    if (aa==0u) return b;
    if (bb==0u) return a;
    if (aa<0x00800000u || bb<0x00800000u || (aa<0x0d000000u && bb<0x0d000000u)) {
        if (aa>=0x7f800000u || bb>=0x7f800000u) return a+b;
        if (aa>=0x14000000u) return a;
        if (bb>=0x14000000u) return b;
        return ssd_scale_down_126(ssd_scale_up_126(a)+ssd_scale_up_126(b));
    }
    return a+b;
}
"""
    return header, (Path(__file__).parent / "kernels" / f"{name}.metal").read_text()


def standalone_source(config, backward=False, *, dynamic_shapes=False, step=False):
    cfg = dict(config)
    if dynamic_shapes:
        cfg = {k: v for k, v in cfg.items() if k not in DYNAMIC_DIMS}
    header, body = kernel_source(cfg, backward, kernel_name="step" if step else None)
    inputs = BWD_INPUTS if backward else INPUTS
    outputs = GRADS if backward else (STEP_OUTPUTS if step else OUTPUTS)
    views, args, bindings = buffer_arguments(cfg, inputs, outputs, atomic_outputs=backward)
    if dynamic_shapes:
        base_idx = len(inputs) + len(outputs)
        for offset, dim_name in enumerate(DYNAMIC_DIMS):
            args.append(f"constant uint& {dim_name} [[buffer({base_idx + offset})]]")
    args.append("uint3 thread_position_in_grid [[thread_position_in_grid]]")
    return (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + header
        + views
        + "\nkernel void ssd("
        + ",\n".join(args)
        + ") {\n"
        + bindings
        + body
        + "\n}"
    )


@lru_cache(maxsize=256)
def _compiled_torch_kernel(static_key, backward, step=False):
    return torch.mps.compile_shader(
        standalone_source(dict(static_key), backward, dynamic_shapes=True, step=step)
    )


def _torch_kernel(key, backward, step=False):
    return _compiled_torch_kernel(static_config_key(key), backward, step)


@lru_cache(maxsize=16)
def _cached_dummy_fp32(device):
    return torch.zeros(1, device=device, dtype=torch.float32)


@lru_cache(maxsize=16)
def _cached_dummy_seq(device):
    return torch.zeros(1, device=device, dtype=torch.int32)


@lru_cache(maxsize=64)
def _cached_limits(device, low, high):
    lo = 0.0 if low == 0.0 else float(low)
    hi = 0.0 if high == 0.0 else float(high)
    return torch.tensor((lo, hi), device=device, dtype=torch.float32)


def _torch_inputs(x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit):
    bs, _, h, p, _, n = validate(x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit)
    if x.device.type != "mps":
        raise ValueError("Metal host requires MPS tensors")
    for name, value in {"x": x, "dt": dt, "B": B, "C": C, "z": z}.items():
        if value is not None and value.dtype not in TYPE_CODES:
            raise NotImplementedError(f"Metal {name} requires FP32, FP16 or BF16")
    for name, value in {
        "A": A,
        "D": D,
        "dt_bias": dt_bias,
        "initial_states": initial_states,
    }.items():
        if value is not None and value.dtype != torch.float32:
            raise NotImplementedError(f"Metal {name} currently requires FP32")
    if seq_idx is not None and seq_idx.dtype != torch.int32:
        raise ValueError("Metal seq_idx must be int32; IDs are never narrowed implicitly")
    low, high = float(dt_limit[0]), float(dt_limit[1])
    limits = (
        _cached_limits(x.device, low, high)
        if not (math.isnan(low) or math.isnan(high))
        else torch.tensor((low, high), device=x.device, dtype=torch.float32)
    )
    dummy = _cached_dummy_fp32(x.device)
    state = (
        torch.zeros((bs, h, p, n), device=x.device, dtype=torch.float32)
        if initial_states is None
        else initial_states.contiguous()
    )
    seq = _cached_dummy_seq(x.device) if seq_idx is None else seq_idx.contiguous()
    return [
        x.contiguous(),
        dt.contiguous(),
        A.contiguous(),
        B.contiguous(),
        C.contiguous(),
        D.contiguous() if D is not None else dummy,
        z.contiguous() if z is not None else dummy,
        dt_bias.contiguous() if dt_bias is not None else dummy,
        state,
        seq,
        limits,
    ]


class _TorchSSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, config, reduction, algorithm, *args):
        cfg = dict(config)
        bs, t, h, p, n, k = (cfg[v] for v in ("BS", "T", "H", "P", "N", "K"))
        if algorithm == "matrix":
            from .matrix import forward

            outputs = forward(config, args, return_intermediates=bool(cfg["SAVE_PRE_GATE"]))
        else:
            outputs = [
                torch.empty((bs, t, h, p), device="mps", dtype=args[0].dtype),
                torch.empty((bs, h, p, n), device="mps", dtype=torch.float32),
                torch.empty((bs, k, h, p, n), device="mps", dtype=torch.float32),
            ]
            _torch_kernel(config, False).ssd(
                *args, *outputs, bs, t, k, threads=(32, p, bs * h), group_size=(32, 1, 1)
            )
        ctx.save_for_backward(
            *args,
            outputs[2],
            *(outputs[3:7] if (algorithm == "matrix" and cfg["SAVE_PRE_GATE"]) else ([outputs[3]] if cfg["SAVE_PRE_GATE"] else [])),
        )
        ctx.config = config
        ctx.reduction = reduction
        ctx.algorithm = algorithm
        ctx.set_materialize_grads(False)
        return outputs[0], outputs[1]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, ds):
        cfg = dict(ctx.config)
        args = list(ctx.saved_tensors)
        bs, t, h, p, n, k = (cfg[v] for v in ("BS", "T", "H", "P", "N", "K"))
        if dy is None:
            dy = torch.zeros((bs, t, h, p), device="mps", dtype=args[0].dtype)
        if ds is None:
            ds = torch.zeros((bs, h, p, n), device="mps", dtype=torch.float32)
        if ctx.reduction in MATRIX_REDUCTIONS:
            from .matrix import full_backward

            saved_fwd = tuple(args[13:16]) if len(args) >= 16 else None
            if ctx.reduction == "deterministic_parallel_time":
                grads = full_backward(
                    ctx.config, args[:12], args[12], dy, ds, parallel_time=True, saved_fwd=saved_fwd
                )
            elif ctx.reduction == "deterministic_parallel_native":
                grads = full_backward(
                    ctx.config, args[:12], args[12], dy, ds, native_time=True, saved_fwd=saved_fwd
                )
            elif ctx.reduction == "deterministic_row_prefix_time":
                grads = full_backward(
                    ctx.config,
                    args[:12],
                    args[12],
                    dy,
                    ds,
                    parallel_time=True,
                    row_prefix=True,
                    saved_fwd=saved_fwd,
                )
            elif ctx.reduction == "deterministic_row_prefix_native":
                grads = full_backward(
                    ctx.config,
                    args[:12],
                    args[12],
                    dy,
                    ds,
                    native_time=True,
                    row_prefix=True,
                    saved_fwd=saved_fwd,
                )
            else:
                grads = full_backward(ctx.config, args[:12], args[12], dy, ds, saved_fwd=saved_fwd)
            return (None, None, None, *grads, None, None)
        if ctx.reduction != "atomic":
            from .deterministic import backward

            return (
                None,
                None,
                None,
                *backward(
                    ctx.config,
                    args,
                    dy,
                    ds,
                    matrix_adjoint=ctx.algorithm == "matrix",
                    head_parallel=ctx.reduction != "deterministic_serial",
                    chunk_parallel=ctx.reduction
                    in {"deterministic_chunks", "deterministic_matrix_bc"},
                    matrix_bc=ctx.reduction == "deterministic_matrix_bc",
                ),
                None,
                None,
            )
        grads = [torch.zeros_like(v) for v in args[:9]]
        _torch_kernel(ctx.config, True).ssd(
            *args,
            dy.contiguous(),
            ds.contiguous(),
            *grads,
            bs,
            t,
            k,
            threads=(32, p, bs * h),
            group_size=(32, 1, 1),
        )
        return (None, None, None, *grads, None, None)


def ssd_forward(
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
    checkpoint_stride=32,
    reduction="atomic",
    algorithm="recurrent",
):
    if reduction not in ALL_REDUCTIONS:
        raise ValueError("unknown backward reduction strategy")
    if algorithm not in {"recurrent", "matrix"}:
        raise ValueError("algorithm must be 'recurrent' or 'matrix'")
    if (
        reduction in {"deterministic_chunks", "deterministic_matrix_bc", *MATRIX_REDUCTIONS}
        and algorithm != "matrix"
    ):
        raise ValueError(f"{reduction} requires matrix forward/reverse checkpoints")
    if torch.are_deterministic_algorithms_enabled() and reduction == "atomic":
        raise NotImplementedError("atomic Metal backward is not deterministic")
    args = _torch_inputs(x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit)
    needs_grad = torch.is_grad_enabled() and any(v.requires_grad for v in args[:9])
    mixed = any(args[i].dtype != torch.float32 for i in (0, 1, 3, 4, 6))
    if mixed and needs_grad and reduction not in MATRIX_REDUCTIONS:
        raise NotImplementedError(
            "mixed-precision backward requires reduction='deterministic_matrix' "
            "or an explicit deterministic_parallel_time/deterministic_parallel_native "
            "or deterministic_row_prefix_time/deterministic_row_prefix_native variant"
        )
    cfg = configuration(
        x.shape,
        B.shape,
        checkpoint_stride,
        dt_softplus,
        0 if D is None else D.ndim,
        z is not None,
        dt_bias is not None,
        seq_idx is not None,
    )
    cfg["SAVE_PRE_GATE"] = int(reduction in MATRIX_REDUCTIONS)
    for role, index in {"X": 0, "DT": 1, "B": 3, "C": 4, "Z": 6}.items():
        cfg["TYPE_" + role] = TYPE_CODES[args[index].dtype]
    if algorithm == "recurrent" and cfg["T"] == 1 and not needs_grad:
        bs, h, p, n, k = cfg["BS"], cfg["H"], cfg["P"], cfg["N"], cfg["K"]
        y = torch.empty((bs, 1, h, p), device="mps", dtype=args[0].dtype)
        final = torch.empty((bs, h, p, n), device="mps", dtype=torch.float32)
        p_grid = ((p + 3) // 4) * 4
        _torch_kernel(tuple(cfg.items()), False, step=True).ssd(
            *args, y, final, bs, 1, k, threads=(32, p_grid, bs * h), group_size=(32, 4, 1)
        )
        return y, final
    return _TorchSSD.apply(tuple(cfg.items()), reduction, algorithm, *args)


def mamba_chunk_scan_combined(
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
    reduction="deterministic_row_prefix_native",
):
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 8 or chunk_size % 8:
        raise ValueError("matrix chunk_size must be positive and divisible by 8")
    if chunk_size > 8192:
        raise NotImplementedError("Metal matrix chunk_size supports up to 8192")
    if state_dtype is not None and state_dtype not in TYPE_CODES:
        raise NotImplementedError("Metal state_dtype requires FP32, FP16 or BF16")
    for name, val in {
        "A": A,
        "D": D,
        "dt_bias": dt_bias,
        "initial_states": initial_states,
    }.items():
        if val is not None:
            if not val.is_floating_point():
                raise ValueError("SSD data tensors must be floating point")
            if val.dtype not in TYPE_CODES:
                raise NotImplementedError(f"Metal {name} requires FP32, FP16 or BF16")
    A_f32 = A if A.dtype == torch.float32 else A.to(torch.float32)
    D_f32 = None if D is None else (D if D.dtype == torch.float32 else D.to(torch.float32))
    bias_f32 = (
        None
        if dt_bias is None
        else (dt_bias if dt_bias.dtype == torch.float32 else dt_bias.to(torch.float32))
    )
    s0_f32 = (
        None
        if initial_states is None
        else (
            initial_states
            if initial_states.dtype == torch.float32
            else initial_states.to(torch.float32)
        )
    )
    if not return_varlen_states:
        y, final_state = ssd_forward(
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
            checkpoint_stride=chunk_size,
            reduction=reduction,
            algorithm="matrix",
        )
        if state_dtype is not None:
            final_state = final_state.to(state_dtype)
        return (y, final_state) if return_final_states else y

    if cu_seqlens is None:
        raise ValueError("cu_seqlens must be provided if return_varlen_states is True")
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("passing cu_seqlens with return_varlen_states requires batch dimension 1")
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.shape[0] < 1
        or cu_seqlens.dtype not in {torch.int32, torch.int64}
    ):
        raise ValueError("cu_seqlens must be a nonempty 1D int32 or int64 tensor")
    if cu_seqlens.device != x.device:
        raise ValueError("all tensors must be on the same device")
    args = _torch_inputs(x, dt, A_f32, B, C, D_f32, z, bias_f32, s0_f32, seq_idx, dt_limit)
    if torch.is_grad_enabled() and any(v.requires_grad for v in args[:9]):
        raise NotImplementedError("return_varlen_states is not supported in autograd backward")
    if (
        int(cu_seqlens[0].item()) != 0
        or int(cu_seqlens[-1].item()) != x.shape[1]
        or (cu_seqlens.shape[0] > 1 and bool((cu_seqlens[1:] < cu_seqlens[:-1]).any()))
    ):
        raise ValueError("cu_seqlens must be nondecreasing from 0 to seqlen")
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
    for role, index in {"X": 0, "DT": 1, "B": 3, "C": 4, "Z": 6}.items():
        cfg["TYPE_" + role] = TYPE_CODES[args[index].dtype]
    from .matrix import compute_varlen_states
    from .matrix import forward as matrix_forward

    cfg_tuple = tuple(cfg.items())
    y, final_state, checkpoints, _pre_gate, delta, prefix, _cb = matrix_forward(
        cfg_tuple, args, return_intermediates=True
    )
    out_state_dtype = state_dtype if state_dtype is not None else torch.float32
    varlen_states = compute_varlen_states(
        cfg_tuple, args, checkpoints, delta, prefix, cu_seqlens, out_dtype=out_state_dtype
    )
    if state_dtype is not None:
        final_state = final_state.to(state_dtype)
    return (y, final_state, varlen_states) if return_final_states else (y, varlen_states)


def ssm_step(x, dt, A, B, C, **kwargs):
    if x.shape[1] != 1:
        raise ValueError("ssm_step requires exactly one time step")
    return ssd_forward(x, dt, A, B, C, **kwargs)


_STATE_UPDATE_INPUTS = ("X", "Dt", "A", "B", "C", "D", "Z", "Bias", "BatchIdx", "Limits")
_STATE_UPDATE_OUTPUTS = ("State", "Y")


@lru_cache(maxsize=128)
def _compiled_state_update_kernel(static_key):
    cfg = dict(static_key)
    header, body = kernel_source(cfg, kernel_name="selective_state_update")
    views, args, bindings = buffer_arguments(cfg, _STATE_UPDATE_INPUTS, _STATE_UPDATE_OUTPUTS)
    state_code = cfg.get("TYPE_STATE", 0)
    if state_code:
        kind = METAL_TYPES[state_code]
        state_alias = f"SSDRead<{kind}> StateIn{{State_data}};\nauto StateOut = State;\n"
    else:
        state_alias = "device const float* StateIn = State;\ndevice float* StateOut = State;\n"
    base_idx = len(_STATE_UPDATE_INPUTS) + len(_STATE_UPDATE_OUTPUTS)
    args.append(f"constant uint& BS [[buffer({base_idx})]]")
    args.append(f"constant uint& CACHE_BS [[buffer({base_idx + 1})]]")
    args.append("uint3 thread_position_in_grid [[thread_position_in_grid]]")
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + header
        + views
        + "\nkernel void ssd("
        + ",\n".join(args)
        + ") {\n"
        + bindings
        + "\n"
        + state_alias
        + body
        + "\n}"
    )
    return torch.mps.compile_shader(source)


def normalize_state_update_shapes(
    state_shape, x_shape, dt_shape, a_shape, b_shape, c_shape, d_shape, z_shape, bias_shape, batch_idx_shape
):
    if len(state_shape) == 4:
        has_heads = True
        cache_bs, h, p, n = state_shape
    elif len(state_shape) == 3:
        has_heads = False
        cache_bs, p, n = state_shape
        h = 1
    else:
        raise ValueError("state must have shape [batch, heads, channels, d_state] or [batch, channels, d_state]")
    if min(cache_bs, h, p, n) < 1:
        raise ValueError("state dimensions must be positive")

    if has_heads:
        if len(x_shape) == 3 and x_shape[1:] == (h, p):
            bs, has_time_dim = x_shape[0], False
        elif len(x_shape) == 4 and x_shape[1:] == (1, h, p):
            bs, has_time_dim = x_shape[0], True
        else:
            raise ValueError(f"x must have shape [batch, {h}, {p}] or [batch, 1, {h}, {p}]")
    else:
        if len(x_shape) == 2 and x_shape[1] == p:
            bs, has_time_dim = x_shape[0], False
        elif len(x_shape) == 3 and x_shape[1:] == (1, p):
            bs, has_time_dim = x_shape[0], True
        else:
            raise ValueError(f"x must have shape [batch, {p}] or [batch, 1, {p}]")
    if bs < 1:
        raise ValueError("x batch dimension must be positive")

    if z_shape is not None and z_shape != x_shape:
        raise ValueError("z must match x shape")

    if has_heads:
        if dt_shape in {(bs, h), (bs, 1, h)}:
            dt_mode = 1
        elif dt_shape in {(bs, h, p), (bs, 1, h, p)}:
            dt_mode = 2
        else:
            raise ValueError(f"dt must have shape [batch, {h}] or [batch, {h}, {p}]")
    else:
        if dt_shape in {(bs, p), (bs, 1, p)}:
            dt_mode = 2
        elif dt_shape in {(bs, 1), (bs,)}:
            dt_mode = 1
        else:
            raise ValueError(f"dt must have shape [batch, {p}]")

    if has_heads:
        if a_shape == (h,):
            a_mode = 1
        elif a_shape == (h, p, n):
            a_mode = 3
        else:
            raise ValueError(f"A must have shape [{h}] or [{h}, {p}, {n}]")
    else:
        if a_shape == (p, n):
            a_mode = 3
        elif a_shape == (1,):
            a_mode = 1
        else:
            raise ValueError(f"A must have shape [{p}, {n}]")

    if b_shape != c_shape:
        raise ValueError("B and C must have matching shapes")
    if len(b_shape) == 2 and b_shape == (bs, n):
        g = 1
    elif len(b_shape) == 3 and b_shape[0] == bs and b_shape[2] == n:
        g = b_shape[1]
    elif len(b_shape) == 4 and b_shape[:2] == (bs, 1) and b_shape[3] == n:
        g = b_shape[2]
    else:
        raise ValueError("B and C must have shape [batch, groups, d_state] or [batch, d_state]")
    if g < 1 or h % g:
        raise ValueError("heads must be divisible by B/C group count")

    if d_shape is None:
        d_mode = 0
    elif has_heads and d_shape == (h,):
        d_mode = 1
    elif (has_heads and d_shape == (h, p)) or (not has_heads and d_shape == (p,)):
        d_mode = 2
    elif not has_heads and d_shape == (1,):
        d_mode = 1
    else:
        raise ValueError("D must have shape [heads] or [heads, channels]")

    if bias_shape is None:
        bias_mode = 0
    elif has_heads and bias_shape == (h,):
        bias_mode = 1
    elif (has_heads and bias_shape == (h, p)) or (not has_heads and bias_shape == (p,)):
        bias_mode = 2
    elif not has_heads and bias_shape == (1,):
        bias_mode = 1
    else:
        raise ValueError("dt_bias must have shape [heads] or [heads, channels]")

    if batch_idx_shape is None:
        if cache_bs != bs:
            raise ValueError("state batch size must match x when state_batch_indices is None")
    elif batch_idx_shape != (bs,):
        raise ValueError("state_batch_indices must have shape [batch]")

    return {
        "has_heads": has_heads,
        "has_time_dim": has_time_dim,
        "cache_bs": cache_bs,
        "bs": bs,
        "h": h,
        "p": p,
        "g": g,
        "n": n,
        "dt_mode": dt_mode,
        "a_mode": a_mode,
        "d_mode": d_mode,
        "bias_mode": bias_mode,
    }


def selective_state_update(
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
    if state.device.type != "mps":
        raise ValueError("selective_state_update requires MPS tensors")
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
        if val is not None:
            if val.device != state.device:
                raise ValueError(f"{name} must be on the same device as state")
            if val.dtype not in TYPE_CODES:
                raise NotImplementedError(f"Metal {name} requires FP32, FP16 or BF16")
    if state_batch_indices is not None:
        if state_batch_indices.device != state.device:
            raise ValueError("state_batch_indices must be on the same device as state")
        if state_batch_indices.dtype not in {torch.int32, torch.int64}:
            raise ValueError("state_batch_indices must use int32 or int64 integer indices")
    if torch.is_grad_enabled() and state.requires_grad:
        raise RuntimeError(
            "selective_state_update mutates state in-place and does not support autograd; use ssm_step"
        )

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
    dummy = _cached_dummy_fp32(state.device)
    low, high = float(dt_limit[0]), float(dt_limit[1])
    limits = (
        _cached_limits(state.device, low, high)
        if not (math.isnan(low) or math.isnan(high))
        else torch.tensor((low, high), device=state.device, dtype=torch.float32)
    )
    if state_batch_indices is None:
        batch_idx = _cached_dummy_seq(state.device)
    elif state_batch_indices.dtype == torch.int32:
        batch_idx = state_batch_indices.contiguous()
    else:
        batch_idx = state_batch_indices.to(torch.int32).contiguous()

    d_buf = D.contiguous() if D is not None else dummy
    z_buf = z.contiguous() if z is not None else dummy
    bias_buf = dt_bias.contiguous() if dt_bias is not None else dummy
    state_contiguous = state.is_contiguous()
    state_buf = state if state_contiguous else state.contiguous()
    y_out = torch.empty_like(x, memory_format=torch.contiguous_format)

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
        ("HAS_BATCH_IDX", int(state_batch_indices is not None)),
        ("TYPE_STATE", TYPE_CODES[state_buf.dtype]),
        ("TYPE_X", TYPE_CODES[x.dtype]),
        ("TYPE_DT", TYPE_CODES[dt.dtype]),
        ("TYPE_A", TYPE_CODES[A.dtype]),
        ("TYPE_B", TYPE_CODES[B.dtype]),
        ("TYPE_C", TYPE_CODES[C.dtype]),
        ("TYPE_D", TYPE_CODES[d_buf.dtype]),
        ("TYPE_Z", TYPE_CODES[z_buf.dtype]),
        ("TYPE_BIAS", TYPE_CODES[bias_buf.dtype]),
    )
    p_grid = ((p + 3) // 4) * 4
    _compiled_state_update_kernel(static_cfg).ssd(
        x.contiguous(),
        dt.contiguous(),
        A.contiguous(),
        B.contiguous(),
        C.contiguous(),
        d_buf,
        z_buf,
        bias_buf,
        batch_idx,
        limits,
        state_buf,
        y_out,
        bs,
        cache_bs,
        threads=(32, p_grid, bs * h),
        group_size=(32, 4, 1),
    )
    if not state_contiguous:
        state.copy_(state_buf)
    return y_out


@lru_cache(maxsize=128)
def _mlx_kernel(key, backward):
    import mlx.core as mx

    header, body = kernel_source(dict(key), backward)
    return mx.fast.metal_kernel(
        name="ssd_backward" if backward else "ssd_forward",
        input_names=BWD_INPUTS if backward else INPUTS,
        output_names=GRADS if backward else OUTPUTS,
        source=body,
        header=header,
        atomic_outputs=backward,
        compile_options={"math_mode": "safe"},
    )


def mlx_ssd_raw(arrays, config, backward=False):
    import mlx.core as mx

    validate_raw_arrays(arrays, config, mx.float32, mx.int32, backward)

    bs, t, h, p, n, k = (config[v] for v in ("BS", "T", "H", "P", "N", "K"))
    if backward:
        shapes = [a.shape for a in arrays[:9]]
    else:
        shapes = [(bs, t, h, p), (bs, h, p, n), (bs, k, h, p, n)]
    return _mlx_kernel(tuple(config.items()), backward)(
        inputs=arrays,
        grid=(32, p, bs * h),
        threadgroup=(32, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
        init_value=0,
    )


def validate_raw_arrays(arrays, cfg, float_dtype, int_dtype, backward=False):
    if any(cfg.get("TYPE_" + role, 0) for role in ("X", "DT", "B", "C", "Z")):
        raise NotImplementedError(
            "raw native/MLX hosts require FP32 buffers; use the typed MPS host"
        )
    bs, t, h, p, g, n, k = (cfg[v] for v in ("BS", "T", "H", "P", "G", "N", "K"))
    xshape, state = (bs, t, h, p), (bs, h, p, n)
    shapes = [
        xshape,
        (bs, t, h),
        (h,),
        (bs, t, g, n),
        (bs, t, g, n),
        (h, p) if cfg["D_MODE"] == 2 else (h,) if cfg["D_MODE"] else (1,),
        xshape if cfg["HAS_Z"] else (1,),
        (h,) if cfg["HAS_BIAS"] else (1,),
        state,
        (bs, t) if cfg["HAS_SEQ"] else (1,),
        (2,),
    ]
    if backward:
        shapes += [(bs, k, h, p, n), xshape, state]
    if len(arrays) != len(shapes):
        raise ValueError(f"raw Metal call requires exactly {len(shapes)} buffers")
    for i, (array, shape) in enumerate(zip(arrays, shapes)):
        if tuple(array.shape) != shape:
            raise ValueError(f"raw Metal buffer {i} must have shape {shape}")
        dtype = int_dtype if i == 9 else float_dtype
        if array.dtype != dtype:
            raise ValueError(f"raw Metal buffer {i} must have dtype {dtype}")
    if cfg["HAS_SEQ"] and bool((arrays[9][:, 1:] < arrays[9][:, :-1]).any()):
        raise ValueError("packed seq_idx must be nondecreasing; reused IDs are unsupported")

