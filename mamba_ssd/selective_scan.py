import math
from functools import lru_cache

import torch

from .dtypes import METAL_TYPES, TYPE_CODES, VIEWS
from .metal import _cached_dummy_fp32, _cached_dummy_seq, _cached_limits, kernel_source
from .mlx_ops import _MLX_WRITE_VIEWS, _mlx_type_codes

_SCAN_ROLES = {
    "U": "U",
    "Delta": "DELTA",
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "Z": "Z",
    "Bias": "BIAS",
    "InitState": "INIT",
    "Out": "U",
    "DOut": "U",
    "DU": "U",
    "DDelta": "DELTA",
    "DZ": "Z",
    "DS0": "INIT",
    "DA": "A",
    "DB": "B",
    "DC": "C",
    "DD": "D",
    "DBias": "BIAS",
}
_SCAN_INT_BUFFERS = {"Seq"}
_SCAN_FWD_INPUTS = (
    "U",
    "Delta",
    "A",
    "B",
    "C",
    "D",
    "Z",
    "Bias",
    "InitState",
    "Seq",
    "Limits",
)
_SCAN_FWD_OUTPUTS = ("Out", "LastState", "ChunkStates")
_SCAN_BWD_INPUTS = (*_SCAN_FWD_INPUTS, "ChunkStates", "DOut", "DSLast")
_SCAN_BWD_OUTPUTS = (
    "DU",
    "DDelta",
    "DZ",
    "DS0",
    "DAPart",
    "DDPart",
    "DBiasPart",
    "DBOut",
    "DCOut",
)
_SCAN_RED_INPUTS = ("DAPart", "DDPart", "DBiasPart", "DBPart", "DCPart")
_SCAN_RED_OUTPUTS = ("DA", "DD", "DBias", "DB", "DC")
_SCAN_FWD_DYN = ("BS", "D_DIM", "L", "NC", "G_B", "G_C")
_SCAN_BWD_DYN = ("BS", "D_DIM", "L", "G_B", "G_C", "D_OFFSET", "D_COUNT", "BUCKET_SIZE")
_SCAN_RED_DYN = ("BS", "D_DIM", "L", "G_B", "G_C", "D_BUCKETS")

_KAHAN_HELPER = """
inline float ssd_exp(float x) {
    if (x < -87.3365447505531f) {
        float scaled = exp(x + 44.3614195558365f);
        return as_type<float>(uint(rint(scaled * 0x1p85f)));
    }
    return exp(x);
}
inline bool ssd_is_zero(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) == 0u;
}
inline bool ssd_is_tiny(float x) {
    uint ax = as_type<uint>(x) & 0x7fffffffu;
    return ax > 0u && ax < 0x20000000u;
}
inline bool ssd_is_small(float x) {
    uint ax = as_type<uint>(x) & 0x7fffffffu;
    return ax > 0u && ax < 0x2f800000u;
}
inline float ssd_scan_mul(float a, float b) {
    uint aa = as_type<uint>(a) & 0x7fffffffu, bb = as_type<uint>(b) & 0x7fffffffu;
    if ((aa > 0u && aa < 0x00800000u) || (bb > 0u && bb < 0x00800000u)) {
        return ssd_mul(a, b);
    }
    float p = a * b;
    if (ssd_is_zero(p) && aa > 0u && aa < 0x7f800000u && bb > 0u && bb < 0x7f800000u) {
        return ssd_scale_down_126((a * 0x1p63f) * (b * 0x1p63f));
    }
    return p;
}
inline void ssd_neumaier(thread float& total, thread float& error, float value) {
    if (ssd_is_zero(value)) return;
    if (ssd_is_subnormal(value) || ssd_is_subnormal(total)) {
        total = ssd_add(total, value);
        return;
    }
    float next = total + value;
    if (isfinite(next)) {
        if (ssd_is_zero(next)) {
            total = ssd_add(total, value);
            return;
        }
        float diff = abs(total) >= abs(value) ? (total - next) + value : (value - next) + total;
        error = ssd_add(error, diff);
    } else {
        error = 0.0f;
    }
    total = next;
}
inline float ssd_simd_sum(float val) {
    uint ax = as_type<uint>(val) & 0x7fffffffu;
    bool has_sub = simd_any(ax > 0u && ax < 0x0d000000u);
    if (!has_sub) return simd_sum(val);
    if (simd_any(ax >= 0x14000000u)) return simd_sum(val);
    return ssd_scale_down_126(simd_sum(ssd_scale_up_126(val)));
}
"""

_MAX_SCRATCH_FLOATS = 67_108_864


def _choose_bucket_and_step(bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c):
    if b_mode == 0 and c_mode == 0:
        return 1, d_dim
    per_chan = max(1, bs * n * seqlen)
    if d_dim * per_chan <= _MAX_SCRATCH_FLOATS:
        return 1, d_dim
    if b_mode == 1 and c_mode == 1:
        max_bucket = math.gcd(d_dim // g_b, d_dim // g_c)
    elif b_mode == 1:
        max_bucket = d_dim // g_b
    else:
        max_bucket = d_dim // g_c
    bucket_size = max_bucket
    for cand in range(1, max_bucket + 1):
        if max_bucket % cand == 0 and (d_dim // cand) * per_chan <= _MAX_SCRATCH_FLOATS:
            bucket_size = cand
            break
    num_total_buckets = d_dim // bucket_size
    if num_total_buckets * per_chan <= _MAX_SCRATCH_FLOATS:
        return bucket_size, d_dim
    buckets_per_step = max(1, min(num_total_buckets, _MAX_SCRATCH_FLOATS // per_chan))
    return bucket_size, buckets_per_step * bucket_size


def _scan_buffer_arguments(cfg, inputs, outputs):
    arguments, bindings = [], []
    for i, name in enumerate((*inputs, *outputs)):
        output = i >= len(inputs)
        code = cfg.get("TYPE_" + _SCAN_ROLES[name], 0) if name in _SCAN_ROLES else 0
        kind = "int" if name in _SCAN_INT_BUFFERS else METAL_TYPES[code]
        argument = name + "_data" if code else name
        arguments.append(f"device {'' if output else 'const '}{kind}* {argument} [[buffer({i})]]")
        if code:
            bindings.append(f"SSD{'Write' if output else 'Read'}<{kind}> {name}{{{argument}}};")
    return VIEWS if bindings else "", arguments, "\n".join(bindings)


@lru_cache(maxsize=256)
def _compiled_mps_scan_kernel(static_key, backward=False, reduce_stage=False):
    cfg = dict(static_key)
    if reduce_stage:
        kernel_name = "selective_scan_reduce"
        ins, outs, dyn = _SCAN_RED_INPUTS, _SCAN_RED_OUTPUTS, _SCAN_RED_DYN
    elif backward:
        kernel_name = "selective_scan_bwd"
        ins, outs, dyn = _SCAN_BWD_INPUTS, _SCAN_BWD_OUTPUTS, _SCAN_BWD_DYN
    else:
        kernel_name = "selective_scan_fwd"
        ins, outs, dyn = _SCAN_FWD_INPUTS, _SCAN_FWD_OUTPUTS, _SCAN_FWD_DYN
    header, body = kernel_source(cfg, kernel_name=kernel_name)
    header += _KAHAN_HELPER
    views, args, bindings = _scan_buffer_arguments(cfg, ins, outs)
    base_idx = len(ins) + len(outs)
    for offset, dim_name in enumerate(dyn):
        args.append(f"constant uint& {dim_name} [[buffer({base_idx + offset})]]")
    args.append("uint3 thread_position_in_grid [[thread_position_in_grid]]")
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + header
        + views
        + "\nkernel void scan("
        + ",\n".join(args)
        + ") {\n"
        + bindings
        + "\n"
        + body
        + "\n}"
    )
    return torch.mps.compile_shader(source)


def _normalize_bc_shape(shape, name, bs, d_dim, n, seqlen):
    if len(shape) == 2:
        if shape != (d_dim, n):
            raise ValueError(f"constant {name} must have shape [{d_dim}, {n}]")
        return 0, 1
    if len(shape) == 3:
        if shape != (bs, n, seqlen):
            raise ValueError(f"3D variable {name} must have shape [{bs}, {n}, {seqlen}]")
        return 1, 1
    if len(shape) == 4:
        b_s, g, n_s, l_s = shape
        if (b_s, n_s, l_s) != (bs, n, seqlen) or g < 1 or d_dim % g != 0:
            raise ValueError(
                f"4D variable {name} must have shape [{bs}, groups, {n}, {seqlen}] dividing dim={d_dim}"
            )
        return 1, g
    raise ValueError(f"{name} must be 2D [dim, dstate], 3D [batch, dstate, seqlen], or 4D [batch, groups, dstate, seqlen]")


def _validate_torch_scan(u, delta, A, B, C, D, z, delta_bias, initial_state, seq_idx, dt_limit):
    if len(dt_limit) != 2 or not (0 <= dt_limit[0] <= dt_limit[1]):
        raise ValueError("dt_limit must satisfy 0 <= minimum <= maximum")
    for name, val in {
        "u": u,
        "delta": delta,
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "z": z,
        "delta_bias": delta_bias,
        "initial_state": initial_state,
    }.items():
        if val is not None:
            if val.is_complex():
                raise NotImplementedError("complex selective_scan is not supported on Metal")
            if not val.is_floating_point():
                raise ValueError(f"{name} must be a floating-point tensor")
            if val.device != u.device:
                raise ValueError("all selective_scan tensors must be on the same device")
            if val.dtype not in TYPE_CODES:
                raise NotImplementedError(f"Metal selective_scan {name} requires FP32, FP16 or BF16")
    if u.device.type != "mps":
        raise ValueError("selective_scan_fn requires MPS tensors")
    if u.ndim != 3 or u.shape[0] < 1 or u.shape[1] < 1:
        raise ValueError("u must have shape [batch, dim, seqlen] with batch >= 1 and dim >= 1")
    bs, d_dim, seqlen = u.shape
    if delta.shape != (bs, d_dim, seqlen):
        raise ValueError("delta must match u shape [batch, dim, seqlen]")
    if A.ndim != 2 or A.shape[0] != d_dim or A.shape[1] < 1:
        raise ValueError("A must have shape [dim, dstate] with dstate >= 1")
    n = A.shape[1]
    if n > 512:
        raise NotImplementedError("Metal selective_scan supports dstate up to 512")
    b_mode, g_b = _normalize_bc_shape(tuple(B.shape), "B", bs, d_dim, n, seqlen)
    c_mode, g_c = _normalize_bc_shape(tuple(C.shape), "C", bs, d_dim, n, seqlen)
    if D is not None and tuple(D.shape) != (d_dim,):
        raise ValueError("D must have shape [dim]")
    if z is not None and tuple(z.shape) != (bs, d_dim, seqlen):
        raise ValueError("z must match u shape [batch, dim, seqlen]")
    if delta_bias is not None and tuple(delta_bias.shape) != (d_dim,):
        raise ValueError("delta_bias must have shape [dim]")
    if initial_state is not None and tuple(initial_state.shape) != (bs, d_dim, n):
        raise ValueError("initial_state must have shape [batch, dim, dstate]")
    if seq_idx is not None:
        if seq_idx.device != u.device:
            raise ValueError("all selective_scan tensors must be on the same device")
        if seq_idx.dtype != torch.int32:
            raise ValueError("Metal seq_idx must be int32")
        if tuple(seq_idx.shape) != (bs, seqlen):
            raise ValueError("seq_idx must have shape [batch, seqlen]")
        if seqlen > 1 and bool((seq_idx[:, 1:] < seq_idx[:, :-1]).any()):
            raise ValueError("packed seq_idx must be nondecreasing")
    return bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c


def _reduce_grouped_channel_slice_torch(acc, part, d_start, d_end, d_dim, groups):
    ratio = d_dim // groups
    if d_start == 0 and d_end == d_dim:
        bs, _, n, seqlen = part.shape
        acc.add_(part.view(bs, groups, ratio, n, seqlen).sum(dim=2))
        return
    g_first = d_start // ratio
    g_last = (d_end - 1) // ratio
    for g in range(g_first, g_last + 1):
        lo = max(d_start, g * ratio) - d_start
        hi = min(d_end, (g + 1) * ratio) - d_start
        acc[:, g].add_(part[:, lo:hi].sum(dim=1))


class _TorchSelectiveScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        meta,
        softplus,
        return_last_state,
        dt_limit,
        u,
        delta,
        A,
        B,
        C,
        D,
        z,
        delta_bias,
        initial_state,
        seq_idx,
    ):
        bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c = meta
        device = u.device
        low, high = float(dt_limit[0]), float(dt_limit[1])
        limits = (
            _cached_limits(device, low, high)
            if not (math.isnan(low) or math.isnan(high))
            else torch.tensor((low, high), device=device, dtype=torch.float32)
        )
        if seqlen == 0:
            out = torch.empty((bs, d_dim, 0), device=device, dtype=u.dtype)
            last_state = (
                initial_state.to(torch.float32).contiguous().clone()
                if initial_state is not None
                else torch.zeros((bs, d_dim, n), device=device, dtype=torch.float32)
            )
            ctx.meta = meta
            ctx.softplus = softplus
            ctx.return_last_state = return_last_state
            ctx.has_flags = (
                D is not None,
                z is not None,
                delta_bias is not None,
                initial_state is not None,
                seq_idx is not None,
            )
            ctx.orig_shapes = (tuple(B.shape), tuple(C.shape))
            ctx.save_for_backward(
                u,
                delta,
                A,
                B,
                C,
                D if D is not None else _cached_dummy_fp32(device),
                z if z is not None else _cached_dummy_fp32(device),
                delta_bias if delta_bias is not None else _cached_dummy_fp32(device),
                initial_state if initial_state is not None else _cached_dummy_fp32(device),
                seq_idx if seq_idx is not None else _cached_dummy_seq(device),
                limits,
                _cached_dummy_fp32(device),
            )
            return (out, last_state) if return_last_state else out

        nc = (seqlen + 127) // 128
        dummy = _cached_dummy_fp32(device)
        dummy_seq = _cached_dummy_seq(device)
        u_c = u.contiguous()
        delta_c = delta.contiguous()
        a_c = A.contiguous()
        b_c = B.contiguous()
        c_c = C.contiguous()
        d_c = D.contiguous() if D is not None else dummy
        z_c = z.contiguous() if z is not None else dummy
        bias_c = delta_bias.contiguous() if delta_bias is not None else dummy
        init_c = initial_state.contiguous() if initial_state is not None else dummy
        seq_c = seq_idx.contiguous() if seq_idx is not None else dummy_seq

        needs_grad = any(ctx.needs_input_grad)
        out = torch.empty((bs, d_dim, seqlen), device=device, dtype=u.dtype)
        last_state = torch.empty((bs, d_dim, n), device=device, dtype=torch.float32)
        chunk_states = (
            torch.empty((bs, d_dim, nc, n), device=device, dtype=torch.float32)
            if needs_grad
            else dummy
        )
        static_cfg = (
            ("N", n),
            ("B_MODE", b_mode),
            ("C_MODE", c_mode),
            ("HAS_D", int(D is not None)),
            ("HAS_Z", int(z is not None)),
            ("HAS_BIAS", int(delta_bias is not None)),
            ("HAS_INIT", int(initial_state is not None)),
            ("HAS_SEQ", int(seq_idx is not None)),
            ("SOFTPLUS", int(softplus)),
            ("SAVE_CHUNKS", int(needs_grad)),
            ("TYPE_U", TYPE_CODES[u_c.dtype]),
            ("TYPE_DELTA", TYPE_CODES[delta_c.dtype]),
            ("TYPE_A", TYPE_CODES[a_c.dtype]),
            ("TYPE_B", TYPE_CODES[b_c.dtype]),
            ("TYPE_C", TYPE_CODES[c_c.dtype]),
            ("TYPE_D", TYPE_CODES[d_c.dtype]),
            ("TYPE_Z", TYPE_CODES[z_c.dtype]),
            ("TYPE_BIAS", TYPE_CODES[bias_c.dtype]),
            ("TYPE_INIT", TYPE_CODES[init_c.dtype]),
        )
        _compiled_mps_scan_kernel(static_cfg, backward=False).scan(
            u_c,
            delta_c,
            a_c,
            b_c,
            c_c,
            d_c,
            z_c,
            bias_c,
            init_c,
            seq_c,
            limits,
            out,
            last_state,
            chunk_states,
            bs,
            d_dim,
            seqlen,
            nc,
            g_b,
            g_c,
            threads=(128, 1, bs * d_dim),
            group_size=(128, 1, 1),
        )
        ctx.meta = meta
        ctx.softplus = softplus
        ctx.return_last_state = return_last_state
        ctx.has_flags = (
            D is not None,
            z is not None,
            delta_bias is not None,
            initial_state is not None,
            seq_idx is not None,
        )
        ctx.orig_shapes = (tuple(B.shape), tuple(C.shape))
        ctx.save_for_backward(
            u_c, delta_c, a_c, b_c, c_c, d_c, z_c, bias_c, init_c, seq_c, limits, chunk_states
        )
        ctx.set_materialize_grads(False)
        return (out, last_state) if return_last_state else out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_outputs):
        bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c = ctx.meta
        has_d, has_z, has_bias, has_init, has_seq = ctx.has_flags
        b_orig_shape, c_orig_shape = ctx.orig_shapes
        (
            u_c,
            delta_c,
            a_c,
            b_c,
            c_c,
            d_c,
            z_c,
            bias_c,
            init_c,
            seq_c,
            limits,
            chunk_states,
        ) = ctx.saved_tensors
        device = u_c.device
        dout = grad_outputs[0]
        dslast = grad_outputs[1] if (ctx.return_last_state and len(grad_outputs) > 1) else None

        if seqlen == 0:
            du = torch.zeros_like(u_c)
            ddelta = torch.zeros_like(delta_c)
            da = torch.zeros_like(a_c)
            db = torch.zeros(b_orig_shape, device=device, dtype=b_c.dtype)
            dc = torch.zeros(c_orig_shape, device=device, dtype=c_c.dtype)
            dd = torch.zeros_like(d_c) if has_d else None
            dz = torch.zeros_like(z_c) if has_z else None
            dbias = torch.zeros_like(bias_c) if has_bias else None
            if has_init:
                ds0 = (
                    dslast.to(init_c.dtype).contiguous()
                    if dslast is not None
                    else torch.zeros_like(init_c)
                )
            else:
                ds0 = None
            return None, None, None, None, du, ddelta, da, db, dc, dd, dz, dbias, ds0, None

        dout_c = (
            dout.to(u_c.dtype).contiguous()
            if dout is not None
            else torch.zeros_like(u_c)
        )
        dslast_c = (
            dslast.to(torch.float32).contiguous()
            if dslast is not None
            else torch.zeros((bs, d_dim, n), device=device, dtype=torch.float32)
        )

        static_cfg = (
            ("N", n),
            ("B_MODE", b_mode),
            ("C_MODE", c_mode),
            ("HAS_D", int(has_d)),
            ("HAS_Z", int(has_z)),
            ("HAS_BIAS", int(has_bias)),
            ("HAS_INIT", int(has_init)),
            ("HAS_SEQ", int(has_seq)),
            ("SOFTPLUS", int(ctx.softplus)),
            ("TYPE_U", TYPE_CODES[u_c.dtype]),
            ("TYPE_DELTA", TYPE_CODES[delta_c.dtype]),
            ("TYPE_A", TYPE_CODES[a_c.dtype]),
            ("TYPE_B", TYPE_CODES[b_c.dtype]),
            ("TYPE_C", TYPE_CODES[c_c.dtype]),
            ("TYPE_D", TYPE_CODES[d_c.dtype]),
            ("TYPE_Z", TYPE_CODES[z_c.dtype]),
            ("TYPE_BIAS", TYPE_CODES[bias_c.dtype]),
            ("TYPE_INIT", TYPE_CODES[init_c.dtype]),
        )
        kernel = _compiled_mps_scan_kernel(static_cfg, backward=True)

        bucket_size, d_step = _choose_bucket_and_step(
            bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c
        )
        d_buckets = d_dim // bucket_size

        du = torch.empty_like(u_c)
        ddelta = torch.empty_like(delta_c)
        dz = torch.empty_like(z_c) if has_z else torch.empty(1, device=device, dtype=z_c.dtype)
        ds0 = torch.empty_like(init_c) if has_init else torch.empty(1, device=device, dtype=init_c.dtype)
        da_part = torch.empty((bs, d_dim, n), device=device, dtype=torch.float32)
        dd_part = (
            torch.empty((bs, d_dim), device=device, dtype=torch.float32)
            if has_d
            else torch.empty(1, device=device, dtype=torch.float32)
        )
        dbias_part = (
            torch.empty((bs, d_dim), device=device, dtype=torch.float32)
            if has_bias
            else torch.empty(1, device=device, dtype=torch.float32)
        )

        if d_step == d_dim:
            db_part = (
                torch.empty((bs, d_dim, n), device=device, dtype=torch.float32)
                if b_mode == 0
                else torch.empty((bs, d_buckets, n, seqlen), device=device, dtype=torch.float32)
            )
            dc_part = (
                torch.empty((bs, d_dim, n), device=device, dtype=torch.float32)
                if c_mode == 0
                else torch.empty((bs, d_buckets, n, seqlen), device=device, dtype=torch.float32)
            )
            kernel.scan(
                u_c,
                delta_c,
                a_c,
                b_c,
                c_c,
                d_c,
                z_c,
                bias_c,
                init_c,
                seq_c,
                limits,
                chunk_states,
                dout_c,
                dslast_c,
                du,
                ddelta,
                dz,
                ds0,
                da_part,
                dd_part,
                dbias_part,
                db_part,
                dc_part,
                bs,
                d_dim,
                seqlen,
                g_b,
                g_c,
                0,
                d_dim,
                bucket_size,
                threads=(128, 1, bs * d_buckets),
                group_size=(128, 1, 1),
            )
        else:
            db_part = (
                torch.empty((bs, d_dim, n), device=device, dtype=torch.float32)
                if b_mode == 0
                else torch.zeros((bs, g_b, n, seqlen), device=device, dtype=torch.float32)
            )
            dc_part = (
                torch.empty((bs, d_dim, n), device=device, dtype=torch.float32)
                if c_mode == 0
                else torch.zeros((bs, g_c, n, seqlen), device=device, dtype=torch.float32)
            )
            for d_start in range(0, d_dim, d_step):
                d_end = min(d_start + d_step, d_dim)
                d_cnt = d_end - d_start
                sub_buckets = d_cnt // bucket_size
                du_sub = torch.empty((bs, d_cnt, seqlen), device=device, dtype=u_c.dtype)
                ddt_sub = torch.empty((bs, d_cnt, seqlen), device=device, dtype=delta_c.dtype)
                dz_sub = (
                    torch.empty((bs, d_cnt, seqlen), device=device, dtype=z_c.dtype)
                    if has_z
                    else dz
                )
                ds0_sub = (
                    torch.empty((bs, d_cnt, n), device=device, dtype=init_c.dtype)
                    if has_init
                    else ds0
                )
                da_sub = torch.empty((bs, d_cnt, n), device=device, dtype=torch.float32)
                dd_sub = (
                    torch.empty((bs, d_cnt), device=device, dtype=torch.float32)
                    if has_d
                    else dd_part
                )
                dbias_sub = (
                    torch.empty((bs, d_cnt), device=device, dtype=torch.float32)
                    if has_bias
                    else dbias_part
                )
                db_sub = (
                    torch.empty((bs, d_cnt, n), device=device, dtype=torch.float32)
                    if b_mode == 0
                    else torch.empty(
                        (bs, sub_buckets, n, seqlen), device=device, dtype=torch.float32
                    )
                )
                dc_sub = (
                    torch.empty((bs, d_cnt, n), device=device, dtype=torch.float32)
                    if c_mode == 0
                    else torch.empty(
                        (bs, sub_buckets, n, seqlen), device=device, dtype=torch.float32
                    )
                )
                kernel.scan(
                    u_c,
                    delta_c,
                    a_c,
                    b_c,
                    c_c,
                    d_c,
                    z_c,
                    bias_c,
                    init_c,
                    seq_c,
                    limits,
                    chunk_states,
                    dout_c,
                    dslast_c,
                    du_sub,
                    ddt_sub,
                    dz_sub,
                    ds0_sub,
                    da_sub,
                    dd_sub,
                    dbias_sub,
                    db_sub,
                    dc_sub,
                    bs,
                    d_dim,
                    seqlen,
                    g_b,
                    g_c,
                    d_start,
                    d_cnt,
                    bucket_size,
                    threads=(128, 1, bs * sub_buckets),
                    group_size=(128, 1, 1),
                )
                du[:, d_start:d_end].copy_(du_sub)
                ddelta[:, d_start:d_end].copy_(ddt_sub)
                if has_z:
                    dz[:, d_start:d_end].copy_(dz_sub)
                if has_init:
                    ds0[:, d_start:d_end].copy_(ds0_sub)
                da_part[:, d_start:d_end].copy_(da_sub)
                if has_d:
                    dd_part[:, d_start:d_end].copy_(dd_sub)
                if has_bias:
                    dbias_part[:, d_start:d_end].copy_(dbias_sub)
                if b_mode == 0:
                    db_part[:, d_start:d_end].copy_(db_sub)
                else:
                    _reduce_grouped_channel_slice_torch(
                        db_part,
                        db_sub,
                        d_start // bucket_size,
                        d_end // bucket_size,
                        d_buckets,
                        g_b,
                    )
                if c_mode == 0:
                    dc_part[:, d_start:d_end].copy_(dc_sub)
                else:
                    _reduce_grouped_channel_slice_torch(
                        dc_part,
                        dc_sub,
                        d_start // bucket_size,
                        d_end // bucket_size,
                        d_buckets,
                        g_c,
                    )

        da = torch.empty_like(a_c)
        dd_buf = torch.empty_like(d_c) if has_d else torch.empty(1, device=device, dtype=d_c.dtype)
        dbias_buf = (
            torch.empty_like(bias_c)
            if has_bias
            else torch.empty(1, device=device, dtype=bias_c.dtype)
        )
        db = torch.empty(b_orig_shape, device=device, dtype=b_c.dtype)
        dc = torch.empty(c_orig_shape, device=device, dtype=c_c.dtype)
        red_cfg = (
            ("N", n),
            ("B_MODE", b_mode),
            ("C_MODE", c_mode),
            ("HAS_D", int(has_d)),
            ("HAS_BIAS", int(has_bias)),
            ("VAR_SLICED", int(d_step != d_dim)),
            ("TYPE_A", TYPE_CODES[a_c.dtype]),
            ("TYPE_B", TYPE_CODES[b_c.dtype]),
            ("TYPE_C", TYPE_CODES[c_c.dtype]),
            ("TYPE_D", TYPE_CODES[d_c.dtype]),
            ("TYPE_BIAS", TYPE_CODES[bias_c.dtype]),
        )
        max_red = max(
            d_dim * n,
            bs * g_b * n * seqlen if b_mode == 1 else 0,
            bs * g_c * n * seqlen if c_mode == 1 else 0,
        )
        _compiled_mps_scan_kernel(red_cfg, reduce_stage=True).scan(
            da_part,
            dd_part,
            dbias_part,
            db_part,
            dc_part,
            da,
            dd_buf,
            dbias_buf,
            db,
            dc,
            bs,
            d_dim,
            seqlen,
            g_b,
            g_c,
            d_buckets,
            threads=(((max_red + 127) // 128) * 128, 1, 1),
            group_size=(128, 1, 1),
        )
        dd = dd_buf if has_d else None
        dbias = dbias_buf if has_bias else None
        dz_out = dz if has_z else None
        ds0_out = ds0 if has_init else None
        return None, None, None, None, du, ddelta, da, db, dc, dd, dz_out, dbias, ds0_out, None


def selective_scan_fn(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
    *,
    initial_state=None,
    seq_idx=None,
    dt_limit=(0.0, float("inf")),
):
    dt_lim = tuple(dt_limit)
    meta = _validate_torch_scan(
        u, delta, A, B, C, D, z, delta_bias, initial_state, seq_idx, dt_lim
    )
    return _TorchSelectiveScanFn.apply(
        meta,
        bool(delta_softplus),
        bool(return_last_state),
        dt_lim,
        u,
        delta,
        A,
        B,
        C,
        D,
        z,
        delta_bias,
        initial_state,
        seq_idx,
    )


@lru_cache(maxsize=256)
def _mlx_scan_kernel(static_key, backward=False, reduce_stage=False):
    import mlx.core as mx

    cfg = dict(static_key)
    if reduce_stage:
        kernel_name = "selective_scan_reduce"
        ins, outs, dyn = _SCAN_RED_INPUTS, _SCAN_RED_OUTPUTS, _SCAN_RED_DYN
    elif backward:
        kernel_name = "selective_scan_bwd"
        ins, outs, dyn = _SCAN_BWD_INPUTS, _SCAN_BWD_OUTPUTS, _SCAN_BWD_DYN
    else:
        kernel_name = "selective_scan_fwd"
        ins, outs, dyn = _SCAN_FWD_INPUTS, _SCAN_FWD_OUTPUTS, _SCAN_FWD_DYN
    header_base, raw_body = kernel_source(cfg, kernel_name=kernel_name)
    header = header_base + _MLX_WRITE_VIEWS + _KAHAN_HELPER
    out_names = [name + "_out" for name in outs]
    prelude = (
        "const uint "
        + ", ".join(f"{name} = ShapeParams[{i}]" for i, name in enumerate(dyn))
        + ";\n"
    )
    prelude += (
        "\n".join(
            f"auto {name} = ssd_mlx_out({name}_out);"
            if name in _SCAN_ROLES
            else f"device float* {name} = {name}_out;"
            for name in outs
        )
        + "\n"
    )
    return mx.fast.metal_kernel(
        name=f"ssd_mlx_{kernel_name}",
        input_names=[*ins, "ShapeParams"],
        output_names=out_names,
        header=header,
        source=prelude + raw_body,
        compile_options={"math_mode": "safe"},
    )


def _validate_mlx_scan(u, delta, A, B, C, D, z, delta_bias, initial_state, seq_idx, dt_limit):
    import mlx.core as mx

    if len(dt_limit) != 2 or not (0 <= dt_limit[0] <= dt_limit[1]):
        raise ValueError("dt_limit must satisfy 0 <= minimum <= maximum")
    codes = _mlx_type_codes()
    for name, val in {
        "u": u,
        "delta": delta,
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "z": z,
        "delta_bias": delta_bias,
        "initial_state": initial_state,
    }.items():
        if val is not None and val.dtype not in codes:
            raise NotImplementedError(
                f"MLX Metal selective_scan {name} requires float32, float16 or bfloat16"
            )
    if u.ndim != 3 or u.shape[0] < 1 or u.shape[1] < 1:
        raise ValueError("u must have shape [batch, dim, seqlen] with batch >= 1 and dim >= 1")
    bs, d_dim, seqlen = u.shape
    if tuple(delta.shape) != (bs, d_dim, seqlen):
        raise ValueError("delta must match u shape [batch, dim, seqlen]")
    if A.ndim != 2 or A.shape[0] != d_dim or A.shape[1] < 1:
        raise ValueError("A must have shape [dim, dstate] with dstate >= 1")
    n = A.shape[1]
    if n > 512:
        raise NotImplementedError("MLX Metal selective_scan supports dstate up to 512")
    b_mode, g_b = _normalize_bc_shape(tuple(B.shape), "B", bs, d_dim, n, seqlen)
    c_mode, g_c = _normalize_bc_shape(tuple(C.shape), "C", bs, d_dim, n, seqlen)
    if D is not None and tuple(D.shape) != (d_dim,):
        raise ValueError("D must have shape [dim]")
    if z is not None and tuple(z.shape) != (bs, d_dim, seqlen):
        raise ValueError("z must match u shape [batch, dim, seqlen]")
    if delta_bias is not None and tuple(delta_bias.shape) != (d_dim,):
        raise ValueError("delta_bias must have shape [dim]")
    if initial_state is not None and tuple(initial_state.shape) != (bs, d_dim, n):
        raise ValueError("initial_state must have shape [batch, dim, dstate]")
    if seq_idx is not None:
        if seq_idx.dtype != mx.int32:
            raise ValueError("MLX Metal seq_idx must be int32")
        if tuple(seq_idx.shape) != (bs, seqlen):
            raise ValueError("seq_idx must have shape [batch, seqlen]")
        if seqlen > 1:
            try:
                bad = bool(mx.any(seq_idx[:, 1:] < seq_idx[:, :-1]).item())
            except ValueError as exc:
                if "[eval]" not in str(exc):
                    raise
                bad = False
            if bad:
                raise ValueError("packed seq_idx must be nondecreasing")
    return bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c


def _reduce_grouped_channel_slice_mlx(part, d_start, d_end, d_dim, groups):
    import mlx.core as mx

    ratio = d_dim // groups
    bs, _, n, seqlen = part.shape
    if d_start == 0 and d_end == d_dim:
        return part.reshape(bs, groups, ratio, n, seqlen).sum(axis=2)
    pieces = []
    for g in range(groups):
        lo = max(d_start, g * ratio)
        hi = min(d_end, (g + 1) * ratio)
        if lo < hi:
            pieces.append(part[:, lo - d_start : hi - d_start].sum(axis=1, keepdims=True))
        else:
            pieces.append(mx.zeros((bs, 1, n, seqlen), dtype=mx.float32))
    return mx.concatenate(pieces, axis=1)


def mlx_selective_scan(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
    *,
    initial_state=None,
    seq_idx=None,
    dt_limit=(0.0, float("inf")),
):
    import mlx.core as mx

    dt_lim = tuple(dt_limit)
    bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c = _validate_mlx_scan(
        u, delta, A, B, C, D, z, delta_bias, initial_state, seq_idx, dt_lim
    )
    softplus = bool(delta_softplus)
    has_d = D is not None
    has_z = z is not None
    has_bias = delta_bias is not None
    has_init = initial_state is not None
    has_seq = seq_idx is not None

    if seqlen == 0:
        out = mx.zeros((bs, d_dim, 0), dtype=u.dtype)
        last_state = (
            initial_state.astype(mx.float32)
            if has_init
            else mx.zeros((bs, d_dim, n), dtype=mx.float32)
        )
        return (out, last_state) if return_last_state else out

    nc = (seqlen + 127) // 128
    dummy = mx.zeros((1,), dtype=mx.float32)
    d_arr = D if has_d else dummy
    z_arr = z if has_z else dummy
    bias_arr = delta_bias if has_bias else dummy
    init_arr = initial_state if has_init else dummy
    seq_arr = seq_idx if has_seq else mx.zeros((1,), dtype=mx.int32)
    lim_lo = 0.0 if dt_lim[0] == 0.0 else float(dt_lim[0])
    lim_hi = 0.0 if dt_lim[1] == 0.0 else float(dt_lim[1])
    limits_arr = mx.array([lim_lo, lim_hi], dtype=mx.float32)
    b_orig_shape = tuple(B.shape)
    c_orig_shape = tuple(C.shape)

    fwd_static = (
        ("N", n),
        ("B_MODE", b_mode),
        ("C_MODE", c_mode),
        ("HAS_D", int(has_d)),
        ("HAS_Z", int(has_z)),
        ("HAS_BIAS", int(has_bias)),
        ("HAS_INIT", int(has_init)),
        ("HAS_SEQ", int(has_seq)),
        ("SOFTPLUS", int(softplus)),
        ("SAVE_CHUNKS", 1),
    )
    bwd_static = fwd_static[:-1]
    fwd_params = mx.array([bs, d_dim, seqlen, nc, g_b, g_c], dtype=mx.uint32)

    @mx.custom_function
    def _scan_op(u_in, delta_in, a_in, b_in, c_in, d_in, z_in, bias_in, init_in):
        return tuple(
            _mlx_scan_kernel(fwd_static, backward=False)(
                inputs=[
                    u_in,
                    delta_in,
                    a_in,
                    b_in,
                    c_in,
                    d_in,
                    z_in,
                    bias_in,
                    init_in,
                    seq_arr,
                    limits_arr,
                    fwd_params,
                ],
                grid=(128, 1, bs * d_dim),
                threadgroup=(128, 1, 1),
                output_shapes=[(bs, d_dim, seqlen), (bs, d_dim, n), (bs, d_dim, nc, n)],
                output_dtypes=[u_in.dtype, mx.float32, mx.float32],
            )
        )

    @_scan_op.vjp
    def _scan_op_vjp(primals, cotangents, outputs):
        u_in, delta_in, a_in, b_in, c_in, d_in, z_in, bias_in, init_in = primals
        dout = cotangents[0] if cotangents[0] is not None else mx.zeros_like(u_in)
        dslast = (
            cotangents[1].astype(mx.float32)
            if (len(cotangents) > 1 and cotangents[1] is not None)
            else mx.zeros((bs, d_dim, n), dtype=mx.float32)
        )
        chunk_states = outputs[2]
        bwd_kernel = _mlx_scan_kernel(bwd_static, backward=True)

        bucket_size, d_step = _choose_bucket_and_step(
            bs, d_dim, n, seqlen, b_mode, g_b, c_mode, g_c
        )
        d_buckets = d_dim // bucket_size

        du_parts, ddt_parts, dz_parts, ds0_parts = [], [], [], []
        da_parts, dd_parts, dbias_parts = [], [], []
        db_const_parts, dc_const_parts = [], []
        db_var_acc = (
            mx.zeros((bs, g_b, n, seqlen), dtype=mx.float32)
            if (b_mode == 1 and d_step != d_dim)
            else None
        )
        dc_var_acc = (
            mx.zeros((bs, g_c, n, seqlen), dtype=mx.float32)
            if (c_mode == 1 and d_step != d_dim)
            else None
        )

        for d_start in range(0, d_dim, d_step):
            d_end = min(d_start + d_step, d_dim)
            d_cnt = d_end - d_start
            sub_buckets = d_cnt // bucket_size
            bwd_params = mx.array(
                [bs, d_dim, seqlen, g_b, g_c, d_start, d_cnt, bucket_size], dtype=mx.uint32
            )
            out_shapes = [
                (bs, d_cnt, seqlen),
                (bs, d_cnt, seqlen),
                (bs, d_cnt, seqlen) if has_z else (1,),
                (bs, d_cnt, n) if has_init else (1,),
                (bs, d_cnt, n),
                (bs, d_cnt) if has_d else (1,),
                (bs, d_cnt) if has_bias else (1,),
                (bs, d_cnt, n) if b_mode == 0 else (bs, sub_buckets, n, seqlen),
                (bs, d_cnt, n) if c_mode == 0 else (bs, sub_buckets, n, seqlen),
            ]
            out_dtypes = [
                u_in.dtype,
                delta_in.dtype,
                z_in.dtype,
                init_in.dtype,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
            ]
            (
                du_s,
                ddt_s,
                dz_s,
                ds0_s,
                da_s,
                dd_s,
                dbias_s,
                db_s,
                dc_s,
            ) = bwd_kernel(
                inputs=[
                    u_in,
                    delta_in,
                    a_in,
                    b_in,
                    c_in,
                    d_in,
                    z_in,
                    bias_in,
                    init_in,
                    seq_arr,
                    limits_arr,
                    chunk_states,
                    dout,
                    dslast,
                    bwd_params,
                ],
                grid=(128, 1, bs * sub_buckets),
                threadgroup=(128, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
            du_parts.append(du_s)
            ddt_parts.append(ddt_s)
            if has_z:
                dz_parts.append(dz_s)
            if has_init:
                ds0_parts.append(ds0_s)
            da_parts.append(da_s)
            if has_d:
                dd_parts.append(dd_s)
            if has_bias:
                dbias_parts.append(dbias_s)
            if b_mode == 0 or d_step == d_dim:
                db_const_parts.append(db_s)
            else:
                db_var_acc = db_var_acc + _reduce_grouped_channel_slice_mlx(
                    db_s,
                    d_start // bucket_size,
                    d_end // bucket_size,
                    d_buckets,
                    g_b,
                )
            if c_mode == 0 or d_step == d_dim:
                dc_const_parts.append(dc_s)
            else:
                dc_var_acc = dc_var_acc + _reduce_grouped_channel_slice_mlx(
                    dc_s,
                    d_start // bucket_size,
                    d_end // bucket_size,
                    d_buckets,
                    g_c,
                )

        cat = lambda xs: xs[0] if len(xs) == 1 else mx.concatenate(xs, axis=1)
        du = cat(du_parts)
        ddelta = cat(ddt_parts)
        da_part_all = cat(da_parts)
        dd_part_all = cat(dd_parts) if has_d else dummy
        dbias_part_all = cat(dbias_parts) if has_bias else dummy
        db_part_all = (
            cat(db_const_parts) if (b_mode == 0 or d_step == d_dim) else db_var_acc
        )
        dc_part_all = (
            cat(dc_const_parts) if (c_mode == 0 or d_step == d_dim) else dc_var_acc
        )
        red_static = (
            ("N", n),
            ("B_MODE", b_mode),
            ("C_MODE", c_mode),
            ("HAS_D", int(has_d)),
            ("HAS_BIAS", int(has_bias)),
            ("VAR_SLICED", int(d_step != d_dim)),
        )
        red_params = mx.array([bs, d_dim, seqlen, g_b, g_c, d_buckets], dtype=mx.uint32)
        max_red = max(
            d_dim * n,
            bs * g_b * n * seqlen if b_mode == 1 else 0,
            bs * g_c * n * seqlen if c_mode == 1 else 0,
        )
        da, dd_raw, dbias_raw, db, dc = _mlx_scan_kernel(red_static, reduce_stage=True)(
            inputs=[da_part_all, dd_part_all, dbias_part_all, db_part_all, dc_part_all, red_params],
            grid=(((max_red + 127) // 128) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                tuple(a_in.shape),
                tuple(d_in.shape) if has_d else (1,),
                tuple(bias_in.shape) if has_bias else (1,),
                b_orig_shape,
                c_orig_shape,
            ],
            output_dtypes=[a_in.dtype, d_in.dtype, bias_in.dtype, b_in.dtype, c_in.dtype],
        )
        dd = dd_raw if has_d else mx.zeros_like(d_in)
        dz = cat(dz_parts) if has_z else mx.zeros_like(z_in)
        dbias = dbias_raw if has_bias else mx.zeros_like(bias_in)
        ds0 = cat(ds0_parts) if has_init else mx.zeros_like(init_in)
        return du, ddelta, da, db, dc, dd, dz, dbias, ds0

    out, last_state, _ = _scan_op(u, delta, A, B, C, d_arr, z_arr, bias_arr, init_arr)
    return (out, last_state) if return_last_state else out

