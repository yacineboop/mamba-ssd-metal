from functools import lru_cache

import torch
import torch.nn.functional as F

from .dtypes import METAL_TYPES, TYPE_CODES, VIEWS
from .metal import _cached_dummy_fp32, _cached_dummy_seq, kernel_source
from .mlx_ops import _MLX_WRITE_VIEWS, _mlx_type_codes

_CONV_ROLES = {
    "X": "X",
    "Weight": "W",
    "Bias": "BIAS",
    "InitState": "INIT",
    "Out": "X",
    "FinalStates": "FINAL",
    "DOut": "X",
    "DFinalStates": "FINAL",
    "DX": "X",
    "DInitState": "INIT",
    "ConvState": "STATE",
    "ConvStateIn": "STATE",
    "ConvStateOut": "STATE",
}
_CONV_INT_BUFFERS = {"Seq", "CacheSeqlens", "ConvStateIndices"}

_CONV_FWD_INPUTS = ("X", "Weight", "Bias", "InitState", "Seq")
_CONV_FWD_OUTPUTS = ("Out", "FinalStates")
_CONV_FWD_DYN = ("BS", "D_DIM", "L", "S_INIT", "S_FINAL", "X_SB", "X_SD", "X_SL")

_CONV_BWD_INPUTS = ("X", "Weight", "Bias", "InitState", "Seq", "DOut", "DFinalStates")
_CONV_BWD_OUTPUTS = ("DX", "DInitState", "DWPart", "DBiasPart")
_CONV_BWD_DYN = (
    "BS",
    "D_DIM",
    "L",
    "S_INIT",
    "S_FINAL",
    "X_SB",
    "X_SD",
    "X_SL",
    "DY_SB",
    "DY_SD",
    "DY_SL",
)

_CONV_UPD_MPS_INPUTS = ("X", "Weight", "Bias", "CacheSeqlens", "ConvStateIndices")
_CONV_UPD_MPS_OUTPUTS = ("ConvState", "Out")
_CONV_UPD_MLX_INPUTS = ("ConvStateIn", "X", "Weight", "Bias", "CacheSeqlens", "ConvStateIndices")
_CONV_UPD_MLX_OUTPUTS = ("ConvStateOut", "Out")
_CONV_UPD_DYN = (
    "BS",
    "CACHE_BS",
    "D_DIM",
    "T_STEP",
    "STATE_LEN",
    "S_SB",
    "S_SD",
    "S_SW",
    "X_SB",
    "X_SD",
    "X_ST",
)

_KAHAN_HELPER = """
inline bool ssd_is_zero_conv(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) == 0u;
}
inline void ssd_neumaier(thread float& total, thread float& error, float value) {
    if (ssd_is_zero_conv(value)) return;
    if (ssd_is_subnormal(value) || ssd_is_subnormal(total)) {
        total = ssd_add(total, value);
        return;
    }
    float next = total + value;
    if (isfinite(next)) {
        if (ssd_is_zero_conv(next)) {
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
"""


def _parse_activation(activation):
    if activation is None or activation is False:
        return 0
    if activation in {"silu", "swish"} or activation is True:
        return 1
    raise NotImplementedError("activation must be None, 'silu', or 'swish'")


def _conv_buffer_arguments(cfg, inputs, outputs):
    arguments, bindings = [], []
    for i, name in enumerate((*inputs, *outputs)):
        output = i >= len(inputs)
        code = cfg.get("TYPE_" + _CONV_ROLES[name], 0) if name in _CONV_ROLES else 0
        kind = "int" if name in _CONV_INT_BUFFERS else METAL_TYPES[code]
        argument = name + "_data" if code else name
        arguments.append(f"device {'' if output else 'const '}{kind}* {argument} [[buffer({i})]]")
        if code:
            bindings.append(f"SSD{'Write' if output else 'Read'}<{kind}> {name}{{{argument}}};")
    return VIEWS if bindings else "", arguments, "\n".join(bindings)


@lru_cache(maxsize=256)
def _compiled_mps_conv_kernel(static_key, mode):
    cfg = dict(static_key)
    kernel_name = f"causal_conv1d_{mode}"
    header, body = kernel_source(cfg, kernel_name=kernel_name)
    header += _KAHAN_HELPER
    if mode == "fwd":
        ins, outs, dyn = _CONV_FWD_INPUTS, _CONV_FWD_OUTPUTS, _CONV_FWD_DYN
    elif mode == "bwd":
        ins, outs, dyn = _CONV_BWD_INPUTS, _CONV_BWD_OUTPUTS, _CONV_BWD_DYN
    else:
        ins, outs, dyn = _CONV_UPD_MPS_INPUTS, _CONV_UPD_MPS_OUTPUTS, _CONV_UPD_DYN
    views, args, bindings = _conv_buffer_arguments(cfg, ins, outs)
    state_alias = ""
    if mode == "update":
        state_code = cfg.get("TYPE_STATE", 0)
        if state_code:
            kind = METAL_TYPES[state_code]
            state_alias = (
                f"SSDRead<{kind}> ConvStateIn{{ConvState_data}};\nauto ConvStateOut = ConvState;\n"
            )
        else:
            state_alias = (
                "device const float* ConvStateIn = ConvState;\n"
                "device float* ConvStateOut = ConvState;\n"
            )
    base_idx = len(ins) + len(outs)
    for offset, dim_name in enumerate(dyn):
        args.append(f"constant uint& {dim_name} [[buffer({base_idx + offset})]]")
    args.append("uint3 thread_position_in_grid [[thread_position_in_grid]]")
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + header
        + views
        + "\nkernel void conv1d("
        + ",\n".join(args)
        + ") {\n"
        + bindings
        + "\n"
        + state_alias
        + body
        + "\n}"
    )
    return torch.mps.compile_shader(source)


def _normalize_weight_shape(w_shape, d_dim):
    if len(w_shape) == 2 and w_shape[0] == d_dim and w_shape[1] >= 1:
        return w_shape[1]
    if len(w_shape) == 3 and w_shape[0] == d_dim and w_shape[1] == 1 and w_shape[2] >= 1:
        return w_shape[2]
    raise ValueError(f"weight must have shape [{d_dim}, width] or [{d_dim}, 1, width]")


def _validate_torch_conv_fwd(
    x, weight, bias, seq_idx, initial_states, return_final_states, final_states_out, activation
):
    act_code = _parse_activation(activation)
    if x.device.type != "mps":
        raise ValueError("causal_conv1d_fn requires MPS tensors")
    for name, val in {
        "x": x,
        "weight": weight,
        "bias": bias,
        "initial_states": initial_states,
        "final_states_out": final_states_out,
    }.items():
        if val is not None:
            if not val.is_floating_point():
                raise ValueError(f"{name} must be a floating-point tensor")
            if val.device != x.device:
                raise ValueError("all causal_conv1d tensors must be on the same device")
            if val.dtype not in TYPE_CODES:
                raise NotImplementedError(f"Metal causal_conv1d {name} requires FP32, FP16 or BF16")
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("x must have shape [batch, dim, seqlen] with batch >= 1 and dim >= 1")
    bs, d_dim, seqlen = x.shape
    width = _normalize_weight_shape(tuple(weight.shape), d_dim)
    if width > 64:
        raise NotImplementedError("Metal causal_conv1d supports kernel width up to 64")
    if bias is not None and tuple(bias.shape) != (d_dim,):
        raise ValueError("bias must have shape [dim]")
    s_init = 0
    if initial_states is not None:
        if initial_states.ndim != 3 or initial_states.shape[:2] != (bs, d_dim):
            raise ValueError("initial_states must have shape [batch, dim, state_len]")
        s_init = initial_states.shape[2]
        if s_init < max(width - 1, 0):
            raise ValueError(f"initial_states width must be at least width - 1 ({width - 1})")
    want_final = bool(return_final_states) or (final_states_out is not None)
    s_final = 0
    if want_final:
        if final_states_out is not None:
            if final_states_out.ndim != 3 or final_states_out.shape[:2] != (bs, d_dim):
                raise ValueError("final_states_out must have shape [batch, dim, state_len]")
            if final_states_out.dtype != x.dtype:
                raise ValueError("final_states_out must match x dtype")
            s_final = final_states_out.shape[2]
        elif initial_states is not None:
            s_final = s_init
        else:
            s_final = max(width - 1, 0)
    if seq_idx is not None:
        if seq_idx.device != x.device:
            raise ValueError("all causal_conv1d tensors must be on the same device")
        if seq_idx.dtype != torch.int32:
            raise ValueError("Metal seq_idx must be int32")
        if tuple(seq_idx.shape) != (bs, seqlen):
            raise ValueError("seq_idx must have shape [batch, seqlen]")
        if seqlen > 1 and bool((seq_idx[:, 1:] < seq_idx[:, :-1]).any()):
            raise ValueError("packed seq_idx must be nondecreasing")
    return bs, d_dim, seqlen, width, s_init, s_final, want_final, act_code


class _TorchCausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        meta,
        return_final_states,
        x,
        weight,
        bias,
        initial_states,
        seq_idx,
        final_states_out,
    ):
        bs, d_dim, seqlen, width, s_init, s_final, want_final, act_code = meta
        device = x.device
        if seqlen == 0:
            out = torch.empty((bs, d_dim, 0), device=device, dtype=x.dtype)
            if want_final:
                if initial_states is not None and s_final > 0:
                    hist = initial_states.to(x.dtype)
                    pad = max(s_final - hist.shape[2], 0)
                    final_st = F.pad(hist, (pad, 0))[:, :, -s_final:].contiguous()
                else:
                    final_st = torch.zeros((bs, d_dim, s_final), device=device, dtype=x.dtype)
                if final_states_out is not None:
                    final_states_out.copy_(final_st)
                    final_st = final_states_out
            else:
                final_st = None
            ctx.meta = meta
            ctx.layout = 0
            ctx.return_final_states = bool(return_final_states)
            ctx.weight_shape = tuple(weight.shape)
            ctx.has_flags = (
                bias is not None,
                initial_states is not None,
                seq_idx is not None,
                want_final,
            )
            dummy = _cached_dummy_fp32(device)
            ctx.save_for_backward(
                x,
                weight,
                bias if bias is not None else dummy,
                initial_states if initial_states is not None else dummy,
                seq_idx if seq_idx is not None else _cached_dummy_seq(device),
            )
            return (out, final_st) if return_final_states else out

        s_b, s_d, s_l = x.stride()
        max_off = (
            (bs - 1) * max(s_b, 0)
            + (d_dim - 1) * max(s_d, 0)
            + max(seqlen - 1, 0) * max(s_l, 0)
        )
        nonneg_u32 = s_b >= 0 and s_d >= 0 and s_l >= 0 and max_off < 2**32
        if x.is_contiguous():
            layout = 0
            x_buf = x
            out_buf = torch.empty((bs, d_dim, seqlen), device=device, dtype=x.dtype)
            out = out_buf
        elif nonneg_u32 and (x.transpose(1, 2).is_contiguous() or (d_dim > 1 and s_d == 1)):
            layout = 1
            x_buf = x
            out_buf = torch.empty((bs, seqlen, d_dim), device=device, dtype=x.dtype)
            out = out_buf.transpose(1, 2)
        elif nonneg_u32 and (seqlen <= 1 or s_l == 1):
            layout = 0
            x_buf = x
            out_buf = torch.empty((bs, d_dim, seqlen), device=device, dtype=x.dtype)
            out = out_buf
        else:
            layout = 0
            x_buf = x.contiguous()
            out_buf = torch.empty((bs, d_dim, seqlen), device=device, dtype=x.dtype)
            out = out_buf

        x_sb = x_buf.stride(0) if bs > 1 else 0
        x_sd = x_buf.stride(1) if d_dim > 1 else 0
        x_sl = x_buf.stride(2) if seqlen > 1 else 0

        dummy = _cached_dummy_fp32(device)
        dummy_seq = _cached_dummy_seq(device)
        w_c = weight.reshape(d_dim, width).contiguous()
        b_c = bias.contiguous() if bias is not None else dummy
        init_c = initial_states.contiguous() if initial_states is not None else dummy
        seq_c = seq_idx.contiguous() if seq_idx is not None else dummy_seq

        if want_final and s_final > 0:
            if final_states_out is not None and final_states_out.is_contiguous():
                final_buf = final_states_out
            else:
                final_buf = torch.empty((bs, d_dim, s_final), device=device, dtype=x.dtype)
        else:
            final_buf = torch.empty(1, device=device, dtype=x.dtype)

        static_cfg = (
            ("W", width),
            ("LAYOUT", layout),
            ("ACT", act_code),
            ("HAS_BIAS", int(bias is not None)),
            ("HAS_SEQ", int(seq_idx is not None)),
            ("HAS_INIT", int(initial_states is not None)),
            ("RETURN_FINAL", int(want_final and s_final > 0)),
            ("TYPE_X", TYPE_CODES[x_buf.dtype]),
            ("TYPE_W", TYPE_CODES[w_c.dtype]),
            ("TYPE_BIAS", TYPE_CODES[b_c.dtype]),
            ("TYPE_INIT", TYPE_CODES[init_c.dtype]),
            ("TYPE_FINAL", TYPE_CODES[final_buf.dtype]),
        )
        if layout == 0:
            threads = (((seqlen + 127) // 128) * 128, 1, bs * d_dim)
            group = (128, 1, 1)
        else:
            threads = (((d_dim + 31) // 32) * 32, ((seqlen + 3) // 4) * 4, bs)
            group = (32, 4, 1)

        _compiled_mps_conv_kernel(static_cfg, "fwd").conv1d(
            x_buf,
            w_c,
            b_c,
            init_c,
            seq_c,
            out_buf,
            final_buf,
            bs,
            d_dim,
            seqlen,
            s_init,
            s_final,
            x_sb,
            x_sd,
            x_sl,
            threads=threads,
            group_size=group,
        )

        if want_final:
            if s_final == 0:
                final_st = torch.empty((bs, d_dim, 0), device=device, dtype=x.dtype)
            elif final_states_out is not None:
                if not final_states_out.is_contiguous():
                    final_states_out.copy_(final_buf)
                final_st = final_states_out
            else:
                final_st = final_buf
        else:
            final_st = None

        ctx.meta = meta
        ctx.layout = layout
        ctx.return_final_states = bool(return_final_states)
        ctx.weight_shape = tuple(weight.shape)
        ctx.has_flags = (
            bias is not None,
            initial_states is not None,
            seq_idx is not None,
            want_final and s_final > 0,
        )
        ctx.save_for_backward(x_buf, w_c, b_c, init_c, seq_c)
        ctx.set_materialize_grads(False)
        return (out, final_st) if return_final_states else out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_outputs):
        bs, d_dim, seqlen, width, s_init, s_final, _want_final, act_code = ctx.meta
        has_bias, has_init, has_seq, has_final = ctx.has_flags
        x_buf, w_c, b_c, init_c, seq_c = ctx.saved_tensors
        device = x_buf.device
        dout = grad_outputs[0]
        dfinal = grad_outputs[1] if (ctx.return_final_states and len(grad_outputs) > 1) else None

        if seqlen == 0:
            dx = torch.zeros((bs, d_dim, 0), device=device, dtype=x_buf.dtype)
            dw = torch.zeros(ctx.weight_shape, device=device, dtype=w_c.dtype)
            db = torch.zeros_like(b_c) if has_bias else None
            if has_init:
                dinit = torch.zeros((bs, d_dim, s_init), device=device, dtype=init_c.dtype)
                if dfinal is not None and s_final > 0 and s_init > 0:
                    take = min(s_init, s_final)
                    dinit[:, :, -take:].copy_(dfinal[:, :, -take:].to(init_c.dtype))
            else:
                dinit = None
            return None, None, dx, dw, db, dinit, None, None

        layout = ctx.layout
        x_sb = x_buf.stride(0) if bs > 1 else 0
        x_sd = x_buf.stride(1) if d_dim > 1 else 0
        x_sl = x_buf.stride(2) if seqlen > 1 else 0

        if dout is None:
            dout_buf = torch.zeros((bs, d_dim, seqlen), device=device, dtype=x_buf.dtype)
        else:
            dout_t = dout if dout.dtype == x_buf.dtype else dout.to(x_buf.dtype)
            ds_b, ds_d, ds_l = dout_t.stride()
            d_max = (
                (bs - 1) * max(ds_b, 0)
                + (d_dim - 1) * max(ds_d, 0)
                + max(seqlen - 1, 0) * max(ds_l, 0)
            )
            if (
                ds_b >= 0
                and ds_d >= 0
                and ds_l >= 0
                and d_max < 2**32
                and (ds_l == 1 or ds_d == 1 or seqlen <= 1 or d_dim <= 1)
            ):
                dout_buf = dout_t
            else:
                dout_buf = dout_t.contiguous()
        dy_sb = dout_buf.stride(0) if bs > 1 else 0
        dy_sd = dout_buf.stride(1) if d_dim > 1 else 0
        dy_sl = dout_buf.stride(2) if seqlen > 1 else 0

        use_final_grad = bool(has_final and dfinal is not None)
        if use_final_grad:
            dfinal_buf = dfinal.to(x_buf.dtype).contiguous()
        else:
            dfinal_buf = torch.zeros(1, device=device, dtype=x_buf.dtype)

        dx_buf = (
            torch.empty((bs, seqlen, d_dim), device=device, dtype=x_buf.dtype)
            if layout == 1
            else torch.empty((bs, d_dim, seqlen), device=device, dtype=x_buf.dtype)
        )
        dinit_buf = (
            torch.empty((bs, d_dim, s_init), device=device, dtype=init_c.dtype)
            if has_init
            else torch.empty(1, device=device, dtype=init_c.dtype)
        )
        dw_part = torch.empty((bs, d_dim, width), device=device, dtype=torch.float32)
        dbias_part = (
            torch.empty((bs, d_dim), device=device, dtype=torch.float32)
            if has_bias
            else torch.empty(1, device=device, dtype=torch.float32)
        )

        static_cfg = (
            ("W", width),
            ("LAYOUT", layout),
            ("ACT", act_code),
            ("HAS_BIAS", int(has_bias)),
            ("HAS_SEQ", int(has_seq)),
            ("HAS_INIT", int(has_init)),
            ("RETURN_FINAL", int(use_final_grad)),
            ("TYPE_X", TYPE_CODES[x_buf.dtype]),
            ("TYPE_W", TYPE_CODES[w_c.dtype]),
            ("TYPE_BIAS", TYPE_CODES[b_c.dtype]),
            ("TYPE_INIT", TYPE_CODES[init_c.dtype]),
            ("TYPE_FINAL", TYPE_CODES[dfinal_buf.dtype]),
        )
        _compiled_mps_conv_kernel(static_cfg, "bwd").conv1d(
            x_buf,
            w_c,
            b_c,
            init_c,
            seq_c,
            dout_buf,
            dfinal_buf,
            dx_buf,
            dinit_buf,
            dw_part,
            dbias_part,
            bs,
            d_dim,
            seqlen,
            s_init,
            s_final,
            x_sb,
            x_sd,
            x_sl,
            dy_sb,
            dy_sd,
            dy_sl,
            threads=(128, 1, bs * d_dim),
            group_size=(128, 1, 1),
        )

        dx = dx_buf.transpose(1, 2) if layout == 1 else dx_buf
        dw = dw_part.sum(dim=0).to(w_c.dtype).reshape(ctx.weight_shape)
        db = dbias_part.sum(dim=0).to(b_c.dtype) if has_bias else None
        dinit = dinit_buf if has_init else None
        return None, None, dx, dw, db, dinit, None, None


def causal_conv1d_fn(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation=None,
):
    meta = _validate_torch_conv_fwd(
        x, weight, bias, seq_idx, initial_states, return_final_states, final_states_out, activation
    )
    if (
        final_states_out is not None
        and not return_final_states
        and torch.is_grad_enabled()
        and final_states_out.requires_grad
    ):
        raise RuntimeError("final_states_out in-place mutation cannot require grad")
    return _TorchCausalConv1dFn.apply(
        meta,
        bool(return_final_states),
        x,
        weight,
        bias,
        initial_states,
        seq_idx,
        final_states_out,
    )


def causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    cache_seqlens=None,
    conv_state_indices=None,
):
    act_code = _parse_activation(activation)
    if conv_state.device.type != "mps":
        raise ValueError("causal_conv1d_update requires MPS tensors")
    for name, val in {
        "x": x,
        "conv_state": conv_state,
        "weight": weight,
        "bias": bias,
    }.items():
        if val is not None:
            if not val.is_floating_point():
                raise ValueError(f"{name} must be a floating-point tensor")
            if val.device != conv_state.device:
                raise ValueError(f"{name} must be on the same device as conv_state")
            if val.dtype not in TYPE_CODES:
                raise NotImplementedError(f"Metal {name} requires FP32, FP16 or BF16")
    if torch.is_grad_enabled() and conv_state.requires_grad:
        raise RuntimeError("causal_conv1d_update mutates conv_state in-place and does not support autograd")

    if conv_state.ndim != 3 or conv_state.shape[0] < 1 or conv_state.shape[1] < 1:
        raise ValueError("conv_state must have shape [cache_batch, dim, state_len]")
    cache_bs, d_dim, state_len = conv_state.shape

    if x.ndim == 2:
        bs, x_d = x.shape
        t_step, squeeze_out = 1, True
    elif x.ndim == 3:
        bs, x_d, t_step = x.shape
        squeeze_out = False
    else:
        raise ValueError("x must have shape [batch, dim] or [batch, dim, seqlen]")
    if bs < 1 or x_d != d_dim:
        raise ValueError(f"x must have batch >= 1 and dim == {d_dim}")

    width = _normalize_weight_shape(tuple(weight.shape), d_dim)
    if state_len < max(width - 1, 0):
        raise ValueError(f"conv_state length ({state_len}) must be at least width - 1 ({width - 1})")
    if cache_seqlens is not None and state_len < width:
        raise ValueError(f"circular cache_seqlens requires conv_state length >= width ({width})")
    if bias is not None and tuple(bias.shape) != (d_dim,):
        raise ValueError("bias must have shape [dim]")

    dummy_seq = _cached_dummy_seq(conv_state.device)
    if cache_seqlens is not None:
        if cache_seqlens.device != conv_state.device:
            raise ValueError("cache_seqlens must be on the same device as conv_state")
        if cache_seqlens.dtype not in {torch.int32, torch.int64} or tuple(cache_seqlens.shape) != (bs,):
            raise ValueError("cache_seqlens must be a 1D int32 or int64 tensor of shape [batch]")
        cache_seq_buf = (
            cache_seqlens.contiguous()
            if cache_seqlens.dtype == torch.int32
            else cache_seqlens.to(torch.int32).contiguous()
        )
    else:
        cache_seq_buf = dummy_seq

    if conv_state_indices is not None:
        if conv_state_indices.device != conv_state.device:
            raise ValueError("conv_state_indices must be on the same device as conv_state")
        if (
            conv_state_indices.dtype not in {torch.int32, torch.int64}
            or tuple(conv_state_indices.shape) != (bs,)
        ):
            raise ValueError("conv_state_indices must be a 1D int32 or int64 tensor of shape [batch]")
        idx_buf = (
            conv_state_indices.contiguous()
            if conv_state_indices.dtype == torch.int32
            else conv_state_indices.to(torch.int32).contiguous()
        )
    else:
        if cache_bs != bs:
            raise ValueError("conv_state batch size must match x when conv_state_indices is None")
        idx_buf = dummy_seq

    if t_step == 0:
        return torch.empty_like(x, memory_format=torch.contiguous_format)

    dummy = _cached_dummy_fp32(conv_state.device)
    if x.ndim == 2:
        rx_b, rx_d = x.stride()
        rx_t = 0
    else:
        rx_b, rx_d, rx_t = x.stride()
    x_max = (
        (bs - 1) * max(rx_b, 0)
        + (d_dim - 1) * max(rx_d, 0)
        + max(t_step - 1, 0) * max(rx_t, 0)
    )
    if rx_b >= 0 and rx_d >= 0 and rx_t >= 0 and x_max < 2**32:
        x_c = x
        x_sb = rx_b if bs > 1 else 0
        x_sd = rx_d if d_dim > 1 else 0
        x_st = rx_t if t_step > 1 else 0
    else:
        x_c = x.reshape(bs, d_dim, t_step).contiguous()
        x_sb = d_dim * t_step if bs > 1 else 0
        x_sd = t_step if d_dim > 1 else 0
        x_st = 1 if t_step > 1 else 0

    w_c = weight.reshape(d_dim, width).contiguous()
    b_c = bias.contiguous() if bias is not None else dummy

    rs_b, rs_d, rs_w = conv_state.stride()
    s_max = (
        (cache_bs - 1) * max(rs_b, 0)
        + (d_dim - 1) * max(rs_d, 0)
        + max(state_len - 1, 0) * max(rs_w, 0)
    )
    disjoint_cf = (
        (state_len <= 1 or rs_w >= 1)
        and (d_dim <= 1 or rs_d >= max(state_len, 1) * max(rs_w, 1))
        and (cache_bs <= 1 or rs_b >= d_dim * max(rs_d, max(state_len, 1) * max(rs_w, 1)))
    )
    disjoint_cl = (
        (d_dim <= 1 or rs_d >= 1)
        and (state_len <= 1 or rs_w >= d_dim * max(rs_d, 1))
        and (cache_bs <= 1 or rs_b >= max(state_len, 1) * max(rs_w, d_dim * max(rs_d, 1)))
    )
    state_inplace = (
        rs_b >= 0
        and rs_d >= 0
        and rs_w >= 0
        and s_max < 2**32
        and (
            conv_state.is_contiguous()
            or conv_state.transpose(1, 2).is_contiguous()
            or disjoint_cf
            or disjoint_cl
        )
    )
    state_buf = conv_state if state_inplace else conv_state.contiguous()
    s_sb = state_buf.stride(0) if cache_bs > 1 else 0
    s_sd = state_buf.stride(1) if d_dim > 1 else 0
    s_sw = state_buf.stride(2) if state_len > 1 else 0
    out_3d = torch.empty((bs, d_dim, t_step), device=conv_state.device, dtype=x.dtype)

    static_cfg = (
        ("W", width),
        ("ACT", act_code),
        ("HAS_BIAS", int(bias is not None)),
        ("HAS_CACHE_SEQLENS", int(cache_seqlens is not None)),
        ("HAS_STATE_IDX", int(conv_state_indices is not None)),
        ("COPY_STATE_FIRST", 0),
        ("TYPE_STATE", TYPE_CODES[state_buf.dtype]),
        ("TYPE_X", TYPE_CODES[x_c.dtype]),
        ("TYPE_W", TYPE_CODES[w_c.dtype]),
        ("TYPE_BIAS", TYPE_CODES[b_c.dtype]),
    )
    d_grid = ((d_dim + 127) // 128) * 128
    _compiled_mps_conv_kernel(static_cfg, "update").conv1d(
        x_c,
        w_c,
        b_c,
        cache_seq_buf,
        idx_buf,
        state_buf,
        out_3d,
        bs,
        cache_bs,
        d_dim,
        t_step,
        state_len,
        s_sb,
        s_sd,
        s_sw,
        x_sb,
        x_sd,
        x_st,
        threads=(d_grid, 1, bs),
        group_size=(128, 1, 1),
    )
    if not state_inplace:
        conv_state.copy_(state_buf)
    return out_3d.squeeze(-1) if squeeze_out else out_3d


@lru_cache(maxsize=256)
def _mlx_conv_kernel(static_key, mode):
    import mlx.core as mx

    cfg = dict(static_key)
    kernel_name = f"causal_conv1d_{mode}"
    header_base, raw_body = kernel_source(cfg, kernel_name=kernel_name)
    header = header_base + _MLX_WRITE_VIEWS + _KAHAN_HELPER
    if mode == "fwd":
        ins, outs, dyn = _CONV_FWD_INPUTS, _CONV_FWD_OUTPUTS, _CONV_FWD_DYN
    elif mode == "bwd":
        ins, outs, dyn = _CONV_BWD_INPUTS, _CONV_BWD_OUTPUTS, _CONV_BWD_DYN
    else:
        ins, outs, dyn = _CONV_UPD_MLX_INPUTS, _CONV_UPD_MLX_OUTPUTS, _CONV_UPD_DYN
    out_names = [name + "_out" for name in outs]
    prelude = (
        "const uint "
        + ", ".join(f"{name} = ShapeParams[{i}]" for i, name in enumerate(dyn))
        + ";\n"
    )
    prelude += "\n".join(f"auto {name} = ssd_mlx_out({name}_out);" for name in outs) + "\n"
    return mx.fast.metal_kernel(
        name=f"ssd_mlx_{kernel_name}",
        input_names=[*ins, "ShapeParams"],
        output_names=out_names,
        header=header,
        source=prelude + raw_body,
        compile_options={"math_mode": "safe"},
    )


def mlx_causal_conv1d(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    activation=None,
):
    import mlx.core as mx

    act_code = _parse_activation(activation)
    codes = _mlx_type_codes()
    for name, val in {
        "x": x,
        "weight": weight,
        "bias": bias,
        "initial_states": initial_states,
    }.items():
        if val is not None and val.dtype not in codes:
            raise NotImplementedError(
                f"MLX Metal causal_conv1d {name} requires float32, float16 or bfloat16"
            )
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("x must have shape [batch, dim, seqlen] with batch >= 1 and dim >= 1")
    bs, d_dim, seqlen = x.shape
    w_orig_shape = tuple(weight.shape)
    width = _normalize_weight_shape(w_orig_shape, d_dim)
    if width > 64:
        raise NotImplementedError("MLX Metal causal_conv1d supports kernel width up to 64")
    if bias is not None and tuple(bias.shape) != (d_dim,):
        raise ValueError("bias must have shape [dim]")
    s_init = 0
    if initial_states is not None:
        if initial_states.ndim != 3 or initial_states.shape[:2] != (bs, d_dim):
            raise ValueError("initial_states must have shape [batch, dim, state_len]")
        s_init = initial_states.shape[2]
        if s_init < max(width - 1, 0):
            raise ValueError(f"initial_states width must be at least width - 1 ({width - 1})")
    want_final = bool(return_final_states)
    s_final = (
        (s_init if initial_states is not None else max(width - 1, 0)) if want_final else 0
    )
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

    has_bias = bias is not None
    has_init = initial_states is not None
    has_seq = seq_idx is not None

    if seqlen == 0:
        out = mx.zeros((bs, d_dim, 0), dtype=x.dtype)
        if not want_final:
            return out
        if has_init and s_final > 0:
            hist = initial_states.astype(x.dtype)
            if hist.shape[2] >= s_final:
                final_st = hist[:, :, -s_final:]
            else:
                pad = mx.zeros((bs, d_dim, s_final - hist.shape[2]), dtype=x.dtype)
                final_st = mx.concatenate([pad, hist], axis=2)
        else:
            final_st = mx.zeros((bs, d_dim, s_final), dtype=x.dtype)
        return out, final_st

    dummy = mx.zeros((1,), dtype=mx.float32)
    w_2d = weight.reshape(d_dim, width)
    b_arr = bias if has_bias else dummy
    init_arr = initial_states if has_init else dummy
    seq_arr = seq_idx if has_seq else mx.zeros((1,), dtype=mx.int32)
    has_final = want_final and s_final > 0
    fwd_shape_params = mx.array(
        [bs, d_dim, seqlen, s_init, s_final, d_dim * seqlen, seqlen, 1], dtype=mx.uint32
    )
    bwd_shape_params = mx.array(
        [
            bs,
            d_dim,
            seqlen,
            s_init,
            s_final,
            d_dim * seqlen,
            seqlen,
            1,
            d_dim * seqlen,
            seqlen,
            1,
        ],
        dtype=mx.uint32,
    )

    static_cfg = (
        ("W", width),
        ("LAYOUT", 0),
        ("ACT", act_code),
        ("HAS_BIAS", int(has_bias)),
        ("HAS_SEQ", int(has_seq)),
        ("HAS_INIT", int(has_init)),
        ("RETURN_FINAL", int(has_final)),
    )
    fwd_threads = (((seqlen + 127) // 128) * 128, 1, bs * d_dim)
    final_shape = (bs, d_dim, s_final) if has_final else (1,)

    @mx.custom_function
    def _conv_op(x_in, w_in, b_in, init_in):
        return tuple(
            _mlx_conv_kernel(static_cfg, "fwd")(
                inputs=[x_in, w_in, b_in, init_in, seq_arr, fwd_shape_params],
                grid=fwd_threads,
                threadgroup=(128, 1, 1),
                output_shapes=[(bs, d_dim, seqlen), final_shape],
                output_dtypes=[x_in.dtype, x_in.dtype],
            )
        )

    @_conv_op.vjp
    def _conv_op_vjp(primals, cotangents, _outputs):
        x_in, w_in, b_in, init_in = primals
        dout = cotangents[0] if cotangents[0] is not None else mx.zeros_like(x_in)
        use_df = bool(has_final and len(cotangents) > 1 and cotangents[1] is not None)
        dfinal = (
            cotangents[1].astype(x_in.dtype)
            if use_df
            else mx.zeros((1,), dtype=x_in.dtype)
        )
        bwd_cfg = (*static_cfg[:-1], ("RETURN_FINAL", int(use_df)))
        dx, dinit, dw_part, db_part = _mlx_conv_kernel(bwd_cfg, "bwd")(
            inputs=[x_in, w_in, b_in, init_in, seq_arr, dout, dfinal, bwd_shape_params],
            grid=(128, 1, bs * d_dim),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (bs, d_dim, seqlen),
                (bs, d_dim, s_init) if has_init else (1,),
                (bs, d_dim, width),
                (bs, d_dim) if has_bias else (1,),
            ],
            output_dtypes=[x_in.dtype, init_in.dtype, mx.float32, mx.float32],
        )
        dw = dw_part.sum(axis=0).astype(w_in.dtype)
        db = db_part.sum(axis=0).astype(b_in.dtype) if has_bias else mx.zeros_like(b_in)
        dinit_out = dinit if has_init else mx.zeros_like(init_in)
        return dx, dw, db, dinit_out

    out, final_raw = _conv_op(x, w_2d, b_arr, init_arr)
    if not want_final:
        return out
    final_st = final_raw if s_final > 0 else mx.zeros((bs, d_dim, 0), dtype=x.dtype)
    return out, final_st


def mlx_causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    cache_seqlens=None,
    conv_state_indices=None,
):
    import mlx.core as mx

    act_code = _parse_activation(activation)
    codes = _mlx_type_codes()
    for name, val in {
        "x": x,
        "conv_state": conv_state,
        "weight": weight,
        "bias": bias,
    }.items():
        if val is not None and val.dtype not in codes:
            raise NotImplementedError(
                f"MLX Metal {name} requires float32, float16 or bfloat16"
            )
    if conv_state.ndim != 3 or conv_state.shape[0] < 1 or conv_state.shape[1] < 1:
        raise ValueError("conv_state must have shape [cache_batch, dim, state_len]")
    cache_bs, d_dim, state_len = conv_state.shape

    if x.ndim == 2:
        bs, x_d = x.shape
        t_step, squeeze_out = 1, True
    elif x.ndim == 3:
        bs, x_d, t_step = x.shape
        squeeze_out = False
    else:
        raise ValueError("x must have shape [batch, dim] or [batch, dim, seqlen]")
    if bs < 1 or x_d != d_dim:
        raise ValueError(f"x must have batch >= 1 and dim == {d_dim}")

    width = _normalize_weight_shape(tuple(weight.shape), d_dim)
    if state_len < max(width - 1, 0):
        raise ValueError(f"conv_state length ({state_len}) must be at least width - 1 ({width - 1})")
    if cache_seqlens is not None and state_len < width:
        raise ValueError(f"circular cache_seqlens requires conv_state length >= width ({width})")
    if bias is not None and tuple(bias.shape) != (d_dim,):
        raise ValueError("bias must have shape [dim]")

    dummy_idx = mx.zeros((1,), dtype=mx.int32)
    if cache_seqlens is not None:
        if cache_seqlens.dtype not in {mx.int32, mx.int64} or tuple(cache_seqlens.shape) != (bs,):
            raise ValueError("cache_seqlens must be a 1D int32 or int64 array of shape [batch]")
        cache_seq_arr = (
            cache_seqlens if cache_seqlens.dtype == mx.int32 else cache_seqlens.astype(mx.int32)
        )
    else:
        cache_seq_arr = dummy_idx

    if conv_state_indices is not None:
        if (
            conv_state_indices.dtype not in {mx.int32, mx.int64}
            or tuple(conv_state_indices.shape) != (bs,)
        ):
            raise ValueError("conv_state_indices must be a 1D int32 or int64 array of shape [batch]")
        idx_i32 = (
            conv_state_indices
            if conv_state_indices.dtype == mx.int32
            else conv_state_indices.astype(mx.int32)
        )
        valid = (idx_i32 >= 0) & (idx_i32 < cache_bs)
        safe_idx = mx.where(valid, idx_i32, 0)
        state_in = conv_state[safe_idx]
        run_cache_bs = bs
    else:
        if cache_bs != bs:
            raise ValueError("conv_state batch size must match x when conv_state_indices is None")
        state_in = conv_state
        run_cache_bs = cache_bs

    if t_step == 0:
        return mx.zeros_like(x), conv_state

    dummy = mx.zeros((1,), dtype=mx.float32)
    x_3d = x.reshape(bs, d_dim, t_step)
    w_2d = weight.reshape(d_dim, width)
    b_arr = bias if bias is not None else dummy

    static_cfg = (
        ("W", width),
        ("ACT", act_code),
        ("HAS_BIAS", int(bias is not None)),
        ("HAS_CACHE_SEQLENS", int(cache_seqlens is not None)),
        ("HAS_STATE_IDX", 0),
        ("COPY_STATE_FIRST", int(cache_seqlens is not None)),
    )
    shape_params = mx.array(
        [
            bs,
            run_cache_bs,
            d_dim,
            t_step,
            state_len,
            d_dim * state_len,
            state_len,
            1,
            d_dim * t_step,
            t_step,
            1,
        ],
        dtype=mx.uint32,
    )
    d_grid = ((d_dim + 127) // 128) * 128
    state_rows, out_raw = _mlx_conv_kernel(static_cfg, "update")(
        inputs=[state_in, x_3d, w_2d, b_arr, cache_seq_arr, dummy_idx, shape_params],
        grid=(d_grid, 1, bs),
        threadgroup=(128, 1, 1),
        output_shapes=[state_in.shape, (bs, d_dim, t_step)],
        output_dtypes=[conv_state.dtype, x.dtype],
    )
    out_val = out_raw.squeeze(-1) if squeeze_out else out_raw
    if conv_state_indices is None:
        return out_val, state_rows

    y_mask = valid.reshape((bs,) + (1,) * (out_val.ndim - 1))
    y_out = mx.where(y_mask, out_val, mx.zeros_like(out_val))
    slots = mx.arange(cache_bs, dtype=mx.int32)
    match = slots[:, None] == idx_i32[None, :]
    any_match = mx.any(match, axis=1)
    which_b = mx.argmax(match.astype(mx.int32), axis=1)
    s_mask = any_match.reshape((cache_bs, 1, 1))
    next_state = mx.where(s_mask, state_rows[which_b], conv_state)
    return y_out, next_state

