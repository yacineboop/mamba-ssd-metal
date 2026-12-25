import gc
import json
import math
from contextlib import nullcontext as _nullcontext_dict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mamba_ssd import (
    causal_conv1d as cc_mod,
)
from mamba_ssd import (
    causal_conv1d_fn,
    causal_conv1d_update,
    mamba_chunk_scan_combined,
    mlx_causal_conv1d,
    mlx_causal_conv1d_update,
    mlx_chunk_scan_combined,
    mlx_selective_scan,
    mlx_selective_state_update,
    mlx_ssd_forward,
    selective_scan_fn,
    selective_state_update,
    ssd_forward,
)
from mamba_ssd import (
    selective_scan as ss_mod,
)
from mamba_ssd.baselines import torch_to_mlx
from mamba_ssd.reference import recurrent_ssd


def _mlx_to_double(arr):
    import mlx.core as mx

    return torch.from_numpy(np.array(arr.astype(mx.float32))).double()


def _assert_close_to_fp64(actual_double, ideal_double, storage_dtype):
    tol = max(torch.finfo(storage_dtype).eps, 3e-5)
    torch.testing.assert_close(
        actual_double,
        ideal_double.to(storage_dtype).double(),
        rtol=tol,
        atol=3e-5 if storage_dtype == torch.float32 else tol,
    )


def _reference_selective_scan(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    initial_state=None,
    seq_idx=None,
    dt_limit=(0.0, float("inf")),
):
    bs, d_dim, seqlen = u.shape
    n = A.shape[1]
    u64 = u.double()
    dt64 = delta.double()
    if delta_bias is not None:
        dt64 = dt64 + delta_bias.double()[None, :, None]
    if delta_softplus:
        dt64 = F.softplus(dt64)
    low, high = float(dt_limit[0]), float(dt_limit[1])
    dt64 = torch.where(
        dt64 < low, dt64.new_tensor(low), torch.where(dt64 > high, dt64.new_tensor(high), dt64)
    )
    a64 = A.double()
    b64 = B.double()
    c64 = C.double()

    state = (
        torch.zeros((bs, d_dim, n), dtype=torch.float64, device=u.device)
        if initial_state is None
        else initial_state.double()
    )
    outs = []
    for t in range(seqlen):
        if seq_idx is not None:
            prev = seq_idx[:, t - 1] if t > 0 else torch.zeros_like(seq_idx[:, 0])
            keep = (seq_idx[:, t] == prev)[:, None, None]
            state = torch.where(keep, state, torch.zeros_like(state))
        d_t = dt64[:, :, t]
        u_t = u64[:, :, t]
        if b64.ndim == 2:
            b_t = b64[None, :, :]
        elif b64.ndim == 3:
            b_t = b64[:, None, :, t]
        else:
            g_b = b64.shape[1]
            grp = torch.arange(d_dim, device=u.device) // (d_dim // g_b)
            b_t = b64[:, grp, :, t]
        if c64.ndim == 2:
            c_t = c64[None, :, :]
        elif c64.ndim == 3:
            c_t = c64[:, None, :, t]
        else:
            g_c = c64.shape[1]
            grp = torch.arange(d_dim, device=u.device) // (d_dim // g_c)
            c_t = c64[:, grp, :, t]
        alpha = torch.exp(d_t[:, :, None] * a64[None, :, :])
        state = alpha * state + (d_t * u_t)[:, :, None] * b_t
        y_t = (state * c_t).sum(dim=-1)
        if D is not None:
            y_t = y_t + D.double()[None, :] * u_t
        if z is not None:
            y_t = y_t * F.silu(z[:, :, t].double())
        outs.append(y_t)
    if seqlen == 0:
        y = u64 * 0.0
    else:
        y = torch.stack(outs, dim=-1)
    return y, state


def _reference_causal_conv1d(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    s_final=None,
    activation=None,
):
    bs, d_dim, seqlen = x.shape
    w2d = weight.double().reshape(d_dim, -1)
    width = w2d.shape[1]
    x64 = x.double()
    init64 = None if initial_states is None else initial_states.double()
    s_init = 0 if init64 is None else init64.shape[2]

    outs = []
    for t in range(seqlen):
        cur_seq = None if seq_idx is None else seq_idx[:, t]
        acc = (
            torch.zeros((bs, d_dim), dtype=torch.float64, device=x.device)
            if bias is None
            else bias.double()[None, :].expand(bs, d_dim).clone()
        )
        for k in range(width):
            src_t = t - (width - 1 - k)
            if src_t >= 0:
                val = x64[:, :, src_t]
                if seq_idx is not None:
                    keep = (seq_idx[:, src_t] == cur_seq)[:, None]
                    val = torch.where(keep, val, torch.zeros_like(val))
            elif init64 is not None and s_init + src_t >= 0:
                val = init64[:, :, s_init + src_t]
                if seq_idx is not None:
                    keep = (cur_seq == 0)[:, None]
                    val = torch.where(keep, val, torch.zeros_like(val))
            else:
                val = torch.zeros((bs, d_dim), dtype=torch.float64, device=x.device)
            acc = acc + val * w2d[None, :, k]
        if activation in {"silu", "swish"}:
            acc = F.silu(acc)
        outs.append(acc)
    y = (
        x64 * 0.0
        if seqlen == 0
        else torch.stack(outs, dim=-1)
    )
    if not return_final_states:
        return y
    sf = (s_init if init64 is not None else max(width - 1, 0)) if s_final is None else s_final
    if sf == 0:
        return y, torch.empty((bs, d_dim, 0), dtype=torch.float64, device=x.device)
    end_seq = None if (seq_idx is None or seqlen == 0) else seq_idx[:, seqlen - 1]
    f_cols = []
    for m in range(sf):
        pos = seqlen - (sf - m)
        if pos >= 0:
            col = x64[:, :, pos]
            if end_seq is not None:
                col = torch.where((seq_idx[:, pos] == end_seq)[:, None], col, torch.zeros_like(col))
        elif init64 is not None and s_init + pos >= 0:
            col = init64[:, :, s_init + pos]
            if end_seq is not None:
                col = torch.where((end_seq == 0)[:, None], col, torch.zeros_like(col))
        else:
            col = torch.zeros((bs, d_dim), dtype=torch.float64, device=x.device)
        f_cols.append(col)
    return y, torch.stack(f_cols, dim=-1)


@pytest.mark.parametrize("param_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d_2d", [False, True])
def test_chunk_scan_combined_mixed_precision_parameters_and_varlen(param_dtype, d_2d):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(202612)
    bs, t_len, h, p, g, n = 2, 19, 4, 8, 2, 16
    x = torch.randn(bs, t_len, h, p, generator=gen, dtype=param_dtype)
    dt = (torch.randn(bs, t_len, h, generator=gen, dtype=param_dtype) - 1.5)
    A = -torch.exp(torch.randn(h, generator=gen)).to(param_dtype)
    B = torch.randn(bs, t_len, g, n, generator=gen, dtype=param_dtype)
    C = torch.randn(bs, t_len, g, n, generator=gen, dtype=param_dtype)
    D = torch.randn((h, p) if d_2d else (h,), generator=gen, dtype=param_dtype)
    z = torch.randn(bs, t_len, h, p, generator=gen, dtype=param_dtype)
    dt_bias = torch.randn(h, generator=gen, dtype=param_dtype)
    s0 = torch.randn(bs, h, p, n, generator=gen, dtype=param_dtype)
    dy = torch.randn(bs, t_len, h, p, generator=gen, dtype=param_dtype)
    ds = torch.randn(bs, h, p, n, generator=gen, dtype=param_dtype)

    with pytest.raises(NotImplementedError, match="currently requires FP32"):
        ssd_forward(
            x.to("mps"),
            dt.to("mps"),
            A.to("mps"),
            B.to("mps"),
            C.to("mps"),
            dt_bias=dt_bias.to("mps"),
            algorithm="matrix",
            reduction="deterministic_matrix",
        )
    with pytest.raises(NotImplementedError, match="requires float32"):
        mlx_ssd_forward(
            torch_to_mlx(x),
            torch_to_mlx(dt),
            torch_to_mlx(A),
            torch_to_mlx(B),
            torch_to_mlx(C),
            dt_bias=torch_to_mlx(dt_bias),
            chunk_size=8,
        )

    cpu_tensors = [
        t.double().requires_grad_()
        for t in (x, dt, A, B, C, D, z, dt_bias, s0)
    ]
    y_ref, st_ref = recurrent_ssd(
        cpu_tensors[0],
        cpu_tensors[1],
        cpu_tensors[2],
        cpu_tensors[3],
        cpu_tensors[4],
        D=cpu_tensors[5],
        z=cpu_tensors[6],
        dt_bias=cpu_tensors[7],
        initial_states=cpu_tensors[8],
        dt_softplus=True,
        dt_limit=(0.01, 1.2),
    )
    ref_grads = torch.autograd.grad((y_ref, st_ref), cpu_tensors, (dy.double(), ds.double()))

    gpu_tensors = [
        t.to("mps").requires_grad_()
        for t in (x, dt, A, B, C, D, z, dt_bias, s0)
    ]
    y_mps, st_mps = mamba_chunk_scan_combined(
        gpu_tensors[0],
        gpu_tensors[1],
        gpu_tensors[2],
        gpu_tensors[3],
        gpu_tensors[4],
        chunk_size=8,
        D=gpu_tensors[5],
        z=gpu_tensors[6],
        dt_bias=gpu_tensors[7],
        initial_states=gpu_tensors[8],
        dt_softplus=True,
        dt_limit=(0.01, 1.2),
        return_final_states=True,
        state_dtype=param_dtype,
    )
    assert y_mps.dtype == param_dtype and st_mps.dtype == param_dtype
    mps_grads = torch.autograd.grad((y_mps, st_mps), gpu_tensors, (dy.to("mps"), ds.to("mps")))
    _assert_close_to_fp64(y_mps.detach().cpu().double(), y_ref, param_dtype)
    _assert_close_to_fp64(st_mps.detach().cpu().double(), st_ref, param_dtype)
    for g_act, g_ref in zip(mps_grads, ref_grads):
        assert g_act.dtype == param_dtype
        _assert_close_to_fp64(g_act.detach().cpu().double(), g_ref, param_dtype)

    mx_primals = [torch_to_mlx(t) for t in (x, dt, A, B, C, D, z, dt_bias, s0)]
    mx_sdtype = mx.float16 if param_dtype == torch.float16 else mx.bfloat16

    def mx_fn(*vals):
        return mlx_chunk_scan_combined(
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            chunk_size=8,
            D=vals[5],
            z=vals[6],
            dt_bias=vals[7],
            initial_states=vals[8],
            dt_softplus=True,
            dt_limit=(0.01, 1.2),
            return_final_states=True,
            state_dtype=mx_sdtype,
        )

    (y_mx, st_mx), mx_grads = mx.vjp(mx_fn, mx_primals, [torch_to_mlx(dy), torch_to_mlx(ds)])
    mx.eval(y_mx, st_mx, *mx_grads)
    assert y_mx.dtype == mx_sdtype and st_mx.dtype == mx_sdtype
    _assert_close_to_fp64(_mlx_to_double(y_mx), y_ref, param_dtype)
    _assert_close_to_fp64(_mlx_to_double(st_mx), st_ref, param_dtype)
    for g_mx, g_ref in zip(mx_grads, ref_grads):
        assert g_mx.dtype == mx_sdtype
        _assert_close_to_fp64(_mlx_to_double(g_mx), g_ref, param_dtype)

    cu = torch.tensor([0, 7, t_len], dtype=torch.int32)
    seq = torch.tensor([[0] * 7 + [1] * (t_len - 7)], dtype=torch.int32)
    yv_mps, sv_mps = mamba_chunk_scan_combined(
        x[:1].to("mps"),
        dt[:1].to("mps"),
        A.to("mps"),
        B[:1].to("mps"),
        C[:1].to("mps"),
        chunk_size=8,
        D=D.to("mps"),
        dt_bias=dt_bias.to("mps"),
        initial_states=s0[:1].to("mps"),
        seq_idx=seq.to("mps"),
        cu_seqlens=cu.to("mps"),
        dt_softplus=True,
        return_varlen_states=True,
        state_dtype=param_dtype,
    )
    assert yv_mps.dtype == param_dtype and sv_mps.shape == (2, h, p, n) and sv_mps.dtype == param_dtype

    yv_mx, sv_mx = mlx_chunk_scan_combined(
        torch_to_mlx(x[:1]),
        torch_to_mlx(dt[:1]),
        torch_to_mlx(A),
        torch_to_mlx(B[:1]),
        torch_to_mlx(C[:1]),
        chunk_size=8,
        D=torch_to_mlx(D),
        dt_bias=torch_to_mlx(dt_bias),
        initial_states=torch_to_mlx(s0[:1]),
        seq_idx=torch_to_mlx(seq),
        cu_seqlens=torch_to_mlx(cu),
        dt_softplus=True,
        return_varlen_states=True,
        state_dtype=mx_sdtype,
    )
    mx.eval(yv_mx, sv_mx)
    assert yv_mx.dtype == mx_sdtype and sv_mx.shape == (2, h, p, n) and sv_mx.dtype == mx_sdtype
    y_v0, s_v0 = recurrent_ssd(
        x[:1, :7].double(),
        dt[:1, :7].double(),
        A.double(),
        B[:1, :7].double(),
        C[:1, :7].double(),
        D=D.double(),
        dt_bias=dt_bias.double(),
        initial_states=s0[:1].double(),
        dt_softplus=True,
    )
    y_v1, s_v1 = recurrent_ssd(
        x[:1, 7:].double(),
        dt[:1, 7:].double(),
        A.double(),
        B[:1, 7:].double(),
        C[:1, 7:].double(),
        D=D.double(),
        dt_bias=dt_bias.double(),
        dt_softplus=True,
    )
    yv_ref = torch.cat([y_v0, y_v1], dim=1)
    sv_ref = torch.cat([s_v0, s_v1], dim=0)
    _assert_close_to_fp64(yv_mps.detach().cpu().double(), yv_ref, param_dtype)
    _assert_close_to_fp64(sv_mps.detach().cpu().double(), sv_ref, param_dtype)
    _assert_close_to_fp64(_mlx_to_double(yv_mx), yv_ref, param_dtype)
    _assert_close_to_fp64(_mlx_to_double(sv_mx), sv_ref, param_dtype)


def test_preprocess_prefix_resets_across_packed_sequences_with_extreme_or_nan_dt():
    import mlx.core as mx

    gen = torch.Generator().manual_seed(9988)
    t_len = 16
    seq_idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.int32)
    x = torch.randn(1, t_len, 2, 4, generator=gen)
    dt = torch.full((1, t_len, 2), 0.05)
    dt[:, 0] = float("nan")
    dt[:, 1] = 1e9
    A = torch.tensor([-1.0, -0.5])
    B = torch.randn(1, t_len, 1, 8, generator=gen)
    C = torch.randn(1, t_len, 1, 8, generator=gen)

    y_ref1, st_ref1 = recurrent_ssd(x[:, 4:].double(), dt[:, 4:].double(), A.double(), B[:, 4:].double(), C[:, 4:].double())
    y_mps, st_mps = mamba_chunk_scan_combined(
        x.to("mps"),
        dt.to("mps"),
        A.to("mps"),
        B.to("mps"),
        C.to("mps"),
        chunk_size=16,
        seq_idx=seq_idx.to("mps"),
        return_final_states=True,
    )
    assert torch.isfinite(y_mps[:, 4:]).all() and torch.isfinite(st_mps).all()
    torch.testing.assert_close(y_mps[:, 4:].cpu().double(), y_ref1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(st_mps.cpu().double(), st_ref1, rtol=1e-6, atol=1e-6)

    y_mx, st_mx = mlx_chunk_scan_combined(
        torch_to_mlx(x),
        torch_to_mlx(dt),
        torch_to_mlx(A),
        torch_to_mlx(B),
        torch_to_mlx(C),
        chunk_size=16,
        seq_idx=torch_to_mlx(seq_idx),
        return_final_states=True,
    )
    mx.eval(y_mx, st_mx)
    torch.testing.assert_close(_mlx_to_double(y_mx[:, 4:]), y_ref1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(_mlx_to_double(st_mx), st_ref1, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seqlen", [0, 1, 17, 128, 129, 260])
@pytest.mark.parametrize("bc_kind", ["const_2d", "var_3d", "var_4d_grouped", "mixed_const_var"])
def test_selective_scan_forward_and_backward_all_modes(dtype, seqlen, bc_kind):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(4000 + seqlen)
    bs, d_dim, n = 2, 12, 8
    u = (torch.randn(bs, d_dim, seqlen, generator=gen) * 0.5).to(dtype)
    delta = (torch.randn(bs, d_dim, seqlen, generator=gen) - 1.5).to(dtype)
    A = (-torch.exp(torch.randn(d_dim, n, generator=gen) * 0.5)).to(dtype)
    if bc_kind == "const_2d":
        B = (torch.randn(d_dim, n, generator=gen) * 0.3).to(dtype)
        C = (torch.randn(d_dim, n, generator=gen) * 0.3).to(dtype)
    elif bc_kind == "var_3d":
        B = (torch.randn(bs, n, seqlen, generator=gen) * 0.3).to(dtype)
        C = (torch.randn(bs, n, seqlen, generator=gen) * 0.3).to(dtype)
    elif bc_kind == "var_4d_grouped":
        B = (torch.randn(bs, 3, n, seqlen, generator=gen) * 0.3).to(dtype)
        C = (torch.randn(bs, 4, n, seqlen, generator=gen) * 0.3).to(dtype)
    else:
        B = (torch.randn(d_dim, n, generator=gen) * 0.3).to(dtype)
        C = (torch.randn(bs, 3, n, seqlen, generator=gen) * 0.3).to(dtype)

    D = torch.randn(d_dim, generator=gen, dtype=dtype)
    z = (torch.randn(bs, d_dim, seqlen, generator=gen) * 0.5).to(dtype)
    bias = torch.randn(d_dim, generator=gen, dtype=dtype)
    s0 = (torch.randn(bs, d_dim, n, generator=gen) * 0.2).to(dtype)
    dout = (torch.randn(bs, d_dim, seqlen, generator=gen) * 0.4).to(dtype)
    ds = torch.randn(bs, d_dim, n, generator=gen, dtype=torch.float32) * 0.4

    cpu_args = [t.double().requires_grad_() for t in (u, delta, A, B, C, D, z, bias, s0)]
    y_ref, st_ref = _reference_selective_scan(
        cpu_args[0],
        cpu_args[1],
        cpu_args[2],
        cpu_args[3],
        cpu_args[4],
        D=cpu_args[5],
        z=cpu_args[6],
        delta_bias=cpu_args[7],
        delta_softplus=True,
        initial_state=cpu_args[8],
    )
    ref_grads = torch.autograd.grad(
        (y_ref, st_ref), cpu_args, (dout.double(), ds.double()), allow_unused=True
    )

    gpu_args = [t.to("mps").requires_grad_() for t in (u, delta, A, B, C, D, z, bias, s0)]
    y_mps, st_mps = selective_scan_fn(
        gpu_args[0],
        gpu_args[1],
        gpu_args[2],
        gpu_args[3],
        gpu_args[4],
        D=gpu_args[5],
        z=gpu_args[6],
        delta_bias=gpu_args[7],
        delta_softplus=True,
        return_last_state=True,
        initial_state=gpu_args[8],
    )
    assert y_mps.dtype == dtype and st_mps.dtype == torch.float32
    mps_grads = torch.autograd.grad((y_mps, st_mps), gpu_args, (dout.to("mps"), ds.to("mps")))
    if seqlen > 0:
        _assert_close_to_fp64(y_mps.detach().cpu().double(), y_ref, dtype)
    _assert_close_to_fp64(st_mps.detach().cpu().double(), st_ref, torch.float32)
    for g_act, g_ref, orig in zip(mps_grads, ref_grads, (u, delta, A, B, C, D, z, bias, s0)):
        assert g_act.dtype == orig.dtype
        target = torch.zeros_like(orig, dtype=torch.float64) if g_ref is None else g_ref
        if target.numel() > 0:
            _assert_close_to_fp64(g_act.detach().cpu().double(), target, orig.dtype)

    if seqlen > 0:
        mx_primals = [torch_to_mlx(t) for t in (u, delta, A, B, C, D, z, bias, s0)]

        def mx_fn(*vals):
            return mlx_selective_scan(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                D=vals[5],
                z=vals[6],
                delta_bias=vals[7],
                delta_softplus=True,
                return_last_state=True,
                initial_state=vals[8],
            )

        (y_mx, st_mx), mx_grads = mx.vjp(
            mx_fn, mx_primals, [torch_to_mlx(dout), torch_to_mlx(ds)]
        )
        mx.eval(y_mx, st_mx, *mx_grads)
        _assert_close_to_fp64(_mlx_to_double(y_mx), y_ref, dtype)
        _assert_close_to_fp64(_mlx_to_double(st_mx), st_ref, torch.float32)
        for g_mx, g_ref, orig in zip(mx_grads, ref_grads, (u, delta, A, B, C, D, z, bias, s0)):
            assert g_mx.dtype == torch_to_mlx(orig).dtype
            _assert_close_to_fp64(_mlx_to_double(g_mx), g_ref, orig.dtype)


def test_selective_scan_packed_seq_idx_nan_isolation_and_multi_slice_scratch(monkeypatch):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(7171)
    bs, d_dim, n, seqlen = 1, 8, 6, 140
    seq_list = [0] * 5 + [1] * 125 + [2] * 10
    seq_idx = torch.tensor([seq_list], dtype=torch.int32)
    u = torch.randn(bs, d_dim, seqlen, generator=gen) * 0.4
    delta = torch.randn(bs, d_dim, seqlen, generator=gen) - 1.5
    A = -torch.exp(torch.randn(d_dim, n, generator=gen) * 0.3)
    B = torch.randn(bs, 2, n, seqlen, generator=gen) * 0.4
    C = torch.randn(bs, 2, n, seqlen, generator=gen) * 0.4
    s0 = torch.randn(bs, d_dim, n, generator=gen)

    u_nan = u.clone()
    u_nan[:, :, 0] = float("nan")
    y_mps, st_mps = selective_scan_fn(
        u_nan.to("mps"),
        delta.to("mps"),
        A.to("mps"),
        B.to("mps"),
        C.to("mps"),
        delta_softplus=True,
        return_last_state=True,
        initial_state=s0.to("mps"),
        seq_idx=seq_idx.to("mps"),
    )
    assert torch.isfinite(y_mps[:, :, 5:]).all() and torch.isfinite(st_mps).all()

    y_mx, st_mx = mlx_selective_scan(
        torch_to_mlx(u_nan),
        torch_to_mlx(delta),
        torch_to_mlx(A),
        torch_to_mlx(B),
        torch_to_mlx(C),
        delta_softplus=True,
        return_last_state=True,
        initial_state=torch_to_mlx(s0),
        seq_idx=torch_to_mlx(seq_idx),
    )
    mx.eval(y_mx, st_mx)
    assert bool(mx.all(mx.isfinite(y_mx[:, :, 5:]))) and bool(mx.all(mx.isfinite(st_mx)))

    gpu_args = [t.to("mps").requires_grad_() for t in (u, delta, A, B, C, s0)]
    y_ok, st_ok = selective_scan_fn(
        gpu_args[0],
        gpu_args[1],
        gpu_args[2],
        gpu_args[3],
        gpu_args[4],
        delta_softplus=True,
        return_last_state=True,
        initial_state=gpu_args[5],
        seq_idx=seq_idx.to("mps"),
    )
    dout_nan = torch.ones_like(y_ok)
    dout_nan[:, :, 135] = float("nan")
    du, ddt, _da, db, dc, ds0 = torch.autograd.grad(
        (y_ok, st_ok), gpu_args, (dout_nan, torch.zeros_like(st_ok)), retain_graph=True
    )
    assert torch.isfinite(du[:, :, :130]).all()
    assert torch.isfinite(ddt[:, :, :130]).all()
    assert torch.isfinite(db[:, :, :, :130]).all()
    assert torch.isfinite(dc[:, :, :, :130]).all()
    assert torch.isfinite(ds0).all()

    dout_clean = torch.randn_like(y_ok)
    ds_clean = torch.randn_like(st_ok)
    single_grads = torch.autograd.grad((y_ok, st_ok), gpu_args, (dout_clean, ds_clean), retain_graph=True)
    monkeypatch.setattr(ss_mod, "_MAX_SCRATCH_FLOATS", 2000)
    sliced_grads = torch.autograd.grad((y_ok, st_ok), gpu_args, (dout_clean, ds_clean))
    for g1, g2 in zip(single_grads, sliced_grads):
        torch.testing.assert_close(g1, g2, rtol=1e-6, atol=1e-6)


def test_selective_scan_matches_chunk_scan_combined_and_mx_compile():
    import mlx.core as mx

    gen = torch.Generator().manual_seed(5150)
    bs, t_len, h, p, g, n = 2, 37, 4, 8, 2, 16
    d_dim = h * p
    x = torch.randn(bs, t_len, h, p, generator=gen)
    dt = torch.randn(bs, t_len, h, generator=gen) - 1.5
    A = -torch.exp(torch.randn(h, generator=gen) * 0.4)
    B = torch.randn(bs, t_len, g, n, generator=gen)
    C = torch.randn(bs, t_len, g, n, generator=gen)
    D = torch.randn(h, generator=gen)
    z = torch.randn(bs, t_len, h, p, generator=gen)
    bias = torch.randn(h, generator=gen)

    y_ssd, st_ssd = mamba_chunk_scan_combined(
        x.to("mps"),
        dt.to("mps"),
        A.to("mps"),
        B.to("mps"),
        C.to("mps"),
        chunk_size=16,
        D=D.to("mps"),
        z=z.to("mps"),
        dt_bias=bias.to("mps"),
        dt_softplus=True,
        return_final_states=True,
    )

    u_m1 = x.permute(0, 2, 3, 1).reshape(bs, d_dim, t_len)
    dt_m1 = dt.unsqueeze(-1).expand(bs, t_len, h, p).permute(0, 2, 3, 1).reshape(bs, d_dim, t_len)
    a_m1 = A.view(h, 1, 1).expand(h, p, n).reshape(d_dim, n)
    b_m1 = B.permute(0, 2, 3, 1)
    c_m1 = C.permute(0, 2, 3, 1)
    d_m1 = D.view(h, 1).expand(h, p).reshape(d_dim)
    z_m1 = z.permute(0, 2, 3, 1).reshape(bs, d_dim, t_len)
    bias_m1 = bias.view(h, 1).expand(h, p).reshape(d_dim)

    y_ss, st_ss = selective_scan_fn(
        u_m1.to("mps"),
        dt_m1.to("mps"),
        a_m1.to("mps"),
        b_m1.to("mps"),
        c_m1.to("mps"),
        D=d_m1.to("mps"),
        z=z_m1.to("mps"),
        delta_bias=bias_m1.to("mps"),
        delta_softplus=True,
        return_last_state=True,
    )
    y_ss_4d = y_ss.reshape(bs, h, p, t_len).permute(0, 3, 1, 2)
    st_ss_4d = st_ss.reshape(bs, h, p, n)
    torch.testing.assert_close(y_ss_4d.cpu(), y_ssd.cpu(), rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(st_ss_4d.cpu(), st_ssd.cpu(), rtol=3e-5, atol=3e-5)

    u_w = torch.randn(1, d_dim, 16, device="mps", requires_grad=True)
    dt_w = torch.randn(1, d_dim, 16, device="mps", requires_grad=True)
    b_w = torch.randn(1, g, n, 16, device="mps", requires_grad=True)
    c_w = torch.randn(1, g, n, 16, device="mps", requires_grad=True)
    z_w = torch.randn(1, d_dim, 16, device="mps", requires_grad=True)
    yw, sw = selective_scan_fn(
        u_w,
        dt_w,
        a_m1.to("mps"),
        b_w,
        c_w,
        D=d_m1.to("mps"),
        z=z_w,
        delta_bias=bias_m1.to("mps"),
        delta_softplus=True,
        return_last_state=True,
    )
    (yw.sum() + sw.sum()).backward()
    torch.mps.synchronize()

    misses_before = ss_mod._compiled_mps_scan_kernel.cache_info().misses
    for bs_i, d_i, l_i in [(1, d_dim, 19), (3, d_dim * 2, 145), (2, 16, 260)]:
        u_i = torch.randn(bs_i, d_i, l_i, device="mps", requires_grad=True)
        dt_i = torch.randn(bs_i, d_i, l_i, device="mps", requires_grad=True)
        a_i = -torch.exp(torch.randn(d_i, n, device="mps"))
        b_i = torch.randn(bs_i, g, n, l_i, device="mps", requires_grad=True)
        c_i = torch.randn(bs_i, g, n, l_i, device="mps", requires_grad=True)
        d_i_skip = torch.randn(d_i, device="mps")
        z_i = torch.randn(bs_i, d_i, l_i, device="mps", requires_grad=True)
        bias_i = torch.randn(d_i, device="mps")
        yo, so = selective_scan_fn(
            u_i,
            dt_i,
            a_i,
            b_i,
            c_i,
            D=d_i_skip,
            z=z_i,
            delta_bias=bias_i,
            delta_softplus=True,
            return_last_state=True,
        )
        (yo.sum() + so.sum()).backward()
    torch.mps.synchronize()
    assert ss_mod._compiled_mps_scan_kernel.cache_info().misses == misses_before

    mx_u = torch_to_mlx(u_m1)
    mx_dt = torch_to_mlx(dt_m1)
    mx_a = torch_to_mlx(a_m1)
    mx_b = torch_to_mlx(b_m1)
    mx_c = torch_to_mlx(c_m1)

    @mx.compile
    def compiled_grad(u_in, dt_in, a_in, b_in, c_in):
        def loss_fn(uu, dd, aa, bb, cc):
            out = mlx_selective_scan(uu, dd, aa, bb, cc, delta_softplus=True)
            return mx.sum(out)

        return mx.grad(loss_fn, argnums=(0, 1, 2, 3, 4))(u_in, dt_in, a_in, b_in, c_in)

    gs = compiled_grad(mx_u, mx_dt, mx_a, mx_b, mx_c)
    mx.eval(*gs)
    assert all(bool(mx.all(mx.isfinite(g))) for g in gs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seqlen,width", [(0, 4), (1, 4), (3, 4), (17, 3), (133, 4), (25, 1)])
@pytest.mark.parametrize("channel_last", [False, True])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_causal_conv1d_forward_backward_layouts_and_states(
    dtype, seqlen, width, channel_last, activation
):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(8000 + seqlen * 7 + width)
    bs, d_dim = 2, 16
    if channel_last and seqlen > 0:
        x_base = torch.randn(bs, seqlen, d_dim, generator=gen, dtype=dtype)
        x_mps_in = x_base.to("mps").transpose(1, 2)
        x_cpu = x_base.transpose(1, 2).contiguous()
    else:
        x_cpu = torch.randn(bs, d_dim, seqlen, generator=gen, dtype=dtype)
        x_mps_in = x_cpu.to("mps")

    weight = torch.randn(d_dim, width, generator=gen, dtype=dtype) * 0.5
    bias = torch.randn(d_dim, generator=gen, dtype=dtype) * 0.2
    s_init = max(width - 1, 1)
    init_st = torch.randn(bs, d_dim, s_init, generator=gen, dtype=dtype) * 0.3
    dout = torch.randn(bs, d_dim, seqlen, generator=gen, dtype=dtype) * 0.4
    dfinal = torch.randn(bs, d_dim, s_init, generator=gen, dtype=dtype) * 0.4

    cpu_x = x_cpu.double().requires_grad_()
    cpu_w = weight.double().requires_grad_()
    cpu_b = bias.double().requires_grad_()
    cpu_init = init_st.double().requires_grad_()
    y_ref, fst_ref = _reference_causal_conv1d(
        cpu_x,
        cpu_w,
        bias=cpu_b,
        initial_states=cpu_init,
        return_final_states=True,
        activation=activation,
    )
    ref_grads = torch.autograd.grad(
        (y_ref, fst_ref),
        (cpu_x, cpu_w, cpu_b, cpu_init),
        (dout.double(), dfinal.double()),
        allow_unused=True,
    )

    gx = x_mps_in.detach().requires_grad_()
    gw = weight.to("mps").requires_grad_()
    gb = bias.to("mps").requires_grad_()
    ginit = init_st.to("mps").requires_grad_()
    y_mps, fst_mps = causal_conv1d_fn(
        gx,
        gw,
        bias=gb,
        initial_states=ginit,
        return_final_states=True,
        activation=activation,
    )
    if channel_last and seqlen > 1:
        assert y_mps.transpose(1, 2).is_contiguous()
    mps_grads = torch.autograd.grad(
        (y_mps, fst_mps),
        (gx, gw, gb, ginit),
        (dout.to("mps"), dfinal.to("mps")),
    )
    if seqlen > 0:
        _assert_close_to_fp64(y_mps.detach().cpu().double(), y_ref, dtype)
    _assert_close_to_fp64(fst_mps.detach().cpu().double(), fst_ref, dtype)
    for g_act, g_ref, orig in zip(mps_grads, ref_grads, (x_cpu, weight, bias, init_st)):
        assert g_act.dtype == orig.dtype
        target = torch.zeros_like(orig, dtype=torch.float64) if g_ref is None else g_ref
        if target.numel() > 0:
            _assert_close_to_fp64(g_act.detach().cpu().double(), target, orig.dtype)

    if not channel_last and seqlen > 0:
        mx_primals = [torch_to_mlx(t) for t in (x_cpu, weight, bias, init_st)]

        def mx_fn(*vals):
            return mlx_causal_conv1d(
                vals[0],
                vals[1],
                bias=vals[2],
                initial_states=vals[3],
                return_final_states=True,
                activation=activation,
            )

        (y_mx, fst_mx), mx_grads = mx.vjp(
            mx_fn, mx_primals, [torch_to_mlx(dout), torch_to_mlx(dfinal)]
        )
        mx.eval(y_mx, fst_mx, *mx_grads)
        _assert_close_to_fp64(_mlx_to_double(y_mx), y_ref, dtype)
        _assert_close_to_fp64(_mlx_to_double(fst_mx), fst_ref, dtype)
        for g_mx, g_ref, orig in zip(mx_grads, ref_grads, (x_cpu, weight, bias, init_st)):
            assert g_mx.dtype == torch_to_mlx(orig).dtype
            target = torch.zeros_like(orig, dtype=torch.float64) if g_ref is None else g_ref
            _assert_close_to_fp64(_mlx_to_double(g_mx), target, orig.dtype)


def test_causal_conv1d_packed_seq_idx_nan_isolation():
    import mlx.core as mx

    gen = torch.Generator().manual_seed(9191)
    bs, d_dim, seqlen, width = 1, 12, 135, 4
    seq_idx = torch.tensor([[0] * 4 + [1] * 126 + [2] * 5], dtype=torch.int32)
    x = torch.randn(bs, d_dim, seqlen, generator=gen)
    w = torch.randn(d_dim, width, generator=gen)
    b = torch.randn(d_dim, generator=gen)

    x_nan = x.clone()
    x_nan[:, :, 2] = float("nan")
    y_mps = causal_conv1d_fn(
        x_nan.to("mps"), w.to("mps"), bias=b.to("mps"), seq_idx=seq_idx.to("mps"), activation="silu"
    )
    assert torch.isfinite(y_mps[:, :, 4:]).all()
    y_ref = _reference_causal_conv1d(x_nan, w, bias=b, seq_idx=seq_idx, activation="silu")
    torch.testing.assert_close(y_mps[:, :, 4:].cpu().double(), y_ref[:, :, 4:], rtol=3e-5, atol=3e-5)

    y_mx = mlx_causal_conv1d(
        torch_to_mlx(x_nan),
        torch_to_mlx(w),
        bias=torch_to_mlx(b),
        seq_idx=torch_to_mlx(seq_idx),
        activation="silu",
    )
    mx.eval(y_mx)
    assert bool(mx.all(mx.isfinite(y_mx[:, :, 4:])))

    gx = x.to("mps").requires_grad_()
    gw = w.to("mps").requires_grad_()
    gb = b.to("mps").requires_grad_()
    yo = causal_conv1d_fn(gx, gw, bias=gb, seq_idx=seq_idx.to("mps"), activation="silu")
    dy = torch.ones_like(yo)
    dy[:, :, 131] = float("nan")
    (dx,) = torch.autograd.grad(yo, (gx,), dy)
    assert torch.isfinite(dx[:, :, :130]).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mamba1_end_to_end_prefill_matches_autoregressive_conv_and_scan_decode(dtype):
    import mlx.core as mx

    gen = torch.Generator().manual_seed(31337)
    bs, cache_bs, d_dim, n, width, seqlen = 2, 4, 16, 8, 4, 11
    slots = torch.tensor([3, 1], dtype=torch.int32)
    padded_slots = torch.tensor([3, -1, 1], dtype=torch.int32)

    x_raw = (torch.randn(bs, d_dim, seqlen, generator=gen) * 0.5).to(dtype)
    conv_w = (torch.randn(d_dim, width, generator=gen) * 0.4).to(dtype)
    conv_b = (torch.randn(d_dim, generator=gen) * 0.2).to(dtype)
    delta = (torch.randn(bs, d_dim, seqlen, generator=gen) - 1.5).to(dtype)
    A = (-torch.exp(torch.randn(d_dim, n, generator=gen) * 0.3)).to(torch.float32)
    B = (torch.randn(bs, n, seqlen, generator=gen) * 0.4).to(dtype)
    C = (torch.randn(bs, n, seqlen, generator=gen) * 0.4).to(dtype)
    D = (torch.randn(d_dim, generator=gen) * 0.2).to(torch.float32)
    z = (torch.randn(bs, d_dim, seqlen, generator=gen) * 0.5).to(dtype)
    dt_bias = (torch.randn(d_dim, generator=gen) * 0.2).to(dtype)

    conv_init_full = torch.zeros(cache_bs, d_dim, width, dtype=dtype)
    ssm_init_full = torch.zeros(cache_bs, d_dim, n, dtype=torch.float32)

    u_prefill, conv_final = causal_conv1d_fn(
        x_raw.to("mps"),
        conv_w.to("mps"),
        bias=conv_b.to("mps"),
        initial_states=conv_init_full[slots].to("mps"),
        return_final_states=True,
        activation="silu",
    )
    y_prefill, ssm_final = selective_scan_fn(
        u_prefill,
        delta.to("mps"),
        A.to("mps"),
        B.to("mps"),
        C.to("mps"),
        D=D.to("mps"),
        z=z.to("mps"),
        delta_bias=dt_bias.to("mps"),
        delta_softplus=True,
        return_last_state=True,
        initial_state=ssm_init_full[slots].to("mps"),
    )

    conv_cache = conv_init_full.to("mps").clone()
    ssm_cache = ssm_init_full.to("mps").clone()
    conv_ptr = conv_cache.data_ptr()
    ssm_ptr = ssm_cache.data_ptr()
    step_ys = []
    mx_conv_cache = torch_to_mlx(conv_init_full)
    mx_ssm_cache = torch_to_mlx(ssm_init_full)
    mx_step_ys = []

    for t in range(seqlen):
        xt_pad = torch.stack([x_raw[0, :, t], torch.ones_like(x_raw[0, :, t]), x_raw[1, :, t]], dim=0)
        dtt_pad = torch.stack([delta[0, :, t], torch.ones_like(delta[0, :, t]), delta[1, :, t]], dim=0)
        bt_pad = torch.stack([B[0, :, t], torch.ones_like(B[0, :, t]), B[1, :, t]], dim=0)
        ct_pad = torch.stack([C[0, :, t], torch.ones_like(C[0, :, t]), C[1, :, t]], dim=0)
        zt_pad = torch.stack([z[0, :, t], torch.ones_like(z[0, :, t]), z[1, :, t]], dim=0)

        ut = causal_conv1d_update(
            xt_pad.to("mps"),
            conv_cache,
            conv_w.to("mps"),
            bias=conv_b.to("mps"),
            activation="silu",
            conv_state_indices=padded_slots.to("mps"),
        )
        assert conv_cache.data_ptr() == conv_ptr
        assert (ut[1] == 0).all()

        yt = selective_state_update(
            ssm_cache,
            ut,
            dtt_pad.to("mps"),
            A.to("mps"),
            bt_pad.to("mps"),
            ct_pad.to("mps"),
            D=D.to("mps"),
            z=zt_pad.to("mps"),
            dt_bias=dt_bias.to("mps"),
            dt_softplus=True,
            state_batch_indices=padded_slots.to("mps"),
        )
        assert ssm_cache.data_ptr() == ssm_ptr
        assert (yt[1] == 0).all()
        step_ys.append(torch.stack([yt[0], yt[2]], dim=0))

        mx_ut, mx_conv_cache = mlx_causal_conv1d_update(
            torch_to_mlx(xt_pad),
            mx_conv_cache,
            torch_to_mlx(conv_w),
            bias=torch_to_mlx(conv_b),
            activation="silu",
            conv_state_indices=torch_to_mlx(padded_slots),
        )
        mx_yt, mx_ssm_cache = mlx_selective_state_update(
            mx_ssm_cache,
            mx_ut,
            torch_to_mlx(dtt_pad),
            torch_to_mlx(A),
            torch_to_mlx(bt_pad),
            torch_to_mlx(ct_pad),
            D=torch_to_mlx(D),
            z=torch_to_mlx(zt_pad),
            dt_bias=torch_to_mlx(dt_bias),
            dt_softplus=True,
            state_batch_indices=torch_to_mlx(padded_slots),
        )
        mx_step_ys.append(mx.stack([mx_yt[0], mx_yt[2]], axis=0))

    y_decoded = torch.stack(step_ys, dim=-1)
    mx_y_decoded = mx.stack(mx_step_ys, axis=-1)
    mx.eval(mx_y_decoded, mx_conv_cache, mx_ssm_cache)

    tol = 2 * max(torch.finfo(dtype).eps, 3e-5)
    torch.testing.assert_close(y_decoded.float(), y_prefill.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(conv_cache[slots.to("mps")].float(), conv_final.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(ssm_cache[slots.to("mps")], ssm_final, rtol=tol, atol=tol)
    torch.testing.assert_close(_mlx_to_double(mx_y_decoded), y_decoded.cpu().double(), rtol=tol, atol=tol)

    assert (conv_cache[0] == 0).all() and (conv_cache[2] == 0).all()
    assert (ssm_cache[0] == 0).all() and (ssm_cache[2] == 0).all()


def test_causal_conv1d_circular_cache_seqlens_and_dynamic_shader_cache():
    import mlx.core as mx

    gen = torch.Generator().manual_seed(6060)
    bs, d_dim, width, state_len = 2, 16, 4, 6
    w = torch.randn(d_dim, width, generator=gen)
    b = torch.randn(d_dim, generator=gen)
    x_seq = torch.randn(bs, d_dim, 9, generator=gen)

    roll_state = torch.zeros(bs, d_dim, width, device="mps")
    circ_state = torch.zeros(bs, d_dim, state_len, device="mps")
    mx_circ_state = mx.zeros((bs, d_dim, state_len), dtype=mx.float32)

    for t in range(9):
        xt = x_seq[:, :, t].to("mps")
        cs_pos = torch.full((bs,), t, dtype=torch.int32, device="mps")
        y_roll = causal_conv1d_update(xt, roll_state, w.to("mps"), bias=b.to("mps"), activation="silu")
        y_circ = causal_conv1d_update(
            xt,
            circ_state,
            w.to("mps"),
            bias=b.to("mps"),
            activation="silu",
            cache_seqlens=cs_pos,
        )
        y_mx_circ, mx_circ_state = mlx_causal_conv1d_update(
            torch_to_mlx(x_seq[:, :, t]),
            mx_circ_state,
            torch_to_mlx(w),
            bias=torch_to_mlx(b),
            activation="silu",
            cache_seqlens=mx.array([t, t], dtype=mx.int32),
        )
        mx.eval(y_mx_circ, mx_circ_state)
        torch.testing.assert_close(y_circ, y_roll, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(_mlx_to_double(y_mx_circ), y_roll.cpu().double(), rtol=1e-6, atol=1e-6)

    x0 = torch.randn(1, 8, 16, device="mps", requires_grad=True)
    w0 = torch.randn(8, 4, device="mps", requires_grad=True)
    causal_conv1d_fn(x0, w0, activation="silu").sum().backward()
    torch.mps.synchronize()
    misses_before = cc_mod._compiled_mps_conv_kernel.cache_info().misses
    for bs_i, d_i, l_i in [(2, 16, 33), (3, 24, 140)]:
        xi = torch.randn(bs_i, d_i, l_i, device="mps", requires_grad=True)
        wi = torch.randn(d_i, 4, device="mps", requires_grad=True)
        causal_conv1d_fn(xi, wi, activation="silu").sum().backward()
    torch.mps.synchronize()
    assert cc_mod._compiled_mps_conv_kernel.cache_info().misses == misses_before


def test_selective_scan_and_causal_conv1d_error_paths_and_mx_compile_conv():
    import mlx.core as mx

    u = torch.ones(1, 4, 8, device="mps")
    dt = torch.ones(1, 4, 8, device="mps")
    a = -torch.ones(4, 8, device="mps")
    b = torch.ones(1, 8, 8, device="mps")
    c = torch.ones(1, 8, 8, device="mps")

    with pytest.raises(ValueError, match="MPS"):
        selective_scan_fn(u.cpu(), dt.cpu(), a.cpu(), b.cpu(), c.cpu())
    with pytest.raises(NotImplementedError, match="complex"):
        selective_scan_fn(u, dt, torch.ones(4, 8, dtype=torch.complex64, device="mps"), b, c)
    with pytest.raises(NotImplementedError, match="512"):
        selective_scan_fn(
            u,
            dt,
            -torch.ones(4, 513, device="mps"),
            torch.ones(1, 513, 8, device="mps"),
            torch.ones(1, 513, 8, device="mps"),
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        bad_seq = torch.tensor([[0, 1, 0, 1, 1, 1, 2, 2]], dtype=torch.int32, device="mps")
        selective_scan_fn(u, dt, a, b, c, seq_idx=bad_seq)

    with pytest.raises(NotImplementedError, match="64"):
        causal_conv1d_fn(u, torch.ones(4, 65, device="mps"))
    with pytest.raises(RuntimeError, match="in-place"):
        st_req = torch.zeros(1, 4, 4, device="mps", requires_grad=True)
        causal_conv1d_update(torch.ones(1, 4, device="mps"), st_req, torch.ones(4, 4, device="mps"))

    mx_x = mx.ones((2, 8, 17), dtype=mx.bfloat16)
    mx_w = mx.ones((8, 4), dtype=mx.bfloat16) * 0.25
    mx_b = mx.zeros((8,), dtype=mx.bfloat16)

    @mx.compile
    def compiled_conv_grad(xi, wi, bi):
        def loss_fn(xx, ww, bb):
            return mx.sum(mlx_causal_conv1d(xx, ww, bias=bb, activation="silu"))

        return mx.grad(loss_fn, argnums=(0, 1, 2))(xi, wi, bi)

    gx, gw, gb = compiled_conv_grad(mx_x, mx_w, mx_b)
    mx.eval(gx, gw, gb)
    assert gx.dtype == mx.bfloat16 and gw.dtype == mx.bfloat16 and gb.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(gx))) and bool(mx.all(mx.isfinite(gw)))


def test_selective_scan_subnormal_forward_and_backward_preservation():
    import mlx.core as mx

    bs, d_dim, seqlen, n = 2, 4, 33, 8
    u = torch.full((bs, d_dim, seqlen), 1e36, dtype=torch.float32)
    dt = torch.full((bs, d_dim, seqlen), -95.0, dtype=torch.float32)
    A = -torch.ones(d_dim, n, dtype=torch.float32)
    B = torch.ones(bs, n, seqlen, dtype=torch.float32)
    C = torch.ones(bs, n, seqlen, dtype=torch.float32)

    cpu_args = [t.double().requires_grad_() for t in (u, dt, A, B, C)]
    y_ref, st_ref = _reference_selective_scan(
        cpu_args[0], cpu_args[1], cpu_args[2], cpu_args[3], cpu_args[4], delta_softplus=True
    )
    ref_grads = torch.autograd.grad(y_ref.sum() + st_ref.sum(), cpu_args)

    gpu_args = [t.to("mps").requires_grad_() for t in (u, dt, A, B, C)]
    y_mps, st_mps = selective_scan_fn(*gpu_args, delta_softplus=True, return_last_state=True)
    mps_grads = torch.autograd.grad(y_mps.sum() + st_mps.sum(), gpu_args)

    torch.testing.assert_close(y_mps.detach().cpu().double(), y_ref.detach(), rtol=1e-4, atol=0.0)
    torch.testing.assert_close(st_mps.detach().cpu().double(), st_ref.detach(), rtol=1e-4, atol=0.0)
    for name, ga, gr in zip(("u", "dt", "A", "B", "C"), mps_grads, ref_grads):
        rtol = 2e-2 if name == "A" else 1e-4
        torch.testing.assert_close(ga.cpu().double(), gr.float().double(), rtol=rtol, atol=0.0)

    mx_args = [torch_to_mlx(t) for t in (u, dt, A, B, C)]
    (y_mx, st_mx), mx_grads = mx.vjp(
        lambda *v: mlx_selective_scan(*v, delta_softplus=True, return_last_state=True),
        mx_args,
        [mx.ones_like(mx_args[0]), mx.ones((bs, d_dim, n), dtype=mx.float32)],
    )
    mx.eval(y_mx, st_mx, *mx_grads)
    torch.testing.assert_close(_mlx_to_double(y_mx), y_ref.detach(), rtol=1e-4, atol=0.0)
    for name, ga, gr in zip(("u", "dt", "A", "B", "C"), mx_grads, ref_grads):
        rtol = 2e-2 if name == "A" else 1e-4
        torch.testing.assert_close(_mlx_to_double(ga), gr.float().double(), rtol=rtol, atol=0.0)

    u_f = torch.ones(1, 2, 8, dtype=torch.float32)
    dt_f = torch.full((1, 2, 8), -95.0, dtype=torch.float32)
    A_f = -torch.ones(2, 4, dtype=torch.float32)
    B_f = torch.ones(1, 4, 8, dtype=torch.float32)
    C_f = torch.full((1, 4, 8), 1e36, dtype=torch.float32)
    yf_ref, _ = _reference_selective_scan(
        u_f.double(), dt_f.double(), A_f.double(), B_f.double(), C_f.double(), delta_softplus=True
    )
    yf_mps = selective_scan_fn(
        u_f.to("mps"), dt_f.to("mps"), A_f.to("mps"), B_f.to("mps"), C_f.to("mps"), delta_softplus=True
    )
    yf_mx = mlx_selective_scan(
        *[torch_to_mlx(t) for t in (u_f, dt_f, A_f, B_f, C_f)], delta_softplus=True
    )
    mx.eval(yf_mx)
    torch.testing.assert_close(yf_mps.cpu().double(), yf_ref, rtol=1e-4, atol=0.0)
    torch.testing.assert_close(_mlx_to_double(yf_mx), yf_ref, rtol=1e-4, atol=0.0)


def test_causal_conv1d_zero_copy_strided_split_views_and_inplace_transposed_update():
    gen = torch.Generator().manual_seed(20261225)
    bs, seqlen, d_inner, conv_dim, nheads, width = 2, 29, 32, 48, 4, 4
    d_proj = d_inner + conv_dim + nheads

    proj = torch.randn(bs, seqlen, d_proj, generator=gen).to("mps").requires_grad_(True)
    _, raw, _ = torch.split(proj, [d_inner, conv_dim, nheads], dim=-1)
    raw_ch = raw.transpose(1, 2)
    assert not raw_ch.is_contiguous() and not raw_ch.transpose(1, 2).is_contiguous()

    weight = torch.randn(conv_dim, width, generator=gen).to("mps").requires_grad_(True)
    bias = torch.randn(conv_dim, generator=gen).to("mps").requires_grad_(True)
    dout = torch.randn(bs, seqlen, conv_dim, generator=gen).to("mps").transpose(1, 2)

    y_split = causal_conv1d_fn(raw_ch, weight, bias=bias, activation="silu")
    assert y_split.transpose(1, 2).is_contiguous()

    raw_contig = raw_ch.detach().contiguous().requires_grad_(True)
    y_contig = causal_conv1d_fn(raw_contig, weight, bias=bias, activation="silu")
    torch.testing.assert_close(y_split, y_contig, rtol=1e-5, atol=1e-5)

    g_proj, gw_s, gb_s = torch.autograd.grad(y_split, (proj, weight, bias), dout)
    gx_c, gw_c, gb_c = torch.autograd.grad(y_contig, (raw_contig, weight, bias), dout.contiguous())
    torch.testing.assert_close(
        g_proj[:, :, d_inner : d_inner + conv_dim].transpose(1, 2), gx_c, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(gw_s, gw_c, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gb_s, gb_c, rtol=1e-5, atol=1e-5)

    xz = torch.randn(bs, 2 * conv_dim, seqlen, generator=gen).to("mps").requires_grad_(True)
    x_m1, _ = xz.chunk(2, dim=1)
    assert not x_m1.is_contiguous() and x_m1.stride(2) == 1
    y_m1 = causal_conv1d_fn(x_m1, weight, bias=bias, activation="silu")
    assert y_m1.is_contiguous()
    x_m1_c = x_m1.detach().contiguous().requires_grad_(True)
    y_m1_c = causal_conv1d_fn(x_m1_c, weight, bias=bias, activation="silu")
    torch.testing.assert_close(y_m1, y_m1_c, rtol=1e-5, atol=1e-5)

    base_x = torch.randn(4, 12, 20, generator=gen).to("mps")
    sub_x = base_x[::2, ::2, ::2].detach().requires_grad_(True)
    f_base = torch.zeros(4, 12, 6, device="mps")
    f_sub = f_base[::2, ::2, ::2]
    assert not f_sub.is_contiguous()
    y_sub, f_ret = causal_conv1d_fn(
        sub_x, weight[:6], return_final_states=True, final_states_out=f_sub, activation="silu"
    )
    assert f_ret.data_ptr() == f_sub.data_ptr()
    torch.testing.assert_close(f_sub, sub_x.detach()[:, :, -3:])
    (y_sub.sum() + f_ret.sum()).backward()
    assert sub_x.grad.shape == (2, 6, 10)

    cache_bs = 4
    conv_st = torch.zeros(cache_bs, width, conv_dim, device="mps").transpose(1, 2)
    assert not conv_st.is_contiguous()
    ptr = conv_st.data_ptr()
    x_multi = torch.randn(2, conv_dim, 7, generator=gen).to("mps")
    slots = torch.tensor([2, -1], dtype=torch.int32, device="mps")
    y_upd = causal_conv1d_update(
        x_multi, conv_st, weight, bias=bias, activation="silu", conv_state_indices=slots
    )
    assert conv_st.data_ptr() == ptr
    assert (y_upd[1] == 0).all()
    assert (conv_st[0] == 0).all() and (conv_st[1] == 0).all() and (conv_st[3] == 0).all()
    y_fn_ref, st_fn_ref = causal_conv1d_fn(
        x_multi[:1],
        weight,
        bias=bias,
        initial_states=torch.zeros(1, conv_dim, width, device="mps"),
        return_final_states=True,
        activation="silu",
    )
    torch.testing.assert_close(y_upd[:1], y_fn_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(conv_st[2:3], st_fn_ref, rtol=1e-5, atol=1e-5)


def test_ceiling_dstate_chunk_boundary_nan_resets_and_grouped_bc_buckets():
    import mlx.core as mx

    gen = torch.Generator().manual_seed(424242)

    n_big = 511
    u_b = (torch.randn(1, 2, 260, generator=gen) * 0.2).to(torch.bfloat16)
    dt_b = (torch.randn(1, 2, 260, generator=gen) - 1.5).to(torch.bfloat16)
    A_b = -torch.exp(torch.randn(2, n_big, generator=gen) * 0.2)
    B_b = (torch.randn(1, n_big, 260, generator=gen) * 0.1).to(torch.bfloat16)
    C_b = (torch.randn(1, n_big, 260, generator=gen) * 0.1).to(torch.bfloat16)
    gu, gdt, gA, gB, gC = [t.to("mps").requires_grad_(True) for t in (u_b, dt_b, A_b, B_b, C_b)]
    yb, sb = selective_scan_fn(gu, gdt, gA, gB, gC, delta_softplus=True, return_last_state=True)
    (yb.float().sum() + sb.sum()).backward()
    assert all(torch.isfinite(t.grad).all() for t in (gu, gdt, gA, gB, gC))

    seq = torch.tensor([[0] * 127 + [1] * 1 + [2] * 128 + [3] * 4], dtype=torch.int32)
    u_r = torch.randn(1, 4, 260, generator=gen)
    dt_r = torch.randn(1, 4, 260, generator=gen) - 1.0
    A_r = -torch.exp(torch.randn(4, 17, generator=gen) * 0.2)
    B_r = torch.randn(1, 17, 260, generator=gen)
    C_r = torch.randn(1, 17, 260, generator=gen)
    z_r = torch.randn(1, 4, 260, generator=gen)
    for t_nan in (50, 140):
        u_r[:, :, t_nan] = float("nan")
        dt_r[:, :, t_nan] = float("nan")
        B_r[:, :, t_nan] = float("nan")
        C_r[:, :, t_nan] = float("nan")
        z_r[:, :, t_nan] = float("nan")
    r_args = [t.to("mps").requires_grad_(True) for t in (u_r, dt_r, A_r, B_r, C_r, z_r)]
    yr, sr = selective_scan_fn(
        r_args[0],
        r_args[1],
        r_args[2],
        r_args[3],
        r_args[4],
        z=r_args[5],
        delta_softplus=True,
        return_last_state=True,
        seq_idx=seq.to("mps"),
    )
    assert torch.isfinite(yr[:, :, 127]).all() and torch.isfinite(yr[:, :, 256:]).all()
    assert torch.isfinite(sr).all()
    dout_r = torch.zeros_like(yr)
    dout_r[:, :, 127] = 1.0
    dout_r[:, :, 256:] = 1.0
    du_r, ddt_r, _da_r, db_r, dc_r, dz_r = torch.autograd.grad(
        (yr, sr), r_args, (dout_r, torch.ones_like(sr))
    )
    for g_t in (du_r, ddt_r, db_r, dc_r, dz_r):
        assert torch.isfinite(g_t[..., 127]).all() and torch.isfinite(g_t[..., 256:]).all()

    seq_m2 = torch.tensor([[0] * 4 + [1] * 16], dtype=torch.int32)
    x_m2 = torch.randn(1, 20, 12, 8, generator=gen)
    dt_m2 = torch.full((1, 20, 12), 0.05)
    dt_m2[:, 0] = float("nan")
    dt_m2[:, 1] = 1e9
    A_m2 = -torch.ones(12)
    B_m2 = torch.randn(1, 20, 1, 16, generator=gen)
    C_m2 = torch.randn(1, 20, 1, 16, generator=gen)
    m2_args = [t.to("mps").requires_grad_(True) for t in (x_m2, dt_m2, A_m2, B_m2, C_m2)]
    ym2, sm2 = mamba_chunk_scan_combined(
        *m2_args, chunk_size=16, seq_idx=seq_m2.to("mps"), return_final_states=True
    )
    dym2 = torch.zeros_like(ym2)
    dym2[:, 4:] = 1.0
    dx_m2, ddt_m2, _da_m2, db_m2, dc_m2 = torch.autograd.grad(
        (ym2, sm2), m2_args, (dym2, torch.ones_like(sm2))
    )
    for g_m2 in (dx_m2, ddt_m2, db_m2, dc_m2):
        assert torch.isfinite(g_m2[:, 4:]).all()

    mx_st = mx.zeros((4, 8, 4), dtype=mx.bfloat16)
    mx_x = mx.ones((2, 8), dtype=mx.bfloat16)
    mx_w = mx.ones((8, 4), dtype=mx.bfloat16) * 0.25
    mx_idx = mx.array([2, -1], dtype=mx.int32)

    @mx.compile
    def compiled_updates(xi, sti, wi, idxi):
        yo, nst = mlx_causal_conv1d_update(xi, sti, wi, activation="silu", conv_state_indices=idxi)
        ssm = mx.zeros((4, 2, 4, 8), dtype=mx.bfloat16)
        ys, nssm = mlx_selective_state_update(
            ssm,
            yo.reshape(2, 2, 4),
            mx.ones((2, 2), dtype=mx.bfloat16),
            -mx.ones((2,), dtype=mx.float32),
            mx.ones((2, 1, 8), dtype=mx.bfloat16),
            mx.ones((2, 1, 8), dtype=mx.bfloat16),
            dt_softplus=True,
            state_batch_indices=idxi,
        )
        return ys, nst, nssm

    ys_c, nst_c, nssm_c = compiled_updates(mx_x, mx_st, mx_w, mx_idx)
    mx.eval(ys_c, nst_c, nssm_c)
    assert bool(mx.all(ys_c[1] == 0)) and bool(mx.all(nst_c[0] == 0)) and bool(mx.all(nssm_c[0] == 0))


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _mlx_pairwise_sum_last(arr):
    import mlx.core as mx

    while arr.shape[-1] > 1:
        w = arr.shape[-1]
        half = w // 2
        left = arr[..., :half] + arr[..., half : 2 * half]
        if w % 2 == 1:
            left = mx.concatenate([left, arr[..., -1:]], axis=-1)
        arr = left
    return mx.squeeze(arr, axis=-1)


def _run_selective_scan_mps_on_m2_fixture(
    inputs, dy, ds, *, dt_softplus, dt_limit, native_dt_dtype=False
):
    x = inputs["x"]
    bs, seqlen, h, p = x.shape
    _, n = inputs["B"].shape[2:]
    d_dim = h * p
    seq_idx = inputs.get("seq_idx")

    u_m1 = x.permute(0, 2, 3, 1).reshape(bs, d_dim, seqlen).contiguous().to("mps").requires_grad_(True)
    dt_src = inputs["dt"]
    dt_f = dt_src if (native_dt_dtype or dt_src.dtype == torch.float32) else dt_src.float()
    dt_m1 = (
        dt_f.unsqueeze(-1)
        .expand(bs, seqlen, h, p)
        .permute(0, 2, 3, 1)
        .reshape(bs, d_dim, seqlen)
        .contiguous()
        .to("mps")
        .requires_grad_(True)
    )
    a_m1 = (
        inputs["A"]
        .view(h, 1, 1)
        .expand(h, p, n)
        .reshape(d_dim, n)
        .contiguous()
        .to("mps")
        .requires_grad_(True)
    )
    b_m1 = inputs["B"].permute(0, 2, 3, 1).contiguous().to("mps").requires_grad_(True)
    c_m1 = inputs["C"].permute(0, 2, 3, 1).contiguous().to("mps").requires_grad_(True)

    primals = [u_m1, dt_m1, a_m1, b_m1, c_m1]
    names = ["x", "dt", "A", "B", "C"]
    d_m1 = None
    if "D" in inputs:
        d_src = inputs["D"]
        d_m1 = (
            (d_src.view(h, 1).expand(h, p) if d_src.ndim == 1 else d_src)
            .reshape(d_dim)
            .contiguous()
            .to("mps")
            .requires_grad_(True)
        )
        primals.append(d_m1)
        names.append("D")
    z_m1 = None
    if "z" in inputs:
        z_m1 = (
            inputs["z"]
            .permute(0, 2, 3, 1)
            .reshape(bs, d_dim, seqlen)
            .contiguous()
            .to("mps")
            .requires_grad_(True)
        )
        primals.append(z_m1)
        names.append("z")
    bias_m1 = None
    if "dt_bias" in inputs:
        bias_m1 = (
            inputs["dt_bias"]
            .view(h, 1)
            .expand(h, p)
            .reshape(d_dim)
            .contiguous()
            .to("mps")
            .requires_grad_(True)
        )
        primals.append(bias_m1)
        names.append("dt_bias")
    s0_m1 = None
    if "initial_states" in inputs:
        s0_m1 = (
            inputs["initial_states"]
            .reshape(bs, d_dim, n)
            .contiguous()
            .to("mps")
            .requires_grad_(True)
        )
        primals.append(s0_m1)
        names.append("initial_states")
    seq_mps = seq_idx.to("mps") if seq_idx is not None else None

    y_m1, st_m1 = selective_scan_fn(
        u_m1,
        dt_m1,
        a_m1,
        b_m1,
        c_m1,
        D=d_m1,
        z=z_m1,
        delta_bias=bias_m1,
        delta_softplus=dt_softplus,
        return_last_state=True,
        initial_state=s0_m1,
        seq_idx=seq_mps,
        dt_limit=dt_limit,
    )
    dy_m1 = dy.to(y_m1.dtype).permute(0, 2, 3, 1).reshape(bs, d_dim, seqlen).contiguous().to("mps")
    ds_m1 = ds.to(st_m1.dtype).reshape(bs, d_dim, n).contiguous().to("mps")
    raw_grads = dict(zip(names, torch.autograd.grad((y_m1, st_m1), primals, (dy_m1, ds_m1))))

    out = {
        "y": y_m1.detach().cpu().reshape(bs, h, p, seqlen).permute(0, 3, 1, 2).contiguous(),
        "final_state": st_m1.detach().cpu().reshape(bs, h, p, n).contiguous(),
        "grad_x": raw_grads["x"].detach().cpu().reshape(bs, h, p, seqlen).permute(0, 3, 1, 2).contiguous(),
        "grad_dt": (
            raw_grads["dt"]
            .detach()
            .cpu()
            .float()
            .reshape(bs, h, p, seqlen)
            .sum(dim=2)
            .permute(0, 2, 1)
            .to(dt_src.dtype)
            .contiguous()
        ),
        "grad_A": raw_grads["A"].detach().cpu().reshape(h, p * n).sum(dim=1).to(inputs["A"].dtype),
        "grad_B": raw_grads["B"].detach().cpu().permute(0, 3, 1, 2).contiguous(),
        "grad_C": raw_grads["C"].detach().cpu().permute(0, 3, 1, 2).contiguous(),
    }
    if "D" in raw_grads:
        gd = raw_grads["D"].detach().cpu().reshape(h, p)
        out["grad_D"] = (gd.sum(dim=1) if inputs["D"].ndim == 1 else gd).to(inputs["D"].dtype)
    if "z" in raw_grads:
        out["grad_z"] = (
            raw_grads["z"].detach().cpu().reshape(bs, h, p, seqlen).permute(0, 3, 1, 2).contiguous()
        )
    if "dt_bias" in raw_grads:
        out["grad_dt_bias"] = (
            raw_grads["dt_bias"].detach().cpu().reshape(h, p).sum(dim=1).to(inputs["dt_bias"].dtype)
        )
    if "initial_states" in raw_grads:
        out["grad_initial_states"] = (
            raw_grads["initial_states"].detach().cpu().reshape(bs, h, p, n).contiguous()
        )
    return out


def _run_selective_scan_mlx_on_m2_fixture(
    inputs, dy, ds, *, dt_softplus, dt_limit, native_dt_dtype=False
):
    import mlx.core as mx

    x = inputs["x"]
    bs, seqlen, h, p = x.shape
    _, n = inputs["B"].shape[2:]
    d_dim = h * p
    seq_idx = inputs.get("seq_idx")
    mx_seq = torch_to_mlx(seq_idx) if seq_idx is not None else None

    u_mx = mx.transpose(torch_to_mlx(x), (0, 2, 3, 1)).reshape(bs, d_dim, seqlen)
    dt_src = inputs["dt"]
    dt_mx_src = torch_to_mlx(dt_src)
    dt_f = (
        dt_mx_src
        if (native_dt_dtype or dt_mx_src.dtype == mx.float32)
        else dt_mx_src.astype(mx.float32)
    )
    dt_mx = mx.transpose(
        mx.broadcast_to(dt_f[:, :, :, None], (bs, seqlen, h, p)), (0, 2, 3, 1)
    ).reshape(bs, d_dim, seqlen)
    a_mx = mx.broadcast_to(torch_to_mlx(inputs["A"]).reshape(h, 1, 1), (h, p, n)).reshape(d_dim, n)
    b_mx = mx.transpose(torch_to_mlx(inputs["B"]), (0, 2, 3, 1))
    c_mx = mx.transpose(torch_to_mlx(inputs["C"]), (0, 2, 3, 1))

    primals = [u_mx, dt_mx, a_mx, b_mx, c_mx]
    names = ["x", "dt", "A", "B", "C"]
    if "D" in inputs:
        d_src = torch_to_mlx(inputs["D"])
        d_mx = (mx.broadcast_to(d_src.reshape(h, 1), (h, p)) if d_src.ndim == 1 else d_src).reshape(
            d_dim
        )
        primals.append(d_mx)
        names.append("D")
    if "z" in inputs:
        primals.append(
            mx.transpose(torch_to_mlx(inputs["z"]), (0, 2, 3, 1)).reshape(bs, d_dim, seqlen)
        )
        names.append("z")
    if "dt_bias" in inputs:
        primals.append(
            mx.broadcast_to(torch_to_mlx(inputs["dt_bias"]).reshape(h, 1), (h, p)).reshape(d_dim)
        )
        names.append("dt_bias")
    if "initial_states" in inputs:
        primals.append(torch_to_mlx(inputs["initial_states"]).reshape(bs, d_dim, n))
        names.append("initial_states")

    def fwd_fn(*vals):
        kw = dict(zip(names, vals))
        return mlx_selective_scan(
            kw["x"],
            kw["dt"],
            kw["A"],
            kw["B"],
            kw["C"],
            D=kw.get("D"),
            z=kw.get("z"),
            delta_bias=kw.get("dt_bias"),
            delta_softplus=dt_softplus,
            return_last_state=True,
            initial_state=kw.get("initial_states"),
            seq_idx=mx_seq,
            dt_limit=dt_limit,
        )

    dy_mx = mx.transpose(torch_to_mlx(dy.to(x.dtype)), (0, 2, 3, 1)).reshape(bs, d_dim, seqlen)
    ds_mx = torch_to_mlx(ds.to(torch.float32)).reshape(bs, d_dim, n)
    (y_m1, st_m1), grad_list = mx.vjp(fwd_fn, primals, [dy_mx, ds_mx])
    raw_grads = dict(zip(names, grad_list))

    res_mx = {
        "y": mx.transpose(y_m1.reshape(bs, h, p, seqlen), (0, 3, 1, 2)),
        "final_state": st_m1.reshape(bs, h, p, n),
        "grad_x": mx.transpose(raw_grads["x"].reshape(bs, h, p, seqlen), (0, 3, 1, 2)),
        "grad_dt": mx.transpose(
            _mlx_pairwise_sum_last(
                mx.transpose(
                    raw_grads["dt"].astype(mx.float32).reshape(bs, h, p, seqlen), (0, 1, 3, 2)
                )
            ),
            (0, 2, 1),
        ).astype(dt_mx_src.dtype),
        "grad_A": _mlx_pairwise_sum_last(raw_grads["A"].reshape(h, p * n)).astype(
            torch_to_mlx(inputs["A"]).dtype
        ),
        "grad_B": mx.transpose(raw_grads["B"], (0, 3, 1, 2)),
        "grad_C": mx.transpose(raw_grads["C"], (0, 3, 1, 2)),
    }
    if "D" in raw_grads:
        gd = raw_grads["D"].reshape(h, p)
        res_mx["grad_D"] = (_mlx_pairwise_sum_last(gd) if inputs["D"].ndim == 1 else gd).astype(
            torch_to_mlx(inputs["D"]).dtype
        )
    if "z" in raw_grads:
        res_mx["grad_z"] = mx.transpose(raw_grads["z"].reshape(bs, h, p, seqlen), (0, 3, 1, 2))
    if "dt_bias" in raw_grads:
        res_mx["grad_dt_bias"] = _mlx_pairwise_sum_last(
            raw_grads["dt_bias"].reshape(h, p)
        ).astype(torch_to_mlx(inputs["dt_bias"]).dtype)
    if "initial_states" in raw_grads:
        res_mx["grad_initial_states"] = raw_grads["initial_states"].reshape(bs, h, p, n)

    mx.eval(*res_mx.values())

    def to_torch(arr):
        logical = str(arr.dtype).removeprefix("mlx.core.")
        return torch.from_numpy(np.array(arr.astype(mx.float32))).to(getattr(torch, logical))

    return {k: to_torch(v) for k, v in res_mx.items()}


def test_selective_scan_dt_limit_inclusive_clamp_and_extreme_primal_subnormal_edges(monkeypatch):
    import mlx.core as mx

    u0 = torch.ones(1, 2, 0, device="mps")
    dt0 = torch.ones(1, 2, 0, device="mps")
    a0 = -torch.ones(2, 4, device="mps")
    b0 = torch.ones(1, 4, 0, device="mps")
    c0 = torch.ones(1, 4, 0, device="mps")
    for bad_lim in [(-0.1, 1.0), (0.8, 0.2), (float("nan"), 1.0), (0.0,)]:
        with pytest.raises(ValueError, match="dt_limit"):
            selective_scan_fn(u0, dt0, a0, b0, c0, dt_limit=bad_lim)
        with pytest.raises(ValueError, match="dt_limit"):
            mlx_selective_scan(
                mx.ones((1, 2, 4)),
                mx.ones((1, 2, 4)),
                -mx.ones((2, 4)),
                mx.ones((1, 4, 4)),
                mx.ones((1, 4, 4)),
                dt_limit=bad_lim,
            )

    for softplus in (False, True):
        dt_vals = (
            torch.tensor([[[-5.0, 0.125, 0.25, 0.75, 5.0]]], dtype=torch.float32)
            if not softplus
            else torch.tensor([[[-10.0, -2.0, -0.5, 0.5, 5.0]]], dtype=torch.float32)
        )
        u_c = torch.ones(1, 1, 5, dtype=torch.float32)
        a_c = torch.tensor([[-0.5]], dtype=torch.float32)
        b_c = torch.ones(1, 1, 5, dtype=torch.float32)
        c_c = torch.ones(1, 1, 5, dtype=torch.float32)
        bias_c = torch.tensor([0.0], dtype=torch.float32)
        lim = (0.125, 0.75)

        cpu_t = [t.double().requires_grad_(True) for t in (u_c, dt_vals, a_c, b_c, c_c, bias_c)]
        yr, sr = _reference_selective_scan(
            cpu_t[0],
            cpu_t[1],
            cpu_t[2],
            cpu_t[3],
            cpu_t[4],
            delta_bias=cpu_t[5],
            delta_softplus=softplus,
            dt_limit=lim,
        )
        ref_gs = torch.autograd.grad(yr.sum() + sr.sum(), cpu_t)

        gpu_t = [t.to("mps").requires_grad_(True) for t in (u_c, dt_vals, a_c, b_c, c_c, bias_c)]
        ym, sm = selective_scan_fn(
            gpu_t[0],
            gpu_t[1],
            gpu_t[2],
            gpu_t[3],
            gpu_t[4],
            delta_bias=gpu_t[5],
            delta_softplus=softplus,
            return_last_state=True,
            dt_limit=lim,
        )
        mps_gs = torch.autograd.grad(ym.sum() + sm.sum(), gpu_t)
        if not softplus:
            assert mps_gs[1][0, 0, 0].item() == 0.0 and mps_gs[1][0, 0, 4].item() == 0.0
            assert mps_gs[1][0, 0, 1].item() != 0.0 and mps_gs[1][0, 0, 3].item() != 0.0
        torch.testing.assert_close(ym.detach().cpu().double(), yr.detach(), rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(sm.detach().cpu().double(), sr.detach(), rtol=3e-5, atol=3e-5)
        for ga, gr in zip(mps_gs, ref_gs):
            torch.testing.assert_close(ga.detach().cpu().double(), gr, rtol=3e-5, atol=3e-5)

        mx_p = [torch_to_mlx(t) for t in (u_c, dt_vals, a_c, b_c, c_c, bias_c)]
        (yx, sx), mx_gs = mx.vjp(
            lambda uu, dd, aa, bb, cc, bi, sp=softplus, lim_v=lim: mlx_selective_scan(
                uu,
                dd,
                aa,
                bb,
                cc,
                delta_bias=bi,
                delta_softplus=sp,
                return_last_state=True,
                dt_limit=lim_v,
            ),
            mx_p,
            [mx.ones_like(mx_p[0]), mx.ones((1, 1, 1), dtype=mx.float32)],
        )
        mx.eval(yx, sx, *mx_gs)
        torch.testing.assert_close(_mlx_to_double(yx), yr.detach(), rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(_mlx_to_double(sx), sr.detach(), rtol=3e-5, atol=3e-5)
        for gx, gr in zip(mx_gs, ref_gs):
            torch.testing.assert_close(_mlx_to_double(gx), gr, rtol=3e-5, atol=3e-5)

    extreme_cases = [
        (0.0, 1e20, 1e20, 0.0, 0.0, 0.0, 1e-37),
        (0.0, 0.0, 0.0, 0.0, -10.0, 1e38, 1e-37),
        (10.0, 0.0, 0.0, 0.0, 0.0, 1e38, 1e-37),
        (10.0, 0.0, 1e38, 0.0, 0.0, 0.0, 1e-37),
        (10.0, 0.0, 0.0, 0.0, -1.0, 1.0, 1e38),
    ]
    for dt_v, u_v, b_v, c_v, a_v, s_v, ds_v in extreme_cases:
        tensors_cpu = [
            torch.tensor([[[u_v]]], dtype=torch.float32),
            torch.tensor([[[dt_v]]], dtype=torch.float32),
            torch.tensor([[a_v]], dtype=torch.float32),
            torch.tensor([[[b_v]]], dtype=torch.float32),
            torch.tensor([[[c_v]]], dtype=torch.float32),
            torch.tensor([[[s_v]]], dtype=torch.float32),
        ]
        f64 = [t.double().requires_grad_(True) for t in tensors_cpu]
        _, s_ref = _reference_selective_scan(
            f64[0], f64[1], f64[2], f64[3], f64[4], initial_state=f64[5]
        )
        ds_ref = torch.full_like(s_ref, float(torch.tensor(ds_v, dtype=torch.float32).item()))
        exp_g = torch.autograd.grad(s_ref, f64, ds_ref, allow_unused=True)

        gmps = [t.to("mps").requires_grad_(True) for t in tensors_cpu]
        _, s_mps = selective_scan_fn(
            gmps[0], gmps[1], gmps[2], gmps[3], gmps[4], initial_state=gmps[5], return_last_state=True
        )
        act_mps = torch.autograd.grad(s_mps, gmps, torch.full_like(s_mps, ds_v))
        for ga, ge in zip(act_mps, exp_g):
            target = torch.zeros_like(ga.cpu(), dtype=torch.float64) if ge is None else ge
            assert torch.isfinite(ga).all()
            torch.testing.assert_close(ga.cpu().double(), target, rtol=1e-4, atol=1e-4)

        gmlx = [torch_to_mlx(t) for t in tensors_cpu]
        (_, _), act_mlx = mx.vjp(
            lambda uu, dd, aa, bb, cc, ss_: mlx_selective_scan(
                uu, dd, aa, bb, cc, initial_state=ss_, return_last_state=True
            ),
            gmlx,
            [mx.zeros_like(gmlx[0]), mx.full((1, 1, 1), ds_v, dtype=mx.float32)],
        )
        mx.eval(*act_mlx)
        for gx, ge in zip(act_mlx, exp_g):
            target = torch.zeros((1,), dtype=torch.float64) if ge is None else ge
            assert bool(mx.all(mx.isfinite(gx)))
            torch.testing.assert_close(_mlx_to_double(gx).reshape_as(target), target, rtol=1e-4, atol=1e-4)

    expected_sub = torch.exp(torch.tensor(-100.0, dtype=torch.float32)).item()
    assert expected_sub > 0.0
    for seqlen_sub, decay_pos in [(1, 0), (17, 16), (129, 127), (257, 127)]:
        u_s = torch.zeros((1, 1, seqlen_sub), dtype=torch.float32)
        dt_s = torch.zeros((1, 1, seqlen_sub), dtype=torch.float32)
        dt_s[0, 0, decay_pos] = 100.0
        a_s = torch.tensor([[-1.0]], dtype=torch.float32)
        b_s = torch.ones((1, 1, seqlen_sub), dtype=torch.float32)
        c_s = torch.zeros((1, 1, seqlen_sub), dtype=torch.float32)
        c_s[0, 0, -1] = 1e38
        s0_s = torch.tensor([[[1.0]]], dtype=torch.float32)

        gm = [t.to("mps").requires_grad_(True) for t in (u_s, dt_s, a_s, b_s, c_s, s0_s)]
        ym, sm = selective_scan_fn(
            gm[0], gm[1], gm[2], gm[3], gm[4], initial_state=gm[5], return_last_state=True
        )
        gm_grads = torch.autograd.grad(ym.sum() + sm.sum(), gm)
        assert sm.item() == pytest.approx(expected_sub, rel=1e-5)
        assert ym[0, 0, -1].item() == pytest.approx(expected_sub * 1e38, rel=1e-5)
        assert gm_grads[-1].item() == pytest.approx(expected_sub * 1e38, rel=1e-5)

        mx_in = [torch_to_mlx(t) for t in (u_s, dt_s, a_s, b_s, c_s, s0_s)]
        (yx, sx), gx_grads = mx.vjp(
            lambda uu, dd, aa, bb, cc, ss_: mlx_selective_scan(
                uu, dd, aa, bb, cc, initial_state=ss_, return_last_state=True
            ),
            mx_in,
            [mx.ones_like(mx_in[0]), mx.ones_like(mx_in[5])],
        )
        mx.eval(yx, sx, *gx_grads)
        assert float(sx[0, 0, 0].item()) == pytest.approx(expected_sub, rel=1e-5)
        assert float(yx[0, 0, -1].item()) == pytest.approx(expected_sub * 1e38, rel=1e-5)
        assert float(gx_grads[-1][0, 0, 0].item()) == pytest.approx(expected_sub * 1e38, rel=1e-5)

    gen = torch.Generator().manual_seed(20261226)
    for g_val in (2, 8):
        u_sl = torch.randn(1, 8, 140, generator=gen)
        dt_sl = torch.randn(1, 8, 140, generator=gen) - 1.0
        a_sl = -torch.exp(torch.randn(8, 6, generator=gen) * 0.2)
        b_sl = torch.randn(1, g_val, 6, 140, generator=gen)
        c_sl = torch.randn(1, g_val, 6, 140, generator=gen)
        dy_sl = torch.randn(1, 8, 140, generator=gen)
        ds_sl = torch.randn(1, 8, 6, generator=gen)

        mps_t = [t.to("mps").requires_grad_(True) for t in (u_sl, dt_sl, a_sl, b_sl, c_sl)]
        y_full, s_full = selective_scan_fn(*mps_t, delta_softplus=True, return_last_state=True)
        g_full = torch.autograd.grad(
            (y_full, s_full), mps_t, (dy_sl.to("mps"), ds_sl.to("mps")), retain_graph=True
        )
        mx_t = [torch_to_mlx(t) for t in (u_sl, dt_sl, a_sl, b_sl, c_sl)]
        (_, _), gx_full = mx.vjp(
            lambda *v: mlx_selective_scan(*v, delta_softplus=True, return_last_state=True),
            mx_t,
            [torch_to_mlx(dy_sl), torch_to_mlx(ds_sl)],
        )
        mx.eval(*gx_full)

        monkeypatch.setattr(ss_mod, "_MAX_SCRATCH_FLOATS", 700)
        g_sliced = torch.autograd.grad((y_full, s_full), mps_t, (dy_sl.to("mps"), ds_sl.to("mps")))
        (_, _), gx_sliced = mx.vjp(
            lambda *v: mlx_selective_scan(*v, delta_softplus=True, return_last_state=True),
            mx_t,
            [torch_to_mlx(dy_sl), torch_to_mlx(ds_sl)],
        )
        mx.eval(*gx_sliced)
        monkeypatch.undo()

        for gf, gs in zip(g_full, g_sliced):
            torch.testing.assert_close(gs, gf, rtol=1e-5, atol=1e-5)
        for mf, ms in zip(gx_full, gx_sliced):
            torch.testing.assert_close(_mlx_to_double(ms), _mlx_to_double(mf), rtol=1e-5, atol=1e-5)


def test_selective_scan_against_cuda_rtx5090_fp32_fixtures():
    from mamba_ssd.cuda_validation import error_metrics, verified_arrays
    from mamba_ssd.reference import chunked_ssd

    fp32_dir = _PROJECT_ROOT / "fixtures/cuda-rtx5090-20261113"
    budget_file = _PROJECT_ROOT / "results/cuda-fp32-budgets-20261113.json"
    if not (fp32_dir.exists() and budget_file.exists()):
        pytest.skip("CUDA fixture archive not present")
    manifest = json.loads((fp32_dir / "manifest.json").read_text())
    config = json.loads((fp32_dir / "config.json").read_text())
    budgets = json.loads(budget_file.read_text())["metrics"]

    assert len(manifest["rows"]) == 13
    checked_fields = 0
    for row in manifest["rows"]:
        values = verified_arrays(fp32_dir / row["name"], row["fixture"])
        minimal = row["kind"] == "source_minimal"
        regime = "source_minimal" if minimal else "tiny"
        opts = {
            "dt_softplus": not minimal,
            "dt_limit": (0.0, float("inf")) if minimal else tuple(config["dt_limit"]),
        }
        inps_f64 = {
            k.removeprefix("input_"): torch.from_numpy(v).double().requires_grad_(True)
            for k, v in values.items()
            if k.startswith("input_")
        }
        oracle = chunked_ssd if minimal else recurrent_ssd
        y64, s64 = oracle(**inps_f64, **opts)
        g64 = torch.autograd.grad(
            (y64, s64),
            tuple(inps_f64.values()),
            (
                torch.from_numpy(values["cotangent_y"]).double(),
                torch.from_numpy(values["cotangent_final_state"]).double(),
            ),
        )
        expected_fp64 = {
            "y": y64.detach().numpy(),
            "final_state": s64.detach().numpy(),
            **{"grad_" + k: v.detach().numpy() for k, v in zip(inps_f64, g64)},
        }

        inputs = {
            k.removeprefix("input_"): torch.from_numpy(v)
            for k, v in values.items()
            if k.startswith("input_")
        }
        dy = torch.from_numpy(values["cotangent_y"])
        ds = torch.from_numpy(values["cotangent_final_state"])
        mps_res = _run_selective_scan_mps_on_m2_fixture(inputs, dy, ds, **opts)
        mlx_res = _run_selective_scan_mlx_on_m2_fixture(inputs, dy, ds, **opts)

        for backend, res in (("MPS", mps_res), ("MLX", mlx_res)):
            for key, exp_arr in expected_fp64.items():
                act_arr = res[key].numpy()
                cuda_arr = values[key + "_cuda"]
                err_vs_fp64 = error_metrics(act_arr, exp_arr)
                cuda_vs_fp64 = error_metrics(cuda_arr, exp_arr)
                err_vs_cuda = error_metrics(act_arr, cuda_arr)
                budget = budgets[f"{regime}:{key}"]
                assert all(err_vs_fp64[m] <= budget[m] for m in budget), (
                    f"{backend} {row['name']} {key}: {err_vs_fp64} exceeded frozen budget {budget}"
                )
                assert all(
                    err_vs_cuda[m] <= budget[m] + cuda_vs_fp64[m] + 1e-12 for m in budget
                ), f"{backend} {row['name']} {key} vs CUDA: {err_vs_cuda}"
                checked_fields += 1

    assert checked_fields == 278


def test_selective_scan_against_cuda_edge_fixtures():
    from mamba_ssd.cuda_validation import error_metrics, verified_arrays

    edge_dir = _PROJECT_ROOT / "fixtures/cuda-edges-20261113"
    if not edge_dir.exists():
        pytest.skip("CUDA fixture archive not present")
    manifest = json.loads((edge_dir / "manifest.json").read_text())
    assert len(manifest["rows"]) == 8

    checked_fields = 0
    for row in manifest["rows"]:
        values = verified_arrays(edge_dir / row["name"], row["fixture"])
        inputs = {
            k.removeprefix("input_"): torch.from_numpy(v.copy())
            for k, v in values.items()
            if k.startswith("input_")
        }
        dy = torch.from_numpy(values["cotangent_y"])
        ds = torch.from_numpy(values["cotangent_final_state"])
        opts = {
            "dt_softplus": row["operator_kwargs"]["dt_softplus"],
            "dt_limit": (0.0, float("inf")),
        }
        mps_res = _run_selective_scan_mps_on_m2_fixture(inputs, dy, ds, **opts)
        mlx_res = _run_selective_scan_mlx_on_m2_fixture(inputs, dy, ds, **opts)

        for backend, res in (("MPS", mps_res), ("MLX", mlx_res)):
            for key, tensor in res.items():
                act_arr = tensor.numpy()
                cpu32_arr = values[key + "_cpu_fp32"]
                cpu64_arr = values[key + "_cpu_fp64"]
                cuda_arr = values[key + "_cuda"]
                np.testing.assert_allclose(
                    act_arr,
                    cpu32_arr,
                    rtol=3e-5,
                    atol=0,
                    err_msg=f"{backend} {row['name']} {key} vs cpu_fp32",
                )
                if np.all((cuda_arr != 0) == (cpu32_arr != 0)):
                    np.testing.assert_allclose(
                        act_arr,
                        cuda_arr,
                        rtol=3e-5,
                        atol=0,
                        err_msg=f"{backend} {row['name']} {key} vs cuda",
                    )
                metal_vs_64 = error_metrics(act_arr, cpu64_arr)["max_abs"]
                cuda_vs_64 = error_metrics(cuda_arr, cpu64_arr)["max_abs"]
                assert metal_vs_64 <= max(cuda_vs_64, 3e-5 * float(np.max(np.abs(cpu32_arr)))) + 1e-12
                checked_fields += 1

    assert checked_fields == 128


def test_selective_scan_against_cuda_mixed_precision_fixtures():
    import mlx.core as mx

    from mamba_ssd.mixed_validation import load_row, metrics, snapshot
    from mamba_ssd.reference import tiled_ssd_vjp

    mixed_dir = _PROJECT_ROOT / "fixtures/cuda-mixed-stream-20261113-v4"
    budget_file = _PROJECT_ROOT / "results/cuda-mixed-budgets-stream-v4-20261113.json"
    if not (mixed_dir.exists() and budget_file.exists()):
        pytest.skip("CUDA fixture archive not present")
    root, data = snapshot(mixed_dir)
    budgets = json.loads(budget_file.read_text())
    assert len(data["rows"]) == 28

    checked_fields = 0
    for row, cal in zip(data["rows"], budgets["rows"]):
        assert cal["status"] == "calibrated"
        tensors, inputs, _meta, _worker, opts = load_row(root, row)
        eff_dy = tensors["effective_cotangent_y_cuda"]
        eff_ds = tensors["cotangent_final_state"].to(tensors["final_state_cuda"].dtype)
        cuda_tensors = {name: tensors[name + "_cuda"] for name in cal["tensors"]}

        is_huge_56b = row["shape"]["H"] * row["shape"]["P"] >= 16384
        if is_huge_56b:
            assert torch.equal(tensors["cotangent_y"].double(), eff_dy.double())
            assert torch.equal(tensors["cotangent_final_state"].double(), eff_ds.double())
            row_npz_path = (root / row["fixture"]).resolve() / "tensors.npz"
            fp64_refs = None
            del tensors
            gc.collect()
        else:
            row_npz_path = None
            fp64_refs = tiled_ssd_vjp(inputs, eff_dy, eff_ds, head_tile=4, time_block=16, **opts)
            del tensors

        mps_res = _run_selective_scan_mps_on_m2_fixture(inputs, eff_dy, eff_ds, **opts)
        torch.mps.synchronize()
        torch.mps.empty_cache()
        if is_huge_56b:
            gc.collect()

        with (
            np.load(row_npz_path, allow_pickle=False)
            if is_huge_56b
            else _nullcontext_dict(fp64_refs)
        ) as ref_store:
            for name, spec in cal["tensors"].items():
                val = mps_res[name]
                assert str(val.dtype).removeprefix("torch.") == spec["logical_dtype"]
                ref_t = (
                    torch.from_numpy(ref_store[name + "_cpu_fp64"])
                    if is_huge_56b
                    else ref_store[name]
                )
                err = metrics(val, ref_t)
                assert all(err[m] <= spec["budget"][m] for m in err), (
                    f"MPS {row['id']} {name}: {err} exceeded frozen budget {spec['budget']}"
                )
                del ref_t
                vs_cuda = metrics(val, cuda_tensors[name])
                assert all(
                    vs_cuda[m] <= spec["budget"][m] + spec["cuda_error"][m] + 1e-12
                    for m in vs_cuda
                ), f"MPS {row['id']} {name} vs CUDA: {vs_cuda}"
                checked_fields += 1
        del mps_res
        if is_huge_56b:
            gc.collect()

        mlx_res = _run_selective_scan_mlx_on_m2_fixture(inputs, eff_dy, eff_ds, **opts)
        mx.clear_cache()
        with (
            np.load(row_npz_path, allow_pickle=False)
            if is_huge_56b
            else _nullcontext_dict(fp64_refs)
        ) as ref_store:
            for name, spec in cal["tensors"].items():
                val = mlx_res[name]
                assert str(val.dtype).removeprefix("torch.") == spec["logical_dtype"]
                ref_t = (
                    torch.from_numpy(ref_store[name + "_cpu_fp64"])
                    if is_huge_56b
                    else ref_store[name]
                )
                err = metrics(val, ref_t)
                assert all(err[m] <= spec["budget"][m] for m in err), (
                    f"MLX {row['id']} {name}: {err} exceeded frozen budget {spec['budget']}"
                )
                del ref_t
                vs_cuda = metrics(val, cuda_tensors[name])
                assert all(
                    vs_cuda[m] <= spec["budget"][m] + spec["cuda_error"][m] + 1e-12
                    for m in vs_cuda
                ), f"MLX {row['id']} {name} vs CUDA: {vs_cuda}"
                checked_fields += 1

        if row["kind"] == "model_130m" and fp64_refs is not None:
            for backend, runner in (
                ("MPS-native-dt", _run_selective_scan_mps_on_m2_fixture),
                ("MLX-native-dt", _run_selective_scan_mlx_on_m2_fixture),
            ):
                nat_res = runner(inputs, eff_dy, eff_ds, native_dt_dtype=True, **opts)
                for name, spec in cal["tensors"].items():
                    err_n = metrics(nat_res[name], fp64_refs[name])
                    assert all(err_n[m] <= spec["budget"][m] for m in err_n), (
                        f"{backend} {row['id']} {name}: {err_n} exceeded {spec['budget']}"
                    )

        del mlx_res, fp64_refs, cuda_tensors, inputs
        if is_huge_56b:
            gc.collect()

    assert checked_fields == 604


def test_causal_conv1d_against_cuda_block_stage_fixtures():
    import mlx.core as mx

    from mamba_ssd.cuda_validation import error_metrics
    from mamba_ssd.fixtures import load_fixture

    stages_dir = _PROJECT_ROOT / "fixtures/cuda-block-stages-complete-20261113-v1/attempt_004"
    if not stages_dir.exists():
        pytest.skip("CUDA fixture archive not present")
    case_dirs = sorted(d for d in stages_dir.iterdir() if d.is_dir() and d.name.startswith("tiny_"))
    assert len(case_dirs) == 4

    for case_dir in case_dirs:
        tensors, meta = load_fixture(case_dir)
        seqlen = meta["original_row"]["length"]
        x_cuda = tensors["stage_conv_input_cuda"]
        w_cuda = tensors["parameter_4"]
        b_cuda = tensors["parameter_5"]
        gx_cuda = tensors["grad_stage_conv_input_cuda"]
        gw_cuda = tensors["grad_parameter_4_cuda"]
        gb_cuda = tensors["grad_parameter_5_cuda"]

        for activation in (None, "silu"):
            if activation is None:
                y_cuda = tensors["stage_silu_input_cuda"].transpose(1, 2).contiguous()
                dy_cuda = tensors["grad_stage_silu_input_cuda"].transpose(1, 2).contiguous()
            else:
                y_cuda = tensors["stage_silu_output_cuda"].transpose(1, 2).contiguous()
                dy_cuda = tensors["grad_stage_silu_output_cuda"].transpose(1, 2).contiguous()

            x64 = x_cuda.double().requires_grad_(True)
            w64 = w_cuda.double().requires_grad_(True)
            b64 = b_cuda.double().requires_grad_(True)
            y64 = _reference_causal_conv1d(x64, w64, bias=b64, activation=activation)
            assert y64.shape[-1] == seqlen
            gx64, gw64, gb64 = torch.autograd.grad(y64, (x64, w64, b64), dy_cuda.double())
            oracle_map = {"y": y64, "grad_x": gx64, "grad_w": gw64, "grad_b": gb64}
            cuda_map = {"y": y_cuda, "grad_x": gx_cuda, "grad_w": gw_cuda, "grad_b": gb_cuda}

            budgets, cuda_errs = {}, {}
            for name, ref64 in oracle_map.items():
                c_val = cuda_map[name]
                c_err = error_metrics(c_val.double().numpy(), ref64.detach().numpy())
                cuda_errs[name] = c_err
                floor = error_metrics(ref64.detach().to(c_val.dtype).double().numpy(), ref64.detach().numpy())
                min_floor = 1e-7 if c_val.dtype == torch.float32 else 0.0
                budgets[name] = {
                    k: max(floor[k], 2.0 * c_err[k], min_floor) for k in c_err
                }

            for ch_last in (False, True):
                if ch_last:
                    xm = x_cuda.transpose(1, 2).contiguous().to("mps").transpose(1, 2).requires_grad_(True)
                else:
                    xm = x_cuda.to("mps").requires_grad_(True)
                wm = w_cuda.to("mps").requires_grad_(True)
                bm = b_cuda.to("mps").requires_grad_(True)
                ym = causal_conv1d_fn(xm, wm, bias=bm, activation=activation)
                gxm, gwm, gbm = torch.autograd.grad(ym, (xm, wm, bm), dy_cuda.to("mps"))
                mps_map = {
                    "y": ym.detach().cpu(),
                    "grad_x": gxm.detach().cpu(),
                    "grad_w": gwm.detach().cpu(),
                    "grad_b": gbm.detach().cpu(),
                }
                for name, act_t in mps_map.items():
                    assert act_t.dtype == cuda_map[name].dtype
                    assert act_t.shape == cuda_map[name].shape
                    err64 = error_metrics(act_t.double().numpy(), oracle_map[name].detach().numpy())
                    vs_cuda = error_metrics(act_t.double().numpy(), cuda_map[name].double().numpy())
                    assert all(err64[m] <= budgets[name][m] for m in err64), (
                        f"MPS(ch_last={ch_last}, act={activation}) {case_dir.name} {name}: {err64} vs {budgets[name]}"
                    )
                    assert all(
                        vs_cuda[m] <= budgets[name][m] + cuda_errs[name][m] + 1e-12 for m in vs_cuda
                    )

            x_mx, w_mx, b_mx = torch_to_mlx(x_cuda), torch_to_mlx(w_cuda), torch_to_mlx(b_cuda)
            (y_mx,), (gx_mx, gw_mx, gb_mx) = mx.vjp(
                lambda xi, wi, bi, act=activation: mlx_causal_conv1d(
                    xi, wi, bias=bi, activation=act
                ),
                [x_mx, w_mx, b_mx],
                [torch_to_mlx(dy_cuda)],
            )
            mx.eval(y_mx, gx_mx, gw_mx, gb_mx)
            mlx_raw = {"y": y_mx, "grad_x": gx_mx, "grad_w": gw_mx, "grad_b": gb_mx}
            for name, arr in mlx_raw.items():
                logical = str(arr.dtype).removeprefix("mlx.core.")
                act_t = torch.from_numpy(np.array(arr.astype(mx.float32))).to(getattr(torch, logical))
                assert act_t.dtype == cuda_map[name].dtype
                assert act_t.shape == cuda_map[name].shape
                err64 = error_metrics(act_t.double().numpy(), oracle_map[name].detach().numpy())
                vs_cuda = error_metrics(act_t.double().numpy(), cuda_map[name].double().numpy())
                assert all(err64[m] <= budgets[name][m] for m in err64), (
                    f"MLX(act={activation}) {case_dir.name} {name}: {err64} vs {budgets[name]}"
                )
                assert all(
                    vs_cuda[m] <= budgets[name][m] + cuda_errs[name][m] + 1e-12 for m in vs_cuda
                )


def test_selective_scan_and_conv1d_neumaier_multistep_subnormal_and_expanding_edges():
    import mlx.core as mx

    for seqlen, dt_step, a_step in [(29, 1.0, -3.4), (128, 0.78, -1.0), (128, 0.8, -1.0)]:
        u_f = torch.zeros(1, 1, seqlen, dtype=torch.float32)
        dt_f = torch.full((1, 1, seqlen), dt_step, dtype=torch.float32)
        a_f = torch.tensor([[a_step]], dtype=torch.float32)
        b_f = torch.ones(1, 1, seqlen, dtype=torch.float32)
        c_f = torch.zeros(1, 1, seqlen, dtype=torch.float32)
        c_f[0, 0, -1] = 1e38
        s0_f = torch.tensor([[[1.0]]], dtype=torch.float32)
        exp_sub = torch.tensor(math.exp(dt_step * a_step * seqlen), dtype=torch.float32).item()
        assert exp_sub > 0.0
        ulps_tol = 2.0 * 1.401298464324817e-45

        ym, sm = selective_scan_fn(
            u_f.to("mps"),
            dt_f.to("mps"),
            a_f.to("mps"),
            b_f.to("mps"),
            c_f.to("mps"),
            initial_state=s0_f.to("mps"),
            return_last_state=True,
        )
        yx, sx = mlx_selective_scan(
            torch_to_mlx(u_f),
            torch_to_mlx(dt_f),
            torch_to_mlx(a_f),
            torch_to_mlx(b_f),
            torch_to_mlx(c_f),
            initial_state=torch_to_mlx(s0_f),
            return_last_state=True,
        )
        mx.eval(yx, sx)
        assert sm.item() > 0.0 and sx.item() > 0.0
        assert sm.item() == pytest.approx(exp_sub, rel=1e-2, abs=ulps_tol)
        assert sx.item() == pytest.approx(exp_sub, rel=1e-2, abs=ulps_tol)
        assert ym[0, 0, -1].item() == pytest.approx(sm.item() * 1e38, rel=1e-4)
        assert yx[0, 0, -1].item() == pytest.approx(sx.item() * 1e38, rel=1e-4)

        u_b = torch.zeros(1, 1, seqlen, dtype=torch.float32)
        u_b[0, 0, 0] = 1e38
        c_b = torch.zeros(1, 1, seqlen, dtype=torch.float32)
        s0_b = torch.zeros(1, 1, 1, dtype=torch.float32)
        gm = [t.to("mps").requires_grad_(True) for t in (u_b, dt_f, a_f, b_f, c_b, s0_b)]
        _, sm_b = selective_scan_fn(
            gm[0], gm[1], gm[2], gm[3], gm[4], initial_state=gm[5], return_last_state=True
        )
        g_mps = torch.autograd.grad(sm_b, gm, torch.ones_like(sm_b))
        (_, _), g_mlx = mx.vjp(
            lambda *v: mlx_selective_scan(
                v[0], v[1], v[2], v[3], v[4], initial_state=v[5], return_last_state=True
            ),
            [torch_to_mlx(t) for t in (u_b, dt_f, a_f, b_f, c_b, s0_b)],
            [mx.zeros((1, 1, seqlen)), mx.ones((1, 1, 1))],
        )
        mx.eval(*g_mlx)
        exp_psi0 = torch.tensor(
            math.exp(dt_step * a_step * (seqlen - 1)), dtype=torch.float32
        ).item()
        assert g_mps[5].item() > 0.0 and g_mlx[5].item() > 0.0
        assert g_mps[5].item() == pytest.approx(exp_sub, rel=1e-2, abs=ulps_tol)
        assert g_mlx[5].item() == pytest.approx(exp_sub, rel=1e-2, abs=ulps_tol)
        assert g_mps[3][0, 0, 0].item() == pytest.approx(
            exp_psi0 * dt_step * 1e38, rel=2e-2, abs=ulps_tol * 1e38
        )
        assert g_mlx[3][0, 0, 0].item() == pytest.approx(
            exp_psi0 * dt_step * 1e38, rel=2e-2, abs=ulps_tol * 1e38
        )

    l_exp = 20
    y_z, s_z = selective_scan_fn(
        torch.zeros(1, 1, l_exp, device="mps"),
        torch.ones(1, 1, l_exp, device="mps"),
        torch.tensor([[10.0]], device="mps"),
        torch.ones(1, 1, l_exp, device="mps"),
        torch.ones(1, 1, l_exp, device="mps"),
        return_last_state=True,
    )
    yx_z, sx_z = mlx_selective_scan(
        mx.zeros((1, 1, l_exp)),
        mx.ones((1, 1, l_exp)),
        mx.array([[10.0]]),
        mx.ones((1, 1, l_exp)),
        mx.ones((1, 1, l_exp)),
        return_last_state=True,
    )
    mx.eval(yx_z, sx_z)
    assert (y_z == 0).all() and s_z.item() == 0.0
    assert bool(mx.all(yx_z == 0)) and sx_z.item() == 0.0

    seq_exp = torch.tensor([[0] * 12 + [1] * 8], dtype=torch.int32)
    cpu_exp = [
        torch.ones(1, 1, l_exp, dtype=torch.float64, requires_grad=True),
        torch.ones(1, 1, l_exp, dtype=torch.float64, requires_grad=True),
        torch.tensor([[10.0]], dtype=torch.float64, requires_grad=True),
        torch.ones(1, 1, l_exp, dtype=torch.float64, requires_grad=True),
        torch.ones(1, 1, l_exp, dtype=torch.float64, requires_grad=True),
    ]
    y_ref_exp, _ = _reference_selective_scan(*cpu_exp, seq_idx=seq_exp)
    dout_exp = torch.tensor([[[0.0] * 12 + [1.0] * 8]], dtype=torch.float32)
    ref_g_exp = torch.autograd.grad(y_ref_exp, cpu_exp, dout_exp.double())

    mps_exp = [t.detach().float().to("mps").requires_grad_(True) for t in cpu_exp]
    ym_exp = selective_scan_fn(*mps_exp, seq_idx=seq_exp.to("mps"))
    gm_exp = torch.autograd.grad(ym_exp, mps_exp, dout_exp.to("mps"))
    for ga, gr in zip(gm_exp, ref_g_exp):
        assert torch.isfinite(ga).all()
        torch.testing.assert_close(ga.cpu().double(), gr, rtol=1e-4, atol=1e-4)

    mx_exp = [torch_to_mlx(t.detach().float()) for t in cpu_exp]
    (_, _), gx_exp = mx.vjp(
        lambda *v: mlx_selective_scan(
            *v, seq_idx=torch_to_mlx(seq_exp), return_last_state=True
        ),
        mx_exp,
        [torch_to_mlx(dout_exp), mx.zeros((1, 1, 1))],
    )
    mx.eval(*gx_exp)
    for gx, gr in zip(gx_exp, ref_g_exp):
        assert bool(mx.all(mx.isfinite(gx)))
        torch.testing.assert_close(_mlx_to_double(gx), gr, rtol=1e-4, atol=1e-4)

    y_n0 = selective_scan_fn(
        torch.ones(1, 1, 1, device="mps"),
        torch.full((1, 1, 1), 0.5, device="mps"),
        torch.zeros(1, 1, device="mps"),
        torch.ones(1, 1, 1, device="mps"),
        torch.ones(1, 1, 1, device="mps"),
        dt_limit=(-0.0, 0.77),
    )
    yx_n0 = mlx_selective_scan(
        mx.ones((1, 1, 1)),
        mx.full((1, 1, 1), 0.5),
        mx.zeros((1, 1)),
        mx.ones((1, 1, 1)),
        mx.ones((1, 1, 1)),
        dt_limit=(-0.0, 0.77),
    )
    mx.eval(yx_n0)
    assert y_n0.item() == pytest.approx(0.5) and yx_n0.item() == pytest.approx(0.5)

    for use_bias in (False, True):
        dt_sub = torch.tensor([[[0.0, 1e-42, 1e-40, 0.5, 2.0]]], device="mps", requires_grad=True)
        b_mps = torch.tensor([0.0], device="mps", requires_grad=True) if use_bias else None
        y_sl = selective_scan_fn(
            torch.ones(1, 1, 5, device="mps"),
            dt_sub,
            torch.tensor([[-1.0]], device="mps"),
            torch.ones(1, 1, 5, device="mps"),
            torch.ones(1, 1, 5, device="mps"),
            delta_bias=b_mps,
            dt_limit=(1e-40, 1.0),
        )
        (ddt_sl,) = torch.autograd.grad(y_sl.sum(), (dt_sub,))
        assert ddt_sl[0, 0, 0].item() == 0.0 and ddt_sl[0, 0, 1].item() == 0.0
        assert ddt_sl[0, 0, 2].item() > 0.0 and ddt_sl[0, 0, 4].item() == 0.0

        b_mx = mx.array([0.0]) if use_bias else None
        (_, _), (ddt_mx_sl,) = mx.vjp(
            lambda d_in, bi=b_mx: mlx_selective_scan(
                mx.ones((1, 1, 5)),
                d_in,
                mx.array([[-1.0]]),
                mx.ones((1, 1, 5)),
                mx.ones((1, 1, 5)),
                delta_bias=bi,
                dt_limit=(1e-40, 1.0),
                return_last_state=True,
            ),
            [mx.array([[[0.0, 1e-42, 1e-40, 0.5, 2.0]]])],
            [mx.ones((1, 1, 5)), mx.zeros((1, 1, 1))],
        )
        mx.eval(ddt_mx_sl)
        torch.testing.assert_close(_mlx_to_double(ddt_mx_sl), ddt_sl.cpu().double(), rtol=1e-6, atol=1e-6)

    for c_vec in ([4e-8, 1.0], [1.0, 1e8, -1e8]):
        n_c = len(c_vec)
        yc_m = selective_scan_fn(
            torch.ones(1, 1, 1, device="mps"),
            torch.ones(1, 1, 1, device="mps"),
            torch.zeros(1, n_c, device="mps"),
            torch.ones(1, n_c, device="mps"),
            torch.tensor([c_vec], device="mps"),
        )
        yc_x = mlx_selective_scan(
            mx.ones((1, 1, 1)),
            mx.ones((1, 1, 1)),
            mx.zeros((1, n_c)),
            mx.ones((1, n_c)),
            mx.array([c_vec]),
        )
        mx.eval(yc_x)
        assert yc_m.item() == 1.0 and yc_x.item() == 1.0

    u_r = torch.ones(3, 1, 1, device="mps", requires_grad=True)
    dt_r = torch.ones(3, 1, 1, device="mps", requires_grad=True)
    a_r = torch.zeros(1, 1, device="mps", requires_grad=True)
    b_r = torch.ones(1, 1, device="mps", requires_grad=True)
    c_r = torch.ones(1, 1, device="mps", requires_grad=True)
    d_r = torch.ones(1, device="mps", requires_grad=True)
    dy_r = torch.tensor([[[1.0]], [[1e8]], [[-1e8]]], device="mps")
    yr_m = selective_scan_fn(u_r, dt_r, a_r, b_r, c_r, D=d_r)
    _, _, _, db_rm, dc_rm, dd_rm = torch.autograd.grad(
        yr_m, (u_r, dt_r, a_r, b_r, c_r, d_r), dy_r
    )
    assert db_rm.item() == 1.0 and dc_rm.item() == 1.0 and dd_rm.item() == 1.0

    xc = torch.ones(1, 1, 384, device="mps", requires_grad=True)
    wc = torch.ones(1, 1, device="mps", requires_grad=True)
    bc = torch.zeros(1, device="mps", requires_grad=True)
    yc_conv = causal_conv1d_fn(xc, wc, bias=bc)
    for idxs, vals in [((0, 128), (4e-8, 1.0)), ((0, 1, 2), (1.0, 1e8, -1e8)), ((0, 128, 256), (1.0, 1e8, -1e8))]:
        dy_c = torch.zeros(1, 1, 384)
        for ii, vv in zip(idxs, vals):
            dy_c[0, 0, ii] = vv
        _, dw_c, db_c = torch.autograd.grad(yc_conv, (xc, wc, bc), dy_c.to("mps"), retain_graph=True)
        assert dw_c.item() == 1.0 and db_c.item() == 1.0
        (_, ), (_, dw_cx, db_cx) = mx.vjp(
            lambda xi, wi, bi: mlx_causal_conv1d(xi, wi, bias=bi),
            [mx.ones((1, 1, 384)), mx.ones((1, 1)), mx.zeros((1,))],
            [torch_to_mlx(dy_c)],
        )
        mx.eval(dw_cx, db_cx)
        assert dw_cx.item() == 1.0 and db_cx.item() == 1.0

