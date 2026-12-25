import math
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F


@lru_cache(maxsize=128)
def _kernel(rows, width, group, eps):
    header = ("#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n"
              + f"constant uint TOTAL={rows * width},ROWS={rows},WIDTH={width},"
              + f"GROUP={group},GROUPS={width // group};\n"
              + f"constant float EPS={eps:.17e}f;\n")
    body = (Path(__file__).parent / "kernels/gated_norm.metal").read_text()
    return torch.mps.compile_shader(header + body)


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, weight, group, eps):
        ctx.save_for_backward(x, z, weight)
        ctx.group, ctx.eps = group, eps
        rows, width = x.numel() // x.shape[-1], x.shape[-1]
        shader = _kernel(rows, width, group, eps)
        gate = F.silu(z).contiguous()
        value = torch.empty_like(x, memory_format=torch.contiguous_format)
        square, output = torch.empty_like(value), torch.empty_like(value)
        shader.forward_pre(x.contiguous(), gate, value, square,
            threads=(((x.numel() + 255) // 256) * 256, 1, 1), group_size=(256, 1, 1))
        mean = square.reshape(*x.shape[:-1], -1, group).mean(-1, keepdim=True)
        statistic = torch.rsqrt(mean + eps)
        shader.forward_post(value, statistic, weight.contiguous(), output,
            threads=((x.numel() // group) * 32, 1, 1), group_size=(32, 1, 1))
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, incoming):
        x, z, weight = ctx.saved_tensors
        width, rows = x.shape[-1], x.numel() // x.shape[-1]
        flat_x, flat_z = x.contiguous().reshape(rows, width), z.contiguous().reshape(rows, width)
        dy, w = incoming.contiguous().reshape(rows, width), weight.contiguous()
        dx, dz, dw = torch.empty_like(flat_x), torch.empty_like(flat_z), torch.empty_like(w)
        stats = torch.empty((rows * (width // ctx.group), 2), device=x.device, dtype=x.dtype)
        shader = _kernel(rows, width, ctx.group, ctx.eps)
        shader.norm_vjp(flat_x, flat_z, w, dy, dx, dz, stats,
            threads=(rows * (width // ctx.group) * 32, 1, 1), group_size=(32, 1, 1))
        shader.weight_vjp(flat_x, flat_z, dy, stats, dw,
            threads=(((width + 255) // 256) * 256, 1, 1), group_size=(256, 1, 1))
        return dx.reshape(x.shape), dz.reshape(z.shape), dw, None, None


def paired_fp32_gated_norm(x, z, weight, group, eps):
    if z is None:
        raise ValueError("paired_fp32 gated norm requires a gate")
    if x.device.type != "mps" or z.device != x.device or weight.device != x.device:
        raise ValueError("paired_fp32 gated norm requires tensors on the same MPS device")
    if any(t.dtype != torch.float32 for t in (x, z, weight)):
        raise ValueError("paired_fp32 gated norm requires FP32 input, gate and weight")
    if x.ndim < 1 or x.numel() == 0 or x.shape != z.shape or weight.shape != (x.shape[-1],):
        raise ValueError("gated norm requires nonempty matching inputs and a width-sized weight")
    if not isinstance(group, int) or group <= 0 or x.shape[-1] % group:
        raise ValueError("gated norm group must be positive and divide input width")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("gated norm epsilon must be finite and positive")
    if max(x.numel(), (x.numel() // group) * 32) >= 2**32:
        raise NotImplementedError("gated norm Metal dispatch requires fewer than 2**32 offsets")
    return _GatedNorm.apply(x, z, weight, group, eps)

