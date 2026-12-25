from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .dtypes import METAL_TYPES, TYPE_CODES, VIEWS


@lru_cache(maxsize=128)
def _kernel(count, width, code):
    kind = METAL_TYPES[code]
    header = f"constant uint COUNT={count}, WIDTH={width};\n"
    args = f"""device const long* Sorted [[buffer(0)]],
device const long* Order [[buffer(1)]],
device const {kind}* Incoming [[buffer(2)]],
device {kind}* Gradient [[buffer(3)]],
uint tid [[thread_position_in_grid]]"""
    body = (Path(__file__).parent / "kernels/embedding_backward.metal").read_text()
    source = ("#include <metal_stdlib>\nusing namespace metal;\n" + header + VIEWS
              + "\nkernel void embedding_backward(" + args + "){\n"
              + f"SSDRead<{kind}> DY{{Incoming}}; SSDWrite<{kind}> DW{{Gradient}};\n"
              + body + "\n}")
    return torch.mps.compile_shader(source)


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices):
        sorted_ids, order = torch.sort(indices.reshape(-1).long(), stable=True)
        if sorted_ids.numel() and (int(sorted_ids[0]) < 0 or int(sorted_ids[-1]) >= weight.shape[0]):
            raise IndexError("embedding index is outside the declared vocabulary")
        ctx.save_for_backward(sorted_ids, order)
        ctx.shape, ctx.dtype = weight.shape, weight.dtype
        return F.embedding(indices, weight)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, incoming):
        sorted_ids, order = ctx.saved_tensors
        count, width = sorted_ids.numel(), ctx.shape[1]
        gradient = torch.zeros(ctx.shape, dtype=ctx.dtype, device=incoming.device)
        if count:
            _kernel(count, width, TYPE_CODES[ctx.dtype]).embedding_backward(
                sorted_ids, order, incoming.contiguous(), gradient,
                threads=(count * width, 1, 1), group_size=(128, 1, 1))
        return gradient, None


def deterministic_embedding(weight, indices):
    if weight.device.type != "mps" or indices.device != weight.device:
        raise ValueError("deterministic embedding requires tensors on the same MPS device")
    if weight.ndim != 2 or weight.dtype not in TYPE_CODES:
        raise ValueError("embedding weight must be a FP32/FP16/BF16 matrix")
    if indices.dtype not in {torch.int32, torch.int64}:
        raise ValueError("embedding indices must be int32 or int64")
    if max(weight.numel(), indices.numel() * weight.shape[1]) >= 2**32:
        raise NotImplementedError("embedding Metal dispatch/buffer offsets require fewer than 2**32 elements")
    if not torch.is_grad_enabled() or not weight.requires_grad:
        return F.embedding(indices, weight)
    return _Embedding.apply(weight, indices)

