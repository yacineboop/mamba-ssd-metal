# Mamba-1 & Mamba-2 Metal Kernels for Apple Silicon (PyTorch MPS & MLX)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M4)-black.svg)](#apple-silicon-benchmarks)
[![Backends: PyTorch MPS & Apple MLX](https://img.shields.io/badge/Backends-PyTorch_MPS_%7C_Apple_MLX-orange.svg)](#supported-operators)
[![Python: 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)

**`mamba-ssd-metal`** (`mamba_ssd`) provides native **Metal Shading Language (MSL)** GPU kernels for **Mamba-2 State Space Duality (SSD)**, **Mamba-1 Parallel Associative Selective Scan**, **Autoregressive Single-Step State Updates**, and **Fused Causal Depthwise Conv1d** on **Apple Silicon (M1, M2, M3, M4)**.

Upstream [`mamba-ssm`](https://github.com/state-spaces/mamba) and [`causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d) depend on NVIDIA CUDA and Triton, preventing native GPU training and fast inference on macOS. `mamba-ssd-metal` implements drop-in CUDA-compatible operators for **PyTorch (`mps`)** alongside first-class differentiable and `mx.compile`-ready operators for **Apple MLX**, executing directly on Apple GPU SIMD-group matrix and shuffle hardware with zero Python token loops and zero CPU fallbacks.

---

## Supported Operators

| Operator Family | Upstream CUDA Equivalent | PyTorch MPS API | Apple MLX API | Dtypes | Autograd |
| --- | --- | --- | --- | --- | --- |
| **Mamba-2 Chunked SSD** | `mamba_chunk_scan_combined` | `mamba_chunk_scan_combined`, `ssd_forward` | `mlx_chunk_scan_combined`, `mlx_ssd_forward` | `fp32`, `fp16`, `bf16` | `torch.autograd` / `mx.grad` + `mx.compile` |
| **Mamba-1 Selective Scan** | `selective_scan_fn` | `selective_scan_fn` | `mlx_selective_scan` | `fp32`, `fp16`, `bf16` | `torch.autograd` / `mx.grad` + `mx.compile` |
| **SSM Decode Step (`T=1`)** | `selective_state_update` | `selective_state_update` *(in-place)*, `ssm_step` | `mlx_selective_state_update`, `mlx_ssm_step` | `fp32`, `fp16`, `bf16` | `ssm_step` / `mlx_ssm_step` VJP |
| **Fused Causal Conv1d** | `causal_conv1d_fn` | `causal_conv1d_fn` | `mlx_causal_conv1d` | `fp32`, `fp16`, `bf16` | `torch.autograd` / `mx.grad` + `mx.compile` |
| **Causal Conv1d Decode Step** | `causal_conv1d_update` | `causal_conv1d_update` *(in-place)* | `mlx_causal_conv1d_update` | `fp32`, `fp16`, `bf16` | Inference cache update |

---

## Key Features

- **Hardware SIMD-Group Matrix SSD (`simdgroup_float8x8`)**: Implements the 5-stage chunked Mamba-2 SSD forward pipeline and direct 9–11-stage chunked backward pass using `32×32` 4-SIMDgroup (`128`-thread) tiled Metal kernels with coalesced threadgroup memory and causal diagonal masking.
- **Parallel Associative Mamba-1 Scan**: Executes log-decay affine prefix and reverse-suffix scans `(L_R, b_R) ∘ (L_L, b_L) = (L_R + L_L, exp(L_R) · b_L + b_R)` across `128`-thread 4-SIMDgroup warps via `simd_shuffle_up` and `simd_shuffle_down`.
- **Direct Metal Backward Pass**: Computes exact first-order gradients for all inputs, parameters (`A`, `B`, `C`, `D`, `dt`, `dt_bias`, `z`, `weight`, `bias`), and initial/final recurrent states directly in Metal without tensor flipping, sequence padding, or forward state replay.
- **Mixed Precision & Subnormal Fidelity**: Supports `float32`, `float16`, and `bfloat16` tensors with `float32` internal state accumulation, Neumaier compensated reductions, round-to-nearest-even `bfloat16` stores, and IEEE-754 `float32` subnormal preservation.
- **Packed Variable-Length Sequences (`seq_idx` & `cu_seqlens`)**: Handles packed multi-sequence batches natively in-kernel with NaN-safe boundary reset isolation and `cu_seqlens` per-sequence final state extraction (`return_varlen_states=True`).
- **Paged & Batched Autoregressive Decode**: Single-dispatch `selective_state_update` and `causal_conv1d_update` support paged cache indexing (`state_batch_indices`, `conv_state_indices`, `cache_seqlens`), Mamba-1 3D and Mamba-2 4D state layouts, and non-contiguous strided views.
- **Dynamic Shape Compilation Cache**: Batch size and sequence length `(BS, T, K)` are bound dynamically at dispatch time, eliminating Metal shader recompilation across varying prompt lengths.

---

## Apple Silicon Benchmarks

Measured on **Apple M4 Max** (`bfloat16` activations with `float32` internal SSM state accumulation, PyTorch `2.15` MPS & MLX `0.32`, synchronized median wall-clock latency across 5 timing blocks) using canonical **1.3B-scale** Mamba-2 and Mamba-1 layer dimensions (`d_model = 2048`, `d_inner = 4096`):

| Workload (`bfloat16`) | Shape | Baseline | PyTorch MPS (`mamba_ssd`) | Apple MLX (`mamba_ssd`) | Speedup vs Baseline |
| --- | --- | --- | --- | --- | --- |
| **Mamba-2 Chunked SSD** *(Forward)* | `B=2, T=2048, H=64, P=64, G=1, N=128` | `18.37 ms` (`mlx-lm` graph, `step=256`)\* | **`4.11 ms`** (`chunk_size=64`) | **`4.45 ms`** (`chunk_size=64`) | **4.5×** (MPS) / **4.1×** (MLX) |
| **Mamba-2 Chunked SSD** *(Fwd + Bwd)* | `B=2, T=2048, H=64, P=64, G=1, N=128` | `86.27 ms` (`mlx-lm` graph, `step=256`)\* | **`17.27 ms`** (`chunk_size=64`) | **`17.43 ms`** (`chunk_size=64`) | **5.0×** (MPS) / **5.0×** (MLX) |
| **Mamba-1 Selective Scan** *(Forward)* | `B=2, D=2048, L=2048, N=16` *(var `B, C` + `z`)* | `166.75 ms` (pure MLX parallel scan)\*\* | **`13.56 ms`** (`selective_scan_fn`) | **`13.34 ms`** (`mlx_selective_scan`) | **12.3×** (MPS) / **12.5×** (MLX) |
| **Mamba-1 Selective Scan** *(Fwd + Bwd)* | `B=2, D=2048, L=2048, N=16` *(var `B, C` + `z`)* | `1582.98 ms` (pure MLX parallel scan) | **`61.94 ms`** (`selective_scan_fn`) | **`60.18 ms`** (`mlx_selective_scan`) | **25.6×** (MPS) / **26.3×** (MLX) |
| **Causal Conv1d + SiLU** *(Forward)* | `B=2, D=4096, L=2048, W=4` | `0.72 ms` (`in_proj` view) / `0.44 ms` (contig.) (`F.conv1d`) | **`0.27 ms`** (view) / **`0.29 ms`** (contig.) | **`0.40 ms`** (contiguous) | **2.7×** (view) / **1.5×** (contig.) |
| **Causal Conv1d + SiLU** *(Fwd + Bwd)* | `B=2, D=4096, L=2048, W=4` | `4.69 ms` (`in_proj` view) / `3.72 ms` (contig.) (`F.conv1d`) | **`2.83 ms`** (view) / **`2.46 ms`** (contig.) | **`2.50 ms`** (contiguous) | **1.7×** (view) / **1.5×** (contig.) |
| **SSM Decode (`T=1`, `B=1`)** | `H=64, P=64, G=1, N=128` *(48-layer pipelined)* | `169.5 µs/layer` (unfused PyTorch MPS) | **`18.6 µs/layer`** (`selective_state_update`) | **`18.5 µs/layer`** (`mlx_selective_state_update`) | **9.1×** (MPS) / **9.2×** (MLX) |
| **SSM Decode (`T=1`, `B=16`)** | `H=64, P=64, G=1, N=128` *(48-layer pipelined)* | `1451.5 µs/layer` (unfused PyTorch MPS) | **`95.4 µs/layer`** (`selective_state_update`) | **`90.5 µs/layer`** (`mlx_selective_state_update`) | **15.2×** (MPS) / **16.0×** (MLX) |

\*At `step=64`, the `mlx-lm` graph baseline measures `15.66 ms` (Forward) and `97.07 ms` (Forward + Backward); at `chunk_size=256`, `mamba_chunk_scan_combined` / `mlx_chunk_scan_combined` measure `4.72 ms` / `4.87 ms` (Forward) and `21.18 ms` / `21.21 ms` (Forward + Backward).  
\*\*Vectorized Hillis-Steele parallel associative scan without custom Metal kernels (`602.11 ms` Forward on PyTorch MPS — **44.4×** slower than `selective_scan_fn` due to `[B, D, N, L]` HBM materialization).

To reproduce the `bfloat16` multi-operator benchmark suite or the multi-session paired `float32` bootstrap harness locally:

```bash
.venv/bin/python -m mamba_ssd.benchmark --suite operators-bf16 --blocks 5 --output results/operators_bf16.json
.venv/bin/python -m mamba_ssd.benchmark --model 1.3b --batch 2 --length 2048 --mode forward_backward --output results/mamba2_1.3b_fp32.json
```

---

## Installation

### Requirements

- macOS on Apple Silicon (`arm64` — M1, M2, M3, or M4)
- Python `>= 3.12, < 3.14`
- PyTorch `>= 2.5` (with MPS backend)
- MLX `>= 0.29`

### Install via `pip` or `uv`

```bash
pip install "git+https://github.com/yacineboop/mamba-ssd-metal.git"
```

For local development and running the test suite:

```bash
git clone https://github.com/yacineboop/mamba-ssd-metal.git
cd mamba-ssd-metal
uv sync --extra dev
```

---

## Quickstart

### 1. PyTorch (`mps`) — Mamba-2 Chunked SSD, Mamba-1 Scan, Conv1d & Decode

```python
import torch

from mamba_ssd import (
    causal_conv1d_fn,
    causal_conv1d_update,
    mamba_chunk_scan_combined,
    selective_scan_fn,
    selective_state_update,
)

device = "mps"
B, T, H, P, G, N = 2, 512, 24, 64, 1, 128

x = torch.randn(B, T, H, P, device=device, dtype=torch.bfloat16, requires_grad=True)
dt = torch.randn(B, T, H, device=device, dtype=torch.bfloat16, requires_grad=True)
A = -torch.exp(torch.randn(H, device=device, dtype=torch.float32)).requires_grad_(True)
B_mat = torch.randn(B, T, G, N, device=device, dtype=torch.bfloat16, requires_grad=True)
C_mat = torch.randn(B, T, G, N, device=device, dtype=torch.bfloat16, requires_grad=True)
D = torch.randn(H, device=device, dtype=torch.float32, requires_grad=True)
z = torch.randn(B, T, H, P, device=device, dtype=torch.bfloat16, requires_grad=True)
dt_bias = torch.randn(H, device=device, dtype=torch.float32, requires_grad=True)

y, final_state = mamba_chunk_scan_combined(
    x,
    dt,
    A,
    B_mat,
    C_mat,
    chunk_size=64,
    D=D,
    z=z,
    dt_bias=dt_bias,
    dt_softplus=True,
    return_final_states=True,
)
y.sum().backward()

state_cache = final_state.detach().clone()
y_step = selective_state_update(
    state_cache,
    x[:, -1].detach(),
    dt[:, -1].detach().unsqueeze(-1).expand(-1, -1, P),
    A.detach().view(H, 1, 1).expand(H, P, N),
    B_mat[:, -1].detach(),
    C_mat[:, -1].detach(),
    D=D.detach().view(H, 1).expand(H, P),
    z=z[:, -1].detach(),
    dt_bias=dt_bias.detach().view(H, 1).expand(H, P),
    dt_softplus=True,
)

D_dim = 768
u = torch.randn(B, D_dim, T, device=device, dtype=torch.float16, requires_grad=True)
delta = torch.randn(B, D_dim, T, device=device, dtype=torch.float16, requires_grad=True)
A_m1 = -torch.exp(torch.randn(D_dim, 16, device=device, dtype=torch.float32)).requires_grad_(True)
B_m1 = torch.randn(B, 16, T, device=device, dtype=torch.float16, requires_grad=True)
C_m1 = torch.randn(B, 16, T, device=device, dtype=torch.float16, requires_grad=True)

out_m1 = selective_scan_fn(u, delta, A_m1, B_m1, C_m1, delta_softplus=True)
out_m1.sum().backward()

conv_w = torch.randn(D_dim, 4, device=device, dtype=torch.float16, requires_grad=True)
conv_b = torch.randn(D_dim, device=device, dtype=torch.float16, requires_grad=True)
conv_out = causal_conv1d_fn(u, conv_w, bias=conv_b, activation="silu")

conv_cache = torch.zeros(B, D_dim, 4, device=device, dtype=torch.float16)
conv_step = causal_conv1d_update(
    u[:, :, -1].detach(), conv_cache, conv_w.detach(), bias=conv_b.detach(), activation="silu"
)
```

### 2. Apple MLX — Native Differentiable & `mx.compile`-Compatible Kernels

```python
import mlx.core as mx

from mamba_ssd import (
    mlx_causal_conv1d,
    mlx_causal_conv1d_update,
    mlx_chunk_scan_combined,
    mlx_selective_scan,
    mlx_selective_state_update,
)

B, T, H, P, G, N = 2, 256, 16, 64, 1, 64
x = mx.random.normal((B, T, H, P)).astype(mx.bfloat16)
dt = mx.random.normal((B, T, H)).astype(mx.bfloat16)
A = -mx.exp(mx.random.normal((H,)))
B_mat = mx.random.normal((B, T, G, N)).astype(mx.bfloat16)
C_mat = mx.random.normal((B, T, G, N)).astype(mx.bfloat16)

def loss_fn(x_in, dt_in, A_in, B_in, C_in):
    y = mlx_chunk_scan_combined(
        x_in, dt_in, A_in, B_in, C_in, chunk_size=64, dt_softplus=True
    )
    return mx.sum(y.astype(mx.float32))

compiled_grad = mx.compile(mx.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4)))
loss, grads = compiled_grad(x, dt, A, B_mat, C_mat)
mx.eval(loss, *grads)

y, state = mlx_chunk_scan_combined(
    x, dt, A, B_mat, C_mat, chunk_size=64, dt_softplus=True, return_final_states=True
)
y_next, next_state = mlx_selective_state_update(
    state, x[:, -1], dt[:, -1], A, B_mat[:, -1], C_mat[:, -1], dt_softplus=True
)

D_dim = 256
u = mx.random.normal((B, D_dim, T)).astype(mx.float16)
delta = mx.random.normal((B, D_dim, T)).astype(mx.float16)
A_m1 = -mx.exp(mx.random.normal((D_dim, 16)))
B_m1 = mx.random.normal((B, 16, T)).astype(mx.float16)
C_m1 = mx.random.normal((B, 16, T)).astype(mx.float16)
out_m1 = mlx_selective_scan(u, delta, A_m1, B_m1, C_m1, delta_softplus=True)

conv_w = mx.random.normal((D_dim, 4)).astype(mx.float16)
conv_b = mx.random.normal((D_dim,)).astype(mx.float16)
conv_out = mlx_causal_conv1d(u, conv_w, bias=conv_b, activation="silu")
conv_cache = mx.zeros((B, D_dim, 4), dtype=mx.float16)
conv_step, next_conv_cache = mlx_causal_conv1d_update(
    u[:, :, -1], conv_cache, conv_w, bias=conv_b, activation="silu"
)
mx.eval(y_next, next_state, out_m1, conv_out, conv_step, next_conv_cache)
```

### 3. PyTorch (`mps`) — Mamba-2 Mixer & Language Model (`130M`–`2.7B`)

`mamba_ssd.model` provides state-dict-compatible `Mamba2Mixer` and `Mamba2LMHeadModel` layers matching upstream `mamba-ssm` parameter names (`130m`, `370m`, `780m`, `1.3b`, `2.7b`) for prefill, training, and cached autoregressive generation on Apple Silicon:

```python
import torch

from mamba_ssd.model import Mamba2LMHeadModel

model = Mamba2LMHeadModel.from_model_size("130m", device="mps", dtype=torch.bfloat16)
input_ids = torch.randint(0, 50277, (1, 128), device="mps")
out = model(input_ids)
```

---

## Operator Specifications & Tensor Shapes

### Mamba-2 Chunked SSD (`mamba_chunk_scan_combined` / `mlx_chunk_scan_combined`)

- **`x`**: `[B, T, H, P]` (`float32`, `float16`, or `bfloat16`)
- **`dt`**: `[B, T, H]` (`float32`, `float16`, or `bfloat16`)
- **`A`**: `[H]` (`float32`, `float16`, or `bfloat16`)
- **`B`**, **`C`**: `[B, T, G, N]` where `H` is divisible by `G`
- **`chunk_size`**: multiple of `8` in `8 <= chunk_size <= 8192` (default `256`; e.g., `64`, `128`, `256`; raises `NotImplementedError` for `chunk_size > 8192` due to the `32 KiB` Metal threadgroup memory limit)
- **`D`** *(optional)*: `[H]` or `[H, P]`
- **`z`** *(optional)*: `[B, T, H, P]` SiLU gating tensor
- **`dt_bias`** *(optional)*: `[H]` added to `dt` prior to `softplus` and `dt_limit` clamping
- **`initial_states`** *(optional)*: `[B, H, P, N]`
- **`seq_idx`** *(optional)*: `[B, T]` non-decreasing `int32` packed sequence IDs
- **`cu_seqlens`** *(optional)*: `[num_seqs + 1]` cumulative sequence lengths (`B == 1`, inference-only) with `return_varlen_states=True`

### Mamba-1 Parallel Selective Scan (`selective_scan_fn` / `mlx_selective_scan`)

- **`u`**, **`delta`**: `[B, D, L]` (`float32`, `float16`, or `bfloat16`, real-valued; complex SSM inputs are not supported)
- **`A`**: `[D, N]` with state dimension `1 <= N <= 512` (raises `NotImplementedError` for `N > 512`)
- **`B`**, **`C`**: constant `[D, N]`, variable `[B, N, L]`, or grouped `[B, G, N, L]` (where `D` is divisible by `G`)
- **`D`** *(optional)*: `[D]`; **`z`** *(optional)*: `[B, D, L]`; **`delta_bias`** *(optional)*: `[D]`
- **`initial_state`** *(optional)*: `[B, D, N]`; **`seq_idx`** *(optional)*: `[B, L]` non-decreasing `int32`
- **`dt_limit`**: inclusive `(min, max)` clamp interval applied after optional `softplus`

### Autoregressive State Update (`selective_state_update` / `mlx_selective_state_update`)

- Supports **Mamba-2 4D states** `[B_cache, H, P, N]` (with `1D` `[H]` or `3D` `[H, P, N]` `A`, `2D` `[B, H]` or `3D` `[B, H, P]` `dt`, `1D`/`2D` `D` and `dt_bias`) and **Mamba-1 3D states** `[B_cache, D, N]`.
- Supports `state_batch_indices` (`int32` or `int64`) for paged or continuous-batching slot updates.
- PyTorch `selective_state_update` mutates `state` **in-place** and returns `out`; MLX `mlx_selective_state_update` is **functional** and returns `(out, next_state)` in accordance with MLX array immutability.

### Fused Causal Conv1d (`causal_conv1d_fn` / `mlx_causal_conv1d` & `*_update`)

- **`x`**: `[B, D, L]` (prefill/training, including zero-copy channel-last `[B, L, D].transpose(1, 2)` strided views on MPS) or `[B, D]` / `[B, D, T_step]` (decode update)
- **`weight`**: `[D, W]` or `[D, 1, W]` with kernel width `1 <= W <= 64` for `causal_conv1d_fn` and `mlx_causal_conv1d` (`W` is compile-time specialized and unrolled in Metal registers across `128`-thread groups; raises `NotImplementedError` for `W > 64`), and `W >= 1` for `causal_conv1d_update` and `mlx_causal_conv1d_update`
- **`bias`** *(optional)*: `[D]`
- **`activation`**: `None` / `False`, `"silu"`, `"swish"`, or `True`
- **`seq_idx`**, **`initial_states`**, **`return_final_states`** *(plus `final_states_out` on PyTorch MPS)*: supported for chunked/packed training and prefill
- **`cache_seqlens`**, **`conv_state_indices`**: supported for circular and paged decode caches

---

## Metal Kernel Architecture

All GPU shaders reside in [`mamba_ssd/kernels/`](mamba_ssd/kernels/) and are shared across the PyTorch MPS (`torch.mps.compile_shader`) and Apple MLX (`mx.fast.metal_kernel`) runtimes:

1. **Chunked SSD Forward**: `matrix_preprocess.metal` (compensated prefix log-decays) → `matrix_cb.metal` (`32×32` causal Gram matrix $C B^\top$) → `matrix_states.metal` (`32×32` intra-chunk states) → `matrix_carry.metal` (inter-chunk state passing) → `matrix_output.metal` (`32×32` causal scan + state projection + fused skip/SiLU gate) + `matrix_varlen_states.metal`.
2. **Chunked SSD Backward**: `matrix_bwd_gate.metal` → `matrix_bwd_dstates.metal` → `matrix_bwd_state_passing.metal` → `matrix_bwd_dx.metal` → `matrix_bwd_xy.metal` → `matrix_bwd_dcb.metal` / `matrix_bwd_bc_group.metal` / `matrix_bwd_bc_carry.metal` / `matrix_bwd_bc.metal` → `matrix_bwd_time_row_prefix.metal` / `matrix_bwd_time_parallel.metal` / `matrix_bwd_time.metal` → `matrix_bwd_time_parts.metal` → `matrix_bwd_reduce.metal` (plus recurrent checkpointed shaders `recurrent.metal`, `backward.metal`, `backward_channels.metal`, `backward_states.metal`, `backward_reduce.metal`).
3. **Mamba-1 Associative Scan**: `selective_scan_fwd.metal`, `selective_scan_bwd.metal`, `selective_scan_reduce.metal`.
4. **Fused Causal Depthwise Conv1d**: `causal_conv1d_fwd.metal`, `causal_conv1d_bwd.metal`, `causal_conv1d_update.metal`.
5. **Single-Step Decode**: `selective_state_update.metal`, `step.metal`.
6. **Gated RMSNorm & Deterministic Embedding Backward**: `gated_norm.metal`, `embedding_backward.metal`.

---

## Testing & Verification

Run the test suite on Apple Silicon:

```bash
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m pytest -q
```

The verification suite validates:
- Forward outputs, final states, and all first-order input/parameter/state gradients against exact `float64` reference implementations across `float32`, `float16`, and `bfloat16`.
- Reference parity against NVIDIA CUDA (`mamba-ssm` and `causal-conv1d`) across FP32, FP16, and BF16 workloads up to `D = 16384, N = 256, T = 2048`.
- Packed multi-sequence resets (`seq_idx`), NaN/Inf boundary isolation, `cu_seqlens` variable-length state extraction, IEEE-754 `float32` subnormal preservation, `mx.compile` + `mx.grad` composition, and zero-copy strided tensor views.

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE).

- Reference Mamba-1, Mamba-2 SSD, and `causal-conv1d` operator semantics (including adapted constructor references in [`third_party/mamba_reference/`](third_party/mamba_reference/), Apache License 2.0) follow [Tri Dao and Albert Gu (`state-spaces/mamba`, `Dao-AILab/causal-conv1d`)](https://github.com/state-spaces/mamba).
- MLX baseline reference in [`third_party/mlx_lm/`](third_party/mlx_lm/) is derived from [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) (MIT License, adapted from [`cartesia-ai/edge`](https://github.com/cartesia-ai/edge)).
