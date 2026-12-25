import hashlib
import importlib.util
import os
from functools import lru_cache
from pathlib import Path

import torch


def torch_to_mlx(tensor):
    import mlx.core as mx

    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return mx.array(tensor.view(torch.uint16).numpy()).view(mx.bfloat16)
    return mx.array(tensor.numpy())


@lru_cache(maxsize=1)
def _mlx_lm():
    candidates = []
    if os.environ.get("MAMBA_SSD_MLX_LM_SSM"):
        candidates.append(Path(os.environ["MAMBA_SSD_MLX_LM_SSM"]).expanduser())
    candidates.append(Path(__file__).resolve().parents[1] / "third_party" / "mlx_lm" / "ssm.py")
    candidates.append(Path.cwd() / "third_party" / "mlx_lm" / "ssm.py")
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "third_party/mlx_lm/ssm.py not found; run MLX-LM baseline comparisons from a repository checkout"
        )
    expected = "485811a1dbc475553eaa4dd9c8d8ceb9a86da8de3b7cc383211ef2075f762ff4"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("pinned MLX-LM baseline source checksum mismatch")
    spec = importlib.util.spec_from_file_location("pinned_mlx_lm_ssm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mlx_lm_ssd(
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    dt_bias,
    initial_states,
    dt_limit=(0.0, float("inf")),
    chunk_size=256,
    accumulation="native",
):
    import mlx.core as mx

    if accumulation not in {"native", "float32"}:
        raise ValueError("accumulation must be native or float32")
    output_dtype = x.dtype
    if accumulation == "float32":
        x, dt, B, C = [v.astype(mx.float32) for v in (x, dt, B, C)]
    if D is None:
        D = mx.zeros((x.shape[2],), dtype=mx.float32)
    if dt_bias is None:
        dt_bias = mx.zeros((x.shape[2],), dtype=mx.float32)
    y, state = _mlx_lm().ssm_attn(
        x,
        mx.log(-A),
        B,
        C,
        D,
        dt,
        dt_bias,
        initial_states,
        time_step_limit=dt_limit,
        step=chunk_size,
    )
    if z is not None:
        gate = z.astype(mx.float32)
        y = y * gate * mx.sigmoid(gate)
    return y.astype(output_dtype), state

