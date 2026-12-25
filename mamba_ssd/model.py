import math
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .metal import ssd_forward
from .reference import recurrent_ssd
from .workloads import model_config


def accumulation_dtype(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


class RMSNorm(nn.Module):

    def __init__(self, width, *, group_size=None, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, device=device, dtype=dtype))
        self.register_parameter("bias", None)
        self.group_size = width if group_size is None else group_size
        if width % self.group_size:
            raise ValueError("RMSNorm width must be divisible by group_size")
        self.eps = eps

    def forward(self, x, z=None, *, output_dtype=None, norm_mode="native"):
        if norm_mode not in {"native", "paired_fp32"}:
            raise ValueError("norm_mode must be native or paired_fp32")
        if z is not None and z.shape != x.shape:
            raise ValueError("RMSNorm gate must match its input shape")
        if norm_mode == "paired_fp32":
            from .norm import paired_fp32_gated_norm

            result = paired_fp32_gated_norm(x, z, self.weight, self.group_size, self.eps)
            return result.to(x.dtype if output_dtype is None else output_dtype)
        dtype = accumulation_dtype(x)
        value = x.to(dtype)
        if z is not None:
            value = value * F.silu(z.to(dtype))
        grouped = value.reshape(*value.shape[:-1], -1, self.group_size)
        grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        result = grouped.reshape(value.shape) * self.weight.to(dtype)
        return result.to(x.dtype if output_dtype is None else output_dtype)


@dataclass(frozen=True)
class MixerCache:
    conv_state: torch.Tensor
    ssm_state: torch.Tensor


class Mamba2Mixer(nn.Module):

    def __init__(
        self,
        d_model,
        *,
        d_state=128,
        d_conv=4,
        headdim=64,
        ngroups=1,
        chunk_size=256,
        dt_limit=(0.0, float("inf")),
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner, self.headdim, self.ngroups = 2 * d_model, headdim, ngroups
        if min(d_model, d_state, d_conv, headdim, ngroups) < 1:
            raise ValueError("Mamba-2 dimensions must be positive")
        if self.d_inner % headdim or (self.d_inner // headdim) % ngroups:
            raise ValueError("inner width must divide into heads and groups")
        self.nheads = self.d_inner // headdim
        self.chunk_size, self.dt_limit = chunk_size, tuple(dt_limit)
        factory = {"device": device, "dtype": dtype}
        self.conv_dim = self.d_inner + 2 * ngroups * d_state
        self.in_proj = nn.Linear(
            d_model, self.d_inner + self.conv_dim + self.nheads, bias=False, **factory
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            d_conv,
            groups=self.conv_dim,
            padding=d_conv - 1,
            bias=True,
            **factory,
        )
        dt = torch.exp(
            torch.rand(self.nheads, **factory) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        dt = torch.clamp(dt, min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        a = torch.empty(self.nheads, device=device, dtype=torch.float32).uniform_(1, 16)
        self.A_log = nn.Parameter(torch.log(a).to(dtype=dtype))
        self.D = nn.Parameter(torch.ones(self.nheads, device=device, dtype=torch.float32))
        for parameter in (self.dt_bias, self.A_log, self.D):
            parameter._no_weight_decay = True
        self.norm = RMSNorm(self.d_inner, group_size=self.d_inner // ngroups, **factory)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, **factory)

    def allocate_cache(self, batch_size, *, state_precision="model"):
        if state_precision not in {"model", "fp32"}:
            raise ValueError("state_precision must be model or fp32")
        ssm_dtype = self.in_proj.weight.dtype if state_precision == "model" else torch.float32
        return MixerCache(
            self.conv1d.weight.new_zeros(batch_size, self.conv_dim, self.d_conv),
            torch.zeros(
                batch_size,
                self.nheads,
                self.headdim,
                self.d_state,
                device=self.in_proj.weight.device,
                dtype=ssm_dtype,
            ),
        )

    def _validate_cache(self, cache, hidden, state_precision):
        batch = hidden.shape[0]
        expected_dtype = self.in_proj.weight.dtype if state_precision == "model" else torch.float32
        if cache.conv_state.shape != (
            batch,
            self.conv_dim,
            self.d_conv,
        ) or cache.ssm_state.shape != (batch, self.nheads, self.headdim, self.d_state):
            raise ValueError("cache shape does not match mixer/batch")
        if (
            cache.conv_state.dtype != self.conv1d.weight.dtype
            or cache.ssm_state.dtype != expected_dtype
        ):
            raise ValueError("cache dtype differs from explicit storage policy")
        if cache.conv_state.device != hidden.device or cache.ssm_state.device != hidden.device:
            raise ValueError("cache and input must share a device")

    def forward(
        self,
        hidden,
        *,
        backend="metal",
        chunk_size=None,
        conv_mode="fused",
        cache=None,
        return_cache=False,
        state_precision="model",
        norm_mode="native",
        ssd_reduction="deterministic_matrix",
    ):
        if hidden.ndim != 3 or hidden.shape[-1] != self.d_model or min(hidden.shape[:2]) < 1:
            raise ValueError("mixer input must be nonempty [batch,time,d_model]")
        if backend not in {"metal", "reference"}:
            raise ValueError("backend must be metal or reference")
        if backend == "metal" and hidden.device.type != "mps":
            raise ValueError("metal backend requires MPS mixer input")
        if norm_mode not in {"native", "paired_fp32"}:
            raise ValueError("norm_mode must be native or paired_fp32")
        if norm_mode != "native" and backend != "metal":
            raise ValueError("norm_mode paired_fp32 requires the metal backend")
        if ssd_reduction not in {"deterministic_matrix", "deterministic_parallel_time",
                                 "deterministic_parallel_native", "deterministic_row_prefix_time",
                                 "deterministic_row_prefix_native"}:
            raise ValueError("ssd_reduction must be deterministic_matrix, deterministic_parallel_time "
                             "or deterministic_parallel_native, deterministic_row_prefix_time "
                             "or deterministic_row_prefix_native")
        if ssd_reduction != "deterministic_matrix" and backend != "metal":
            raise ValueError(f"ssd_reduction {ssd_reduction} requires the metal backend")
        if conv_mode not in {"fused", "fallback"}:
            raise ValueError("conv_mode must be fused or fallback")
        if state_precision not in {"model", "fp32"}:
            raise ValueError("state_precision must be model or fp32")
        if cache is not None:
            self._validate_cache(cache, hidden, state_precision)
        batch, length = hidden.shape[:2]
        projected = self.in_proj(hidden)
        z, raw, dt = torch.split(projected, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        step = cache is not None and length == 1 and not torch.is_grad_enabled()
        raw_channels = raw.transpose(1, 2)
        if backend == "metal" and conv_mode == "fused":
            from .causal_conv1d import causal_conv1d_fn

            convolved = causal_conv1d_fn(
                raw_channels,
                self.conv1d.weight[:, 0, :],
                bias=self.conv1d.bias,
                initial_states=None if cache is None else cache.conv_state,
                activation="silu",
            ).transpose(1, 2)
        else:
            history = (
                F.pad(raw_channels, (self.d_conv - 1, 0))
                if cache is None
                else torch.cat((cache.conv_state[:, :, 1:], raw_channels), dim=-1)
            )
            conv_dtype = accumulation_dtype(hidden) if conv_mode == "fused" else hidden.dtype
            if conv_mode == "fallback" and step:
                convolved = (history * self.conv1d.weight[:, 0, :]).sum(-1)
                convolved = (convolved + self.conv1d.bias).unsqueeze(-1)
            else:
                bias = self.conv1d.bias.to(conv_dtype)
                split_bias = conv_mode == "fallback" and conv_dtype == torch.float16
                convolved = F.conv1d(
                    history.to(conv_dtype),
                    self.conv1d.weight.to(conv_dtype),
                    None if split_bias else bias,
                    groups=self.conv_dim,
                )
                if split_bias:
                    convolved = convolved + bias[None, :, None]
            convolved = F.silu(convolved).to(hidden.dtype).transpose(1, 2)
        x, b, c = torch.split(
            convolved,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )
        dtype = accumulation_dtype(hidden)
        kwargs = {
            "x": x.reshape(batch, length, self.nheads, self.headdim),
            "dt": dt,
            "A": -torch.exp(self.A_log.to(dtype)),
            "B": b.reshape(batch, length, self.ngroups, self.d_state),
            "C": c.reshape(batch, length, self.ngroups, self.d_state),
            "D": self.D.to(dtype),
            "dt_bias": self.dt_bias.to(dtype),
            "initial_states": None if cache is None else cache.ssm_state.to(dtype),
            "dt_softplus": True,
            "dt_limit": self.dt_limit,
        }
        if backend == "metal":
            y, final = ssd_forward(
                **kwargs,
                algorithm="recurrent" if step else "matrix",
                reduction="deterministic" if step else ssd_reduction,
                checkpoint_stride=1
                if step
                else (self.chunk_size if chunk_size is None else chunk_size),
            )
        else:
            y, final = recurrent_ssd(**kwargs)
        norm_options = {"norm_mode": norm_mode} if norm_mode != "native" and y.dtype == torch.float32 else {}
        output = self.out_proj(self.norm(y.flatten(2), z, **norm_options))
        if not return_cache:
            return output
        all_history = (
            raw_channels if cache is None else torch.cat((cache.conv_state, raw_channels), dim=-1)
        )
        next_conv = F.pad(all_history, (max(self.d_conv - all_history.shape[-1], 0), 0))[
            :, :, -self.d_conv :
        ].clone(memory_format=torch.contiguous_format)
        storage = self.in_proj.weight.dtype if state_precision == "model" else torch.float32
        return output, MixerCache(next_conv, final.to(storage))


class Mamba2Block(nn.Module):
    def __init__(self, d_model, *, norm_epsilon=1e-5, device=None, dtype=None, **mixer):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=norm_epsilon, device=device, dtype=dtype)
        self.mixer = Mamba2Mixer(d_model, device=device, dtype=dtype, **mixer)

    def forward(self, hidden, residual=None, **options):
        dtype = accumulation_dtype(hidden)
        residual = hidden.to(dtype) if residual is None else hidden.to(dtype) + residual.to(dtype)
        normed = self.norm(residual, output_dtype=hidden.dtype)
        mixed = self.mixer(normed, **options)
        if options.get("return_cache", False):
            output, cache = mixed
            return output, residual, cache
        return mixed, residual


def _initialize_model(module, n_layer):
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)
    if isinstance(module, Mamba2Mixer):
        nn.init.kaiming_uniform_(module.out_proj.weight, a=math.sqrt(5))
        with torch.no_grad():
            module.out_proj.weight /= math.sqrt(n_layer)


class MixerModel(nn.Module):
    def __init__(self, config, *, device=None, dtype=None):
        super().__init__()
        width, layers = config["d_model"], config["n_layer"]
        self.embedding = nn.Embedding(
            config["padded_vocab_size"], width, device=device, dtype=dtype
        )
        limit = tuple(
            float("inf") if x == "inf" else x for x in config.get("dt_limit", (0.0, float("inf")))
        )
        mixer = {
            "d_state": config.get("dstate", 128),
            "d_conv": config.get("d_conv", 4),
            "headdim": config.get("headdim", 64),
            "ngroups": config.get("ngroups", 1),
            "chunk_size": config.get("chunk_size", 256),
            "dt_limit": limit,
        }
        self.layers = nn.ModuleList(
            [
                Mamba2Block(
                    width,
                    norm_epsilon=config.get("norm_epsilon", 1e-5),
                    device=device,
                    dtype=dtype,
                    **mixer,
                )
                for _ in range(layers)
            ]
        )
        self.norm_f = RMSNorm(
            width, eps=config.get("norm_epsilon", 1e-5), device=device, dtype=dtype
        )
        self.apply(partial(_initialize_model, n_layer=layers))

    def forward(self, input_ids, *, caches=None, return_cache=False, embedding_mode="native", **options):
        if caches is not None and len(caches) != len(self.layers):
            raise ValueError("one cache per layer is required")
        if embedding_mode not in {"native", "deterministic"}:
            raise ValueError("embedding_mode must be native or deterministic")
        if embedding_mode == "deterministic":
            from .embedding import deterministic_embedding

            hidden = deterministic_embedding(self.embedding.weight, input_ids)
        else:
            hidden = self.embedding(input_ids)
        residual, next_caches = None, []
        for index, layer in enumerate(self.layers):
            value = layer(
                hidden,
                residual,
                cache=None if caches is None else caches[index],
                return_cache=return_cache,
                **options,
            )
            if return_cache:
                hidden, residual, cache = value
                next_caches.append(cache)
            else:
                hidden, residual = value
        residual = hidden.to(accumulation_dtype(hidden)) + residual
        output = self.norm_f(residual, output_dtype=hidden.dtype)
        return (output, next_caches) if return_cache else output


class CausalLMOutput(NamedTuple):
    logits: torch.Tensor


class Mamba2LMHeadModel(nn.Module):

    def __init__(self, config, *, device=None, dtype=None):
        super().__init__()
        if config["n_layer"] < 1:
            raise ValueError("model must have at least one layer")
        if (
            not config.get("fused_add_norm", True)
            or not config.get("residual_in_fp32", True)
            or not config.get("rms_norm", True)
            or not config.get("rmsnorm", True)
            or config.get("norm_before_gate", False)
            or config.get("d_intermediate", 0) != 0
            or config.get("d_inner", 2 * config["d_model"]) != 2 * config["d_model"]
        ):
            raise NotImplementedError(
                "model config is outside the selected full-width gated-RMS Mamba-2 family"
            )
        self.config = dict(config)
        self.backbone = MixerModel(config, device=device, dtype=dtype)
        self.lm_head = nn.Linear(
            config["d_model"], config["padded_vocab_size"], bias=False, device=device, dtype=dtype
        )
        self.apply(partial(_initialize_model, n_layer=config["n_layer"]))
        if config.get("tie_embeddings", True):
            self.lm_head.weight = self.backbone.embedding.weight

    @classmethod
    def from_model_size(cls, size, *, device=None, dtype=None):
        return cls(model_config(size), device=device, dtype=dtype)

    def allocate_inference_cache(self, batch_size, *, state_precision="model"):
        return [
            layer.mixer.allocate_cache(batch_size, state_precision=state_precision)
            for layer in self.backbone.layers
        ]

    def forward(self, input_ids, *, num_last_tokens=0, return_cache=False, **options):
        if num_last_tokens < 0:
            raise ValueError("num_last_tokens must be nonnegative")
        value = self.backbone(input_ids, return_cache=return_cache, **options)
        if return_cache:
            hidden, cache = value
        else:
            hidden = value
        if num_last_tokens:
            hidden = hidden[:, -num_last_tokens:]
        output = CausalLMOutput(self.lm_head(hidden))
        return (output, cache) if return_cache else output


def language_model_loss(logits, shifted_targets):
    if logits.shape[:-1] != shifted_targets.shape:
        raise ValueError("one explicitly shifted target is required per logit row")
    return F.cross_entropy(
        logits.to(accumulation_dtype(logits)).flatten(0, -2), shifted_targets.flatten()
    )

