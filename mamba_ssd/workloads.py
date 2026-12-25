from itertools import product

MODELS = {
    "130m": (768, 24),
    "370m": (1024, 48),
    "780m": (1536, 48),
    "1.3b": (2048, 48),
    "2.7b": (2560, 64),
}
UPSTREAM = "e9594ce1c732d97440f0332fdc43170a2294dbfa"


def model_config(size):
    width, layers = MODELS[size]
    return {
        "model": size,
        "d_model": width,
        "n_layer": layers,
        "d_inner": width * 2,
        "nheads": width // 32,
        "headdim": 64,
        "dstate": 128,
        "ngroups": 1,
        "chunk_size": 256,
        "d_conv": 4,
        "vocab_size": 50277,
        "padded_vocab_size": 50288,
        "tie_embeddings": True,
        "residual_in_fp32": True,
        "rmsnorm": True,
        "rms_norm": True,
        "fused_add_norm": True,
        "norm_epsilon": 1e-5,
        "d_intermediate": 0,
        "pad_vocab_size_multiple": 16,
        "norm_before_gate": False,
        "dt_limit": [0.0, "inf"],
    }


def manifest():
    rows = []

    def add(suite, mode, **kwargs):
        rows.append(
            {
                "id": f"{suite}:{mode}:" + ":".join(f"{k}={v}" for k, v in kwargs.items()),
                "suite": suite,
                "mode": mode,
                "status": "not_run",
                **kwargs,
            }
        )

    add(
        "official_minimal",
        "forward",
        batch=1,
        seqlen=2048,
        nheads=32,
        headdim=64,
        dstate=64,
        ngroups=1,
        chunk_size=64,
        dtype="float32",
        seed=42,
    )
    kernels = [
        "chunk_cumsum_bwd",
        "chunk_state_bwd_dx",
        "chunk_state_bwd_db",
        "chunk_state_bwd_ddAcs",
        "chunk_scan_bwd_dC",
        "chunk_scan_bwd_dx",
        "combined_bwd_dx",
    ]
    for preset, h, n, g in [("small", 32, 64, 1), ("nemotronh-56b", 256, 256, 8)]:
        for kernel, deterministic in product(kernels, [False, True]):
            add(
                "official_backward",
                kernel,
                preset=preset,
                batch=4,
                seqlen=2048,
                nheads=h,
                headdim=64,
                dstate=n,
                ngroups=g,
                chunk_size=256,
                dtype="bfloat16",
                deterministic=deterministic,
            )
    for size in MODELS:
        add(
            "official_generation",
            "prefill_plus_decode",
            model=size,
            batch=1,
            promptlen=100,
            genlen=100,
            dtype="float16",
            seed=0,
            topk=1,
            cuda_graph=True,
        )
        for mode, t, b, dtype in product(
            ["prefill", "forward_backward"],
            [128, 512, 2048, 8192, 32768, 65536],
            [1, 4, 8],
            ["float32", "float16", "bfloat16"],
        ):
            cfg = model_config(size)
            shape = {k: cfg[k] for k in ["nheads", "headdim", "dstate", "ngroups", "chunk_size"]}
            add("added_layer_sweep", mode, model=size, batch=b, seqlen=t, dtype=dtype, **shape)
        for t, b, dtype in product([512, 2048, 8192], [1, 4], ["float32", "float16", "bfloat16"]):
            add("matched_training", "full_step", model=size, batch=b, seqlen=t, dtype=dtype)
        for b, dtype in product([1, 4, 16, 64], ["float32", "float16", "bfloat16"]):
            add("added_decode", "step", model=size, batch=b, updates=4096, dtype=dtype)
    return {
        "schema_version": 1,
        "upstream_commit": UPSTREAM,
        "models": {s: model_config(s) for s in MODELS},
        "rows": rows,
        "counts": {"planned": len(rows), "not_run": len(rows)},
    }


def estimate_layer_bytes(row, checkpoint_stride=32):
    b, t, h, p, n, g = (
        row[k] for k in ["batch", "seqlen", "nheads", "headdim", "dstate", "ngroups"]
    )
    x = b * t * h * p
    bc = b * t * g * n
    state = b * h * p * n
    checkpoints = state * ((t + checkpoint_stride - 1) // checkpoint_stride + 1)
    inputs = 2 * x + b * t * h + 2 * bc + state + 3 * h
    outputs = x + state + checkpoints
    gradients = inputs
    cotangents = x + state
    return {
        "inputs": inputs * 4,
        "forward_live": (inputs + outputs) * 4,
        "forward_backward_live": (inputs + outputs + gradients + cotangents) * 4,
        "checkpoint_stride": checkpoint_stride,
        "dtype_policy": "all_float32",
    }

