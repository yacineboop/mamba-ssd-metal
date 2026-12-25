import torch
import torch.nn.functional as F


def validate(
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    dt_limit=(0.0, float("inf")),
):
    if x.ndim != 4 or min(x.shape) < 1:
        raise ValueError("x must have nonempty shape [batch,time,heads,channels]")
    batch, length, heads, channels = x.shape
    if B.ndim != 4 or B.shape != C.shape or B.shape[:2] != (batch, length):
        raise ValueError("B and C must have equal shape [batch,time,groups,state]")
    groups, nstate = B.shape[2:]
    if groups < 1 or nstate < 1 or heads % groups:
        raise ValueError("heads must be divisible by the nonempty B/C group count")
    if dt.shape != (batch, length, heads) or A.shape != (heads,):
        raise ValueError("dt must be [batch,time,heads] and A must be [heads]")
    if D is not None and D.shape not in {(heads,), (heads, channels)}:
        raise ValueError("D must be [heads] or [heads,channels]")
    if z is not None and z.shape != x.shape:
        raise ValueError("z must match x")
    if dt_bias is not None and dt_bias.shape != (heads,):
        raise ValueError("dt_bias must be [heads]")
    if initial_states is not None and initial_states.shape != (batch, heads, channels, nstate):
        raise ValueError("initial_states must be [batch,heads,channels,state]")
    if seq_idx is not None and seq_idx.shape != (batch, length):
        raise ValueError("seq_idx must be [batch,time]")
    if seq_idx is not None and seq_idx.dtype not in {torch.int32, torch.int64}:
        raise ValueError("seq_idx must use int32 or int64 integer IDs")
    if seq_idx is not None and bool((seq_idx[:, 1:] < seq_idx[:, :-1]).any()):
        raise ValueError("packed seq_idx must be nondecreasing; reused IDs are unsupported")
    if not 0 <= dt_limit[0] <= dt_limit[1]:
        raise ValueError("dt_limit must satisfy 0 <= minimum <= maximum")
    tensors = [dt, A, B, C, D, z, dt_bias, initial_states, seq_idx]
    if any(t is not None and t.device != x.device for t in tensors):
        raise ValueError("all tensors must be on the same device")
    if any(t is not None and not t.is_floating_point() for t in [x, *tensors[:-1]]):
        raise ValueError("SSD data tensors must be floating point")
    return batch, length, heads, channels, groups, nstate


def prepare_dt(dt, dt_bias, dt_softplus, dt_limit, dtype):
    dt = dt.to(dtype)
    if dt_bias is not None:
        dt = dt + dt_bias.to(dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    low, high = dt_limit
    return torch.where(
        dt < low, dt.new_tensor(low), torch.where(dt > high, dt.new_tensor(high), dt)
    )


def recurrent_ssd(
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    seq_idx=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
):
    batch, length, heads, channels, groups, nstate = validate(
        x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit
    )
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    delta = prepare_dt(dt, dt_bias, dt_softplus, dt_limit, dtype)
    group = torch.arange(heads, device=x.device) // (heads // groups)
    state = (
        torch.zeros((batch, heads, channels, nstate), device=x.device, dtype=dtype)
        if initial_states is None
        else initial_states.to(dtype)
    )
    skip = None if D is None else D.to(dtype).reshape(heads, -1)
    outputs = []
    for t in range(length):
        if seq_idx is not None:
            keep = seq_idx[:, t] == (seq_idx[:, t - 1] if t else 0)
            state = torch.where(keep[:, None, None, None], state, 0)
        d = delta[:, t]
        alpha = torch.exp(d * A.to(dtype))
        xt = x[:, t].to(dtype)
        state = (
            alpha[:, :, None, None] * state
            + (d[:, :, None] * xt)[:, :, :, None] * B[:, t, group].to(dtype)[:, :, None]
        )
        y = (state * C[:, t, group].to(dtype)[:, :, None]).sum(-1)
        if skip is not None:
            y = y + skip * xt
        if z is not None:
            y = y * F.silu(z[:, t].to(dtype))
        outputs.append(y.to(x.dtype))
    return torch.stack(outputs, dim=1), state


def chunked_ssd(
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
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
):
    batch, length, heads, channels, groups, nstate = validate(
        x, dt, A, B, C, D, z, dt_bias, initial_states, seq_idx, dt_limit
    )
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    delta = prepare_dt(dt, dt_bias, dt_softplus, dt_limit, dtype)
    state = (
        torch.zeros((batch, heads, channels, nstate), device=x.device, dtype=dtype)
        if initial_states is None
        else initial_states.to(dtype)
    )
    group = torch.arange(heads, device=x.device) // (heads // groups)
    outputs = []
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        q = stop - start
        d = delta[:, start:stop].transpose(1, 2)
        a = d * A.to(dtype)[None, :, None]
        lower = torch.ones((q, q), device=x.device, dtype=torch.bool).tril(-1)
        segments = torch.where(lower, a[..., :, None].expand(-1, -1, -1, q), 0).cumsum(-2)
        causal = torch.ones_like(lower).tril()
        b = B[:, start:stop, group].to(dtype).transpose(1, 2)
        c = C[:, start:stop, group].to(dtype).transpose(1, 2)
        dx = x[:, start:stop].to(dtype).transpose(1, 2) * d[..., None]
        prefix_decay = torch.exp(a.cumsum(-1))
        if seq_idx is None:
            decay = torch.exp(segments.masked_fill(~causal, -torch.inf))
            y = ((c @ b.transpose(-1, -2)) * decay) @ dx
            y = y + (c @ state.transpose(-1, -2)) * prefix_decay[..., None]
            state = state * prefix_decay[..., -1, None, None] + torch.einsum(
                "bhqp,bhqn,bhq->bhpn", dx, b, decay[..., -1, :]
            )
        else:
            ids = seq_idx[:, start:stop]
            prev_id = (
                seq_idx[:, start - 1]
                if start > 0
                else torch.zeros(batch, device=x.device, dtype=seq_idx.dtype)
            )
            last_id = ids[:, -1]
            same_pair = (ids[:, :, None] == ids[:, None, :])[:, None]
            decay = torch.exp(segments.masked_fill(~(causal & same_pair), -torch.inf))
            y = ((c @ b.transpose(-1, -2)) * decay) @ dx
            same_prev = (ids == prev_id[:, None])[:, None, :, None]
            y = y + torch.where(
                same_prev, (c @ state.transpose(-1, -2)) * prefix_decay[..., None], 0.0
            )
            keep_state = (last_id == prev_id)[:, None, None, None]
            same_last = (ids == last_id[:, None])[:, None, :]
            end_decay = torch.where(same_last, decay[..., -1, :], 0.0)
            carried = torch.where(keep_state, state * prefix_decay[..., -1, None, None], 0.0)
            state = carried + torch.einsum("bhqp,bhqn,bhq->bhpn", dx, b, end_decay)
        y = y.transpose(1, 2)
        if D is not None:
            y = y + x[:, start:stop].to(dtype) * D.to(dtype).reshape(heads, -1)
        if z is not None:
            y = y * F.silu(z[:, start:stop].to(dtype))
        outputs.append(y.to(x.dtype))
    return torch.cat(outputs, dim=1), state


def matrix_bc_adjoint(x, delta, A, B, C, effective_dy, checkpoints, adjoints_after, chunk_size):
    batch, length, heads, channels = x.shape
    groups, nstate = B.shape[2:]
    nc = (length + chunk_size - 1) // chunk_size
    expected = (batch, nc, heads, channels, nstate)
    if checkpoints.shape != (batch, nc + 1, heads, channels, nstate):
        raise ValueError("forward checkpoints must include initial and final boundaries")
    if adjoints_after.shape != expected:
        raise ValueError("one adjoint after each chunk is required")
    group = torch.arange(heads, device=x.device) // (heads // groups)
    db, dc = torch.zeros_like(B), torch.zeros_like(C)
    for ck, start in enumerate(range(0, length, chunk_size)):
        stop = min(start + chunk_size, length)
        q = stop - start
        d = delta[:, start:stop].transpose(1, 2)
        a = d * A[None, :, None]
        lower = torch.ones(q, q, device=x.device, dtype=torch.bool).tril(-1)
        segments = torch.where(lower, a[..., :, None].expand(-1, -1, -1, q), 0).cumsum(-2)
        causal = torch.ones_like(lower).tril()
        decay = torch.exp(segments.masked_fill(~causal, -torch.inf))
        drive = d[..., None] * x[:, start:stop].transpose(1, 2)
        dy = effective_dy[:, start:stop].transpose(1, 2)
        weighted = (dy @ drive.transpose(-1, -2)) * decay
        db_head = weighted.transpose(-1, -2) @ C[:, start:stop, group].transpose(1, 2)
        db_head += (drive @ adjoints_after[:, ck]) * decay[..., -1, :, None]
        dc_head = weighted @ B[:, start:stop, group].transpose(1, 2)
        dc_head += (dy @ checkpoints[:, ck]) * torch.exp(a.cumsum(-1))[..., None]
        db[:, start:stop] = (
            db_head.reshape(batch, groups, heads // groups, q, nstate).sum(2).transpose(1, 2)
        )
        dc[:, start:stop] = (
            dc_head.reshape(batch, groups, heads // groups, q, nstate).sum(2).transpose(1, 2)
        )
    return db, dc


def matrix_decay_adjoint(x, delta, A, B, C, effective_dy, checkpoints, adjoints_after, chunk_size):
    _, length, heads, _ = x.shape
    groups = B.shape[2]
    group = torch.arange(heads, device=x.device) // (heads // groups)
    result = torch.empty_like(delta)
    for ck, start in enumerate(range(0, length, chunk_size)):
        stop = min(start + chunk_size, length)
        q = stop - start
        d = delta[:, start:stop].transpose(1, 2)
        a = d * A[None, :, None]
        lower = torch.ones(q, q, device=x.device, dtype=torch.bool).tril(-1)
        segments = torch.where(lower, a[..., :, None].expand(-1, -1, -1, q), 0).cumsum(-2)
        decay = torch.exp(segments.masked_fill(~torch.ones_like(lower).tril(), -torch.inf))
        prefix = torch.exp(a.cumsum(-1))
        drive = d[..., None] * x[:, start:stop].transpose(1, 2)
        dy = effective_dy[:, start:stop].transpose(1, 2)
        b, c = (v[:, start:stop, group].transpose(1, 2) for v in (B, C))
        local = (dy @ drive.transpose(-1, -2)) * decay * (c @ b.transpose(-1, -2))
        head = ((dy @ checkpoints[:, ck]) * c).sum(-1) * prefix
        tail = ((drive @ adjoints_after[:, ck]) * b).sum(-1) * decay[..., -1, :]
        full = (checkpoints[:, ck] * adjoints_after[:, ck]).sum((-1, -2)) * prefix[..., -1]
        for i in range(q):
            result[:, start + i] = (
                full
                + head[..., i:].sum(-1)
                + tail[..., :i].sum(-1)
                + local[..., i:, :i].sum((-1, -2))
            )
    return result


def tiled_ssd_vjp(inputs, dy, ds, *, head_tile=4, time_block=16, **options):
    if head_tile < 1 or time_block < 1:
        raise ValueError("reference tile controls must be positive")
    seq_idx = inputs.get("seq_idx")
    float_inputs = {k: v for k, v in inputs.items() if k != "seq_idx"}
    bs, t, h, p, g, n = validate(**inputs, dt_limit=options.get("dt_limit", (0.0, float("inf"))))
    if any(v.device.type != "cpu" for v in (*inputs.values(), dy, ds) if v is not None):
        raise ValueError("tiled FP64 reference requires CPU tensors")
    result = {
        "y": torch.empty((bs, t, h, p), dtype=torch.float64),
        "final_state": torch.empty((bs, h, p, n), dtype=torch.float64),
        **{"grad_" + k: torch.zeros(v.shape, dtype=torch.float64) for k, v in float_inputs.items()},
    }
    heads_per_group = h // g
    for group in range(g):
        for start in range(group * heads_per_group, (group + 1) * heads_per_group, head_tile):
            stop = min(start + head_tile, (group + 1) * heads_per_group)
            parts = {}
            for name, value in float_inputs.items():
                if name in {"x", "dt", "z"}:
                    part = value[:, :, start:stop]
                elif name in {"B", "C"}:
                    part = value[:, :, group : group + 1]
                elif name in {"A", "D", "dt_bias"}:
                    part = value[start:stop]
                elif name == "initial_states":
                    part = value[:, start:stop]
                else:
                    raise ValueError(f"unknown reference input {name}")
                parts[name] = part.detach().double().requires_grad_()
            y, state = chunked_ssd(**parts, seq_idx=seq_idx, chunk_size=time_block, **options)
            gradients = torch.autograd.grad(
                (y, state),
                tuple(parts.values()),
                (dy[:, :, start:stop].double(), ds[:, start:stop].double()),
            )
            result["y"][:, :, start:stop] = y.detach()
            result["final_state"][:, start:stop] = state.detach()
            for (name, _), gradient in zip(parts.items(), gradients):
                target = result["grad_" + name]
                if name in {"B", "C"}:
                    target[:, :, group : group + 1] += gradient
                elif name in {"x", "dt", "z"}:
                    target[:, :, start:stop] = gradient
                elif name in {"A", "D", "dt_bias"}:
                    target[start:stop] = gradient
                else:
                    target[:, start:stop] = gradient
            del parts, y, state, gradients
    return result

