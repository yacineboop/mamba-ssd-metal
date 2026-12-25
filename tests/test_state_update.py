import pytest
import torch
from test_reference import inputs

from mamba_ssd.metal import ssm_step
from mamba_ssd.reference import recurrent_ssd


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("groups", (1, 2, 4))
@pytest.mark.parametrize("algorithm", ("recurrent", "matrix"))
@pytest.mark.parametrize("packed", (False, True))
def test_repeated_state_update_values_resets_and_cache_ownership(dtype, groups, algorithm, packed):
    data = {"x", "dt", "B", "C", "z"}
    cpu = {
        name: value.to(dtype if name in data else torch.float32)
        for name, value in inputs(7, groups, torch.float32).items()
    }
    cpu["D"] = cpu["D"][:, None].expand(4, 3).clone()
    ids = torch.tensor(
        [[0, 0, 1, 1, 1, 2, 2], [0, 1, 1, 1, 2, 2, 2]], dtype=torch.int32
    ) if packed else torch.zeros((2, 7), dtype=torch.int32)
    opts = {"dt_softplus": True, "dt_limit": (0.01, 0.8)}
    policy = {"algorithm": algorithm}
    if algorithm == "matrix":
        policy.update(reduction="deterministic_parallel_native", checkpoint_stride=8)

    with torch.no_grad():
        ideal = {name: value.double() for name, value in cpu.items()}
        gpu = {name: value.to("mps") for name, value in cpu.items()}
        originals = {name: value.clone() for name, value in gpu.items()}
        state = gpu["initial_states"]
        cache = state.clone()
        cache_alias = cache
        cache_address = cache.data_ptr()
        for t in range(7):
            previous = ids[:, t - 1] if t else torch.zeros(2, dtype=torch.int32)
            reset = (ids[:, t] != previous).to(torch.int32)[:, None]
            part = {
                name: value[:, t : t + 1] if name in data else value
                for name, value in gpu.items()
            }
            part["initial_states"] = state
            old_state = state.clone()
            seq_opts = {"seq_idx": reset.to("mps")} if packed else {}
            y, updated = ssm_step(**part, **seq_opts, **opts, **policy)
            expected_y, expected_state = recurrent_ssd(
                **{
                    name: value[:, : t + 1] if name in data else value
                    for name, value in ideal.items()
                },
                seq_idx=ids[:, : t + 1],
                **opts,
            )
            assert y.dtype == dtype and updated.dtype == torch.float32
            torch.testing.assert_close(
                y.cpu().double(), expected_y[:, -1:].to(dtype).double(),
                rtol=max(torch.finfo(dtype).eps, 3e-5), atol=3e-5,
            )
            torch.testing.assert_close(
                updated.cpu().double(), expected_state, rtol=3e-5, atol=3e-5
            )
            torch.testing.assert_close(state, old_state, rtol=0, atol=0)
            assert updated.data_ptr() != state.data_ptr()
            cache.copy_(updated)
            assert cache_alias.data_ptr() == cache_address
            torch.testing.assert_close(cache_alias, updated, rtol=0, atol=0)
            state = updated
        for name, value in gpu.items():
            torch.testing.assert_close(value, originals[name], rtol=0, atol=0)

