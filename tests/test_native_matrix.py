import pytest
import torch
from test_reference import inputs

from mamba_ssd import matrix
from mamba_ssd.block_validation import identical
from mamba_ssd.native import NativeMatrixRunner

SCENARIOS = (
    (1, 1, 8, 0, False, False, False),
    (7, 2, 8, 1, True, True, True),
    (8, 4, 8, 2, False, True, True),
    (9, 1, 8, 0, True, False, True),
    (33, 2, 16, 1, False, True, False),
    (65, 4, 32, 2, True, True, True),
)


def native_inputs(length, groups, dtype, d_mode, gate, bias):
    cpu = inputs(length, groups, torch.float32)
    for name in ("x", "dt", "B", "C", "z"):
        cpu[name] = cpu[name].to(dtype)
    if not d_mode:
        cpu.pop("D")
    elif d_mode == 2:
        cpu["D"] = cpu["D"][:, None].expand(4, 3).clone()
    if not gate:
        cpu.pop("z")
    if not bias:
        cpu.pop("dt_bias")
    if length == 1:
        cpu.pop("initial_states")
    if length == 9:
        cpu["x"] = cpu["x"].repeat_interleave(2, -1)[..., ::2]
    return cpu


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("length,groups,chunk,d_mode,gate,bias,save", SCENARIOS)
def test_native_matrix_matches_actual_mps_stage_outputs(dtype, length, groups, chunk, d_mode, gate, bias, save):
    cpu = native_inputs(length, groups, dtype, d_mode, gate, bias)
    before = {k: v.clone() for k, v in cpu.items()}
    with NativeMatrixRunner(**cpu, chunk_size=chunk, dt_softplus=True,
                           dt_limit=(0.01, 0.8), save_pre_gate=save) as runner:
        with pytest.raises(ValueError, match="before downloading"):
            runner.outputs()
        gpu = [v.to("mps") for v in runner.inputs]
        expected = matrix.forward(tuple(runner.config.items()), gpu)
        torch.mps.synchronize()
        runner.run(repeats=2)
        actual = runner.outputs()
        names = ("Y", "Final", "Checkpoints", "PreGate") if save else ("Y", "Final", "Checkpoints")
        assert tuple(actual) == names
        for name, target in zip(names, expected):
            assert identical(actual[name], target.cpu()), name
        assert identical(actual["Checkpoints"][:, -1], actual["Final"])
        for name, original in zip(runner.input_names, runner.inputs):
            assert identical(runner.download(name), original), name
        assert runner.compiler_options["languageVersion"] in (196609, 196610, 262144)
        assert runner.compiler_options["mathMode"] == 0
        assert runner.compiler_options["mathFloatingPointFunctions"] == 1
    assert all(identical(v, before[k]) for k, v in cpu.items())
    with pytest.raises(ValueError, match="closed"):
        runner.run()


@pytest.mark.parametrize("invalid", ("chunk", "packed", "double", "bias_dtype", "offset_limit"))
def test_native_matrix_rejects_unsupported_boundaries(invalid):
    cpu = inputs(7, 2, torch.float32)
    opts = {"chunk_size": 8}
    if invalid == "chunk":
        opts["chunk_size"] = 7
        error, message = ValueError, "divisible by 8"
    elif invalid == "packed":
        opts["seq_idx"] = torch.zeros((2, 7), dtype=torch.int32)
        error, message = NotImplementedError, "packed"
    elif invalid == "double":
        cpu["x"] = cpu["x"].double()
        error, message = NotImplementedError, "FP32, FP16 or BF16"
    elif invalid == "bias_dtype":
        cpu["dt_bias"] = cpu["dt_bias"].half()
        error, message = NotImplementedError, "FP32"
    else:
        opts["chunk_size"] = 2**32
        error, message = NotImplementedError, "uint"
    with pytest.raises(error, match=message):
        NativeMatrixRunner(**cpu, **opts)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_native_matrix_independent_FP32_dt_storage(dtype):
    cpu = native_inputs(9, 2, dtype, 1, True, True)
    cpu["dt"] = cpu["dt"].float()
    with NativeMatrixRunner(**cpu, chunk_size=8, dt_softplus=True, save_pre_gate=True) as runner:
        expected = matrix.forward(tuple(runner.config.items()), [v.to("mps") for v in runner.inputs])
        torch.mps.synchronize()
        runner.run()
        assert runner.config["TYPE_DT"] == 0 and runner.config["TYPE_X"] != 0
        assert all(identical(a, b.cpu()) for a, b in zip(runner.outputs().values(), expected))


def test_native_matrix_rejects_device_pointer_at_CPU_upload_boundary():
    gpu = {k: v.to("mps") for k, v in inputs(1, 1, torch.float32).items()}
    with pytest.raises(ValueError, match="CPU tensors"):
        NativeMatrixRunner(**gpu, chunk_size=8)


def test_native_matrix_rejects_download_of_inactive_pre_gate():
    with NativeMatrixRunner(**inputs(1, 1, torch.float32), chunk_size=8) as runner:
        runner.run()
        assert "PreGate" not in runner.outputs()
        with pytest.raises(ValueError, match="inactive"):
            runner.download("PreGate")


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_native_matrix_lossless_download_ranges(dtype):
    cpu = native_inputs(9, 2, dtype, 1, True, True)
    with NativeMatrixRunner(**cpu, chunk_size=8, dt_softplus=True) as runner:
        expected = cpu["x"].reshape(-1)
        assert identical(runner.download("X", start=3, count=7), expected[3:10])
        assert identical(runner.download("X", start=expected.numel()-1), expected[-1:])
        assert runner.download("X", start=expected.numel(), count=0).numel() == 0
        with pytest.raises(ValueError, match="range"):
            runner.download("X", start=-1, count=1)
        with pytest.raises(ValueError, match="range"):
            runner.download("X", start=expected.numel(), count=1)
        runner.run()
        y = runner.outputs()["Y"].reshape(-1)
        assert identical(runner.download("Y", start=2, count=11), y[2:13])


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_exact_bits_for_single_element_strided_views(dtype):
    strided = torch.tensor([-0.0, 37.0], dtype=dtype)[::2]
    assert strided.stride() == (2,) and strided.is_contiguous()
    assert identical(strided, torch.tensor([-0.0], dtype=dtype))
    assert not identical(strided, torch.tensor([0.0], dtype=dtype))

