import torch

from mamba_ssd.dtypes import VIEWS


def test_bf16_stores_preserve_subnormals_ties_and_nonfinite_values():
    unsigned = [
        0x00008000,
        0x00008001,
        0x00010000,
        0x00018000,
        0x00200000,
        0x007FFFFF,
        0x00800000,
        0x3F808000,
        0x3F818000,
        0x7F7FFFFF,
        0x7F800000,
        0x7FC00001,
        0x80010000,
        0xBF808000,
        0xFF800000,
    ]
    words = torch.tensor(unsigned, dtype=torch.uint32).view(torch.int32)
    source = (
        """#include <metal_stdlib>
using namespace metal;
"""
        + VIEWS
        + """
kernel void probe(device const int* X [[buffer(0)]],device bfloat* Y_data [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    SSDWrite<bfloat> Y{Y_data};Y[i]=as_type<float>(X[i]);
}
"""
    )
    y = torch.empty(words.shape, device="mps", dtype=torch.bfloat16)
    shader = torch.mps.compile_shader(source)
    shader.probe(words.to("mps"), y, threads=words.numel(), group_size=32)
    torch.mps.synchronize()
    expected = words.view(torch.float32).to(torch.bfloat16)
    actual = y.cpu()
    finite = ~torch.isnan(expected.float())
    torch.testing.assert_close(
        actual.view(torch.uint16)[finite], expected.view(torch.uint16)[finite], rtol=0, atol=0
    )
    assert torch.isnan(actual.float()[~finite]).all()


def test_bf16_reads_preserve_subnormal_storage_bits():
    words = torch.tensor([1, 32, 64, 127, 128, 32769, 0x3F80], dtype=torch.uint16)
    x = words.view(torch.bfloat16)
    source = (
        """#include <metal_stdlib>
using namespace metal;
"""
        + VIEWS
        + """
kernel void probe(device const bfloat* X_data [[buffer(0)]],device int* Y [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    SSDRead<bfloat> X{X_data};Y[i]=as_type<int>(X[i]);
}
"""
    )
    y = torch.empty(words.shape, device="mps", dtype=torch.int32)
    shader = torch.mps.compile_shader(source)
    shader.probe(x.to("mps"), y, threads=words.numel(), group_size=32)
    torch.mps.synchronize()
    torch.testing.assert_close(y.cpu(), x.float().view(torch.int32), rtol=0, atol=0)

