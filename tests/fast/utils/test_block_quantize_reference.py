"""The PyTorch NVFP4 and MXFP8 encoders that run where TE's kernels cannot (Hopper GPUs, CPU tensors).

TE's NVFP4 kernels need Blackwell's FP4 conversion instructions and its MXFP8 quantize kernel is built for sm_100 and
later, so on H100 ``nvfp4_quantize_1d`` and ``mxfp8_quantize`` (the weight sync's encoders, and merged expert QAT's)
run these instead. They must write the bytes TE's kernels write: NVFP4 is checked against TE's own NVFP4 reference
(which TE's tests hold exact to its kernels), MXFP8 against the rules of TE's kernel and cast-test reference. Against the
kernels themselves: tests/fast-gpu/test_inkling2_merged_expert_qat.py, on Blackwell.
"""

import pytest
import torch

from miles.utils import mxfp8, nvfp4
from miles.utils.mxfp8 import mxfp8_quantize
from miles.utils.nvfp4 import nvfp4_quantize_1d
from miles_plugins.mbridge.inkling2 import dequantize_mxfp8, dequantize_nvfp4


def _weight(rows: int, cols: int, regime: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(rows * 7 + cols + len(regime))
    weight = torch.randn(rows, cols, generator=g)
    if regime == "outlier":
        weight[rows // 2, cols // 3] = 300.0   # one large value sets the global scale; most blocks round small
    elif regime == "tiny":
        weight = weight * 1e-30
    elif regime == "zero_block":
        weight[:, :32] = 0.0
    elif regime == "ties":
        # values that land exactly on E2M1 midpoints after scaling (amax 6 maps to scale 1 per block)
        weight = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * (cols // 8)).repeat(rows, 1)
        weight[:, 1::2] *= -1
    return weight.to(torch.bfloat16)


# --- NVFP4 ---------------------------------------------------------------------------------------------------------


def test_e2m1_codes_round_to_nearest_even_with_tes_thresholds():
    values = torch.tensor([0.0, -0.0, 0.25, 0.26, 0.75, 1.25, 1.26, 1.75, 2.5, 2.6, 3.5, 5.0, 5.1, 6.0, -0.25, -0.3, -6.0])
    expected = torch.tensor([0, 0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8, 9, 15], dtype=torch.uint8)
    assert torch.equal(nvfp4._fp4_e2m1_codes(values), expected)


@pytest.mark.parametrize("regime", ["normal", "outlier", "tiny", "zero_block", "ties"])
@pytest.mark.parametrize("shape", [(32, 64), (48, 256), (5, 128)])
def test_nvfp4_reference_writes_tes_reference_bytes(shape, regime):
    reference = pytest.importorskip("transformer_engine.pytorch.custom_recipes.quantization_ref_nvfp4")
    weight = _weight(*shape, regime)
    amax = weight.abs().max().to(torch.float32).view(1)
    expected_packed, expected_scale = reference.NVFP4QuantizerRef._quantize_blockwise_reference(
        weight, amax, 16, 1, pow_2_scales=False, eps=0.0
    )
    packed, scale, decode = nvfp4_quantize_1d(weight, clear_negative_zero=False)
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale.view(torch.uint8), expected_scale.view(torch.uint8))
    encode = torch.div(torch.tensor(448.0 * 6.0), amax).clamp(max=torch.finfo(torch.float32).max)
    encode = torch.where(encode == 0, torch.ones_like(encode), encode)
    assert torch.equal(decode.view(1), torch.div(1.0, encode))


def test_nvfp4_reference_clears_negative_zero_as_the_te_path_does():
    weight = _weight(16, 64, "outlier")
    raw, _, _ = nvfp4_quantize_1d(weight, clear_negative_zero=False)
    cleared, _, _ = nvfp4_quantize_1d(weight)
    assert ((raw & 0x0F) == 0x08).any(), "the outlier regime rounds small negatives to -0"
    assert not ((cleared & 0x0F) == 0x08).any() and not ((cleared & 0xF0) == 0x80).any()
    assert torch.equal(nvfp4._clear_negative_zero(raw), cleared)


def test_nvfp4_reference_round_trips_within_half_a_step():
    weight = _weight(64, 256, "normal")
    packed, scale, decode = nvfp4_quantize_1d(weight)
    denominator = torch.tensor(448.0 * 6.0)
    restored = dequantize_nvfp4(packed, scale, decode * denominator, denominator).float()
    blocks = weight.float().view(64, 16, 16)
    # rounding moves a value by at most half of E2M1's widest gap (4 to 6), a sixth of the block's amax at the block
    # scale that maps it to 6; the E4M3 rounding of that scale (below 1/16) and the clamp at 6 stay within a third
    bound = blocks.abs().amax(-1, keepdim=True) * (1 / 3 + 1 / 16)
    assert ((restored.view(64, 16, 16) - blocks).abs() <= bound).all()


def test_nvfp4_reference_refuses_4over6(monkeypatch):
    monkeypatch.setenv("NVTE_NVFP4_4OVER6", "weights")
    with pytest.raises(NotImplementedError, match="4over6"):
        nvfp4_quantize_1d(_weight(16, 64, "normal"))


# --- MXFP8 ---------------------------------------------------------------------------------------------------------


def test_e8m0_rounds_up_to_a_power_of_two_and_saturates():
    values = torch.tensor([0.0, 1.0, 1.5, 0.75, 2.0**-127, 2.0**-126 * 1.5, 3.0e38, float("inf"), float("nan")])
    expected = torch.tensor([0, 127, 128, 127, 0, 2, 0xFE, 0xFE, 0xFF], dtype=torch.uint8)
    assert torch.equal(mxfp8._float_to_e8m0(values), expected)


def test_exp2_reciprocal_is_exact():
    biased = torch.tensor([0, 1, 127, 128, 253, 254, 255], dtype=torch.uint8)
    out = mxfp8._exp2_reciprocal(biased)
    expected = torch.tensor([2.0**127, 2.0**126, 1.0, 0.5, 2.0**-126, 2.0**-127])
    assert torch.equal(out[:-1], expected) and torch.isnan(out[-1])


def test_mxfp8_reference_maps_each_blocks_amax_within_448():
    weight = torch.zeros(2, 64, dtype=torch.bfloat16)
    weight[0, :32] = torch.linspace(-448, 448, 32)   # amax 448: scale 2^0, values as they are
    weight[0, 32:] = torch.linspace(-1, 1, 32)       # amax 1: 1/448 rounds up to 2^-8
    weight[1, :32] = 0.0                             # an empty block: scale 0x00, values 0
    weight[1, 32:] = 450.0                           # just over 448 (BF16 has no 449): the next power of two
    values, scales = mxfp8_quantize(weight)
    assert scales.dtype == torch.uint8 and scales.tolist() == [[127, 119], [0, 128]]
    assert values.dtype == torch.float8_e4m3fn and values.shape == weight.shape
    assert values.float().abs().max() <= 448
    assert torch.equal(values[1, :32].float(), torch.zeros(32))


def test_mxfp8_reference_round_trips_within_half_a_step():
    weight = _weight(64, 256, "normal")
    restored = dequantize_mxfp8(*mxfp8_quantize(weight)).float()
    # E4M3 keeps 3 mantissa bits: rounding to nearest is within 2^-4 of a value (relative), above its subnormals
    big = weight.float().abs() > 2.0**-6 * weight.float().abs().view(64, 8, 32).amax(-1).repeat_interleave(32, -1)
    assert ((restored - weight.float()).abs()[big] <= weight.float().abs()[big] * 2.0**-4).all()


def test_mxfp8_reference_encodes_bf16s_largest_values():
    weight = torch.full((2, 64), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    weight[1] *= -1
    values, scales = mxfp8_quantize(weight)
    # 2^128 - 2^120 over 448 rounds up to the scale 2^120 (biased 247), at which the values are 255: E4M3's 256
    assert torch.equal(scales, torch.full((2, 2), 247, dtype=torch.uint8))
    assert torch.equal(values.float(), torch.tensor([[256.0], [-256.0]]).expand(2, 64))


def test_mxfp8_reference_keeps_leading_dimensions():
    weight = _weight(6, 64, "normal").view(2, 3, 64)
    values, scales = mxfp8_quantize(weight)
    assert values.shape == (2, 3, 64) and scales.shape == (2, 3, 2)


def test_te_kernels_are_used_on_blackwell_only(monkeypatch):
    cpu = torch.device("cpu")
    assert not nvfp4.te_quantizes_fp4(cpu) and not mxfp8.te_quantizes_mxfp8(cpu)
    cuda = torch.device("cuda", 0)
    for capability, on_te in (((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        assert nvfp4.te_quantizes_fp4(cuda) is on_te and mxfp8.te_quantizes_mxfp8(cuda) is on_te
