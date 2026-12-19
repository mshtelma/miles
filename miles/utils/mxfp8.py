import torch


MXFP8_GROUP_SIZE = 32
TE_MXFP8_ROW_ALIGNMENT = 32

MXFP8_SKIP_WEIGHT_SUBSTRINGS = (
    "layernorm",
    "embed",
    "router",
    "mlp.gate.",
    "norm",
    "lm_head",
    "eh_proj",
    "weights_proj",
    "head.",
    "wo_a",
    "ffn.gate.",
    "compressor.",
)

MXFP8_SOURCE_FP8_DTYPES = (torch.float8_e4m3fn,) + (
    (torch.float8_e4m3fnuz,)
    if hasattr(torch, "float8_e4m3fnuz")
    else ()  # config-access-exempt: PyTorch builds differ in float8_e4m3fnuz availability
)


def should_use_mxfp8(
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    skip_substrings: tuple[str, ...] = MXFP8_SKIP_WEIGHT_SUBSTRINGS,
    allow_source_fp8: bool = False,
) -> bool:
    """Whether a checkpoint tensor belongs in the MXFP8 rollout layout."""
    if not name.endswith(".weight") or any(substring in name for substring in skip_substrings):
        return False
    if len(shape) < 2:
        return False
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if allow_source_fp8:
        allowed_dtypes += MXFP8_SOURCE_FP8_DTYPES
    return dtype in allowed_dtypes and shape[-1] % MXFP8_GROUP_SIZE == 0


FP8_E4M3_MAX = 448.0


def te_quantizes_mxfp8(device: torch.device) -> bool:
    """Whether ``mxfp8_quantize`` uses TE's kernels on ``device``: TE builds its MXFP8 quantize kernel for sm_100 and
    later (before, its body is compiled out), and miles' Hopper test of it is disabled, so Hopper GPUs and CPU tensors
    take the PyTorch path, which writes the same bytes."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (10, 0)


def _float_to_e8m0(value: torch.Tensor) -> torch.Tensor:
    """TE's float_to_e8m0 for non-negative FP32 values: the biased exponent rounded up (toward +inf) to a power of
    two, saturating at 0xFE; zero is 0x00, inf 0xFE, NaN 0xFF."""
    bits = value.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa > 0) & (exponent != 0xFE) & ~((exponent == 0) & (mantissa <= 0x400000))
    biased = exponent + round_up.to(torch.int32)
    biased = torch.where(value == 0, 0, biased)
    biased = torch.where(torch.isinf(value), 0xFE, biased)
    return torch.where(torch.isnan(value), 0xFF, biased).to(torch.uint8)


def _exp2_reciprocal(biased: torch.Tensor) -> torch.Tensor:
    """TE's exp2f_rcp: 2 ** (127 - biased) in FP32, exactly (254 gives the subnormal 2 ** -127, 255 NaN)."""
    exponent = biased.to(torch.int32)
    bits = torch.where(exponent == 254, 0x00400000, (254 - exponent) << 23)
    return torch.where(exponent == 255, torch.nan, bits.view(torch.float32))


def _mxfp8_quantize_reference(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """TE's rowwise MXFP8 quantization in PyTorch, byte for byte (its quantize kernel, as TE's cast tests reference
    it): per block of 32 an E8M0 scale, the block's amax over 448 rounded up to a power of two, and the values times
    its exact reciprocal, rounded to nearest-even E4M3 with saturation. Returns what ``mxfp8_quantize`` returns."""
    k = weight.shape[-1]
    blocks = weight.reshape(-1, k // MXFP8_GROUP_SIZE, MXFP8_GROUP_SIZE).to(torch.float32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # TE's Quantized_Limits<fp8e4m3>::max_norm_rcp: 1/448 rounded to FP32
    biased = _float_to_e8m0(amax * torch.tensor(1.0 / FP8_E4M3_MAX, dtype=torch.float32, device=weight.device))
    values = (blocks * _exp2_reciprocal(biased)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return values.view(weight.shape), biased.view(*weight.shape[:-1], k // MXFP8_GROUP_SIZE)


def mxfp8_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor to rowwise MXFP8 with compact, unswizzled scales."""
    weight = weight.contiguous()
    k = weight.shape[-1]
    if k % MXFP8_GROUP_SIZE != 0:
        raise ValueError(f"Last dim {k} must be divisible by {MXFP8_GROUP_SIZE} for MXFP8.")
    if not te_quantizes_mxfp8(weight.device):
        return _mxfp8_quantize_reference(weight)
    from transformer_engine.pytorch import MXFP8Quantizer
    from transformer_engine.pytorch.constants import TE_DType

    weight_flat = weight.view(-1, k)
    num_rows = weight_flat.shape[0]
    pad_rows = (-num_rows) % TE_MXFP8_ROW_ALIGNMENT
    if pad_rows:
        padding = torch.zeros((pad_rows, k), device=weight.device, dtype=weight.dtype)
        weight_flat = torch.cat((weight_flat, padding), dim=0)

    quantizer = MXFP8Quantizer(
        fp8_dtype=TE_DType[torch.float8_e4m3fn],
        rowwise=True,
        columnwise=False,
    )
    quantized = quantizer.quantize(weight_flat)
    qweight = quantized._rowwise_data[:num_rows, :k].contiguous()
    qweight = qweight.view(torch.float8_e4m3fn).view_as(weight)
    scale = quantized._rowwise_scale_inv[:num_rows, : k // MXFP8_GROUP_SIZE]
    scale = scale.contiguous().view(*weight.shape[:-1], k // MXFP8_GROUP_SIZE)
    return qweight, scale
