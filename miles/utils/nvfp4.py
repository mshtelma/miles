import os

import torch

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16
TE_NVFP4_ROW_ALIGNMENT = 16


def nvfp4_weight_e4m3_max() -> int:
    if os.getenv("NVTE_NVFP4_4OVER6", "").strip().lower() in ("weights", "all") and os.getenv(
        "NVTE_NVFP4_4OVER6_E4M3_USE_256", "all"
    ).strip().lower() in ("weights", "all"):
        return 256
    return int(FP8_E4M3_MAX)


def nvfp4_global_encode_scale_te(
    global_amax: torch.Tensor,
    nvfp4_e4m3_max: int = int(FP8_E4M3_MAX),
) -> torch.Tensor:
    # Python scalar operands are passed to device kernels without allocating
    # and copying scalar tensors. Both supported numerators (1536 and 2688)
    # are exactly representable in FP32.
    global_encode_scale = torch.div(float(nvfp4_e4m3_max) * FP4_E2M1_MAX, global_amax.to(torch.float32)).clamp_max(
        torch.finfo(torch.float32).max
    )
    # A Python conditional on a CUDA scalar synchronizes once per expert
    # quantization during weight publication. Keep the TE zero-scale rule on
    # device for scalar and batched amax alike.
    return torch.where(global_encode_scale == 0.0, 1.0, global_encode_scale)


def nvfp4_global_decode_scale_te(
    global_amax: torch.Tensor,
    nvfp4_e4m3_max: int = int(FP8_E4M3_MAX),
) -> torch.Tensor:
    return torch.div(1.0, nvfp4_global_encode_scale_te(global_amax, nvfp4_e4m3_max))


def _nvfp4_4over6_enabled() -> bool:
    return os.getenv("NVTE_NVFP4_4OVER6", "").strip().lower() in ("weights", "all")


def _clear_negative_zero(qweight: torch.Tensor) -> torch.Tensor:
    # E2M1 has +0 (0x0) and -0 (0x8), and TE gives a value that rounds to zero that value's sign: a weight
    # near zero would flip between them with no change in value.
    low, high = qweight & 0x0F, qweight & 0xF0
    return torch.where(high == 0x80, 0, high) | torch.where(low == 0x08, 0, low)


def _pad_rows_for_te_quantizer(weight: torch.Tensor) -> torch.Tensor:
    pad_rows = (-weight.shape[0]) % TE_NVFP4_ROW_ALIGNMENT
    if pad_rows == 0:
        return weight
    padding = torch.zeros((pad_rows, weight.shape[1]), device=weight.device, dtype=weight.dtype)
    return torch.cat((weight, padding), dim=0)


def te_quantizes_fp4(device: torch.device) -> bool:
    """Whether TE's NVFP4 kernels run on ``device``: they convert with Blackwell's FP4 instructions (sm_100 and later),
    so Hopper GPUs and CPU tensors take ``nvfp4_quantize_1d``'s PyTorch path instead."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (10, 0)


def _fp4_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """E2M1 codes of values already scaled into [-6, 6], as TE rounds them: to nearest, ties to even (the thresholds
    of TE's NVFP4 reference, cast_to_fp4x2), with the sign bit for x < 0 (so -0.0 encodes as +0)."""
    a = x.abs()
    magnitude = (a > 0.25).to(torch.uint8)
    for threshold, inclusive in ((0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False)):
        magnitude += (a >= threshold) if inclusive else (a > threshold)
    return magnitude | ((x < 0).to(torch.uint8) << 3)


def _nvfp4_quantize_1d_reference(
    weight: torch.Tensor, *, clear_negative_zero: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TE's NVFP4 1D quantization in PyTorch, byte for byte: the math of TE's NVFP4 reference
    (custom_recipes/quantization_ref_nvfp4.py, which TE's tests hold exact to its kernels), for one 2D weight.

    A global FP32 scale maps the tensor's amax onto E4M3's 448 times E2M1's 6; each block of 16 gets an E4M3 decode
    scale, and its values are scaled by the exact reciprocal of block scale times global decode scale, then rounded to
    E2M1. Returns what ``nvfp4_quantize_1d`` returns.
    """
    if _nvfp4_4over6_enabled():
        raise NotImplementedError("NVFP4 4over6 quantization runs on TE's Blackwell kernels only")
    num_rows, num_cols = weight.shape
    if num_cols % NVFP4_GROUP_SIZE:
        raise ValueError(f"Last dim {num_cols} must be divisible by {NVFP4_GROUP_SIZE} for NVFP4.")
    fp32_max = torch.finfo(torch.float32).max
    blocks = weight.view(num_rows, num_cols // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE).to(torch.float32)
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    global_encode = nvfp4_global_encode_scale_te(block_amax.amax())
    global_decode = torch.div(1.0, global_encode)
    # as the kernel: the E2M1 reciprocal folded into the global multiplier, the final reciprocal exact
    multiplier = global_encode * torch.reciprocal(torch.tensor(FP4_E2M1_MAX, dtype=torch.float32, device=weight.device))
    block_scale = (block_amax * multiplier).clamp(max=fp32_max).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    block_scale = block_scale.to(torch.float8_e4m3fn)
    encode = torch.div(1.0, block_scale.to(torch.float32) * global_decode).clamp(max=fp32_max)
    scaled = (blocks * encode).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX).view(num_rows, num_cols)
    codes = _fp4_e2m1_codes(scaled)
    qweight = codes[:, ::2] | (codes[:, 1::2] << 4)
    if clear_negative_zero:
        qweight = _clear_negative_zero(qweight)
    return qweight.contiguous(), block_scale.squeeze(-1).contiguous(), global_decode


def nvfp4_quantize_1d(
    weight: torch.Tensor,
    *,
    clear_negative_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = weight.contiguous()
    if not te_quantizes_fp4(weight.device):
        return _nvfp4_quantize_1d_reference(weight, clear_negative_zero=clear_negative_zero)
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    num_rows, num_cols = weight.shape
    nvfp4_e4m3_max = nvfp4_weight_e4m3_max()

    quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=False,
        with_amax_reduction=False,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=False,
        stochastic_rounding=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=_nvfp4_4over6_enabled(),
        nvfp4_e4m3_max=nvfp4_e4m3_max,
        nvfp4_4over6_err_mode=os.getenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE").strip().upper(),
        with_random_sign_mask=False,
    )

    quantized = quantizer.quantize(_pad_rows_for_te_quantizer(weight))
    qweight = quantized._rowwise_data[:num_rows, : num_cols // 2]
    if clear_negative_zero:
        qweight = _clear_negative_zero(qweight)
    qweight = qweight.contiguous()
    block_scale = quantized._rowwise_scale_inv[:num_rows, : num_cols // NVFP4_GROUP_SIZE].contiguous()
    amax = quantized._amax_rowwise.reshape(-1)[0]
    return qweight, block_scale.view(torch.float8_e4m3fn), nvfp4_global_decode_scale_te(amax, nvfp4_e4m3_max)


def nvfp4_quantize_1d_pair(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    clear_negative_zero: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    if first.dim() != 2 or second.dim() != 2:
        raise ValueError("nvfp4_quantize_1d_pair expects two 2D tensors.")
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            f"NVFP4 paired quantization requires matching K dimensions, got {first.shape[1]} and {second.shape[1]}."
        )

    first_rows = first.shape[0]
    combined = _contiguous_pair_view(first, second)
    if combined is None:
        combined = torch.cat((first.contiguous(), second.contiguous()), dim=0)
    combined_qweight, combined_block_scale, global_scale = nvfp4_quantize_1d(
        combined, clear_negative_zero=clear_negative_zero
    )
    first_result = (
        combined_qweight[:first_rows].contiguous(),
        combined_block_scale[:first_rows].contiguous(),
        global_scale.clone(),
    )
    second_result = (
        combined_qweight[first_rows:].contiguous(),
        combined_block_scale[first_rows:].contiguous(),
        global_scale.clone(),
    )
    return first_result, second_result


def _contiguous_pair_view(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor | None:
    if not first.is_contiguous() or not second.is_contiguous():
        return None
    if first.device != second.device or first.dtype != second.dtype or first.stride() != second.stride():
        return None
    if first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr():
        return None
    if first.storage_offset() + first.numel() != second.storage_offset():
        return None

    try:
        return first.as_strided(
            (first.shape[0] + second.shape[0], first.shape[1]),
            first.stride(),
            first.storage_offset(),
        )
    except RuntimeError:
        return None
