"""Merged LoRA expert QAT for Inkling 2 against the sync's own encoder (CUDA and TE).

A routed expert's GEMM under --lora-expert-qat runs on ``straight_through_expert_weight(merged, fmt)``. Its value must
be the bytes the merged sync sends (quantize_params_inkling2), decoded the way the engine decodes them, bit for bit;
its gradient is the identity to the merged weight. The CPU tests of the merge and the gradient routing are in
tests/fast/backends/megatron_utils/lora/native/test_merged_sync_expert_qat.py.
"""

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, suite="stage-b-2-gpu-h200", labels=["miles-plugin"], hardware=["hopper", "blackwell"], num_gpus=1
)

pytest.importorskip("transformer_engine")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_inkling2 import (  # noqa: E402
    quantize_params_inkling2,
)
from miles_plugins.mbridge.inkling2 import dequantize_mxfp8, dequantize_nvfp4  # noqa: E402
from miles_plugins.models.inkling2.ops import served_expert_weight, straight_through_expert_weight  # noqa: E402

PREFIX = "model.llm.layers.3.mlp.experts.0."
INTERMEDIATE, HIDDEN = 128, 256


def _sync_decoded(merged_fc1: torch.Tensor, merged_fc2: torch.Tensor, fmt: str):
    """The expert as the engine decodes what the merged sync sends for it."""
    config = {
        "quant_method": "inkling2",
        "expert_formats": {
            "model.llm.layers.3.mlp.experts.w13_weight": fmt,
            "model.llm.layers.3.mlp.experts.w2_weight": fmt,
        },
    }
    gate, up = merged_fc1.chunk(2, dim=0)
    fc1 = dict(
        quantize_params_inkling2([(PREFIX + "gate_proj.weight", gate), (PREFIX + "up_proj.weight", up)], config)
    )
    fc2 = quantize_params_inkling2([(PREFIX + "down_proj.weight", merged_fc2)], config)
    if fmt == "nvfp4":
        w13 = dequantize_nvfp4(
            fc1[PREFIX + "w13_weight"],
            fc1[PREFIX + "w13_weight_scale"],
            fc1[PREFIX + "w13_weight_amax"],
            fc1[PREFIX + "w13_weight_outer_scale_denominator"],
        )
        w2 = dequantize_nvfp4(
            fc2[PREFIX + "w2_weight"],
            fc2[PREFIX + "w2_weight_scale"],
            fc2[PREFIX + "w2_weight_amax"],
            fc2[PREFIX + "w2_weight_outer_scale_denominator"],
        )
    else:
        w13 = dequantize_mxfp8(fc1[PREFIX + "w13_weight"], fc1[PREFIX + "w13_weight_scale"])
        w2 = dequantize_mxfp8(fc2[PREFIX + "w2_weight"], fc2[PREFIX + "w2_weight_scale"])
    # the engine's rows are [g0, u0, g1, u1, ...]; the trainer's fc1 rows are [gate; up]
    w13 = w13.view(INTERMEDIATE, 2, HIDDEN).transpose(0, 1).reshape(2 * INTERMEDIATE, HIDDEN)
    return w13, w2


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_expert_forward_is_the_bytes_the_sync_sends(fmt):
    torch.manual_seed(0)
    device = torch.device("cuda")
    base_fc1 = torch.randn(2 * INTERMEDIATE, HIDDEN, device=device).to(torch.bfloat16)
    base_fc2 = torch.randn(HIDDEN, INTERMEDIATE, device=device).to(torch.bfloat16)
    delta_fc1 = 1e-2 * torch.randn(2 * INTERMEDIATE, HIDDEN, device=device)
    delta_fc2 = 1e-2 * torch.randn(HIDDEN, INTERMEDIATE, device=device)
    merged_fc1 = (base_fc1.float() + delta_fc1).to(torch.bfloat16)
    merged_fc2 = (base_fc2.float() + delta_fc2).to(torch.bfloat16)

    synced_fc1, synced_fc2 = _sync_decoded(merged_fc1, merged_fc2, fmt)
    forward_fc1 = straight_through_expert_weight(merged_fc1, fmt)
    forward_fc2 = straight_through_expert_weight(merged_fc2, fmt)
    assert torch.equal(forward_fc1.view(torch.int16), synced_fc1.view(torch.int16))
    assert torch.equal(forward_fc2.view(torch.int16), synced_fc2.view(torch.int16))
    assert torch.equal(served_expert_weight(merged_fc1, fmt).view(torch.int16), synced_fc1.view(torch.int16))


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_straight_through_gradient_is_the_identity_to_the_merged_weight(fmt):
    torch.manual_seed(0)
    merged = torch.randn(2 * INTERMEDIATE, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    straight_through_expert_weight(merged, fmt).float().sum().backward()
    assert torch.equal(merged.grad.float(), torch.ones_like(merged, dtype=torch.float32))
