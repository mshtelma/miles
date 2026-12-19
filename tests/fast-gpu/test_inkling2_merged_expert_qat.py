"""Merged LoRA expert QAT for Inkling 2 against the sync's own encoder (CUDA and TE).

A routed expert's GEMM under --lora-expert-qat runs on ``straight_through_expert_weight(merged, fmt)``. Its value must
be the bytes the merged sync sends (quantize_params_inkling2), decoded the way the engine decodes them, bit for bit;
its gradient is the identity to the merged weight, and through TE's grouped GEMM (built as Megatron builds it, with
gradient-accumulation fusion on) the merged experts' weight gradients reach the LoRA factors. On Blackwell the sync's
encoders are TE's kernels; elsewhere (H100) miles' PyTorch encoders, which must write the kernels' bytes (checked here on
Blackwell). The CPU tests of the merge, the gradient routing and the PyTorch encoders are in
tests/fast/backends/megatron_utils/lora/native/test_merged_sync_expert_qat.py and tests/fast/utils.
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
    fc2 = dict(quantize_params_inkling2([(PREFIX + "down_proj.weight", merged_fc2)], config))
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


def _blackwell() -> bool:
    return torch.cuda.get_device_capability() >= (10, 0)


@pytest.mark.skipif(not torch.cuda.is_available() or not _blackwell(), reason="TE's NVFP4 / MXFP8 kernels need Blackwell")
@pytest.mark.parametrize("shape", [(2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE), (4608, 2304)])
def test_pytorch_encoders_write_the_te_kernels_bytes(shape):
    from miles.utils import mxfp8, nvfp4

    torch.manual_seed(0)
    weight = torch.randn(*shape, device="cuda").to(torch.bfloat16)
    weight[0, 0] = 40.0   # an outlier, so some blocks round small
    kernel = nvfp4.nvfp4_quantize_1d(weight, clear_negative_zero=False)
    reference = nvfp4._nvfp4_quantize_1d_reference(weight, clear_negative_zero=False)
    assert torch.equal(kernel[0], reference[0])
    assert torch.equal(kernel[1].view(torch.uint8), reference[1].view(torch.uint8))
    assert torch.equal(kernel[2].float(), reference[2].float())
    kernel_values, kernel_scales = mxfp8.mxfp8_quantize(weight)
    reference_values, reference_scales = mxfp8._mxfp8_quantize_reference(weight)
    assert torch.equal(kernel_values.view(torch.uint8), reference_values.view(torch.uint8))
    assert torch.equal(kernel_scales, reference_scales)


@pytest.mark.parametrize("fmt", ["bfloat16", "nvfp4", "mxfp8"])
def test_merged_expert_gradients_reach_the_factors_through_te_grouped_linear(fmt):
    """TE's GroupedLinear with Megatron's gradient-accumulation fusion on: under expert QAT the host must hand the
    merged weights' gradients back to autograd (they are computed tensors, with no main_grad), so the LoRA factors
    get them. The same weights through torch's GEMMs are the reference."""
    from types import SimpleNamespace

    import transformer_engine.pytorch as te

    from miles.backends.megatron_utils.lora.native.config import LoRAConfig
    from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1
    from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
    from miles.backends.megatron_utils.lora.native.spec.moe import _attach_routed_host
    from miles_plugins.models.inkling2.layers import _ExpertWeightFakeQuant

    class Host(_ExpertWeightFakeQuant, te.GroupedLinear):
        pass

    torch.manual_seed(0)
    experts, splits = 3, [48, 0, 16]
    host = Host(
        experts, HIDDEN, 2 * INTERMEDIATE, bias=False, params_dtype=torch.bfloat16, device="cuda",
        fuse_wgrad_accumulation=True,
    )
    host.requires_grad_(False)   # a frozen LoRA base
    host.expert_format = fmt
    context = AttachContext(
        lora=LoRAConfig(rank=8, alpha=16.0, dropout=0.0, target_modules=None, merged_sync=True, expert_qat=True),
        transformer_config=SimpleNamespace(hidden_size=HIDDEN, sequence_parallel=False, layernorm_epsilon=1e-5),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    adapter = LoRAGroupedFC1(
        hf_prefix="e.", hf_leaves=("w1", "w3"), width=HIDDEN, reference=host.weight0, context=context,
        num_local_experts=experts, moe_intermediate=INTERMEDIATE, is_ep=False,
    )
    _attach_routed_host(host, adapter, context)
    assert not host.fuse_wgrad_accumulation
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.normal_(0.0, 0.05)
    x = torch.randn(sum(splits), HIDDEN, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn(sum(splits), 2 * INTERMEDIATE, device="cuda", dtype=torch.bfloat16)

    host(x, splits).backward(grad_out)
    through_te = {name: parameter.grad.float().clone() for name, parameter in adapter.named_parameters()}
    adapter.zero_grad(set_to_none=True)
    weights = host._get_weight_tensors()
    out = torch.cat([chunk @ weight.t() for chunk, weight in zip(x.split(splits), weights, strict=True)])
    out.backward(grad_out)
    for name, parameter in adapter.named_parameters():
        expected = parameter.grad.float()
        assert expected.norm() > 0, name
        relative = ((through_te[name] - expected).norm() / expected.norm()).item()
        assert relative < 2e-2, (name, relative)
