"""Merged deployment sync and LoRA expert QAT for Inkling 2's routed experts, on CPU.

The merged sync sends ``merged_weight(W, sBA)`` for every adapted base weight, and the experts are then re-encoded in
their serving format by the sync's encoder. The QAT forward runs each routed expert's GEMM on
``fake_quant(merged_weight(W, sBA))`` with a straight-through gradient into the factors. These tests pin the merge
math, the gradient routing (factors only), the expert scale multiplier and the flag rules. The rounding identity
against the sync's TE encoders needs the quantizers and lives in tests/fast-gpu.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.merge import (
    MergedSyncWeights,
    merge_lora_into_weights,
    merged_sync_weights,
    merged_weight,
)
from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1, LoRAGroupedFC2, _grouped_linear
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.lora.native.spec.moe import _attach_routed_host
from miles.utils.lora import arguments as lora_arguments
from miles_plugins.models.inkling2 import layers
from miles_plugins.models.inkling2.layers import _ExpertWeightFakeQuant, unrounded_expert_forward

HIDDEN = 8
INTERMEDIATE = 5
EXPERTS = 3
TOKENS_PER_EXPERT = [2, 2, 1]


def _context(*, expert_qat=False, expert_scale_mult=1.0, merged_sync=False, rank=2, alpha=6.0):
    transformer_config = SimpleNamespace(hidden_size=HIDDEN, sequence_parallel=False, layernorm_epsilon=1e-5)
    return AttachContext(
        lora=LoRAConfig(
            rank=rank,
            alpha=alpha,
            dropout=0.0,
            target_modules=None,
            merged_sync=merged_sync,
            expert_qat=expert_qat,
            expert_scale_mult=expert_scale_mult,
        ),
        transformer_config=transformer_config,
        tp_size=1,
        tp_rank=0,
        naming=None,
    )


class _GroupedBase(nn.Module):
    """The grouped TE host: one weight parameter per local expert, read by ``_get_weight_tensors``."""

    def __init__(self, num_experts, out_features, in_features):
        super().__init__()
        self.num_experts = num_experts
        # as Megatron builds TE's grouped linears: gradient-accumulation fusion on, weight gradients not delayed
        self.fuse_wgrad_accumulation = True
        self.config = SimpleNamespace(delay_wgrad_compute=False)
        for index in range(num_experts):
            # a frozen LoRA base: only the factors train
            weight = nn.Parameter(torch.randn(out_features, in_features), requires_grad=False)
            self.register_parameter(f"weight{index}", weight)

    def _get_weight_tensors(self):
        return [getattr(self, f"weight{index}") for index in range(self.num_experts)]

    def forward(self, x, tokens_per_expert):
        return _grouped_linear(x, torch.stack(self._get_weight_tensors()), tokens_per_expert), None


class _GroupedHost(_ExpertWeightFakeQuant, _GroupedBase):
    """A grouped expert host with the Inkling 2 weight-tensor hook, in a chosen serving format."""

    def __init__(self, num_experts, out_features, in_features, fmt="bfloat16"):
        super().__init__(num_experts, out_features, in_features)
        self.expert_format = fmt


def _routed_experts(context, fmt="bfloat16"):
    """The routed experts with their two grouped hosts and adapters, attached the way the spec attaches them."""
    experts = nn.Module()
    experts.linear_fc1 = _GroupedHost(EXPERTS, 2 * INTERMEDIATE, HIDDEN, fmt)
    experts.linear_fc2 = _GroupedHost(EXPERTS, HIDDEN, INTERMEDIATE, fmt)
    common = dict(
        reference=experts.linear_fc1.weight0,
        context=context,
        num_local_experts=EXPERTS,
        moe_intermediate=INTERMEDIATE,
        is_ep=False,
    )
    experts.lora_fc1_adapter = LoRAGroupedFC1(hf_prefix="e.", hf_leaves=("w1", "w3"), width=HIDDEN, **common)
    experts.lora_fc2_adapter = LoRAGroupedFC2(hf_prefix="e.", hf_leaf="w2", width=HIDDEN, **common)
    _attach_routed_host(experts.linear_fc1, experts.lora_fc1_adapter, context)
    _attach_routed_host(experts.linear_fc2, experts.lora_fc2_adapter, context)
    module = nn.Module()
    module.experts = experts
    return module


def _randomize_factors(module):
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "lora" in name:
                parameter.normal_()


def _base_weights(module):
    return {name: parameter for name, parameter in module.named_parameters() if "lora" not in name}


def _merged_by_name(module, weights=None):
    base = _base_weights(module)
    weights = base if weights is None else weights
    return merged_sync_weights([module], weights, {id(parameter): name for name, parameter in base.items()})


def _delta_of(module, host_name, index):
    adapter = module.experts.lora_fc1_adapter if host_name == "linear_fc1" else module.experts.lora_fc2_adapter
    host = getattr(module.experts, host_name)
    return {id(weight): delta for weight, delta in adapter.weight_deltas()}[id(getattr(host, f"weight{index}"))]()


def _expert_forward(host, x):
    return host(x, TOKENS_PER_EXPERT)[0]


# --- the merged sync ------------------------------------------------------------------------------------------------


def test_merged_sync_merges_each_adapted_weight_by_name_from_a_backup():
    """A base read from a host backup is a different tensor than the live parameter: it merges all the same."""
    module = _routed_experts(_context(merged_sync=True))
    _randomize_factors(module)
    live = _base_weights(module)
    backup = {name: tensor.detach().clone() for name, tensor in live.items()}
    merged = _merged_by_name(module, backup)
    assert isinstance(merged, MergedSyncWeights)
    for index in range(EXPERTS):
        for host_name in ("linear_fc1", "linear_fc2"):
            name = f"experts.{host_name}.weight{index}"
            expected = merged_weight(live[name], _delta_of(module, host_name, index))
            assert torch.equal(merged[name].view(torch.int16), expected.view(torch.int16)), name


def test_merged_sync_forward_equals_the_adapted_forward():
    """The engines serve the merged experts: their GEMM over the merged bytes equals the adapter-branch forward."""
    context = _context(merged_sync=True, expert_scale_mult=2.0)
    module = _routed_experts(context)
    _randomize_factors(module)
    merged = _merged_by_name(module)
    for host_name in ("linear_fc1", "linear_fc2"):
        host = getattr(module.experts, host_name)
        x = torch.randn(sum(TOKENS_PER_EXPERT), host.weight0.shape[1])
        expected = _expert_forward(host, x)  # the adapter branch is attached by the plain (non-QAT) spec
        for index in range(EXPERTS):
            with torch.no_grad():
                host.get_parameter(f"weight{index}").copy_(merged[f"experts.{host_name}.weight{index}"])
        del host.forward  # back to the bare GEMM over the merged bytes
        actual = _expert_forward(host, x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4, msg=host_name)
    assert context.lora.expert_scale == pytest.approx(2.0 * context.lora.scale)


def test_merged_weight_is_the_single_rounding_of_base_plus_delta():
    base = torch.randn(4, 6).to(torch.bfloat16)
    delta = torch.randn(4, 6) * 1e-3
    expected = (base.float() + delta).to(torch.bfloat16)
    assert torch.equal(merged_weight(base, delta).view(torch.int16), expected.view(torch.int16))


def test_export_and_sync_merge_the_same_bytes():
    """The HF export (keyed by identity) and the sync (keyed by name) take the same merged values."""
    module = _routed_experts(_context(merged_sync=True))
    _randomize_factors(module)
    weights = _base_weights(module)
    exported = merge_lora_into_weights([module], weights)
    synced = _merged_by_name(module)
    for name in weights:
        assert torch.equal(exported[name].view(torch.int16), synced[name].view(torch.int16)), name


# --- expert scale multiplier ----------------------------------------------------------------------------------------


def test_expert_scale_mult_applies_to_routed_experts_only():
    context = _context(expert_scale_mult=2.0)
    assert context.lora.scale == pytest.approx(3.0)
    assert context.lora.expert_scale == pytest.approx(6.0)
    module = _routed_experts(context)
    assert module.experts.lora_fc1_adapter.scale == pytest.approx(6.0)
    assert module.experts.lora_fc2_adapter.scale == pytest.approx(6.0)


def test_expert_scale_mult_scales_the_merged_routed_delta():
    plain = _routed_experts(_context())
    scaled = _routed_experts(_context(expert_scale_mult=4.0))
    _randomize_factors(plain)
    scaled.load_state_dict(plain.state_dict())
    for host_name in ("linear_fc1", "linear_fc2"):
        torch.testing.assert_close(
            _delta_of(scaled, host_name, 0), 4.0 * _delta_of(plain, host_name, 0), rtol=1e-5, atol=1e-6
        )


# --- expert QAT: the merged GEMM and its gradients ---------------------------------------------------------------


def _stand_in_quantizer(monkeypatch):
    """A coarse rounding with the straight-through shape of the real quantizer, so the autograd wiring is tested on
    CPU. The TE encoders are tested in tests/fast-gpu."""

    def fake(weight, fmt):
        del fmt
        with torch.no_grad():
            served = (torch.round(weight.float() * 16) / 16).to(weight.dtype)
        return served + (weight - weight.detach())

    monkeypatch.setattr(layers, "straight_through_expert_weight", fake)


def test_expert_qat_gemm_runs_on_the_merged_weights_without_an_adapter_branch():
    module = _routed_experts(_context(merged_sync=True, expert_qat=True))
    _randomize_factors(module)
    host = module.experts.linear_fc1
    assert "forward" not in host.__dict__, "the adapter adds no branch under expert QAT"
    x = torch.randn(sum(TOKENS_PER_EXPERT), HIDDEN)
    merged = _merged_by_name(module)
    with torch.no_grad():
        actual = _expert_forward(host, x)
    expected = _grouped_linear(
        x, torch.stack([merged[f"experts.linear_fc1.weight{i}"] for i in range(EXPERTS)]), TOKENS_PER_EXPERT
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_expert_qat_hands_the_expert_weight_gradients_back_to_autograd():
    """The merged weights are computed tensors: TE's gradient-accumulation fusion would write their gradients into a
    main_grad they do not have, so the QAT hosts turn it off. Adapter-branch hosts keep it (their bases train nothing).
    """
    qat = _routed_experts(_context(merged_sync=True, expert_qat=True)).experts
    branch = _routed_experts(_context()).experts
    assert not qat.linear_fc1.fuse_wgrad_accumulation and not qat.linear_fc2.fuse_wgrad_accumulation
    assert branch.linear_fc1.fuse_wgrad_accumulation and branch.linear_fc2.fuse_wgrad_accumulation


def test_expert_qat_refuses_delayed_weight_gradients():
    context = _context(merged_sync=True, expert_qat=True)
    host = _GroupedHost(EXPERTS, 2 * INTERMEDIATE, HIDDEN)
    host.config = SimpleNamespace(delay_wgrad_compute=True)
    adapter = LoRAGroupedFC1(
        hf_prefix="e.",
        hf_leaves=("w1", "w3"),
        width=HIDDEN,
        reference=host.weight0,
        context=context,
        num_local_experts=EXPERTS,
        moe_intermediate=INTERMEDIATE,
        is_ep=False,
    )
    with pytest.raises(AssertionError, match="delay-wgrad-compute"):
        _attach_routed_host(host, adapter, context)


def test_expert_qat_straight_through_gradients_reach_only_the_factors(monkeypatch):
    """Straight-through: the gradient of the rounded GEMM's weight is G^T x (the rounding is the identity in
    backward), and it reaches the shared A and per-expert B of each branch through m * s * B A. The frozen base gets
    none."""
    _stand_in_quantizer(monkeypatch)
    context = _context(merged_sync=True, expert_qat=True, expert_scale_mult=2.0)
    module = _routed_experts(context, fmt="mxfp8")
    _randomize_factors(module)
    adapter = module.experts.lora_fc1_adapter
    x = torch.randn(sum(TOKENS_PER_EXPERT), HIDDEN)
    target = torch.randn(sum(TOKENS_PER_EXPERT), 2 * INTERMEDIATE)
    out = _expert_forward(module.experts.linear_fc1, x)
    ((out - target) ** 2).sum().backward()
    grad_out = (2 * (out - target)).detach()

    scale = context.lora.expert_scale
    grad_gate_a, grad_up_a = torch.zeros_like(adapter.w1_A), torch.zeros_like(adapter.w3_A)
    grad_gate_b, grad_up_b = torch.zeros_like(adapter.w1_B), torch.zeros_like(adapter.w3_B)
    start = 0
    for expert, tokens in enumerate(TOKENS_PER_EXPERT):
        grad_weight = grad_out[start : start + tokens].t() @ x[start : start + tokens]  # dL/dW_e, [2I, H]
        start += tokens
        gate, up = grad_weight[:INTERMEDIATE], grad_weight[INTERMEDIATE:]
        grad_gate_b[expert] = scale * gate @ adapter.w1_A.detach().t()
        grad_up_b[expert] = scale * up @ adapter.w3_A.detach().t()
        grad_gate_a += scale * adapter.w1_B[expert].detach().t() @ gate
        grad_up_a += scale * adapter.w3_B[expert].detach().t() @ up

    torch.testing.assert_close(adapter.w1_A.grad, grad_gate_a, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(adapter.w3_A.grad, grad_up_a, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(adapter.w1_B.grad, grad_gate_b, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(adapter.w3_B.grad, grad_up_b, rtol=1e-4, atol=1e-4)
    assert all(parameter.grad is None for parameter in _base_weights(module).values())


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_expert_qat_forward_is_the_bytes_the_sync_sends_on_the_pytorch_encoders(fmt):
    """Off Blackwell (H100, and CPU here) the sync and the QAT forward encode with miles' PyTorch NVFP4 / MXFP8 path:
    the forward's weight is what quantize_params_inkling2 sends, decoded as the engine decodes it, bit for bit."""
    from miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_inkling2 import quantize_params_inkling2
    from miles_plugins.mbridge.inkling2 import dequantize_mxfp8, dequantize_nvfp4
    from miles_plugins.models.inkling2.ops import straight_through_expert_weight

    prefix, intermediate, hidden = "model.llm.layers.3.mlp.experts.0.", 64, 128
    config = {
        "quant_method": "inkling2",
        "expert_formats": {f"model.llm.layers.3.mlp.experts.{leaf}": fmt for leaf in ("w13_weight", "w2_weight")},
    }
    torch.manual_seed(0)
    merged_fc1 = torch.randn(2 * intermediate, hidden).to(torch.bfloat16)
    merged_fc2 = torch.randn(hidden, intermediate).to(torch.bfloat16)
    gate, up = merged_fc1.chunk(2, dim=0)
    fc1 = dict(quantize_params_inkling2([(prefix + "gate_proj.weight", gate), (prefix + "up_proj.weight", up)], config))
    fc2 = dict(quantize_params_inkling2([(prefix + "down_proj.weight", merged_fc2)], config))

    def decoded(sent, leaf):
        if fmt == "nvfp4":
            return dequantize_nvfp4(*(sent[prefix + leaf + suffix] for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")))
        return dequantize_mxfp8(sent[prefix + leaf], sent[prefix + leaf + "_scale"])

    # the engine's w13 rows are [g0, u0, g1, u1, ...]; the trainer's fc1 rows are [gate; up]
    w13 = decoded(fc1, "w13_weight").view(intermediate, 2, hidden).transpose(0, 1).reshape(2 * intermediate, hidden)
    assert torch.equal(straight_through_expert_weight(merged_fc1, fmt).view(torch.int16), w13.view(torch.int16))
    assert torch.equal(
        straight_through_expert_weight(merged_fc2, fmt).view(torch.int16), decoded(fc2, "w2_weight").view(torch.int16)
    )


def test_unrounded_expert_forward_drops_the_rounding_and_restores_it(monkeypatch):
    _stand_in_quantizer(monkeypatch)
    module = _routed_experts(_context(merged_sync=True, expert_qat=True), fmt="mxfp8")
    _randomize_factors(module)
    host = module.experts.linear_fc1
    x = torch.randn(sum(TOKENS_PER_EXPERT), HIDDEN)
    with torch.no_grad():
        rounded = _expert_forward(host, x)
        with unrounded_expert_forward():
            exact = _expert_forward(host, x)
        restored = _expert_forward(host, x)
    assert not torch.equal(rounded, exact)
    assert torch.equal(rounded, restored)


# --- the flags ------------------------------------------------------------------------------------------------------


def _lora_args(**overrides):
    values = dict(
        lora_sync_merged=False,
        lora_expert_qat=False,
        lora_expert_rounding="nearest",
        lora_expert_qat_seed=0,
        lora_expert_scale_mult=1.0,
        lora_rank=8,
        lora_adapter_path=None,
        train_backend="megatron",
        megatron_to_hf_mode="raw",
        multi_lora=False,
        update_weight_transfer_mode="p2p",
        lora_train_only=False,
        lora_dropout=0.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_expert_qat_needs_merged_sync():
    with pytest.raises(AssertionError, match="requires --lora-sync-merged"):
        lora_arguments._validate_merged_sync_args(_lora_args(lora_expert_qat=True))


def test_expert_scale_mult_needs_merged_sync():
    with pytest.raises(AssertionError, match="requires --lora-sync-merged"):
        lora_arguments._validate_merged_sync_args(_lora_args(lora_expert_scale_mult=2.0))


def test_merged_sync_needs_lora_and_the_native_path():
    with pytest.raises(AssertionError, match="set --lora-rank"):
        lora_arguments._validate_merged_sync_args(_lora_args(lora_sync_merged=True, lora_rank=0))
    with pytest.raises(AssertionError, match="native LoRA path"):
        lora_arguments._validate_merged_sync_args(_lora_args(lora_sync_merged=True, megatron_to_hf_mode="bridge"))


def test_merged_sync_implies_lora_train_only():
    args = _lora_args(lora_sync_merged=True, lora_expert_qat=True)
    lora_arguments._validate_merged_sync_args(args)
    assert args.lora_train_only is True


def test_expert_qat_refuses_lora_dropout():
    with pytest.raises(AssertionError, match="lora-dropout 0"):
        lora_arguments._validate_merged_sync_args(
            _lora_args(lora_sync_merged=True, lora_expert_qat=True, lora_dropout=0.1)
        )


def test_expert_qat_refuses_stochastic_rounding_until_it_is_implemented():
    with pytest.raises(AssertionError, match="not implemented"):
        lora_arguments._validate_merged_sync_args(
            _lora_args(lora_sync_merged=True, lora_expert_qat=True, lora_expert_rounding="stochastic")
        )


def test_merged_sync_refuses_http_lora_and_multi_lora():
    with pytest.raises(AssertionError, match="http-lora"):
        lora_arguments._validate_merged_sync_args(
            _lora_args(lora_sync_merged=True, update_weight_transfer_mode="http-lora")
        )
    with pytest.raises(AssertionError, match="multi-LoRA"):
        lora_arguments._validate_merged_sync_args(_lora_args(lora_sync_merged=True, multi_lora=True))


def test_expert_qat_is_inkling2_only():
    lora_arguments._validate_expert_qat_model("inkling2")
    lora_arguments._validate_expert_qat_model("inkling2_mm_model")
    with pytest.raises(AssertionError, match="Inkling 2 only"):
        lora_arguments._validate_expert_qat_model("kimi_k3")
