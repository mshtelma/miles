"""Merged-weight view of a native-LoRA model for full-model HF export."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters


class MergedWeights(Mapping[str, torch.Tensor]):
    """``weights`` with every adapted host weight read as ``weight + delta``.

    Deltas are computed on access in the host's local layout, so the base-weight
    converters gather and rename merged tensors exactly as they would the base.
    """

    def __init__(self, weights: Mapping[str, torch.Tensor], deltas: dict[int, Callable[[], torch.Tensor]]):
        self._weights = weights
        self._deltas = deltas

    @torch.no_grad()
    def __getitem__(self, name: str) -> torch.Tensor:
        weight = self._weights[name]
        delta = self._deltas.get(id(weight))
        if delta is None:
            return weight
        merged = merged_weight(weight, delta())
        # -0.0 + 0.0 is +0.0: where merging leaves the value unchanged, keep the base weight's bytes.
        return torch.where(merged == weight, weight, merged)

    def __iter__(self) -> Iterator[str]:
        return iter(self._weights)

    def __len__(self) -> int:
        return len(self._weights)


def merge_lora_into_weights(model_chunks: Sequence[nn.Module], weights: Mapping[str, torch.Tensor]) -> MergedWeights:
    exported = {id(weight) for weight in weights.values()}
    deltas: dict[int, Callable[[], torch.Tensor]] = {}
    for adapter in iter_adapters(model_chunks):
        for host_weight, delta in adapter.weight_deltas():
            assert id(host_weight) in exported, f"the host weight of adapter {adapter.hf_prefix!r} is not exported"
            assert id(host_weight) not in deltas, f"two adapters merge into one host weight of {adapter.hf_prefix!r}"
            deltas[id(host_weight)] = delta
    return MergedWeights(weights, deltas)


# --- merged deployment sync (--lora-sync-merged) ---------------------------------------------------------------------


def merged_weight(base: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """``bf16(base + delta)``, the one rounding a merged weight takes: the merged sync sends it, and merged QAT
    trains through it. Differentiable in ``delta`` (a straight-through cast), so QAT can share it."""
    return (base.float() + delta).to(base.dtype)


class MergedSyncWeights(Mapping[str, torch.Tensor]):
    """The actor's weights as the engines serve them under ``--lora-sync-merged``, keyed by the actor's weight names.

    An adapted base is ``merged_weight(base, delta)``; everything else passes through. A base may be a host-memory
    backup (a sleeping colocated trainer), so the merge runs where the adapter's delta does.
    """

    def __init__(self, weights: Mapping[str, torch.Tensor], plans: dict[str, Callable[[], torch.Tensor]]):
        self._weights = weights
        self._plans = plans

    @torch.no_grad()
    def __getitem__(self, name: str) -> torch.Tensor:
        weight = self._weights[name]
        plan = self._plans.get(name)
        if plan is None:
            return weight
        delta = plan()
        return merged_weight(weight.to(device=delta.device), delta)

    def __iter__(self) -> Iterator[str]:
        return iter(self._weights)

    def __len__(self) -> int:
        return len(self._weights)


def merged_sync_weights(
    model_chunks: Sequence[nn.Module], weights: Mapping[str, torch.Tensor], name_of: Mapping[int, str]
) -> MergedSyncWeights:
    """``weights`` (name -> base tensor) with every adapter merged in; ``name_of`` maps id(live param) -> name, since
    a base read from a host backup is not the live parameter the adapter hosts."""
    plans: dict[str, Callable[[], torch.Tensor]] = {}
    for adapter in iter_adapters(model_chunks):
        for host_weight, delta in adapter.weight_deltas():
            name = name_of[id(host_weight)]
            assert name not in plans, f"two adapters merge into {name!r}"
            plans[name] = delta
    missing = [name for name in plans if name not in weights]
    assert not missing, f"merged sync plans weights the actor does not export: {missing[:5]}"
    return MergedSyncWeights(weights, plans)


@contextlib.contextmanager
def adapter_params_on_gpu(model_chunks: Sequence[nn.Module]):
    """Point every adapter parameter that a sleeping trainer has paused at a GPU copy of its host backup.

    Merging needs the LoRA factors while the colocated trainer is offloaded; they are small (one rank's adapter shard),
    so they are copied up for the sync and the paused storage is put back afterwards.
    """
    try:
        from torch_memory_saver import torch_memory_saver
    except ImportError:  # CPU tests
        torch_memory_saver = None
    swapped: list[tuple[nn.Parameter, torch.Tensor]] = []
    try:
        if torch_memory_saver is not None:
            for adapter in iter_adapters(model_chunks):
                for param in adapter.parameters(recurse=False):
                    backup = torch_memory_saver.get_cpu_backup(param, zero_copy=True)
                    if backup is None:
                        continue  # resident: read it directly
                    swapped.append((param, param.data))
                    param.data = backup.to(device=param.device, copy=True)
        yield
    finally:
        for param, data in swapped:
            param.data = data
