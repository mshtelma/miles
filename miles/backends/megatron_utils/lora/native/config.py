"""Run-level configuration for the Miles-native LoRA plugin."""

from __future__ import annotations

from dataclasses import dataclass

from miles.utils.lora.utils import matches_lora_target


@dataclass(frozen=True)
class LoRAConfig:
    """User-selected LoRA behavior, independent of model architecture and parallelism.

    ``target_modules`` holds the resolved HF module selectors (``args.hf_lora_targets``);
    ``None`` selects every projection the architecture spec implements. ``num_slots`` is None for
    single LoRA; multi-LoRA builds that many routed slots at ``rank``, the max rank.
    """

    rank: int
    alpha: float
    dropout: float
    target_modules: tuple[str, ...] | None
    a_init_method: str = "xavier"
    num_slots: int | None = None
    seed: int = 0
    # merged deployment (--lora-sync-merged): every sync sends the merged base, and routed experts are re-encoded
    merged_sync: bool = False
    # merged-weight QAT for routed experts (--lora-expert-qat): their GEMMs run on the merged, rounded weights
    expert_qat: bool = False
    expert_rounding: str = "nearest"
    expert_qat_seed: int = 0
    # routed-expert adapters use scale * expert_scale_mult (--lora-expert-scale-mult, needs merged_sync)
    expert_scale_mult: float = 1.0

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @property
    def expert_scale(self) -> float:
        return self.scale * self.expert_scale_mult

    def selects(self, hf_module: str) -> bool:
        return self.target_modules is None or any(
            matches_lora_target(hf_module, target) for target in self.target_modules
        )

    @classmethod
    def from_args(cls, args, *, select_all: bool) -> LoRAConfig:
        return cls(
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=None if select_all else tuple(args.hf_lora_targets),
            a_init_method=args.lora_A_init_method,
            num_slots=args.multi_lora_n_adapters if args.multi_lora else None,
            seed=args.backend.seed,
            merged_sync=args.lora_sync_merged,
            expert_qat=args.lora_expert_qat,
            expert_rounding=args.lora_expert_rounding,
            expert_qat_seed=args.lora_expert_qat_seed,
            expert_scale_mult=args.lora_expert_scale_mult,
        )
