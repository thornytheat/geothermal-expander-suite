"""Data contracts for isentropic efficiency gradient accumulation and fencing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class FencedStepError(RuntimeError):
    """Raised when gradient accumulation or step flush violates generation fencing."""


@dataclass(frozen=True, slots=True)
class GradientStepConfig:
    """Hyperparameters governing micro-batch gradient updates for rotor efficiency."""

    base_learning_rate: float = 0.04
    thermal_decay_rate: float = 0.08
    max_grad_norm: float = 1.5
    weight_decay: float = 1e-4
    target_scale_kw: float = 300.0
    feature_dim: int = 4


@dataclass(frozen=True, slots=True)
class StagedMicroBatchSummary:
    """Summary of a micro-batch staged into the generation-fenced accumulator."""

    staged_samples: int
    total_staged_samples: int
    skipped_quarantined: int
    generation: int
    fence_epoch: int


@dataclass(frozen=True, slots=True)
class GradientStepOutcome:
    """Result of flushing accumulated micro-batch gradients into model weights."""

    previous_weights: tuple[float, ...]
    updated_weights: tuple[float, ...]
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    mean_squared_error: float
    applied_samples: int
    step_index: int
    generation: int
    fence_epoch: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize gradient step outcome to a JSON-safe mapping."""
        return {
            "previous_weights": [round(w, 10) for w in self.previous_weights],
            "updated_weights": [round(w, 10) for w in self.updated_weights],
            "raw_grad_norm": round(self.raw_grad_norm, 10),
            "clipped_grad_norm": round(self.clipped_grad_norm, 10),
            "was_clipped": self.was_clipped,
            "effective_lr": round(self.effective_lr, 10),
            "mean_squared_error": round(self.mean_squared_error, 10),
            "applied_samples": self.applied_samples,
            "step_index": self.step_index,
            "generation": self.generation,
            "fence_epoch": self.fence_epoch,
        }
