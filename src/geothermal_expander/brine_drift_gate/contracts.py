"""Data contracts for geothermal silica-scaling drift gating and confidence weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StaleCalibrationError(RuntimeError):
    """Raised when a batch carries an outdated calibration version or fence epoch."""


@dataclass(frozen=True, slots=True)
class ShardGateWeight:
    """Attenuated weight and quarantine status assigned to a wellhead shard."""

    well_id: str
    raw_confidence: float
    normalized_confidence: float
    silica_index: float
    attenuation_factor: float
    effective_weight: float
    quarantined: bool
    quarantine_reason: str


@dataclass(frozen=True, slots=True)
class BaselineArbitration:
    """System arbitration over shared vs per-cluster silica baselines.

    Cross-wellhead sharing stabilizes sparse clusters, but a heavily fouled
    cluster must not drag the clean zone's baseline.  The arbitration keeps an
    auditable explanation whenever the system overrides the shared baseline.
    """

    mode: str
    field_baseline: float
    cluster_baselines: dict[str, float]
    contended_clusters: tuple[str, ...]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize arbitration decision to a JSON-safe dictionary."""
        return {
            "mode": self.mode,
            "field_baseline": round(self.field_baseline, 8),
            "cluster_baselines": {
                key: round(value, 8) for key, value in sorted(self.cluster_baselines.items())
            },
            "contended_clusters": list(self.contended_clusters),
            "explanation": self.explanation,
        }


@dataclass(frozen=True, slots=True)
class DriftGateDecision:
    """Batch-level gating result after drift attenuation and version fencing."""

    calibration_version: int
    fence_epoch: int
    active_shard_count: int
    quarantined_well_ids: tuple[str, ...]
    shard_weights: tuple[ShardGateWeight, ...]
    confidence_log_norm: float
    baseline_silica_ema: float
    arbitration: BaselineArbitration | None = None

    def weight_for_well(self, well_id: str) -> float:
        """Return effective non-negative weight for a specific wellhead shard."""
        for item in self.shard_weights:
            if item.well_id == well_id:
                return item.effective_weight
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize gating decision to a JSON-safe dictionary."""
        payload: dict[str, Any] = {
            "calibration_version": self.calibration_version,
            "fence_epoch": self.fence_epoch,
            "active_shard_count": self.active_shard_count,
            "quarantined_well_ids": list(self.quarantined_well_ids),
            "confidence_log_norm": round(self.confidence_log_norm, 10),
            "baseline_silica_ema": round(self.baseline_silica_ema, 8),
            "weights": {
                item.well_id: round(item.effective_weight, 10)
                for item in self.shard_weights
            },
        }
        if self.arbitration is not None:
            payload["arbitration"] = self.arbitration.to_dict()
        return payload
