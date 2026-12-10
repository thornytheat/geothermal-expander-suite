"""Data contracts for multi-mode numerical parity and linear memory probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ModeParitySnapshot:
    """Reduced numerical signature captured under a specific execution mode."""

    mode: str
    active_count: int
    reduction_digest: str
    total_isentropic_kw: str
    mean_enthalpy_kj: str
    updated_weights: tuple[float, ...]
    mean_squared_error: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution mode snapshot to a JSON-safe dictionary."""
        return {
            "mode": self.mode,
            "active_count": self.active_count,
            "reduction_digest": self.reduction_digest,
            "total_isentropic_kw": self.total_isentropic_kw,
            "mean_enthalpy_kj": self.mean_enthalpy_kj,
            "updated_weights": list(self.updated_weights),
            "mean_squared_error": round(self.mean_squared_error, 12),
        }


@dataclass(frozen=True, slots=True)
class ParityProbeReport:
    """Comparison across full, single-item, micro-batch, shuffled, shard, and padded modes."""

    baseline_mode: str
    all_matched: bool
    max_weight_drift: float
    max_mse_drift: float
    modes: tuple[ModeParitySnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity probe report to a JSON-safe dictionary."""
        return {
            "baseline_mode": self.baseline_mode,
            "all_matched": self.all_matched,
            "max_weight_drift": self.max_weight_drift,
            "max_mse_drift": self.max_mse_drift,
            "modes": [item.to_dict() for item in self.modes],
        }


@dataclass(frozen=True, slots=True)
class LinearMemoryProbeReport:
    """Tracemalloc peak-memory scaling diagnostics across two stream sizes."""

    small_n: int
    large_n: int
    small_peak_kb: float
    large_peak_kb: float
    bytes_per_item_small: float
    bytes_per_item_large: float
    scaling_ratio: float
    is_linear_bounded: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize memory scaling probe report to a JSON-safe dictionary."""
        return {
            "small_n": self.small_n,
            "large_n": self.large_n,
            "small_peak_kb": round(self.small_peak_kb, 3),
            "large_peak_kb": round(self.large_peak_kb, 3),
            "bytes_per_item_small": round(self.bytes_per_item_small, 3),
            "bytes_per_item_large": round(self.bytes_per_item_large, 3),
            "scaling_ratio": round(self.scaling_ratio, 4),
            "is_linear_bounded": self.is_linear_bounded,
        }


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Combined parity, stale-version fencing, rollback isolation, and memory report."""

    parity: ParityProbeReport
    stale_generation_rejected: bool
    stale_calibration_rejected: bool
    stale_accumulator_isolated: bool
    retraction_exact_match: bool
    memory_probe: LinearMemoryProbeReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize full fault-replay verification report."""
        return {
            "parity": self.parity.to_dict(),
            "stale_generation_rejected": self.stale_generation_rejected,
            "stale_calibration_rejected": self.stale_calibration_rejected,
            "stale_accumulator_isolated": self.stale_accumulator_isolated,
            "retraction_exact_match": self.retraction_exact_match,
            "memory_probe": self.memory_probe.to_dict(),
        }
