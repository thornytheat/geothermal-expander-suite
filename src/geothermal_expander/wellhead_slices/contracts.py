"""Data contracts for geothermal wellhead telemetry slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MASKED_STATUS_FLAGS: frozenset[str] = frozenset(
    {"dry_well", "maintenance", "pad", "offline", "quarantined_pad"}
)


@dataclass(frozen=True, slots=True)
class WellheadSample:
    """Single wellhead Organic Rankine Cycle telemetry observation."""

    well_id: str
    timestamp_ms: int
    sample_seq: int
    brine_enthalpy_kj: float
    pressure_drop_kpa: float
    mass_flow_kgs: float
    saturation_ratio: float
    rotor_rpm: float
    isentropic_target_kw: float
    confidence_score: float = 0.0
    silica_index: float = 0.1
    active_mask: bool = True
    status_flag: str = "normal"

    def canonical_tuple(self) -> tuple[str, int, int]:
        """Return deterministic ordering key independent of arrival order."""
        return (self.well_id, self.timestamp_ms, self.sample_seq)

    def to_dict(self) -> dict[str, Any]:
        """Serialize observation to a plain JSON-safe dictionary."""
        return {
            "well_id": self.well_id,
            "timestamp_ms": self.timestamp_ms,
            "sample_seq": self.sample_seq,
            "brine_enthalpy_kj": self.brine_enthalpy_kj,
            "pressure_drop_kpa": self.pressure_drop_kpa,
            "mass_flow_kgs": self.mass_flow_kgs,
            "saturation_ratio": self.saturation_ratio,
            "rotor_rpm": self.rotor_rpm,
            "isentropic_target_kw": self.isentropic_target_kw,
            "confidence_score": self.confidence_score,
            "silica_index": self.silica_index,
            "active_mask": self.active_mask,
            "status_flag": self.status_flag,
        }


@dataclass(frozen=True, slots=True)
class SliceAuditSummary:
    """Counters describing how a raw lot was filtered into an active slice."""

    total_received: int
    active_count: int
    masked_count: int
    future_rejected_count: int
    invalid_numeric_count: int
    duplicate_dropped_count: int
    window_cutoff_ms: int


@dataclass(frozen=True, slots=True)
class SlicedWellBatch:
    """Canonicalized active wellhead observations ready for numerical reduction."""

    lot_id: str
    window_cutoff_ms: int
    active_samples: tuple[WellheadSample, ...]
    shard_well_ids: tuple[str, ...]
    audit: SliceAuditSummary
    slice_digest: str
