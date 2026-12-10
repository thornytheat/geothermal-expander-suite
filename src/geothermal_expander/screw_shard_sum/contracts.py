"""Data contracts for exact Decimal pairwise shard reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True, slots=True)
class CanonicalLeaf:
    """Single canonicalized Decimal leaf record for pairwise tree reduction."""

    sample_key: str
    well_id: str
    timestamp_ms: int
    sample_seq: int
    enthalpy_kj: Decimal
    pressure_drop_kpa: Decimal
    mass_flow_kgs: Decimal
    isentropic_kw: Decimal
    thermal_flux_kw: Decimal
    confidence_score: float
    silica_index: float

    def sort_key(self) -> tuple[str, int, int]:
        """Return canonical ordering tuple for deterministic leaf sorting."""
        return (self.well_id, self.timestamp_ms, self.sample_seq)


@dataclass(frozen=True, slots=True)
class WellheadShardSummary:
    """Exact reduced telemetry summary for a single wellhead shard."""

    well_id: str
    sample_count: int
    total_mass_flow_kgs: Decimal
    total_isentropic_kw: Decimal
    total_thermal_flux_kw: Decimal
    mean_enthalpy_kj: Decimal
    mean_pressure_drop_kpa: Decimal
    mean_silica_index: float
    max_confidence_score: float
    mean_confidence_score: float


@dataclass(frozen=True, slots=True)
class ShardReductionResult:
    """Global deterministic reduction across all active wellhead shards."""

    sample_count: int
    total_mass_flow_kgs: Decimal
    total_isentropic_kw: Decimal
    total_thermal_flux_kw: Decimal
    mean_isentropic_kw: Decimal
    mean_enthalpy_kj: Decimal
    mean_pressure_drop_kpa: Decimal
    shard_summaries: tuple[WellheadShardSummary, ...]
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize global reduction result into a JSON-safe dictionary."""
        return {
            "sample_count": self.sample_count,
            "total_mass_flow_kgs": str(self.total_mass_flow_kgs),
            "total_isentropic_kw": str(self.total_isentropic_kw),
            "total_thermal_flux_kw": str(self.total_thermal_flux_kw),
            "mean_isentropic_kw": str(self.mean_isentropic_kw),
            "mean_enthalpy_kj": str(self.mean_enthalpy_kj),
            "mean_pressure_drop_kpa": str(self.mean_pressure_drop_kpa),
            "shard_count": len(self.shard_summaries),
            "reduction_digest": self.reduction_digest,
        }
