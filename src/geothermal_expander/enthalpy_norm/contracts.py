"""Data contracts for centered enthalpy and pressure-drop normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ChannelMoments:
    """Shift-anchored first and second centered moments for one physical channel."""

    count: int
    anchor: float
    shifted_mean: float
    m2: float
    mean: float
    variance: float
    std: float
    zero_variance_guarded: bool
    empty_bucket: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize channel moments to a JSON-safe mapping."""
        return {
            "count": self.count,
            "anchor": self.anchor,
            "shifted_mean": self.shifted_mean,
            "m2": self.m2,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "zero_variance_guarded": self.zero_variance_guarded,
            "empty_bucket": self.empty_bucket,
        }


@dataclass(frozen=True, slots=True)
class EnthalpyMoments:
    """Combined centered moments for geothermal brine enthalpy and pressure drop."""

    enthalpy: ChannelMoments
    pressure_drop: ChannelMoments
    mass_flow: ChannelMoments
    saturation_mean: float
    sample_count: int


@dataclass(frozen=True, slots=True)
class NormalizedSampleVector:
    """Normalized feature vector for a single active wellhead observation."""

    well_id: str
    sample_key: str
    z_enthalpy: float
    z_pressure_drop: float
    z_mass_flow: float
    bounded_saturation: float
    isentropic_target_kw: float
    confidence_score: float
    silica_index: float

    def feature_tuple(self) -> tuple[float, float, float, float]:
        """Return ordered 4-element numeric feature vector for efficiency modeling."""
        return (
            self.z_enthalpy,
            self.z_pressure_drop,
            self.z_mass_flow,
            self.bounded_saturation,
        )
