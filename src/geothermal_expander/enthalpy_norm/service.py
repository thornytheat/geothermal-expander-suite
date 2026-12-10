"""Shifted centered moment computation and bounded saturation scaling service."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from geothermal_expander.enthalpy_norm.contracts import (
    ChannelMoments,
    EnthalpyMoments,
    NormalizedSampleVector,
)
from geothermal_expander.wellhead_slices.contracts import WellheadSample

_DECIMAL_PREC = 34


def _empty_channel_moments() -> ChannelMoments:
    return ChannelMoments(
        count=0,
        anchor=0.0,
        shifted_mean=0.0,
        m2=0.0,
        mean=0.0,
        variance=0.0,
        std=1.0,
        zero_variance_guarded=True,
        empty_bucket=True,
    )


def _compute_channel_moments(
    values: Sequence[float],
    min_std: float,
) -> ChannelMoments:
    """Compute anchor-shifted mean and centered variance safely for huge offsets."""
    n = len(values)
    if n == 0:
        return _empty_channel_moments()

    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        dec_vals = [Decimal(str(v)) for v in values]
        # Use minimum value as canonical shift anchor so merge order never shifts anchor arbitrarily.
        anchor_dec = min(dec_vals)
        shifted = [v - anchor_dec for v in dec_vals]
        count_dec = Decimal(n)
        shifted_mean_dec = sum(shifted, Decimal(0)) / count_dec
        m2_dec = sum(
            (x - shifted_mean_dec) * (x - shifted_mean_dec) for x in shifted
        )
        mean_dec = anchor_dec + shifted_mean_dec
        var_dec = m2_dec / count_dec
        variance = max(0.0, float(var_dec))
        raw_std = math.sqrt(variance)
        zero_guarded = raw_std < min_std
        safe_std = 1.0 if zero_guarded else raw_std
        return ChannelMoments(
            count=n,
            anchor=float(anchor_dec),
            shifted_mean=float(shifted_mean_dec),
            m2=max(0.0, float(m2_dec)),
            mean=float(mean_dec),
            variance=variance,
            std=safe_std,
            zero_variance_guarded=zero_guarded,
            empty_bucket=False,
        )


def merge_channel_moments(
    left: ChannelMoments,
    right: ChannelMoments,
    *,
    min_std: float = 1e-12,
) -> ChannelMoments:
    """Merge two disjoint channel moment summaries without losing offset precision."""
    if left.empty_bucket:
        return right
    if right.empty_bucket:
        return left

    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        n_a = Decimal(left.count)
        n_b = Decimal(right.count)
        n_total = n_a + n_b

        anchor_a = Decimal(str(left.anchor))
        anchor_b = Decimal(str(right.anchor))
        new_anchor = min(anchor_a, anchor_b)

        shift_a = Decimal(str(left.shifted_mean)) + (anchor_a - new_anchor)
        shift_b = Decimal(str(right.shifted_mean)) + (anchor_b - new_anchor)
        delta = shift_b - shift_a

        combined_shift_mean = (n_a * shift_a + n_b * shift_b) / n_total
        combined_m2 = (
            Decimal(str(left.m2))
            + Decimal(str(right.m2))
            + delta * delta * (n_a * n_b) / n_total
        )
        combined_mean = new_anchor + combined_shift_mean
        variance = max(0.0, float(combined_m2 / n_total))
        raw_std = math.sqrt(variance)
        zero_guarded = raw_std < min_std
        safe_std = 1.0 if zero_guarded else raw_std
        return ChannelMoments(
            count=int(n_total),
            anchor=float(new_anchor),
            shifted_mean=float(combined_shift_mean),
            m2=max(0.0, float(combined_m2)),
            mean=float(combined_mean),
            variance=variance,
            std=safe_std,
            zero_variance_guarded=zero_guarded,
            empty_bucket=False,
        )


class EnthalpyNormService:
    """Computes shift-safe centered moments and normalizes active wellhead features."""

    def __init__(
        self,
        *,
        min_std: float = 1e-12,
        saturation_low: float = 0.70,
        saturation_high: float = 1.05,
        z_clip: float = 8.0,
    ) -> None:
        if saturation_high <= saturation_low:
            raise ValueError("saturation_high must exceed saturation_low")
        if min_std <= 0.0:
            raise ValueError("min_std must be positive")
        self._min_std = min_std
        self._sat_low = saturation_low
        self._sat_high = saturation_high
        self._z_clip = z_clip

    def scale_saturation_ratio(self, saturation_ratio: float) -> float:
        """Clamp organic working-fluid saturation ratio and scale into [0.0, 1.0]."""
        if not math.isfinite(saturation_ratio):
            return 0.0
        clamped = min(max(saturation_ratio, self._sat_low), self._sat_high)
        return (clamped - self._sat_low) / (self._sat_high - self._sat_low)

    def fit_moments(self, samples: Sequence[WellheadSample]) -> EnthalpyMoments:
        """Compute centered brine moments with shift protection and empty-bucket guard."""
        if not samples:
            empty = _empty_channel_moments()
            return EnthalpyMoments(
                enthalpy=empty,
                pressure_drop=empty,
                mass_flow=empty,
                saturation_mean=0.0,
                sample_count=0,
            )

        ordered = sorted(samples, key=lambda item: item.canonical_tuple())
        enthalpy_m = _compute_channel_moments(
            [item.brine_enthalpy_kj for item in ordered],
            self._min_std,
        )
        pressure_m = _compute_channel_moments(
            [item.pressure_drop_kpa for item in ordered],
            self._min_std,
        )
        flow_m = _compute_channel_moments(
            [item.mass_flow_kgs for item in ordered],
            self._min_std,
        )
        sat_vals = [self.scale_saturation_ratio(item.saturation_ratio) for item in ordered]
        sat_mean = sum(sat_vals) / len(sat_vals)
        return EnthalpyMoments(
            enthalpy=enthalpy_m,
            pressure_drop=pressure_m,
            mass_flow=flow_m,
            saturation_mean=sat_mean,
            sample_count=len(ordered),
        )

    def merge_moments(
        self,
        left: EnthalpyMoments,
        right: EnthalpyMoments,
    ) -> EnthalpyMoments:
        """Merge two disjoint EnthalpyMoments summaries deterministically."""
        if left.sample_count == 0:
            return right
        if right.sample_count == 0:
            return left
        total = left.sample_count + right.sample_count
        sat_mean = (
            left.saturation_mean * left.sample_count
            + right.saturation_mean * right.sample_count
        ) / total
        return EnthalpyMoments(
            enthalpy=merge_channel_moments(left.enthalpy, right.enthalpy, min_std=self._min_std),
            pressure_drop=merge_channel_moments(
                left.pressure_drop, right.pressure_drop, min_std=self._min_std
            ),
            mass_flow=merge_channel_moments(left.mass_flow, right.mass_flow, min_std=self._min_std),
            saturation_mean=sat_mean,
            sample_count=total,
        )

    def _standardize_value(self, value: float, moment: ChannelMoments) -> float:
        if moment.empty_bucket or moment.zero_variance_guarded:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            diff = (
                Decimal(str(value))
                - Decimal(str(moment.anchor))
                - Decimal(str(moment.shifted_mean))
            )
            z_val = float(diff / Decimal(str(moment.std)))
        return min(max(z_val, -self._z_clip), self._z_clip)

    def transform_samples(
        self,
        samples: Sequence[WellheadSample],
        moments: EnthalpyMoments,
    ) -> tuple[NormalizedSampleVector, ...]:
        """Standardize active samples against centered brine moments in canonical order."""
        ordered = sorted(samples, key=lambda item: item.canonical_tuple())
        vectors: list[NormalizedSampleVector] = []
        for item in ordered:
            key = f"{item.well_id}:{item.timestamp_ms}:{item.sample_seq}"
            vectors.append(
                NormalizedSampleVector(
                    well_id=item.well_id,
                    sample_key=key,
                    z_enthalpy=self._standardize_value(item.brine_enthalpy_kj, moments.enthalpy),
                    z_pressure_drop=self._standardize_value(
                        item.pressure_drop_kpa, moments.pressure_drop
                    ),
                    z_mass_flow=self._standardize_value(item.mass_flow_kgs, moments.mass_flow),
                    bounded_saturation=self.scale_saturation_ratio(item.saturation_ratio),
                    isentropic_target_kw=item.isentropic_target_kw,
                    confidence_score=item.confidence_score,
                    silica_index=item.silica_index,
                )
            )
        return tuple(vectors)
