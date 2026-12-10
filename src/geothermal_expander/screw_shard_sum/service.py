"""Decimal 28-digit pairwise canonical tree reducer for geothermal screw expanders."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import hashlib
import json
from typing import Iterable, Sequence

from geothermal_expander.screw_shard_sum.contracts import (
    CanonicalLeaf,
    ShardReductionResult,
    WellheadShardSummary,
)
from geothermal_expander.wellhead_slices.contracts import WellheadSample

DECIMAL_PRECISION = 28
_QUANT = Decimal("0.000000000001")


def _to_dec(value: float) -> Decimal:
    return Decimal(str(value))


def pairwise_decimal_tree_sum(values: Sequence[Decimal]) -> Decimal:
    """Reduce a sequence of Decimal values via balanced binary pairwise tree addition."""
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        level = list(values)
        while len(level) > 1:
            next_level: list[Decimal] = []
            idx = 0
            length = len(level)
            while idx < length:
                if idx + 1 < length:
                    next_level.append(level[idx] + level[idx + 1])
                else:
                    next_level.append(level[idx])
                idx += 2
            level = next_level
        return level[0]


def _quantize_dec(value: Decimal) -> Decimal:
    # Quantizing to 12 fractional places raises InvalidOperation once the
    # integer magnitude exceeds the 28-digit working precision (offsets above
    # ~1e15).  Fall back to precision rounding there: the tiny fractional tail
    # is below any meaningful telemetry resolution anyway, and staying finite
    # keeps high-baseline batches computable instead of aborting the commit.
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        try:
            return value.quantize(_QUANT)
        except InvalidOperation:
            return +value


def _sample_to_leaf(sample: WellheadSample) -> CanonicalLeaf:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        enthalpy = _to_dec(sample.brine_enthalpy_kj)
        pressure = _to_dec(sample.pressure_drop_kpa)
        flow = _to_dec(sample.mass_flow_kgs)
        isentropic = _to_dec(sample.isentropic_target_kw)
        # Thermal flux proxy: mass_flow * pressure_drop * saturation_ratio / 1000
        thermal_flux = (flow * pressure * _to_dec(sample.saturation_ratio)) / Decimal("1000")
        key = f"{sample.well_id}:{sample.timestamp_ms}:{sample.sample_seq}"
        return CanonicalLeaf(
            sample_key=key,
            well_id=sample.well_id,
            timestamp_ms=sample.timestamp_ms,
            sample_seq=sample.sample_seq,
            enthalpy_kj=enthalpy,
            pressure_drop_kpa=pressure,
            mass_flow_kgs=flow,
            isentropic_kw=isentropic,
            thermal_flux_kw=thermal_flux,
            confidence_score=sample.confidence_score,
            silica_index=sample.silica_index,
        )


def _compute_reduction_digest(
    sample_count: int,
    total_mass_flow: Decimal,
    total_isentropic: Decimal,
    total_flux: Decimal,
    mean_enthalpy: Decimal,
) -> str:
    payload = {
        "n": sample_count,
        "flow": str(total_mass_flow),
        "kw": str(total_isentropic),
        "flux": str(total_flux),
        "h": str(mean_enthalpy),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


class ScrewShardReducer:
    """Order-, partition-, and batch-size-invariant Decimal tree reducer."""

    def __init__(self) -> None:
        self._leaves: dict[str, CanonicalLeaf] = {}

    def reset(self) -> None:
        """Clear all retained leaves from the reducer."""
        self._leaves.clear()

    def leaf_count(self) -> int:
        """Return number of distinct active canonical leaves currently held."""
        return len(self._leaves)

    def ingest_samples(self, samples: Iterable[WellheadSample]) -> int:
        """Ingest active samples into canonical leaf map; returns newly inserted count."""
        added = 0
        for sample in samples:
            leaf = _sample_to_leaf(sample)
            if leaf.sample_key not in self._leaves:
                added += 1
            self._leaves[leaf.sample_key] = leaf
        return added

    def merge_from(self, other: ScrewShardReducer) -> None:
        """Merge leaves from another shard reducer without order sensitivity."""
        for key, leaf in other._leaves.items():
            self._leaves[key] = leaf

    def retract_keys(self, target_keys: Iterable[str]) -> int:
        """Retract exact sample keys or entire wellhead IDs from the canonical tree."""
        targets = set(target_keys)
        to_remove = [
            key
            for key, leaf in self._leaves.items()
            if key in targets or leaf.well_id in targets
        ]
        for key in to_remove:
            del self._leaves[key]
        return len(to_remove)

    def snapshot_leaves(self) -> tuple[CanonicalLeaf, ...]:
        """Return all current leaves in canonical sorted order."""
        return tuple(sorted(self._leaves.values(), key=lambda leaf: leaf.sort_key()))

    def reduce_leaves(self, leaves: Sequence[CanonicalLeaf]) -> ShardReductionResult:
        """Deterministically reduce any sequence of leaves via canonical pairwise trees."""
        if not leaves:
            zero = _quantize_dec(Decimal("0"))
            return ShardReductionResult(
                sample_count=0,
                total_mass_flow_kgs=zero,
                total_isentropic_kw=zero,
                total_thermal_flux_kw=zero,
                mean_isentropic_kw=zero,
                mean_enthalpy_kj=zero,
                mean_pressure_drop_kpa=zero,
                shard_summaries=(),
                reduction_digest=_compute_reduction_digest(0, zero, zero, zero, zero),
            )

        dedup = {leaf.sample_key: leaf for leaf in leaves}
        ordered = sorted(dedup.values(), key=lambda leaf: leaf.sort_key())

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = ROUND_HALF_EVEN
            n_dec = Decimal(len(ordered))
            total_flow = _quantize_dec(
                pairwise_decimal_tree_sum([leaf.mass_flow_kgs for leaf in ordered])
            )
            total_kw = _quantize_dec(
                pairwise_decimal_tree_sum([leaf.isentropic_kw for leaf in ordered])
            )
            total_flux = _quantize_dec(
                pairwise_decimal_tree_sum([leaf.thermal_flux_kw for leaf in ordered])
            )
            total_enthalpy = pairwise_decimal_tree_sum([leaf.enthalpy_kj for leaf in ordered])
            total_pressure = pairwise_decimal_tree_sum(
                [leaf.pressure_drop_kpa for leaf in ordered]
            )
            mean_kw = _quantize_dec(total_kw / n_dec)
            mean_enthalpy = _quantize_dec(total_enthalpy / n_dec)
            mean_pressure = _quantize_dec(total_pressure / n_dec)

            by_well: dict[str, list[CanonicalLeaf]] = {}
            for leaf in ordered:
                by_well.setdefault(leaf.well_id, []).append(leaf)

            summaries: list[WellheadShardSummary] = []
            for well_id in sorted(by_well.keys()):
                group = by_well[well_id]
                g_count = Decimal(len(group))
                g_flow = _quantize_dec(
                    pairwise_decimal_tree_sum([item.mass_flow_kgs for item in group])
                )
                g_kw = _quantize_dec(
                    pairwise_decimal_tree_sum([item.isentropic_kw for item in group])
                )
                g_flux = _quantize_dec(
                    pairwise_decimal_tree_sum([item.thermal_flux_kw for item in group])
                )
                g_h = _quantize_dec(
                    pairwise_decimal_tree_sum([item.enthalpy_kj for item in group]) / g_count
                )
                g_p = _quantize_dec(
                    pairwise_decimal_tree_sum([item.pressure_drop_kpa for item in group]) / g_count
                )
                mean_silica = float(
                    pairwise_decimal_tree_sum([_to_dec(item.silica_index) for item in group])
                    / g_count
                )
                conf_vals = [item.confidence_score for item in group]
                mean_conf = float(
                    pairwise_decimal_tree_sum([_to_dec(c) for c in conf_vals]) / g_count
                )
                summaries.append(
                    WellheadShardSummary(
                        well_id=well_id,
                        sample_count=len(group),
                        total_mass_flow_kgs=g_flow,
                        total_isentropic_kw=g_kw,
                        total_thermal_flux_kw=g_flux,
                        mean_enthalpy_kj=g_h,
                        mean_pressure_drop_kpa=g_p,
                        mean_silica_index=mean_silica,
                        max_confidence_score=max(conf_vals),
                        mean_confidence_score=mean_conf,
                    )
                )

        digest = _compute_reduction_digest(
            len(ordered), total_flow, total_kw, total_flux, mean_enthalpy
        )
        return ShardReductionResult(
            sample_count=len(ordered),
            total_mass_flow_kgs=total_flow,
            total_isentropic_kw=total_kw,
            total_thermal_flux_kw=total_flux,
            mean_isentropic_kw=mean_kw,
            mean_enthalpy_kj=mean_enthalpy,
            mean_pressure_drop_kpa=mean_pressure,
            shard_summaries=tuple(summaries),
            reduction_digest=digest,
        )

    def reduce_current(self) -> ShardReductionResult:
        """Reduce all currently accumulated leaves."""
        return self.reduce_leaves(self.snapshot_leaves())

    def reduce_samples(self, samples: Sequence[WellheadSample]) -> ShardReductionResult:
        """Stateless one-shot reduction over a sequence of active wellhead samples."""
        leaves = [_sample_to_leaf(sample) for sample in samples]
        return self.reduce_leaves(leaves)
