"""Wellhead telemetry slicing, causal window gating, and mask isolation service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from geothermal_expander.wellhead_slices.contracts import (
    MASKED_STATUS_FLAGS,
    SliceAuditSummary,
    SlicedWellBatch,
    WellheadSample,
)

_NUMERIC_FIELDS: tuple[str, ...] = (
    "brine_enthalpy_kj",
    "pressure_drop_kpa",
    "mass_flow_kgs",
    "saturation_ratio",
    "rotor_rpm",
    "isentropic_target_kw",
    "confidence_score",
    "silica_index",
)


def canonical_sample_key(sample: WellheadSample) -> str:
    """Build stable unique identifier for a single wellhead sample."""
    return f"{sample.well_id}:{sample.timestamp_ms}:{sample.sample_seq}"


def _coerce_float(raw: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = raw.get(key, default)
    if val is None or isinstance(val, bool):
        return math.nan
    try:
        return float(val)
    except (TypeError, ValueError):
        return math.nan


def parse_wellhead_sample(raw: dict[str, Any]) -> WellheadSample:
    """Parse an untrusted mapping into a typed WellheadSample record."""
    if not isinstance(raw, dict):
        raise ValueError("sample payload must be a JSON object")
    well_id = str(raw.get("well_id", "")).strip()
    if not well_id:
        raise ValueError("well_id must be a non-empty string")
    timestamp_ms = int(raw["timestamp_ms"])
    sample_seq = int(raw.get("sample_seq", 0))
    status_flag = str(raw.get("status_flag", "normal")).strip().lower() or "normal"
    active_mask = bool(raw.get("active_mask", True))
    return WellheadSample(
        well_id=well_id,
        timestamp_ms=timestamp_ms,
        sample_seq=sample_seq,
        brine_enthalpy_kj=_coerce_float(raw, "brine_enthalpy_kj"),
        pressure_drop_kpa=_coerce_float(raw, "pressure_drop_kpa"),
        mass_flow_kgs=_coerce_float(raw, "mass_flow_kgs"),
        saturation_ratio=_coerce_float(raw, "saturation_ratio"),
        rotor_rpm=_coerce_float(raw, "rotor_rpm"),
        isentropic_target_kw=_coerce_float(raw, "isentropic_target_kw"),
        confidence_score=_coerce_float(raw, "confidence_score", 0.0),
        silica_index=_coerce_float(raw, "silica_index", 0.1),
        active_mask=active_mask,
        status_flag=status_flag,
    )


def _has_finite_telemetry(sample: WellheadSample) -> bool:
    for field_name in _NUMERIC_FIELDS:
        value = getattr(sample, field_name)
        if not math.isfinite(value):
            return False
    return True


def _compute_slice_digest(
    lot_id: str,
    window_cutoff_ms: int,
    active_samples: Sequence[WellheadSample],
) -> str:
    # Digest the full canonical payload, not just the sample keys.  A station may
    # re-transmit a corrected reading under the original batch_key: the keys stay
    # identical while the physical values change, and that must surface as an
    # idempotency conflict instead of being silently accepted as a replay.
    payload = {
        "lot_id": lot_id,
        "window_cutoff_ms": window_cutoff_ms,
        "samples": [item.to_dict() for item in active_samples],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


class WellheadSliceService:
    """Filters, isolates, deduplicates, and canonically orders wellhead batches."""

    def __init__(self, strict_positive_flow: bool = False) -> None:
        self._strict_positive_flow = strict_positive_flow

    def is_masked(self, sample: WellheadSample) -> bool:
        """Return True if a sample is a dry-well, maintenance, or padding slot."""
        if not sample.active_mask:
            return True
        if sample.status_flag in MASKED_STATUS_FLAGS:
            return True
        if self._strict_positive_flow and sample.mass_flow_kgs <= 0.0:
            return True
        return False

    def is_causal(self, sample: WellheadSample, window_cutoff_ms: int) -> bool:
        """Return True only if sample timestamp does not exceed the window cutoff."""
        return sample.timestamp_ms <= window_cutoff_ms

    def slice_lot(
        self,
        samples: Iterable[WellheadSample | dict[str, Any]],
        *,
        lot_id: str,
        window_cutoff_ms: int,
        min_timestamp_ms: int | None = None,
    ) -> SlicedWellBatch:
        """Apply causal cutoff, padding isolation, deduplication, and canonical sort."""
        total_received = 0
        masked_count = 0
        future_rejected_count = 0
        invalid_numeric_count = 0
        duplicate_dropped_count = 0

        dedup_map: dict[tuple[str, int, int], WellheadSample] = {}
        for item in samples:
            total_received += 1
            sample = (
                item if isinstance(item, WellheadSample) else parse_wellhead_sample(item)
            )
            if self.is_masked(sample):
                masked_count += 1
                continue
            if not self.is_causal(sample, window_cutoff_ms):
                future_rejected_count += 1
                continue
            if min_timestamp_ms is not None and sample.timestamp_ms < min_timestamp_ms:
                masked_count += 1
                continue
            if not _has_finite_telemetry(sample):
                invalid_numeric_count += 1
                continue
            key = sample.canonical_tuple()
            if key in dedup_map:
                duplicate_dropped_count += 1
                continue
            dedup_map[key] = sample

        ordered = tuple(dedup_map[key] for key in sorted(dedup_map.keys()))
        well_ids = tuple(sorted({sample.well_id for sample in ordered}))
        audit = SliceAuditSummary(
            total_received=total_received,
            active_count=len(ordered),
            masked_count=masked_count,
            future_rejected_count=future_rejected_count,
            invalid_numeric_count=invalid_numeric_count,
            duplicate_dropped_count=duplicate_dropped_count,
            window_cutoff_ms=window_cutoff_ms,
        )
        digest = _compute_slice_digest(lot_id, window_cutoff_ms, ordered)
        return SlicedWellBatch(
            lot_id=lot_id,
            window_cutoff_ms=window_cutoff_ms,
            active_samples=ordered,
            shard_well_ids=well_ids,
            audit=audit,
            slice_digest=digest,
        )

    def partition_micro_batches(
        self,
        sliced_batch: SlicedWellBatch,
        micro_batch_size: int,
    ) -> tuple[tuple[WellheadSample, ...], ...]:
        """Split active samples into contiguous micro-batches without dropping elements."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        items = sliced_batch.active_samples
        if not items:
            return ()
        chunks: list[tuple[WellheadSample, ...]] = []
        for idx in range(0, len(items), micro_batch_size):
            chunks.append(items[idx : idx + micro_batch_size])
        return tuple(chunks)

    def partition_by_wellhead(
        self,
        sliced_batch: SlicedWellBatch,
    ) -> dict[str, tuple[WellheadSample, ...]]:
        """Group active samples into deterministic per-wellhead shards."""
        buckets: dict[str, list[WellheadSample]] = {}
        for sample in sliced_batch.active_samples:
            buckets.setdefault(sample.well_id, []).append(sample)
        return {
            well_id: tuple(buckets[well_id])
            for well_id in sorted(buckets.keys())
        }

    def exclude_wellhead_samples(
        self,
        sliced_batch: SlicedWellBatch,
        retracted_keys: set[str],
    ) -> SlicedWellBatch:
        """Produce a clean sliced batch with retracted sample keys removed."""
        remaining = tuple(
            sample
            for sample in sliced_batch.active_samples
            if canonical_sample_key(sample) not in retracted_keys
        )
        well_ids = tuple(sorted({sample.well_id for sample in remaining}))
        audit = SliceAuditSummary(
            total_received=sliced_batch.audit.total_received,
            active_count=len(remaining),
            masked_count=sliced_batch.audit.masked_count
            + (len(sliced_batch.active_samples) - len(remaining)),
            future_rejected_count=sliced_batch.audit.future_rejected_count,
            invalid_numeric_count=sliced_batch.audit.invalid_numeric_count,
            duplicate_dropped_count=sliced_batch.audit.duplicate_dropped_count,
            window_cutoff_ms=sliced_batch.window_cutoff_ms,
        )
        digest = _compute_slice_digest(
            sliced_batch.lot_id,
            sliced_batch.window_cutoff_ms,
            remaining,
        )
        return SlicedWellBatch(
            lot_id=sliced_batch.lot_id,
            window_cutoff_ms=sliced_batch.window_cutoff_ms,
            active_samples=remaining,
            shard_well_ids=well_ids,
            audit=audit,
            slice_digest=digest,
        )
