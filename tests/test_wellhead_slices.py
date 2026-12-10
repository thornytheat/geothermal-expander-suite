"""Tests for wellhead_slices causal cutoff, mask isolation, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from geothermal_expander.wellhead_slices import (
    WellheadSample,
    WellheadSliceService,
    canonical_sample_key,
    parse_wellhead_sample,
)


def _sample(
    well_id: str = "WH-A1",
    ts: int = 1_000,
    seq: int = 1,
    enthalpy: float = 742.0,
    active_mask: bool = True,
    status_flag: str = "normal",
    flow: float = 18.0,
) -> WellheadSample:
    return WellheadSample(
        well_id=well_id,
        timestamp_ms=ts,
        sample_seq=seq,
        brine_enthalpy_kj=enthalpy,
        pressure_drop_kpa=418.0,
        mass_flow_kgs=flow,
        saturation_ratio=0.91,
        rotor_rpm=2990.0,
        isentropic_target_kw=315.0,
        confidence_score=4.2,
        silica_index=0.15,
        active_mask=active_mask,
        status_flag=status_flag,
    )


class TestWellheadSlices(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WellheadSliceService()

    def test_causal_cutoff_rejects_future_samples(self) -> None:
        samples = [
            _sample("WH-01", ts=1000, seq=1),
            _sample("WH-02", ts=1050, seq=2),
            _sample("WH-03", ts=1051, seq=3),
            _sample("WH-04", ts=2000, seq=4),
        ]
        sliced = self.svc.slice_lot(samples, lot_id="lot-c", window_cutoff_ms=1050)
        self.assertEqual(sliced.audit.active_count, 2)
        self.assertEqual(sliced.audit.future_rejected_count, 2)
        self.assertEqual([s.well_id for s in sliced.active_samples], ["WH-01", "WH-02"])

    def test_padding_and_dry_well_masks_isolated(self) -> None:
        samples = [
            _sample("WH-01", ts=900, seq=1, enthalpy=740.0),
            _sample("WH-PAD", ts=910, seq=2, enthalpy=999999.0, active_mask=False),
            _sample("WH-DRY", ts=920, seq=3, enthalpy=888888.0, status_flag="dry_well"),
            _sample("WH-MNT", ts=930, seq=4, enthalpy=-77777.0, status_flag="maintenance"),
        ]
        sliced = self.svc.slice_lot(samples, lot_id="lot-m", window_cutoff_ms=1000)
        self.assertEqual(sliced.audit.active_count, 1)
        self.assertEqual(sliced.audit.masked_count, 3)
        self.assertEqual(sliced.active_samples[0].well_id, "WH-01")

    def test_non_finite_sentinel_rejected(self) -> None:
        samples = [
            _sample("WH-01", ts=900, seq=1, enthalpy=742.5),
            _sample("WH-NAN", ts=910, seq=2, enthalpy=math.nan),
            _sample("WH-INF", ts=920, seq=3, enthalpy=math.inf),
        ]
        sliced = self.svc.slice_lot(samples, lot_id="lot-f", window_cutoff_ms=1000)
        self.assertEqual(sliced.audit.active_count, 1)
        self.assertEqual(sliced.audit.invalid_numeric_count, 2)

    def test_canonical_ordering_independent_of_arrival_order(self) -> None:
        raw_a = [
            _sample("WH-03", ts=950, seq=2),
            _sample("WH-01", ts=980, seq=1),
            _sample("WH-01", ts=920, seq=3),
            _sample("WH-02", ts=940, seq=1),
        ]
        raw_b = list(reversed(raw_a))
        slice_a = self.svc.slice_lot(raw_a, lot_id="lot-o", window_cutoff_ms=1000)
        slice_b = self.svc.slice_lot(raw_b, lot_id="lot-o", window_cutoff_ms=1000)
        self.assertEqual(slice_a.active_samples, slice_b.active_samples)
        self.assertEqual(slice_a.slice_digest, slice_b.slice_digest)

    def test_duplicate_sample_keys_deduplicated(self) -> None:
        s1 = _sample("WH-01", ts=900, seq=7)
        sliced = self.svc.slice_lot([s1, s1], lot_id="lot-d", window_cutoff_ms=1000)
        self.assertEqual(sliced.audit.active_count, 1)
        self.assertEqual(sliced.audit.duplicate_dropped_count, 1)

    def test_micro_batch_and_wellhead_partitioning_preserve_all_samples(self) -> None:
        samples = [
            _sample("WH-01", ts=900, seq=1),
            _sample("WH-01", ts=910, seq=2),
            _sample("WH-02", ts=920, seq=3),
            _sample("WH-03", ts=930, seq=4),
            _sample("WH-03", ts=940, seq=5),
        ]
        sliced = self.svc.slice_lot(samples, lot_id="lot-p", window_cutoff_ms=1000)
        chunks = self.svc.partition_micro_batches(sliced, 2)
        self.assertEqual([len(c) for c in chunks], [2, 2, 1])
        by_well = self.svc.partition_by_wellhead(sliced)
        self.assertEqual(sorted(by_well.keys()), ["WH-01", "WH-02", "WH-03"])
        self.assertEqual(len(by_well["WH-01"]), 2)

    def test_exclude_retracted_keys_and_parse_dict(self) -> None:
        raw = _sample("WH-09", ts=950, seq=12).to_dict()
        parsed = parse_wellhead_sample(raw)
        key = canonical_sample_key(parsed)
        sliced = self.svc.slice_lot([parsed, _sample("WH-10", ts=960, seq=13)], lot_id="lot-r", window_cutoff_ms=1000)
        reduced = self.svc.exclude_wellhead_samples(sliced, {key})
        self.assertEqual(reduced.audit.active_count, 1)
        self.assertEqual(reduced.active_samples[0].well_id, "WH-10")


if __name__ == "__main__":
    unittest.main()
