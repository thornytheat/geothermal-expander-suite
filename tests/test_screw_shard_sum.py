"""Tests for screw_shard_sum Decimal 28-digit pairwise canonical tree reduction."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from geothermal_expander.screw_shard_sum import (
    ScrewShardReducer,
    pairwise_decimal_tree_sum,
)
from geothermal_expander.wellhead_slices import WellheadSample


def _build_samples() -> list[WellheadSample]:
    return [
        WellheadSample(
            well_id=f"WH-{i % 3}",
            timestamp_ms=1_733_700_000_000 + i * 1000,
            sample_seq=i + 1,
            brine_enthalpy_kj=740.123456 + i * 0.333333,
            pressure_drop_kpa=415.789 + i * 1.111,
            mass_flow_kgs=18.125 + (i % 4) * 0.375,
            saturation_ratio=0.905 + (i % 3) * 0.011,
            rotor_rpm=2985.0 + i * 3.0,
            isentropic_target_kw=310.111111 + i * 2.222222,
            confidence_score=3.5 + i * 0.25,
            silica_index=0.14 + (i % 3) * 0.04,
        )
        for i in range(9)
    ]


class TestScrewShardSum(unittest.TestCase):
    def test_order_invariance_under_multiple_shuffles(self) -> None:
        samples = _build_samples()
        base = ScrewShardReducer().reduce_samples(samples)
        rng = random.Random(42)
        for _ in range(5):
            perm = list(samples)
            rng.shuffle(perm)
            res = ScrewShardReducer().reduce_samples(perm)
            self.assertEqual(res.reduction_digest, base.reduction_digest)
            self.assertEqual(res.total_isentropic_kw, base.total_isentropic_kw)
            self.assertEqual(res.total_thermal_flux_kw, base.total_thermal_flux_kw)
            self.assertEqual(res.mean_enthalpy_kj, base.mean_enthalpy_kj)

    def test_single_item_micro_batch_and_full_batch_exact_parity(self) -> None:
        samples = _build_samples()
        full = ScrewShardReducer().reduce_samples(samples)

        single = ScrewShardReducer()
        for item in samples:
            single.ingest_samples([item])

        micro = ScrewShardReducer()
        for idx in range(0, len(samples), 3):
            micro.ingest_samples(samples[idx : idx + 3])

        self.assertEqual(single.reduce_current().reduction_digest, full.reduction_digest)
        self.assertEqual(micro.reduce_current().reduction_digest, full.reduction_digest)
        self.assertEqual(single.reduce_current().total_isentropic_kw, full.total_isentropic_kw)

    def test_multi_shard_merge_exact_invariance(self) -> None:
        samples = _build_samples()
        full = ScrewShardReducer().reduce_samples(samples)

        shard_a = ScrewShardReducer()
        shard_b = ScrewShardReducer()
        shard_c = ScrewShardReducer()
        shard_a.ingest_samples(samples[0::3])
        shard_b.ingest_samples(samples[1::3])
        shard_c.ingest_samples(samples[2::3])

        merged = ScrewShardReducer()
        merged.merge_from(shard_c)
        merged.merge_from(shard_a)
        merged.merge_from(shard_b)
        result = merged.reduce_current()
        self.assertEqual(result.reduction_digest, full.reduction_digest)
        self.assertEqual(result.shard_summaries, full.shard_summaries)

    def test_late_wellhead_retraction_matches_clean_recompute(self) -> None:
        samples = _build_samples()
        reducer = ScrewShardReducer()
        reducer.ingest_samples(samples)
        removed = reducer.retract_keys(["WH-1"])
        self.assertEqual(removed, 3)
        after = reducer.reduce_current()

        clean = ScrewShardReducer().reduce_samples([s for s in samples if s.well_id != "WH-1"])
        self.assertEqual(after.reduction_digest, clean.reduction_digest)
        self.assertEqual(after.total_isentropic_kw, clean.total_isentropic_kw)
        self.assertEqual(after.sample_count, 6)

    def test_pairwise_decimal_tree_sum_exact_high_precision(self) -> None:
        vals = [Decimal("1000000000000000000.0"), Decimal("0.00000001"), Decimal("-1000000000000000000.0")]
        # Exact 28-digit Decimal preserves tiny residual alongside 1e18 terms
        total = pairwise_decimal_tree_sum(vals)
        self.assertEqual(total, Decimal("0.00000001"))

    def test_empty_reduction_and_reset(self) -> None:
        reducer = ScrewShardReducer()
        empty = reducer.reduce_current()
        self.assertEqual(empty.sample_count, 0)
        self.assertEqual(empty.total_isentropic_kw, Decimal("0.000000000000"))
        reducer.ingest_samples(_build_samples()[:2])
        self.assertEqual(reducer.leaf_count(), 2)
        reducer.reset()
        self.assertEqual(reducer.leaf_count(), 0)


if __name__ == "__main__":
    unittest.main()
