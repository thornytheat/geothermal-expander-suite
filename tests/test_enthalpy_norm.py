"""Tests for enthalpy_norm shifted centered moments and saturation scaling."""

from __future__ import annotations

import math
import unittest

from geothermal_expander.enthalpy_norm import EnthalpyNormService, merge_channel_moments
from geothermal_expander.wellhead_slices import WellheadSample


def _make_sample(seq: int, enthalpy: float, pressure: float, sat: float = 0.91) -> WellheadSample:
    return WellheadSample(
        well_id=f"WH-{seq % 3}",
        timestamp_ms=1000 + seq,
        sample_seq=seq,
        brine_enthalpy_kj=enthalpy,
        pressure_drop_kpa=pressure,
        mass_flow_kgs=18.0 + (seq % 4) * 0.5,
        saturation_ratio=sat,
        rotor_rpm=3000.0,
        isentropic_target_kw=315.0 + seq,
        confidence_score=4.0,
        silica_index=0.15,
    )


class TestEnthalpyNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = EnthalpyNormService()

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_deltas = [1.0, 2.0, 3.0, 4.0]
        base_samples = [_make_sample(i, 700.0 + d, 400.0 + d) for i, d in enumerate(base_deltas)]
        offset = 1e11
        shifted_samples = [
            _make_sample(i, offset + 700.0 + d, offset + 400.0 + d)
            for i, d in enumerate(base_deltas)
        ]

        m_base = self.norm.fit_moments(base_samples)
        m_shifted = self.norm.fit_moments(shifted_samples)
        self.assertAlmostEqual(m_base.enthalpy.variance, 1.25, places=12)
        self.assertAlmostEqual(m_shifted.enthalpy.variance, 1.25, places=12)
        self.assertAlmostEqual(m_base.pressure_drop.std, m_shifted.pressure_drop.std, places=12)

        vec_base = self.norm.transform_samples(base_samples, m_base)
        vec_shifted = self.norm.transform_samples(shifted_samples, m_shifted)
        for vb, vs in zip(vec_base, vec_shifted):
            self.assertAlmostEqual(vb.z_enthalpy, vs.z_enthalpy, places=10)
            self.assertAlmostEqual(vb.z_pressure_drop, vs.z_pressure_drop, places=10)

    def test_zero_variance_bucket_guarded_without_nan(self) -> None:
        samples = [_make_sample(i, 745.0, 420.0) for i in range(5)]
        moments = self.norm.fit_moments(samples)
        self.assertTrue(moments.enthalpy.zero_variance_guarded)
        self.assertEqual(moments.enthalpy.std, 1.0)
        vectors = self.norm.transform_samples(samples, moments)
        for vec in vectors:
            self.assertEqual(vec.z_enthalpy, 0.0)
            self.assertEqual(vec.z_pressure_drop, 0.0)
            self.assertTrue(math.isfinite(vec.z_mass_flow))

    def test_empty_bucket_guard_returns_safe_defaults(self) -> None:
        moments = self.norm.fit_moments([])
        self.assertTrue(moments.enthalpy.empty_bucket)
        self.assertEqual(moments.sample_count, 0)
        self.assertEqual(moments.enthalpy.std, 1.0)
        self.assertEqual(self.norm.transform_samples([], moments), ())

    def test_parallel_shard_moment_merge_matches_full_batch(self) -> None:
        samples = [
            _make_sample(i, 1e9 + 740.0 + i * 1.75, 1e8 + 410.0 + i * 0.9)
            for i in range(10)
        ]
        full = self.norm.fit_moments(samples)
        left = self.norm.fit_moments(samples[:4])
        right = self.norm.fit_moments(samples[4:])
        merged = self.norm.merge_moments(left, right)
        self.assertAlmostEqual(full.enthalpy.mean, merged.enthalpy.mean, places=10)
        self.assertAlmostEqual(full.enthalpy.variance, merged.enthalpy.variance, places=10)
        self.assertAlmostEqual(full.pressure_drop.variance, merged.pressure_drop.variance, places=10)

    def test_merge_channel_moments_handles_empty_side(self) -> None:
        samples = [_make_sample(1, 741.0, 412.0), _make_sample(2, 749.0, 424.0)]
        non_empty = self.norm.fit_moments(samples).enthalpy
        empty = self.norm.fit_moments([]).enthalpy
        self.assertEqual(merge_channel_moments(empty, non_empty), non_empty)
        self.assertEqual(merge_channel_moments(non_empty, empty), non_empty)

    def test_bounded_saturation_ratio_clamping(self) -> None:
        self.assertEqual(self.norm.scale_saturation_ratio(0.20), 0.0)
        self.assertEqual(self.norm.scale_saturation_ratio(1.90), 1.0)
        self.assertEqual(self.norm.scale_saturation_ratio(math.nan), 0.0)
        mid = self.norm.scale_saturation_ratio(0.875)
        self.assertAlmostEqual(mid, 0.5, places=10)


if __name__ == "__main__":
    unittest.main()
