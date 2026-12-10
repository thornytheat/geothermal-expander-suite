"""Tests for brine_drift_gate silica attenuation, extreme confidence, and version fencing."""

from __future__ import annotations

import math
import unittest

from geothermal_expander.brine_drift_gate import (
    BrineDriftGateService,
    StaleCalibrationError,
    stable_confidence_weights,
)
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.wellhead_slices import WellheadSample


def _sample(well_id: str, seq: int, conf: float, silica: float, enthalpy: float = 742.0) -> WellheadSample:
    return WellheadSample(
        well_id=well_id,
        timestamp_ms=10_000 + seq,
        sample_seq=seq,
        brine_enthalpy_kj=enthalpy,
        pressure_drop_kpa=418.0,
        mass_flow_kgs=18.5,
        saturation_ratio=0.91,
        rotor_rpm=3000.0,
        isentropic_target_kw=318.0,
        confidence_score=conf,
        silica_index=silica,
    )


class TestBrineDriftGate(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = EnthalpyNormService()
        self.reducer = ScrewShardReducer()

    def test_extreme_positive_confidence_scores_never_overflow(self) -> None:
        weights, log_norm = stable_confidence_weights([1000.0, 999.0, 998.0])
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertTrue(math.isfinite(log_norm))
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])

    def test_extreme_negative_confidence_scores_never_underflow_to_zero_sum(self) -> None:
        weights, log_norm = stable_confidence_weights([-1000.0, -1001.0, -1002.0])
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertTrue(math.isfinite(log_norm))

    def test_silica_scaling_outlier_shard_quarantined(self) -> None:
        samples = [
            _sample("WH-GOOD-1", 1, conf=4.0, silica=0.15),
            _sample("WH-GOOD-2", 2, conf=4.0, silica=0.18),
            _sample("WH-SCALED", 3, conf=9.0, silica=1.80),
        ]
        reduction = self.reducer.reduce_samples(samples)
        moments = self.norm.fit_moments(samples)
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        decision = gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=1)

        self.assertIn("WH-SCALED", decision.quarantined_well_ids)
        self.assertEqual(decision.weight_for_well("WH-SCALED"), 0.0)
        self.assertEqual(decision.active_shard_count, 2)
        healthy_sum = decision.weight_for_well("WH-GOOD-1") + decision.weight_for_well("WH-GOOD-2")
        self.assertAlmostEqual(healthy_sum, 1.0, places=12)

    def test_moderate_silica_drift_is_attenuated_relative_to_clean_well(self) -> None:
        samples = [
            _sample("WH-CLEAN", 1, conf=5.0, silica=0.15),
            _sample("WH-DRIFT", 2, conf=5.0, silica=0.85),
        ]
        reduction = self.reducer.reduce_samples(samples)
        moments = self.norm.fit_moments(samples)
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        decision = gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=1)
        self.assertEqual(decision.quarantined_well_ids, ())
        self.assertGreater(
            decision.weight_for_well("WH-CLEAN"),
            decision.weight_for_well("WH-DRIFT"),
        )

    def test_stale_calibration_version_and_fence_epoch_rejected(self) -> None:
        samples = [_sample("WH-A", 1, conf=3.0, silica=0.15)]
        reduction = self.reducer.reduce_samples(samples)
        moments = self.norm.fit_moments(samples)
        gate = BrineDriftGateService(calibration_version=2, fence_epoch=3)
        with self.assertRaises(StaleCalibrationError):
            gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=3)
        with self.assertRaises(StaleCalibrationError):
            gate.evaluate_shards(reduction, moments, calibration_version=2, fence_epoch=2)

    def test_reset_fence_clears_stale_baseline_and_updates_epoch(self) -> None:
        samples = [_sample("WH-A", 1, conf=3.0, silica=0.60)]
        reduction = self.reducer.reduce_samples(samples)
        moments = self.norm.fit_moments(samples)
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        gate.evaluate_shards(reduction, moments, calibration_version=2, fence_epoch=1)
        self.assertGreater(gate.baseline_silica_ema, 0.5)

        gate.reset_fence(calibration_version=1, fence_epoch=2, baseline_silica_ema=0.15)
        self.assertEqual(gate.calibration_version, 1)
        self.assertEqual(gate.fence_epoch, 2)
        self.assertAlmostEqual(gate.baseline_silica_ema, 0.15, places=10)


if __name__ == "__main__":
    unittest.main()
