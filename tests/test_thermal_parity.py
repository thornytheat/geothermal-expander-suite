"""Tests for thermal_parity execution-mode matrix, fault replay, and linear memory."""

from __future__ import annotations

import unittest

from geothermal_expander.pipeline import ExpanderAlignmentPipeline
from geothermal_expander.thermal_parity import ThermalParityProbe
from geothermal_expander.wellhead_slices import WellheadSample


def _sample_stream() -> list[WellheadSample]:
    return [
        WellheadSample(
            well_id=f"WH-P{i % 4}",
            timestamp_ms=1733745500000 + i * 500,
            sample_seq=i + 1,
            brine_enthalpy_kj=740.25 + i * 0.65,
            pressure_drop_kpa=416.5 + i * 0.9,
            mass_flow_kgs=18.1 + (i % 4) * 0.4,
            saturation_ratio=0.905 + (i % 3) * 0.012,
            rotor_rpm=2985.0 + i * 4.0,
            isentropic_target_kw=312.5 + i * 2.1,
            confidence_score=4.0 + (i % 4) * 0.3,
            silica_index=0.14 + (i % 3) * 0.03,
        )
        for i in range(8)
    ]


class TestThermalParity(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = ThermalParityProbe()

    def test_six_execution_modes_achieve_exact_parity(self) -> None:
        samples = _sample_stream()
        report = self.probe.run_parity_matrix(samples, window_cutoff_ms=1733745600000)
        self.assertTrue(report.all_matched)
        self.assertLessEqual(report.max_weight_drift, 1e-12)
        self.assertLessEqual(report.max_mse_drift, 1e-12)
        self.assertEqual(len(report.modes), 6)

    def test_fault_replay_confirms_fencing_and_retraction_isolation(self) -> None:
        samples = _sample_stream()
        report = self.probe.run_fault_replay(samples, window_cutoff_ms=1733745600000)
        self.assertTrue(report.parity.all_matched)
        self.assertTrue(report.stale_generation_rejected)
        self.assertTrue(report.stale_calibration_rejected)
        self.assertTrue(report.stale_accumulator_isolated)
        self.assertTrue(report.retraction_exact_match)
        self.assertTrue(report.memory_probe.is_linear_bounded)

    def test_linear_memory_probe_stays_bounded(self) -> None:
        mem = self.probe.probe_linear_memory(small_n=80, large_n=320, max_scaling_ratio=2.5)
        self.assertTrue(mem.is_linear_bounded)
        self.assertGreater(mem.large_peak_kb, 0.0)
        self.assertLessEqual(mem.scaling_ratio, 2.5)

    def test_linear_memory_probe_validates_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.probe_linear_memory(small_n=100, large_n=50)

    def test_pipeline_rollback_isolates_all_downstream_modules(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            samples = _sample_stream()
            c1 = pipe.commit_wellhead_lot(
                batch_key="p-lot-1",
                lot_id="lot-1",
                window_cutoff_ms=1733745600000,
                samples=samples[:4],
                calibration_version=1,
            )
            c2 = pipe.commit_wellhead_lot(
                batch_key="p-lot-2",
                lot_id="lot-2",
                window_cutoff_ms=1733745600000,
                samples=samples[4:],
                calibration_version=2,
            )
            self.assertEqual(c1["receipt"]["generation"], 1)
            self.assertEqual(c2["receipt"]["generation"], 2)

            rb = pipe.rollback_generation(1, reason="recheck_drift")
            state = rb["state"]
            self.assertEqual(state["generation"], 3)
            self.assertEqual(state["fence_epoch"], 2)
            self.assertEqual(state["gate_fence_epoch"], 2)
            self.assertEqual(state["stepper_fence_epoch"], 2)
            self.assertEqual(state["stepper_staged_count"], 0)
            self.assertEqual(state["reduction"]["sample_count"], 4)
        finally:
            pipe.close()

    def test_pipeline_late_retraction_recomputes_deterministically(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            samples = _sample_stream()
            pipe.commit_wellhead_lot(
                batch_key="p-ret-1",
                lot_id="lot-ret",
                window_cutoff_ms=1733745600000,
                samples=samples,
                calibration_version=1,
            )
            retracted = pipe.retract_wellhead("WH-P0", reason="late_well_drift")
            state = retracted["state"]
            self.assertIn("WH-P0", state["retracted_keys"])
            self.assertEqual(state["reduction"]["sample_count"], 6)
            self.assertEqual(state["fence_epoch"], 2)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
