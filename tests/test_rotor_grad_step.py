"""Tests for rotor_grad_step micro-batch accumulation, clipping, decay, and fencing."""

from __future__ import annotations

import unittest

from geothermal_expander.brine_drift_gate import BrineDriftGateService
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.orc_ckpt_ledger import GenerationSnapshot
from geothermal_expander.rotor_grad_step import (
    FencedStepError,
    GradientStepConfig,
    RotorGradientStepper,
)
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.wellhead_slices import WellheadSample


def _fixture_vectors_and_gate():
    samples = [
        WellheadSample(
            well_id=f"WH-{i % 3}",
            timestamp_ms=5000 + i * 100,
            sample_seq=i + 1,
            brine_enthalpy_kj=740.0 + i * 1.4,
            pressure_drop_kpa=415.0 + i * 1.1,
            mass_flow_kgs=18.0 + (i % 3) * 0.6,
            saturation_ratio=0.90 + (i % 3) * 0.015,
            rotor_rpm=2990.0,
            isentropic_target_kw=310.0 + i * 4.5,
            confidence_score=4.0 + (i % 3) * 0.5,
            silica_index=0.15,
        )
        for i in range(6)
    ]
    norm = EnthalpyNormService()
    moments = norm.fit_moments(samples)
    vectors = norm.transform_samples(samples, moments)
    reduction = ScrewShardReducer().reduce_samples(samples)
    decision = BrineDriftGateService().evaluate_shards(
        reduction, moments, calibration_version=1, fence_epoch=1
    )
    return vectors, decision


class TestRotorGradStep(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        vectors, decision = _fixture_vectors_and_gate()
        full = RotorGradientStepper()
        full.accumulate_micro_batch(vectors, decision, generation=0, fence_epoch=1)
        out_full = full.flush_step(generation=0, fence_epoch=1)

        micro = RotorGradientStepper()
        for idx in range(0, len(vectors), 2):
            micro.accumulate_micro_batch(
                vectors[idx : idx + 2], decision, generation=0, fence_epoch=1
            )
        out_micro = micro.flush_step(generation=0, fence_epoch=1)

        single = RotorGradientStepper()
        for vec in reversed(vectors):
            single.accumulate_micro_batch([vec], decision, generation=0, fence_epoch=1)
        out_single = single.flush_step(generation=0, fence_epoch=1)

        self.assertEqual(out_full.updated_weights, out_micro.updated_weights)
        self.assertEqual(out_full.updated_weights, out_single.updated_weights)
        self.assertAlmostEqual(out_full.mean_squared_error, out_single.mean_squared_error, places=12)

    def test_l2_gradient_norm_clipping_enforced(self) -> None:
        vectors, decision = _fixture_vectors_and_gate()
        tight_cfg = GradientStepConfig(max_grad_norm=0.05, base_learning_rate=0.05)
        stepper = RotorGradientStepper(config=tight_cfg)
        stepper.accumulate_micro_batch(vectors, decision, generation=0, fence_epoch=1)
        outcome = stepper.flush_step(generation=0, fence_epoch=1)
        self.assertTrue(outcome.was_clipped)
        self.assertGreater(outcome.raw_grad_norm, 0.05)
        self.assertAlmostEqual(outcome.clipped_grad_norm, 0.05, places=10)

    def test_thermal_decay_schedule_reduces_learning_rate_monotonically(self) -> None:
        stepper = RotorGradientStepper()
        lr0 = stepper.effective_learning_rate(0)
        lr1 = stepper.effective_learning_rate(1)
        lr5 = stepper.effective_learning_rate(5)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr5)

    def test_generation_and_epoch_fencing_rejects_stale_updates(self) -> None:
        vectors, decision = _fixture_vectors_and_gate()
        stepper = RotorGradientStepper(generation=2, fence_epoch=3)
        with self.assertRaises(FencedStepError):
            stepper.accumulate_micro_batch(vectors, decision, generation=1, fence_epoch=3)
        with self.assertRaises(FencedStepError):
            stepper.accumulate_micro_batch(vectors, decision, generation=2, fence_epoch=2)

    def test_reset_from_snapshot_discards_unflushed_staged_gradients(self) -> None:
        vectors, decision = _fixture_vectors_and_gate()
        stepper = RotorGradientStepper(generation=0, fence_epoch=1)
        stepper.accumulate_micro_batch(vectors[:2], decision, generation=0, fence_epoch=1)
        self.assertEqual(stepper.staged_count, 2)

        snap = GenerationSnapshot(
            generation=5,
            fence_epoch=2,
            calibration_version=1,
            weights=(0.45, 0.35, 0.15, 0.05),
            active_sample_count=0,
            state_digest="abc",
            status="rolled_back",
            created_at_ms=1,
            metadata={},
        )
        stepper.reset_from_snapshot(snap)
        self.assertEqual(stepper.staged_count, 0)
        self.assertEqual(stepper.generation, 5)
        self.assertEqual(stepper.fence_epoch, 2)
        with self.assertRaises(FencedStepError):
            stepper.flush_step(generation=0, fence_epoch=1)

    def test_empty_flush_leaves_weights_unchanged(self) -> None:
        stepper = RotorGradientStepper(initial_weights=(0.4, 0.3, 0.2, 0.1))
        outcome = stepper.flush_step(generation=0, fence_epoch=1)
        self.assertEqual(outcome.applied_samples, 0)
        self.assertEqual(outcome.updated_weights, (0.4, 0.3, 0.2, 0.1))


if __name__ == "__main__":
    unittest.main()
