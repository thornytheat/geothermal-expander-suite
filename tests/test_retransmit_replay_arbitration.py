"""Regression tests for corrected-reading retransmits, replay reproducibility, and baseline arbitration."""

from __future__ import annotations

import math
import unittest

from geothermal_expander.brine_drift_gate import BrineDriftGateService, wellhead_cluster_key
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.orc_ckpt_ledger import IdempotencyConflictError, OrcCheckpointLedger
from geothermal_expander.pipeline import ExpanderAlignmentPipeline
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.wellhead_slices import WellheadSample

CUTOFF = 1_000_000


def _sample(seq: int, *, well_id: str = "WH-A", enthalpy: float = 742.0) -> WellheadSample:
    return WellheadSample(
        well_id=well_id,
        timestamp_ms=1000 + seq,
        sample_seq=seq,
        brine_enthalpy_kj=enthalpy,
        pressure_drop_kpa=418.0,
        mass_flow_kgs=18.5,
        saturation_ratio=0.91,
        rotor_rpm=2995.0,
        isentropic_target_kw=318.0,
        confidence_score=4.2,
        silica_index=0.15,
    )


class TestCorrectedRetransmitAndReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = ExpanderAlignmentPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipe.close()

    def test_corrected_values_under_same_batch_key_conflict(self) -> None:
        first = self.pipe.commit_wellhead_lot(
            batch_key="lot-1",
            lot_id="lot-1",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(1), _sample(2)],
        )
        self.assertFalse(first["receipt"]["idempotent_replay"])
        # Same keys, corrected physical readings: must be intercepted, not
        # silently treated as an identical replay.
        with self.assertRaises(IdempotencyConflictError):
            self.pipe.commit_wellhead_lot(
                batch_key="lot-1",
                lot_id="lot-1",
                window_cutoff_ms=CUTOFF,
                samples=[_sample(1, enthalpy=742.5), _sample(2)],
            )
        state = self.pipe.current_state()
        self.assertEqual(state["generation"], first["receipt"]["generation"])
        self.assertEqual(state["weights"], list(first["gradient_step"]["updated_weights"]))

    def test_identical_replay_reproduces_original_digest_and_numbers(self) -> None:
        samples = [_sample(1), _sample(2), _sample(3)]
        first = self.pipe.commit_wellhead_lot(
            batch_key="lot-replay",
            lot_id="lot-replay",
            window_cutoff_ms=CUTOFF,
            samples=samples,
        )
        # Advance state with a later batch so re-deriving the response from
        # current weights would produce different numbers.
        self.pipe.commit_wellhead_lot(
            batch_key="lot-replay-2",
            lot_id="lot-replay-2",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(4)],
        )
        replay = self.pipe.commit_wellhead_lot(
            batch_key="lot-replay",
            lot_id="lot-replay",
            window_cutoff_ms=CUTOFF,
            samples=samples,
        )
        self.assertTrue(replay["receipt"]["idempotent_replay"])
        self.assertEqual(replay["receipt"]["generation"], first["receipt"]["generation"])
        self.assertEqual(replay["receipt"]["state_digest"], first["receipt"]["state_digest"])
        # Replay must be byte-for-byte identical to the original response except
        # for the replay flag itself.
        for key in ("reduction", "drift_gate", "gradient_step", "slice_audit"):
            self.assertEqual(replay[key], first[key], msg=key)
        self.assertEqual(
            {k: v for k, v in replay["receipt"].items() if k != "idempotent_replay"},
            {k: v for k, v in first["receipt"].items() if k != "idempotent_replay"},
        )

    def test_rejected_high_calibration_trial_does_not_poison_subsequent_batch(self) -> None:
        self.pipe.commit_wellhead_lot(
            batch_key="base",
            lot_id="base",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(1)],
        )
        gate_cal_before = self.pipe.current_state()["calibration_version"]
        # A stale-generation trial that nonetheless carries a very high
        # calibration version must be rejected *without* advancing the gate.
        with self.assertRaises(Exception):
            self.pipe.commit_wellhead_lot(
                batch_key="trial",
                lot_id="trial",
                window_cutoff_ms=CUTOFF,
                samples=[_sample(2)],
                calibration_version=9,
                expected_generation=0,
                expected_fence_epoch=1,
            )
        self.assertEqual(self.pipe.current_state()["calibration_version"], gate_cal_before)
        # A normal follow-up submission must still succeed.
        normal = self.pipe.commit_wellhead_lot(
            batch_key="normal",
            lot_id="normal",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(3)],
            calibration_version=1,
        )
        self.assertEqual(normal["receipt"]["generation"], 2)

    def test_idempotency_conflict_trial_does_not_poison_subsequent_batch(self) -> None:
        self.pipe.commit_wellhead_lot(
            batch_key="base",
            lot_id="base",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(1)],
        )
        gate_cal_before = self.pipe.current_state()["calibration_version"]
        with self.assertRaises(IdempotencyConflictError):
            self.pipe.commit_wellhead_lot(
                batch_key="base",
                lot_id="base",
                window_cutoff_ms=CUTOFF,
                samples=[_sample(1, enthalpy=800.0)],
                calibration_version=9,
            )
        self.assertEqual(self.pipe.current_state()["calibration_version"], gate_cal_before)
        follow = self.pipe.commit_wellhead_lot(
            batch_key="follow",
            lot_id="follow",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(2)],
            calibration_version=1,
        )
        self.assertEqual(follow["receipt"]["generation"], 2)

    def test_recommit_superseded_batch_after_rollback_revives_in_place(self) -> None:
        first = self.pipe.commit_wellhead_lot(
            batch_key="lot-x",
            lot_id="lot-x",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(1), _sample(2)],
        )
        self.pipe.commit_wellhead_lot(
            batch_key="lot-y",
            lot_id="lot-y",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(3)],
        )
        # Roll back past lot-y; lot-x survives, lot-y is superseded.
        self.pipe.rollback_generation(first["receipt"]["generation"], reason="retest")
        # Re-submitting the surviving batch is an idempotent replay, not a new
        # generation and not a primary-key violation.
        revived = self.pipe.commit_wellhead_lot(
            batch_key="lot-x",
            lot_id="lot-x",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(1), _sample(2)],
        )
        self.assertTrue(revived["receipt"]["idempotent_replay"])
        self.assertEqual(revived["receipt"]["generation"], first["receipt"]["generation"])
        self.assertEqual(revived["reduction"], first["reduction"])

    def test_recommit_superseded_batch_with_corrected_values_still_conflicts(self) -> None:
        first = self.pipe.commit_wellhead_lot(
            batch_key="lot-x",
            lot_id="lot-x",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(1), _sample(2)],
        )
        self.pipe.commit_wellhead_lot(
            batch_key="lot-y",
            lot_id="lot-y",
            window_cutoff_ms=CUTOFF,
            samples=[_sample(3)],
        )
        self.pipe.rollback_generation(first["receipt"]["generation"], reason="retest")
        with self.assertRaises(IdempotencyConflictError):
            self.pipe.commit_wellhead_lot(
                batch_key="lot-x",
                lot_id="lot-x",
                window_cutoff_ms=CUTOFF,
                samples=[_sample(1, enthalpy=745.0), _sample(2)],
            )


class TestLedgerPayloadDigestCoverage(unittest.TestCase):
    def test_digest_changes_when_only_values_change(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            base_kwargs = dict(
                batch_key="bk",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                sample_keys=["WH-A:1:1"],
                new_weights=(0.4, 0.3, 0.2, 0.1),
                active_sample_count=1,
            )
            ledger.commit_batch(
                payload_digest="digest-a",
                samples_payload=[{"well_id": "WH-A", "timestamp_ms": 1, "sample_seq": 1, "h": 742.0}],
                **base_kwargs,
            )
            with self.assertRaises(IdempotencyConflictError):
                ledger.commit_batch(
                    payload_digest="digest-b",
                    samples_payload=[{"well_id": "WH-A", "timestamp_ms": 1, "sample_seq": 1, "h": 742.5}],
                    **base_kwargs,
                )
        finally:
            ledger.close()


class TestBaselineArbitration(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = EnthalpyNormService()
        self.reducer = ScrewShardReducer()

    def _silica_sample(self, well_id: str, seq: int, silica: float) -> WellheadSample:
        return WellheadSample(
            well_id=well_id,
            timestamp_ms=1000 + seq,
            sample_seq=seq,
            brine_enthalpy_kj=742.0,
            pressure_drop_kpa=418.0,
            mass_flow_kgs=18.5,
            saturation_ratio=0.91,
            rotor_rpm=2995.0,
            isentropic_target_kw=318.0,
            confidence_score=4.0,
            silica_index=silica,
        )

    def test_fouled_cluster_does_not_drag_shared_clean_baseline(self) -> None:
        gate = BrineDriftGateService()
        fouled_batch = [
            self._silica_sample("CLEAN-1", 1, 0.15),
            self._silica_sample("CLEAN-2", 2, 0.16),
            self._silica_sample("FOUL-1", 3, 0.95),
            self._silica_sample("FOUL-2", 4, 0.98),
            self._silica_sample("FOUL-3", 5, 1.00),
        ]
        decision = gate.evaluate_shards(
            self.reducer.reduce_samples(fouled_batch),
            self.norm.fit_moments(fouled_batch),
            calibration_version=1,
            fence_epoch=1,
        )
        # The system must arbitrate and record an explanation.
        self.assertIsNotNone(decision.arbitration)
        self.assertIn("FOUL", decision.arbitration.contended_clusters)
        self.assertTrue(decision.arbitration.explanation)
        # Shared baseline stays anchored to the clean cluster.
        self.assertLess(gate.baseline_silica_ema, 0.3)
        # Clean wells keep full attenuation; fouled wells are damped.
        clean = [w for w in decision.shard_weights if w.well_id.startswith("CLEAN")]
        fouled = [w for w in decision.shard_weights if w.well_id.startswith("FOUL")]
        self.assertTrue(all(w.attenuation_factor > 0.95 for w in clean))
        self.assertTrue(all(w.attenuation_factor < 0.5 for w in fouled))

        clean_batch = [
            self._silica_sample("CLEAN-1", 6, 0.15),
            self._silica_sample("CLEAN-2", 7, 0.16),
        ]
        clean_decision = gate.evaluate_shards(
            self.reducer.reduce_samples(clean_batch),
            self.norm.fit_moments(clean_batch),
            calibration_version=1,
            fence_epoch=1,
        )
        # Clean-zone weights track confidence, not a baseline dragged upward by
        # the fouled cluster.
        self.assertGreater(clean_decision.weight_for_well("CLEAN-1"), 0.49)
        self.assertLess(gate.baseline_silica_ema, 0.3)

    def test_no_arbitration_when_clusters_are_comparable(self) -> None:
        gate = BrineDriftGateService()
        batch = [
            self._silica_sample("CLEAN-1", 1, 0.15),
            self._silica_sample("CLEAN-2", 2, 0.16),
            self._silica_sample("WH-N01", 3, 0.17),
            self._silica_sample("WH-N02", 4, 0.18),
        ]
        gate.evaluate_shards(
            self.reducer.reduce_samples(batch),
            self.norm.fit_moments(batch),
            calibration_version=1,
            fence_epoch=1,
        )
        decision = gate.evaluate_shards(
            self.reducer.reduce_samples(batch),
            self.norm.fit_moments(batch),
            calibration_version=1,
            fence_epoch=1,
        )
        self.assertIsNone(decision.arbitration)
        self.assertAlmostEqual(sum(w.effective_weight for w in decision.shard_weights), 1.0, places=12)

    def test_cluster_key_groups_numbered_wells(self) -> None:
        self.assertEqual(wellhead_cluster_key("WH-N01"), wellhead_cluster_key("WH-N02"))
        self.assertNotEqual(wellhead_cluster_key("WH-N01"), wellhead_cluster_key("FOUL-1"))


class TestHighOffsetBoundedCost(unittest.TestCase):
    @staticmethod
    def _stream(count: int, base: float, span: float) -> list[WellheadSample]:
        return [
            WellheadSample(
                well_id=f"WH-H{i % 12:02d}",
                timestamp_ms=CUTOFF - (count - i) * 25,
                sample_seq=i + 1,
                brine_enthalpy_kj=base + (i / max(1, count - 1)) * span,
                pressure_drop_kpa=418.0 + (i % 17) * 0.5,
                mass_flow_kgs=18.2 + (i % 9) * 0.2,
                saturation_ratio=0.90 + (i % 5) * 0.01,
                rotor_rpm=2975.0 + (i % 7) * 5.0,
                isentropic_target_kw=312.0 + (i % 13) * 1.4,
                confidence_score=4.0 + (i % 5) * 0.4,
                silica_index=0.15,
            )
            for i in range(count)
        ]

    def _measure(self, count: int, base: float, span: float):
        import gc
        import time
        import tracemalloc

        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        samples = self._stream(count, base, span)
        gc.collect()
        tracemalloc.start()
        try:
            start = time.perf_counter()
            pipe.commit_wellhead_lot(
                batch_key="offset-batch",
                lot_id="offset-batch",
                window_cutoff_ms=CUTOFF,
                samples=samples,
            )
            elapsed = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            pipe.close()
        return elapsed, peak

    def test_pipeline_handles_finite_extreme_offsets_without_decimal_error(self) -> None:
        pipe = ExpanderAlignmentPipeline(db_path=":memory:")
        try:
            for idx, offset in enumerate((1e8, 1e15, 1e50, 1e300)):
                result = pipe.commit_wellhead_lot(
                    batch_key=f"off-{idx}",
                    lot_id=f"off-{idx}",
                    window_cutoff_ms=CUTOFF,
                    samples=[
                        _sample(j + 1, well_id=f"WH-{idx}a", enthalpy=offset + 742.0 + 0.5 * j)
                        for j in range(8)
                    ],
                )
                self.assertEqual(result["reduction"]["sample_count"], 8)
                self.assertTrue(math.isfinite(float(result["reduction"]["mean_enthalpy_kj"])))
        finally:
            pipe.close()

    def test_per_item_cost_and_memory_do_not_grow_with_offset_cardinality(self) -> None:
        # Large baseline + wide spread of distinct brine enthalpies: per-item
        # latency and peak memory must stay flat as batch size doubles, i.e. the
        # batch is linear in size and the offset magnitude adds no extra cost.
        small_t, small_peak = self._measure(600, 1e12, 5e3)
        large_t, large_peak = self._measure(2400, 1e12, 5e3)
        per_item_small = small_peak / 600
        per_item_large = large_peak / 2400
        self.assertLessEqual(per_item_large / per_item_small, 2.0)
        # Latency scales at most linearly: quadrupling items must not blow up
        # super-linearly (guard against an accidental quadratic path).
        self.assertLessEqual(large_t, small_t * 8.0 + 0.05)

    def test_high_offset_moments_preserve_variance(self) -> None:
        norm = EnthalpyNormService()
        deltas = [1.0, 2.0, 3.0, 4.0]
        shifted = [
            _sample(i + 1, well_id=f"WH-{i}", enthalpy=1e15 + 700.0 + d)
            for i, d in enumerate(deltas)
        ]
        moments = norm.fit_moments(shifted)
        self.assertAlmostEqual(moments.enthalpy.variance, 1.25, places=7)
        self.assertFalse(moments.enthalpy.zero_variance_guarded)


class TestConcurrentRollbackIsolation(unittest.TestCase):
    def test_two_pipelines_share_ledger_without_stale_state_pollution(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "ledger.sqlite3")
            pipe_a = ExpanderAlignmentPipeline(db_path=db)
            pipe_b = ExpanderAlignmentPipeline(db_path=db)
            try:
                a = pipe_a.commit_wellhead_lot(
                    batch_key="shared",
                    lot_id="shared",
                    window_cutoff_ms=CUTOFF,
                    samples=[_sample(1)],
                )
                # B has stale local state (gen 0) but the ledger is at gen 1; it
                # must fence against the ledger and replay the stored result.
                b = pipe_b.commit_wellhead_lot(
                    batch_key="shared",
                    lot_id="shared",
                    window_cutoff_ms=CUTOFF,
                    samples=[_sample(1)],
                )
                self.assertTrue(b["receipt"]["idempotent_replay"])
                self.assertEqual(b["receipt"]["generation"], a["receipt"]["generation"])
                self.assertEqual(b["reduction"], a["reduction"])

                # A concurrent rollback (gen 1 -> new gen 2, epoch 2) must not
                # leave B's stepper/gate stale: B must fence against the ledger.
                rb = pipe_a.rollback_generation(0, reason="concurrent_rollback")
                self.assertEqual(rb["state"]["generation"], 2)
                self.assertEqual(rb["state"]["fence_epoch"], 2)
                nb = pipe_b.commit_wellhead_lot(
                    batch_key="after-rb",
                    lot_id="after-rb",
                    window_cutoff_ms=CUTOFF,
                    samples=[_sample(9, well_id="WH-B")],
                )
                self.assertEqual(nb["receipt"]["fence_epoch"], 2)
                self.assertEqual(nb["receipt"]["generation"], 3)
            finally:
                pipe_b.close()
                pipe_a.close()



if __name__ == "__main__":
    unittest.main()
