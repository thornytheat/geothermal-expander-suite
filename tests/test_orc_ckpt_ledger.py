"""Tests for orc_ckpt_ledger SQLite WAL optimistic concurrency, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from geothermal_expander.orc_ckpt_ledger import (
    IdempotencyConflictError,
    LedgerError,
    OrcCheckpointLedger,
    StaleGenerationError,
)


def _sample_dict(well_id: str, seq: int) -> dict:
    return {
        "well_id": well_id,
        "timestamp_ms": 1733745500000 + seq * 1000,
        "sample_seq": seq,
        "brine_enthalpy_kj": 742.0 + seq,
        "pressure_drop_kpa": 418.0,
        "mass_flow_kgs": 18.5,
        "saturation_ratio": 0.91,
        "rotor_rpm": 2995.0,
        "isentropic_target_kw": 318.0,
        "confidence_score": 4.2,
        "silica_index": 0.15,
        "active_mask": True,
        "status_flag": "normal",
    }


class TestOrcCkptLedger(unittest.TestCase):
    def test_genesis_snapshot_initialized(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            snap = ledger.current_snapshot()
            self.assertEqual(snap.generation, 0)
            self.assertEqual(snap.fence_epoch, 1)
            self.assertEqual(snap.status, "genesis")
        finally:
            ledger.close()

    def test_idempotent_batch_key_replay_and_conflict_detection(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            s1 = _sample_dict("WH-1", 1)
            r1 = ledger.commit_batch(
                batch_key="bk-001",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                payload_digest="dig-a",
                sample_keys=["WH-1:1733745501000:1"],
                samples_payload=[s1],
                new_weights=(0.46, 0.34, 0.15, 0.05),
                active_sample_count=1,
            )
            self.assertFalse(r1.idempotent_replay)
            self.assertEqual(r1.generation, 1)

            r2 = ledger.commit_batch(
                batch_key="bk-001",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                payload_digest="dig-a",
                sample_keys=["WH-1:1733745501000:1"],
                samples_payload=[s1],
                new_weights=(0.46, 0.34, 0.15, 0.05),
                active_sample_count=1,
            )
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(r2.generation, 1)
            self.assertEqual(ledger.current_snapshot().generation, 1)

            with self.assertRaises(IdempotencyConflictError):
                ledger.commit_batch(
                    batch_key="bk-001",
                    expected_generation=1,
                    expected_fence_epoch=1,
                    calibration_version=1,
                    payload_digest="dig-DIFFERENT",
                    sample_keys=["WH-1:1733745501000:1"],
                    samples_payload=[s1],
                    new_weights=(0.46, 0.34, 0.15, 0.05),
                    active_sample_count=1,
                )
        finally:
            ledger.close()

    def test_optimistic_concurrency_rejects_stale_generation_and_epoch(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            ledger.commit_batch(
                batch_key="bk-1",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                payload_digest="d1",
                sample_keys=["WH-1:1:1"],
                samples_payload=[_sample_dict("WH-1", 1)],
                new_weights=(0.5, 0.3, 0.15, 0.05),
                active_sample_count=1,
            )
            with self.assertRaises(StaleGenerationError):
                ledger.commit_batch(
                    batch_key="bk-2",
                    expected_generation=0,
                    expected_fence_epoch=1,
                    calibration_version=1,
                    payload_digest="d2",
                    sample_keys=[],
                    samples_payload=[],
                    new_weights=(0.5, 0.3, 0.15, 0.05),
                    active_sample_count=0,
                )
        finally:
            ledger.close()

    def test_rollback_bumps_fence_epoch_and_supersedes_commits(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            ledger.commit_batch(
                batch_key="bk-1",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                payload_digest="d1",
                sample_keys=["WH-1:1:1"],
                samples_payload=[_sample_dict("WH-1", 1)],
                new_weights=(0.50, 0.30, 0.15, 0.05),
                active_sample_count=1,
            )
            ledger.commit_batch(
                batch_key="bk-2",
                expected_generation=1,
                expected_fence_epoch=1,
                calibration_version=2,
                payload_digest="d2",
                sample_keys=["WH-2:2:2"],
                samples_payload=[_sample_dict("WH-2", 2)],
                new_weights=(0.60, 0.25, 0.10, 0.05),
                active_sample_count=1,
            )

            rb = ledger.rollback_to_generation(1, reason="bad_batch_2")
            self.assertEqual(rb.new_generation, 3)
            self.assertEqual(rb.new_fence_epoch, 2)
            self.assertEqual(rb.superseded_commits, 1)
            self.assertEqual(rb.restored_weights, (0.50, 0.30, 0.15, 0.05))
            active = ledger.list_active_sample_payloads()
            self.assertEqual([item["well_id"] for item in active], ["WH-1"])
        finally:
            ledger.close()

    def test_record_retraction_filters_active_payloads(self) -> None:
        ledger = OrcCheckpointLedger(":memory:")
        try:
            ledger.commit_batch(
                batch_key="bk-1",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                payload_digest="d1",
                sample_keys=["WH-1:1:1", "WH-2:2:2"],
                samples_payload=[_sample_dict("WH-1", 1), _sample_dict("WH-2", 2)],
                new_weights=(0.50, 0.30, 0.15, 0.05),
                active_sample_count=2,
            )
            rec = ledger.record_retraction(
                target_key="WH-2",
                reason="late_sensor_fault",
                recomputed_weights=(0.48, 0.32, 0.15, 0.05),
                recomputed_sample_count=1,
                calibration_version=1,
            )
            self.assertEqual(rec.applied_generation, 2)
            self.assertEqual(rec.fence_epoch, 2)
            remaining = ledger.list_active_sample_payloads()
            self.assertEqual([item["well_id"] for item in remaining], ["WH-1"])
        finally:
            ledger.close()

    def test_wal_file_persistence_reopens_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "orc_wal.sqlite3"
            l1 = OrcCheckpointLedger(db_file)
            l1.commit_batch(
                batch_key="wal-1",
                expected_generation=0,
                expected_fence_epoch=1,
                calibration_version=1,
                payload_digest="dw1",
                sample_keys=["WH-1:1:1"],
                samples_payload=[_sample_dict("WH-1", 1)],
                new_weights=(0.49, 0.31, 0.15, 0.05),
                active_sample_count=1,
            )
            l1.close()

            l2 = OrcCheckpointLedger(db_file)
            try:
                snap = l2.current_snapshot()
                self.assertEqual(snap.generation, 1)
                self.assertEqual(snap.weights, (0.49, 0.31, 0.15, 0.05))
                with self.assertRaises(LedgerError):
                    l2.get_snapshot(999)
            finally:
                l2.close()


if __name__ == "__main__":
    unittest.main()
