"""End-to-end orchestration pipeline composing all 7 geothermal alignment modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from geothermal_expander.brine_drift_gate import BrineDriftGateService, StaleCalibrationError
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.orc_ckpt_ledger import OrcCheckpointLedger
from geothermal_expander.rotor_grad_step import GradientStepConfig, RotorGradientStepper
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.thermal_parity import FaultReplayReport, ThermalParityProbe
from geothermal_expander.wellhead_slices import (
    WellheadSample,
    WellheadSliceService,
    canonical_sample_key,
    parse_wellhead_sample,
)


def load_sample_lot(path: str | Path) -> dict[str, Any]:
    """Load a JSON telemetry lot from disk."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "samples" not in data:
        raise ValueError("sample lot JSON must contain a top-level 'samples' list")
    return data


class ExpanderAlignmentPipeline:
    """Stateful, generation-fenced geothermal screw expander micro-batch pipeline."""

    def __init__(
        self,
        *,
        db_path: str | Path = ":memory:",
        initial_weights: Sequence[float] = (0.45, 0.35, 0.15, 0.05),
        step_config: GradientStepConfig | None = None,
    ) -> None:
        self._initial_weights = tuple(float(w) for w in initial_weights)
        self._slicer = WellheadSliceService()
        self._norm = EnthalpyNormService()
        self._reducer = ScrewShardReducer()
        self._ledger = OrcCheckpointLedger(
            db_path=db_path, initial_weights=self._initial_weights, initial_calibration_version=1
        )
        snap = self._ledger.current_snapshot()
        self._gate = BrineDriftGateService(
            calibration_version=snap.calibration_version, fence_epoch=snap.fence_epoch
        )
        self._stepper = RotorGradientStepper(
            initial_weights=snap.weights,
            generation=snap.generation,
            fence_epoch=snap.fence_epoch,
            config=step_config,
        )
        self._rebuild_reducer_from_ledger()

    def close(self) -> None:
        """Close the backing SQLite WAL checkpoint ledger."""
        self._ledger.close()

    def _rebuild_reducer_from_ledger(self) -> None:
        self._reducer.reset()
        payloads = self._ledger.list_active_sample_payloads()
        if payloads:
            self._reducer.ingest_samples([parse_wellhead_sample(item) for item in payloads])

    def _resync_if_ledger_moved(self) -> None:
        """Align in-memory accumulators with the durable ledger before a write.

        Two pipelines may share one SQLite ledger (e.g. concurrent HTTP workers).
        If another writer committed, rolled back, or retracted since this
        instance last synced, the local gate/stepper/reducer are stale; resync
        them from the ledger so a subsequent commit fences against the real
        generation instead of polluting local state.
        """
        snap = self._ledger.current_snapshot()
        if (
            snap.generation == self._stepper.generation
            and snap.fence_epoch == self._stepper.fence_epoch
            and snap.calibration_version == self._gate.calibration_version
        ):
            return
        # A fence-epoch bump means another writer rolled back or retracted;
        # those operations invalidate the drift baseline, so do not carry the
        # local (pre-rollback) baseline forward.  A plain generation advance by
        # another writer leaves the local baseline as the best available proxy.
        baseline = (
            self._gate.baseline_silica_ema
            if snap.fence_epoch == self._gate.fence_epoch
            else 0.15
        )
        self._gate.reset_fence(
            calibration_version=snap.calibration_version,
            fence_epoch=snap.fence_epoch,
            baseline_silica_ema=baseline,
        )
        self._stepper.reset_from_snapshot(snap)
        self._rebuild_reducer_from_ledger()

    def current_state(self) -> dict[str, Any]:
        """Return synchronized state across ledger, drift gate, reducer, and stepper."""
        snap = self._ledger.current_snapshot()
        return {
            "generation": snap.generation,
            "fence_epoch": snap.fence_epoch,
            "calibration_version": snap.calibration_version,
            "status": snap.status,
            "weights": list(snap.weights),
            "active_sample_count": snap.active_sample_count,
            "state_digest": snap.state_digest,
            "gate_fence_epoch": self._gate.fence_epoch,
            "stepper_fence_epoch": self._stepper.fence_epoch,
            "stepper_staged_count": self._stepper.staged_count,
            "baseline_silica_ema": round(self._gate.baseline_silica_ema, 8),
            "retracted_keys": sorted(self._ledger.list_retracted_keys()),
            "reduction": self._reducer.reduce_current().to_dict(),
        }

    @staticmethod
    def _replay_payload(receipt: Any) -> dict[str, Any]:
        """Return the stored original response, marking it as an idempotent replay.

        Re-deriving the response would use the *current* weights and drift
        baseline, which have moved on since the original commit, so replay
        numbers would drift from the original.  Serving the persisted response
        keeps replay reproducible under the same committed generation.
        """
        stored = getattr(receipt, "stored_result", None)
        if stored:
            payload = json.loads(json.dumps(stored))
            payload.setdefault("receipt", {})
            payload["receipt"].update(
                {
                    "batch_key": receipt.batch_key,
                    "generation": receipt.generation,
                    "fence_epoch": receipt.fence_epoch,
                    "payload_digest": receipt.payload_digest,
                    "idempotent_replay": True,
                    "active_sample_count": receipt.active_sample_count,
                    "state_digest": receipt.state_digest,
                }
            )
            return payload
        return {
            "receipt": {
                "batch_key": receipt.batch_key,
                "generation": receipt.generation,
                "fence_epoch": receipt.fence_epoch,
                "payload_digest": receipt.payload_digest,
                "idempotent_replay": True,
                "active_sample_count": receipt.active_sample_count,
                "state_digest": receipt.state_digest,
            }
        }

    def commit_wellhead_lot(
        self,
        *,
        batch_key: str,
        lot_id: str,
        window_cutoff_ms: int,
        samples: Sequence[WellheadSample | dict[str, Any]],
        calibration_version: int = 1,
        expected_generation: int | None = None,
        expected_fence_epoch: int | None = None,
        micro_batch_size: int = 2,
    ) -> dict[str, Any]:
        """Slice, normalize, reduce, drift-gate, update weights, and commit atomically."""
        self._resync_if_ledger_moved()
        snap = self._ledger.current_snapshot()
        exp_gen = snap.generation if expected_generation is None else expected_generation
        exp_epoch = snap.fence_epoch if expected_fence_epoch is None else expected_fence_epoch
        step_size = max(1, micro_batch_size)

        sliced = self._slicer.slice_lot(samples, lot_id=lot_id, window_cutoff_ms=window_cutoff_ms)
        batch_red = ScrewShardReducer()
        for chunk in self._slicer.partition_micro_batches(sliced, step_size):
            batch_red.ingest_samples(chunk)
        reduction = batch_red.reduce_current()
        moments = self._norm.fit_moments(sliced.active_samples)
        vectors = self._norm.transform_samples(sliced.active_samples, moments)
        sample_keys = [canonical_sample_key(s) for s in sliced.active_samples]
        payload_list = [s.to_dict() for s in sliced.active_samples]

        if exp_gen != snap.generation or exp_epoch != snap.fence_epoch:
            # Replay/stale path: the ledger is authoritative.  A matching
            # batch_key returns the stored result; anything else is rejected
            # as a stale generation without mutating downstream state.
            receipt = self._ledger.commit_batch(
                batch_key=batch_key, expected_generation=exp_gen, expected_fence_epoch=exp_epoch,
                calibration_version=calibration_version, payload_digest=sliced.slice_digest,
                sample_keys=sample_keys, samples_payload=payload_list,
                new_weights=snap.weights, active_sample_count=len(sliced.active_samples),
            )
            return self._replay_payload(receipt)

        # Preview the drift gate without mutating accepted state: a ledger
        # rejection (stale generation, idempotency conflict) must not poison the
        # calibration version or the shared baseline for later normal batches.
        gate_dec = self._gate.evaluate_shards(
            reduction, moments, calibration_version=calibration_version,
            fence_epoch=exp_epoch, update_baseline=False,
        )
        shadow = RotorGradientStepper(
            initial_weights=self._stepper.weights,
            generation=self._stepper.generation,
            fence_epoch=self._stepper.fence_epoch,
        )
        for idx in range(0, len(vectors), step_size):
            shadow.accumulate_micro_batch(
                vectors[idx : idx + step_size], gate_dec, generation=exp_gen, fence_epoch=exp_epoch
            )
        outcome = shadow.flush_step(generation=exp_gen, fence_epoch=exp_epoch)

        def _build_result(receipt: Any) -> dict[str, Any]:
            return {
                "receipt": {
                    "batch_key": receipt.batch_key,
                    "generation": receipt.generation,
                    "fence_epoch": receipt.fence_epoch,
                    "payload_digest": receipt.payload_digest,
                    "idempotent_replay": receipt.idempotent_replay,
                    "active_sample_count": receipt.active_sample_count,
                    "state_digest": receipt.state_digest,
                },
                "slice_audit": {
                    "total_received": sliced.audit.total_received,
                    "active_count": sliced.audit.active_count,
                    "masked_count": sliced.audit.masked_count,
                    "future_rejected_count": sliced.audit.future_rejected_count,
                },
                "reduction": reduction.to_dict(),
                "drift_gate": gate_dec.to_dict(),
                "gradient_step": outcome.to_dict(),
            }

        receipt = self._ledger.commit_batch(
            batch_key=batch_key, expected_generation=exp_gen, expected_fence_epoch=exp_epoch,
            calibration_version=calibration_version, payload_digest=sliced.slice_digest,
            sample_keys=sample_keys, samples_payload=payload_list,
            new_weights=outcome.updated_weights, active_sample_count=len(sliced.active_samples),
            metadata={"lot_id": lot_id, "quarantined_wells": list(gate_dec.quarantined_well_ids)},
            result_builder=_build_result,
        )
        if receipt.idempotent_replay:
            # A concurrent writer committed this batch_key first; return its
            # persisted result so the response matches the durable record.
            return self._replay_payload(receipt)

        # Durable state may now advance: accept the calibration version and
        # fold this batch into the shared/per-cluster silica baselines.  If a
        # concurrent writer moved the fence between our commit and this call,
        # skip the local fold; the ledger is authoritative and the next write
        # resyncs from it, so we never raise after a successful commit.
        try:
            self._gate.evaluate_shards(
                reduction, moments, calibration_version=calibration_version,
                fence_epoch=exp_epoch, update_baseline=True,
            )
        except StaleCalibrationError:
            self._resync_if_ledger_moved()
        self._reducer.ingest_samples(sliced.active_samples)
        self._stepper.reset_from_snapshot(self._ledger.current_snapshot())
        return _build_result(receipt)

    def rollback_generation(
        self, target_generation: int, reason: str = "operator_rollback"
    ) -> dict[str, Any]:
        """Roll back ledger and isolate all downstream accumulators and drift gates."""
        rb = self._ledger.rollback_to_generation(target_generation, reason=reason)
        snap = self._ledger.current_snapshot()
        self._gate.reset_fence(calibration_version=snap.calibration_version, fence_epoch=snap.fence_epoch)
        self._stepper.reset_from_snapshot(snap)
        self._rebuild_reducer_from_ledger()
        return {
            "rollback": {
                "restored_from_generation": rb.restored_from_generation,
                "new_generation": rb.new_generation,
                "new_fence_epoch": rb.new_fence_epoch,
                "superseded_commits": rb.superseded_commits,
                "reason": rb.reason,
            },
            "state": self.current_state(),
        }

    def retract_wellhead(
        self, target_key: str, reason: str = "late_wellhead_retraction"
    ) -> dict[str, Any]:
        """Retract a late/faulty wellhead or sample key and deterministically recompute."""
        snap = self._ledger.current_snapshot()
        filtered = [
            parse_wellhead_sample(item)
            for item in self._ledger.list_active_sample_payloads()
            if item["well_id"] != target_key
            and f"{item['well_id']}:{item['timestamp_ms']}:{item['sample_seq']}" != target_key
        ]
        reduction = ScrewShardReducer().reduce_samples(filtered)
        moments = self._norm.fit_moments(filtered)
        vectors = self._norm.transform_samples(filtered, moments)

        next_epoch = snap.fence_epoch + 1
        fresh_gate = BrineDriftGateService(
            calibration_version=snap.calibration_version, fence_epoch=next_epoch
        )
        decision = fresh_gate.evaluate_shards(
            reduction, moments, calibration_version=snap.calibration_version, fence_epoch=next_epoch
        )
        fresh_stepper = RotorGradientStepper(
            initial_weights=self._initial_weights, generation=0, fence_epoch=next_epoch
        )
        fresh_stepper.accumulate_micro_batch(vectors, decision, generation=0, fence_epoch=next_epoch)
        recomputed = fresh_stepper.flush_step(generation=0, fence_epoch=next_epoch)

        record = self._ledger.record_retraction(
            target_key=target_key,
            reason=reason,
            recomputed_weights=recomputed.updated_weights,
            recomputed_sample_count=len(filtered),
            calibration_version=snap.calibration_version,
        )
        new_snap = self._ledger.current_snapshot()
        self._gate.reset_fence(
            calibration_version=new_snap.calibration_version,
            fence_epoch=new_snap.fence_epoch,
            baseline_silica_ema=fresh_gate.baseline_silica_ema,
            cluster_baselines=fresh_gate.cluster_baselines,
        )
        self._stepper.reset_from_snapshot(new_snap)
        self._rebuild_reducer_from_ledger()
        return {
            "retraction": {
                "retraction_id": record.retraction_id,
                "target_key": record.target_key,
                "reason": record.reason,
                "applied_generation": record.applied_generation,
                "fence_epoch": record.fence_epoch,
            },
            "state": self.current_state(),
        }

    def run_fault_replay(
        self, samples: Sequence[WellheadSample], *, window_cutoff_ms: int
    ) -> FaultReplayReport:
        """Delegate full parity, fault fencing, and linear memory replay to ThermalParityProbe."""
        return ThermalParityProbe(initial_weights=self._initial_weights).run_fault_replay(
            samples, window_cutoff_ms=window_cutoff_ms
        )
