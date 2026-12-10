"""Parity, rollback-isolation, and linear-memory verification service."""

from __future__ import annotations

import gc
import random
import tracemalloc
from typing import Sequence

from geothermal_expander.brine_drift_gate import BrineDriftGateService, StaleCalibrationError
from geothermal_expander.enthalpy_norm import EnthalpyNormService
from geothermal_expander.orc_ckpt_ledger import OrcCheckpointLedger, StaleGenerationError
from geothermal_expander.rotor_grad_step import FencedStepError, RotorGradientStepper
from geothermal_expander.screw_shard_sum import ScrewShardReducer
from geothermal_expander.thermal_parity.contracts import (
    FaultReplayReport,
    LinearMemoryProbeReport,
    ModeParitySnapshot,
    ParityProbeReport,
)
from geothermal_expander.wellhead_slices import WellheadSample, WellheadSliceService


class ThermalParityProbe:
    """Verifies execution-mode parity, rollback fencing, and linear memory scaling."""

    def __init__(
        self,
        *,
        initial_weights: Sequence[float] = (0.45, 0.35, 0.15, 0.05),
        tolerance: float = 1e-12,
    ) -> None:
        self._initial_weights = tuple(float(w) for w in initial_weights)
        self._tolerance = tolerance

    def _run_mode(
        self,
        mode: str,
        raw_samples: Sequence[WellheadSample],
        *,
        window_cutoff_ms: int,
        micro_batch_size: int | None = None,
        shard_by_well: bool = False,
    ) -> ModeParitySnapshot:
        slicer = WellheadSliceService()
        norm = EnthalpyNormService()
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        stepper = RotorGradientStepper(
            initial_weights=self._initial_weights, generation=0, fence_epoch=1
        )
        sliced = slicer.slice_lot(raw_samples, lot_id=f"probe-{mode}", window_cutoff_ms=window_cutoff_ms)

        if shard_by_well:
            merged_reducer = ScrewShardReducer()
            merged_moments = None
            for shard_samples in slicer.partition_by_wellhead(sliced).values():
                local_red = ScrewShardReducer()
                local_red.ingest_samples(shard_samples)
                merged_reducer.merge_from(local_red)
                local_m = norm.fit_moments(shard_samples)
                merged_moments = local_m if merged_moments is None else norm.merge_moments(merged_moments, local_m)
            reduction = merged_reducer.reduce_current()
            moments = merged_moments if merged_moments is not None else norm.fit_moments(())
        else:
            reducer = ScrewShardReducer()
            chunks = (
                slicer.partition_micro_batches(sliced, micro_batch_size)
                if micro_batch_size is not None
                else (sliced.active_samples,)
            )
            for chunk in chunks:
                reducer.ingest_samples(chunk)
            reduction = reducer.reduce_current()
            moments = norm.fit_moments(sliced.active_samples)

        decision = gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=1)
        vectors = norm.transform_samples(sliced.active_samples, moments)
        if micro_batch_size is not None:
            for idx in range(0, len(vectors), micro_batch_size):
                stepper.accumulate_micro_batch(
                    vectors[idx : idx + micro_batch_size], decision, generation=0, fence_epoch=1
                )
        elif shard_by_well:
            by_well: dict[str, list] = {}
            for vec in vectors:
                by_well.setdefault(vec.well_id, []).append(vec)
            for well_id in sorted(by_well.keys(), reverse=True):
                stepper.accumulate_micro_batch(by_well[well_id], decision, generation=0, fence_epoch=1)
        else:
            stepper.accumulate_micro_batch(vectors, decision, generation=0, fence_epoch=1)

        outcome = stepper.flush_step(generation=0, fence_epoch=1)
        return ModeParitySnapshot(
            mode=mode,
            active_count=reduction.sample_count,
            reduction_digest=reduction.reduction_digest,
            total_isentropic_kw=str(reduction.total_isentropic_kw),
            mean_enthalpy_kj=str(reduction.mean_enthalpy_kj),
            updated_weights=outcome.updated_weights,
            mean_squared_error=outcome.mean_squared_error,
        )

    def run_parity_matrix(
        self,
        samples: Sequence[WellheadSample],
        *,
        window_cutoff_ms: int,
        seed: int = 2026,
    ) -> ParityProbeReport:
        """Compare 6 execution patterns and assert exact invariance against full_batch."""
        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)
        padded_and_future = list(samples) + [
            WellheadSample(
                "WH-PAD-SYN", window_cutoff_ms - 1000, 9901, 888888.0, -999.0, 0.0,
                0.0, 0.0, 77777.0, 999.0, 8.5, False, "dry_well",
            ),
            WellheadSample(
                "WH-FUTURE-SYN", window_cutoff_ms + 60_000, 9902, 920.0, 510.0, 25.0,
                0.98, 3200.0, 490.0, 10.0, 0.10, True, "normal",
            ),
        ]
        snapshots = (
            self._run_mode("full_batch", samples, window_cutoff_ms=window_cutoff_ms),
            self._run_mode("single_item", samples, window_cutoff_ms=window_cutoff_ms, micro_batch_size=1),
            self._run_mode("micro_batch_2", samples, window_cutoff_ms=window_cutoff_ms, micro_batch_size=2),
            self._run_mode("shuffled", shuffled, window_cutoff_ms=window_cutoff_ms),
            self._run_mode("multi_shard", samples, window_cutoff_ms=window_cutoff_ms, shard_by_well=True),
            self._run_mode("padded_and_future", padded_and_future, window_cutoff_ms=window_cutoff_ms),
        )
        base = snapshots[0]
        max_w_drift, max_mse_drift, matched = 0.0, 0.0, True
        for snap in snapshots[1:]:
            if snap.reduction_digest != base.reduction_digest or snap.active_count != base.active_count:
                matched = False
            for bw, sw in zip(base.updated_weights, snap.updated_weights):
                max_w_drift = max(max_w_drift, abs(bw - sw))
            max_mse_drift = max(max_mse_drift, abs(base.mean_squared_error - snap.mean_squared_error))
        if max_w_drift > self._tolerance or max_mse_drift > self._tolerance:
            matched = False
        return ParityProbeReport(base.mode, matched, max_w_drift, max_mse_drift, snapshots)

    def _synthesize_stream(self, count: int, cutoff_ms: int) -> list[WellheadSample]:
        return [
            WellheadSample(
                well_id=f"WH-SYN-{idx % 6:02d}",
                timestamp_ms=cutoff_ms - (count - idx) * 100,
                sample_seq=idx + 1,
                brine_enthalpy_kj=740.0 + (idx % 17) * 0.45,
                pressure_drop_kpa=415.0 + (idx % 13) * 0.6,
                mass_flow_kgs=18.0 + (idx % 7) * 0.25,
                saturation_ratio=0.90 + (idx % 5) * 0.01,
                rotor_rpm=2980.0 + (idx % 9) * 5.0,
                isentropic_target_kw=310.0 + (idx % 11) * 1.8,
                confidence_score=3.5 + (idx % 6) * 0.4,
                silica_index=0.14 + (idx % 4) * 0.03,
            )
            for idx in range(count)
        ]

    def _measure_peak_bytes(self, count: int) -> int:
        cutoff = 1733800000000
        gc.collect()
        tracemalloc.start()
        try:
            stream = self._synthesize_stream(count, cutoff)
            self._run_mode("mem", stream, window_cutoff_ms=cutoff, micro_batch_size=16)
            _, peak = tracemalloc.get_traced_memory()
            return int(peak)
        finally:
            tracemalloc.stop()

    def probe_linear_memory(
        self, *, small_n: int = 60, large_n: int = 240, max_scaling_ratio: float = 2.5
    ) -> LinearMemoryProbeReport:
        """Measure tracemalloc peak memory per sample across two batch sizes."""
        if small_n <= 0 or large_n <= small_n:
            raise ValueError("require 0 < small_n < large_n")
        small_peak = self._measure_peak_bytes(small_n)
        large_peak = self._measure_peak_bytes(large_n)
        per_small, per_large = small_peak / small_n, large_peak / large_n
        ratio = per_large / max(per_small, 1.0)
        return LinearMemoryProbeReport(
            small_n=small_n,
            large_n=large_n,
            small_peak_kb=small_peak / 1024.0,
            large_peak_kb=large_peak / 1024.0,
            bytes_per_item_small=per_small,
            bytes_per_item_large=per_large,
            scaling_ratio=ratio,
            is_linear_bounded=ratio <= max_scaling_ratio,
        )

    def run_fault_replay(
        self, samples: Sequence[WellheadSample], *, window_cutoff_ms: int
    ) -> FaultReplayReport:
        """Execute parity matrix, stale-fence fault injection, rollback, and retraction checks."""
        parity = self.run_parity_matrix(samples, window_cutoff_ms=window_cutoff_ms)
        ledger = OrcCheckpointLedger(":memory:", initial_weights=self._initial_weights)
        slicer = WellheadSliceService()
        norm = EnthalpyNormService()
        reducer = ScrewShardReducer()
        gate = BrineDriftGateService(calibration_version=1, fence_epoch=1)
        stepper = RotorGradientStepper(initial_weights=self._initial_weights, generation=0, fence_epoch=1)

        sliced = slicer.slice_lot(samples, lot_id="fault-lot", window_cutoff_ms=window_cutoff_ms)
        reducer.ingest_samples(sliced.active_samples)
        reduction = reducer.reduce_current()
        moments = norm.fit_moments(sliced.active_samples)
        decision = gate.evaluate_shards(reduction, moments, calibration_version=2, fence_epoch=1)
        vectors = norm.transform_samples(sliced.active_samples, moments)
        stepper.accumulate_micro_batch(vectors, decision, generation=0, fence_epoch=1)
        outcome = stepper.flush_step(generation=0, fence_epoch=1)
        ledger.commit_batch(
            batch_key="fault-batch-1", expected_generation=0, expected_fence_epoch=1,
            calibration_version=2, payload_digest=sliced.slice_digest,
            sample_keys=[v.sample_key for v in vectors],
            samples_payload=[s.to_dict() for s in sliced.active_samples],
            new_weights=outcome.updated_weights, active_sample_count=len(vectors),
        )

        stale_gen_rejected = False
        try:
            ledger.commit_batch(
                batch_key="fault-batch-stale", expected_generation=0, expected_fence_epoch=1,
                calibration_version=2, payload_digest="stale", sample_keys=[], samples_payload=[],
                new_weights=outcome.updated_weights, active_sample_count=0,
            )
        except StaleGenerationError:
            stale_gen_rejected = True

        stale_cal_rejected = False
        try:
            gate.evaluate_shards(reduction, moments, calibration_version=1, fence_epoch=1)
        except StaleCalibrationError:
            stale_cal_rejected = True

        stepper.accumulate_micro_batch(vectors[:1], decision, generation=1, fence_epoch=1)
        rb = ledger.rollback_to_generation(0, reason="fault_replay_rollback")
        restored = ledger.current_snapshot()
        gate.reset_fence(calibration_version=restored.calibration_version, fence_epoch=restored.fence_epoch)
        stepper.reset_from_snapshot(restored)

        stale_acc_isolated = False
        if stepper.staged_count == 0 and stepper.fence_epoch == rb.new_fence_epoch:
            try:
                stepper.flush_step(generation=1, fence_epoch=1)
            except FencedStepError:
                stale_acc_isolated = True

        retraction_match = True
        if len(sliced.active_samples) >= 2:
            drop_well = sliced.active_samples[0].well_id
            ret_red = ScrewShardReducer()
            ret_red.ingest_samples(sliced.active_samples)
            ret_red.retract_keys([drop_well])
            after = ret_red.reduce_current()
            clean = ScrewShardReducer().reduce_samples(
                [s for s in sliced.active_samples if s.well_id != drop_well]
            )
            retraction_match = (
                after.reduction_digest == clean.reduction_digest
                and after.total_isentropic_kw == clean.total_isentropic_kw
            )

        ledger.close()
        memory_probe = self.probe_linear_memory(small_n=60, large_n=240)
        return FaultReplayReport(
            parity=parity,
            stale_generation_rejected=stale_gen_rejected,
            stale_calibration_rejected=stale_cal_rejected,
            stale_accumulator_isolated=stale_acc_isolated,
            retraction_exact_match=retraction_match,
            memory_probe=memory_probe,
        )
