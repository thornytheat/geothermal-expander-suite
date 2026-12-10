"""Silica-scaling drift attenuation, extreme-value confidence normalization, and fencing."""

from __future__ import annotations

import math
from typing import Sequence

from geothermal_expander.brine_drift_gate.contracts import (
    BaselineArbitration,
    DriftGateDecision,
    ShardGateWeight,
    StaleCalibrationError,
)
from geothermal_expander.enthalpy_norm.contracts import EnthalpyMoments
from geothermal_expander.screw_shard_sum.contracts import ShardReductionResult


def wellhead_cluster_key(well_id: str) -> str:
    """Derive the reinjection cluster key from a wellhead identifier.

    Wells sharing a prefix (``WH-N01``/``WH-N02`` -> ``WH-N``) are treated as
    one reinjection cluster so their baselines can be shared, while wells in a
    different cluster (``WH-FOUL-1`` -> ``WH-FOUL-``) stay independently tracked.
    """
    key = well_id.strip()
    for idx in range(len(key) - 1, -1, -1):
        if not (key[idx].isdigit() or key[idx] in "-_ "):
            return key[: idx + 1]
    return key or "_"


def stable_confidence_weights(
    scores: Sequence[float],
    *,
    temperature: float = 1.0,
) -> tuple[tuple[float, ...], float]:
    """Compute overflow- and underflow-safe normalized weights via max-shifted log scaling."""
    if not scores:
        return (), 0.0
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite positive float")

    scaled = [float(score) / temperature for score in scores]
    if any(not math.isfinite(val) for val in scaled):
        raise ValueError("confidence scores must be finite")

    peak = max(scaled)
    shifted_exp = [math.exp(val - peak) for val in scaled]
    denom = math.fsum(shifted_exp)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores), peak

    log_norm = peak + math.log(denom)
    weights = tuple(math.exp(val - log_norm) for val in scaled)
    weight_sum = math.fsum(weights)
    if weight_sum <= 0.0:
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores), log_norm
    normalized = tuple(w / weight_sum for w in weights)
    return normalized, log_norm


class BrineDriftGateService:
    """Attenuates silica-scaling outlier shards and enforces calibration version fences."""

    def __init__(
        self,
        *,
        calibration_version: int = 1,
        fence_epoch: int = 1,
        silica_warn_threshold: float = 0.45,
        silica_quarantine_threshold: float = 1.20,
        enthalpy_z_quarantine: float = 4.5,
        confidence_temperature: float = 1.0,
        ema_alpha: float = 0.25,
        cluster_contention_ratio: float = 1.6,
    ) -> None:
        if silica_quarantine_threshold <= silica_warn_threshold:
            raise ValueError("silica_quarantine_threshold must exceed silica_warn_threshold")
        if cluster_contention_ratio <= 1.0:
            raise ValueError("cluster_contention_ratio must exceed 1.0")
        self._calibration_version = calibration_version
        self._fence_epoch = fence_epoch
        self._silica_warn = silica_warn_threshold
        self._silica_quarantine = silica_quarantine_threshold
        self._enthalpy_z_quarantine = enthalpy_z_quarantine
        self._temperature = confidence_temperature
        self._ema_alpha = ema_alpha
        self._cluster_contention_ratio = cluster_contention_ratio
        self._baseline_silica_ema = 0.15
        self._cluster_baselines: dict[str, tuple[float, int]] = {}
        self._history_count = 0

    @property
    def calibration_version(self) -> int:
        """Current accepted calibration version."""
        return self._calibration_version

    @property
    def fence_epoch(self) -> int:
        """Current ledger fence epoch synchronized with this gate."""
        return self._fence_epoch

    @property
    def baseline_silica_ema(self) -> float:
        """Current cross-batch baseline silica scaling index."""
        return self._baseline_silica_ema

    @property
    def cluster_baselines(self) -> dict[str, float]:
        """Per-cluster silica baselines retained for baseline arbitration."""
        return {key: value for key, (value, _) in self._cluster_baselines.items()}

    def reset_fence(
        self,
        *,
        calibration_version: int,
        fence_epoch: int,
        baseline_silica_ema: float = 0.15,
        cluster_baselines: dict[str, float] | None = None,
    ) -> None:
        """Reset cross-batch drift state after a ledger rollback or retraction."""
        self._calibration_version = calibration_version
        self._fence_epoch = fence_epoch
        self._baseline_silica_ema = baseline_silica_ema
        self._cluster_baselines = {
            cluster: (float(value), 1)
            for cluster, value in (cluster_baselines or {}).items()
        }
        self._history_count = 0

    def _check_fence(
        self,
        calibration_version: int,
        fence_epoch: int,
        *,
        advance: bool,
    ) -> None:
        if fence_epoch != self._fence_epoch:
            raise StaleCalibrationError(
                f"fence epoch mismatch: got {fence_epoch}, active {self._fence_epoch}"
            )
        if calibration_version < self._calibration_version:
            raise StaleCalibrationError(
                f"stale calibration version {calibration_version} < active {self._calibration_version}"
            )
        # Mutating the accepted calibration version is only allowed once the
        # enclosing batch is durably committed.  A rejected trial submission
        # (stale generation, conflicting payload, ...) must not poison the gate
        # for subsequent normal submissions, so validation runs purely.
        if advance and calibration_version > self._calibration_version:
            self._calibration_version = calibration_version

    def _arbitrate_clusters(
        self,
        shards: Sequence,
    ) -> tuple[dict[str, float], BaselineArbitration | None]:
        """Detect clusters whose baseline would drag the shared clean-zone baseline.

        Sharing one baseline stabilises sparse clusters, but a heavily fouled
        cluster must not raise it: doing so would under-attenuate that cluster
        and let it dominate the clean zone.  Clusters whose observed silica is
        clearly above the cleanest cluster are therefore excluded from the
        shared baseline update and evaluated against the shared clean baseline.
        The arbitration is returned with an explicit, auditable explanation.
        """
        cluster_means: dict[str, list[float]] = {}
        for shard in shards:
            if shard.mean_silica_index >= self._silica_quarantine:
                continue
            cluster_means.setdefault(wellhead_cluster_key(shard.well_id), []).append(
                shard.mean_silica_index
            )
        if not cluster_means:
            return {}, None
        observed = {
            cluster: math.fsum(values) / len(values)
            for cluster, values in cluster_means.items()
        }
        clean_reference = min(observed.values())
        threshold = max(self._silica_warn, clean_reference * self._cluster_contention_ratio)
        contended = tuple(
            sorted(cluster for cluster, value in observed.items() if value > threshold)
        )
        if not contended:
            return observed, None
        arbitration = BaselineArbitration(
            mode="cluster_isolated",
            field_baseline=self._baseline_silica_ema,
            cluster_baselines=observed,
            contended_clusters=contended,
            explanation=(
                "system arbitration: shared silica baseline retained for "
                f"clusters {sorted(set(observed) - set(contended))} at clean "
                f"reference {clean_reference:.4f}; fouled cluster(s) "
                f"{list(contended)} observed above {threshold:.4f} are isolated "
                "from the shared baseline so the clean zone is not dragged"
            ),
        )
        return observed, arbitration

    def _evaluate_shard_attenuation(
        self,
        *,
        silica_index: float,
        shard_mean_enthalpy: float,
        moments: EnthalpyMoments,
        baseline_silica: float,
    ) -> tuple[float, bool, str]:
        if silica_index >= self._silica_quarantine:
            return 0.0, True, "silica_scaling_quarantine"

        if not moments.enthalpy.empty_bucket and not moments.enthalpy.zero_variance_guarded:
            z_dev = abs(shard_mean_enthalpy - moments.enthalpy.mean) / moments.enthalpy.std
            if z_dev >= self._enthalpy_z_quarantine:
                return 0.0, True, "enthalpy_outlier_quarantine"

        excess = max(0.0, silica_index - self._silica_warn)
        drift_delta = max(0.0, silica_index - baseline_silica)
        damping = math.exp(-(2.5 * excess + 0.8 * drift_delta))
        return min(max(damping, 0.05), 1.0), False, "ok"

    def evaluate_shards(
        self,
        reduction: ShardReductionResult,
        moments: EnthalpyMoments,
        *,
        calibration_version: int,
        fence_epoch: int,
        update_baseline: bool = True,
    ) -> DriftGateDecision:
        """Assign drift-attenuated, overflow-safe weights to each wellhead shard.

        With ``update_baseline=False`` this is a pure preview: neither the
        accepted calibration version nor the cross-batch baselines advance.
        Durable state only moves on the post-commit call, so a rejected trial
        submission cannot poison subsequent normal batches.
        """
        self._check_fence(calibration_version, fence_epoch, advance=update_baseline)
        shards = reduction.shard_summaries
        if not shards:
            return DriftGateDecision(
                calibration_version=self._calibration_version,
                fence_epoch=self._fence_epoch,
                active_shard_count=0,
                quarantined_well_ids=(),
                shard_weights=(),
                confidence_log_norm=0.0,
                baseline_silica_ema=self._baseline_silica_ema,
                arbitration=None,
            )

        raw_scores = [shard.mean_confidence_score for shard in shards]
        norm_probs, log_norm = stable_confidence_weights(
            raw_scores, temperature=self._temperature
        )

        observed, arbitration = self._arbitrate_clusters(shards)
        # Dampen every shard against the shared cross-batch baseline.  Because
        # fouled (contended) clusters no longer feed that baseline, it stays
        # anchored to the clean zone: clean wells are not dragged up, while
        # fouled wells see a large drift gap and are damped hard.  Sparse clean
        # clusters still benefit from the shared, smoothed value.
        baseline_for_attenuation = self._baseline_silica_ema

        provisional: list[tuple[str, float, float, float, float, bool, str]] = []
        for shard, conf_prob in zip(shards, norm_probs):
            attenuation, quarantined, reason = self._evaluate_shard_attenuation(
                silica_index=shard.mean_silica_index,
                shard_mean_enthalpy=float(shard.mean_enthalpy_kj),
                moments=moments,
                baseline_silica=baseline_for_attenuation,
            )
            provisional.append(
                (
                    shard.well_id,
                    shard.mean_confidence_score,
                    conf_prob,
                    shard.mean_silica_index,
                    attenuation,
                    quarantined,
                    reason,
                )
            )

        raw_effective = [item[2] * item[4] for item in provisional]
        eff_sum = math.fsum(raw_effective)

        shard_weights: list[ShardGateWeight] = []
        quarantined_ids: list[str] = []
        for item, eff in zip(provisional, raw_effective):
            well_id, raw_c, norm_c, silica_idx, atten, is_q, reason = item
            if is_q:
                quarantined_ids.append(well_id)
                final_w = 0.0
            elif eff_sum > 0.0:
                final_w = eff / eff_sum
            else:
                final_w = 0.0
            shard_weights.append(
                ShardGateWeight(
                    well_id=well_id,
                    raw_confidence=raw_c,
                    normalized_confidence=norm_c,
                    silica_index=silica_idx,
                    attenuation_factor=atten,
                    effective_weight=final_w,
                    quarantined=is_q,
                    quarantine_reason=reason,
                )
            )

        if update_baseline:
            self._calibration_version = calibration_version
            contended = (
                set(arbitration.contended_clusters) if arbitration is not None else set()
            )
            self._apply_baseline_update(observed, contended)

        return DriftGateDecision(
            calibration_version=self._calibration_version,
            fence_epoch=self._fence_epoch,
            active_shard_count=len(shards) - len(quarantined_ids),
            quarantined_well_ids=tuple(sorted(quarantined_ids)),
            shard_weights=tuple(shard_weights),
            confidence_log_norm=log_norm,
            baseline_silica_ema=self._baseline_silica_ema,
            arbitration=arbitration,
        )

    def _apply_baseline_update(
        self,
        observed: dict[str, float],
        contended: set[str],
    ) -> None:
        """Advance field and per-cluster baselines after a durable commit."""
        # Retain per-cluster baselines for auditability regardless of contention.
        for cluster, value in observed.items():
            prior = self._cluster_baselines.get(cluster)
            if prior is None:
                self._cluster_baselines[cluster] = (value, 1)
            else:
                prev_value, count = prior
                self._cluster_baselines[cluster] = (
                    (1.0 - self._ema_alpha) * prev_value + self._ema_alpha * value,
                    count + 1,
                )

        # Only clean (non-contended) clusters feed the shared baseline so a
        # fouled cluster cannot drag it up and under-attenuate itself.
        clean_values = [
            value for cluster, value in observed.items() if cluster not in contended
        ]
        if not clean_values:
            clean_values = list(observed.values())
        if not clean_values:
            return
        batch_silica = math.fsum(clean_values) / len(clean_values)
        if self._history_count == 0:
            self._baseline_silica_ema = batch_silica
        else:
            self._baseline_silica_ema = (
                (1.0 - self._ema_alpha) * self._baseline_silica_ema
                + self._ema_alpha * batch_silica
            )
        self._history_count += 1
