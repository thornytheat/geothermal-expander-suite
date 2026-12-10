"""Generation-fenced micro-batch gradient accumulator for isentropic rotor weights."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Sequence

from geothermal_expander.brine_drift_gate.contracts import DriftGateDecision
from geothermal_expander.enthalpy_norm.contracts import NormalizedSampleVector
from geothermal_expander.orc_ckpt_ledger.contracts import GenerationSnapshot
from geothermal_expander.rotor_grad_step.contracts import (
    FencedStepError,
    GradientStepConfig,
    GradientStepOutcome,
    StagedMicroBatchSummary,
)

_PREC = 28


def _pairwise_sum(values: Sequence[Decimal]) -> Decimal:
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = _PREC
        ctx.rounding = ROUND_HALF_EVEN
        level = list(values)
        while len(level) > 1:
            nxt: list[Decimal] = []
            idx = 0
            n = len(level)
            while idx < n:
                if idx + 1 < n:
                    nxt.append(level[idx] + level[idx + 1])
                else:
                    nxt.append(level[idx])
                idx += 2
            level = nxt
        return level[0]


class RotorGradientStepper:
    """Micro-batch gradient accumulator with L2 clipping, decay, and version fencing."""

    def __init__(
        self,
        *,
        initial_weights: Sequence[float] = (0.45, 0.35, 0.15, 0.05),
        generation: int = 0,
        fence_epoch: int = 1,
        config: GradientStepConfig | None = None,
    ) -> None:
        self._config = config or GradientStepConfig()
        if len(initial_weights) != self._config.feature_dim:
            raise ValueError(
                f"initial_weights length must equal feature_dim ({self._config.feature_dim})"
            )
        self._weights: tuple[float, ...] = tuple(float(w) for w in initial_weights)
        self._generation = generation
        self._fence_epoch = fence_epoch
        self._step_index = 0
        # Map canonical sample_key -> (weight_dec, loss_dec, grad_tuple_dec)
        self._staged: dict[str, tuple[Decimal, Decimal, tuple[Decimal, ...]]] = {}

    @property
    def weights(self) -> tuple[float, ...]:
        """Current isentropic efficiency model weights."""
        return self._weights

    @property
    def generation(self) -> int:
        """Current fenced ledger generation synchronized with this accumulator."""
        return self._generation

    @property
    def fence_epoch(self) -> int:
        """Current monotonic fence epoch synchronized with this accumulator."""
        return self._fence_epoch

    @property
    def staged_count(self) -> int:
        """Number of canonical samples currently staged awaiting step flush."""
        return len(self._staged)

    @property
    def step_index(self) -> int:
        """Number of completed optimization steps under the active fence epoch."""
        return self._step_index

    def reset_from_snapshot(self, snapshot: GenerationSnapshot) -> None:
        """Discard any staged gradients and resync state to a durable ledger snapshot."""
        if len(snapshot.weights) != self._config.feature_dim:
            raise ValueError("snapshot weights dimension mismatch")
        self._staged.clear()
        self._weights = tuple(float(w) for w in snapshot.weights)
        self._generation = snapshot.generation
        self._fence_epoch = snapshot.fence_epoch
        self._step_index = 0

    def _verify_fence(self, generation: int, fence_epoch: int) -> None:
        if fence_epoch != self._fence_epoch:
            raise FencedStepError(
                f"stale fence_epoch {fence_epoch} rejected; active epoch is {self._fence_epoch}"
            )
        if generation != self._generation:
            raise FencedStepError(
                f"stale generation {generation} rejected; active generation is {self._generation}"
            )

    def effective_learning_rate(self, step_index: int | None = None) -> float:
        """Compute thermal decay learning rate for the given optimization step index."""
        idx = self._step_index if step_index is None else step_index
        return self._config.base_learning_rate / (
            1.0 + self._config.thermal_decay_rate * max(0, idx)
        )

    def predict_normalized_power(self, features: Sequence[float]) -> float:
        """Predict scaled isentropic power from a 4-element normalized feature vector."""
        return math.fsum(w * x for w, x in zip(self._weights, features))

    def accumulate_micro_batch(
        self,
        vectors: Sequence[NormalizedSampleVector],
        gate_decision: DriftGateDecision,
        *,
        generation: int,
        fence_epoch: int,
    ) -> StagedMicroBatchSummary:
        """Stage per-sample weighted gradients under exact Decimal arithmetic."""
        self._verify_fence(generation, fence_epoch)
        if gate_decision.fence_epoch != self._fence_epoch:
            raise FencedStepError(
                "drift gate decision belongs to a different fence_epoch than accumulator"
            )

        staged_now = 0
        skipped_quarantined = 0
        with localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = ROUND_HALF_EVEN
            w_dec = [Decimal(str(w)) for w in self._weights]
            scale_dec = Decimal(str(self._config.target_scale_kw))

            for vec in vectors:
                shard_w = gate_decision.weight_for_well(vec.well_id)
                if shard_w <= 0.0:
                    skipped_quarantined += 1
                    continue
                x_dec = tuple(Decimal(str(val)) for val in vec.feature_tuple())
                pred = _pairwise_sum([wi * xi for wi, xi in zip(w_dec, x_dec)])
                target = Decimal(str(vec.isentropic_target_kw)) / scale_dec
                err = pred - target
                weight_dec = Decimal(str(shard_w))
                loss_dec = weight_dec * err * err
                grad_dec = tuple(Decimal("2") * weight_dec * err * xi for xi in x_dec)
                self._staged[vec.sample_key] = (weight_dec, loss_dec, grad_dec)
                staged_now += 1

        return StagedMicroBatchSummary(
            staged_samples=staged_now,
            total_staged_samples=len(self._staged),
            skipped_quarantined=skipped_quarantined,
            generation=self._generation,
            fence_epoch=self._fence_epoch,
        )

    def flush_step(
        self,
        *,
        generation: int,
        fence_epoch: int,
        advance_generation: bool = True,
    ) -> GradientStepOutcome:
        """Reduce staged gradients canonically, apply L2 norm clipping, and update weights."""
        self._verify_fence(generation, fence_epoch)
        prev_weights = self._weights
        effective_lr = self.effective_learning_rate()

        if not self._staged:
            return GradientStepOutcome(
                previous_weights=prev_weights,
                updated_weights=prev_weights,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=effective_lr,
                mean_squared_error=0.0,
                applied_samples=0,
                step_index=self._step_index,
                generation=self._generation,
                fence_epoch=self._fence_epoch,
            )

        ordered_keys = sorted(self._staged.keys())
        dim = self._config.feature_dim
        with localcontext() as ctx:
            ctx.prec = _PREC
            ctx.rounding = ROUND_HALF_EVEN
            total_weight = _pairwise_sum([self._staged[k][0] for k in ordered_keys])
            total_loss = _pairwise_sum([self._staged[k][1] for k in ordered_keys])
            mean_grads: list[float] = []
            for d in range(dim):
                coord_sum = _pairwise_sum([self._staged[k][2][d] for k in ordered_keys])
                mean_grads.append(float(coord_sum / total_weight))
            mse = float(total_loss / total_weight)

        raw_norm = math.sqrt(math.fsum(g * g for g in mean_grads))
        max_norm = self._config.max_grad_norm
        was_clipped = raw_norm > max_norm and raw_norm > 0.0
        scale = (max_norm / raw_norm) if was_clipped else 1.0
        clipped_grads = [g * scale for g in mean_grads]
        clipped_norm = math.sqrt(math.fsum(g * g for g in clipped_grads))

        decay = self._config.weight_decay
        updated = tuple(
            round(w - effective_lr * (g + decay * w), 12)
            for w, g in zip(prev_weights, clipped_grads)
        )

        applied = len(ordered_keys)
        self._staged.clear()
        self._weights = updated
        self._step_index += 1
        if advance_generation:
            self._generation += 1

        return GradientStepOutcome(
            previous_weights=prev_weights,
            updated_weights=updated,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=effective_lr,
            mean_squared_error=mse,
            applied_samples=applied,
            step_index=self._step_index,
            generation=self._generation,
            fence_epoch=self._fence_epoch,
        )
