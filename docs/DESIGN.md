# System Design — `geothermal_expander`

## 1. Engineering Objectives

Dual-fluid geothermal screw expander plants aggregate telemetry from multiple production wellheads feeding an Organic Rankine Cycle (ORC) loop. Operational ingestion pipelines split telemetry differently across backfills, edge gateways, and real-time micro-batches. This service ensures that:

- Feature statistics, reduced thermal power totals, and isentropic efficiency model updates remain numerically invariant to arrival order, micro-batch size, shard partitioning, and masked maintenance padding.
- Telemetry arriving with timestamps after the configured window cutoff never leaks into current-window aggregates.
- High-offset physical channels (e.g., cumulative enthalpy baselines above `1e8`) preserve second-moment precision without catastrophic subtraction loss.
- Extreme confidence logits do not overflow or underflow during shard weighting.
- State transitions in the SQLite WAL ledger enforce optimistic generation concurrency, idempotent batch replay, and cross-module fence resets upon rollback or late-wellhead retraction.

## 2. Module Dependency Graph (Strict DAG)

```text
wellhead_slices  (Level 0)        orc_ckpt_ledger (Level 0)
    |         \                          |
    v          v                         |
enthalpy_norm  screw_shard_sum (Level 1) |
    |     \      /                       |
    |      v    v                        |
    |   brine_drift_gate (Level 2)       |
    |          |                         |
    +----+-----+-------------------------+
         v
   rotor_grad_step (Level 3)
         |
         v
   thermal_parity (Level 4)
         |
         v
   pipeline -> http_api / cli
```

Cross-package imports strictly target public facades (`__init__`, `contracts`, or `service`) without cyclic dependencies.

## 3. Numerical Invariance Mechanisms

### 3.1 Causal Slicing & Mask Isolation (`wellhead_slices`)
Every incoming observation is validated for finite telemetry values, tested against `active_mask` and masked `status_flag` values (`dry_well`, `maintenance`, `pad`, `offline`), and filtered by `timestamp_ms <= window_cutoff_ms`. Remaining observations are deduplicated and canonically sorted by `(well_id, timestamp_ms, sample_seq)`.

### 3.2 Anchor-Shifted Centered Moments (`enthalpy_norm`)
To avoid catastrophic cancellation when subtracting large channel means, each bucket shifts all channel values relative to the bucket's minimum canonical value inside high-precision `Decimal` arithmetic before computing the shifted mean and centered sum of squared deviations. Disjoint shard moments combine via exact anchor reconciliation, so merging per-wellhead shard summaries yields the same mean and variance as full-batch evaluation. Empty buckets and zero-variance channels activate explicit guards returning `std = 1.0` and zero standardized offsets.

### 3.3 High-Precision Canonical Pairwise Tree Reduction (`screw_shard_sum`)
Active telemetry observations are converted into canonical `Decimal` leaves (28 significant digits, half-even rounding) and reduced in canonical key order using a balanced binary pairwise summation tree. Because leaf ordering and tree topology depend solely on canonical sample keys rather than arrival chunks or shard grouping, single-item, micro-batch, full-batch, shuffled, and multi-shard reductions match identically. Retracting a late wellhead removes matching canonical keys and re-reduces the surviving tree cleanly.

### 3.4 Stable Extreme Confidence & Silica Drift Attenuation (`brine_drift_gate`)
Shard confidence scores are normalized by subtracting the maximum scaled score in the log domain prior to exponentiation, preventing overflow on large positive scores and zero-sum underflow on large negative scores. Shards exceeding the silica-scaling or enthalpy-deviation quarantine thresholds receive zero weight; moderate drift is smoothly damped relative to the cross-batch silica baseline.

**Cluster-aware baseline arbitration.** A single field-wide silica baseline steadies sparse clusters, but a heavily fouled cluster would drag it upward and under-attenuate that very cluster, letting it dominate the clean zone. Wellheads are grouped into reinjection clusters by stripping trailing numeric/sequence suffixes (`WH-N01`/`WH-N02` → `WH-N`). When a cluster's observed silica clearly exceeds the cleanest cluster (more than `cluster_contention_ratio`, default `1.6×`), the system arbitrates: the shared baseline advances using only the clean clusters, fouled clusters are damped against the shared clean reference, and the decision is emitted as an auditable `BaselineArbitration` record (mode, per-cluster baselines, contended clusters, and a human-readable explanation) on the gate response.

**Preview-then-commit state.** `evaluate_shards(..., update_baseline=False)` is a pure preview: it neither advances the accepted calibration version nor folds into the silica baselines. The pipeline previews first, commits to the ledger, and only then replays the gate with `update_baseline=True`. A trial submission that is later rejected (stale generation, idempotency conflict, stale calibration) therefore cannot poison the gate for subsequent normal batches.

### 3.5 Generation-Fenced Micro-Batch Accumulation (`rotor_grad_step` & `orc_ckpt_ledger`)
Per-sample weighted gradients are staged in exact `Decimal` form keyed by canonical sample identifier. Flushing reduces coordinates via balanced pairwise trees prior to L2 norm clipping and thermally decayed weight updates. Both the drift gate and gradient accumulator track the ledger's monotonic `(generation, fence_epoch)` pair. Any rollback or late retraction increments `fence_epoch` inside a `BEGIN IMMEDIATE` SQLite transaction and forces downstream modules to discard staged gradients and reset drift baselines.

### 3.6 Corrected-Retransmit Conflict & Reproducible Replay (`orc_ckpt_ledger`)
The idempotency payload digest covers the full canonical sample values (not only the sample keys), so re-transmitting a corrected reading under the original `batch_key` is intercepted as an `IdempotencyConflictError` (HTTP `409`) instead of being silently accepted as an identical replay — corrected readings must arrive under a new `batch_key`. The original commit response is persisted alongside the commit row; an exact-payload replay returns that stored response byte-for-byte (with only `idempotent_replay` flipped), rather than re-deriving state from weights and baselines that have since advanced. A batch re-submitted after a rollback in which it was superseded is revived in place rather than violating the primary key. When several pipeline workers share one SQLite ledger, a worker first re-syncs its gate/stepper/reducer from the ledger if another writer moved `(generation, fence_epoch)`, and resets the drift baseline whenever the fence epoch advanced (rollback/retraction), so a concurrent version switch cannot pollute local state.

### 3.7 Bounded Cost for High-Cardinality Offsets (`screw_shard_sum`)
The canonical leaf reduction tolerates finite offsets far above the 28-digit working precision: quantization to 12 fractional places falls back to precision rounding (signaling no `InvalidOperation`) when the integer magnitude exceeds the working context, so large-but-finite brine baselines remain computable. Batch latency stays linear in item count and peak memory stays flat per item regardless of offset magnitude or spread.

## 4. Phase-2 Extension Opportunities

1. **Incremental Tree Checkpointing**: Persist intermediate per-wellhead canonical subtree digests in SQLite so multi-day rolling retractions only re-reduce affected wellheads.
2. **Non-linear Rotor Efficiency Heads**: Extend `rotor_grad_step` to support piecewise-linear or spline basis expansions over pressure ratio and rotor RPM while keeping canonical gradient reduction intact.
3. **Concurrent Read Replicas**: Expose read-only SQLite WAL snapshot queries for historical generation diffs and time-series audit exports.
