> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Geothermal Dual-Fluid Screw Expander Alignment (`geothermal_expander`)

A Python 3.11 standard-library engine for deterministic micro-batch shard aggregation, centered brine-enthalpy normalization, silica-scaling drift attenuation, and isentropic power weight alignment across multi-wellhead Organic Rankine Cycle (ORC) geothermal stations.

## Quickstart

No external packages or virtual environments are required. Run tests and CLI probes directly with Python 3.11+:

```bash
# Run full unit test suite (unittest)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Run full unit test suite (pytest)
pytest -q

# Execute sample multi-lot alignment diagnostics
PYTHONPATH=src python3 -m geothermal_expander.cli demo

# Run micro-batch throughput, latency, and peak-memory benchmark
PYTHONPATH=src python3 -m geothermal_expander.cli bench --items 120 --batches 4

# Execute execution-mode parity and rollback-isolation replay
PYTHONPATH=src python3 -m geothermal_expander.cli fault-replay

# Start local HTTP API server
PYTHONPATH=src python3 -m geothermal_expander.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Modules

The codebase is organized as a strict directed acyclic graph of seven independent domain subpackages under `src/geothermal_expander/`, orchestrated by `pipeline.py`, `http_api.py`, and `cli.py`:

| Subpackage | Responsibility |
| --- | --- |
| `wellhead_slices` | Multi-wellhead telemetry parsing, causal timestamp cutoff (`timestamp_ms <= window_cutoff_ms`), dry-well/maintenance mask isolation, and canonical key ordering. |
| `enthalpy_norm` | Anchor-shifted centered moment computation for high-baseline brine enthalpy and pressure drop, zero-variance/empty-bucket guards, parallel shard moment merging, and bounded saturation-ratio scaling. |
| `screw_shard_sum` | 28-digit `Decimal` balanced pairwise canonical tree reducer guaranteeing exact parity across single-item, micro-batch, full-batch, shuffled, and multi-shard execution, plus exact late-wellhead retraction. |
| `brine_drift_gate` | Cross-batch silica-scaling drift attenuation, outlier shard quarantine, max-shifted log-domain confidence weighting, and monotonic calibration version fencing. |
| `rotor_grad_step` | Generation-fenced micro-batch gradient accumulation for isentropic efficiency weights, L2 norm clipping, thermal decay learning-rate scheduling, and snapshot rollback resets. |
| `orc_ckpt_ledger` | SQLite WAL checkpoint ledger (`orc_generations`, `well_commits`, `retraction_log`) with `BEGIN IMMEDIATE` optimistic generation concurrency, idempotent batch keys, and rollback epoch bumping. |
| `thermal_parity` | Six-mode parity verification matrix, cross-module rollback/retraction isolation checks, and `tracemalloc` linear-memory scaling diagnostics. |

## HTTP API

The standard-library `ThreadingHTTPServer` exposes the following JSON endpoints:

- `GET /healthz`: Liveness probe reporting current generation and fence epoch.
- `GET /routes`: Lists all registered HTTP endpoints.
- `POST /api/v1/wellheads/commit`: Submits a telemetry lot with optional optimistic `expected_generation` and `expected_fence_epoch` fencing.
- `GET /api/v1/generations/state`: Returns synchronized ledger, drift gate, reducer, and model weight state.
- `POST /api/v1/generations/rollback`: Restores an earlier generation, increments the monotonic fence epoch, and clears downstream staged accumulators.
- `POST /api/v1/reconcile/retract`: Retracts a late or faulty wellhead shard or sample key and deterministically recomputes aligned weights.

## Roadmap & Extension Points

Future engineering iterations can extend this baseline along three natural directions:

1. **Multi-stage working-fluid phase curves**: Replace linear saturation-ratio clamping in `enthalpy_norm` with piecewise enthalpy-entropy lookup tables calibrated per organic refrigerant (e.g., R245fa, R1233zd).
2. **Adaptive per-wellhead forgetting factors**: Extend `brine_drift_gate` to track independent silica-scaling drift baselines per reinjection cluster rather than a single field-wide exponential moving average.
3. **Signed checkpoint archival**: Add periodic snapshot compaction and HMAC-signed WAL checkpoint exports in `orc_ckpt_ledger` for long-horizon seasonal audits.

## Optional Docker Deployment

Containerized execution is optional and provided for convenience via a single standard-library service mapped to host port `18420`:

```bash
docker compose up -d --build
curl http://127.0.0.1:18420/healthz
docker compose down
```
