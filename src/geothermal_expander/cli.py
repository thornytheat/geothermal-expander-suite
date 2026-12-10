"""Command-line interface for geothermal screw expander numerical alignment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import tracemalloc
from typing import Any, Sequence

from geothermal_expander.http_api import create_http_server
from geothermal_expander.pipeline import ExpanderAlignmentPipeline, load_sample_lot
from geothermal_expander.wellhead_slices import WellheadSample, parse_wellhead_sample


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def _synthesize_bench_samples(items: int, batch_idx: int) -> tuple[int, list[WellheadSample]]:
    cutoff = 1733900000000 + batch_idx * 100_000
    samples: list[WellheadSample] = []
    for idx in range(items):
        well_no = idx % 8
        samples.append(
            WellheadSample(
                well_id=f"WH-B{well_no:02d}",
                timestamp_ms=cutoff - (items - idx) * 50,
                sample_seq=batch_idx * 100_000 + idx + 1,
                brine_enthalpy_kj=740.0 + (idx % 19) * 0.35 + batch_idx * 0.1,
                pressure_drop_kpa=416.0 + (idx % 11) * 0.55,
                mass_flow_kgs=18.2 + (idx % 9) * 0.22,
                saturation_ratio=0.90 + (idx % 6) * 0.012,
                rotor_rpm=2975.0 + (idx % 7) * 6.0,
                isentropic_target_kw=312.0 + (idx % 13) * 1.45,
                confidence_score=4.0 + (idx % 5) * 0.4,
                silica_index=0.14 + (idx % 4) * 0.03,
                active_mask=True,
                status_flag="normal",
            )
        )
    return cutoff, samples


def run_demo(sample_dir: Path | None = None) -> dict[str, Any]:
    """Run an end-to-end multi-lot demonstration and emit structured diagnostics."""
    sdir = sample_dir or _default_sample_dir()
    lot_alpha = load_sample_lot(sdir / "wellhead_lot_alpha.json")
    lot_beta = load_sample_lot(sdir / "wellhead_lot_beta.json")

    pipeline = ExpanderAlignmentPipeline(db_path=":memory:")
    try:
        alpha_res = pipeline.commit_wellhead_lot(
            batch_key="demo-alpha-001",
            lot_id=str(lot_alpha["lot_id"]),
            window_cutoff_ms=int(lot_alpha["window_cutoff_ms"]),
            samples=lot_alpha["samples"],
            calibration_version=int(lot_alpha.get("calibration_version", 1)),
        )
        beta_res = pipeline.commit_wellhead_lot(
            batch_key="demo-beta-002",
            lot_id=str(lot_beta["lot_id"]),
            window_cutoff_ms=int(lot_beta["window_cutoff_ms"]),
            samples=lot_beta["samples"],
            calibration_version=int(lot_beta.get("calibration_version", 2)),
        )
        replay_res = pipeline.commit_wellhead_lot(
            batch_key="demo-beta-002",
            lot_id=str(lot_beta["lot_id"]),
            window_cutoff_ms=int(lot_beta["window_cutoff_ms"]),
            samples=lot_beta["samples"],
            calibration_version=int(lot_beta.get("calibration_version", 2)),
        )
        state = pipeline.current_state()
        return {
            "command": "demo",
            "alpha_commit": alpha_res,
            "beta_commit": beta_res,
            "idempotent_replay_flag": replay_res["receipt"]["idempotent_replay"],
            "final_state": state,
        }
    finally:
        pipeline.close()


def run_bench(*, items: int = 120, batches: int = 4) -> dict[str, Any]:
    """Measure micro-batch throughput, p95 latency, and tracemalloc peak memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")

    pipeline = ExpanderAlignmentPipeline(db_path=":memory:")
    latencies_ms: list[float] = []
    tracemalloc.start()
    start_total = time.perf_counter()
    try:
        for b_idx in range(batches):
            cutoff, samples = _synthesize_bench_samples(items, b_idx)
            t0 = time.perf_counter()
            pipeline.commit_wellhead_lot(
                batch_key=f"bench-{b_idx:04d}",
                lot_id=f"bench-lot-{b_idx:04d}",
                window_cutoff_ms=cutoff,
                samples=samples,
                calibration_version=1,
                micro_batch_size=8,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_s = max(time.perf_counter() - start_total, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        pipeline.close()

    ordered = sorted(latencies_ms)
    p95_idx = min(len(ordered) - 1, max(0, int(0.95 * len(ordered) + 0.9999) - 1))
    total_items = items * batches
    return {
        "command": "bench",
        "items_per_batch": items,
        "batches": batches,
        "total_items": total_items,
        "elapsed_seconds": round(elapsed_s, 6),
        "throughput_items_per_sec": round(total_items / elapsed_s, 2),
        "p95_ms": round(ordered[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
    }


def run_fault_replay_cli(sample_dir: Path | None = None) -> dict[str, Any]:
    """Run execution-mode parity and fault-fencing replay on sample telemetry."""
    sdir = sample_dir or _default_sample_dir()
    lot_alpha = load_sample_lot(sdir / "wellhead_lot_alpha.json")
    samples = [parse_wellhead_sample(item) for item in lot_alpha["samples"]]
    cutoff = int(lot_alpha["window_cutoff_ms"])

    pipeline = ExpanderAlignmentPipeline(db_path=":memory:")
    try:
        report = pipeline.run_fault_replay(samples, window_cutoff_ms=cutoff)
        return {
            "command": "fault-replay",
            "lot_id": str(lot_alpha["lot_id"]),
            "report": report.to_dict(),
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="geothermal_expander",
        description="Geothermal dual-fluid screw expander micro-batch alignment CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="Run sample multi-lot commit and idempotency diagnostics")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    bench_p.add_argument("--items", type=int, default=120, help="Samples per batch")
    bench_p.add_argument("--batches", type=int, default=4, help="Number of sequential batches")

    sub.add_parser(
        "fault-replay",
        help="Run single/micro/full/shuffled/shard/padded parity and rollback fault replay",
    )

    serve_p = sub.add_parser("serve", help="Start the ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("ORC_LEDGER_DB", ":memory:"),
        help="SQLite ledger file path or :memory:",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "bench":
        print(
            json.dumps(
                run_bench(items=args.items, batches=args.batches),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.subcommand == "fault-replay":
        print(json.dumps(run_fault_replay_cli(), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "serve":
        pipeline = ExpanderAlignmentPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
