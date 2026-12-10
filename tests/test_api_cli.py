"""Tests for HTTP routing/handlers, ephemeral localhost smoke test, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import threading
import unittest
from urllib.request import urlopen

from geothermal_expander.cli import build_parser, main, run_bench, run_demo, run_fault_replay_cli
from geothermal_expander.http_api import ExpanderHttpRouter, create_http_server
from geothermal_expander.pipeline import ExpanderAlignmentPipeline, load_sample_lot

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = ExpanderAlignmentPipeline(db_path=":memory:")
        self.router = ExpanderHttpRouter(self.pipeline)
        self.lot_alpha = load_sample_lot(SAMPLE_DIR / "wellhead_lot_alpha.json")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(body_h["status"], "ok")

        code_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {route["path"] for route in body_r["routes"]}
        self.assertIn("/api/v1/wellheads/commit", paths)
        self.assertIn("/api/v1/generations/state", paths)
        self.assertIn("/api/v1/generations/rollback", paths)
        self.assertIn("/api/v1/reconcile/retract", paths)

    def test_commit_state_rollback_and_retract_http_flow(self) -> None:
        code_c, commit_body = self.router.dispatch(
            "POST",
            "/api/v1/wellheads/commit",
            {
                "batch_key": "http-lot-1",
                "lot_id": self.lot_alpha["lot_id"],
                "window_cutoff_ms": self.lot_alpha["window_cutoff_ms"],
                "calibration_version": 1,
                "samples": self.lot_alpha["samples"],
            },
        )
        self.assertEqual(code_c, 200)
        self.assertEqual(commit_body["receipt"]["generation"], 1)
        self.assertEqual(commit_body["slice_audit"]["active_count"], 4)
        self.assertEqual(commit_body["slice_audit"]["future_rejected_count"], 1)

        code_s, state_body = self.router.dispatch("GET", "/api/v1/generations/state")
        self.assertEqual(code_s, 200)
        self.assertEqual(state_body["generation"], 1)

        code_ret, ret_body = self.router.dispatch(
            "POST",
            "/api/v1/reconcile/retract",
            {"target_key": "WH-N01", "reason": "sensor_drift"},
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret_body["state"]["reduction"]["sample_count"], 3)

        code_rb, rb_body = self.router.dispatch(
            "POST",
            "/api/v1/generations/rollback",
            {"target_generation": 0, "reason": "reset_test"},
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb_body["rollback"]["restored_from_generation"], 0)
        self.assertEqual(rb_body["state"]["reduction"]["sample_count"], 0)

    def test_http_validation_and_conflict_status_codes(self) -> None:
        code_400, _ = self.router.dispatch("POST", "/api/v1/wellheads/commit", {})
        self.assertEqual(code_400, 400)

        code_404, _ = self.router.dispatch("GET", "/nonexistent")
        self.assertEqual(code_404, 404)

        code_409, _ = self.router.dispatch(
            "POST",
            "/api/v1/wellheads/commit",
            {
                "batch_key": "stale-1",
                "lot_id": "stale",
                "window_cutoff_ms": self.lot_alpha["window_cutoff_ms"],
                "expected_generation": 9,
                "samples": self.lot_alpha["samples"],
            },
        )
        self.assertEqual(code_409, 409)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_fault_replay_outputs_valid_json(self) -> None:
        demo_out = run_demo(SAMPLE_DIR)
        self.assertEqual(demo_out["command"], "demo")
        self.assertTrue(demo_out["idempotent_replay_flag"])
        self.assertIn("WH-DRIFT-9", demo_out["beta_commit"]["drift_gate"]["quarantined_well_ids"])

        replay_out = run_fault_replay_cli(SAMPLE_DIR)
        self.assertEqual(replay_out["command"], "fault-replay")
        self.assertTrue(replay_out["report"]["parity"]["all_matched"])
        self.assertTrue(replay_out["report"]["stale_accumulator_isolated"])

    def test_cli_bench_and_main_dispatch(self) -> None:
        bench_out = run_bench(items=40, batches=2)
        self.assertEqual(bench_out["total_items"], 80)
        self.assertGreater(bench_out["throughput_items_per_sec"], 0.0)
        self.assertGreater(bench_out["peak_memory_kb"], 0.0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["bench", "--items", "20", "--batches", "2"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["total_items"], 40)

        parser = build_parser()
        args = parser.parse_args(["serve", "--host", "127.0.0.1", "--port", "9090"])
        self.assertEqual(args.subcommand, "serve")
        self.assertEqual(args.port, 9090)


if __name__ == "__main__":
    unittest.main()
