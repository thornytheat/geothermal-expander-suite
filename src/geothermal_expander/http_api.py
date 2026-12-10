"""Standard-library ThreadingHTTPServer API for geothermal ORC batch alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from geothermal_expander.brine_drift_gate import StaleCalibrationError
from geothermal_expander.orc_ckpt_ledger import (
    IdempotencyConflictError,
    LedgerError,
    StaleGenerationError,
)
from geothermal_expander.pipeline import ExpanderAlignmentPipeline
from geothermal_expander.rotor_grad_step import FencedStepError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and ledger epoch"},
    {"method": "GET", "path": "/routes", "description": "List all registered HTTP routes"},
    {
        "method": "POST",
        "path": "/api/v1/wellheads/commit",
        "description": "Commit a multi-wellhead telemetry lot with optimistic generation fencing",
    },
    {
        "method": "GET",
        "path": "/api/v1/generations/state",
        "description": "Inspect current synchronized generation, reduction, and model weights",
    },
    {
        "method": "POST",
        "path": "/api/v1/generations/rollback",
        "description": "Roll back to an earlier generation and isolate downstream accumulators",
    },
    {
        "method": "POST",
        "path": "/api/v1/reconcile/retract",
        "description": "Retract a late/faulty wellhead shard or sample key and recompute",
    },
)


class ExpanderHttpRouter:
    """Pure request router testable directly without opening sockets."""

    def __init__(self, pipeline: ExpanderAlignmentPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/JSON body and return (status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        payload = body if isinstance(body, dict) else {}

        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.current_state()
                return (
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "service": "geothermal-expander",
                        "generation": state["generation"],
                        "fence_epoch": state["fence_epoch"],
                    },
                )

            if verb == "GET" and path == "/routes":
                return (
                    int(HTTPStatus.OK),
                    {"routes": list(REGISTERED_ROUTES)},
                )

            if verb == "GET" and path == "/api/v1/generations/state":
                return (int(HTTPStatus.OK), self._pipeline.current_state())

            if verb == "POST" and path == "/api/v1/wellheads/commit":
                batch_key = str(payload.get("batch_key", "")).strip()
                lot_id = str(payload.get("lot_id", "api-lot")).strip() or "api-lot"
                if not batch_key:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "batch_key is required"},
                    )
                if "window_cutoff_ms" not in payload or "samples" not in payload:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "window_cutoff_ms and samples are required"},
                    )
                result = self._pipeline.commit_wellhead_lot(
                    batch_key=batch_key,
                    lot_id=lot_id,
                    window_cutoff_ms=int(payload["window_cutoff_ms"]),
                    samples=payload["samples"],
                    calibration_version=int(payload.get("calibration_version", 1)),
                    expected_generation=(
                        None
                        if payload.get("expected_generation") is None
                        else int(payload["expected_generation"])
                    ),
                    expected_fence_epoch=(
                        None
                        if payload.get("expected_fence_epoch") is None
                        else int(payload["expected_fence_epoch"])
                    ),
                    micro_batch_size=int(payload.get("micro_batch_size", 2)),
                )
                return (int(HTTPStatus.OK), result)

            if verb == "POST" and path == "/api/v1/generations/rollback":
                if "target_generation" not in payload:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "target_generation is required"},
                    )
                result = self._pipeline.rollback_generation(
                    target_generation=int(payload["target_generation"]),
                    reason=str(payload.get("reason", "api_rollback")),
                )
                return (int(HTTPStatus.OK), result)

            if verb == "POST" and path == "/api/v1/reconcile/retract":
                target_key = str(payload.get("target_key", "")).strip()
                if not target_key:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "target_key is required"},
                    )
                result = self._pipeline.retract_wellhead(
                    target_key=target_key,
                    reason=str(payload.get("reason", "api_retraction")),
                )
                return (int(HTTPStatus.OK), result)

            return (
                int(HTTPStatus.NOT_FOUND),
                {"error": f"route not found: {verb} {path}"},
            )
        except (
            StaleGenerationError,
            IdempotencyConflictError,
            StaleCalibrationError,
            FencedStepError,
        ) as exc:
            return (int(HTTPStatus.CONFLICT), {"error": str(exc)})
        except (ValueError, KeyError, TypeError, LedgerError) as exc:
            return (int(HTTPStatus.BAD_REQUEST), {"error": str(exc)})


def create_http_server(
    host: str,
    port: int,
    pipeline: ExpanderAlignmentPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host/port and pipeline."""
    router = ExpanderHttpRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            code, resp = router.dispatch("GET", self.path, None)
            self._send_json(code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError as exc:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": f"invalid JSON: {exc}"})
                return
            code, resp = router.dispatch("POST", self.path, parsed)
            self._send_json(code, resp)

    return ThreadingHTTPServer((host, port), _Handler)
