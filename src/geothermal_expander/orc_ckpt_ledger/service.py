"""SQLite WAL checkpoint ledger with optimistic concurrency and rollback fencing."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from geothermal_expander.orc_ckpt_ledger.contracts import (
    CommitReceipt,
    GenerationSnapshot,
    IdempotencyConflictError,
    LedgerError,
    RetractionRecord,
    RollbackReceipt,
    StaleGenerationError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _digest_state(
    generation: int,
    fence_epoch: int,
    calibration_version: int,
    weights: Sequence[float],
    active_sample_count: int,
) -> str:
    payload = {
        "generation": generation,
        "fence_epoch": fence_epoch,
        "calibration_version": calibration_version,
        "weights": [round(float(w), 10) for w in weights],
        "active_sample_count": active_sample_count,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS orc_generations (
    generation INTEGER PRIMARY KEY,
    fence_epoch INTEGER NOT NULL,
    calibration_version INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    active_sample_count INTEGER NOT NULL,
    state_digest TEXT NOT NULL,
    status TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS well_commits (
    batch_key TEXT PRIMARY KEY,
    generation INTEGER NOT NULL,
    fence_epoch INTEGER NOT NULL,
    payload_digest TEXT NOT NULL,
    sample_keys_json TEXT NOT NULL,
    samples_payload_json TEXT NOT NULL,
    active_sample_count INTEGER NOT NULL,
    state_digest TEXT NOT NULL,
    superseded INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL DEFAULT '{}',
    created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS retraction_log (
    retraction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_key TEXT NOT NULL,
    reason TEXT NOT NULL,
    applied_generation INTEGER NOT NULL,
    fence_epoch INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL
);
"""

_INSERT_GEN_SQL = (
    "INSERT INTO orc_generations (generation, fence_epoch, calibration_version, "
    "weights_json, active_sample_count, state_digest, status, metadata_json, "
    "created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

_INSERT_COMMIT_SQL = (
    "INSERT INTO well_commits (batch_key, generation, fence_epoch, payload_digest, "
    "sample_keys_json, samples_payload_json, active_sample_count, state_digest, "
    "superseded, result_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)"
)

_UPDATE_REPLAY_COMMIT_SQL = (
    "UPDATE well_commits SET generation = ?, fence_epoch = ?, state_digest = ?, "
    "result_json = ?, superseded = 0, created_at_ms = ? WHERE batch_key = ?"
)


class OrcCheckpointLedger:
    """Persistent WAL-backed checkpoint ledger for geothermal ORC alignment."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_weights: Sequence[float] = (0.45, 0.35, 0.15, 0.05),
        initial_calibration_version: int = 1,
    ) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(
            self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema(tuple(float(w) for w in initial_weights), initial_calibration_version)

    def _init_schema(self, weights: tuple[float, ...], cal_ver: int) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate_schema()
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM orc_generations").fetchone()
        if row["cnt"] == 0:
            digest = _digest_state(0, 1, cal_ver, weights, 0)
            self._conn.execute(
                _INSERT_GEN_SQL,
                (0, 1, cal_ver, json.dumps(list(weights)), 0, digest, "genesis", "{}", _now_ms()),
            )

    def _migrate_schema(self) -> None:
        """Add columns introduced after initial deployments without dropping data."""
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(well_commits)").fetchall()
        }
        if "result_json" not in columns:
            self._conn.execute(
                "ALTER TABLE well_commits ADD COLUMN result_json TEXT NOT NULL DEFAULT '{}'"
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _row_to_snapshot(self, row: sqlite3.Row) -> GenerationSnapshot:
        return GenerationSnapshot(
            generation=int(row["generation"]),
            fence_epoch=int(row["fence_epoch"]),
            calibration_version=int(row["calibration_version"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            active_sample_count=int(row["active_sample_count"]),
            state_digest=str(row["state_digest"]),
            status=str(row["status"]),
            created_at_ms=int(row["created_at_ms"]),
            metadata=dict(json.loads(row["metadata_json"])),
        )

    def current_snapshot(self) -> GenerationSnapshot:
        """Return the latest committed ORC generation snapshot."""
        row = self._conn.execute(
            "SELECT * FROM orc_generations ORDER BY generation DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise LedgerError("ledger has no genesis generation")
        return self._row_to_snapshot(row)

    def get_snapshot(self, generation: int) -> GenerationSnapshot:
        """Fetch a specific generation snapshot by its monotonic number."""
        row = self._conn.execute(
            "SELECT * FROM orc_generations WHERE generation = ?", (generation,)
        ).fetchone()
        if row is None:
            raise LedgerError(f"generation {generation} not found")
        return self._row_to_snapshot(row)

    def commit_batch(
        self,
        *,
        batch_key: str,
        expected_generation: int,
        expected_fence_epoch: int,
        calibration_version: int,
        payload_digest: str,
        sample_keys: Sequence[str],
        samples_payload: Sequence[dict[str, Any]],
        new_weights: Sequence[float],
        active_sample_count: int,
        metadata: dict[str, Any] | None = None,
        result_builder: Callable[[CommitReceipt], dict[str, Any]] | None = None,
    ) -> CommitReceipt:
        """Atomically commit a batch using BEGIN IMMEDIATE optimistic fencing.

        ``result_builder`` renders the commit payload from the receipt inside
        the write transaction; the payload is persisted so an idempotent replay
        returns byte-for-byte the original response instead of re-deriving state
        that has since moved on (weights, drift baseline, staged gradients).
        """
        if not batch_key.strip():
            raise LedgerError("batch_key must be non-empty")
        meta = dict(metadata or {})

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT * FROM well_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None and str(existing["payload_digest"]) != payload_digest:
                # The canonical payload digest covers the full corrected sample
                # values rather than only sample keys.  Re-sending corrected
                # readings under the original batch_key is therefore intercepted
                # as an idempotency conflict (even after a rollback superseded
                # the original commit) instead of being silently swallowed as a
                # replay or applied over the rolled-back lineage.
                raise IdempotencyConflictError(
                    f"batch_key {batch_key!r} reused with a different payload; "
                    "corrected readings require a new batch_key"
                )
            if existing is not None and not int(existing["superseded"]):
                self._conn.execute("COMMIT")
                gen_row = self._conn.execute(
                    "SELECT metadata_json, calibration_version FROM orc_generations "
                    "WHERE generation = ?",
                    (int(existing["generation"]),),
                ).fetchone()
                metadata_json = "{}"
                stored_cal = int(existing["fence_epoch"])  # conservative fallback
                if gen_row is not None:
                    metadata_json = str(gen_row["metadata_json"])
                    stored_cal = int(gen_row["calibration_version"])
                return CommitReceipt(
                    batch_key=batch_key,
                    generation=int(existing["generation"]),
                    fence_epoch=int(existing["fence_epoch"]),
                    payload_digest=str(existing["payload_digest"]),
                    idempotent_replay=True,
                    active_sample_count=int(existing["active_sample_count"]),
                    state_digest=str(existing["state_digest"]),
                    calibration_version=stored_cal,
                    sample_keys=tuple(json.loads(existing["sample_keys_json"])),
                    samples_payload=tuple(json.loads(existing["samples_payload_json"])),
                    metadata=dict(json.loads(metadata_json)),
                    stored_result=dict(json.loads(str(existing["result_json"]))),
                    created_at_ms=int(existing["created_at_ms"]),
                )

            latest = self._conn.execute(
                "SELECT * FROM orc_generations ORDER BY generation DESC LIMIT 1"
            ).fetchone()
            cur_gen, cur_epoch = int(latest["generation"]), int(latest["fence_epoch"])
            if expected_generation != cur_gen or expected_fence_epoch != cur_epoch:
                raise StaleGenerationError(
                    f"expected (gen={expected_generation}, epoch={expected_fence_epoch}), "
                    f"actual (gen={cur_gen}, epoch={cur_epoch})"
                )

            next_gen = cur_gen + 1
            weights_tuple = tuple(float(w) for w in new_weights)
            digest = _digest_state(
                next_gen, cur_epoch, calibration_version, weights_tuple, active_sample_count
            )
            now_ms = _now_ms()
            receipt = CommitReceipt(
                batch_key=batch_key, generation=next_gen, fence_epoch=cur_epoch,
                payload_digest=payload_digest, idempotent_replay=False,
                active_sample_count=active_sample_count, state_digest=digest,
                calibration_version=calibration_version,
                sample_keys=tuple(sample_keys),
                samples_payload=tuple(samples_payload),
                metadata=meta, created_at_ms=now_ms,
            )
            result_json = (
                json.dumps(result_builder(receipt), sort_keys=True)
                if result_builder is not None
                else "{}"
            )
            self._conn.execute(
                _INSERT_GEN_SQL,
                (
                    next_gen, cur_epoch, calibration_version, json.dumps(list(weights_tuple)),
                    active_sample_count, digest, "committed", json.dumps(meta, sort_keys=True),
                    now_ms,
                ),
            )
            if existing is not None:
                # A previously superseded commit with the identical payload is
                # being re-applied on top of the restored lineage; revive it
                # rather than violating the batch_key primary key.
                self._conn.execute(
                    _UPDATE_REPLAY_COMMIT_SQL,
                    (next_gen, cur_epoch, digest, result_json, now_ms, batch_key),
                )
            else:
                self._conn.execute(
                    _INSERT_COMMIT_SQL,
                    (
                        batch_key, next_gen, cur_epoch, payload_digest,
                        json.dumps(list(sample_keys)), json.dumps(list(samples_payload)),
                        active_sample_count, digest, result_json, now_ms,
                    ),
                )
            self._conn.execute("COMMIT")
            return receipt
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_generation(
        self, target_generation: int, reason: str = "operator_rollback"
    ) -> RollbackReceipt:
        """Roll back ledger state to target_generation and bump fence_epoch."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            target = self._conn.execute(
                "SELECT * FROM orc_generations WHERE generation = ?", (target_generation,)
            ).fetchone()
            if target is None:
                raise LedgerError(f"cannot rollback to missing generation {target_generation}")
            latest = self._conn.execute(
                "SELECT * FROM orc_generations ORDER BY generation DESC LIMIT 1"
            ).fetchone()
            cur_gen = int(latest["generation"])
            if target_generation > cur_gen:
                raise LedgerError("target_generation exceeds current generation")

            new_gen = cur_gen + 1
            new_epoch = int(latest["fence_epoch"]) + 1
            restored_weights = tuple(float(w) for w in json.loads(target["weights_json"]))
            cal_ver = int(target["calibration_version"])
            sample_cnt = int(target["active_sample_count"])
            cur = self._conn.execute(
                "UPDATE well_commits SET superseded = 1 WHERE generation > ? AND superseded = 0",
                (target_generation,),
            )
            superseded_cnt = int(cur.rowcount)
            digest = _digest_state(new_gen, new_epoch, cal_ver, restored_weights, sample_cnt)
            meta = {"restored_from": target_generation, "reason": reason, "superseded": superseded_cnt}
            self._conn.execute(
                _INSERT_GEN_SQL,
                (
                    new_gen, new_epoch, cal_ver, json.dumps(list(restored_weights)),
                    sample_cnt, digest, "rolled_back", json.dumps(meta, sort_keys=True), _now_ms(),
                ),
            )
            self._conn.execute("COMMIT")
            return RollbackReceipt(
                restored_from_generation=target_generation,
                new_generation=new_gen,
                new_fence_epoch=new_epoch,
                superseded_commits=superseded_cnt,
                restored_weights=restored_weights,
                calibration_version=cal_ver,
                reason=reason,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def record_retraction(
        self,
        *,
        target_key: str,
        reason: str,
        recomputed_weights: Sequence[float],
        recomputed_sample_count: int,
        calibration_version: int,
    ) -> RetractionRecord:
        """Record a late wellhead retraction and commit recomputed generation."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            latest = self._conn.execute(
                "SELECT * FROM orc_generations ORDER BY generation DESC LIMIT 1"
            ).fetchone()
            new_gen = int(latest["generation"]) + 1
            new_epoch = int(latest["fence_epoch"]) + 1
            weights_tuple = tuple(float(w) for w in recomputed_weights)
            digest = _digest_state(
                new_gen, new_epoch, calibration_version, weights_tuple, recomputed_sample_count
            )
            now_ms = _now_ms()
            meta = json.dumps({"retracted_key": target_key, "reason": reason}, sort_keys=True)
            self._conn.execute(
                _INSERT_GEN_SQL,
                (
                    new_gen, new_epoch, calibration_version, json.dumps(list(weights_tuple)),
                    recomputed_sample_count, digest, "retracted", meta, now_ms,
                ),
            )
            cur = self._conn.execute(
                "INSERT INTO retraction_log (target_key, reason, applied_generation, "
                "fence_epoch, created_at_ms) VALUES (?, ?, ?, ?, ?)",
                (target_key, reason, new_gen, new_epoch, now_ms),
            )
            ret_id = int(cur.lastrowid)
            self._conn.execute("COMMIT")
            return RetractionRecord(ret_id, target_key, reason, new_gen, new_epoch, now_ms)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_active_sample_payloads(self) -> list[dict[str, Any]]:
        """Return all non-superseded sample payloads excluding retracted keys."""
        retracted = self.list_retracted_keys()
        rows = self._conn.execute(
            "SELECT samples_payload_json FROM well_commits WHERE superseded = 0 ORDER BY generation ASC"
        ).fetchall()
        collected: list[dict[str, Any]] = []
        for row in rows:
            for item in json.loads(row["samples_payload_json"]):
                key = f"{item['well_id']}:{item['timestamp_ms']}:{item['sample_seq']}"
                if key not in retracted and item["well_id"] not in retracted:
                    collected.append(item)
        return collected

    def list_retracted_keys(self) -> set[str]:
        """Return all sample keys or well IDs currently retracted in the ledger."""
        rows = self._conn.execute("SELECT target_key FROM retraction_log").fetchall()
        return {str(row["target_key"]) for row in rows}
