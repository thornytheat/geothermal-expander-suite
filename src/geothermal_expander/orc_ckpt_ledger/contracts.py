"""Contracts and error types for the SQLite ORC checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class LedgerError(RuntimeError):
    """Base error for checkpoint ledger failures."""


class StaleGenerationError(LedgerError):
    """Raised when a commit targets an outdated generation or fence epoch."""


class IdempotencyConflictError(LedgerError):
    """Raised when a reused batch_key carries a conflicting payload digest."""


@dataclass(frozen=True, slots=True)
class GenerationSnapshot:
    """Durable state snapshot for a committed ORC generation."""

    generation: int
    fence_epoch: int
    calibration_version: int
    weights: tuple[float, ...]
    active_sample_count: int
    state_digest: str
    status: str
    created_at_ms: int
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize generation snapshot to a JSON-safe dictionary."""
        return {
            "generation": self.generation,
            "fence_epoch": self.fence_epoch,
            "calibration_version": self.calibration_version,
            "weights": list(self.weights),
            "active_sample_count": self.active_sample_count,
            "state_digest": self.state_digest,
            "status": self.status,
            "created_at_ms": self.created_at_ms,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    """Result of committing a wellhead batch into the checkpoint ledger."""

    batch_key: str
    generation: int
    fence_epoch: int
    payload_digest: str
    idempotent_replay: bool
    active_sample_count: int
    state_digest: str
    calibration_version: int = 0
    sample_keys: tuple[str, ...] = ()
    samples_payload: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    stored_result: dict[str, Any] = field(default_factory=dict)
    created_at_ms: int = 0


@dataclass(frozen=True, slots=True)
class RetractionRecord:
    """Audit record for a retracted wellhead shard or sample key."""

    retraction_id: int
    target_key: str
    reason: str
    applied_generation: int
    fence_epoch: int
    created_at_ms: int


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    """Result of rolling back to a prior generation with a fresh fence epoch."""

    restored_from_generation: int
    new_generation: int
    new_fence_epoch: int
    superseded_commits: int
    restored_weights: tuple[float, ...]
    calibration_version: int
    reason: str
