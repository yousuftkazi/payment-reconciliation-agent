import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.enums import IdempotencyStatus
from app.db.models import IdempotencyKey

IDEMPOTENCY_REPLAY_HEADER: Final[str] = "X-Idempotent-Replayed"
ERROR_CODE_DIFFERENT_PAYLOAD: Final[str] = "IDEMPOTENCY_KEY_REUSED_WITH_DIFFERENT_PAYLOAD"
ERROR_CODE_IN_PROGRESS: Final[str] = "IDEMPOTENCY_IN_PROGRESS"


class IdempotencyConflictError(Exception):
    """Raised when an Idempotency-Key conflicts with an existing record."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class IdempotencyClaimResult:
    action: Literal["PROCEED", "REPLAY"]
    record_id: uuid.UUID | None = None
    status_code: int | None = None
    response_body: dict[str, Any] | None = None


def compute_request_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def claim_idempotency_key(
    session: Session,
    *,
    tenant_id: str,
    endpoint: str,
    idempotency_key: str,
    request_fingerprint: str,
    ttl_hours: int,
) -> IdempotencyClaimResult:
    """Atomically claim or replay an idempotency key using ON CONFLICT DO NOTHING.

    Transaction semantics: In single-transaction callers (like POST /v1/invoices),
    the IN_PROGRESS row shares the caller's DB transaction so invoice writes,
    audit events, and COMPLETED state commit atomically with no orphaned
    IN_PROGRESS zombies on process crash. Concurrent same-key requests serialize
    on the PostgreSQL unique-key lock and replay COMPLETED once the first commits.
    Existing IN_PROGRESS/FAILED rows (e.g., from future Phase 4+ multi-step LLM
    workflows using separate claim commits) return 409 IN_PROGRESS or reclaim.
    """
    now_utc = datetime.now(UTC)
    expires_at = now_utc + timedelta(hours=ttl_hours)

    insert_stmt = (
        pg_insert(IdempotencyKey)
        .values(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            endpoint=endpoint,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            status=IdempotencyStatus.IN_PROGRESS,
            expires_at=expires_at,
        )
        .on_conflict_do_nothing(
            index_elements=["tenant_id", "endpoint", "idempotency_key"]
        )
        .returning(IdempotencyKey.id)
    )
    inserted_id = session.scalar(insert_stmt)
    if inserted_id is not None:
        return IdempotencyClaimResult(action="PROCEED", record_id=inserted_id)

    existing = session.scalar(
        select(IdempotencyKey)
        .where(
            IdempotencyKey.tenant_id == tenant_id,
            IdempotencyKey.endpoint == endpoint,
            IdempotencyKey.idempotency_key == idempotency_key,
        )
        .with_for_update()
    )
    if existing is None:
        raise RuntimeError("Idempotency key conflict detected but row could not be locked.")

    if existing.expires_at <= now_utc:
        existing.request_fingerprint = request_fingerprint
        existing.status = IdempotencyStatus.IN_PROGRESS
        existing.response_status_code = None
        existing.response_body = None
        existing.expires_at = expires_at
        session.flush()
        return IdempotencyClaimResult(action="PROCEED", record_id=existing.id)

    if existing.request_fingerprint != request_fingerprint:
        raise IdempotencyConflictError(
            ERROR_CODE_DIFFERENT_PAYLOAD,
            "Idempotency-Key was already used with a different request payload.",
        )

    if existing.status == IdempotencyStatus.IN_PROGRESS:
        raise IdempotencyConflictError(
            ERROR_CODE_IN_PROGRESS,
            "A request with this Idempotency-Key is currently in progress.",
        )

    if existing.status == IdempotencyStatus.FAILED:
        existing.status = IdempotencyStatus.IN_PROGRESS
        existing.response_status_code = None
        existing.response_body = None
        existing.expires_at = expires_at
        session.flush()
        return IdempotencyClaimResult(action="PROCEED", record_id=existing.id)

    if existing.response_status_code is None or existing.response_body is None:
        raise RuntimeError(
            f"COMPLETED idempotency record {existing.id} is missing stored response data."
        )

    return IdempotencyClaimResult(
        action="REPLAY",
        record_id=existing.id,
        status_code=existing.response_status_code,
        response_body=existing.response_body,
    )


def complete_idempotency_key(
    session: Session,
    record_id: uuid.UUID,
    *,
    status_code: int,
    response_body: dict[str, Any],
) -> None:
    """Persist the completed response on an already-claimed idempotency record."""
    record = session.get(IdempotencyKey, record_id)
    if record is None:
        raise RuntimeError(f"Idempotency key record {record_id} vanished before completion.")
    record.status = IdempotencyStatus.COMPLETED
    record.response_status_code = status_code
    record.response_body = response_body
    session.flush()


def mark_idempotency_failed(
    session: Session,
    record_id: uuid.UUID,
) -> None:
    """Mark an already-claimed idempotency record FAILED so callers can safely retry."""
    record = session.get(IdempotencyKey, record_id)
    if record is None:
        raise RuntimeError(f"Idempotency key record {record_id} vanished before failure update.")
    record.status = IdempotencyStatus.FAILED
    record.response_status_code = None
    record.response_body = None
    session.flush()
