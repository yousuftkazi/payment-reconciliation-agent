from enum import StrEnum


class ReconciliationStatus(StrEnum):
    """Workflow states for a reconciliation case."""

    RECEIVED = "RECEIVED"
    ANALYZED = "ANALYZED"
    MATCHED = "MATCHED"
    EXCEPTION = "EXCEPTION"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class IdempotencyStatus(StrEnum):
    """Lifecycle states for stored API idempotency records."""

    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
