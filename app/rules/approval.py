"""Transactional human-in-the-loop approval service.

Invariants enforced here (independent of HTTP layer):
- Only HUMAN actors may approve or reject cases (AGENT/SYSTEM rejected).
- Only the target reconciliation_cases row is locked (never joined tables).
- Only PENDING_APPROVAL or EXCEPTION cases may transition to APPROVED/REJECTED.
- Terminal states (APPROVED, REJECTED) and non-review states (MATCHED, RECEIVED,
  ANALYZED) are immutable against approval transitions.
- Approval actions update ONLY reconciliation_cases.status / updated_at and
  append an immutable audit_events row. Vendors, POs, invoices, and ledger
  balances are never modified, and zero external payments are triggered.
"""

import uuid
from datetime import UTC, datetime
from typing import Final

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, ReconciliationCase
from app.rules.schemas import ActorContext, CaseDecisionRequest, CaseDecisionResult

APPROVABLE_CASE_STATUSES: Final[frozenset[ReconciliationStatus]] = frozenset(
    {
        ReconciliationStatus.PENDING_APPROVAL,
        ReconciliationStatus.EXCEPTION,
    }
)
AUDIT_EVENT_TYPE_APPROVED: Final[str] = "CASE_APPROVED"
AUDIT_EVENT_TYPE_REJECTED: Final[str] = "CASE_REJECTED"


class ApprovalAuthorizationError(PermissionError):
    """Raised when a non-HUMAN actor attempts to approve or reject a case."""


class CaseNotFoundError(LookupError):
    """Raised when a reconciliation case does not exist for the actor's tenant."""


class InvalidCaseStateTransitionError(ValueError):
    """Raised when a case is not in an approvable state (PENDING_APPROVAL/EXCEPTION)."""


def submit_case_decision(
    session: Session,
    actor: ActorContext,
    case_id: uuid.UUID,
    request: CaseDecisionRequest,
    *,
    commit: bool = True,
) -> CaseDecisionResult:
    """Apply an immutable human approval or rejection decision atomically."""
    if actor.actor_type != "HUMAN":
        raise ApprovalAuthorizationError(
            "Only HUMAN actors may approve or reject reconciliation cases."
        )

    try:
        # Lock strictly the base reconciliation_cases row to serialize concurrent
        # reviewers without taking row locks across joined tables.
        case = session.scalar(
            select(ReconciliationCase)
            .where(
                ReconciliationCase.id == case_id,
                ReconciliationCase.tenant_id == actor.tenant_id,
            )
            .with_for_update(of=ReconciliationCase.__table__)
        )
        if case is None:
            raise CaseNotFoundError(f"Reconciliation case {case_id} not found.")

        if case.status not in APPROVABLE_CASE_STATUSES:
            raise InvalidCaseStateTransitionError(
                f"Reconciliation case {case.id} in status {case.status.value} "
                f"cannot transition to {request.decision}."
            )

        document_hash = session.scalar(
            select(Invoice.document_hash).where(
                Invoice.tenant_id == actor.tenant_id,
                Invoice.id == case.invoice_id,
            )
        )
        if document_hash is None:
            raise CaseNotFoundError(f"Linked invoice for case {case.id} not found.")

        decided_at = datetime.now(UTC)
        previous_status = case.status
        new_status = ReconciliationStatus(request.decision)

        # Update ONLY status and updated_at — never mutate financial tables.
        case.status = new_status
        case.updated_at = decided_at

        event_type = (
            AUDIT_EVENT_TYPE_APPROVED
            if request.decision == "APPROVED"
            else AUDIT_EVENT_TYPE_REJECTED
        )
        audit_event = AuditEvent(
            id=uuid.uuid4(),
            tenant_id=actor.tenant_id,
            entity_type="reconciliation_case",
            entity_id=case.id,
            event_type=event_type,
            actor_type="HUMAN",
            actor_id=actor.actor_id,
            document_hash=document_hash,
            payload={
                "previous_status": previous_status.value,
                "new_status": new_status.value,
                "decision": request.decision,
                "reason": request.reason,
                "rule_id": case.rule_id,
                "reason_code": case.reason_code,
                "invoice_id": str(case.invoice_id),
                "decided_at": decided_at.isoformat(),
            },
        )
        session.add(audit_event)

        if commit:
            session.commit()
        else:
            session.flush()
    except Exception:
        if commit:
            session.rollback()
        raise

    return CaseDecisionResult(
        case_id=case.id,
        invoice_id=case.invoice_id,
        previous_status=previous_status.value,
        status=new_status.value,
        decision=request.decision,
        approver_id=actor.actor_id,
        reason=request.reason,
        decided_at=decided_at,
        audit_event_id=audit_event.id,
    )
