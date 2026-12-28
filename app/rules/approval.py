"""Transactional human-in-the-loop approval service.

Invariants enforced here (independent of HTTP layer):
- Only HUMAN actors may approve or reject cases (AGENT/SYSTEM rejected).
- Only the target reconciliation_cases row is locked by default; when approving
  a case linked to a PurchaseOrder, that PO row is also locked (in the same
  ReconciliationCase -> PurchaseOrder order as reconcile_invoice) to prevent
  PO double-consumption across concurrent approvals or matches.
- Only PENDING_APPROVAL or EXCEPTION cases may transition to APPROVED/REJECTED.
- Terminal states (APPROVED, REJECTED) and non-review states (MATCHED, RECEIVED,
  ANALYZED) are immutable against approval transitions.
- Approval actions update ONLY reconciliation_cases.status / updated_at and
  append an immutable audit_events row enriched with financial context and any
  prior LLM/engine provenance metadata. Vendors, POs, invoices, and ledger
  balances are never modified, and zero external payments are triggered.
"""

import uuid
from datetime import UTC, datetime
from typing import Final

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.core.telemetry import trace_approval_decision
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase
from app.rules.engine import ENGINE_VERSION
from app.rules.schemas import ActorContext, CaseDecisionRequest, CaseDecisionResult
from app.rules.service import find_po_consuming_invoice_id

APPROVABLE_CASE_STATUSES: Final[frozenset[ReconciliationStatus]] = frozenset(
    {
        ReconciliationStatus.PENDING_APPROVAL,
        ReconciliationStatus.EXCEPTION,
    }
)
AUDIT_EVENT_TYPE_APPROVED: Final[str] = "CASE_APPROVED"
AUDIT_EVENT_TYPE_REJECTED: Final[str] = "CASE_REJECTED"
_LLM_PROVENANCE_EVENT_TYPES: Final[tuple[str, ...]] = (
    "LLM_EXTRACTION_COMPLETED",
    "LLM_EXPLANATION_GENERATED",
)


class ApprovalAuthorizationError(PermissionError):
    """Raised when a non-HUMAN actor attempts to approve or reject a case."""


class CaseNotFoundError(LookupError):
    """Raised when a reconciliation case does not exist for the actor's tenant."""


class InvalidCaseStateTransitionError(ValueError):
    """Raised when a case cannot transition to the requested decision state."""


def _collect_model_metadata(
    session: Session,
    tenant_id: str,
    case_id: uuid.UUID,
    invoice_id: uuid.UUID,
) -> list[dict[str, object]]:
    events = session.scalars(
        select(AuditEvent)
        .where(
            AuditEvent.tenant_id == tenant_id,
            AuditEvent.event_type.in_(_LLM_PROVENANCE_EVENT_TYPES),
            or_(
                and_(
                    AuditEvent.entity_type == "invoice",
                    AuditEvent.entity_id == invoice_id,
                ),
                and_(
                    AuditEvent.entity_type == "reconciliation_case",
                    AuditEvent.entity_id == case_id,
                ),
            ),
        )
        .order_by(AuditEvent.created_at.asc(), AuditEvent.id.asc())
    ).all()
    return [
        {
            "event_type": ev.event_type,
            "provider": ev.payload.get("provider"),
            "model": ev.payload.get("model"),
            "prompt_version": ev.payload.get("prompt_version"),
        }
        for ev in events
    ]


def submit_case_decision(
    session: Session,
    actor: ActorContext,
    case_id: uuid.UUID,
    request: CaseDecisionRequest,
    *,
    commit: bool = True,
) -> CaseDecisionResult:
    """Apply an immutable human approval or rejection decision atomically."""
    with trace_approval_decision(
        actor.tenant_id, request.decision, actor.actor_type
    ) as approval_trace:
        if actor.actor_type != "HUMAN":
            approval_trace.record_outcome("forbidden")
            raise ApprovalAuthorizationError(
                "Only HUMAN actors may approve or reject reconciliation cases."
            )

        try:
            # Lock strictly the base reconciliation_cases row first to serialize
            # concurrent reviewers without widening locks across joined tables.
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

            # Guard against PO double-consumption on approval: lock the PO row in the
            # same lock order as reconcile_invoice and verify no other MATCHED/APPROVED
            # case already consumes it.
            if request.decision == "APPROVED" and case.purchase_order_id is not None:
                session.scalar(
                    select(PurchaseOrder.id)
                    .where(
                        PurchaseOrder.tenant_id == actor.tenant_id,
                        PurchaseOrder.id == case.purchase_order_id,
                    )
                    .with_for_update(of=PurchaseOrder.__table__)
                )
                consuming_invoice_id = find_po_consuming_invoice_id(
                    session, actor.tenant_id, case.purchase_order_id, case.invoice_id
                )
                if consuming_invoice_id is not None:
                    raise InvalidCaseStateTransitionError(
                        f"Purchase order {case.purchase_order_id} is already consumed by "
                        f"invoice {consuming_invoice_id}; cannot approve case {case.id}."
                    )

            document_hash = session.scalar(
                select(Invoice.document_hash).where(
                    Invoice.tenant_id == actor.tenant_id,
                    Invoice.id == case.invoice_id,
                )
            )
            if document_hash is None:
                raise CaseNotFoundError(f"Linked invoice for case {case.id} not found.")

            model_metadata = _collect_model_metadata(
                session, actor.tenant_id, case.id, case.invoice_id
            )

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
                    "discrepancy_minor_units": case.discrepancy_minor_units,
                    "discrepancy_currency": case.discrepancy_currency,
                    "source_refs": case.source_refs,
                    "engine_version": ENGINE_VERSION,
                    "model_metadata": model_metadata,
                },
            )
            session.add(audit_event)

            if commit:
                session.commit()
            else:
                session.flush()
            approval_trace.record_outcome("ok")
        except CaseNotFoundError:
            if commit:
                session.rollback()
            approval_trace.record_outcome("not_found")
            raise
        except InvalidCaseStateTransitionError:
            if commit:
                session.rollback()
            approval_trace.record_outcome("conflict")
            raise
        except Exception:
            if commit:
                session.rollback()
            approval_trace.record_outcome("error")
            raise

    return CaseDecisionResult(
        case_id=case.id,
        invoice_id=case.invoice_id,
        previous_status=previous_status,
        status=new_status,
        decision=request.decision,
        approver_id=actor.actor_id,
        reason=request.reason,
        decided_at=decided_at,
        audit_event_id=audit_event.id,
    )
