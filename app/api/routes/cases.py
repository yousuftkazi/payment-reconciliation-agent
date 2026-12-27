import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.api.deps import (
    AuthPrincipal,
    get_idempotency_key,
    get_reviewer_actor_context,
    get_tenant_db,
    require_case_reader,
)
from app.api.idempotency import (
    IDEMPOTENCY_REPLAY_HEADER,
    IdempotencyConflictError,
    claim_idempotency_key,
    complete_idempotency_key,
    compute_request_fingerprint,
)
from app.api.schemas import (
    AuditEventResponse,
    CaseDecisionRequest,
    CaseDecisionResponse,
    InvoiceSummaryResponse,
    PendingApprovalItem,
    PendingApprovalListResponse,
    ReconciliationCaseDetailResponse,
    ReconciliationCaseListResponse,
    ReconciliationCaseSummaryResponse,
)
from app.core.config import get_settings
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, ReconciliationCase, Vendor
from app.rules.approval import (
    APPROVABLE_CASE_STATUSES,
    ApprovalAuthorizationError,
    CaseNotFoundError,
    InvalidCaseStateTransitionError,
    submit_case_decision,
)
from app.rules.schemas import ActorContext, ReasonCode

router = APIRouter(prefix="/v1/reconciliation-cases", tags=["reconciliation-cases"])


@router.get("", response_model=ReconciliationCaseListResponse)
def list_reconciliation_cases(
    db: Annotated[Session, Depends(get_tenant_db)],
    principal: Annotated[AuthPrincipal, Depends(require_case_reader)],
    status: Annotated[ReconciliationStatus | None, Query()] = None,
    reason_code: Annotated[ReasonCode | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ReconciliationCaseListResponse:
    """List reconciliation cases scoped strictly to the caller's tenant."""
    tenant_id = principal.tenant_id
    filters = [ReconciliationCase.tenant_id == tenant_id]
    if status is not None:
        filters.append(ReconciliationCase.status == status)
    if reason_code is not None:
        filters.append(ReconciliationCase.reason_code == reason_code.value)

    total = db.scalar(select(func.count()).select_from(ReconciliationCase).where(*filters)) or 0
    rows = db.scalars(
        select(ReconciliationCase)
        .where(*filters)
        .order_by(ReconciliationCase.created_at.desc(), ReconciliationCase.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()

    return ReconciliationCaseListResponse(
        items=[ReconciliationCaseSummaryResponse.model_validate(row) for row in rows],
        total=int(total),
        limit=limit,
        offset=offset,
    )


@router.get("/pending", response_model=PendingApprovalListResponse)
def list_pending_approval_cases(
    db: Annotated[Session, Depends(get_tenant_db)],
    principal: Annotated[AuthPrincipal, Depends(require_case_reader)],
    reason_code: Annotated[ReasonCode | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PendingApprovalListResponse:
    """Return oldest-first (FIFO) pending approval queue for the caller's tenant.

    Explicitly excludes ``Invoice.raw_text`` document bodies from queue items.
    """
    tenant_id = principal.tenant_id
    pending_statuses = tuple(APPROVABLE_CASE_STATUSES)
    filters = [
        ReconciliationCase.tenant_id == tenant_id,
        ReconciliationCase.status.in_(pending_statuses),
    ]
    if reason_code is not None:
        filters.append(ReconciliationCase.reason_code == reason_code.value)
    total = db.scalar(select(func.count()).select_from(ReconciliationCase).where(*filters)) or 0

    rows = db.execute(
        select(
            ReconciliationCase.id.label("case_id"),
            ReconciliationCase.invoice_id,
            Invoice.invoice_number,
            Vendor.vendor_code,
            Invoice.amount_minor,
            Invoice.currency,
            ReconciliationCase.discrepancy_minor_units,
            ReconciliationCase.discrepancy_currency,
            ReconciliationCase.rule_id,
            ReconciliationCase.reason_code,
            ReconciliationCase.explanation,
            ReconciliationCase.status,
            ReconciliationCase.created_at,
        )
        .join(
            Invoice,
            and_(
                Invoice.tenant_id == ReconciliationCase.tenant_id,
                Invoice.id == ReconciliationCase.invoice_id,
            ),
        )
        .outerjoin(
            Vendor,
            and_(
                Vendor.tenant_id == Invoice.tenant_id,
                Vendor.id == Invoice.vendor_id,
            ),
        )
        .where(*filters)
        .order_by(ReconciliationCase.created_at.asc(), ReconciliationCase.id.asc())
        .limit(limit)
        .offset(offset)
    ).all()

    items = [
        PendingApprovalItem(
            case_id=row.case_id,
            invoice_id=row.invoice_id,
            invoice_number=row.invoice_number,
            vendor_code=row.vendor_code,
            amount_minor=int(row.amount_minor),
            currency=row.currency,
            discrepancy_minor_units=(
                int(row.discrepancy_minor_units)
                if row.discrepancy_minor_units is not None
                else None
            ),
            discrepancy_currency=row.discrepancy_currency,
            rule_id=row.rule_id,
            reason_code=row.reason_code,
            explanation=row.explanation,
            status=row.status,
            created_at=row.created_at,
        )
        for row in rows
    ]

    return PendingApprovalListResponse(
        items=items,
        total=int(total),
        limit=limit,
        offset=offset,
    )


@router.get("/{case_id}", response_model=ReconciliationCaseDetailResponse)
def get_reconciliation_case(
    case_id: uuid.UUID,
    db: Annotated[Session, Depends(get_tenant_db)],
    principal: Annotated[AuthPrincipal, Depends(require_case_reader)],
) -> ReconciliationCaseDetailResponse:
    """Return a reconciliation case, linked invoice summary, and append-only audit trail."""
    tenant_id = principal.tenant_id
    case = db.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.id == case_id,
        )
    )
    if case is None:
        raise HTTPException(status_code=404, detail="Reconciliation case not found.")

    invoice = db.scalar(
        select(Invoice).where(
            Invoice.tenant_id == tenant_id,
            Invoice.id == case.invoice_id,
        )
    )
    if invoice is None:
        raise HTTPException(status_code=404, detail="Linked invoice not found.")

    events = db.scalars(
        select(AuditEvent)
        .where(
            AuditEvent.tenant_id == tenant_id,
            or_(
                and_(
                    AuditEvent.entity_type == "reconciliation_case",
                    AuditEvent.entity_id == case.id,
                ),
                and_(
                    AuditEvent.entity_type == "invoice",
                    AuditEvent.entity_id == invoice.id,
                ),
            ),
        )
        .order_by(AuditEvent.created_at.asc(), AuditEvent.id.asc())
    ).all()

    summary = ReconciliationCaseSummaryResponse.model_validate(case)
    return ReconciliationCaseDetailResponse(
        **summary.model_dump(),
        invoice=InvoiceSummaryResponse.model_validate(invoice),
        audit_events=[AuditEventResponse.model_validate(event) for event in events],
    )


@router.post("/{case_id}/decision", response_model=CaseDecisionResponse)
def decide_reconciliation_case(
    case_id: uuid.UUID,
    payload: CaseDecisionRequest,
    db: Annotated[Session, Depends(get_tenant_db)],
    actor: Annotated[ActorContext, Depends(get_reviewer_actor_context)],
    idempotency_key: Annotated[str, Depends(get_idempotency_key)],
) -> CaseDecisionResponse | JSONResponse:
    """Record an idempotent, immutable human approval or rejection decision."""
    # Reject non-HUMAN actors BEFORE claiming idempotency_keys so unauthorized
    # agent/system attempts cannot consume or poison a reviewer's key.
    if actor.actor_type != "HUMAN":
        raise HTTPException(
            status_code=403,
            detail="Only HUMAN actors may approve or reject reconciliation cases.",
        )

    settings = get_settings()
    endpoint = f"POST /v1/reconciliation-cases/{case_id}/decision"
    fingerprint = compute_request_fingerprint(
        {
            "case_id": str(case_id),
            "actor_type": actor.actor_type,
            "actor_id": actor.actor_id,
            "decision": payload.decision,
            "reason": payload.reason,
        }
    )

    try:
        try:
            claim = claim_idempotency_key(
                db,
                tenant_id=actor.tenant_id,
                endpoint=endpoint,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                ttl_hours=settings.idempotency_ttl_hours,
            )
        except IdempotencyConflictError as exc:
            db.rollback()
            raise HTTPException(
                status_code=409,
                detail={"error_code": exc.error_code, "message": exc.message},
            ) from exc

        if claim.action == "REPLAY":
            if claim.status_code is None or claim.response_body is None:
                db.rollback()
                raise RuntimeError("Idempotency replay missing stored response.")
            db.rollback()
            return JSONResponse(
                status_code=claim.status_code,
                content=claim.response_body,
                headers={IDEMPOTENCY_REPLAY_HEADER: "true"},
            )

        try:
            result = submit_case_decision(db, actor, case_id, payload, commit=False)
        except ApprovalAuthorizationError as exc:
            db.rollback()
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except CaseNotFoundError as exc:
            db.rollback()
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidCaseStateTransitionError as exc:
            db.rollback()
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        response_model = CaseDecisionResponse(
            case_id=result.case_id,
            invoice_id=result.invoice_id,
            previous_status=result.previous_status,
            status=result.status,
            decision=result.decision,
            approver_id=result.approver_id,
            reason=result.reason,
            decided_at=result.decided_at,
            audit_event_id=result.audit_event_id,
        )
        if claim.record_id is None:
            db.rollback()
            raise RuntimeError("Idempotency claim missing record_id.")
        complete_idempotency_key(
            db,
            claim.record_id,
            status_code=200,
            response_body=response_model.model_dump(mode="json"),
        )
        db.commit()
        return response_model
    except HTTPException:
        raise
    except Exception:
        db.rollback()
        raise
