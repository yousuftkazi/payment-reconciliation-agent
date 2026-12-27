import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.api.deps import get_tenant_id
from app.api.schemas import (
    AuditEventResponse,
    InvoiceSummaryResponse,
    ReconciliationCaseDetailResponse,
    ReconciliationCaseListResponse,
    ReconciliationCaseSummaryResponse,
)
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, ReconciliationCase
from app.db.session import get_db
from app.rules.schemas import ReasonCode

router = APIRouter(prefix="/v1/reconciliation-cases", tags=["reconciliation-cases"])


@router.get("", response_model=ReconciliationCaseListResponse)
def list_reconciliation_cases(
    db: Annotated[Session, Depends(get_db)],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    status: Annotated[ReconciliationStatus | None, Query()] = None,
    reason_code: Annotated[ReasonCode | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ReconciliationCaseListResponse:
    """List reconciliation cases scoped strictly to the caller's tenant."""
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


@router.get("/{case_id}", response_model=ReconciliationCaseDetailResponse)
def get_reconciliation_case(
    case_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
) -> ReconciliationCaseDetailResponse:
    """Return a reconciliation case, linked invoice summary, and append-only audit trail."""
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
