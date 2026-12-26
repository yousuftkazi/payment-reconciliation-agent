import uuid
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_idempotency_key, get_tenant_id
from app.api.idempotency import (
    IDEMPOTENCY_REPLAY_HEADER,
    IdempotencyConflictError,
    claim_idempotency_key,
    complete_idempotency_key,
    compute_request_fingerprint,
)
from app.api.schemas import (
    InvoiceDetailResponse,
    InvoiceIngestRequest,
    InvoiceIngestResponse,
    InvoiceSummaryResponse,
    ReconciliationCaseSummaryResponse,
    canonicalize_raw_text,
    compute_document_hash,
)
from app.core.config import get_settings
from app.db.models import AuditEvent, Invoice, ReconciliationCase, Vendor
from app.db.session import get_db
from app.rules.service import reconcile_invoice

router = APIRouter(prefix="/v1/invoices", tags=["invoices"])

_INGEST_ENDPOINT: Final[str] = "POST /v1/invoices"
_AUDIT_EVENT_INVOICE_RECEIVED: Final[str] = "INVOICE_RECEIVED"
_AUDIT_ACTOR_TYPE_SYSTEM: Final[str] = "SYSTEM"
_AUDIT_ACTOR_ID_INGESTION: Final[str] = "ingestion_api"


def _build_ingest_response(
    invoice: Invoice,
    case: ReconciliationCase,
    *,
    duplicate_document: bool,
) -> dict[str, object]:
    model = InvoiceIngestResponse(
        invoice=InvoiceSummaryResponse.model_validate(invoice),
        reconciliation_case=ReconciliationCaseSummaryResponse.model_validate(case),
        duplicate_document=duplicate_document,
    )
    return model.model_dump(mode="json")


def _resolve_vendor_id(
    db: Session,
    tenant_id: str,
    payload: InvoiceIngestRequest,
) -> uuid.UUID | None:
    vendor_by_id: Vendor | None = None
    if payload.vendor_id is not None:
        vendor_by_id = db.scalar(
            select(Vendor).where(
                Vendor.tenant_id == tenant_id,
                Vendor.id == payload.vendor_id,
            )
        )
        if vendor_by_id is None:
            raise HTTPException(status_code=404, detail="Vendor not found.")

    vendor_by_code: Vendor | None = None
    if payload.vendor_code is not None:
        vendor_by_code = db.scalar(
            select(Vendor).where(
                Vendor.tenant_id == tenant_id,
                Vendor.vendor_code == payload.vendor_code,
            )
        )

    if vendor_by_id is not None and payload.vendor_code is not None:
        if vendor_by_code is None or vendor_by_code.id != vendor_by_id.id:
            raise HTTPException(
                status_code=422,
                detail="vendor_id and vendor_code do not refer to the same vendor.",
            )
        return vendor_by_id.id

    if vendor_by_id is not None:
        return vendor_by_id.id
    if vendor_by_code is not None:
        return vendor_by_code.id
    return None


@router.post(
    "",
    response_model=InvoiceIngestResponse,
    status_code=201,
    responses={200: {"model": InvoiceIngestResponse}, 409: {"description": "Idempotency conflict"}},
)
def ingest_invoice(
    payload: InvoiceIngestRequest,
    db: Annotated[Session, Depends(get_db)],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    idempotency_key: Annotated[str, Depends(get_idempotency_key)],
) -> JSONResponse:
    """Idempotently ingest an invoice and run deterministic reconciliation atomically."""
    settings = get_settings()
    canonical_raw_text = canonicalize_raw_text(payload.raw_text)
    doc_hash = payload.document_hash or compute_document_hash(canonical_raw_text)
    fingerprint = compute_request_fingerprint(payload.model_dump(mode="json"))

    try:
        try:
            claim = claim_idempotency_key(
                db,
                tenant_id=tenant_id,
                endpoint=_INGEST_ENDPOINT,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                ttl_hours=settings.idempotency_ttl_hours,
            )
        except IdempotencyConflictError as exc:
            db.rollback()
            return JSONResponse(
                status_code=409,
                content={"detail": {"error_code": exc.error_code, "message": exc.message}},
            )

        if claim.action == "REPLAY":
            db.rollback()
            return JSONResponse(
                status_code=claim.status_code or 200,
                content=claim.response_body or {},
                headers={IDEMPOTENCY_REPLAY_HEADER: "true"},
            )

        assert claim.record_id is not None
        claim_record_id = claim.record_id

        existing = db.scalar(
            select(Invoice).where(
                Invoice.tenant_id == tenant_id,
                Invoice.document_hash == doc_hash,
            )
        )
        if existing is not None:
            case = db.scalar(
                select(ReconciliationCase).where(
                    ReconciliationCase.tenant_id == tenant_id,
                    ReconciliationCase.invoice_id == existing.id,
                )
            )
            if case is None:
                reconcile_invoice(db, tenant_id, existing.id, commit=False)
                case = db.scalar(
                    select(ReconciliationCase).where(
                        ReconciliationCase.tenant_id == tenant_id,
                        ReconciliationCase.invoice_id == existing.id,
                    )
                )
            if case is None:
                raise RuntimeError(f"Reconciliation case missing for invoice {existing.id}.")

            body = _build_ingest_response(existing, case, duplicate_document=True)
            complete_idempotency_key(db, claim_record_id, status_code=200, response_body=body)
            db.commit()
            return JSONResponse(status_code=200, content=body)

        resolved_vendor_id = _resolve_vendor_id(db, tenant_id, payload)

        invoice = Invoice(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            vendor_id=resolved_vendor_id,
            invoice_number=payload.invoice_number,
            po_number_ref=payload.po_number_ref,
            amount_minor=payload.amount_minor,
            currency=payload.currency,
            extracted_iban=payload.extracted_iban,
            document_hash=doc_hash,
            raw_text=canonical_raw_text,
            source_filename=payload.source_filename,
        )
        try:
            with db.begin_nested():
                db.add(invoice)
                db.flush()
        except IntegrityError:
            concurrent_existing = db.scalar(
                select(Invoice).where(
                    Invoice.tenant_id == tenant_id,
                    Invoice.document_hash == doc_hash,
                )
            )
            if concurrent_existing is None:
                raise
            case = db.scalar(
                select(ReconciliationCase).where(
                    ReconciliationCase.tenant_id == tenant_id,
                    ReconciliationCase.invoice_id == concurrent_existing.id,
                )
            )
            if case is None:
                reconcile_invoice(db, tenant_id, concurrent_existing.id, commit=False)
                case = db.scalar(
                    select(ReconciliationCase).where(
                        ReconciliationCase.tenant_id == tenant_id,
                        ReconciliationCase.invoice_id == concurrent_existing.id,
                    )
                )
            if case is None:
                raise RuntimeError(
                    f"Reconciliation case missing for invoice {concurrent_existing.id}."
                ) from None
            body = _build_ingest_response(concurrent_existing, case, duplicate_document=True)
            complete_idempotency_key(db, claim_record_id, status_code=200, response_body=body)
            db.commit()
            return JSONResponse(status_code=200, content=body)

        db.add(
            AuditEvent(
                tenant_id=tenant_id,
                entity_type="invoice",
                entity_id=invoice.id,
                event_type=_AUDIT_EVENT_INVOICE_RECEIVED,
                actor_type=_AUDIT_ACTOR_TYPE_SYSTEM,
                actor_id=_AUDIT_ACTOR_ID_INGESTION,
                document_hash=invoice.document_hash,
                payload={
                    "invoice_number": invoice.invoice_number,
                    "source_filename": invoice.source_filename,
                    "amount_minor": invoice.amount_minor,
                    "currency": invoice.currency,
                    "vendor_id": str(invoice.vendor_id) if invoice.vendor_id else None,
                    "po_number_ref": invoice.po_number_ref,
                },
            )
        )
        db.flush()

        # Run deterministic reconciliation in the same transaction (never pass threshold overrides).
        reconcile_invoice(db, tenant_id, invoice.id, commit=False)

        case = db.scalar(
            select(ReconciliationCase).where(
                ReconciliationCase.tenant_id == tenant_id,
                ReconciliationCase.invoice_id == invoice.id,
            )
        )
        if case is None:
            raise RuntimeError(f"Reconciliation case missing for invoice {invoice.id}.")

        body = _build_ingest_response(invoice, case, duplicate_document=False)
        complete_idempotency_key(db, claim_record_id, status_code=201, response_body=body)
        db.commit()
        return JSONResponse(status_code=201, content=body)
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise


@router.get("/{invoice_id}", response_model=InvoiceDetailResponse)
def get_invoice(
    invoice_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
) -> InvoiceDetailResponse:
    """Return a single invoice and its reconciliation case within the caller's tenant."""
    invoice = db.scalar(
        select(Invoice).where(
            Invoice.tenant_id == tenant_id,
            Invoice.id == invoice_id,
        )
    )
    if invoice is None:
        raise HTTPException(status_code=404, detail="Invoice not found.")

    case = db.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.invoice_id == invoice.id,
        )
    )
    summary = InvoiceSummaryResponse.model_validate(invoice)
    return InvoiceDetailResponse(
        **summary.model_dump(),
        reconciliation_case=(
            ReconciliationCaseSummaryResponse.model_validate(case) if case is not None else None
        ),
    )
