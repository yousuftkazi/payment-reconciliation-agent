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
ERROR_CODE_DOCUMENT_HASH_CONFLICT: Final[str] = "DOCUMENT_HASH_CONFLICT"


def _normalize_iban(iban: str | None) -> str | None:
    if not iban:
        return None
    normalized = "".join(iban.split()).upper()
    return normalized or None


def _invoice_matches_payload(
    existing: Invoice,
    payload: InvoiceIngestRequest,
    resolved_vendor_id: uuid.UUID | None,
) -> bool:
    return (
        existing.vendor_id == resolved_vendor_id
        and existing.invoice_number == payload.invoice_number
        and existing.po_number_ref == payload.po_number_ref
        and existing.amount_minor == payload.amount_minor
        and existing.currency == payload.currency
        and _normalize_iban(existing.extracted_iban) == _normalize_iban(payload.extracted_iban)
    )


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
    """Resolve vendor strictly within tenant_id.

    Contract:
      - ``vendor_id`` is a strict internal FK reference: returns 404 if missing
        within ``tenant_id``.
      - ``vendor_code`` is a soft supplier identifier extracted from an invoice
        document: when provided alone and unrecognized, resolves to ``None`` so
        the invoice is ingested and deterministically routed to PENDING_APPROVAL
        with ``RULE_VENDOR_NOT_FOUND``.
      - When both ``vendor_id`` and ``vendor_code`` are supplied, they must
        refer to the same vendor (otherwise 422).
    """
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


def _handle_existing_document(
    db: Session,
    *,
    tenant_id: str,
    existing: Invoice,
    payload: InvoiceIngestRequest,
    resolved_vendor_id: uuid.UUID | None,
    claim_record_id: uuid.UUID,
) -> JSONResponse:
    if not _invoice_matches_payload(existing, payload, resolved_vendor_id):
        db.rollback()
        return JSONResponse(
            status_code=409,
            content={
                "detail": {
                    "error_code": ERROR_CODE_DOCUMENT_HASH_CONFLICT,
                    "message": (
                        "An invoice with this document_hash already exists with "
                        "different financial or header fields."
                    ),
                }
            },
        )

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


@router.post(
    "",
    response_model=InvoiceIngestResponse,
    status_code=201,
    responses={
        200: {"model": InvoiceIngestResponse},
        409: {"description": "Idempotency or document_hash conflict"},
    },
)
def ingest_invoice(
    payload: InvoiceIngestRequest,
    db: Annotated[Session, Depends(get_db)],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    idempotency_key: Annotated[str, Depends(get_idempotency_key)],
) -> JSONResponse:
    """Idempotently ingest an invoice and run deterministic reconciliation atomically.

    ``vendor_id`` is validated strictly (404 if missing in tenant), while an
    unresolved ``vendor_code`` alone is ingested with ``vendor_id=None`` and
    routed to PENDING_APPROVAL (``RULE_VENDOR_NOT_FOUND``).
    """
    settings = get_settings()
    # payload.raw_text is already LF-canonicalized by InvoiceIngestRequest.
    doc_hash = compute_document_hash(payload.raw_text)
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
            if claim.status_code is None or claim.response_body is None:
                raise RuntimeError("Idempotency replay returned incomplete response data.")
            return JSONResponse(
                status_code=claim.status_code,
                content=claim.response_body,
                headers={IDEMPOTENCY_REPLAY_HEADER: "true"},
            )

        if claim.record_id is None:
            raise RuntimeError("Idempotency claim succeeded without record_id.")
        claim_record_id = claim.record_id

        # Validate vendor references before document_hash deduplication.
        resolved_vendor_id = _resolve_vendor_id(db, tenant_id, payload)

        existing = db.scalar(
            select(Invoice).where(
                Invoice.tenant_id == tenant_id,
                Invoice.document_hash == doc_hash,
            )
        )
        if existing is not None:
            return _handle_existing_document(
                db,
                tenant_id=tenant_id,
                existing=existing,
                payload=payload,
                resolved_vendor_id=resolved_vendor_id,
                claim_record_id=claim_record_id,
            )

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
            raw_text=payload.raw_text,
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
            return _handle_existing_document(
                db,
                tenant_id=tenant_id,
                existing=concurrent_existing,
                payload=payload,
                resolved_vendor_id=resolved_vendor_id,
                claim_record_id=claim_record_id,
            )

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
