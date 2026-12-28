import uuid
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import (
    AuthPrincipal,
    get_idempotency_key,
    get_llm_gateway,
    get_tenant_db,
    require_case_reader,
    require_ingestor,
)
from app.api.idempotency import (
    IDEMPOTENCY_REPLAY_HEADER,
    IdempotencyConflictError,
    claim_idempotency_key,
    complete_idempotency_key,
    compute_request_fingerprint,
    mark_idempotency_failed,
)
from app.api.schemas import (
    InvoiceDetailResponse,
    InvoiceExtractRequest,
    InvoiceIngestRequest,
    InvoiceIngestResponse,
    InvoiceSummaryResponse,
    ReconciliationCaseSummaryResponse,
    compute_document_hash,
)
from app.core.config import get_settings
from app.core.telemetry import trace_llm_call
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, ReconciliationCase, Vendor
from app.llm.gateway import LLMGateway
from app.llm.parser import ExtractionParseError, parse_extracted_invoice
from app.llm.sanitizer import detect_prompt_injection, sanitize_explanation_output
from app.llm.schemas import (
    ExplanationInvoiceContext,
    LLMProviderError,
    LLMTimeoutError,
    LLMValidationError,
)
from app.rules.service import reconcile_invoice

router = APIRouter(prefix="/v1/invoices", tags=["invoices"])

_INGEST_ENDPOINT: Final[str] = "POST /v1/invoices"
_EXTRACT_ENDPOINT: Final[str] = "POST /v1/invoices/extract"
_AUDIT_EVENT_INVOICE_RECEIVED: Final[str] = "INVOICE_RECEIVED"
_AUDIT_EVENT_LLM_EXTRACTION: Final[str] = "LLM_EXTRACTION_COMPLETED"
_AUDIT_EVENT_LLM_EXPLANATION: Final[str] = "LLM_EXPLANATION_GENERATED"
_AUDIT_EVENT_PROMPT_INJECTION: Final[str] = "PROMPT_INJECTION_DETECTED"
_AUDIT_ACTOR_TYPE_SYSTEM: Final[str] = "SYSTEM"
_AUDIT_ACTOR_TYPE_LLM: Final[str] = "LLM"
_AUDIT_ACTOR_ID_INJECTION_GUARD: Final[str] = "prompt_injection_guard"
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
    db: Annotated[Session, Depends(get_tenant_db)],
    principal: Annotated[AuthPrincipal, Depends(require_ingestor)],
    idempotency_key: Annotated[str, Depends(get_idempotency_key)],
) -> JSONResponse:
    """Idempotently ingest an invoice and run deterministic reconciliation atomically.

    ``vendor_id`` is validated strictly (404 if missing in tenant), while an
    unresolved ``vendor_code`` alone is ingested with ``vendor_id=None`` and
    routed to PENDING_APPROVAL (``RULE_VENDOR_NOT_FOUND``).
    """
    tenant_id = principal.tenant_id
    settings = get_settings()
    matched_injection_patterns = detect_prompt_injection(payload.raw_text)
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
                actor_type=principal.actor_type,
                actor_id=principal.sub,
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
        if matched_injection_patterns:
            db.add(
                AuditEvent(
                    tenant_id=tenant_id,
                    entity_type="invoice",
                    entity_id=invoice.id,
                    event_type=_AUDIT_EVENT_PROMPT_INJECTION,
                    actor_type=_AUDIT_ACTOR_TYPE_SYSTEM,
                    actor_id=_AUDIT_ACTOR_ID_INJECTION_GUARD,
                    document_hash=invoice.document_hash,
                    payload={
                        "matched_patterns": matched_injection_patterns,
                        "llm_suspicious_flag": False,
                    },
                )
            )
        db.flush()

        # Run deterministic reconciliation in the same transaction (never pass threshold overrides).
        reconcile_invoice(
            db,
            tenant_id,
            invoice.id,
            suspicious_instructions_detected=bool(matched_injection_patterns),
            commit=False,
        )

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


def _resolve_extracted_vendor_id(
    db: Session,
    tenant_id: str,
    *,
    vendor_code: str | None,
    vendor_name: str | None,
) -> uuid.UUID | None:
    # When an explicit vendor_code is present, fail closed if unrecognized
    # instead of falling back to vendor_name (prevents cross-vendor misattribution).
    if vendor_code is not None:
        vendor = db.scalar(
            select(Vendor).where(
                Vendor.tenant_id == tenant_id,
                Vendor.vendor_code == vendor_code,
            )
        )
        return vendor.id if vendor is not None else None

    if vendor_name:
        matches = db.scalars(
            select(Vendor).where(
                Vendor.tenant_id == tenant_id,
                func.lower(func.btrim(Vendor.name)) == vendor_name.strip().lower(),
            )
        ).all()
        if len(matches) == 1:
            return matches[0].id

    return None


@router.post(
    "/extract",
    response_model=InvoiceIngestResponse,
    status_code=201,
    responses={
        200: {"model": InvoiceIngestResponse},
        409: {"description": "Idempotency conflict"},
        502: {"description": "LLM provider error or timeout"},
    },
)
def extract_and_ingest_invoice(
    payload: InvoiceExtractRequest,
    db: Annotated[Session, Depends(get_tenant_db)],
    principal: Annotated[AuthPrincipal, Depends(require_ingestor)],
    idempotency_key: Annotated[str, Depends(get_idempotency_key)],
    gateway: Annotated[LLMGateway, Depends(get_llm_gateway)],
) -> JSONResponse:
    """Extract fields from untrusted raw invoice text, persist, and reconcile.

    No PostgreSQL transaction or row lock is held during external LLM network
    calls: Tx #1 commits the IN_PROGRESS idempotency claim, extraction executes
    outside any transaction, Tx #2 commits the invoice/verdict/audits, optional
    explanation executes outside any transaction, and Tx #3 commits the
    explanation and COMPLETED idempotency record.
    """
    tenant_id = principal.tenant_id
    settings = get_settings()
    matched_injection_patterns = detect_prompt_injection(payload.raw_text)
    doc_hash = compute_document_hash(payload.raw_text)
    fingerprint = compute_request_fingerprint(payload.model_dump(mode="json"))

    # Tx #1: claim idempotency key and fast-deduplicate by document_hash
    try:
        claim = claim_idempotency_key(
            db,
            tenant_id=tenant_id,
            endpoint=_EXTRACT_ENDPOINT,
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

    # Commit IN_PROGRESS claim so zero DB transactions/locks remain open during LLM I/O.
    db.commit()

    # External LLM extraction + deterministic Decimal parsing (NO DB transaction open)
    try:
        with trace_llm_call("extract_invoice") as llm_trace:
            try:
                extraction = gateway.extract_invoice(payload.raw_text)
            except LLMTimeoutError as exc:
                llm_trace.record_failure("timeout", error_type=type(exc).__name__)
                raise
            except LLMProviderError as exc:
                llm_trace.record_failure("provider_error", error_type=type(exc).__name__)
                raise
            except LLMValidationError as exc:
                llm_trace.record_failure("validation_error", error_type=type(exc).__name__)
                raise
            usage = extraction.usage
            llm_trace.record_success(
                provider=usage.provider,
                model=usage.model,
                prompt_version=usage.prompt_version,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                latency_ms=usage.latency_ms,
                outcome="ok",
            )
        parsed = parse_extracted_invoice(extraction.extracted)
    except LLMTimeoutError:
        mark_idempotency_failed(db, claim_record_id)
        db.commit()
        return JSONResponse(
            status_code=502,
            content={
                "detail": {
                    "error_code": "LLM_TIMEOUT",
                    "message": "LLM extraction request timed out.",
                }
            },
        )
    except LLMProviderError:
        mark_idempotency_failed(db, claim_record_id)
        db.commit()
        return JSONResponse(
            status_code=502,
            content={
                "detail": {
                    "error_code": "LLM_PROVIDER_ERROR",
                    "message": "LLM extraction provider request failed.",
                }
            },
        )
    except LLMValidationError:
        mark_idempotency_failed(db, claim_record_id)
        db.commit()
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "error_code": "LLM_INVALID_OUTPUT",
                    "message": "LLM extraction output failed schema validation.",
                }
            },
        )
    except ExtractionParseError as exc:
        mark_idempotency_failed(db, claim_record_id)
        db.commit()
        return JSONResponse(
            status_code=422,
            content={"detail": {"error_code": exc.error_code, "message": exc.message}},
        )

    # Tx #2: persist invoice, audit events, and deterministic reconciliation verdict
    try:
        resolved_vendor_id = _resolve_extracted_vendor_id(
            db,
            tenant_id,
            vendor_code=parsed.vendor_code,
            vendor_name=parsed.vendor_name,
        )

        invoice = Invoice(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            vendor_id=resolved_vendor_id,
            invoice_number=parsed.invoice_number,
            po_number_ref=parsed.po_number_ref,
            amount_minor=parsed.amount_minor,
            currency=parsed.currency,
            extracted_iban=parsed.extracted_iban,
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

        usage = extraction.usage
        db.add(
            AuditEvent(
                tenant_id=tenant_id,
                entity_type="invoice",
                entity_id=invoice.id,
                event_type=_AUDIT_EVENT_INVOICE_RECEIVED,
                actor_type=principal.actor_type,
                actor_id=principal.sub,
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
        db.add(
            AuditEvent(
                tenant_id=tenant_id,
                entity_type="invoice",
                entity_id=invoice.id,
                event_type=_AUDIT_EVENT_LLM_EXTRACTION,
                actor_type=_AUDIT_ACTOR_TYPE_LLM,
                actor_id=f"{usage.provider}:{usage.model}",
                document_hash=invoice.document_hash,
                payload={
                    **usage.model_dump(mode="json"),
                    "document_category": extraction.extracted.document_category,
                    "suspicious_instructions_detected": (
                        extraction.extracted.suspicious_instructions_detected
                    ),
                    "extracted_invoice_number": parsed.invoice_number,
                    "extracted_amount_minor": parsed.amount_minor,
                    "extracted_currency": parsed.currency,
                },
            )
        )
        injection_detected = bool(
            matched_injection_patterns or extraction.extracted.suspicious_instructions_detected
        )
        if injection_detected:
            db.add(
                AuditEvent(
                    tenant_id=tenant_id,
                    entity_type="invoice",
                    entity_id=invoice.id,
                    event_type=_AUDIT_EVENT_PROMPT_INJECTION,
                    actor_type=_AUDIT_ACTOR_TYPE_SYSTEM,
                    actor_id=_AUDIT_ACTOR_ID_INJECTION_GUARD,
                    document_hash=invoice.document_hash,
                    payload={
                        "matched_patterns": matched_injection_patterns,
                        "llm_suspicious_flag": (
                            extraction.extracted.suspicious_instructions_detected
                        ),
                    },
                )
            )
        db.flush()

        # Deterministic verdict computed inside the same tx (no caller threshold overrides).
        decision = reconcile_invoice(
            db,
            tenant_id,
            invoice.id,
            suspicious_instructions_detected=injection_detected,
            commit=False,
        )

        case = db.scalar(
            select(ReconciliationCase).where(
                ReconciliationCase.tenant_id == tenant_id,
                ReconciliationCase.invoice_id == invoice.id,
            )
        )
        if case is None:
            raise RuntimeError(f"Reconciliation case missing for invoice {invoice.id}.")

        # Always persist the deterministic 201 idempotency response in Tx #2 so a crash
        # or error during the optional explanation step can never orphan IN_PROGRESS.
        deterministic_body = _build_ingest_response(invoice, case, duplicate_document=False)
        complete_idempotency_key(
            db, claim_record_id, status_code=201, response_body=deterministic_body
        )

        needs_explanation = (
            case.status == ReconciliationStatus.PENDING_APPROVAL
            and settings.llm_explanation_enabled
        )
        if not needs_explanation:
            db.commit()
            return JSONResponse(status_code=201, content=deterministic_body)

        case_id = case.id
        invoice_id = invoice.id
        allowed_ibans: list[str | None] = [invoice.extracted_iban]
        if resolved_vendor_id is not None:
            vendor_iban = db.scalar(
                select(Vendor.approved_iban).where(
                    Vendor.tenant_id == tenant_id,
                    Vendor.id == resolved_vendor_id,
                )
            )
            allowed_ibans.append(vendor_iban)
        explanation_ctx = ExplanationInvoiceContext(
            invoice_number=invoice.invoice_number,
            po_number_ref=invoice.po_number_ref,
            amount_minor=invoice.amount_minor,
            currency=invoice.currency,
            source_filename=invoice.source_filename,
        )
        # Commit Tx #2 so NO DB transaction/locks are held during explanation LLM I/O.
        db.commit()
    except Exception:
        db.rollback()
        try:
            mark_idempotency_failed(db, claim_record_id)
            db.commit()
        except Exception:
            db.rollback()
        raise

    # Optional external LLM explanation (NO DB transaction open; best-effort)
    explanation_result = None
    try:
        with trace_llm_call("explain_reconciliation") as llm_trace:
            try:
                explanation_result = gateway.explain_reconciliation(explanation_ctx, decision)
            except Exception as exc:
                llm_trace.record_failure("error", error_type=type(exc).__name__)
                explanation_result = None
            else:
                exp_usage = explanation_result.usage
                llm_trace.record_success(
                    provider=exp_usage.provider,
                    model=exp_usage.model,
                    prompt_version=exp_usage.prompt_version,
                    input_tokens=exp_usage.input_tokens,
                    output_tokens=exp_usage.output_tokens,
                    latency_ms=exp_usage.latency_ms,
                    outcome="ok",
                )
    except Exception:
        explanation_result = None

    if explanation_result is None:
        return JSONResponse(status_code=201, content=deterministic_body)

    sanitized_explanation = sanitize_explanation_output(
        explanation_result.explanation,
        allowed_ibans=allowed_ibans,
    )

    # Tx #3 (best-effort): append sanitized AI summary without clobbering deterministic figures
    try:
        locked_case = db.scalar(
            select(ReconciliationCase)
            .where(
                ReconciliationCase.tenant_id == tenant_id,
                ReconciliationCase.id == case_id,
            )
            .with_for_update()
        )
        persisted_invoice = db.scalar(
            select(Invoice).where(
                Invoice.tenant_id == tenant_id,
                Invoice.id == invoice_id,
            )
        )
        if locked_case is None or persisted_invoice is None:
            db.rollback()
            return JSONResponse(status_code=201, content=deterministic_body)

        if locked_case.status == ReconciliationStatus.PENDING_APPROVAL:
            deterministic_text = locked_case.explanation or ""
            ai_summary = sanitized_explanation.summary
            locked_case.explanation = (
                f"{deterministic_text}\n\nAI Summary: {ai_summary}"
                if deterministic_text
                else ai_summary
            )
            exp_usage = explanation_result.usage
            db.add(
                AuditEvent(
                    tenant_id=tenant_id,
                    entity_type="reconciliation_case",
                    entity_id=locked_case.id,
                    event_type=_AUDIT_EVENT_LLM_EXPLANATION,
                    actor_type=_AUDIT_ACTOR_TYPE_LLM,
                    actor_id=f"{exp_usage.provider}:{exp_usage.model}",
                    document_hash=doc_hash,
                    payload={
                        **exp_usage.model_dump(mode="json"),
                        "summary": ai_summary,
                        "recommended_reviewer_checks": (
                            sanitized_explanation.recommended_reviewer_checks
                        ),
                    },
                )
            )
            db.flush()

        body = _build_ingest_response(persisted_invoice, locked_case, duplicate_document=False)
        complete_idempotency_key(db, claim_record_id, status_code=201, response_body=body)
        db.commit()
        return JSONResponse(status_code=201, content=body)
    except Exception:
        db.rollback()
        return JSONResponse(status_code=201, content=deterministic_body)


@router.get("/{invoice_id}", response_model=InvoiceDetailResponse)
def get_invoice(
    invoice_id: uuid.UUID,
    db: Annotated[Session, Depends(get_tenant_db)],
    principal: Annotated[AuthPrincipal, Depends(require_case_reader)],
) -> InvoiceDetailResponse:
    """Return a single invoice and its reconciliation case within the caller's tenant."""
    tenant_id = principal.tenant_id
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
