import uuid
from typing import Final

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.telemetry import trace_reconciliation_evaluation
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from app.rules.engine import ENGINE_VERSION, evaluate_reconciliation
from app.rules.schemas import (
    DecisionStatus,
    InvoiceInput,
    PurchaseOrderInput,
    ReasonCode,
    ReconciliationContext,
    ReconciliationDecision,
    VendorInput,
)

FINAL_CASE_STATUSES: Final[frozenset[ReconciliationStatus]] = frozenset(
    {ReconciliationStatus.APPROVED, ReconciliationStatus.REJECTED}
)
LOCKED_CASE_STATUSES: Final[frozenset[ReconciliationStatus]] = frozenset(
    {
        ReconciliationStatus.PENDING_APPROVAL,
        ReconciliationStatus.APPROVED,
        ReconciliationStatus.REJECTED,
    }
)
CONSUMING_PO_STATUSES: Final[tuple[ReconciliationStatus, ...]] = (
    ReconciliationStatus.MATCHED,
    ReconciliationStatus.APPROVED,
)
AUDIT_EVENT_TYPE_EVALUATED: Final[str] = "RECONCILIATION_EVALUATED"
AUDIT_ACTOR_TYPE_SYSTEM: Final[str] = "SYSTEM"
AUDIT_ACTOR_ID_ENGINE: Final[str] = "deterministic_rules_engine"


class InvoiceNotFoundError(LookupError):
    """Raised when an invoice does not exist within the specified tenant."""


class ImmutableCaseDecisionError(ValueError):
    """Raised when re-evaluating a PENDING_APPROVAL, APPROVED, or REJECTED case."""


def _find_prior_duplicate_invoice_id(
    session: Session,
    tenant_id: str,
    invoice: Invoice,
    existing_case: ReconciliationCase | None,
) -> uuid.UUID | None:
    if invoice.vendor_id is None:
        return None

    normalized_number = invoice.invoice_number.strip().upper()
    non_dup_case = and_(
        ReconciliationCase.status != ReconciliationStatus.REJECTED,
        ReconciliationCase.reason_code != ReasonCode.DUPLICATE_INVOICE.value,
    )
    earlier_non_dup_invoice = and_(
        Invoice.created_at < invoice.created_at,
        or_(ReconciliationCase.id.is_(None), non_dup_case),
    )

    if existing_case is None:
        valid_prior_case = and_(ReconciliationCase.id.is_not(None), non_dup_case)
    else:
        valid_prior_case = and_(
            ReconciliationCase.id.is_not(None),
            ReconciliationCase.id != existing_case.id,
            non_dup_case,
            ReconciliationCase.created_at <= existing_case.created_at,
        )

    stmt = (
        select(Invoice.id)
        .outerjoin(
            ReconciliationCase,
            and_(
                ReconciliationCase.tenant_id == tenant_id,
                ReconciliationCase.invoice_id == Invoice.id,
            ),
        )
        .where(
            Invoice.tenant_id == tenant_id,
            Invoice.vendor_id == invoice.vendor_id,
            func.upper(func.btrim(Invoice.invoice_number)) == normalized_number,
            Invoice.id != invoice.id,
            or_(earlier_non_dup_invoice, valid_prior_case),
        )
        .order_by(Invoice.created_at.asc(), Invoice.id.asc())
        .limit(1)
    )
    return session.scalar(stmt)


def find_po_consuming_invoice_id(
    session: Session,
    tenant_id: str,
    purchase_order_id: uuid.UUID,
    current_invoice_id: uuid.UUID,
) -> uuid.UUID | None:
    stmt = (
        select(ReconciliationCase.invoice_id)
        .where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.purchase_order_id == purchase_order_id,
            ReconciliationCase.invoice_id != current_invoice_id,
            ReconciliationCase.status.in_(CONSUMING_PO_STATUSES),
        )
        .order_by(ReconciliationCase.created_at.asc(), ReconciliationCase.id.asc())
        .limit(1)
    )
    return session.scalar(stmt)


_find_po_consuming_invoice_id = find_po_consuming_invoice_id


def _build_lifecycle_transitions(
    is_new_case: bool,
    decision_status: DecisionStatus,
) -> list[str]:
    prefix = ["RECEIVED", "ANALYZED"] if is_new_case else ["ANALYZED"]
    if decision_status == DecisionStatus.PENDING_APPROVAL:
        return [*prefix, ReconciliationStatus.EXCEPTION.value, decision_status.value]
    return [*prefix, decision_status.value]


def reconcile_invoice(
    session: Session,
    tenant_id: str,
    invoice_id: uuid.UUID,
    *,
    approval_threshold_minor: int | None = None,
    approval_threshold_currency: str | None = None,
    suspicious_instructions_detected: bool = False,
    commit: bool = True,
) -> ReconciliationDecision:
    """Evaluate and durably persist a reconciliation decision in one transaction.

    Transaction contract: When ``commit=True`` (default), this function owns the
    commit boundary — it explicitly commits on success and rolls back on any
    error, even if a prior SELECT on ``session`` triggered SQLAlchemy 2.x
    autobegin. When ``commit=False``, it only flushes so callers (such as
    atomic HTTP ingestion) can commit or roll back everything together.

    Security contract: ``approval_threshold_minor`` and ``approval_threshold_currency``
    are internal/test-only overrides. Phase 3+ HTTP endpoints, MCP tools, and LLM
    callers MUST NOT expose or forward caller-supplied threshold overrides.

    Immutability contract: Cases already in PENDING_APPROVAL, APPROVED, or REJECTED
    cannot be automatically re-evaluated (prevents silent downgrades without human
    approval).
    """
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string.")
    normalized_tenant_id = tenant_id.strip()

    settings = get_settings()
    threshold_minor = (
        approval_threshold_minor
        if approval_threshold_minor is not None
        else settings.approval_threshold_minor
    )
    threshold_currency = (
        approval_threshold_currency
        if approval_threshold_currency is not None
        else settings.approval_threshold_currency
    )

    with trace_reconciliation_evaluation(normalized_tenant_id) as eval_trace:
        try:
            invoice = session.scalar(
                select(Invoice)
                .where(
                    Invoice.tenant_id == normalized_tenant_id,
                    Invoice.id == invoice_id,
                )
                .with_for_update()
            )
            if invoice is None:
                raise InvoiceNotFoundError(
                    f"Invoice {invoice_id} not found for tenant {normalized_tenant_id!r}."
                )

            existing_case = session.scalar(
                select(ReconciliationCase)
                .where(
                    ReconciliationCase.tenant_id == normalized_tenant_id,
                    ReconciliationCase.invoice_id == invoice.id,
                )
                .with_for_update()
            )
            if existing_case is not None and existing_case.status in LOCKED_CASE_STATUSES:
                raise ImmutableCaseDecisionError(
                    f"Reconciliation case {existing_case.id} is locked with status "
                    f"{existing_case.status.value} and cannot be automatically re-evaluated."
                )

            vendor: Vendor | None = None
            if invoice.vendor_id is not None:
                # Lock vendor row to serialize concurrent duplicate-invoice checks per vendor.
                vendor = session.scalar(
                    select(Vendor)
                    .where(
                        Vendor.tenant_id == normalized_tenant_id,
                        Vendor.id == invoice.vendor_id,
                    )
                    .with_for_update()
                )

            po: PurchaseOrder | None = None
            po_ref = invoice.po_number_ref.strip() if invoice.po_number_ref else ""
            if vendor is not None and po_ref:
                # Lock PO row to serialize concurrent PO double-consumption checks.
                po = session.scalar(
                    select(PurchaseOrder)
                    .where(
                        PurchaseOrder.tenant_id == normalized_tenant_id,
                        PurchaseOrder.vendor_id == vendor.id,
                        PurchaseOrder.po_number == po_ref,
                    )
                    .with_for_update()
                )

            duplicate_invoice_id = _find_prior_duplicate_invoice_id(
                session, normalized_tenant_id, invoice, existing_case
            )
            po_consumed_by_invoice_id = (
                _find_po_consuming_invoice_id(session, normalized_tenant_id, po.id, invoice.id)
                if po is not None
                else None
            )

            context = ReconciliationContext(
                invoice=InvoiceInput(
                    id=invoice.id,
                    tenant_id=invoice.tenant_id,
                    vendor_id=invoice.vendor_id,
                    invoice_number=invoice.invoice_number,
                    po_number_ref=invoice.po_number_ref,
                    amount_minor=invoice.amount_minor,
                    currency=invoice.currency,
                    extracted_iban=invoice.extracted_iban,
                    document_hash=invoice.document_hash,
                ),
                vendor=(
                    VendorInput(
                        id=vendor.id,
                        tenant_id=vendor.tenant_id,
                        vendor_code=vendor.vendor_code,
                        name=vendor.name,
                        approved_iban=vendor.approved_iban,
                        default_currency=vendor.default_currency,
                    )
                    if vendor is not None
                    else None
                ),
                purchase_order=(
                    PurchaseOrderInput(
                        id=po.id,
                        tenant_id=po.tenant_id,
                        vendor_id=po.vendor_id,
                        po_number=po.po_number,
                        amount_minor=po.amount_minor,
                        currency=po.currency,
                    )
                    if po is not None
                    else None
                ),
                duplicate_invoice_id=duplicate_invoice_id,
                po_consumed_by_invoice_id=po_consumed_by_invoice_id,
                suspicious_instructions_detected=suspicious_instructions_detected,
                approval_threshold_minor=threshold_minor,
                approval_threshold_currency=threshold_currency,
            )

            decision = evaluate_reconciliation(context)
            eval_trace.record_decision(
                status=decision.status.value,
                rule_id=decision.rule_id.value,
                reason_code=decision.reason_code.value,
            )

            is_new_case = existing_case is None
            previous_status = existing_case.status.value if existing_case is not None else None
            lifecycle_transitions = _build_lifecycle_transitions(is_new_case, decision.status)

            if existing_case is None:
                case = ReconciliationCase(
                    tenant_id=normalized_tenant_id,
                    invoice_id=invoice.id,
                )
                session.add(case)
            else:
                case = existing_case

            case.purchase_order_id = po.id if po is not None else None
            case.status = ReconciliationStatus(decision.status.value)
            case.rule_id = decision.rule_id.value
            case.reason_code = decision.reason_code.value
            case.discrepancy_minor_units = decision.discrepancy_minor_units
            case.discrepancy_currency = decision.discrepancy_currency
            case.source_refs = decision.source_refs
            case.rule_findings = [
                finding.model_dump(mode="json") for finding in decision.findings
            ]
            case.explanation = decision.explanation
            session.flush()

            audit_payload = {
                **decision.model_dump(mode="json"),
                "engine_version": ENGINE_VERSION,
                "previous_status": previous_status,
                "lifecycle_transitions": lifecycle_transitions,
            }
            session.add(
                AuditEvent(
                    tenant_id=normalized_tenant_id,
                    entity_type="reconciliation_case",
                    entity_id=case.id,
                    event_type=AUDIT_EVENT_TYPE_EVALUATED,
                    actor_type=AUDIT_ACTOR_TYPE_SYSTEM,
                    actor_id=AUDIT_ACTOR_ID_ENGINE,
                    document_hash=invoice.document_hash,
                    payload=audit_payload,
                )
            )
            if commit:
                session.commit()
            else:
                session.flush()
        except Exception:
            if commit:
                session.rollback()
            raise

    return decision
