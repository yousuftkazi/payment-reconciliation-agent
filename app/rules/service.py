import uuid
from typing import Final

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from app.rules.engine import evaluate_reconciliation
from app.rules.schemas import (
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
AUDIT_EVENT_TYPE_EVALUATED: Final[str] = "RECONCILIATION_EVALUATED"
AUDIT_ACTOR_TYPE_SYSTEM: Final[str] = "SYSTEM"
AUDIT_ACTOR_ID_ENGINE: Final[str] = "deterministic_rules_engine"


class InvoiceNotFoundError(LookupError):
    """Raised when an invoice does not exist within the specified tenant."""


class ImmutableCaseDecisionError(ValueError):
    """Raised when attempting to re-evaluate an already APPROVED or REJECTED case."""


def _find_prior_duplicate_invoice_id(
    session: Session,
    tenant_id: str,
    invoice: Invoice,
    existing_case: ReconciliationCase | None,
) -> uuid.UUID | None:
    if invoice.vendor_id is None:
        return None

    if existing_case is None:
        prior_condition = or_(
            Invoice.created_at < invoice.created_at,
            ReconciliationCase.id.is_not(None),
        )
    else:
        prior_condition = or_(
            Invoice.created_at < invoice.created_at,
            and_(
                ReconciliationCase.id.is_not(None),
                ReconciliationCase.id != existing_case.id,
                ReconciliationCase.reason_code != ReasonCode.DUPLICATE_INVOICE.value,
                ReconciliationCase.created_at <= existing_case.created_at,
            ),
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
            Invoice.invoice_number == invoice.invoice_number,
            Invoice.id != invoice.id,
            prior_condition,
        )
        .order_by(
            Invoice.created_at.asc(),
            ReconciliationCase.created_at.asc().nulls_last(),
            Invoice.id.asc(),
        )
        .limit(1)
    )
    return session.scalar(stmt)


def reconcile_invoice(
    session: Session,
    tenant_id: str,
    invoice_id: uuid.UUID,
    *,
    approval_threshold_minor: int | None = None,
    approval_threshold_currency: str | None = None,
) -> ReconciliationDecision:
    """Evaluate and persist a reconciliation decision atomically inside one transaction.

    Strictly scopes all lookups by tenant_id, protects immutable APPROVED/REJECTED human
    decisions, and appends an immutable RECONCILIATION_EVALUATED audit event.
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

    tx = session.begin_nested() if session.in_transaction() else session.begin()
    with tx:
        invoice = session.scalar(
            select(Invoice).where(
                Invoice.tenant_id == normalized_tenant_id,
                Invoice.id == invoice_id,
            )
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
        if existing_case is not None and existing_case.status in FINAL_CASE_STATUSES:
            raise ImmutableCaseDecisionError(
                f"Reconciliation case {existing_case.id} is already finalized with status "
                f"{existing_case.status.value} and cannot be re-evaluated."
            )

        vendor: Vendor | None = None
        if invoice.vendor_id is not None:
            vendor = session.scalar(
                select(Vendor).where(
                    Vendor.tenant_id == normalized_tenant_id,
                    Vendor.id == invoice.vendor_id,
                )
            )

        po: PurchaseOrder | None = None
        po_ref = invoice.po_number_ref.strip() if invoice.po_number_ref else ""
        if vendor is not None and po_ref:
            po = session.scalar(
                select(PurchaseOrder).where(
                    PurchaseOrder.tenant_id == normalized_tenant_id,
                    PurchaseOrder.vendor_id == vendor.id,
                    PurchaseOrder.po_number == po_ref,
                )
            )

        duplicate_invoice_id = _find_prior_duplicate_invoice_id(
            session, normalized_tenant_id, invoice, existing_case
        )

        previous_status = existing_case.status.value if existing_case is not None else None
        if existing_case is None:
            case = ReconciliationCase(
                tenant_id=normalized_tenant_id,
                invoice_id=invoice.id,
                status=ReconciliationStatus.RECEIVED,
            )
            session.add(case)
            session.flush()
        else:
            case = existing_case

        case.status = ReconciliationStatus.ANALYZED
        session.flush()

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
            approval_threshold_minor=threshold_minor,
            approval_threshold_currency=threshold_currency,
        )

        decision = evaluate_reconciliation(context)

        case.purchase_order_id = po.id if po is not None else None
        case.status = ReconciliationStatus(decision.status.value)
        case.rule_id = decision.rule_id.value
        case.reason_code = decision.reason_code.value
        case.discrepancy_minor_units = decision.discrepancy_minor_units
        case.discrepancy_currency = decision.discrepancy_currency
        case.source_refs = decision.source_refs
        case.rule_findings = [finding.model_dump(mode="json") for finding in decision.findings]
        case.explanation = decision.explanation
        session.flush()

        audit_payload = {
            **decision.model_dump(mode="json"),
            "previous_status": previous_status,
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
        session.flush()

    return decision
