from datetime import UTC, datetime
from typing import Any, Final

from app.core.currency import format_minor_units, validate_currency_code
from app.rules.schemas import (
    DecisionStatus,
    ReasonCode,
    ReconciliationContext,
    ReconciliationDecision,
    RuleFinding,
    RuleId,
)

ENGINE_VERSION: Final[str] = "rules-v1"


def _normalize_iban(iban: str | None) -> str:
    if not iban:
        return ""
    return "".join(iban.split()).upper()


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_currency_safe(code: Any) -> str | None:
    try:
        return validate_currency_code(code)
    except (TypeError, ValueError):
        return None


def _resolve_timestamp(evaluated_at: datetime | None) -> datetime:
    if evaluated_at is None:
        return datetime.now(UTC)
    if evaluated_at.tzinfo is None or evaluated_at.utcoffset() is None:
        raise ValueError("evaluated_at must be a timezone-aware datetime.")
    return evaluated_at.astimezone(UTC)


def evaluate_reconciliation(
    context: ReconciliationContext,
    *,
    evaluated_at: datetime | None = None,
) -> ReconciliationDecision:
    """Evaluate an invoice deterministically using strict priority ordering.

    Rule priority order (all applicable findings are collected in order):
      1. Financial field validation (positive integer minor units, valid ISO 4217 currency)
      2. Duplicate invoice detection
      3. Vendor existence and IBAN match verification
      4. Purchase order match (same tenant, verified vendor, and PO number)
         plus PO double-consumption check
      5. Currency match between invoice and purchase order
      6. Exact integer amount comparison (invoice - PO)
      7. Approval threshold check (no implicit FX conversion)
      8. Exact match
    """
    timestamp = _resolve_timestamp(evaluated_at)
    invoice = context.invoice
    vendor = context.vendor
    po = context.purchase_order

    vendor_valid = (
        invoice.vendor_id is not None
        and vendor is not None
        and vendor.tenant_id == invoice.tenant_id
        and vendor.id == invoice.vendor_id
    )
    po_ref = invoice.po_number_ref.strip() if invoice.po_number_ref else ""
    po_valid_match = (
        vendor_valid
        and vendor is not None
        and bool(po_ref)
        and po is not None
        and po.tenant_id == invoice.tenant_id
        and po.vendor_id == vendor.id
        and po.po_number == po_ref
    )
    duplicate_id = (
        context.duplicate_invoice_id
        if context.duplicate_invoice_id is not None and context.duplicate_invoice_id != invoice.id
        else None
    )
    po_consumed_by_id = (
        context.po_consumed_by_invoice_id
        if (
            context.po_consumed_by_invoice_id is not None
            and context.po_consumed_by_invoice_id != invoice.id
        )
        else None
    )

    source_refs: dict[str, str] = {"invoice_id": str(invoice.id)}
    if vendor_valid and vendor is not None:
        source_refs["vendor_id"] = str(vendor.id)
    elif invoice.vendor_id is not None:
        source_refs["vendor_id"] = str(invoice.vendor_id)
    if po_valid_match and po is not None:
        source_refs["purchase_order_id"] = str(po.id)
    if duplicate_id is not None:
        source_refs["duplicate_invoice_id"] = str(duplicate_id)
    if po_valid_match and po_consumed_by_id is not None:
        source_refs["consumed_by_invoice_id"] = str(po_consumed_by_id)

    findings: list[RuleFinding] = []

    # 1. Financial field validation
    field_errors: list[str] = []
    if not _is_positive_int(invoice.amount_minor):
        field_errors.append(
            f"invoice.amount_minor must be a positive integer, got {invoice.amount_minor!r}"
        )
    inv_currency = _validate_currency_safe(invoice.currency)
    if inv_currency is None:
        field_errors.append(
            f"invoice.currency is not a supported ISO 4217 code: {invoice.currency!r}"
        )

    if not _is_positive_int(context.approval_threshold_minor):
        field_errors.append(
            "approval_threshold_minor must be a positive integer, "
            f"got {context.approval_threshold_minor!r}"
        )
    threshold_currency = _validate_currency_safe(context.approval_threshold_currency)
    if threshold_currency is None:
        field_errors.append(
            "approval_threshold_currency is not a supported ISO 4217 code: "
            f"{context.approval_threshold_currency!r}"
        )

    po_currency: str | None = None
    if po is not None:
        if not _is_positive_int(po.amount_minor):
            field_errors.append(
                f"purchase_order.amount_minor must be a positive integer, got {po.amount_minor!r}"
            )
        po_currency = _validate_currency_safe(po.currency)
        if po_currency is None:
            field_errors.append(
                f"purchase_order.currency is not a supported ISO 4217 code: {po.currency!r}"
            )

    financial_fields_valid = not field_errors
    if field_errors:
        findings.append(
            RuleFinding(
                rule_id=RuleId.RULE_INVALID_FINANCIAL_FIELDS,
                reason_code=ReasonCode.INVALID_FINANCIAL_FIELDS,
                explanation=f"Invalid financial fields detected: {'; '.join(field_errors)}.",
            )
        )

    # 2. Duplicate invoice detection
    if duplicate_id is not None:
        findings.append(
            RuleFinding(
                rule_id=RuleId.RULE_DUPLICATE_INVOICE,
                reason_code=ReasonCode.DUPLICATE_INVOICE,
                explanation=(
                    f"Duplicate invoice number {invoice.invoice_number!r} matches earlier "
                    f"invoice {duplicate_id} for the same tenant and vendor."
                ),
            )
        )

    # 3. Vendor / bank-detail verification
    if not vendor_valid or vendor is None:
        findings.append(
            RuleFinding(
                rule_id=RuleId.RULE_VENDOR_NOT_FOUND,
                reason_code=ReasonCode.VENDOR_NOT_FOUND,
                explanation="Vendor record could not be verified for this tenant and invoice.",
            )
        )
    else:
        extracted_norm = _normalize_iban(invoice.extracted_iban)
        approved_norm = _normalize_iban(vendor.approved_iban)
        if not extracted_norm:
            findings.append(
                RuleFinding(
                    rule_id=RuleId.RULE_IBAN_MISMATCH,
                    reason_code=ReasonCode.IBAN_MISMATCH,
                    explanation=(
                        f"Invoice is missing bank IBAN details for vendor {vendor.vendor_code!r}."
                    ),
                )
            )
        elif extracted_norm != approved_norm:
            findings.append(
                RuleFinding(
                    rule_id=RuleId.RULE_IBAN_MISMATCH,
                    reason_code=ReasonCode.IBAN_MISMATCH,
                    explanation=(
                        f"Invoice IBAN does not match approved IBAN on file for vendor "
                        f"{vendor.vendor_code!r}."
                    ),
                )
            )

    # 4. Purchase order lookup & double-consumption guard
    if not po_valid_match or po is None:
        if not po_ref:
            po_msg = "Invoice does not include a purchase order reference."
        else:
            po_msg = f"Purchase order {po_ref!r} was not found for this tenant and vendor."
        findings.append(
            RuleFinding(
                rule_id=RuleId.RULE_PO_NOT_FOUND,
                reason_code=ReasonCode.PO_NOT_FOUND,
                explanation=po_msg,
            )
        )
    elif po_consumed_by_id is not None:
        findings.append(
            RuleFinding(
                rule_id=RuleId.RULE_PO_ALREADY_CONSUMED,
                reason_code=ReasonCode.PO_ALREADY_CONSUMED,
                explanation=(
                    f"Purchase order {po.po_number!r} is already consumed by "
                    f"invoice {po_consumed_by_id}."
                ),
            )
        )

    # 5. Currency match & 6. Amount comparison
    currency_mismatch = False
    if financial_fields_valid and po_valid_match and po is not None:
        if inv_currency is None or po_currency is None:
            raise RuntimeError("Validated currencies must not be None.")
        if inv_currency != po_currency:
            currency_mismatch = True
            findings.append(
                RuleFinding(
                    rule_id=RuleId.RULE_CURRENCY_MISMATCH,
                    reason_code=ReasonCode.CURRENCY_MISMATCH,
                    explanation=(
                        f"Invoice currency {inv_currency} does not match purchase order "
                        f"{po.po_number!r} currency {po_currency}; no implicit FX conversion "
                        "is allowed."
                    ),
                )
            )
        else:
            discrepancy: int = invoice.amount_minor - po.amount_minor
            if discrepancy != 0:
                sign = "+" if discrepancy > 0 else ""
                findings.append(
                    RuleFinding(
                        rule_id=RuleId.RULE_AMOUNT_MISMATCH,
                        reason_code=ReasonCode.AMOUNT_MISMATCH,
                        explanation=(
                            "Invoice amount "
                            f"{format_minor_units(invoice.amount_minor, inv_currency)} "
                            f"differs from PO {po.po_number!r} amount "
                            f"{format_minor_units(po.amount_minor, po_currency)} by "
                            f"{sign}{format_minor_units(discrepancy, inv_currency)}."
                        ),
                        discrepancy_minor_units=discrepancy,
                        discrepancy_currency=inv_currency,
                    )
                )

    # 7. Configurable threshold check (no implicit FX conversion)
    if financial_fields_valid and not currency_mismatch:
        if inv_currency is None or threshold_currency is None:
            raise RuntimeError("Validated invoice and threshold currencies must not be None.")
        if inv_currency != threshold_currency:
            findings.append(
                RuleFinding(
                    rule_id=RuleId.RULE_HIGH_VALUE_THRESHOLD,
                    reason_code=ReasonCode.FX_POLICY_REQUIRED,
                    explanation=(
                        f"Invoice currency {inv_currency} differs from approval threshold "
                        f"currency {threshold_currency}; manual approval required without "
                        "an explicit FX policy."
                    ),
                )
            )
        elif invoice.amount_minor > context.approval_threshold_minor:
            threshold_fmt = format_minor_units(
                context.approval_threshold_minor, threshold_currency
            )
            findings.append(
                RuleFinding(
                    rule_id=RuleId.RULE_HIGH_VALUE_THRESHOLD,
                    reason_code=ReasonCode.ABOVE_APPROVAL_THRESHOLD,
                    explanation=(
                        f"Invoice amount {format_minor_units(invoice.amount_minor, inv_currency)} "
                        f"exceeds approval threshold {threshold_fmt}."
                    ),
                )
            )

    # 7b. Suspicious document instructions (prompt-injection guardrail)
    if context.suspicious_instructions_detected:
        findings.append(
            RuleFinding(
                rule_id=RuleId.RULE_SUSPICIOUS_DOCUMENT_INSTRUCTIONS,
                reason_code=ReasonCode.SUSPICIOUS_INSTRUCTIONS_DETECTED,
                explanation=(
                    "Document contains suspicious override or prompt-injection "
                    "instructions and requires manual approval."
                ),
            )
        )

    # 8. Exact match when no findings fired
    if not findings:
        if inv_currency is None or po is None:
            raise RuntimeError("Exact match requires validated currency and purchase order.")
        return ReconciliationDecision(
            status=DecisionStatus.MATCHED,
            rule_id=RuleId.RULE_EXACT_MATCH,
            reason_code=ReasonCode.EXACT_MATCH,
            source_refs=source_refs,
            discrepancy_minor_units=None,
            discrepancy_currency=None,
            explanation=(
                f"Invoice {invoice.invoice_number!r} exactly matches PO {po.po_number!r} "
                f"for {format_minor_units(invoice.amount_minor, inv_currency)} "
                "with verified vendor IBAN within approval threshold."
            ),
            evaluated_at=timestamp,
            findings=[],
        )

    primary = findings[0]
    discrepancy_minor_units = primary.discrepancy_minor_units
    discrepancy_currency = primary.discrepancy_currency
    if discrepancy_minor_units is None:
        for finding in findings:
            if finding.rule_id == RuleId.RULE_AMOUNT_MISMATCH:
                discrepancy_minor_units = finding.discrepancy_minor_units
                discrepancy_currency = finding.discrepancy_currency
                break

    return ReconciliationDecision(
        status=DecisionStatus.PENDING_APPROVAL,
        rule_id=primary.rule_id,
        reason_code=primary.reason_code,
        source_refs=source_refs,
        discrepancy_minor_units=discrepancy_minor_units,
        discrepancy_currency=discrepancy_currency,
        explanation=primary.explanation,
        evaluated_at=timestamp,
        findings=findings,
    )
