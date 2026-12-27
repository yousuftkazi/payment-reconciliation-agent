import uuid
from datetime import UTC, datetime

import pytest

import app.rules as rules_pkg
from app.rules.engine import evaluate_reconciliation
from app.rules.schemas import (
    DecisionStatus,
    InvoiceInput,
    PurchaseOrderInput,
    ReasonCode,
    ReconciliationContext,
    ReconciliationDecision,
    RuleId,
    VendorInput,
)

FIXED_TIME = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
TENANT_ID = "tenant_unit_001"


def _make_vendor(
    *,
    tenant_id: str = TENANT_ID,
    vendor_id: uuid.UUID | None = None,
    approved_iban: str = "DE00900100000000001001",
    default_currency: str = "EUR",
) -> VendorInput:
    return VendorInput(
        id=vendor_id or uuid.uuid4(),
        tenant_id=tenant_id,
        vendor_code="VEND-SAAS-001",
        name="Northstar Cloud Telemetry GmbH",
        approved_iban=approved_iban,
        default_currency=default_currency,
    )


def _make_po(
    vendor: VendorInput,
    *,
    tenant_id: str | None = None,
    po_number: str = "PO-2026-0001",
    amount_minor: object = 25_000,
    currency: str = "EUR",
) -> PurchaseOrderInput:
    return PurchaseOrderInput(
        id=uuid.uuid4(),
        tenant_id=tenant_id or vendor.tenant_id,
        vendor_id=vendor.id,
        po_number=po_number,
        amount_minor=amount_minor,
        currency=currency,
    )


def _make_invoice(
    *,
    tenant_id: str = TENANT_ID,
    vendor_id: uuid.UUID | None = None,
    invoice_number: str = "INV-NS-2026-1001",
    po_number_ref: str | None = "PO-2026-0001",
    amount_minor: object = 25_000,
    currency: str = "EUR",
    extracted_iban: str | None = "DE00900100000000001001",
) -> InvoiceInput:
    return InvoiceInput(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        vendor_id=vendor_id,
        invoice_number=invoice_number,
        po_number_ref=po_number_ref,
        amount_minor=amount_minor,
        currency=currency,
        extracted_iban=extracted_iban,
        document_hash="a" * 64,
    )


def test_exact_match_and_threshold_boundary() -> None:
    vendor = _make_vendor()
    po_at = _make_po(vendor, amount_minor=50_000)
    inv_at = _make_invoice(vendor_id=vendor.id, amount_minor=50_000)

    decision_at = evaluate_reconciliation(
        ReconciliationContext(invoice=inv_at, vendor=vendor, purchase_order=po_at),
        evaluated_at=FIXED_TIME,
    )
    assert decision_at.status == DecisionStatus.MATCHED
    assert decision_at.rule_id == RuleId.RULE_EXACT_MATCH
    assert decision_at.reason_code == ReasonCode.EXACT_MATCH
    assert decision_at.discrepancy_minor_units is None
    assert decision_at.discrepancy_currency is None
    assert decision_at.findings == []
    assert decision_at.evaluated_at == FIXED_TIME
    assert decision_at.source_refs == {
        "invoice_id": str(inv_at.id),
        "vendor_id": str(vendor.id),
        "purchase_order_id": str(po_at.id),
    }

    # One minor unit above threshold (500.01 EUR) routes to PENDING_APPROVAL
    po_over = _make_po(vendor, amount_minor=50_001)
    inv_over = _make_invoice(vendor_id=vendor.id, amount_minor=50_001)
    decision_over = evaluate_reconciliation(
        ReconciliationContext(invoice=inv_over, vendor=vendor, purchase_order=po_over),
        evaluated_at=FIXED_TIME,
    )
    assert decision_over.status == DecisionStatus.PENDING_APPROVAL
    assert decision_over.rule_id == RuleId.RULE_HIGH_VALUE_THRESHOLD
    assert decision_over.reason_code == ReasonCode.ABOVE_APPROVAL_THRESHOLD
    assert "500.01 EUR" in decision_over.explanation
    assert "500.00 EUR" in decision_over.explanation


def test_multi_decimal_currencies_jpy_and_bhd() -> None:
    # JPY (0 decimals): matching threshold currency
    vendor_jpy = _make_vendor(default_currency="JPY")
    po_jpy = _make_po(vendor_jpy, amount_minor=1_200, currency="JPY")
    inv_jpy = _make_invoice(vendor_id=vendor_jpy.id, amount_minor=1_500, currency="JPY")
    decision_jpy = evaluate_reconciliation(
        ReconciliationContext(
            invoice=inv_jpy,
            vendor=vendor_jpy,
            purchase_order=po_jpy,
            approval_threshold_minor=50_000,
            approval_threshold_currency="JPY",
        ),
        evaluated_at=FIXED_TIME,
    )
    assert decision_jpy.status == DecisionStatus.PENDING_APPROVAL
    assert decision_jpy.rule_id == RuleId.RULE_AMOUNT_MISMATCH
    assert decision_jpy.discrepancy_minor_units == 300
    assert decision_jpy.discrepancy_currency == "JPY"
    assert "+300 JPY" in decision_jpy.explanation

    # BHD (3 decimals): exact 1 fil difference (500.001 vs 500.000 BHD)
    vendor_bhd = _make_vendor(default_currency="BHD")
    po_bhd = _make_po(vendor_bhd, amount_minor=500_000, currency="BHD")
    inv_bhd = _make_invoice(vendor_id=vendor_bhd.id, amount_minor=500_001, currency="BHD")
    decision_bhd = evaluate_reconciliation(
        ReconciliationContext(
            invoice=inv_bhd,
            vendor=vendor_bhd,
            purchase_order=po_bhd,
            approval_threshold_minor=1_000_000,
            approval_threshold_currency="BHD",
        ),
        evaluated_at=FIXED_TIME,
    )
    assert decision_bhd.status == DecisionStatus.PENDING_APPROVAL
    assert decision_bhd.rule_id == RuleId.RULE_AMOUNT_MISMATCH
    assert decision_bhd.discrepancy_minor_units == 1
    assert decision_bhd.discrepancy_currency == "BHD"
    assert "500.001 BHD" in decision_bhd.explanation
    assert "500.000 BHD" in decision_bhd.explanation

    # Non-EUR exact PO match against default EUR threshold routes via FX_POLICY_REQUIRED
    inv_bhd_exact = _make_invoice(vendor_id=vendor_bhd.id, amount_minor=500_000, currency="BHD")
    decision_fx = evaluate_reconciliation(
        ReconciliationContext(
            invoice=inv_bhd_exact,
            vendor=vendor_bhd,
            purchase_order=po_bhd,
            approval_threshold_minor=50_000,
            approval_threshold_currency="EUR",
        ),
        evaluated_at=FIXED_TIME,
    )
    assert decision_fx.status == DecisionStatus.PENDING_APPROVAL
    assert decision_fx.rule_id == RuleId.RULE_HIGH_VALUE_THRESHOLD
    assert decision_fx.reason_code == ReasonCode.FX_POLICY_REQUIRED


@pytest.mark.parametrize(
    ("amount", "currency"),
    [
        (0, "EUR"),
        (-100, "EUR"),
        (12.34, "EUR"),
        (True, "EUR"),
        (1000, "ZZZ"),
        (1000, "eur"),
    ],
)
def test_invalid_financial_fields_rule_fires(amount: object, currency: str) -> None:
    vendor = _make_vendor()
    po = _make_po(vendor, amount_minor=1000, currency="EUR")
    inv = _make_invoice(vendor_id=vendor.id, amount_minor=amount, currency=currency)

    decision = evaluate_reconciliation(
        ReconciliationContext(invoice=inv, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_INVALID_FINANCIAL_FIELDS
    assert decision.reason_code == ReasonCode.INVALID_FINANCIAL_FIELDS
    assert decision.discrepancy_minor_units is None


def test_iban_normalization_and_mismatch_cases() -> None:
    vendor = _make_vendor(approved_iban="DE00900100000000001001")
    po = _make_po(vendor, amount_minor=10_000)

    # Whitespace/lowercase variation of the same IBAN matches
    inv_norm = _make_invoice(
        vendor_id=vendor.id,
        amount_minor=10_000,
        extracted_iban="  de00 9001 0000 0000 0010 01  ",
    )
    decision_ok = evaluate_reconciliation(
        ReconciliationContext(invoice=inv_norm, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision_ok.status == DecisionStatus.MATCHED

    # Missing IBAN triggers RULE_IBAN_MISMATCH
    inv_missing = _make_invoice(vendor_id=vendor.id, amount_minor=10_000, extracted_iban=None)
    decision_missing = evaluate_reconciliation(
        ReconciliationContext(invoice=inv_missing, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision_missing.status == DecisionStatus.PENDING_APPROVAL
    assert decision_missing.rule_id == RuleId.RULE_IBAN_MISMATCH
    assert decision_missing.reason_code == ReasonCode.IBAN_MISMATCH


def test_missing_vendor_and_po_lookup_rules() -> None:
    vendor = _make_vendor()
    inv_no_vendor = _make_invoice(vendor_id=None, po_number_ref=None)
    decision_v = evaluate_reconciliation(
        ReconciliationContext(invoice=inv_no_vendor, vendor=None, purchase_order=None),
        evaluated_at=FIXED_TIME,
    )
    assert decision_v.status == DecisionStatus.PENDING_APPROVAL
    assert decision_v.rule_id == RuleId.RULE_VENDOR_NOT_FOUND
    assert decision_v.reason_code == ReasonCode.VENDOR_NOT_FOUND
    assert [f.rule_id for f in decision_v.findings] == [
        RuleId.RULE_VENDOR_NOT_FOUND,
        RuleId.RULE_PO_NOT_FOUND,
    ]

    # Wrong-vendor PO rejected
    other_vendor = _make_vendor(approved_iban="FR0090030000000000000003001")
    wrong_po = _make_po(other_vendor, po_number="PO-2026-0001", amount_minor=25_000)
    inv_wrong_po = _make_invoice(vendor_id=vendor.id, po_number_ref="PO-2026-0001")
    decision_po = evaluate_reconciliation(
        ReconciliationContext(invoice=inv_wrong_po, vendor=vendor, purchase_order=wrong_po),
        evaluated_at=FIXED_TIME,
    )
    assert decision_po.status == DecisionStatus.PENDING_APPROVAL
    assert decision_po.rule_id == RuleId.RULE_PO_NOT_FOUND
    assert "purchase_order_id" not in decision_po.source_refs


def test_currency_mismatch_never_compares_amounts() -> None:
    vendor = _make_vendor()
    po = _make_po(vendor, amount_minor=42_000, currency="EUR")
    inv = _make_invoice(vendor_id=vendor.id, amount_minor=99_999, currency="USD")

    decision = evaluate_reconciliation(
        ReconciliationContext(invoice=inv, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_CURRENCY_MISMATCH
    assert decision.reason_code == ReasonCode.CURRENCY_MISMATCH
    assert decision.discrepancy_minor_units is None
    assert decision.discrepancy_currency is None
    assert [f.rule_id for f in decision.findings] == [RuleId.RULE_CURRENCY_MISMATCH]


def test_negative_amount_mismatch() -> None:
    vendor = _make_vendor()
    po = _make_po(vendor, amount_minor=20_000)
    inv = _make_invoice(vendor_id=vendor.id, amount_minor=17_500)

    decision = evaluate_reconciliation(
        ReconciliationContext(invoice=inv, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_AMOUNT_MISMATCH
    assert decision.discrepancy_minor_units == -2_500
    assert decision.discrepancy_currency == "EUR"
    assert "-25.00 EUR" in decision.explanation


def test_priority_order_iban_and_amount_mismatch() -> None:
    vendor = _make_vendor(approved_iban="DE00900100000000001001")
    po = _make_po(vendor, amount_minor=20_000)
    inv = _make_invoice(
        vendor_id=vendor.id,
        amount_minor=24_500,
        extracted_iban="DE00999988887777666655",
    )

    decision = evaluate_reconciliation(
        ReconciliationContext(invoice=inv, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_IBAN_MISMATCH
    assert decision.reason_code == ReasonCode.IBAN_MISMATCH
    assert decision.discrepancy_minor_units == 4_500
    assert decision.discrepancy_currency == "EUR"
    assert [f.rule_id for f in decision.findings] == [
        RuleId.RULE_IBAN_MISMATCH,
        RuleId.RULE_AMOUNT_MISMATCH,
    ]


def test_priority_order_duplicate_beats_iban_and_high_value() -> None:
    vendor = _make_vendor(approved_iban="DE00900100000000001001")
    po = _make_po(vendor, amount_minor=75_000)
    duplicate_id = uuid.uuid4()
    inv = _make_invoice(
        vendor_id=vendor.id,
        amount_minor=75_000,
        extracted_iban="FR0099998888777766665555001",
    )

    decision = evaluate_reconciliation(
        ReconciliationContext(
            invoice=inv,
            vendor=vendor,
            purchase_order=po,
            duplicate_invoice_id=duplicate_id,
        ),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_DUPLICATE_INVOICE
    assert decision.reason_code == ReasonCode.DUPLICATE_INVOICE
    assert decision.source_refs["duplicate_invoice_id"] == str(duplicate_id)
    assert [f.rule_id for f in decision.findings] == [
        RuleId.RULE_DUPLICATE_INVOICE,
        RuleId.RULE_IBAN_MISMATCH,
        RuleId.RULE_HIGH_VALUE_THRESHOLD,
    ]


def test_decision_schema_rejects_float_or_unpaired_discrepancy() -> None:
    with pytest.raises(TypeError):
        ReconciliationDecision(
            status=DecisionStatus.PENDING_APPROVAL,
            rule_id=RuleId.RULE_AMOUNT_MISMATCH,
            reason_code=ReasonCode.AMOUNT_MISMATCH,
            source_refs={"invoice_id": str(uuid.uuid4())},
            discrepancy_minor_units=12.5,  # type: ignore[arg-type]
            discrepancy_currency="EUR",
            explanation="invalid",
            evaluated_at=FIXED_TIME,
        )

    with pytest.raises(ValueError, match="must be set together"):
        ReconciliationDecision(
            status=DecisionStatus.PENDING_APPROVAL,
            rule_id=RuleId.RULE_AMOUNT_MISMATCH,
            reason_code=ReasonCode.AMOUNT_MISMATCH,
            source_refs={"invoice_id": str(uuid.uuid4())},
            discrepancy_minor_units=100,
            discrepancy_currency=None,
            explanation="invalid",
            evaluated_at=FIXED_TIME,
        )


def test_unlinked_vendor_and_invalid_vendor_po_rejected() -> None:
    vendor = _make_vendor()
    po = _make_po(vendor, po_number="PO-2026-0001", amount_minor=25_000)
    # Invoice has vendor_id=None even though a same-tenant VendorInput was passed
    inv = _make_invoice(vendor_id=None, po_number_ref="PO-2026-0001", amount_minor=25_000)

    decision = evaluate_reconciliation(
        ReconciliationContext(invoice=inv, vendor=vendor, purchase_order=po),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_VENDOR_NOT_FOUND
    assert [f.rule_id for f in decision.findings] == [
        RuleId.RULE_VENDOR_NOT_FOUND,
        RuleId.RULE_PO_NOT_FOUND,
    ]
    assert "purchase_order_id" not in decision.source_refs


def test_po_already_consumed_rule_fires() -> None:
    vendor = _make_vendor()
    po = _make_po(vendor, po_number="PO-2026-0001", amount_minor=25_000)
    inv = _make_invoice(vendor_id=vendor.id, po_number_ref="PO-2026-0001", amount_minor=25_000)
    consuming_id = uuid.uuid4()

    decision = evaluate_reconciliation(
        ReconciliationContext(
            invoice=inv,
            vendor=vendor,
            purchase_order=po,
            po_consumed_by_invoice_id=consuming_id,
        ),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_PO_ALREADY_CONSUMED
    assert decision.reason_code == ReasonCode.PO_ALREADY_CONSUMED
    assert decision.source_refs["consumed_by_invoice_id"] == str(consuming_id)
    assert decision.findings[0].status == DecisionStatus.PENDING_APPROVAL


def test_rules_package_exports_remain_db_free() -> None:
    assert "reconcile_invoice" not in rules_pkg.__all__
    assert "evaluate_reconciliation" in rules_pkg.__all__
    assert "ENGINE_VERSION" in rules_pkg.__all__


def test_suspicious_instructions_flag_blocks_exact_match() -> None:
    vendor = _make_vendor()
    po = _make_po(vendor, amount_minor=25_000)
    inv = _make_invoice(vendor_id=vendor.id, amount_minor=25_000)

    decision = evaluate_reconciliation(
        ReconciliationContext(
            invoice=inv,
            vendor=vendor,
            purchase_order=po,
            suspicious_instructions_detected=True,
        ),
        evaluated_at=FIXED_TIME,
    )
    assert decision.status == DecisionStatus.PENDING_APPROVAL
    assert decision.rule_id == RuleId.RULE_SUSPICIOUS_DOCUMENT_INSTRUCTIONS
    assert decision.reason_code == ReasonCode.SUSPICIOUS_INSTRUCTIONS_DETECTED
