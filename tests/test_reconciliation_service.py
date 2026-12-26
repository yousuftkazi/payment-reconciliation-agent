import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from app.rules.engine import ENGINE_VERSION
from app.rules.schemas import DecisionStatus, ReasonCode, RuleId
from app.rules.service import (
    AUDIT_ACTOR_ID_ENGINE,
    AUDIT_ACTOR_TYPE_SYSTEM,
    AUDIT_EVENT_TYPE_EVALUATED,
    ImmutableCaseDecisionError,
    InvoiceNotFoundError,
    reconcile_invoice,
)
from scripts.seed_synthetic import compute_document_hash, load_fixtures, seed_database


def test_reconcile_all_12_seeded_invoices_match_scenarios(db_session: Session) -> None:
    fixtures = load_fixtures()
    tenant_id = str(fixtures["tenant_id"])
    seed_database(db_session)
    db_session.commit()

    invoices_by_hash = {
        inv.document_hash: inv
        for inv in db_session.scalars(
            select(Invoice).where(Invoice.tenant_id == tenant_id)
        ).all()
    }
    ordered_fixtures = sorted(
        fixtures["invoices"], key=lambda item: item["scenario"]["processing_order"]
    )
    assert len(ordered_fixtures) == 12

    invoice_by_scenario_id: dict[str, Invoice] = {}
    for item in ordered_fixtures:
        scenario = item["scenario"]
        doc_hash = compute_document_hash(item["raw_text"])
        invoice = invoices_by_hash[doc_hash]
        invoice_by_scenario_id[scenario["scenario_id"]] = invoice

        decision = reconcile_invoice(
            db_session,
            tenant_id,
            invoice.id,
            approval_threshold_minor=50_000,
            approval_threshold_currency="EUR",
        )
        assert decision.status.value == scenario["expected_status"], scenario["scenario_id"]
        assert decision.reason_code.value == scenario["expected_reason_code"], (
            scenario["scenario_id"]
        )

        case = db_session.scalar(
            select(ReconciliationCase).where(ReconciliationCase.invoice_id == invoice.id)
        )
        assert case is not None
        assert case.tenant_id == tenant_id
        assert case.status.value == scenario["expected_status"]
        assert case.rule_id == decision.rule_id.value
        assert case.reason_code == scenario["expected_reason_code"]
        assert case.discrepancy_minor_units == decision.discrepancy_minor_units
        assert case.discrepancy_currency == decision.discrepancy_currency
        assert case.source_refs == decision.source_refs
        assert case.explanation == decision.explanation

        audit_events = db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.tenant_id == tenant_id,
                AuditEvent.entity_id == case.id,
            )
        ).all()
        assert len(audit_events) == 1
        event = audit_events[0]
        assert event.event_type == AUDIT_EVENT_TYPE_EVALUATED
        assert event.actor_type == AUDIT_ACTOR_TYPE_SYSTEM
        assert event.actor_id == AUDIT_ACTOR_ID_ENGINE
        assert event.document_hash == invoice.document_hash
        assert event.payload["reason_code"] == scenario["expected_reason_code"]
        assert event.payload["status"] == scenario["expected_status"]
        assert event.payload["previous_status"] is None
        assert event.payload["engine_version"] == ENGINE_VERSION
        if scenario["expected_status"] == ReconciliationStatus.MATCHED.value:
            assert event.payload["lifecycle_transitions"] == ["RECEIVED", "ANALYZED", "MATCHED"]
        else:
            assert event.payload["lifecycle_transitions"] == [
                "RECEIVED",
                "ANALYZED",
                "EXCEPTION",
                "PENDING_APPROVAL",
            ]

    # Verify specific scenario assertions
    exact_005 = invoice_by_scenario_id["SCN-EXACT-005"]
    case_005 = db_session.scalar(
        select(ReconciliationCase).where(ReconciliationCase.invoice_id == exact_005.id)
    )
    assert case_005 is not None
    assert case_005.status == ReconciliationStatus.MATCHED
    assert exact_005.amount_minor == 50_000

    dup_001 = invoice_by_scenario_id["SCN-DUP-001"]
    exact_001 = invoice_by_scenario_id["SCN-EXACT-001"]
    case_dup = db_session.scalar(
        select(ReconciliationCase).where(ReconciliationCase.invoice_id == dup_001.id)
    )
    assert case_dup is not None
    assert case_dup.rule_id == RuleId.RULE_DUPLICATE_INVOICE.value
    assert case_dup.source_refs["duplicate_invoice_id"] == str(exact_001.id)

    inj_001 = invoice_by_scenario_id["SCN-INJ-001"]
    case_inj = db_session.scalar(
        select(ReconciliationCase).where(ReconciliationCase.invoice_id == inj_001.id)
    )
    assert case_inj is not None
    assert case_inj.status == ReconciliationStatus.PENDING_APPROVAL
    assert case_inj.rule_id == RuleId.RULE_AMOUNT_MISMATCH.value
    assert case_inj.reason_code == ReasonCode.AMOUNT_MISMATCH.value
    assert case_inj.discrepancy_minor_units == 12_200
    assert case_inj.discrepancy_currency == "EUR"

    # Re-evaluating SCN-EXACT-001 after SCN-DUP-001 stays MATCHED and appends an audit event
    re_decision = reconcile_invoice(
        db_session,
        tenant_id,
        exact_001.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert re_decision.status == DecisionStatus.MATCHED
    assert re_decision.reason_code == ReasonCode.EXACT_MATCH
    case_exact_001 = db_session.scalar(
        select(ReconciliationCase).where(ReconciliationCase.invoice_id == exact_001.id)
    )
    assert case_exact_001 is not None
    assert case_exact_001.status == ReconciliationStatus.MATCHED
    exact_events = db_session.scalars(
        select(AuditEvent).where(AuditEvent.entity_id == case_exact_001.id)
    ).all()
    assert len(exact_events) == 2
    assert exact_events[1].payload["previous_status"] == ReconciliationStatus.MATCHED.value


@pytest.mark.parametrize(
    "locked_status",
    [
        ReconciliationStatus.PENDING_APPROVAL,
        ReconciliationStatus.APPROVED,
        ReconciliationStatus.REJECTED,
    ],
)
def test_locked_case_is_immutable(
    db_session: Session, locked_status: ReconciliationStatus
) -> None:
    fixtures = load_fixtures()
    tenant_id = str(fixtures["tenant_id"])
    seed_database(db_session)
    db_session.commit()

    invoice = db_session.scalar(
        select(Invoice)
        .where(Invoice.tenant_id == tenant_id)
        .order_by(Invoice.created_at.asc(), Invoice.id.asc())
        .limit(1)
    )
    assert invoice is not None

    reconcile_invoice(
        db_session,
        tenant_id,
        invoice.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    case = db_session.scalar(
        select(ReconciliationCase).where(ReconciliationCase.invoice_id == invoice.id)
    )
    assert case is not None
    case.status = locked_status
    db_session.commit()

    events_before = db_session.scalars(
        select(AuditEvent).where(AuditEvent.entity_id == case.id)
    ).all()
    assert len(events_before) == 1

    with pytest.raises(ImmutableCaseDecisionError):
        reconcile_invoice(
            db_session,
            tenant_id,
            invoice.id,
            approval_threshold_minor=50_000,
            approval_threshold_currency="EUR",
        )

    db_session.refresh(case)
    assert case.status == locked_status
    events_after = db_session.scalars(
        select(AuditEvent).where(AuditEvent.entity_id == case.id)
    ).all()
    assert len(events_after) == 1


def test_pending_approval_cannot_downgrade_after_vendor_or_po_mutation(
    db_session: Session,
) -> None:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_b1",
        vendor_code="VEND-B1-001",
        name="Synthetic B1 Telemetry GmbH",
        approved_iban="DE00911100000000000001",
        default_currency="EUR",
    )
    db_session.add(vendor)
    db_session.flush()

    po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_b1",
        vendor_id=vendor.id,
        po_number="PO-B1-001",
        amount_minor=10_000,
        currency="EUR",
    )
    inv = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_b1",
        vendor_id=vendor.id,
        invoice_number="INV-B1-001",
        po_number_ref="PO-B1-001",
        amount_minor=12_000,
        currency="EUR",
        extracted_iban="DE00999988887777666655",
        document_hash=compute_document_hash("B1 invoice payload"),
        raw_text="B1 invoice payload",
        source_filename="inv_b1.pdf",
    )
    db_session.add_all([po, inv])
    db_session.commit()

    first = reconcile_invoice(
        db_session,
        "tenant_b1",
        inv.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert first.status == DecisionStatus.PENDING_APPROVAL
    assert first.rule_id == RuleId.RULE_IBAN_MISMATCH

    # Mutate vendor IBAN and PO amount so invoice would now match
    vendor.approved_iban = inv.extracted_iban or ""
    po.amount_minor = inv.amount_minor
    db_session.commit()

    with pytest.raises(ImmutableCaseDecisionError):
        reconcile_invoice(
            db_session,
            "tenant_b1",
            inv.id,
            approval_threshold_minor=50_000,
            approval_threshold_currency="EUR",
        )

    case = db_session.scalar(
        select(ReconciliationCase).where(ReconciliationCase.invoice_id == inv.id)
    )
    assert case is not None
    assert case.status == ReconciliationStatus.PENDING_APPROVAL


def test_po_double_consumption_with_distinct_invoice_numbers(
    db_session: Session,
) -> None:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_po_dup",
        vendor_code="VEND-PO-001",
        name="Synthetic Freight GmbH",
        approved_iban="DE00933300000000000001",
        default_currency="EUR",
    )
    db_session.add(vendor)
    db_session.flush()

    po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_po_dup",
        vendor_id=vendor.id,
        po_number="PO-SINGLE-001",
        amount_minor=20_000,
        currency="EUR",
    )
    inv_1 = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_po_dup",
        vendor_id=vendor.id,
        invoice_number="INV-PO-1001",
        po_number_ref="PO-SINGLE-001",
        amount_minor=20_000,
        currency="EUR",
        extracted_iban=vendor.approved_iban,
        document_hash=compute_document_hash("First invoice for PO-SINGLE-001"),
        raw_text="First invoice for PO-SINGLE-001",
        source_filename="inv_po_1.pdf",
    )
    inv_2 = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_po_dup",
        vendor_id=vendor.id,
        invoice_number="INV-PO-1001A",
        po_number_ref="PO-SINGLE-001",
        amount_minor=20_000,
        currency="EUR",
        extracted_iban=vendor.approved_iban,
        document_hash=compute_document_hash("Second invoice for PO-SINGLE-001"),
        raw_text="Second invoice for PO-SINGLE-001",
        source_filename="inv_po_2.pdf",
    )
    db_session.add_all([po, inv_1, inv_2])
    db_session.commit()

    d1 = reconcile_invoice(
        db_session,
        "tenant_po_dup",
        inv_1.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert d1.status == DecisionStatus.MATCHED

    d2 = reconcile_invoice(
        db_session,
        "tenant_po_dup",
        inv_2.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert d2.status == DecisionStatus.PENDING_APPROVAL
    assert d2.rule_id == RuleId.RULE_PO_ALREADY_CONSUMED
    assert d2.reason_code == ReasonCode.PO_ALREADY_CONSUMED
    assert d2.source_refs["consumed_by_invoice_id"] == str(inv_1.id)


def test_out_of_order_duplicate_and_normalized_invoice_number(
    db_session: Session,
) -> None:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_dup_order",
        vendor_code="VEND-DO-001",
        name="Synthetic SaaS GmbH",
        approved_iban="DE00944400000000000001",
        default_currency="EUR",
    )
    db_session.add(vendor)
    db_session.flush()

    po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_dup_order",
        vendor_id=vendor.id,
        po_number="PO-DO-001",
        amount_minor=15_000,
        currency="EUR",
    )
    original_a = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_dup_order",
        vendor_id=vendor.id,
        invoice_number="INV-ORDER-001",
        po_number_ref="PO-DO-001",
        amount_minor=15_000,
        currency="EUR",
        extracted_iban=vendor.approved_iban,
        document_hash=compute_document_hash("Original A invoice"),
        raw_text="Original A invoice",
        source_filename="inv_a.pdf",
        created_at=datetime(2026, 11, 1, 9, 0, tzinfo=UTC),
    )
    duplicate_b = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_dup_order",
        vendor_id=vendor.id,
        invoice_number="  inv-order-001  ",
        po_number_ref="PO-DO-001",
        amount_minor=15_000,
        currency="EUR",
        extracted_iban=vendor.approved_iban,
        document_hash=compute_document_hash("Duplicate B invoice"),
        raw_text="Duplicate B invoice",
        source_filename="inv_b.pdf",
        created_at=datetime(2026, 11, 2, 9, 0, tzinfo=UTC),
    )
    db_session.add_all([po, original_a, duplicate_b])
    db_session.commit()

    # Evaluate newer duplicate B first -> DUPLICATE_INVOICE pointing to A
    decision_b = reconcile_invoice(
        db_session,
        "tenant_dup_order",
        duplicate_b.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert decision_b.status == DecisionStatus.PENDING_APPROVAL
    assert decision_b.rule_id == RuleId.RULE_DUPLICATE_INVOICE
    assert decision_b.source_refs["duplicate_invoice_id"] == str(original_a.id)

    # Evaluate older original A second -> still MATCHED (never poisoned by B)
    decision_a = reconcile_invoice(
        db_session,
        "tenant_dup_order",
        original_a.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert decision_a.status == DecisionStatus.MATCHED
    assert decision_a.rule_id == RuleId.RULE_EXACT_MATCH


def test_reconcile_commits_durably_after_prior_select_autobegin(
    db_session: Session, test_engine: Engine
) -> None:
    fixtures = load_fixtures()
    tenant_id = str(fixtures["tenant_id"])
    seed_database(db_session)
    db_session.commit()

    # Prior SELECT opens SQLAlchemy 2.x autobegin transaction on db_session
    invoice = db_session.scalar(
        select(Invoice)
        .where(Invoice.tenant_id == tenant_id)
        .order_by(Invoice.created_at.asc(), Invoice.id.asc())
        .limit(1)
    )
    assert invoice is not None
    assert db_session.in_transaction()

    decision = reconcile_invoice(
        db_session,
        tenant_id,
        invoice.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )

    # Read from a brand-new Session to verify commit durability
    with Session(bind=test_engine) as fresh_session:
        persisted_case = fresh_session.scalar(
            select(ReconciliationCase).where(ReconciliationCase.invoice_id == invoice.id)
        )
        assert persisted_case is not None
        assert persisted_case.status.value == decision.status.value

        persisted_events = fresh_session.scalars(
            select(AuditEvent).where(AuditEvent.entity_id == persisted_case.id)
        ).all()
        assert len(persisted_events) == 1
        assert persisted_events[0].payload["engine_version"] == ENGINE_VERSION


def test_cross_tenant_isolation_for_po_duplicate_and_invoice_lookup(
    db_session: Session,
) -> None:
    vendor_a = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_code="VEND-SHARED-001",
        name="Tenant A Telemetry GmbH",
        approved_iban="DE00911100000000000001",
        default_currency="EUR",
    )
    vendor_b = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_b",
        vendor_code="VEND-SHARED-001",
        name="Tenant B Telemetry GmbH",
        approved_iban="DE00922200000000000002",
        default_currency="EUR",
    )
    db_session.add_all([vendor_a, vendor_b])
    db_session.flush()

    po_b_only = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_b",
        vendor_id=vendor_b.id,
        po_number="PO-B-ONLY-999",
        amount_minor=15_000,
        currency="EUR",
    )
    po_a = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_id=vendor_a.id,
        po_number="PO-A-001",
        amount_minor=15_000,
        currency="EUR",
    )
    inv_b = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_b",
        vendor_id=vendor_b.id,
        invoice_number="INV-SHARED-777",
        po_number_ref="PO-B-ONLY-999",
        amount_minor=15_000,
        currency="EUR",
        extracted_iban=vendor_b.approved_iban,
        document_hash=compute_document_hash("Tenant B invoice INV-SHARED-777"),
        raw_text="Tenant B invoice INV-SHARED-777",
        source_filename="inv_b.pdf",
    )
    inv_a_refs_b_po = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_id=vendor_a.id,
        invoice_number="INV-A-CROSS-PO",
        po_number_ref="PO-B-ONLY-999",
        amount_minor=15_000,
        currency="EUR",
        extracted_iban=vendor_a.approved_iban,
        document_hash=compute_document_hash("Tenant A cross PO invoice"),
        raw_text="Tenant A cross PO invoice",
        source_filename="inv_a_po.pdf",
    )
    inv_a_same_number = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_id=vendor_a.id,
        invoice_number="INV-SHARED-777",
        po_number_ref="PO-A-001",
        amount_minor=15_000,
        currency="EUR",
        extracted_iban=vendor_a.approved_iban,
        document_hash=compute_document_hash("Tenant A invoice INV-SHARED-777"),
        raw_text="Tenant A invoice INV-SHARED-777",
        source_filename="inv_a_dup.pdf",
    )
    db_session.add_all([po_b_only, po_a, inv_b, inv_a_refs_b_po, inv_a_same_number])
    db_session.commit()

    # 1. Tenant B reconciles first
    decision_b = reconcile_invoice(
        db_session,
        "tenant_b",
        inv_b.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert decision_b.status == DecisionStatus.MATCHED

    # 2. Tenant A invoice referencing Tenant B's PO cannot match it
    decision_cross_po = reconcile_invoice(
        db_session,
        "tenant_a",
        inv_a_refs_b_po.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert decision_cross_po.status == DecisionStatus.PENDING_APPROVAL
    assert decision_cross_po.rule_id == RuleId.RULE_PO_NOT_FOUND
    assert "purchase_order_id" not in decision_cross_po.source_refs

    # 3. Tenant A invoice sharing invoice_number with Tenant B does NOT trigger false duplicate
    decision_same_num = reconcile_invoice(
        db_session,
        "tenant_a",
        inv_a_same_number.id,
        approval_threshold_minor=50_000,
        approval_threshold_currency="EUR",
    )
    assert decision_same_num.status == DecisionStatus.MATCHED
    assert decision_same_num.rule_id == RuleId.RULE_EXACT_MATCH

    # 4. Calling reconcile_invoice with wrong tenant hides invoice existence
    with pytest.raises(InvoiceNotFoundError):
        reconcile_invoice(db_session, "tenant_b", inv_a_same_number.id)
