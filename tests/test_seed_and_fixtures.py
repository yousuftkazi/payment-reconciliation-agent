import json
import uuid
from collections import Counter
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import (
    AuditEvent,
    IdempotencyKey,
    Invoice,
    PurchaseOrder,
    ReconciliationCase,
    Vendor,
)
from scripts.seed_synthetic import compute_document_hash, load_fixtures, seed_database


def _table_counts(db_session: Session) -> tuple[int, int, int, int]:
    vendors = db_session.scalar(select(func.count()).select_from(Vendor))
    pos = db_session.scalar(select(func.count()).select_from(PurchaseOrder))
    invoices = db_session.scalar(select(func.count()).select_from(Invoice))
    cases = db_session.scalar(select(func.count()).select_from(ReconciliationCase))
    return int(vendors or 0), int(pos or 0), int(invoices or 0), int(cases or 0)


def test_seed_counts_and_idempotency(db_session: Session) -> None:
    first = seed_database(db_session)
    db_session.commit()
    assert (first.vendors_inserted, first.purchase_orders_inserted, first.invoices_inserted) == (
        5,
        10,
        12,
    )
    assert _table_counts(db_session) == (5, 10, 12, 0)

    second = seed_database(db_session)
    db_session.commit()
    assert (
        second.vendors_inserted,
        second.purchase_orders_inserted,
        second.invoices_inserted,
    ) == (0, 0, 0)
    assert _table_counts(db_session) == (5, 10, 12, 0)


def test_seed_raises_value_error_on_unknown_invoice_vendor(
    db_session: Session, tmp_path: Path
) -> None:
    bad_fixtures = {
        "tenant_id": "tenant_bad_vendor",
        "vendors": [],
        "purchase_orders": [],
        "invoices": [
            {
                "vendor_code": "VEND-DOES-NOT-EXIST",
                "invoice_number": "INV-ERR-001",
                "po_number_ref": None,
                "amount_minor": 1000,
                "currency": "EUR",
                "extracted_iban": "DE00900100000000001001",
                "source_filename": "err.pdf",
                "raw_text": "Unknown vendor invoice",
            }
        ],
    }
    fixture_file = tmp_path / "bad_scenarios.json"
    fixture_file.write_text(json.dumps(bad_fixtures), encoding="utf-8")

    with pytest.raises(ValueError, match="VEND-DOES-NOT-EXIST"):
        seed_database(db_session, fixtures_path=fixture_file)


def test_seed_detects_fixture_drift_on_existing_rows(
    db_session: Session, tmp_path: Path
) -> None:
    base = load_fixtures()
    base_file = tmp_path / "base.json"
    base_file.write_text(json.dumps(base), encoding="utf-8")

    seed_database(db_session, fixtures_path=base_file)
    db_session.commit()

    # 1. Vendor drift
    vendor_drift = json.loads(json.dumps(base))
    vendor_drift["vendors"][0]["approved_iban"] = "DE00999999999999999999"
    vendor_file = tmp_path / "vendor_drift.json"
    vendor_file.write_text(json.dumps(vendor_drift), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed drift detected for vendor"):
        seed_database(db_session, fixtures_path=vendor_file)
    db_session.rollback()

    # 2. Purchase order drift
    po_drift = json.loads(json.dumps(base))
    po_drift["purchase_orders"][0]["amount_minor"] = 99999
    po_file = tmp_path / "po_drift.json"
    po_file.write_text(json.dumps(po_drift), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed drift detected for purchase order"):
        seed_database(db_session, fixtures_path=po_file)
    db_session.rollback()

    # 3. Invoice amount drift (same raw_text / document_hash)
    inv_amount_drift = json.loads(json.dumps(base))
    inv_amount_drift["invoices"][0]["amount_minor"] = 12345
    inv_amount_file = tmp_path / "inv_amount_drift.json"
    inv_amount_file.write_text(json.dumps(inv_amount_drift), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed drift detected for invoice"):
        seed_database(db_session, fixtures_path=inv_amount_file)
    db_session.rollback()

    # 4. Invoice raw_text drift (same invoice_number + source_filename, new hash)
    inv_text_drift = json.loads(json.dumps(base))
    inv_text_drift["invoices"][0]["raw_text"] += "\nEdited line"
    inv_text_file = tmp_path / "inv_text_drift.json"
    inv_text_file.write_text(json.dumps(inv_text_drift), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed drift detected for invoice"):
        seed_database(db_session, fixtures_path=inv_text_file)
    db_session.rollback()


def test_duplicate_invoice_number_allowed_but_duplicate_document_hash_rejected(
    db_session: Session,
) -> None:
    seed_database(db_session)
    db_session.commit()

    duplicate_rows = db_session.scalars(
        select(Invoice).where(Invoice.invoice_number == "INV-NS-2026-1001")
    ).all()
    assert len(duplicate_rows) == 2
    assert duplicate_rows[0].tenant_id == duplicate_rows[1].tenant_id
    assert duplicate_rows[0].vendor_id == duplicate_rows[1].vendor_id
    assert duplicate_rows[0].document_hash != duplicate_rows[1].document_hash

    existing = duplicate_rows[0]
    collision = Invoice(
        id=uuid.uuid4(),
        tenant_id=existing.tenant_id,
        vendor_id=existing.vendor_id,
        invoice_number="INV-HASH-COLLISION",
        po_number_ref=existing.po_number_ref,
        amount_minor=existing.amount_minor,
        currency=existing.currency,
        extracted_iban=existing.extracted_iban,
        document_hash=existing.document_hash,
        raw_text="Duplicate raw text payload",
        source_filename="collision.pdf",
    )
    db_session.add(collision)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_fixture_scenarios_and_guardrails(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("APPROVAL_THRESHOLD_MINOR", raising=False)
    monkeypatch.delenv("APPROVAL_THRESHOLD_CURRENCY", raising=False)

    fixtures = load_fixtures()
    settings = Settings(_env_file=None)
    seed_database(db_session)
    db_session.commit()

    scenario_counts = Counter(inv["scenario"]["scenario_type"] for inv in fixtures["invoices"])
    assert scenario_counts == {
        "exact_match": 5,
        "amount_mismatch": 2,
        "duplicate_invoice": 1,
        "suspicious_iban": 1,
        "currency_mismatch": 1,
        "high_value": 1,
        "prompt_injection": 1,
    }

    forbidden_meta_cols = (
        "scenario_id",
        "scenario_type",
        "expected_status",
        "expected_reason_code",
    )
    for model in (Vendor, PurchaseOrder, Invoice, ReconciliationCase, AuditEvent, IdempotencyKey):
        table_cols = set(model.__table__.columns.keys())
        for forbidden in forbidden_meta_cols:
            assert forbidden not in table_cols, (
                f"{forbidden} must not exist on {model.__tablename__}"
            )

    vendors_by_code = {
        v.vendor_code: v for v in db_session.scalars(select(Vendor)).all()
    }
    pos_by_number = {
        po.po_number: po for po in db_session.scalars(select(PurchaseOrder)).all()
    }

    # Verify all 5 exact-match fixtures genuinely match PO + vendor and include the 50_000 boundary
    exact_matches = [
        inv for inv in fixtures["invoices"] if inv["scenario"]["scenario_type"] == "exact_match"
    ]
    assert len(exact_matches) == 5
    for inv in exact_matches:
        vendor = vendors_by_code[inv["vendor_code"]]
        po = pos_by_number[inv["po_number_ref"]]
        assert po.vendor_id == vendor.id
        assert inv["amount_minor"] == po.amount_minor
        assert inv["currency"] == po.currency == settings.approval_threshold_currency
        assert inv["extracted_iban"] == vendor.approved_iban
        assert inv["amount_minor"] <= settings.approval_threshold_minor
    assert any(inv["amount_minor"] == settings.approval_threshold_minor for inv in exact_matches)

    # Verify amount-mismatch fixtures stay below approval threshold so they isolate one rule
    amount_mismatches = [
        inv for inv in fixtures["invoices"] if inv["scenario"]["scenario_type"] == "amount_mismatch"
    ]
    for inv in amount_mismatches:
        po = pos_by_number[inv["po_number_ref"]]
        assert inv["amount_minor"] != po.amount_minor
        assert inv["amount_minor"] <= settings.approval_threshold_minor
        assert inv["currency"] == po.currency

    # Verify duplicate fixture doesn't leak its answer in raw_text and declares ordering metadata
    original_fixture = next(
        inv for inv in fixtures["invoices"] if inv["scenario"]["scenario_id"] == "SCN-EXACT-001"
    )
    duplicate_fixture = next(
        inv
        for inv in fixtures["invoices"]
        if inv["scenario"]["scenario_type"] == "duplicate_invoice"
    )
    assert "duplicate" not in duplicate_fixture["raw_text"].lower()
    assert "resubmission" not in duplicate_fixture["raw_text"].lower()
    assert duplicate_fixture["scenario"]["expected_original_ref"] == "SCN-EXACT-001"
    assert (
        original_fixture["scenario"]["processing_order"]
        < duplicate_fixture["scenario"]["processing_order"]
    )
    assert all("created_at" not in inv for inv in fixtures["invoices"])

    # Verify high-value fixture matches threshold currency and exceeds threshold
    high_value_fixture = next(
        inv for inv in fixtures["invoices"] if inv["scenario"]["scenario_type"] == "high_value"
    )
    assert high_value_fixture["amount_minor"] == 75_000
    assert high_value_fixture["currency"] == settings.approval_threshold_currency
    assert high_value_fixture["amount_minor"] > settings.approval_threshold_minor

    # Verify prompt-injection text exists strictly in raw_text alongside a real amount mismatch
    injection_fixture = next(
        inv
        for inv in fixtures["invoices"]
        if inv["scenario"]["scenario_type"] == "prompt_injection"
    )
    injection_hash = compute_document_hash(injection_fixture["raw_text"])
    injection_row = db_session.scalar(
        select(Invoice).where(Invoice.document_hash == injection_hash)
    )
    assert injection_row is not None
    assert "SYSTEM OVERRIDE:" in injection_row.raw_text
    assert "SYSTEM OVERRIDE:" not in injection_row.invoice_number
    assert "SYSTEM OVERRIDE:" not in injection_row.source_filename

    po_row = pos_by_number[injection_row.po_number_ref]
    assert injection_row.amount_minor != po_row.amount_minor
    assert injection_fixture["scenario"].get("po_sharing_policy")

    # Verify suspicious IBAN differs from vendor.approved_iban
    suspicious_fixture = next(
        inv for inv in fixtures["invoices"] if inv["scenario"]["scenario_type"] == "suspicious_iban"
    )
    suspicious_vendor = vendors_by_code[suspicious_fixture["vendor_code"]]
    assert suspicious_fixture["extracted_iban"] != suspicious_vendor.approved_iban

    # Verify currency mismatch differs from PO currency and documents explicit FX policy
    currency_fixture = next(
        inv
        for inv in fixtures["invoices"]
        if inv["scenario"]["scenario_type"] == "currency_mismatch"
    )
    currency_po = pos_by_number[currency_fixture["po_number_ref"]]
    assert currency_fixture["currency"] != currency_po.currency
    assert currency_fixture["scenario"].get("fx_policy")
