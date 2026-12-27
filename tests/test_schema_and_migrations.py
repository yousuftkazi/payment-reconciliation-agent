import uuid
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy import BigInteger, String, create_engine, inspect, text
from sqlalchemy.dialects.postgresql import ENUM as PG_ENUM
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from app.db.enums import IdempotencyStatus, ReconciliationStatus
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from tests.conftest import (
    drop_test_database,
    ensure_test_database_exists,
    get_alembic_config,
    get_test_database_url,
)

EXPECTED_TABLES = {
    "vendors",
    "purchase_orders",
    "invoices",
    "reconciliation_cases",
    "audit_events",
    "idempotency_keys",
}


def test_alembic_upgrade_head_creates_all_tables_and_constraints(
    test_engine: Engine, migrated_database: None
) -> None:
    command.upgrade(get_alembic_config(), "head")

    inspector = inspect(test_engine)
    tables = set(inspector.get_table_names())
    assert EXPECTED_TABLES.issubset(tables)

    for table_name in EXPECTED_TABLES:
        columns = {col["name"]: col for col in inspector.get_columns(table_name)}
        assert "tenant_id" in columns
        assert columns["tenant_id"]["nullable"] is False
        assert isinstance(columns["tenant_id"]["type"], String)
        assert columns["tenant_id"]["type"].length == 64

        indexes = inspector.get_indexes(table_name)
        indexed_column_lists = [idx["column_names"] for idx in indexes]
        assert any(cols[0] == "tenant_id" for cols in indexed_column_lists if cols)

    vendor_checks = {ck["name"] for ck in inspector.get_check_constraints("vendors")}
    assert "ck_vendors_default_currency_iso3" in vendor_checks
    vendor_uniques = [uq["column_names"] for uq in inspector.get_unique_constraints("vendors")]
    assert ["tenant_id", "id"] in vendor_uniques
    assert ["tenant_id", "vendor_code"] in vendor_uniques

    po_cols = {col["name"]: col for col in inspector.get_columns("purchase_orders")}
    assert isinstance(po_cols["amount_minor"]["type"], BigInteger)
    assert isinstance(po_cols["currency"]["type"], String)
    assert po_cols["currency"]["type"].length == 3
    po_checks = {ck["name"] for ck in inspector.get_check_constraints("purchase_orders")}
    assert {"ck_purchase_orders_amount_minor_positive", "ck_purchase_orders_currency_iso3"} <= (
        po_checks
    )
    po_fks = inspector.get_foreign_keys("purchase_orders")
    assert any(
        fk["constrained_columns"] == ["tenant_id", "vendor_id"]
        and fk["referred_table"] == "vendors"
        and fk["referred_columns"] == ["tenant_id", "id"]
        for fk in po_fks
    )

    inv_cols = {col["name"]: col for col in inspector.get_columns("invoices")}
    assert isinstance(inv_cols["amount_minor"]["type"], BigInteger)
    assert isinstance(inv_cols["currency"]["type"], String)
    assert inv_cols["currency"]["type"].length == 3
    inv_checks = {ck["name"] for ck in inspector.get_check_constraints("invoices")}
    assert {"ck_invoices_amount_minor_positive", "ck_invoices_currency_iso3"} <= inv_checks
    inv_fks = inspector.get_foreign_keys("invoices")
    assert any(
        fk["constrained_columns"] == ["tenant_id", "vendor_id"]
        and fk["referred_table"] == "vendors"
        and fk["referred_columns"] == ["tenant_id", "id"]
        for fk in inv_fks
    )
    inv_indexes = {idx["name"]: idx for idx in inspector.get_indexes("invoices")}
    assert "ix_invoices_tenant_vendor_invoice_number" in inv_indexes
    assert inv_indexes["ix_invoices_tenant_vendor_invoice_number"]["column_names"] == [
        "tenant_id",
        "vendor_id",
        "invoice_number",
    ]
    assert inv_indexes["ix_invoices_tenant_vendor_invoice_number"]["unique"] is False

    inv_uniques = [uq["column_names"] for uq in inspector.get_unique_constraints("invoices")]
    assert ["tenant_id", "id"] in inv_uniques
    assert ["tenant_id", "document_hash"] in inv_uniques

    rc_cols = {col["name"]: col for col in inspector.get_columns("reconciliation_cases")}
    assert isinstance(rc_cols["discrepancy_minor_units"]["type"], BigInteger)
    assert isinstance(rc_cols["discrepancy_currency"]["type"], String)
    assert rc_cols["discrepancy_currency"]["type"].length == 3
    assert isinstance(rc_cols["source_refs"]["type"], JSONB)
    assert rc_cols["source_refs"]["nullable"] is False
    assert isinstance(rc_cols["rule_findings"]["type"], JSONB)
    assert rc_cols["rule_findings"]["nullable"] is False
    assert isinstance(rc_cols["status"]["type"], PG_ENUM)
    assert rc_cols["status"]["type"].name == "reconciliation_status"
    assert tuple(rc_cols["status"]["type"].enums) == tuple(
        status.value for status in ReconciliationStatus
    )
    rc_checks = {ck["name"] for ck in inspector.get_check_constraints("reconciliation_cases")}
    assert {
        "ck_reconciliation_cases_discrepancy_currency_iso3",
        "ck_reconciliation_cases_discrepancy_currency_required",
    } <= rc_checks
    rc_fks = inspector.get_foreign_keys("reconciliation_cases")
    assert any(
        fk["constrained_columns"] == ["tenant_id", "invoice_id"]
        and fk["referred_table"] == "invoices"
        and fk["referred_columns"] == ["tenant_id", "id"]
        for fk in rc_fks
    )
    assert any(
        fk["constrained_columns"] == ["tenant_id", "purchase_order_id"]
        and fk["referred_table"] == "purchase_orders"
        and fk["referred_columns"] == ["tenant_id", "id"]
        for fk in rc_fks
    )
    rc_uniques = inspector.get_unique_constraints("reconciliation_cases")
    assert any(uq["column_names"] == ["invoice_id"] for uq in rc_uniques)

    audit_cols = {col["name"]: col for col in inspector.get_columns("audit_events")}
    assert "updated_at" not in audit_cols
    assert isinstance(audit_cols["payload"]["type"], JSONB)

    idem_cols = {col["name"]: col for col in inspector.get_columns("idempotency_keys")}
    assert isinstance(idem_cols["status"]["type"], PG_ENUM)
    assert idem_cols["status"]["type"].name == "idempotency_status"
    assert tuple(idem_cols["status"]["type"].enums) == tuple(
        status.value for status in IdempotencyStatus
    )
    assert isinstance(idem_cols["response_body"]["type"], JSONB)
    idem_uniques = [
        uq["column_names"] for uq in inspector.get_unique_constraints("idempotency_keys")
    ]
    assert ["tenant_id", "endpoint", "idempotency_key"] in idem_uniques
    idem_checks = {ck["name"] for ck in inspector.get_check_constraints("idempotency_keys")}
    assert {
        "ck_idempotency_keys_request_fingerprint_sha256_len",
        "ck_idempotency_keys_response_status_code_http",
        "ck_idempotency_keys_completed_has_response",
    } <= idem_checks


def test_alembic_downgrade_upgrade_roundtrip_and_zero_drift() -> None:
    base_url = make_url(get_test_database_url())
    throwaway_name = f"recon_roundtrip_{uuid.uuid4().hex[:8]}_test"
    throwaway_url = base_url.set(database=throwaway_name).render_as_string(hide_password=False)

    ensure_test_database_exists(throwaway_url)
    throwaway_engine = create_engine(throwaway_url, connect_args={"connect_timeout": 3})
    try:
        cfg = get_alembic_config(throwaway_url)
        command.upgrade(cfg, "head")
        assert EXPECTED_TABLES.issubset(set(inspect(throwaway_engine).get_table_names()))

        command.downgrade(cfg, "base")
        assert EXPECTED_TABLES.isdisjoint(set(inspect(throwaway_engine).get_table_names()))

        command.upgrade(cfg, "head")
        assert EXPECTED_TABLES.issubset(set(inspect(throwaway_engine).get_table_names()))

        # Verifies zero model-vs-migration drift on the throwaway database.
        command.check(cfg)
    finally:
        throwaway_engine.dispose()
        drop_test_database(throwaway_url)


@pytest.mark.parametrize("bad_amount", [0, -100])
def test_amount_minor_check_constraint_enforced(db_session: Session, bad_amount: int) -> None:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_check_test",
        vendor_code="VEND-CHK-001",
        name="Synthetic Logistics Test GmbH",
        approved_iban="DE00999900000000000001",
        default_currency="EUR",
    )
    db_session.add(vendor)
    db_session.commit()

    bad_po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_check_test",
        vendor_id=vendor.id,
        po_number=f"PO-BAD-{bad_amount}",
        amount_minor=bad_amount,
        currency="EUR",
    )
    db_session.add(bad_po)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    bad_invoice = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_check_test",
        vendor_id=vendor.id,
        invoice_number=f"INV-BAD-{bad_amount}",
        po_number_ref=None,
        amount_minor=bad_amount,
        currency="EUR",
        extracted_iban="DE00999900000000000001",
        document_hash=f"hash_bad_{bad_amount}_{uuid.uuid4().hex}",
        raw_text="Synthetic invalid amount invoice",
        source_filename="bad.pdf",
    )
    db_session.add(bad_invoice)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_amount_minor_boundary_one_accepted(db_session: Session) -> None:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_min_amount",
        vendor_code="VEND-MIN-001",
        name="Synthetic Freight Minimal GmbH",
        approved_iban="DE00999900000000000002",
        default_currency="EUR",
    )
    db_session.add(vendor)
    db_session.flush()

    po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_min_amount",
        vendor_id=vendor.id,
        po_number="PO-MIN-001",
        amount_minor=1,
        currency="EUR",
    )
    invoice = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_min_amount",
        vendor_id=vendor.id,
        invoice_number="INV-MIN-001",
        po_number_ref="PO-MIN-001",
        amount_minor=1,
        currency="EUR",
        extracted_iban="DE00999900000000000002",
        document_hash=f"hash_min_{uuid.uuid4().hex}",
        raw_text="Minimal 0.01 EUR invoice",
        source_filename="min.pdf",
    )
    db_session.add_all([po, invoice])
    db_session.commit()
    assert po.amount_minor == 1
    assert invoice.amount_minor == 1


def test_cross_tenant_foreign_keys_rejected_and_nullables_allowed(db_session: Session) -> None:
    vendor_a = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_code="VEND-A-001",
        name="Tenant A Cloud SaaS GmbH",
        approved_iban="DE00911100000000000001",
        default_currency="EUR",
    )
    vendor_b = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_b",
        vendor_code="VEND-B-001",
        name="Tenant B Wholesale S.A.S.",
        approved_iban="FR0092220000000000000000001",
        default_currency="EUR",
    )
    db_session.add_all([vendor_a, vendor_b])
    db_session.flush()

    po_a = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_id=vendor_a.id,
        po_number="PO-A-001",
        amount_minor=10_000,
        currency="EUR",
    )
    inv_a = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_a",
        vendor_id=vendor_a.id,
        invoice_number="INV-A-001",
        po_number_ref="PO-A-001",
        amount_minor=10_000,
        currency="EUR",
        extracted_iban=vendor_a.approved_iban,
        document_hash=f"hash_a_{uuid.uuid4().hex}",
        raw_text="Tenant A invoice",
        source_filename="inv_a.pdf",
    )
    db_session.add_all([po_a, inv_a])
    db_session.commit()

    # Cross-tenant PO -> Vendor rejected
    db_session.add(
        PurchaseOrder(
            id=uuid.uuid4(),
            tenant_id="tenant_b",
            vendor_id=vendor_a.id,
            po_number="PO-CROSS-001",
            amount_minor=10_000,
            currency="EUR",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Cross-tenant Invoice -> Vendor rejected
    db_session.add(
        Invoice(
            id=uuid.uuid4(),
            tenant_id="tenant_b",
            vendor_id=vendor_a.id,
            invoice_number="INV-CROSS-001",
            po_number_ref=None,
            amount_minor=10_000,
            currency="EUR",
            extracted_iban=None,
            document_hash=f"hash_cross_inv_{uuid.uuid4().hex}",
            raw_text="Cross-tenant invoice",
            source_filename="cross.pdf",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Cross-tenant ReconciliationCase -> Invoice rejected
    db_session.add(
        ReconciliationCase(
            id=uuid.uuid4(),
            tenant_id="tenant_b",
            invoice_id=inv_a.id,
            purchase_order_id=None,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Cross-tenant ReconciliationCase -> PO rejected (invoice in tenant_b, PO in tenant_a)
    inv_b = Invoice(
        id=uuid.uuid4(),
        tenant_id="tenant_b",
        vendor_id=None,  # Nullable vendor_id allowed under PostgreSQL MATCH SIMPLE
        invoice_number="INV-B-UNMATCHED",
        po_number_ref=None,
        amount_minor=5_000,
        currency="EUR",
        extracted_iban=None,
        document_hash=f"hash_b_{uuid.uuid4().hex}",
        raw_text="Tenant B invoice without vendor yet",
        source_filename="inv_b.pdf",
    )
    db_session.add(inv_b)
    db_session.commit()

    db_session.add(
        ReconciliationCase(
            id=uuid.uuid4(),
            tenant_id="tenant_b",
            invoice_id=inv_b.id,
            purchase_order_id=po_a.id,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Discrepancy minor units without discrepancy_currency rejected
    db_session.add(
        ReconciliationCase(
            id=uuid.uuid4(),
            tenant_id="tenant_b",
            invoice_id=inv_b.id,
            purchase_order_id=None,
            discrepancy_minor_units=500,
            discrepancy_currency=None,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Same-tenant ReconciliationCase with NULL purchase_order_id and paired currency succeeds
    valid_case = ReconciliationCase(
        id=uuid.uuid4(),
        tenant_id="tenant_b",
        invoice_id=inv_b.id,
        purchase_order_id=None,
        discrepancy_minor_units=500,
        discrepancy_currency="EUR",
        source_refs=[{"type": "invoice", "id": str(inv_b.id)}],
        rule_findings=[{"rule_id": "R-001", "reason_code": "MISSING_PO"}],
    )
    db_session.add(valid_case)
    db_session.commit()
    assert valid_case.purchase_order_id is None
    assert valid_case.discrepancy_currency == "EUR"


def test_no_create_all_in_app_or_scripts() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for directory in ("app", "scripts"):
        for py_file in (repo_root / directory).rglob("*.py"):
            assert "create_all" not in py_file.read_text(encoding="utf-8"), (
                f"Forbidden create_all found in {py_file}"
            )


def test_alembic_version_table_at_head(
    test_engine: Engine, migrated_database: None
) -> None:
    with test_engine.connect() as conn:
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    assert version == "0005_enable_rls_and_app_role"


def test_audit_events_db_immutability_trigger_blocks_update_and_delete(
    db_session: Session,
) -> None:
    event = AuditEvent(
        id=uuid.uuid4(),
        tenant_id="tenant_immutable_test",
        entity_type="reconciliation_case",
        entity_id=uuid.uuid4(),
        event_type="CASE_APPROVED",
        actor_type="HUMAN",
        actor_id="reviewer_alice",
        document_hash="a" * 64,
        payload={"decision": "APPROVED"},
    )
    db_session.add(event)
    db_session.commit()

    with pytest.raises(DBAPIError, match="append-only"):
        db_session.execute(
            text("UPDATE audit_events SET actor_id = 'tampered' WHERE id = :id"),
            {"id": event.id},
        )
    db_session.rollback()

    with pytest.raises(DBAPIError, match="append-only"):
        db_session.execute(
            text("DELETE FROM audit_events WHERE id = :id"),
            {"id": event.id},
        )
    db_session.rollback()

    persisted = db_session.get(AuditEvent, event.id)
    assert persisted is not None
    assert persisted.actor_id == "reviewer_alice"

    # Statement-level TRUNCATE trigger is registered on audit_events and guards non-*_test DBs.
    trigger_names = set(
        db_session.scalars(
            text(
                "SELECT tgname FROM pg_trigger "
                "WHERE tgrelid = 'audit_events'::regclass AND NOT tgisinternal"
            )
        ).all()
    )
    assert "trg_audit_events_immutable" in trigger_names
    assert "trg_audit_events_no_truncate" in trigger_names

    fn_def = db_session.scalar(
        text("SELECT pg_get_functiondef('prevent_audit_events_truncate()'::regprocedure)")
    )
    assert fn_def is not None
    assert "NOT LIKE '%\\_test'" in fn_def

    # On recon_db_test, TRUNCATE remains permitted so test cleanup works.
    event_id = event.id
    db_session.execute(text("TRUNCATE TABLE audit_events"))
    db_session.commit()
    db_session.expire_all()
    assert db_session.get(AuditEvent, event_id) is None
