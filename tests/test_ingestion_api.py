import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.idempotency import (
    ERROR_CODE_DIFFERENT_PAYLOAD,
    ERROR_CODE_IN_PROGRESS,
    IDEMPOTENCY_REPLAY_HEADER,
    compute_request_fingerprint,
)
from app.api.main import app
from app.api.routes.invoices import ERROR_CODE_DOCUMENT_HASH_CONFLICT
from app.api.schemas import compute_document_hash
from app.db.enums import IdempotencyStatus
from app.db.models import (
    AuditEvent,
    IdempotencyKey,
    Invoice,
    PurchaseOrder,
    ReconciliationCase,
    Vendor,
)
from app.db.session import get_db


@pytest.fixture()
def api_client(
    test_engine: Engine, db_session: Session
) -> Generator[TestClient, None, None]:
    session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    def _override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _seed_tenant_vendor_and_po(
    db_session: Session,
    *,
    tenant_id: str = "tenant_api_a",
    vendor_code: str = "VEND-SAAS-001",
    po_number: str = "PO-API-0001",
    amount_minor: int = 25_000,
    currency: str = "EUR",
    approved_iban: str = "DE00900100000000001001",
) -> tuple[Vendor, PurchaseOrder]:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        vendor_code=vendor_code,
        name="Northstar Cloud Telemetry GmbH",
        approved_iban=approved_iban,
        default_currency=currency,
    )
    db_session.add(vendor)
    db_session.flush()

    po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        vendor_id=vendor.id,
        po_number=po_number,
        amount_minor=amount_minor,
        currency=currency,
    )
    db_session.add(po)
    db_session.commit()
    return vendor, po


def _sample_payload(
    *,
    vendor_id: uuid.UUID | None = None,
    vendor_code: str | None = None,
    invoice_number: str = "INV-API-2026-0001",
    po_number_ref: str | None = "PO-API-0001",
    amount_minor: object = 25_000,
    currency: str = "EUR",
    extracted_iban: str | None = "DE00900100000000001001",
    raw_text: str = "INVOICE INV-API-2026-0001\nTotal Due: 250.00 EUR",
    source_filename: str = "inv_api_2026_0001.pdf",
) -> dict[str, object]:
    payload: dict[str, object] = {
        "invoice_number": invoice_number,
        "po_number_ref": po_number_ref,
        "amount_minor": amount_minor,
        "currency": currency,
        "extracted_iban": extracted_iban,
        "raw_text": raw_text,
        "source_filename": source_filename,
    }
    if vendor_id is not None:
        payload["vendor_id"] = str(vendor_id)
    if vendor_code is not None:
        payload["vendor_code"] = vendor_code
    return payload


def test_missing_or_blank_required_headers_rejected(api_client: TestClient) -> None:
    payload = _sample_payload()

    r_no_tenant = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"Idempotency-Key": "key-1"},
    )
    assert r_no_tenant.status_code == 422

    r_no_idem = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"X-Tenant-Id": "tenant_api_a"},
    )
    assert r_no_idem.status_code == 422

    r_blank_idem = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "   "},
    )
    assert r_blank_idem.status_code == 422

    r_bad_tenant_chars = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"X-Tenant-Id": "tenant with spaces!", "Idempotency-Key": "key-2"},
    )
    assert r_bad_tenant_chars.status_code == 422

    r_ctrl_idem = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "key\x00bad"},
    )
    assert r_ctrl_idem.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount_minor", 250.0),
        ("amount_minor", 12.34),
        ("amount_minor", True),
        ("amount_minor", 0),
        ("amount_minor", -500),
        ("amount_minor", "25000"),
        ("currency", "eur"),
        ("currency", "ZZZ"),
        ("tenant_id", "spoofed_tenant"),
    ],
)
def test_invalid_payload_fields_return_422(
    api_client: TestClient, field: str, value: object
) -> None:
    payload = _sample_payload()
    payload[field] = value

    response = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": f"bad-{field}-{uuid.uuid4()}"},
    )
    assert response.status_code == 422


def test_happy_path_ingestion_atomic_persistence_and_idempotent_replay(
    api_client: TestClient, db_session: Session
) -> None:
    vendor, _po = _seed_tenant_vendor_and_po(db_session)
    payload = _sample_payload(vendor_id=vendor.id)
    headers = {"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-happy-001"}

    first = api_client.post("/v1/invoices", json=payload, headers=headers)
    assert first.status_code == 201
    assert IDEMPOTENCY_REPLAY_HEADER not in first.headers

    data = first.json()
    assert data["duplicate_document"] is False
    assert data["invoice"]["tenant_id"] == "tenant_api_a"
    assert data["invoice"]["amount_minor"] == 25_000
    assert data["reconciliation_case"]["status"] == "MATCHED"
    assert data["reconciliation_case"]["rule_id"] == "RULE_EXACT_MATCH"
    assert data["reconciliation_case"]["reason_code"] == "EXACT_MATCH"

    invoice_id = uuid.UUID(data["invoice"]["id"])
    case_id = uuid.UUID(data["reconciliation_case"]["id"])

    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(Invoice)) == 1
    assert db_session.scalar(select(func.count()).select_from(ReconciliationCase)) == 1
    events = db_session.scalars(
        select(AuditEvent).order_by(AuditEvent.created_at.asc(), AuditEvent.id.asc())
    ).all()
    events_by_type = {e.event_type: e for e in events}
    assert set(events_by_type) == {"INVOICE_RECEIVED", "RECONCILIATION_EVALUATED"}
    assert all(e.document_hash == data["invoice"]["document_hash"] for e in events)
    assert "raw_text" not in events_by_type["INVOICE_RECEIVED"].payload

    idem_row = db_session.scalar(select(IdempotencyKey))
    assert idem_row is not None
    assert idem_row.status == IdempotencyStatus.COMPLETED
    assert idem_row.response_status_code == 201

    # Exact retry replays stored response with X-Idempotent-Replayed: true
    replay = api_client.post("/v1/invoices", json=payload, headers=headers)
    assert replay.status_code == 201
    assert replay.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
    assert replay.json() == data

    # Row counts completely unchanged
    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(Invoice)) == 1
    assert db_session.scalar(select(func.count()).select_from(ReconciliationCase)) == 1
    assert db_session.scalar(select(func.count()).select_from(AuditEvent)) == 2

    # Same Idempotency-Key with modified amount_minor -> 409 Conflict
    modified = {**payload, "amount_minor": 26_000}
    conflict = api_client.post("/v1/invoices", json=modified, headers=headers)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["error_code"] == ERROR_CODE_DIFFERENT_PAYLOAD

    # Verify read endpoints return persisted invoice, case, and chronological audit trail
    inv_resp = api_client.get(
        f"/v1/invoices/{invoice_id}", headers={"X-Tenant-Id": "tenant_api_a"}
    )
    assert inv_resp.status_code == 200
    assert inv_resp.json()["reconciliation_case"]["id"] == str(case_id)

    case_resp = api_client.get(
        f"/v1/reconciliation-cases/{case_id}", headers={"X-Tenant-Id": "tenant_api_a"}
    )
    assert case_resp.status_code == 200
    case_detail = case_resp.json()
    assert case_detail["invoice"]["id"] == str(invoice_id)
    assert {e["event_type"] for e in case_detail["audit_events"]} == {
        "INVOICE_RECEIVED",
        "RECONCILIATION_EVALUATED",
    }


def test_idempotency_in_progress_returns_409(
    api_client: TestClient, db_session: Session
) -> None:
    payload = _sample_payload()
    fingerprint = compute_request_fingerprint(
        {
            "vendor_id": None,
            "vendor_code": None,
            "invoice_number": payload["invoice_number"],
            "po_number_ref": payload["po_number_ref"],
            "amount_minor": payload["amount_minor"],
            "currency": payload["currency"],
            "extracted_iban": payload["extracted_iban"],
            "raw_text": payload["raw_text"],
            "source_filename": payload["source_filename"],
            "document_hash": None,
        }
    )
    db_session.add(
        IdempotencyKey(
            id=uuid.uuid4(),
            tenant_id="tenant_api_a",
            endpoint="POST /v1/invoices",
            idempotency_key="idem-in-progress-001",
            request_fingerprint=fingerprint,
            status=IdempotencyStatus.IN_PROGRESS,
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
    )
    db_session.commit()

    response = api_client.post(
        "/v1/invoices",
        json=payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-in-progress-001"},
    )
    assert response.status_code == 409
    assert response.json()["detail"]["error_code"] == ERROR_CODE_IN_PROGRESS


def test_duplicate_document_hash_and_business_duplicate_invoice_number(
    api_client: TestClient, db_session: Session
) -> None:
    vendor, _po = _seed_tenant_vendor_and_po(db_session)
    payload_1 = _sample_payload(vendor_id=vendor.id)

    r1 = api_client.post(
        "/v1/invoices",
        json=payload_1,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-doc-1"},
    )
    assert r1.status_code == 201
    original_invoice_id = r1.json()["invoice"]["id"]

    # New Idempotency-Key + identical raw_text (same document_hash) -> 200 OK, no new row
    r_same_doc = api_client.post(
        "/v1/invoices",
        json=payload_1,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-doc-2"},
    )
    assert r_same_doc.status_code == 200
    assert r_same_doc.json()["duplicate_document"] is True
    assert r_same_doc.json()["invoice"]["id"] == original_invoice_id

    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(Invoice)) == 1

    # New Idempotency-Key + different raw_text + same (vendor_id, invoice_number) ->
    # 201 Created and deterministic RULE_DUPLICATE_INVOICE / PENDING_APPROVAL
    payload_dup_num = _sample_payload(
        vendor_id=vendor.id,
        raw_text="INVOICE INV-API-2026-0001\nTotal Due: 250.00 EUR\nExported: 2026-12-26 22:00 UTC",
        source_filename="inv_api_2026_0001_v2.pdf",
    )
    r_dup_num = api_client.post(
        "/v1/invoices",
        json=payload_dup_num,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-doc-3"},
    )
    assert r_dup_num.status_code == 201
    dup_data = r_dup_num.json()
    assert dup_data["duplicate_document"] is False
    assert dup_data["invoice"]["id"] != original_invoice_id
    assert dup_data["reconciliation_case"]["status"] == "PENDING_APPROVAL"
    assert dup_data["reconciliation_case"]["rule_id"] == "RULE_DUPLICATE_INVOICE"
    assert dup_data["reconciliation_case"]["reason_code"] == "DUPLICATE_INVOICE"
    assert (
        dup_data["reconciliation_case"]["source_refs"]["duplicate_invoice_id"]
        == original_invoice_id
    )

    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(Invoice)) == 2


def test_list_filtering_pagination_and_cross_tenant_isolation(
    api_client: TestClient, db_session: Session
) -> None:
    vendor_a, _ = _seed_tenant_vendor_and_po(
        db_session, tenant_id="tenant_api_a", vendor_code="VEND-A", po_number="PO-A-1"
    )
    db_session.add(
        PurchaseOrder(
            id=uuid.uuid4(),
            tenant_id="tenant_api_a",
            vendor_id=vendor_a.id,
            po_number="PO-A-2",
            amount_minor=25_000,
            currency="EUR",
        )
    )
    vendor_b, _ = _seed_tenant_vendor_and_po(
        db_session, tenant_id="tenant_api_b", vendor_code="VEND-B", po_number="PO-B-1"
    )

    # Tenant A: 1 MATCHED invoice + 1 AMOUNT_MISMATCH invoice
    r_a1 = api_client.post(
        "/v1/invoices",
        json=_sample_payload(
            vendor_code=vendor_a.vendor_code,
            invoice_number="INV-A-1",
            po_number_ref="PO-A-1",
            amount_minor=25_000,
            raw_text="Tenant A exact match",
        ),
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "a-1"},
    )
    assert r_a1.status_code == 201
    a1_invoice_id = r_a1.json()["invoice"]["id"]
    a1_case_id = r_a1.json()["reconciliation_case"]["id"]

    r_a2 = api_client.post(
        "/v1/invoices",
        json=_sample_payload(
            vendor_code=vendor_a.vendor_code,
            invoice_number="INV-A-2",
            po_number_ref="PO-A-2",
            amount_minor=29_000,
            raw_text="Tenant A amount mismatch",
        ),
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "a-2"},
    )
    assert r_a2.status_code == 201
    assert r_a2.json()["reconciliation_case"]["status"] == "PENDING_APPROVAL"
    assert r_a2.json()["reconciliation_case"]["reason_code"] == "AMOUNT_MISMATCH"

    # Tenant B: 1 MATCHED invoice
    r_b1 = api_client.post(
        "/v1/invoices",
        json=_sample_payload(
            vendor_id=vendor_b.id,
            invoice_number="INV-B-1",
            po_number_ref="PO-B-1",
            amount_minor=25_000,
            raw_text="Tenant B exact match",
        ),
        headers={"X-Tenant-Id": "tenant_api_b", "Idempotency-Key": "b-1"},
    )
    assert r_b1.status_code == 201

    # Filter & paginate Tenant A cases
    list_all_a = api_client.get(
        "/v1/reconciliation-cases?limit=1&offset=0", headers={"X-Tenant-Id": "tenant_api_a"}
    )
    assert list_all_a.status_code == 200
    assert list_all_a.json()["total"] == 2
    assert len(list_all_a.json()["items"]) == 1

    list_pending_a = api_client.get(
        "/v1/reconciliation-cases?status=PENDING_APPROVAL&reason_code=AMOUNT_MISMATCH",
        headers={"X-Tenant-Id": "tenant_api_a"},
    )
    assert list_pending_a.status_code == 200
    assert list_pending_a.json()["total"] == 1
    assert list_pending_a.json()["items"][0]["reason_code"] == "AMOUNT_MISMATCH"

    # Cross-tenant GET returns 404 (never leaks existence)
    assert (
        api_client.get(
            f"/v1/invoices/{a1_invoice_id}", headers={"X-Tenant-Id": "tenant_api_b"}
        ).status_code
        == 404
    )
    assert (
        api_client.get(
            f"/v1/reconciliation-cases/{a1_case_id}", headers={"X-Tenant-Id": "tenant_api_b"}
        ).status_code
        == 404
    )

    # Tenant B list only sees its own case
    list_b = api_client.get("/v1/reconciliation-cases", headers={"X-Tenant-Id": "tenant_api_b"})
    assert list_b.status_code == 200
    assert list_b.json()["total"] == 1
    assert list_b.json()["items"][0]["tenant_id"] == "tenant_api_b"


def test_document_hash_verification_and_conflict_checks(
    api_client: TestClient, db_session: Session
) -> None:
    vendor, _po = _seed_tenant_vendor_and_po(db_session)
    raw_text = "INVOICE INV-HASH-1\nTotal Due: 250.00 EUR"
    valid_hash = compute_document_hash(raw_text)

    # B-1: mismatched caller-supplied document_hash rejected with 422
    bad_hash_payload = _sample_payload(
        vendor_id=vendor.id,
        invoice_number="INV-HASH-1",
        raw_text=raw_text,
    )
    bad_hash_payload["document_hash"] = "0" * 64
    r_bad_hash = api_client.post(
        "/v1/invoices",
        json=bad_hash_payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "hash-bad-1"},
    )
    assert r_bad_hash.status_code == 422

    # Valid matching caller-supplied document_hash succeeds
    good_hash_payload = {**bad_hash_payload, "document_hash": valid_hash}
    r_ok = api_client.post(
        "/v1/invoices",
        json=good_hash_payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "hash-ok-1"},
    )
    assert r_ok.status_code == 201
    assert r_ok.json()["invoice"]["document_hash"] == valid_hash

    # I-1: same document_hash with contradicting amount_minor returns 409 Conflict
    conflicting_amount = _sample_payload(
        vendor_id=vendor.id,
        invoice_number="INV-HASH-1",
        amount_minor=99_999,
        raw_text=raw_text,
    )
    r_conflict_amt = api_client.post(
        "/v1/invoices",
        json=conflicting_amount,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "hash-conflict-amt"},
    )
    assert r_conflict_amt.status_code == 409
    assert r_conflict_amt.json()["detail"]["error_code"] == ERROR_CODE_DOCUMENT_HASH_CONFLICT

    # I-1: same document_hash with contradicting currency returns 409 Conflict
    conflicting_ccy = _sample_payload(
        vendor_id=vendor.id,
        invoice_number="INV-HASH-1",
        currency="USD",
        raw_text=raw_text,
    )
    r_conflict_ccy = api_client.post(
        "/v1/invoices",
        json=conflicting_ccy,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "hash-conflict-ccy"},
    )
    assert r_conflict_ccy.status_code == 409
    assert r_conflict_ccy.json()["detail"]["error_code"] == ERROR_CODE_DOCUMENT_HASH_CONFLICT

    # I-1: same document_hash with unknown vendor_id fails with 404 (not silent 200)
    unknown_vendor_dup = _sample_payload(
        vendor_id=uuid.uuid4(),
        invoice_number="INV-HASH-1",
        raw_text=raw_text,
    )
    r_unknown_vendor = api_client.post(
        "/v1/invoices",
        json=unknown_vendor_dup,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "hash-bad-vendor"},
    )
    assert r_unknown_vendor.status_code == 404


def test_vendor_resolution_contract_and_crlf_replay_and_expired_key(
    api_client: TestClient, db_session: Session
) -> None:
    vendor, _po = _seed_tenant_vendor_and_po(db_session)

    # I-3: unknown vendor_id -> 404
    r_unknown_id = api_client.post(
        "/v1/invoices",
        json=_sample_payload(vendor_id=uuid.uuid4(), raw_text="Unknown vendor id test"),
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "vend-unknown-id"},
    )
    assert r_unknown_id.status_code == 404

    # I-3: mismatched vendor_id + vendor_code -> 422
    r_mismatch = api_client.post(
        "/v1/invoices",
        json=_sample_payload(
            vendor_id=vendor.id,
            vendor_code="VEND-WRONG",
            raw_text="Mismatched vendor id and code test",
        ),
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "vend-mismatch"},
    )
    assert r_mismatch.status_code == 422

    # I-3: unknown vendor_code alone -> 201 PENDING_APPROVAL / VENDOR_NOT_FOUND
    r_unknown_code = api_client.post(
        "/v1/invoices",
        json=_sample_payload(
            vendor_code="VEND-UNRECOGNIZED",
            invoice_number="INV-UNKNOWN-CODE",
            raw_text="Unknown vendor code invoice",
        ),
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "vend-unknown-code"},
    )
    assert r_unknown_code.status_code == 201
    assert r_unknown_code.json()["invoice"]["vendor_id"] is None
    assert r_unknown_code.json()["reconciliation_case"]["status"] == "PENDING_APPROVAL"
    assert r_unknown_code.json()["reconciliation_case"]["reason_code"] == "VENDOR_NOT_FOUND"

    # M-4: CRLF vs LF retry with same Idempotency-Key replays cleanly
    lf_payload = _sample_payload(
        vendor_id=vendor.id,
        invoice_number="INV-CRLF-1",
        raw_text="Line 1\nLine 2\nTotal Due: 250.00 EUR",
    )
    crlf_payload = {
        **lf_payload,
        "raw_text": "Line 1\r\nLine 2\r\nTotal Due: 250.00 EUR",
    }
    r_lf = api_client.post(
        "/v1/invoices",
        json=lf_payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-crlf-1"},
    )
    assert r_lf.status_code == 201
    r_crlf = api_client.post(
        "/v1/invoices",
        json=crlf_payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-crlf-1"},
    )
    assert r_crlf.status_code == 201
    assert r_crlf.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
    assert r_crlf.json() == r_lf.json()

    # M-7: expired IdempotencyKey is reclaimed and succeeds on retry
    expired_payload = _sample_payload(
        vendor_id=vendor.id,
        invoice_number="INV-EXPIRED-1",
        raw_text="Expired idempotency key test",
    )
    db_session.add(
        IdempotencyKey(
            id=uuid.uuid4(),
            tenant_id="tenant_api_a",
            endpoint="POST /v1/invoices",
            idempotency_key="idem-expired-1",
            request_fingerprint="f" * 64,
            status=IdempotencyStatus.IN_PROGRESS,
            expires_at=datetime.now(UTC) - timedelta(minutes=5),
        )
    )
    db_session.commit()

    r_expired = api_client.post(
        "/v1/invoices",
        json=expired_payload,
        headers={"X-Tenant-Id": "tenant_api_a", "Idempotency-Key": "idem-expired-1"},
    )
    assert r_expired.status_code == 201
    assert r_expired.json()["invoice"]["invoice_number"] == "INV-EXPIRED-1"
