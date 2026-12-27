import asyncio
import json
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.main import app
from app.core.hashing import compute_document_hash
from app.db.enums import ReconciliationStatus
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from app.db.session import get_db
from app.mcp.server import mcp_server
from app.rules.approval import (
    AUDIT_EVENT_TYPE_APPROVED,
    AUDIT_EVENT_TYPE_REJECTED,
    ApprovalAuthorizationError,
    submit_case_decision,
)
from app.rules.schemas import ActorContext, CaseDecisionRequest
from app.rules.service import ImmutableCaseDecisionError, reconcile_invoice
from scripts.seed_synthetic import load_fixtures, seed_database


@pytest.fixture()
def api_client(
    test_engine: Engine, db_session: Session
) -> Generator[TestClient, None, None]:
    test_session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    def _override_get_db() -> Generator[Session, None, None]:
        session = test_session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app, base_url="http://127.0.0.1:8000") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _seed_and_reconcile_all(
    db_session: Session,
) -> tuple[str, dict[str, tuple[Invoice, ReconciliationCase]]]:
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

    by_scenario: dict[str, tuple[Invoice, ReconciliationCase]] = {}
    for item in ordered_fixtures:
        scenario_id = item["scenario"]["scenario_id"]
        invoice = invoices_by_hash[compute_document_hash(item["raw_text"])]
        reconcile_invoice(
            db_session,
            tenant_id,
            invoice.id,
            approval_threshold_minor=50_000,
            approval_threshold_currency="EUR",
        )
        case = db_session.scalar(
            select(ReconciliationCase).where(
                ReconciliationCase.tenant_id == tenant_id,
                ReconciliationCase.invoice_id == invoice.id,
            )
        )
        assert case is not None
        by_scenario[scenario_id] = (invoice, case)
    return tenant_id, by_scenario


def _human_headers(
    tenant_id: str, idempotency_key: str, actor_id: str = "reviewer.alice"
) -> dict[str, str]:
    return {
        "X-Tenant-Id": tenant_id,
        "X-Actor-Type": "HUMAN",
        "X-Actor-Id": actor_id,
        "Idempotency-Key": idempotency_key,
    }


def _snapshot_financial_tables(session: Session) -> dict[str, list[tuple[Any, ...]]]:
    session.expire_all()
    vendors = [
        (str(v.id), v.tenant_id, v.vendor_code, v.name, v.approved_iban, v.default_currency)
        for v in session.scalars(select(Vendor).order_by(Vendor.id.asc())).all()
    ]
    pos = [
        (str(p.id), p.tenant_id, str(p.vendor_id), p.po_number, p.amount_minor, p.currency)
        for p in session.scalars(select(PurchaseOrder).order_by(PurchaseOrder.id.asc())).all()
    ]
    invoices = [
        (
            str(i.id),
            i.tenant_id,
            str(i.vendor_id) if i.vendor_id else None,
            i.invoice_number,
            i.po_number_ref,
            i.amount_minor,
            i.currency,
            i.extracted_iban,
            i.document_hash,
            i.raw_text,
            i.source_filename,
        )
        for i in session.scalars(select(Invoice).order_by(Invoice.id.asc())).all()
    ]
    return {"vendors": vendors, "purchase_orders": pos, "invoices": invoices}


def test_approve_pending_case_happy_path(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    invoice, case = by_scenario["SCN-HV-001"]
    assert case.status == ReconciliationStatus.PENDING_APPROVAL

    resp = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, "approve-hv-001", actor_id="cfo.maria"),
        json={"decision": "APPROVED", "reason": "Verified high-value PO with department lead."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["case_id"] == str(case.id)
    assert body["invoice_id"] == str(invoice.id)
    assert body["previous_status"] == "PENDING_APPROVAL"
    assert body["status"] == "APPROVED"
    assert body["decision"] == "APPROVED"
    assert body["approver_id"] == "cfo.maria"
    assert body["reason"] == "Verified high-value PO with department lead."

    db_session.expire_all()
    updated = db_session.get(ReconciliationCase, case.id)
    assert updated is not None
    assert updated.status == ReconciliationStatus.APPROVED

    audit = db_session.get(AuditEvent, uuid.UUID(body["audit_event_id"]))
    assert audit is not None
    assert audit.event_type == AUDIT_EVENT_TYPE_APPROVED
    assert audit.actor_type == "HUMAN"
    assert audit.actor_id == "cfo.maria"
    assert audit.entity_type == "reconciliation_case"
    assert audit.entity_id == case.id
    assert audit.document_hash == invoice.document_hash
    assert audit.payload["previous_status"] == "PENDING_APPROVAL"
    assert audit.payload["new_status"] == "APPROVED"
    assert audit.payload["decision"] == "APPROVED"
    assert audit.payload["reason"] == "Verified high-value PO with department lead."
    assert audit.payload["rule_id"] == case.rule_id
    assert audit.payload["reason_code"] == case.reason_code
    assert audit.payload["invoice_id"] == str(invoice.id)


def test_reject_pending_case_happy_path(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    invoice, case = by_scenario["SCN-IBAN-001"]
    assert case.status == ReconciliationStatus.PENDING_APPROVAL

    resp = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, "reject-iban-001", actor_id="ap.lead"),
        json={"decision": "REJECTED", "reason": "Unverified bank account change."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "REJECTED"
    assert body["decision"] == "REJECTED"
    assert body["previous_status"] == "PENDING_APPROVAL"

    db_session.expire_all()
    updated = db_session.get(ReconciliationCase, case.id)
    assert updated is not None
    assert updated.status == ReconciliationStatus.REJECTED

    audit = db_session.get(AuditEvent, uuid.UUID(body["audit_event_id"]))
    assert audit is not None
    assert audit.event_type == AUDIT_EVENT_TYPE_REJECTED
    assert audit.actor_type == "HUMAN"
    assert audit.actor_id == "ap.lead"
    assert audit.document_hash == invoice.document_hash


def test_non_human_actors_blocked_in_http_and_service_layer(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    _, case = by_scenario["SCN-AMT-001"]

    # Direct Python calls outside FastAPI must fail closed.
    for actor_type in ("AGENT", "SYSTEM"):
        with pytest.raises(ApprovalAuthorizationError):
            submit_case_decision(
                db_session,
                ActorContext(
                    tenant_id=tenant_id,
                    actor_type=actor_type,  # type: ignore[arg-type]
                    actor_id=f"{actor_type.lower()}_bot",
                ),
                case.id,
                CaseDecisionRequest(decision="APPROVED", reason="Attempting self-approval"),
            )

    # HTTP calls with AGENT / SYSTEM return 403 and do NOT burn the idempotency key.
    shared_key = "shared-key-not-poisoned"
    for actor_type in ("AGENT", "SYSTEM"):
        resp = api_client.post(
            f"/v1/reconciliation-cases/{case.id}/decision",
            headers={
                "X-Tenant-Id": tenant_id,
                "X-Actor-Type": actor_type,
                "X-Actor-Id": f"{actor_type.lower()}_worker",
                "Idempotency-Key": shared_key,
            },
            json={"decision": "APPROVED", "reason": "Automated self-approval attempt."},
        )
        assert resp.status_code == 403

    db_session.expire_all()
    unchanged = db_session.get(ReconciliationCase, case.id)
    assert unchanged is not None
    assert unchanged.status == ReconciliationStatus.PENDING_APPROVAL

    approval_events = db_session.scalars(
        select(AuditEvent).where(
            AuditEvent.entity_id == case.id,
            AuditEvent.event_type.in_((AUDIT_EVENT_TYPE_APPROVED, AUDIT_EVENT_TYPE_REJECTED)),
        )
    ).all()
    assert approval_events == []

    # Same idempotency key now works cleanly for a real HUMAN reviewer.
    human_resp = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, shared_key),
        json={"decision": "REJECTED", "reason": "Discrepancy confirmed with vendor."},
    )
    assert human_resp.status_code == 200
    assert human_resp.json()["status"] == "REJECTED"


def test_invalid_decision_payload_and_body_spoofing_rejected(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    _, case = by_scenario["SCN-AMT-001"]
    url = f"/v1/reconciliation-cases/{case.id}/decision"

    invalid_payloads: list[dict[str, Any]] = [
        {"decision": "APPROVED", "reason": "   "},
        {"decision": "APPROVED", "reason": "ok"},
        {"decision": "AUTO_APPROVE", "reason": "Invalid decision value."},
        {
            "decision": "APPROVED",
            "reason": "Valid reason text.",
            "tenant_id": "spoofed_tenant",
        },
        {
            "decision": "APPROVED",
            "reason": "Valid reason text.",
            "actor_type": "HUMAN",
        },
        {
            "decision": "APPROVED",
            "reason": "Valid reason text.",
            "actor_id": "spoofed_actor",
        },
    ]
    for payload in invalid_payloads:
        resp = api_client.post(
            url,
            headers=_human_headers(tenant_id, f"bad-{uuid.uuid4().hex[:8]}"),
            json=payload,
        )
        assert resp.status_code == 422, f"Expected 422 for payload {payload}"

    # Missing required headers.
    for drop_header in ("X-Tenant-Id", "X-Actor-Type", "X-Actor-Id", "Idempotency-Key"):
        headers = _human_headers(tenant_id, f"missing-{drop_header}")
        headers.pop(drop_header)
        resp = api_client.post(
            url,
            headers=headers,
            json={"decision": "APPROVED", "reason": "Valid reason text."},
        )
        assert resp.status_code == 422, f"Expected 422 when missing {drop_header}"


def test_immutability_and_invalid_state_transitions(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    matched_invoice, matched_case = by_scenario["SCN-EXACT-001"]
    hv_invoice, hv_case = by_scenario["SCN-HV-001"]
    iban_invoice, iban_case = by_scenario["SCN-IBAN-001"]
    assert matched_case.status == ReconciliationStatus.MATCHED

    # Cannot approve/reject an already MATCHED case.
    matched_resp = api_client.post(
        f"/v1/reconciliation-cases/{matched_case.id}/decision",
        headers=_human_headers(tenant_id, "decide-matched-001"),
        json={"decision": "APPROVED", "reason": "Trying to override MATCHED case."},
    )
    assert matched_resp.status_code == 409

    # Approve HV case, then attempt second decision with a NEW key -> 409.
    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{hv_case.id}/decision",
            headers=_human_headers(tenant_id, "approve-hv-first"),
            json={"decision": "APPROVED", "reason": "Approved by finance director."},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{hv_case.id}/decision",
            headers=_human_headers(tenant_id, "reject-hv-second"),
            json={"decision": "REJECTED", "reason": "Trying to reverse terminal decision."},
        ).status_code
        == 409
    )

    # Reject IBAN case, then attempt second decision with a NEW key -> 409.
    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{iban_case.id}/decision",
            headers=_human_headers(tenant_id, "reject-iban-first"),
            json={"decision": "REJECTED", "reason": "Rejected suspicious IBAN."},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{iban_case.id}/decision",
            headers=_human_headers(tenant_id, "approve-iban-second"),
            json={"decision": "APPROVED", "reason": "Trying to reverse rejected case."},
        ).status_code
        == 409
    )

    # Re-running deterministic reconciliation on APPROVED / REJECTED cases still blocked.
    with pytest.raises(ImmutableCaseDecisionError):
        reconcile_invoice(db_session, tenant_id, hv_invoice.id)
    with pytest.raises(ImmutableCaseDecisionError):
        reconcile_invoice(db_session, tenant_id, iban_invoice.id)

    # Silence unused variable warning while keeping matched_invoice reference explicit.
    assert matched_invoice.id == matched_case.invoice_id


def test_idempotent_decision_replay_and_payload_conflict(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    _, case = by_scenario["SCN-HV-001"]
    idem_key = "hv-decision-replay-001"
    payload = {"decision": "APPROVED", "reason": "Budget owner approved invoice."}

    first = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, idem_key, actor_id="reviewer.bob"),
        json=payload,
    )
    assert first.status_code == 200
    assert first.headers.get("X-Idempotent-Replayed") is None

    replay = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, idem_key, actor_id="reviewer.bob"),
        json=payload,
    )
    assert replay.status_code == 200
    assert replay.headers.get("X-Idempotent-Replayed") == "true"
    assert replay.json() == first.json()

    # Only ONE approval audit event was persisted.
    db_session.expire_all()
    events = db_session.scalars(
        select(AuditEvent).where(
            AuditEvent.entity_id == case.id,
            AuditEvent.event_type == AUDIT_EVENT_TYPE_APPROVED,
        )
    ).all()
    assert len(events) == 1

    # Reusing the same Idempotency-Key with a different decision, reason, or reviewer -> 409.
    conflict_decision = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, idem_key, actor_id="reviewer.bob"),
        json={"decision": "REJECTED", "reason": "Budget owner approved invoice."},
    )
    assert conflict_decision.status_code == 409

    conflict_reason = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, idem_key, actor_id="reviewer.bob"),
        json={"decision": "APPROVED", "reason": "Different reason text."},
    )
    assert conflict_reason.status_code == 409

    conflict_actor = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, idem_key, actor_id="reviewer.charlie"),
        json=payload,
    )
    assert conflict_actor.status_code == 409


def test_cross_tenant_approval_returns_404_and_leaves_case_untouched(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_a, by_scenario = _seed_and_reconcile_all(db_session)
    _, case_a = by_scenario["SCN-IBAN-001"]

    resp = api_client.post(
        f"/v1/reconciliation-cases/{case_a.id}/decision",
        headers=_human_headers("tenant_synth_other_b", "cross-tenant-key"),
        json={"decision": "APPROVED", "reason": "Cross-tenant approval attempt."},
    )
    assert resp.status_code == 404

    db_session.expire_all()
    persisted = db_session.get(ReconciliationCase, case_a.id)
    assert persisted is not None
    assert persisted.tenant_id == tenant_a
    assert persisted.status == ReconciliationStatus.PENDING_APPROVAL


def test_zero_financial_side_effects_and_mcp_remains_read_only(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    _, hv_case = by_scenario["SCN-HV-001"]
    _, iban_case = by_scenario["SCN-IBAN-001"]

    before = _snapshot_financial_tables(db_session)

    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{hv_case.id}/decision",
            headers=_human_headers(tenant_id, "side-effect-approve"),
            json={"decision": "APPROVED", "reason": "No financial table mutation check."},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{iban_case.id}/decision",
            headers=_human_headers(tenant_id, "side-effect-reject"),
            json={"decision": "REJECTED", "reason": "No financial table mutation check."},
        ).status_code
        == 200
    )

    after = _snapshot_financial_tables(db_session)
    assert after == before

    # MCP server still exposes strictly the 4 read-only lookup tools.
    async def _check_mcp() -> None:
        async with Client(mcp_server) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {
                "lookup_vendor",
                "lookup_purchase_order",
                "find_duplicate_invoices",
                "get_reconciliation_case",
            }
            for tool in tools:
                assert tool.annotations is not None
                assert tool.annotations.read_only_hint is True
                assert tool.annotations.destructive_hint is False

    asyncio.run(_check_mcp())


def test_pending_review_queue_fifo_scoping_and_pagination(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_a, by_scenario = _seed_and_reconcile_all(db_session)

    # Space out created_at deterministically on Tenant A's pending cases to assert FIFO order.
    pending_cases = [
        case
        for _, case in by_scenario.values()
        if case.status == ReconciliationStatus.PENDING_APPROVAL
    ]
    base_time = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    for idx, case in enumerate(pending_cases):
        case.created_at = base_time + timedelta(minutes=idx)
    db_session.commit()

    # Approve the oldest and reject the second oldest so they leave the queue.
    approved_case = pending_cases[0]
    rejected_case = pending_cases[1]
    remaining_expected_ids = [str(c.id) for c in pending_cases[2:]]

    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{approved_case.id}/decision",
            headers=_human_headers(tenant_a, "queue-approve-0"),
            json={"decision": "APPROVED", "reason": "Cleared for payment review."},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{rejected_case.id}/decision",
            headers=_human_headers(tenant_a, "queue-reject-1"),
            json={"decision": "REJECTED", "reason": "Confirmed invoice error."},
        ).status_code
        == 200
    )

    # Add a pending case in Tenant B — must NEVER appear in Tenant A's queue.
    tenant_b = "tenant_synth_queue_b"
    inv_b = Invoice(
        tenant_id=tenant_b,
        vendor_id=None,
        invoice_number="INV-B-QUEUE-001",
        po_number_ref=None,
        amount_minor=45_000,
        currency="EUR",
        extracted_iban=None,
        document_hash=compute_document_hash("Tenant B pending invoice body"),
        raw_text="Tenant B pending invoice body",
        source_filename="b_queue.txt",
    )
    db_session.add(inv_b)
    db_session.commit()
    reconcile_invoice(db_session, tenant_b, inv_b.id)

    page_1 = api_client.get(
        "/v1/reconciliation-cases/pending?limit=3&offset=0",
        headers={"X-Tenant-Id": tenant_a},
    )
    assert page_1.status_code == 200
    body_1 = page_1.json()
    assert body_1["total"] == len(remaining_expected_ids)
    assert body_1["limit"] == 3
    assert body_1["offset"] == 0
    assert [item["case_id"] for item in body_1["items"]] == remaining_expected_ids[:3]
    for item in body_1["items"]:
        assert item["status"] == "PENDING_APPROVAL"
        assert "raw_text" not in item
        assert "raw_text" not in json.dumps(item)

    page_all = api_client.get(
        "/v1/reconciliation-cases/pending?limit=20&offset=0",
        headers={"X-Tenant-Id": tenant_a},
    )
    assert page_all.status_code == 200
    all_ids = [item["case_id"] for item in page_all.json()["items"]]
    assert all_ids == remaining_expected_ids
    assert str(approved_case.id) not in all_ids
    assert str(rejected_case.id) not in all_ids
    assert str(by_scenario["SCN-EXACT-001"][1].id) not in all_ids
