import asyncio
import json
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client
from pydantic import ValidationError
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
from app.rules.engine import ENGINE_VERSION
from app.rules.schemas import ActorContext, CaseDecisionRequest
from app.rules.service import ImmutableCaseDecisionError, reconcile_invoice
from scripts.seed_synthetic import load_fixtures, seed_database
from tests.auth_helpers import make_auth_headers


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
    return make_auth_headers(
        tenant_id,
        sub=actor_id,
        actor_type="HUMAN",
        roles=("reviewer", "case_reader"),
        idempotency_key=idempotency_key,
    )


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
    for actor_type in ("AGENT", "SYSTEM", "SERVICE"):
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

    # HTTP calls with AGENT / SERVICE JWTs (even WITH reviewer role!) return 403
    # and do NOT burn the idempotency key.
    shared_key = "shared-key-not-poisoned"
    for actor_type in ("AGENT", "SERVICE"):
        resp = api_client.post(
            f"/v1/reconciliation-cases/{case.id}/decision",
            headers=make_auth_headers(
                tenant_id,
                sub=f"{actor_type.lower()}_worker",
                actor_type=actor_type,  # type: ignore[arg-type]
                roles=("reviewer",),
                idempotency_key=shared_key,
            ),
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

    # Missing Authorization -> 401; missing Idempotency-Key -> 422.
    no_auth = api_client.post(
        url,
        headers={"Idempotency-Key": "missing-auth"},
        json={"decision": "APPROVED", "reason": "Valid reason text."},
    )
    assert no_auth.status_code == 401

    no_idem = api_client.post(
        url,
        headers=make_auth_headers(tenant_id, actor_type="HUMAN", roles=("reviewer",)),
        json={"decision": "APPROVED", "reason": "Valid reason text."},
    )
    assert no_idem.status_code == 422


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
        headers=make_auth_headers(tenant_a, roles=("reviewer",)),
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
        headers=make_auth_headers(tenant_a, roles=("reviewer",)),
    )
    assert page_all.status_code == 200
    all_ids = [item["case_id"] for item in page_all.json()["items"]]
    assert all_ids == remaining_expected_ids
    assert str(approved_case.id) not in all_ids
    assert str(rejected_case.id) not in all_ids
    assert str(by_scenario["SCN-EXACT-001"][1].id) not in all_ids

    # Optional reason_code filter on /pending narrows results accurately (M-3).
    filtered = api_client.get(
        "/v1/reconciliation-cases/pending?reason_code=IBAN_MISMATCH",
        headers=make_auth_headers(tenant_a, roles=("reviewer",)),
    )
    assert filtered.status_code == 200
    filtered_body = filtered.json()
    assert filtered_body["total"] >= 1
    assert all(item["reason_code"] == "IBAN_MISMATCH" for item in filtered_body["items"])


def test_approve_blocked_when_po_already_consumed(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    amt_invoice, amt_case = by_scenario["SCN-AMT-001"]
    assert amt_case.status == ReconciliationStatus.PENDING_APPROVAL
    assert amt_case.purchase_order_id is not None

    po = db_session.get(PurchaseOrder, amt_case.purchase_order_id)
    vendor = db_session.get(Vendor, amt_invoice.vendor_id)
    assert po is not None and vendor is not None

    # Scenario 1: corrected clean invoice arrives against same PO and auto-matches.
    clean_raw = "Corrected clean invoice matching PO-2026-0004 exactly"
    clean_inv = Invoice(
        tenant_id=tenant_id,
        vendor_id=vendor.id,
        invoice_number="INV-CORRECTED-0004",
        po_number_ref=po.po_number,
        amount_minor=po.amount_minor,
        currency=po.currency,
        extracted_iban=vendor.approved_iban,
        document_hash=compute_document_hash(clean_raw),
        raw_text=clean_raw,
        source_filename="corrected_0004.txt",
    )
    db_session.add(clean_inv)
    db_session.commit()

    clean_decision = reconcile_invoice(db_session, tenant_id, clean_inv.id)
    assert clean_decision.status.value == "MATCHED"

    # Approving the earlier pending case on the same PO must return 409 Conflict (B-1).
    blocked = api_client.post(
        f"/v1/reconciliation-cases/{amt_case.id}/decision",
        headers=_human_headers(tenant_id, "approve-double-po-1"),
        json={"decision": "APPROVED", "reason": "Trying to approve already-consumed PO."},
    )
    assert blocked.status_code == 409
    assert "already consumed" in blocked.json()["detail"].lower()

    db_session.expire_all()
    still_pending = db_session.get(ReconciliationCase, amt_case.id)
    assert still_pending is not None
    assert still_pending.status == ReconciliationStatus.PENDING_APPROVAL

    # Rejecting the superseded pending case still succeeds with 200.
    rejected = api_client.post(
        f"/v1/reconciliation-cases/{amt_case.id}/decision",
        headers=_human_headers(tenant_id, "reject-superseded-po-1"),
        json={"decision": "REJECTED", "reason": "Superseded by corrected matching invoice."},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "REJECTED"

    # Scenario 2: two PENDING_APPROVAL high-value invoices referencing the same PO.
    hv_invoice, hv_case_1 = by_scenario["SCN-HV-001"]
    assert hv_case_1.purchase_order_id is not None
    hv_po = db_session.get(PurchaseOrder, hv_case_1.purchase_order_id)
    hv_vendor = db_session.get(Vendor, hv_invoice.vendor_id)
    assert hv_po is not None and hv_vendor is not None

    hv_raw_2 = "Second high-value invoice referencing the same PO"
    hv_inv_2 = Invoice(
        tenant_id=tenant_id,
        vendor_id=hv_vendor.id,
        invoice_number="INV-HV-DUPLICATE-PO-2",
        po_number_ref=hv_po.po_number,
        amount_minor=hv_po.amount_minor,
        currency=hv_po.currency,
        extracted_iban=hv_vendor.approved_iban,
        document_hash=compute_document_hash(hv_raw_2),
        raw_text=hv_raw_2,
        source_filename="hv_second.txt",
    )
    db_session.add(hv_inv_2)
    db_session.commit()
    reconcile_invoice(db_session, tenant_id, hv_inv_2.id)
    hv_case_2 = db_session.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.invoice_id == hv_inv_2.id,
        )
    )
    assert hv_case_2 is not None
    assert hv_case_2.status == ReconciliationStatus.PENDING_APPROVAL

    assert (
        api_client.post(
            f"/v1/reconciliation-cases/{hv_case_1.id}/decision",
            headers=_human_headers(tenant_id, "approve-hv-first-po"),
            json={"decision": "APPROVED", "reason": "First high-value invoice approved."},
        ).status_code
        == 200
    )
    second_blocked = api_client.post(
        f"/v1/reconciliation-cases/{hv_case_2.id}/decision",
        headers=_human_headers(tenant_id, "approve-hv-second-po"),
        json={"decision": "APPROVED", "reason": "Second approval must conflict."},
    )
    assert second_blocked.status_code == 409


def test_exception_status_transition_and_audit_trail_provenance(
    api_client: TestClient, db_session: Session
) -> None:
    tenant_id, by_scenario = _seed_and_reconcile_all(db_session)
    invoice, case = by_scenario["SCN-HV-001"]
    case.status = ReconciliationStatus.EXCEPTION
    db_session.add(
        AuditEvent(
            tenant_id=tenant_id,
            entity_type="invoice",
            entity_id=invoice.id,
            event_type="LLM_EXTRACTION_COMPLETED",
            actor_type="LLM",
            actor_id="gemini:gemini-helium",
            document_hash=invoice.document_hash,
            payload={
                "provider": "gemini",
                "model": "gemini-helium",
                "prompt_version": "invoice_extract_v1",
            },
        )
    )
    db_session.commit()

    approve_resp = api_client.post(
        f"/v1/reconciliation-cases/{case.id}/decision",
        headers=_human_headers(tenant_id, "approve-exception-001", actor_id="director.sara"),
        json={"decision": "APPROVED", "reason": "Reviewed exception and LLM provenance."},
    )
    assert approve_resp.status_code == 200
    body = approve_resp.json()
    assert body["previous_status"] == "EXCEPTION"
    assert body["status"] == "APPROVED"

    detail = api_client.get(
        f"/v1/reconciliation-cases/{case.id}",
        headers=make_auth_headers(tenant_id, roles=("reviewer",)),
    )
    assert detail.status_code == 200
    events = detail.json()["audit_events"]
    assert len(events) >= 3
    last_event = events[-1]
    assert last_event["event_type"] == AUDIT_EVENT_TYPE_APPROVED
    payload = last_event["payload"]
    assert payload["engine_version"] == ENGINE_VERSION
    assert "source_refs" in payload
    assert "discrepancy_minor_units" in payload
    assert "discrepancy_currency" in payload
    assert payload["model_metadata"] == [
        {
            "event_type": "LLM_EXTRACTION_COMPLETED",
            "provider": "gemini",
            "model": "gemini-helium",
            "prompt_version": "invoice_extract_v1",
        }
    ]


def test_actor_context_rejects_control_characters() -> None:
    with pytest.raises(ValidationError):
        ActorContext(tenant_id="bad\ntenant", actor_type="HUMAN", actor_id="alice")
    with pytest.raises(ValidationError):
        ActorContext(tenant_id="tenant_a", actor_type="HUMAN", actor_id="alice\nbob")
