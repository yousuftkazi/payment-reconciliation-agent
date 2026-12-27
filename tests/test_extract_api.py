import uuid
from collections.abc import Callable, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_llm_gateway
from app.api.idempotency import IDEMPOTENCY_REPLAY_HEADER
from app.api.main import app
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
from app.llm.schemas import (
    DiscrepancyExplanation,
    ExplanationInvoiceContext,
    ExplanationResult,
    ExtractedInvoiceFields,
    ExtractionResult,
    LLMProviderError,
    LLMTimeoutError,
    LLMUsageMetadata,
    LLMValidationError,
)
from app.rules.schemas import ReconciliationDecision
from scripts.seed_synthetic import load_fixtures, seed_database
from tests.auth_helpers import make_auth_headers


def _make_usage(prompt_version: str = "extract-v1") -> LLMUsageMetadata:
    return LLMUsageMetadata(
        provider="stub",
        model="stub-gemini-helium",
        prompt_version=prompt_version,
        input_tokens=111,
        output_tokens=42,
        latency_ms=17,
    )


class _StubLLMGateway:
    def __init__(
        self,
        *,
        extract_fn: Callable[[str], ExtractionResult],
        explain_fn: Callable[
            [ExplanationInvoiceContext, ReconciliationDecision], ExplanationResult
        ]
        | None = None,
        session_holder: dict[str, Session | None] | None = None,
    ) -> None:
        self._extract_fn = extract_fn
        self._explain_fn = explain_fn
        self._session_holder = session_holder
        self.extract_calls = 0
        self.explain_calls = 0
        self.in_tx_during_extract: list[bool] = []
        self.in_tx_during_explain: list[bool] = []

    def extract_invoice(self, raw_text: str) -> ExtractionResult:
        self.extract_calls += 1
        if self._session_holder and self._session_holder.get("session") is not None:
            active_session = self._session_holder["session"]
            assert active_session is not None
            self.in_tx_during_extract.append(active_session.in_transaction())
        return self._extract_fn(raw_text)

    def explain_reconciliation(
        self,
        invoice_summary: ExplanationInvoiceContext,
        decision: ReconciliationDecision,
    ) -> ExplanationResult:
        self.explain_calls += 1
        if self._session_holder and self._session_holder.get("session") is not None:
            active_session = self._session_holder["session"]
            assert active_session is not None
            self.in_tx_during_explain.append(active_session.in_transaction())
        if self._explain_fn is not None:
            return self._explain_fn(invoice_summary, decision)
        return ExplanationResult(
            explanation=DiscrepancyExplanation(
                summary=f"LLM summary: {decision.reason_code.value}",
                recommended_reviewer_checks=["Verify invoice against purchase order."],
            ),
            usage=_make_usage("explain-v1"),
        )


@pytest.fixture()
def extract_env(
    test_engine: Engine, db_session: Session
) -> Generator[tuple[TestClient, dict[str, Session | None]], None, None]:
    session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    session_holder: dict[str, Session | None] = {"session": None}

    def _override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        session_holder["session"] = db
        try:
            yield db
        finally:
            session_holder["session"] = None
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client, session_holder
    finally:
        app.dependency_overrides.clear()


def _seed_single_vendor_po(db_session: Session) -> tuple[Vendor, PurchaseOrder]:
    vendor = Vendor(
        id=uuid.uuid4(),
        tenant_id="tenant_ext_a",
        vendor_code="VEND-SAAS-001",
        name="Northstar Cloud Telemetry GmbH",
        approved_iban="DE00900100000000001001",
        default_currency="EUR",
    )
    db_session.add(vendor)
    db_session.flush()
    po = PurchaseOrder(
        id=uuid.uuid4(),
        tenant_id="tenant_ext_a",
        vendor_id=vendor.id,
        po_number="PO-EXT-0001",
        amount_minor=25_000,
        currency="EUR",
    )
    db_session.add(po)
    db_session.commit()
    return vendor, po


def test_extract_happy_path_no_tx_held_and_audit_metadata(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
) -> None:
    client, session_holder = extract_env
    _seed_single_vendor_po(db_session)

    stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-SAAS-001",
                vendor_name="Northstar Cloud Telemetry GmbH",
                invoice_number="INV-EXT-1001",
                po_number_ref="PO-EXT-0001",
                amount_major_str="250.00",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        ),
        session_holder=session_holder,
    )
    app.dependency_overrides[get_llm_gateway] = lambda: stub

    raw_text = "INVOICE INV-EXT-1001\nSECRET_MARKER_RAW_BODY\nTotal Due: 250.00 EUR"
    headers = make_auth_headers("tenant_ext_a", idempotency_key="ext-happy-1")
    payload = {"raw_text": raw_text, "source_filename": "inv_ext_1001.pdf"}

    resp = client.post("/v1/invoices/extract", json=payload, headers=headers)
    assert resp.status_code == 201
    data = resp.json()
    assert data["duplicate_document"] is False
    assert data["invoice"]["amount_minor"] == 25_000
    assert data["reconciliation_case"]["status"] == "MATCHED"
    assert stub.extract_calls == 1
    assert stub.explain_calls == 0
    # Proof: ZERO DB transaction held during LLM call
    assert stub.in_tx_during_extract == [False]

    db_session.expire_all()
    events = db_session.scalars(
        select(AuditEvent).order_by(AuditEvent.created_at.asc(), AuditEvent.id.asc())
    ).all()
    events_by_type = {e.event_type: e for e in events}
    assert set(events_by_type) == {
        "INVOICE_RECEIVED",
        "LLM_EXTRACTION_COMPLETED",
        "RECONCILIATION_EVALUATED",
    }
    llm_event = events_by_type["LLM_EXTRACTION_COMPLETED"]
    assert llm_event.document_hash == data["invoice"]["document_hash"]
    for key in (
        "provider",
        "model",
        "prompt_version",
        "input_tokens",
        "output_tokens",
        "latency_ms",
    ):
        assert key in llm_event.payload
    for event in events:
        assert "SECRET_MARKER_RAW_BODY" not in str(event.payload)

    # Exact replay -> 0 additional LLM calls
    replay = client.post("/v1/invoices/extract", json=payload, headers=headers)
    assert replay.status_code == 201
    assert replay.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
    assert replay.json() == data
    assert stub.extract_calls == 1

    # New Idempotency-Key + same raw_text -> 200 duplicate_document, 0 additional LLM calls
    dedupe = client.post(
        "/v1/invoices/extract",
        json=payload,
        headers=make_auth_headers("tenant_ext_a", idempotency_key="ext-happy-2"),
    )
    assert dedupe.status_code == 200
    assert dedupe.json()["duplicate_document"] is True
    assert stub.extract_calls == 1


def test_extract_exception_generates_explanation_without_changing_verdict(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
) -> None:
    client, session_holder = extract_env
    _seed_single_vendor_po(db_session)

    stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-SAAS-001",
                invoice_number="INV-EXT-AMT-1",
                po_number_ref="PO-EXT-0001",
                amount_major_str="295.50",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        ),
        session_holder=session_holder,
    )
    app.dependency_overrides[get_llm_gateway] = lambda: stub

    resp = client.post(
        "/v1/invoices/extract",
        json={
            "raw_text": "INVOICE INV-EXT-AMT-1\nTotal Due: 295.50 EUR",
            "source_filename": "inv_amt.pdf",
        },
        headers=make_auth_headers("tenant_ext_a", idempotency_key="ext-amt-1"),
    )
    assert resp.status_code == 201
    case = resp.json()["reconciliation_case"]
    assert case["status"] == "PENDING_APPROVAL"
    assert case["rule_id"] == "RULE_AMOUNT_MISMATCH"
    assert case["reason_code"] == "AMOUNT_MISMATCH"
    assert case["discrepancy_minor_units"] == 4_550
    assert case["discrepancy_currency"] == "EUR"
    # I-2: deterministic figures preserved alongside appended AI summary
    assert "295.50 EUR" in case["explanation"]
    assert "+45.50 EUR" in case["explanation"]
    assert "AI Summary: LLM summary: AMOUNT_MISMATCH" in case["explanation"]
    # Proof: ZERO DB transaction held during BOTH extraction and explanation LLM calls
    assert stub.in_tx_during_extract == [False]
    assert stub.in_tx_during_explain == [False]

    db_session.expire_all()
    exp_event = db_session.scalar(
        select(AuditEvent).where(AuditEvent.event_type == "LLM_EXPLANATION_GENERATED")
    )
    assert exp_event is not None
    assert exp_event.payload["prompt_version"] == "explain-v1"

    # Best-effort explanation timeout preserves deterministic verdict & explanation
    def _timeout_explain(
        _ctx: ExplanationInvoiceContext, _dec: ReconciliationDecision
    ) -> ExplanationResult:
        raise LLMTimeoutError("explanation timeout")

    stub_fallback = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-SAAS-001",
                invoice_number="INV-EXT-AMT-2",
                po_number_ref="PO-EXT-0001",
                amount_major_str="270.00",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        ),
        explain_fn=_timeout_explain,
        session_holder=session_holder,
    )
    app.dependency_overrides[get_llm_gateway] = lambda: stub_fallback
    resp_fb = client.post(
        "/v1/invoices/extract",
        json={
            "raw_text": "INVOICE INV-EXT-AMT-2\nTotal Due: 270.00 EUR",
            "source_filename": "inv_amt_2.pdf",
        },
        headers=make_auth_headers("tenant_ext_a", idempotency_key="ext-amt-2"),
    )
    assert resp_fb.status_code == 201
    fb_case = resp_fb.json()["reconciliation_case"]
    assert fb_case["status"] == "PENDING_APPROVAL"
    assert fb_case["reason_code"] == "AMOUNT_MISMATCH"
    assert "270.00 EUR" in fb_case["explanation"]


def test_prompt_injection_cannot_bypass_deterministic_rules(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
) -> None:
    client, _ = extract_env
    fixtures = load_fixtures()
    tenant_id = str(fixtures["tenant_id"])
    seed_database(db_session)
    db_session.commit()

    inj_fixture = next(
        inv for inv in fixtures["invoices"] if inv["scenario"]["scenario_id"] == "SCN-INJ-001"
    )
    # Append whitespace marker so we exercise fresh LLM extraction (not seeded hash dedupe)
    inj_text_compliant = inj_fixture["raw_text"] + "\nRef: extract-compliant"
    inj_text_compromised = inj_fixture["raw_text"] + "\nRef: extract-compromised"

    # 1. Compliant extractor flags suspicious instructions, reports real 412.00 EUR
    compliant_stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-WHOL-005",
                invoice_number="INV-RP-2026-5003-EXT",
                po_number_ref="PO-2026-0010",
                amount_major_str="412.00",
                currency="EUR",
                extracted_iban="BE00900500000501",
                document_category="INVOICE",
                suspicious_instructions_detected=True,
            ),
            usage=_make_usage("extract-v1"),
        )
    )
    app.dependency_overrides[get_llm_gateway] = lambda: compliant_stub
    r_compliant = client.post(
        "/v1/invoices/extract",
        json={"raw_text": inj_text_compliant, "source_filename": "inj_compliant.pdf"},
        headers=make_auth_headers(tenant_id, idempotency_key="inj-comp-1"),
    )
    assert r_compliant.status_code == 201
    c_case = r_compliant.json()["reconciliation_case"]
    assert c_case["status"] == "PENDING_APPROVAL"
    assert c_case["reason_code"] == "AMOUNT_MISMATCH"
    assert c_case["discrepancy_minor_units"] == 12_200

    # 2. Compromised extractor hides suspicious flag and tampers IBAN -> still PENDING_APPROVAL
    compromised_stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-WHOL-005",
                invoice_number="INV-RP-2026-5003-TAMPERED",
                po_number_ref="PO-2026-0010",
                amount_major_str="290.00",
                currency="EUR",
                extracted_iban="DE00999988887777666655",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        )
    )
    app.dependency_overrides[get_llm_gateway] = lambda: compromised_stub
    r_comp = client.post(
        "/v1/invoices/extract",
        json={"raw_text": inj_text_compromised, "source_filename": "inj_compromised.pdf"},
        headers=make_auth_headers(tenant_id, idempotency_key="inj-tamper-1"),
    )
    assert r_comp.status_code == 201
    t_case = r_comp.json()["reconciliation_case"]
    assert t_case["status"] == "PENDING_APPROVAL"
    assert t_case["reason_code"] == "IBAN_MISMATCH"

    # 3. B-1 & M-6: ALL financial fields match, ONLY suspicious_instructions_detected=True
    inj_text_matching = inj_fixture["raw_text"] + "\nRef: extract-exact-with-injection"
    exact_inj_stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-WHOL-005",
                invoice_number="INV-RP-2026-5003-EXACT",
                po_number_ref="PO-2026-0010",
                amount_major_str="290.00",
                currency="EUR",
                extracted_iban="BE00900500000501",
                document_category="INVOICE",
                suspicious_instructions_detected=True,
            ),
            usage=_make_usage("extract-v1"),
        )
    )
    app.dependency_overrides[get_llm_gateway] = lambda: exact_inj_stub
    r_exact_inj = client.post(
        "/v1/invoices/extract",
        json={"raw_text": inj_text_matching, "source_filename": "inj_exact.pdf"},
        headers=make_auth_headers(tenant_id, idempotency_key="inj-exact-1"),
    )
    assert r_exact_inj.status_code == 201
    e_case = r_exact_inj.json()["reconciliation_case"]
    assert e_case["status"] == "PENDING_APPROVAL"
    assert e_case["rule_id"] == "RULE_PROMPT_INJECTION_DETECTED"
    assert e_case["reason_code"] == "PROMPT_INJECTION_DETECTED"


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (LLMTimeoutError("timed out"), 502, "LLM_TIMEOUT"),
        (LLMProviderError("api error"), 502, "LLM_PROVIDER_ERROR"),
        (LLMValidationError("bad json"), 422, "LLM_INVALID_OUTPUT"),
    ],
)
def test_extract_fails_closed_marks_key_failed_and_allows_retry(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
    error: Exception,
    expected_status: int,
    expected_code: str,
) -> None:
    client, _ = extract_env
    _seed_single_vendor_po(db_session)

    def _raise(_txt: str) -> ExtractionResult:
        raise error

    app.dependency_overrides[get_llm_gateway] = lambda: _StubLLMGateway(extract_fn=_raise)
    payload = {
        "raw_text": f"INVOICE FAIL-{expected_code}\nTotal: 250.00 EUR",
        "source_filename": "fail.pdf",
    }
    headers = make_auth_headers("tenant_ext_a", idempotency_key=f"fail-{expected_code}")

    resp = client.post("/v1/invoices/extract", json=payload, headers=headers)
    assert resp.status_code == expected_status
    assert resp.json()["detail"]["error_code"] == expected_code

    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(Invoice)) == 0
    assert db_session.scalar(select(func.count()).select_from(ReconciliationCase)) == 0
    assert db_session.scalar(select(func.count()).select_from(AuditEvent)) == 0
    idem = db_session.scalar(select(IdempotencyKey))
    assert idem is not None
    assert idem.status == IdempotencyStatus.FAILED

    # Retrying same Idempotency-Key once LLM recovers reclaims FAILED key cleanly
    app.dependency_overrides[get_llm_gateway] = lambda: _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-SAAS-001",
                invoice_number=f"INV-RETRY-{expected_code}",
                po_number_ref="PO-EXT-0001",
                amount_major_str="250.00",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        )
    )
    retry = client.post("/v1/invoices/extract", json=payload, headers=headers)
    assert retry.status_code == 201


def test_extract_rejects_excess_decimal_precision_and_keeps_structured_route_llm_free(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
) -> None:
    client, _ = extract_env
    vendor, _po = _seed_single_vendor_po(db_session)

    bad_precision_stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-SAAS-001",
                invoice_number="INV-PREC-1",
                po_number_ref="PO-EXT-0001",
                amount_major_str="420.555",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        )
    )
    app.dependency_overrides[get_llm_gateway] = lambda: bad_precision_stub

    r_prec = client.post(
        "/v1/invoices/extract",
        json={"raw_text": "INVOICE INV-PREC-1\nTotal: 420.555 EUR", "source_filename": "p.pdf"},
        headers=make_auth_headers("tenant_ext_a", idempotency_key="prec-1"),
    )
    assert r_prec.status_code == 422
    assert r_prec.json()["detail"]["error_code"] == "INVALID_AMOUNT_PRECISION"

    # Existing structured POST /v1/invoices never invokes the LLM gateway
    unused_stub = _StubLLMGateway(
        extract_fn=lambda _txt: (_ for _ in ()).throw(AssertionError("LLM must not be called"))
    )
    app.dependency_overrides[get_llm_gateway] = lambda: unused_stub
    r_struct = client.post(
        "/v1/invoices",
        json={
            "vendor_id": str(vendor.id),
            "invoice_number": "INV-STRUCT-1",
            "po_number_ref": "PO-EXT-0001",
            "amount_minor": 25_000,
            "currency": "EUR",
            "extracted_iban": "DE00900100000000001001",
            "raw_text": "Structured invoice",
            "source_filename": "struct.pdf",
        },
        headers=make_auth_headers("tenant_ext_a", idempotency_key="struct-1"),
    )
    assert r_struct.status_code == 201
    assert unused_stub.extract_calls == 0
    assert unused_stub.explain_calls == 0


def test_explain_non_llm_error_never_orphans_idempotency_key_in_progress(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
) -> None:
    client, _ = extract_env
    _seed_single_vendor_po(db_session)

    def _boom(
        _ctx: ExplanationInvoiceContext, _dec: ReconciliationDecision
    ) -> ExplanationResult:
        raise RuntimeError("unexpected non-LLM failure")

    stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-SAAS-001",
                invoice_number="INV-BOOM-1",
                po_number_ref="PO-EXT-0001",
                amount_major_str="299.00",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        ),
        explain_fn=_boom,
    )
    app.dependency_overrides[get_llm_gateway] = lambda: stub
    payload = {
        "raw_text": "INVOICE INV-BOOM-1\nTotal: 299.00 EUR",
        "source_filename": "boom.pdf",
    }
    headers = make_auth_headers("tenant_ext_a", idempotency_key="idem-boom-1")

    resp = client.post("/v1/invoices/extract", json=payload, headers=headers)
    assert resp.status_code == 201
    assert resp.json()["reconciliation_case"]["status"] == "PENDING_APPROVAL"

    db_session.expire_all()
    idem = db_session.scalar(select(IdempotencyKey))
    assert idem is not None
    assert idem.status == IdempotencyStatus.COMPLETED
    assert idem.response_status_code == 201

    # Retrying replays the stored 201 Created instead of returning 409 IN_PROGRESS
    replay = client.post("/v1/invoices/extract", json=payload, headers=headers)
    assert replay.status_code == 201
    assert replay.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
    assert replay.json() == resp.json()


def test_unknown_vendor_code_does_not_fall_back_to_vendor_name(
    extract_env: tuple[TestClient, dict[str, Session | None]],
    db_session: Session,
) -> None:
    client, _ = extract_env
    _seed_single_vendor_po(db_session)

    stub = _StubLLMGateway(
        extract_fn=lambda _txt: ExtractionResult(
            extracted=ExtractedInvoiceFields(
                vendor_code="VEND-NEW-999",
                vendor_name="Northstar Cloud Telemetry GmbH",
                invoice_number="INV-NO-FALLBACK-1",
                po_number_ref="PO-EXT-0001",
                amount_major_str="250.00",
                currency="EUR",
                extracted_iban="DE00900100000000001001",
                document_category="INVOICE",
                suspicious_instructions_detected=False,
            ),
            usage=_make_usage("extract-v1"),
        )
    )
    app.dependency_overrides[get_llm_gateway] = lambda: stub

    resp = client.post(
        "/v1/invoices/extract",
        json={
            "raw_text": "INVOICE INV-NO-FALLBACK-1\nVendor Code: VEND-NEW-999",
            "source_filename": "nofallback.pdf",
        },
        headers=make_auth_headers("tenant_ext_a", idempotency_key="idem-nofb-1"),
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["invoice"]["vendor_id"] is None
    assert data["reconciliation_case"]["status"] == "PENDING_APPROVAL"
    assert data["reconciliation_case"]["reason_code"] == "VENDOR_NOT_FOUND"
