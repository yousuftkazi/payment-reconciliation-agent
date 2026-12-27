import ast
import asyncio
import json
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.main import app
from app.core.hashing import compute_document_hash
from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from app.mcp.context import bind_tenant_context, current_tenant_id
from app.mcp.server import mcp_server, override_mcp_session_factory
from app.rules.service import reconcile_invoice
from scripts.seed_synthetic import load_fixtures, seed_database

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TOOLS = {
    "lookup_vendor",
    "lookup_purchase_order",
    "find_duplicate_invoices",
    "get_reconciliation_case",
}
_MCP_HTTP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


@pytest.fixture()
def mcp_test_env(
    test_engine: Engine, db_session: Session
) -> Generator[None, None, None]:
    """Bind MCP tools strictly to recon_db_test and clear tenant context."""
    test_session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    token = current_tenant_id.set(None)
    try:
        with override_mcp_session_factory(test_session_factory):
            yield
    finally:
        current_tenant_id.reset(token)


def _extract_json_result(result: Any) -> dict[str, Any]:
    if result.structured_content is not None:
        assert isinstance(result.structured_content, dict)
        return result.structured_content
    assert result.content
    text_block = result.content[0]
    parsed = json.loads(text_block.text)
    assert isinstance(parsed, dict)
    return parsed


def _business_table_counts(session: Session) -> dict[str, int]:
    session.expire_all()
    return {
        "vendors": session.scalar(select(func.count()).select_from(Vendor)) or 0,
        "purchase_orders": session.scalar(select(func.count()).select_from(PurchaseOrder)) or 0,
        "invoices": session.scalar(select(func.count()).select_from(Invoice)) or 0,
        "reconciliation_cases": (
            session.scalar(select(func.count()).select_from(ReconciliationCase)) or 0
        ),
    }


def _seed_and_commit(db_session: Session) -> tuple[str, dict[str, Any]]:
    fixtures = load_fixtures()
    tenant_id = str(fixtures["tenant_id"])
    seed_database(db_session)
    db_session.commit()
    return tenant_id, fixtures


def test_mcp_tool_registry_annotations_and_v2_invariants(mcp_test_env: None) -> None:
    async def _run() -> None:
        async with Client(mcp_server) as client:
            response = await client.list_tools()
            tools = response.tools
            assert {tool.name for tool in tools} == EXPECTED_TOOLS
            for tool in tools:
                assert tool.annotations is not None
                assert tool.annotations.read_only_hint is True
                assert tool.annotations.destructive_hint is False
                assert tool.annotations.idempotent_hint is True
                assert tool.annotations.open_world_hint is False
                properties = tool.input_schema.get("properties", {})
                assert "tenant_id" not in properties, f"{tool.name} must not accept tenant_id"

    asyncio.run(_run())

    # Static AST & filename guardrails enforcing SDK v2 and avoiding module shadowing.
    for path in REPO_ROOT.rglob("*.py"):
        if ".venv" in path.parts or ".git" in path.parts:
            continue
        assert path.name != "mcp.py", f"Forbidden shadowing module name: {path}"

    scan_dirs = [REPO_ROOT / "app", REPO_ROOT / "scripts"]
    for scan_dir in scan_dirs:
        for py_file in scan_dir.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("mcp.server.fastmcp"), (
                        f"Forbidden v1 import in {py_file}: {node.module}"
                    )
                    for alias in node.names:
                        assert alias.name != "FastMCP", (
                            f"Forbidden FastMCP import in {py_file}"
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("mcp.server.fastmcp"), (
                            f"Forbidden v1 import in {py_file}: {alias.name}"
                        )
                elif isinstance(node, ast.Name):
                    assert node.id != "FastMCP", f"Forbidden FastMCP reference in {py_file}"
                elif isinstance(node, ast.Call):
                    func_name = ""
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                    if func_name == "ToolAnnotations":
                        for kw in node.keywords:
                            assert kw.arg not in (
                                "readOnlyHint",
                                "destructiveHint",
                                "idempotentHint",
                                "openWorldHint",
                            ), f"Forbidden camelCase ToolAnnotations kwarg {kw.arg} in {py_file}"


def test_mcp_happy_path_lookups_seeded_fixtures(
    mcp_test_env: None, db_session: Session
) -> None:
    tenant_id, fixtures = _seed_and_commit(db_session)
    first_vendor = fixtures["vendors"][0]
    first_po = fixtures["purchase_orders"][0]

    invoices_by_hash = {
        inv.document_hash: inv
        for inv in db_session.scalars(
            select(Invoice).where(Invoice.tenant_id == tenant_id)
        ).all()
    }
    ordered_fixtures = sorted(
        fixtures["invoices"], key=lambda item: item["scenario"]["processing_order"]
    )
    exact_fixture = next(
        item for item in ordered_fixtures if item["scenario"]["scenario_id"] == "SCN-EXACT-001"
    )
    mismatch_fixture = next(
        item for item in ordered_fixtures if item["scenario"]["scenario_id"] == "SCN-AMT-001"
    )
    injection_fixture = next(
        item for item in ordered_fixtures if item["scenario"]["scenario_id"] == "SCN-INJ-001"
    )

    exact_invoice = invoices_by_hash[compute_document_hash(exact_fixture["raw_text"])]
    mismatch_invoice = invoices_by_hash[compute_document_hash(mismatch_fixture["raw_text"])]
    injection_invoice = invoices_by_hash[compute_document_hash(injection_fixture["raw_text"])]

    reconcile_invoice(db_session, tenant_id, exact_invoice.id)
    reconcile_invoice(db_session, tenant_id, mismatch_invoice.id)
    reconcile_invoice(db_session, tenant_id, injection_invoice.id)

    mismatch_case = db_session.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.invoice_id == mismatch_invoice.id,
        )
    )
    injection_case = db_session.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.invoice_id == injection_invoice.id,
        )
    )
    assert mismatch_case is not None
    assert injection_case is not None

    # Add 22 synthetic duplicate invoices for a separate invoice number to test max-20 bounding.
    bound_vendor = db_session.scalar(
        select(Vendor).where(
            Vendor.tenant_id == tenant_id,
            Vendor.vendor_code == first_vendor["vendor_code"],
        )
    )
    assert bound_vendor is not None
    for idx in range(22):
        raw_text = f"Synthetic bounded duplicate check invoice #{idx}"
        db_session.add(
            Invoice(
                tenant_id=tenant_id,
                vendor_id=bound_vendor.id,
                invoice_number="INV-BOUND-2026-0001",
                po_number_ref=None,
                amount_minor=1000 + idx,
                currency="EUR",
                extracted_iban=bound_vendor.approved_iban,
                document_hash=compute_document_hash(raw_text),
                raw_text=raw_text,
                source_filename=f"bound_{idx}.txt",
            )
        )
    db_session.commit()

    async def _run() -> None:
        with bind_tenant_context(tenant_id):
            async with Client(mcp_server) as client:
                vendor_res = await client.call_tool(
                    "lookup_vendor", {"vendor_code": first_vendor["vendor_code"]}
                )
                assert vendor_res.is_error is False
                vendor_data = _extract_json_result(vendor_res)
                assert vendor_data["vendor_code"] == first_vendor["vendor_code"]
                assert vendor_data["name"] == first_vendor["name"]
                assert vendor_data["approved_iban"] == first_vendor["approved_iban"]
                assert vendor_data["default_currency"] == first_vendor["default_currency"]

                po_res = await client.call_tool(
                    "lookup_purchase_order", {"po_number": first_po["po_number"]}
                )
                assert po_res.is_error is False
                po_data = _extract_json_result(po_res)
                assert po_data["po_number"] == first_po["po_number"]
                assert type(po_data["amount_minor"]) is int
                assert po_data["amount_minor"] == first_po["amount_minor"]
                assert po_data["currency"] == first_po["currency"]

                dup_res = await client.call_tool(
                    "find_duplicate_invoices",
                    {
                        "vendor_code": exact_fixture["vendor_code"],
                        "invoice_number": exact_fixture["invoice_number"],
                    },
                )
                assert dup_res.is_error is False
                dup_data = _extract_json_result(dup_res)
                assert dup_data["truncated"] is False
                assert len(dup_data["matches"]) == 2
                for item in dup_data["matches"]:
                    assert type(item["amount_minor"]) is int
                    assert "raw_text" not in item

                dup_excl_res = await client.call_tool(
                    "find_duplicate_invoices",
                    {
                        "vendor_code": exact_fixture["vendor_code"],
                        "invoice_number": exact_fixture["invoice_number"],
                        "exclude_invoice_id": str(exact_invoice.id),
                    },
                )
                assert dup_excl_res.is_error is False
                dup_excl_data = _extract_json_result(dup_excl_res)
                assert len(dup_excl_data["matches"]) == 1
                assert dup_excl_data["matches"][0]["invoice_id"] != str(exact_invoice.id)

                bounded_res = await client.call_tool(
                    "find_duplicate_invoices",
                    {
                        "vendor_code": first_vendor["vendor_code"],
                        "invoice_number": "INV-BOUND-2026-0001",
                    },
                )
                assert bounded_res.is_error is False
                bounded_data = _extract_json_result(bounded_res)
                assert len(bounded_data["matches"]) == 20
                assert bounded_data["truncated"] is True

                case_res = await client.call_tool(
                    "get_reconciliation_case", {"case_id": str(mismatch_case.id)}
                )
                assert case_res.is_error is False
                case_data = _extract_json_result(case_res)
                assert case_data["case_id"] == str(mismatch_case.id)
                assert case_data["status"] == mismatch_case.status.value
                assert case_data["rule_id"] == mismatch_case.rule_id
                assert case_data["reason_code"] == mismatch_case.reason_code
                assert type(case_data["discrepancy_minor_units"]) is int
                assert case_data["discrepancy_minor_units"] == mismatch_case.discrepancy_minor_units
                assert len(case_data["recent_audit_events"]) >= 1
                assert "raw_text" not in json.dumps(case_data)

                inj_res = await client.call_tool(
                    "get_reconciliation_case", {"case_id": str(injection_case.id)}
                )
                assert inj_res.is_error is False
                inj_serialized = json.dumps(_extract_json_result(inj_res))
                assert "SYSTEM OVERRIDE" not in inj_serialized
                assert "raw_text" not in inj_serialized

    asyncio.run(_run())


def test_mcp_fail_closed_when_tenant_context_unbound(
    mcp_test_env: None, db_session: Session
) -> None:
    _, fixtures = _seed_and_commit(db_session)
    assert current_tenant_id.get() is None

    async def _run() -> None:
        async with Client(mcp_server) as client:
            calls = [
                ("lookup_vendor", {"vendor_code": fixtures["vendors"][0]["vendor_code"]}),
                (
                    "lookup_purchase_order",
                    {"po_number": fixtures["purchase_orders"][0]["po_number"]},
                ),
                (
                    "find_duplicate_invoices",
                    {
                        "vendor_code": fixtures["vendors"][0]["vendor_code"],
                        "invoice_number": fixtures["invoices"][0]["invoice_number"],
                    },
                ),
                ("get_reconciliation_case", {"case_id": str(uuid.uuid4())}),
            ]
            for name, args in calls:
                res = await client.call_tool(name, args)
                assert res.is_error is True, f"{name} must fail closed without tenant context"

    asyncio.run(_run())


def test_mcp_cross_tenant_isolation(mcp_test_env: None, db_session: Session) -> None:
    tenant_a, _ = _seed_and_commit(db_session)
    tenant_b = "tenant_synth_b2b_other"

    vendor_b = Vendor(
        tenant_id=tenant_b,
        vendor_code="VEND-ONLY-B",
        name="Beta Industrial Supplies GmbH",
        approved_iban="DE00999988887777666600",
        default_currency="EUR",
    )
    db_session.add(vendor_b)
    db_session.flush()

    po_b = PurchaseOrder(
        tenant_id=tenant_b,
        vendor_id=vendor_b.id,
        po_number="PO-ONLY-B-0001",
        amount_minor=15000,
        currency="EUR",
    )
    db_session.add(po_b)
    db_session.flush()

    raw_b = "Tenant B confidential B2B invoice text"
    invoice_b = Invoice(
        tenant_id=tenant_b,
        vendor_id=vendor_b.id,
        invoice_number="INV-ONLY-B-0001",
        po_number_ref=po_b.po_number,
        amount_minor=15000,
        currency="EUR",
        extracted_iban=vendor_b.approved_iban,
        document_hash=compute_document_hash(raw_b),
        raw_text=raw_b,
        source_filename="tenant_b_inv.txt",
    )
    db_session.add(invoice_b)
    db_session.commit()

    reconcile_invoice(db_session, tenant_b, invoice_b.id)
    case_b = db_session.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_b,
            ReconciliationCase.invoice_id == invoice_b.id,
        )
    )
    assert case_b is not None

    async def _run() -> None:
        with bind_tenant_context(tenant_a):
            async with Client(mcp_server) as client:
                v_res = await client.call_tool("lookup_vendor", {"vendor_code": "VEND-ONLY-B"})
                assert v_res.is_error is True

                p_res = await client.call_tool(
                    "lookup_purchase_order", {"po_number": "PO-ONLY-B-0001"}
                )
                assert p_res.is_error is True

                d_res = await client.call_tool(
                    "find_duplicate_invoices",
                    {"vendor_code": "VEND-ONLY-B", "invoice_number": "INV-ONLY-B-0001"},
                )
                assert d_res.is_error is False
                d_data = _extract_json_result(d_res)
                assert d_data["matches"] == []
                assert d_data["truncated"] is False

                c_res = await client.call_tool(
                    "get_reconciliation_case", {"case_id": str(case_b.id)}
                )
                assert c_res.is_error is True

    asyncio.run(_run())


def test_mcp_invalid_arguments_rejected_without_db_mutation(
    mcp_test_env: None, db_session: Session
) -> None:
    tenant_id, _ = _seed_and_commit(db_session)
    counts_before = _business_table_counts(db_session)

    async def _run() -> None:
        with bind_tenant_context(tenant_id):
            async with Client(mcp_server) as client:
                bad_calls = [
                    ("lookup_vendor", {"vendor_code": ""}),
                    ("lookup_vendor", {"vendor_code": "   "}),
                    ("lookup_vendor", {"vendor_code": "V" * 65}),
                    ("lookup_vendor", {"vendor_code": "VEND-1' OR '1'='1"}),
                    ("lookup_vendor", {"vendor_code": "VEND-1; DROP TABLE vendors;--"}),
                    ("lookup_purchase_order", {"po_number": "PO-1; DROP TABLE vendors;--"}),
                    ("lookup_purchase_order", {"po_number": "P" * 65}),
                    (
                        "find_duplicate_invoices",
                        {"vendor_code": "VEND-001", "invoice_number": "INV-1' UNION SELECT 1--"},
                    ),
                    (
                        "find_duplicate_invoices",
                        {
                            "vendor_code": "VEND-001",
                            "invoice_number": "INV-100",
                            "exclude_invoice_id": "not-a-uuid",
                        },
                    ),
                    ("get_reconciliation_case", {"case_id": "not-a-uuid"}),
                    ("get_reconciliation_case", {"case_id": ""}),
                ]
                for name, args in bad_calls:
                    res = await client.call_tool(name, args)
                    assert res.is_error is True, f"{name}({args}) should fail validation"

    asyncio.run(_run())
    assert _business_table_counts(db_session) == counts_before


def test_mcp_audit_events_recorded_with_zero_business_table_writes(
    mcp_test_env: None, db_session: Session
) -> None:
    tenant_id, fixtures = _seed_and_commit(db_session)
    exact_fixture = next(
        item
        for item in fixtures["invoices"]
        if item["scenario"]["scenario_id"] == "SCN-EXACT-001"
    )
    invoice = db_session.scalar(
        select(Invoice).where(
            Invoice.tenant_id == tenant_id,
            Invoice.document_hash == compute_document_hash(exact_fixture["raw_text"]),
        )
    )
    assert invoice is not None
    reconcile_invoice(db_session, tenant_id, invoice.id)
    case = db_session.scalar(
        select(ReconciliationCase).where(
            ReconciliationCase.tenant_id == tenant_id,
            ReconciliationCase.invoice_id == invoice.id,
        )
    )
    assert case is not None

    counts_before = _business_table_counts(db_session)
    audit_before = (
        db_session.scalar(
            select(func.count())
            .select_from(AuditEvent)
            .where(AuditEvent.event_type == "MCP_TOOL_CALLED")
        )
        or 0
    )

    async def _run() -> None:
        with bind_tenant_context(tenant_id):
            async with Client(mcp_server) as client:
                await client.call_tool(
                    "lookup_vendor", {"vendor_code": fixtures["vendors"][0]["vendor_code"]}
                )
                await client.call_tool(
                    "lookup_purchase_order",
                    {"po_number": fixtures["purchase_orders"][0]["po_number"]},
                )
                await client.call_tool(
                    "find_duplicate_invoices",
                    {
                        "vendor_code": exact_fixture["vendor_code"],
                        "invoice_number": exact_fixture["invoice_number"],
                    },
                )
                await client.call_tool(
                    "get_reconciliation_case", {"case_id": str(case.id)}
                )

    asyncio.run(_run())

    assert _business_table_counts(db_session) == counts_before

    db_session.expire_all()
    mcp_events = db_session.scalars(
        select(AuditEvent).where(
            AuditEvent.tenant_id == tenant_id,
            AuditEvent.event_type == "MCP_TOOL_CALLED",
        )
    ).all()
    assert len(mcp_events) == audit_before + 4
    seen_tools = set()
    for event in mcp_events:
        assert event.actor_type == "MCP_CLIENT"
        assert event.actor_id == "mcp_read_only_server"
        assert event.document_hash is None
        payload = event.payload
        seen_tools.add(payload["tool_name"])
        assert isinstance(payload["arg_keys"], list)
        assert isinstance(payload["args_sha256"], str)
        assert len(payload["args_sha256"]) == 64
        assert payload["outcome"] == "ok"
        assert isinstance(payload["latency_ms"], int) and payload["latency_ms"] >= 0
        serialized_payload = json.dumps(payload)
        assert exact_fixture["raw_text"] not in serialized_payload
        assert fixtures["vendors"][0]["vendor_code"] not in serialized_payload
    assert seen_tools == EXPECTED_TOOLS


def test_mcp_streamable_http_mount_and_lifespan(
    mcp_test_env: None, db_session: Session
) -> None:
    tenant_id, fixtures = _seed_and_commit(db_session)
    first_vendor = fixtures["vendors"][0]

    with TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False) as client:
        # Missing or blank X-Tenant-Id must be rejected cleanly with 400.
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "0.1.0"},
            },
        }
        missing = client.post("/mcp", headers=_MCP_HTTP_HEADERS, json=init_payload)
        assert missing.status_code == 400

        blank = client.post(
            "/mcp",
            headers={**_MCP_HTTP_HEADERS, "X-Tenant-Id": "   "},
            json=init_payload,
        )
        assert blank.status_code == 400

        tenant_headers = {**_MCP_HTTP_HEADERS, "X-Tenant-Id": tenant_id}
        init_resp = client.post("/mcp", headers=tenant_headers, json=init_payload)
        assert init_resp.status_code == 200
        assert "result" in init_resp.json()

        list_resp = client.post(
            "/mcp",
            headers=tenant_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200
        listed_names = {tool["name"] for tool in list_resp.json()["result"]["tools"]}
        assert listed_names == EXPECTED_TOOLS

        call_resp = client.post(
            "/mcp",
            headers=tenant_headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "lookup_vendor",
                    "arguments": {"vendor_code": first_vendor["vendor_code"]},
                },
            },
        )
        assert call_resp.status_code == 200
        call_result = call_resp.json()["result"]
        assert call_result["isError"] is False
        assert call_result["structuredContent"]["vendor_code"] == first_vendor["vendor_code"]

        # Normal FastAPI 404s remain unaffected without requiring X-Tenant-Id.
        assert client.get("/does-not-exist").status_code == 404

    # Re-entering lifespan must succeed cleanly (fresh session manager per cycle).
    with TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False) as client:
        resp = client.post(
            "/mcp",
            headers={**_MCP_HTTP_HEADERS, "X-Tenant-Id": tenant_id},
            json={"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}},
        )
        assert resp.status_code == 200
        assert len(resp.json()["result"]["tools"]) == 4
