"""Read-only MCP financial lookup server (MCP Python SDK v2).

Every tool:
- Uses snake_case ToolAnnotations(read_only_hint=True, destructive_hint=False, ...).
- Never accepts ``tenant_id`` as an argument (sourced strictly from ContextVar).
- Validates inputs independently of the LLM before querying PostgreSQL.
- Executes business SELECT queries inside ``SET TRANSACTION READ ONLY``.
- Appends an MCP_TOOL_CALLED entry to ``audit_events`` in a separate short tx.
"""

import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from sqlalchemy import and_, func, or_, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AuditEvent, Invoice, PurchaseOrder, ReconciliationCase, Vendor
from app.db.session import SessionLocal
from app.mcp.audit import record_mcp_tool_audit
from app.mcp.context import require_tenant_id
from app.mcp.schemas import (
    AuditEventSummary,
    DuplicateInvoiceItem,
    DuplicateInvoicesResult,
    PurchaseOrderLookupResult,
    ReconciliationCaseLookupResult,
    VendorLookupResult,
)

_CODE_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_MAX_DUPLICATE_RESULTS = 20
_MAX_AUDIT_EVENTS = 20

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

_session_factory: sessionmaker[Session] = SessionLocal


def get_mcp_session_factory() -> sessionmaker[Session]:
    """Return the active SQLAlchemy session factory for MCP lookups and auditing."""
    return _session_factory


def set_mcp_session_factory(factory: sessionmaker[Session]) -> None:
    """Override the active SQLAlchemy session factory (e.g., for test isolation)."""
    global _session_factory
    _session_factory = factory


@contextmanager
def override_mcp_session_factory(factory: sessionmaker[Session]) -> Iterator[None]:
    """Temporarily override the MCP session factory and restore it on exit."""
    previous = _session_factory
    set_mcp_session_factory(factory)
    try:
        yield
    finally:
        set_mcp_session_factory(previous)


@contextmanager
def _read_only_session() -> Iterator[Session]:
    """Open a PostgreSQL read-only transaction for strictly SELECT-only queries."""
    session = get_mcp_session_factory()()
    try:
        session.execute(text("SET TRANSACTION READ ONLY"))
        yield session
    finally:
        session.rollback()
        session.close()


def _validate_identifier(value: str, *, field_name: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ToolError(f"Invalid {field_name}: must be a string.")
    normalized = value.strip()
    if not normalized or len(normalized) > max_length or not _CODE_RE.match(normalized):
        raise ToolError(
            f"Invalid {field_name}: must be 1-{max_length} characters matching [A-Za-z0-9._:/-]."
        )
    return normalized


def _validate_uuid(value: str, *, field_name: str) -> uuid.UUID:
    if not isinstance(value, str):
        raise ToolError(f"Invalid {field_name}: must be a valid UUID string.")
    normalized = value.strip()
    if not normalized or len(normalized) > 64:
        raise ToolError(f"Invalid {field_name}: must be a valid UUID string.")
    try:
        return uuid.UUID(normalized)
    except ValueError as exc:
        raise ToolError(f"Invalid {field_name}: must be a valid UUID string.") from exc


mcp_server = MCPServer(
    name="payment-reconciliation-lookup",
    instructions=(
        "Read-only B2B financial lookup server for payment & invoice reconciliation. "
        "All queries are strictly tenant-scoped via server context; no mutation tools exist."
    ),
)


@mcp_server.tool(annotations=READ_ONLY_ANNOTATIONS)
def lookup_vendor(vendor_code: str) -> VendorLookupResult:
    """Look up an approved vendor record by vendor_code within the current tenant."""
    tenant_id = require_tenant_id()
    start = time.perf_counter()
    outcome = "error"
    result_count: int | None = None
    entity_id: uuid.UUID | None = None
    sanitized_args: dict[str, Any] = {
        "vendor_code": vendor_code if isinstance(vendor_code, str) else ""
    }
    try:
        normalized_code = _validate_identifier(
            vendor_code, field_name="vendor_code", max_length=64
        )
        sanitized_args = {"vendor_code": normalized_code}
        with _read_only_session() as session:
            vendor = session.execute(
                select(Vendor).where(
                    Vendor.tenant_id == tenant_id,
                    Vendor.vendor_code == normalized_code,
                )
            ).scalar_one_or_none()
            if vendor is None:
                outcome = "not_found"
                raise ToolError("Vendor not found.")
            entity_id = vendor.id
            result_count = 1
            outcome = "ok"
            return VendorLookupResult(
                id=str(vendor.id),
                vendor_code=vendor.vendor_code,
                name=vendor.name,
                approved_iban=vendor.approved_iban,
                default_currency=vendor.default_currency,
            )
    except ToolError:
        if outcome == "error":
            outcome = "validation_error"
        raise
    finally:
        latency_ms = int((time.perf_counter() - start) * 1000)
        record_mcp_tool_audit(
            get_mcp_session_factory(),
            tenant_id=tenant_id,
            tool_name="lookup_vendor",
            sanitized_args=sanitized_args,
            outcome=outcome,
            latency_ms=latency_ms,
            result_count=result_count,
            entity_id=entity_id,
        )


@mcp_server.tool(annotations=READ_ONLY_ANNOTATIONS)
def lookup_purchase_order(po_number: str) -> PurchaseOrderLookupResult:
    """Look up a purchase order by po_number within the current tenant."""
    tenant_id = require_tenant_id()
    start = time.perf_counter()
    outcome = "error"
    result_count: int | None = None
    entity_id: uuid.UUID | None = None
    sanitized_args: dict[str, Any] = {"po_number": po_number if isinstance(po_number, str) else ""}
    try:
        normalized_po = _validate_identifier(po_number, field_name="po_number", max_length=64)
        sanitized_args = {"po_number": normalized_po}
        with _read_only_session() as session:
            row = session.execute(
                select(PurchaseOrder, Vendor.vendor_code)
                .join(
                    Vendor,
                    and_(
                        Vendor.tenant_id == PurchaseOrder.tenant_id,
                        Vendor.id == PurchaseOrder.vendor_id,
                    ),
                )
                .where(
                    PurchaseOrder.tenant_id == tenant_id,
                    PurchaseOrder.po_number == normalized_po,
                )
            ).one_or_none()
            if row is None:
                outcome = "not_found"
                raise ToolError("Purchase order not found.")
            po, vendor_code = row
            entity_id = po.id
            result_count = 1
            outcome = "ok"
            return PurchaseOrderLookupResult(
                id=str(po.id),
                po_number=po.po_number,
                vendor_id=str(po.vendor_id),
                vendor_code=vendor_code,
                amount_minor=int(po.amount_minor),
                currency=po.currency,
            )
    except ToolError:
        if outcome == "error":
            outcome = "validation_error"
        raise
    finally:
        latency_ms = int((time.perf_counter() - start) * 1000)
        record_mcp_tool_audit(
            get_mcp_session_factory(),
            tenant_id=tenant_id,
            tool_name="lookup_purchase_order",
            sanitized_args=sanitized_args,
            outcome=outcome,
            latency_ms=latency_ms,
            result_count=result_count,
            entity_id=entity_id,
        )


@mcp_server.tool(annotations=READ_ONLY_ANNOTATIONS)
def find_duplicate_invoices(
    vendor_code: str,
    invoice_number: str,
    exclude_invoice_id: str | None = None,
) -> DuplicateInvoicesResult:
    """Find up to 20 invoices matching (vendor_code, invoice_number) in the current tenant."""
    tenant_id = require_tenant_id()
    start = time.perf_counter()
    outcome = "error"
    result_count: int | None = None
    sanitized_args: dict[str, Any] = {
        "vendor_code": vendor_code if isinstance(vendor_code, str) else "",
        "invoice_number": invoice_number if isinstance(invoice_number, str) else "",
        "exclude_invoice_id": (
            exclude_invoice_id if isinstance(exclude_invoice_id, str) else None
        ),
    }
    try:
        normalized_vendor = _validate_identifier(
            vendor_code, field_name="vendor_code", max_length=64
        )
        normalized_invoice_number = _validate_identifier(
            invoice_number, field_name="invoice_number", max_length=128
        )
        exclude_uuid: uuid.UUID | None = None
        if exclude_invoice_id is not None:
            exclude_uuid = _validate_uuid(
                exclude_invoice_id, field_name="exclude_invoice_id"
            )
        sanitized_args = {
            "vendor_code": normalized_vendor,
            "invoice_number": normalized_invoice_number,
            "exclude_invoice_id": str(exclude_uuid) if exclude_uuid is not None else None,
        }
        with _read_only_session() as session:
            vendor_id = session.execute(
                select(Vendor.id).where(
                    Vendor.tenant_id == tenant_id,
                    Vendor.vendor_code == normalized_vendor,
                )
            ).scalar_one_or_none()
            if vendor_id is None:
                outcome = "ok"
                result_count = 0
                return DuplicateInvoicesResult(
                    vendor_code=normalized_vendor,
                    invoice_number=normalized_invoice_number,
                    matches=[],
                    truncated=False,
                )

            # Never select Invoice.raw_text so untrusted document bodies cannot leak.
            stmt = select(
                Invoice.id,
                Invoice.invoice_number,
                Invoice.amount_minor,
                Invoice.currency,
                Invoice.document_hash,
                Invoice.created_at,
            ).where(
                Invoice.tenant_id == tenant_id,
                Invoice.vendor_id == vendor_id,
                func.upper(func.btrim(Invoice.invoice_number)) == normalized_invoice_number.upper(),
            )
            if exclude_uuid is not None:
                stmt = stmt.where(Invoice.id != exclude_uuid)

            rows = session.execute(
                stmt.order_by(Invoice.created_at.asc(), Invoice.id.asc()).limit(
                    _MAX_DUPLICATE_RESULTS + 1
                )
            ).all()

            truncated = len(rows) > _MAX_DUPLICATE_RESULTS
            bounded_rows = rows[:_MAX_DUPLICATE_RESULTS]
            matches = [
                DuplicateInvoiceItem(
                    invoice_id=str(row.id),
                    invoice_number=row.invoice_number,
                    amount_minor=int(row.amount_minor),
                    currency=row.currency,
                    document_hash=row.document_hash,
                    created_at=row.created_at,
                )
                for row in bounded_rows
            ]
            result_count = len(matches)
            outcome = "ok"
            return DuplicateInvoicesResult(
                vendor_code=normalized_vendor,
                invoice_number=normalized_invoice_number,
                matches=matches,
                truncated=truncated,
            )
    except ToolError:
        if outcome == "error":
            outcome = "validation_error"
        raise
    finally:
        latency_ms = int((time.perf_counter() - start) * 1000)
        record_mcp_tool_audit(
            get_mcp_session_factory(),
            tenant_id=tenant_id,
            tool_name="find_duplicate_invoices",
            sanitized_args=sanitized_args,
            outcome=outcome,
            latency_ms=latency_ms,
            result_count=result_count,
        )


@mcp_server.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_reconciliation_case(case_id: str) -> ReconciliationCaseLookupResult:
    """Retrieve a reconciliation case summary and recent audit event summaries."""
    tenant_id = require_tenant_id()
    start = time.perf_counter()
    outcome = "error"
    result_count: int | None = None
    entity_id: uuid.UUID | None = None
    sanitized_args: dict[str, Any] = {"case_id": case_id if isinstance(case_id, str) else ""}
    try:
        case_uuid = _validate_uuid(case_id, field_name="case_id")
        sanitized_args = {"case_id": str(case_uuid)}
        with _read_only_session() as session:
            case = session.execute(
                select(ReconciliationCase).where(
                    ReconciliationCase.tenant_id == tenant_id,
                    ReconciliationCase.id == case_uuid,
                )
            ).scalar_one_or_none()
            if case is None:
                outcome = "not_found"
                raise ToolError("Reconciliation case not found.")

            # Select only safe summary metadata; never expose raw payload or document text.
            audit_rows = session.execute(
                select(
                    AuditEvent.id,
                    AuditEvent.entity_type,
                    AuditEvent.event_type,
                    AuditEvent.actor_type,
                    AuditEvent.actor_id,
                    AuditEvent.document_hash,
                    AuditEvent.created_at,
                )
                .where(
                    AuditEvent.tenant_id == tenant_id,
                    or_(
                        and_(
                            AuditEvent.entity_type == "reconciliation_case",
                            AuditEvent.entity_id == case.id,
                        ),
                        and_(
                            AuditEvent.entity_type == "invoice",
                            AuditEvent.entity_id == case.invoice_id,
                        ),
                    ),
                )
                .order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
                .limit(_MAX_AUDIT_EVENTS)
            ).all()

            entity_id = case.id
            result_count = 1
            outcome = "ok"
            return ReconciliationCaseLookupResult(
                case_id=str(case.id),
                invoice_id=str(case.invoice_id),
                purchase_order_id=(
                    str(case.purchase_order_id) if case.purchase_order_id is not None else None
                ),
                status=case.status.value,
                rule_id=case.rule_id,
                reason_code=case.reason_code,
                discrepancy_minor_units=(
                    int(case.discrepancy_minor_units)
                    if case.discrepancy_minor_units is not None
                    else None
                ),
                discrepancy_currency=case.discrepancy_currency,
                explanation=case.explanation,
                recent_audit_events=[
                    AuditEventSummary(
                        id=str(row.id),
                        entity_type=row.entity_type,
                        event_type=row.event_type,
                        actor_type=row.actor_type,
                        actor_id=row.actor_id,
                        document_hash=row.document_hash,
                        created_at=row.created_at,
                    )
                    for row in audit_rows
                ],
            )
    except ToolError:
        if outcome == "error":
            outcome = "validation_error"
        raise
    finally:
        latency_ms = int((time.perf_counter() - start) * 1000)
        record_mcp_tool_audit(
            get_mcp_session_factory(),
            tenant_id=tenant_id,
            tool_name="get_reconciliation_case",
            sanitized_args=sanitized_args,
            outcome=outcome,
            latency_ms=latency_ms,
            result_count=result_count,
            entity_id=entity_id,
        )
