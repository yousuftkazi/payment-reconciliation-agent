"""Strict read-only Pydantic v2 output schemas for MCP lookup tools.

All monetary values are exact integer minor units alongside ISO 4217 currency
codes. Full invoice raw_text bodies and unredacted audit payloads are never
returned by these schemas.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

MAX_EXPLANATION_CHARS = 2000


class _ReadOnlySchema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class VendorLookupResult(_ReadOnlySchema):
    id: str
    vendor_code: str
    name: str
    approved_iban: str
    default_currency: str


class PurchaseOrderLookupResult(_ReadOnlySchema):
    id: str
    po_number: str
    vendor_id: str
    vendor_code: str
    amount_minor: int
    currency: str


class DuplicateInvoiceItem(_ReadOnlySchema):
    invoice_id: str
    invoice_number: str
    amount_minor: int
    currency: str
    document_hash: str
    created_at: datetime


class DuplicateInvoicesResult(_ReadOnlySchema):
    vendor_code: str
    invoice_number: str
    matches: list[DuplicateInvoiceItem]
    truncated: bool


class AuditEventSummary(_ReadOnlySchema):
    id: str
    entity_type: str
    event_type: str
    actor_type: str
    actor_id: str
    document_hash: str | None
    created_at: datetime


class ReconciliationCaseLookupResult(_ReadOnlySchema):
    case_id: str
    invoice_id: str
    purchase_order_id: str | None
    status: str
    rule_id: str | None
    reason_code: str | None
    discrepancy_minor_units: int | None
    discrepancy_currency: str | None
    explanation: str | None = Field(default=None, max_length=MAX_EXPLANATION_CHARS)
    recent_audit_events: list[AuditEventSummary]
