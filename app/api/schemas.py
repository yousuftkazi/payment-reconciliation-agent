import re
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import get_settings
from app.core.currency import validate_currency_code
from app.core.hashing import canonicalize_raw_text, compute_document_hash
from app.db.enums import ReconciliationStatus
from app.llm.sanitizer import MAX_INVOICE_TEXT_CHARS, validate_raw_invoice_text
from app.rules.schemas import ApprovalDecision, CaseDecisionRequest

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
MAX_RAW_TEXT_LENGTH = MAX_INVOICE_TEXT_CHARS

__all__ = [
    "ApprovalDecision",
    "AuditEventResponse",
    "CaseDecisionRequest",
    "CaseDecisionResponse",
    "InvoiceDetailResponse",
    "InvoiceExtractRequest",
    "InvoiceIngestRequest",
    "InvoiceIngestResponse",
    "InvoiceSummaryResponse",
    "MAX_RAW_TEXT_LENGTH",
    "PendingApprovalItem",
    "PendingApprovalListResponse",
    "ReconciliationCaseDetailResponse",
    "ReconciliationCaseListResponse",
    "ReconciliationCaseSummaryResponse",
    "canonicalize_raw_text",
    "compute_document_hash",
]


class InvoiceIngestRequest(BaseModel):
    """Strict request schema for POST /v1/invoices.

    ``extra="forbid"`` rejects unexpected fields including any ``tenant_id``
    supplied in the JSON body.
    """

    model_config = ConfigDict(extra="forbid")

    vendor_id: uuid.UUID | None = None
    vendor_code: str | None = Field(default=None, max_length=64)
    invoice_number: str = Field(min_length=1, max_length=128)
    po_number_ref: str | None = Field(default=None, max_length=64)
    amount_minor: int
    currency: str
    extracted_iban: str | None = Field(default=None, max_length=34)
    raw_text: str = Field(min_length=1)
    source_filename: str = Field(min_length=1, max_length=255)
    document_hash: str | None = None

    @field_validator("vendor_code")
    @classmethod
    def _validate_vendor_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("vendor_code must not be blank.")
        return stripped

    @field_validator("invoice_number", "source_filename")
    @classmethod
    def _validate_non_blank_str(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("po_number_ref", "extracted_iban")
    @classmethod
    def _normalize_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("raw_text")
    @classmethod
    def _validate_raw_text(cls, value: str) -> str:
        validate_raw_invoice_text(value, max_chars=get_settings().max_invoice_text_chars)
        canonical = canonicalize_raw_text(value)
        if not canonical.strip():
            raise ValueError("raw_text must not be blank.")
        return canonical

    @field_validator("amount_minor", mode="before")
    @classmethod
    def _validate_strict_positive_int(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                "amount_minor must be a strict integer (no floats, bools, or strings)."
            )
        if value <= 0:
            raise ValueError("amount_minor must be greater than zero.")
        return value

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return validate_currency_code(value)

    @field_validator("document_hash")
    @classmethod
    def _validate_document_hash(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not _SHA256_HEX_RE.match(stripped):
            raise ValueError("document_hash must be a 64-character hexadecimal SHA-256 digest.")
        return stripped.lower()

    @model_validator(mode="after")
    def _verify_document_hash(self) -> "InvoiceIngestRequest":
        if self.document_hash is not None:
            expected = compute_document_hash(self.raw_text)
            if self.document_hash != expected:
                raise ValueError("document_hash does not match SHA-256 of raw_text.")
        return self


class InvoiceExtractRequest(BaseModel):
    """Strict request schema for POST /v1/invoices/extract.

    ``extra="forbid"`` rejects unexpected fields including any ``tenant_id``
    supplied in the JSON body.
    """

    model_config = ConfigDict(extra="forbid")

    raw_text: str = Field(min_length=1)
    source_filename: str = Field(min_length=1, max_length=255)
    document_hash: str | None = None

    @field_validator("raw_text")
    @classmethod
    def _validate_raw_text(cls, value: str) -> str:
        validate_raw_invoice_text(value, max_chars=get_settings().max_invoice_text_chars)
        canonical = canonicalize_raw_text(value)
        if not canonical.strip():
            raise ValueError("raw_text must not be blank.")
        return canonical

    @field_validator("source_filename")
    @classmethod
    def _validate_source_filename(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("document_hash")
    @classmethod
    def _validate_document_hash(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not _SHA256_HEX_RE.match(stripped):
            raise ValueError("document_hash must be a 64-character hexadecimal SHA-256 digest.")
        return stripped.lower()

    @model_validator(mode="after")
    def _verify_document_hash(self) -> "InvoiceExtractRequest":
        if self.document_hash is not None:
            expected = compute_document_hash(self.raw_text)
            if self.document_hash != expected:
                raise ValueError("document_hash does not match SHA-256 of raw_text.")
        return self


class AuditEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    entity_type: str
    entity_id: uuid.UUID
    event_type: str
    actor_type: str
    actor_id: str
    document_hash: str | None
    payload: dict[str, Any]
    created_at: datetime


class InvoiceSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tenant_id: str
    vendor_id: uuid.UUID | None
    invoice_number: str
    po_number_ref: str | None
    amount_minor: int
    currency: str
    extracted_iban: str | None
    document_hash: str
    source_filename: str
    created_at: datetime


class ReconciliationCaseSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tenant_id: str
    invoice_id: uuid.UUID
    purchase_order_id: uuid.UUID | None
    status: ReconciliationStatus
    rule_id: str | None
    reason_code: str | None
    discrepancy_minor_units: int | None
    discrepancy_currency: str | None
    source_refs: dict[str, Any]
    rule_findings: list[dict[str, Any]]
    explanation: str | None
    created_at: datetime
    updated_at: datetime


class InvoiceDetailResponse(InvoiceSummaryResponse):
    reconciliation_case: ReconciliationCaseSummaryResponse | None = None


class ReconciliationCaseDetailResponse(ReconciliationCaseSummaryResponse):
    invoice: InvoiceSummaryResponse
    audit_events: list[AuditEventResponse]


class ReconciliationCaseListResponse(BaseModel):
    items: list[ReconciliationCaseSummaryResponse]
    total: int
    limit: int
    offset: int


class InvoiceIngestResponse(BaseModel):
    invoice: InvoiceSummaryResponse
    reconciliation_case: ReconciliationCaseSummaryResponse
    duplicate_document: bool


class CaseDecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: uuid.UUID
    invoice_id: uuid.UUID
    previous_status: ReconciliationStatus
    status: ReconciliationStatus
    decision: ApprovalDecision
    approver_id: str
    reason: str
    decided_at: datetime
    audit_event_id: uuid.UUID


class PendingApprovalItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: uuid.UUID
    invoice_id: uuid.UUID
    invoice_number: str
    vendor_code: str | None
    amount_minor: int
    currency: str
    discrepancy_minor_units: int | None
    discrepancy_currency: str | None
    rule_id: str | None
    reason_code: str | None
    explanation: str | None
    status: ReconciliationStatus
    created_at: datetime


class PendingApprovalListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[PendingApprovalItem]
    total: int
    limit: int
    offset: int
