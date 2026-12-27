import re
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.currency import validate_currency_code
from app.db.enums import ReconciliationStatus

TENANT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
ACTOR_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")

ActorType = Literal["HUMAN", "AGENT", "SYSTEM"]
ApprovalDecision = Literal["APPROVED", "REJECTED"]


class DecisionStatus(StrEnum):
    """Primary reconciliation verdict statuses emitted by the rules engine.

    Per AGENTS.md §4, every flagged EXCEPTION automatically routes to
    PENDING_APPROVAL so human review is mandatory before final resolution.
    """

    MATCHED = "MATCHED"
    PENDING_APPROVAL = "PENDING_APPROVAL"


class RuleId(StrEnum):
    """Stable identifiers for deterministic reconciliation rules."""

    RULE_INVALID_FINANCIAL_FIELDS = "RULE_INVALID_FINANCIAL_FIELDS"
    RULE_DUPLICATE_INVOICE = "RULE_DUPLICATE_INVOICE"
    RULE_VENDOR_NOT_FOUND = "RULE_VENDOR_NOT_FOUND"
    RULE_IBAN_MISMATCH = "RULE_IBAN_MISMATCH"
    RULE_PO_NOT_FOUND = "RULE_PO_NOT_FOUND"
    RULE_PO_ALREADY_CONSUMED = "RULE_PO_ALREADY_CONSUMED"
    RULE_CURRENCY_MISMATCH = "RULE_CURRENCY_MISMATCH"
    RULE_AMOUNT_MISMATCH = "RULE_AMOUNT_MISMATCH"
    RULE_HIGH_VALUE_THRESHOLD = "RULE_HIGH_VALUE_THRESHOLD"
    RULE_SUSPICIOUS_DOCUMENT_INSTRUCTIONS = "RULE_SUSPICIOUS_DOCUMENT_INSTRUCTIONS"
    RULE_EXACT_MATCH = "RULE_EXACT_MATCH"


class ReasonCode(StrEnum):
    """Machine-readable reason codes recorded on reconciliation decisions."""

    INVALID_FINANCIAL_FIELDS = "INVALID_FINANCIAL_FIELDS"
    DUPLICATE_INVOICE = "DUPLICATE_INVOICE"
    VENDOR_NOT_FOUND = "VENDOR_NOT_FOUND"
    IBAN_MISMATCH = "IBAN_MISMATCH"
    PO_NOT_FOUND = "PO_NOT_FOUND"
    PO_ALREADY_CONSUMED = "PO_ALREADY_CONSUMED"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    AMOUNT_MISMATCH = "AMOUNT_MISMATCH"
    ABOVE_APPROVAL_THRESHOLD = "ABOVE_APPROVAL_THRESHOLD"
    FX_POLICY_REQUIRED = "FX_POLICY_REQUIRED"
    SUSPICIOUS_INSTRUCTIONS_DETECTED = "SUSPICIOUS_INSTRUCTIONS_DETECTED"
    EXACT_MATCH = "EXACT_MATCH"


def _validate_optional_minor_units(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("discrepancy_minor_units must be an integer (not bool or float).")
    return value


def _validate_optional_currency(value: str | None) -> str | None:
    if value is None:
        return None
    return validate_currency_code(value)


class VendorInput(BaseModel):
    """Pure vendor input passed to the deterministic rules engine."""

    model_config = ConfigDict(frozen=True)

    id: uuid.UUID
    tenant_id: str
    vendor_code: str
    name: str
    approved_iban: str
    default_currency: str


class PurchaseOrderInput(BaseModel):
    """Pure purchase order input passed to the deterministic rules engine."""

    model_config = ConfigDict(frozen=True)

    id: uuid.UUID
    tenant_id: str
    vendor_id: uuid.UUID
    po_number: str
    amount_minor: Any
    currency: str


class InvoiceInput(BaseModel):
    """Pure invoice input passed to the deterministic rules engine."""

    model_config = ConfigDict(frozen=True)

    id: uuid.UUID
    tenant_id: str
    vendor_id: uuid.UUID | None = None
    invoice_number: str
    po_number_ref: str | None = None
    amount_minor: Any
    currency: str
    extracted_iban: str | None = None
    document_hash: str


class ReconciliationContext(BaseModel):
    """All inputs needed to evaluate one invoice deterministically."""

    model_config = ConfigDict(frozen=True)

    invoice: InvoiceInput
    vendor: VendorInput | None = None
    purchase_order: PurchaseOrderInput | None = None
    duplicate_invoice_id: uuid.UUID | None = None
    po_consumed_by_invoice_id: uuid.UUID | None = None
    suspicious_instructions_detected: bool = False
    approval_threshold_minor: int = 50_000
    approval_threshold_currency: str = "EUR"


class RuleFinding(BaseModel):
    """Individual rule violation detected during deterministic evaluation."""

    model_config = ConfigDict(frozen=True)

    status: DecisionStatus = DecisionStatus.PENDING_APPROVAL
    rule_id: RuleId
    reason_code: ReasonCode
    explanation: str
    discrepancy_minor_units: int | None = None
    discrepancy_currency: str | None = None

    @field_validator("discrepancy_minor_units", mode="before")
    @classmethod
    def _check_minor_units(cls, value: Any) -> int | None:
        return _validate_optional_minor_units(value)

    @field_validator("discrepancy_currency")
    @classmethod
    def _check_currency(cls, value: str | None) -> str | None:
        return _validate_optional_currency(value)

    @model_validator(mode="after")
    def _check_discrepancy_pair(self) -> "RuleFinding":
        if (self.discrepancy_minor_units is None) != (self.discrepancy_currency is None):
            raise ValueError(
                "discrepancy_minor_units and discrepancy_currency "
                "must be set together or both null."
            )
        return self


class ReconciliationDecision(BaseModel):
    """Decision contract emitted by the deterministic reconciliation engine."""

    model_config = ConfigDict(frozen=True)

    status: DecisionStatus
    rule_id: RuleId
    reason_code: ReasonCode
    source_refs: dict[str, str]
    discrepancy_minor_units: int | None = None
    discrepancy_currency: str | None = None
    explanation: str
    evaluated_at: datetime
    findings: list[RuleFinding] = Field(default_factory=list)

    @field_validator("discrepancy_minor_units", mode="before")
    @classmethod
    def _check_minor_units(cls, value: Any) -> int | None:
        return _validate_optional_minor_units(value)

    @field_validator("discrepancy_currency")
    @classmethod
    def _check_currency(cls, value: str | None) -> str | None:
        return _validate_optional_currency(value)

    @field_validator("evaluated_at")
    @classmethod
    def _check_evaluated_at_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("evaluated_at must be a timezone-aware datetime.")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _check_discrepancy_pair(self) -> "ReconciliationDecision":
        if (self.discrepancy_minor_units is None) != (self.discrepancy_currency is None):
            raise ValueError(
                "discrepancy_minor_units and discrepancy_currency "
                "must be set together or both null."
            )
        return self


class ActorContext(BaseModel):
    """Explicit caller identity for authorization and immutable audit logging."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    actor_type: ActorType
    actor_id: str

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant_id(cls, value: str) -> str:
        stripped = value.strip()
        if not TENANT_ID_RE.match(stripped):
            raise ValueError("tenant_id must be 1-64 characters matching [A-Za-z0-9._:-].")
        return stripped

    @field_validator("actor_id")
    @classmethod
    def _validate_actor_id(cls, value: str) -> str:
        stripped = value.strip()
        if not ACTOR_ID_RE.match(stripped):
            raise ValueError("actor_id must be 1-128 characters matching [A-Za-z0-9._:@/-].")
        return stripped


class CaseDecisionRequest(BaseModel):
    """Strict human approval/rejection decision payload (no actor/tenant fields)."""

    model_config = ConfigDict(extra="forbid")

    decision: ApprovalDecision
    reason: str

    @field_validator("reason")
    @classmethod
    def _validate_reason(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3 or len(stripped) > 1000:
            raise ValueError("reason must be 3-1000 characters after trimming whitespace.")
        return stripped


class CaseDecisionResult(BaseModel):
    """Domain result emitted by submit_case_decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: uuid.UUID
    invoice_id: uuid.UUID
    previous_status: ReconciliationStatus
    status: ReconciliationStatus
    decision: ApprovalDecision
    approver_id: str
    reason: str
    decided_at: datetime
    audit_event_id: uuid.UUID
