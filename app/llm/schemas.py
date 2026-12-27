from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DocumentCategory = Literal["INVOICE", "CREDIT_NOTE", "UNKNOWN"]


class LLMError(Exception):
    """Base exception for LLM gateway failures."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""


class LLMValidationError(LLMError):
    """Raised when LLM output fails structured schema or JSON validation."""


class LLMProviderError(LLMError):
    """Raised when an LLM provider call fails due to configuration or API errors."""


class ExtractedInvoiceFields(BaseModel):
    """Unstructured invoice fields extracted by an LLM.

    Monetary amounts are represented strictly as raw decimal strings
    (``amount_major_str``) and converted deterministically in Python via
    ``app.llm.parser`` — never floats. Intentionally excludes ``tenant_id``
    and reconciliation verdict ``status``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vendor_code: str | None = None
    vendor_name: str | None = None
    invoice_number: str | None = None
    po_number_ref: str | None = None
    amount_major_str: str | None = None
    currency: str | None = None
    extracted_iban: str | None = None
    document_category: DocumentCategory
    suspicious_instructions_detected: bool

    @field_validator("amount_major_str", mode="before")
    @classmethod
    def _reject_float_and_bool_amount(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (float, bool)):
            raise ValueError(
                "amount_major_str must be a decimal string, never a float or boolean."
            )
        if not isinstance(value, str):
            raise ValueError("amount_major_str must be a string.")
        return value


class DiscrepancyExplanation(BaseModel):
    """Reviewer-facing explanation generated strictly from deterministic outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = Field(min_length=1, max_length=2000)
    recommended_reviewer_checks: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(
        default_factory=list, max_length=10
    )

    @field_validator("summary")
    @classmethod
    def _reject_blank_summary(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Explanation summary must not be blank.")
        return stripped


class ExplanationInvoiceContext(BaseModel):
    """Structured invoice metadata passed to explanation prompts.

    Intentionally excludes ``raw_text`` so embedded prompt-injection payloads
    from uploaded documents never enter the explanation LLM call.
    """

    model_config = ConfigDict(frozen=True)

    invoice_number: str
    po_number_ref: str | None = None
    amount_minor: int
    currency: str
    source_filename: str


class LLMUsageMetadata(BaseModel):
    """Non-sensitive token, latency, and provenance metadata for audit events."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    prompt_version: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)


class ExtractionResult(BaseModel):
    """Validated LLM extraction payload paired with usage metadata."""

    model_config = ConfigDict(frozen=True)

    extracted: ExtractedInvoiceFields
    usage: LLMUsageMetadata


class ExplanationResult(BaseModel):
    """Validated LLM explanation payload paired with usage metadata."""

    model_config = ConfigDict(frozen=True)

    explanation: DiscrepancyExplanation
    usage: LLMUsageMetadata
