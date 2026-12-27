import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Final, Literal

from app.core.currency import major_to_minor, validate_currency_code
from app.llm.schemas import ExtractedInvoiceFields

_STRICT_DECIMAL_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
MAX_BIGINT_MINOR: Final[int] = 9_223_372_036_854_775_807


class ExtractionParseError(ValueError):
    """Raised when LLM-extracted fields fail deterministic financial validation."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class ParsedExtractedInvoice:
    """Deterministically validated invoice fields ready for DB persistence."""

    vendor_code: str | None
    vendor_name: str | None
    invoice_number: str
    po_number_ref: str | None
    amount_minor: int
    currency: str
    extracted_iban: str | None
    document_category: Literal["INVOICE"]


def _clean_optional_str(value: str | None, *, max_length: int, field_name: str) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > max_length:
        raise ExtractionParseError(
            "EXTRACTED_FIELD_TOO_LONG",
            f"Extracted field {field_name!r} exceeds maximum length of {max_length}.",
        )
    return stripped


def parse_amount_major_to_minor(amount_major_str: str, currency: str) -> tuple[int, str]:
    """Convert a raw decimal string and ISO 4217 code to exact integer minor units.

    Never uses ``float`` and never silently rounds sub-minor decimal digits.
    """
    if isinstance(amount_major_str, (float, bool)) or not isinstance(amount_major_str, str):
        raise ExtractionParseError(
            "INVALID_AMOUNT_FORMAT",
            "amount_major_str must be a decimal string (never float or bool).",
        )

    if not isinstance(currency, str):
        raise ExtractionParseError(
            "INVALID_CURRENCY",
            "currency must be an uppercase 3-letter ISO 4217 code.",
        )

    try:
        validated_currency = validate_currency_code(currency)
    except (TypeError, ValueError) as exc:
        raise ExtractionParseError("INVALID_CURRENCY", str(exc)) from exc

    cleaned = amount_major_str.strip()
    if not _STRICT_DECIMAL_RE.match(cleaned):
        raise ExtractionParseError(
            "INVALID_AMOUNT_FORMAT",
            f"Invalid decimal amount string: {amount_major_str!r}.",
        )

    try:
        dec_amount = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ExtractionParseError(
            "INVALID_AMOUNT_FORMAT",
            f"Could not parse decimal amount: {amount_major_str!r}.",
        ) from exc

    try:
        amount_minor = major_to_minor(dec_amount, validated_currency)
    except (TypeError, ValueError) as exc:
        raise ExtractionParseError("INVALID_AMOUNT_PRECISION", str(exc)) from exc

    if amount_minor <= 0:
        raise ExtractionParseError(
            "INVALID_AMOUNT_NON_POSITIVE",
            f"Invoice amount must be greater than zero, got {amount_major_str!r}.",
        )
    if amount_minor > MAX_BIGINT_MINOR:
        raise ExtractionParseError(
            "INVALID_AMOUNT_OUT_OF_RANGE",
            "Invoice amount exceeds supported integer minor-unit maximum.",
        )

    return amount_minor, validated_currency


def parse_extracted_invoice(extracted: ExtractedInvoiceFields) -> ParsedExtractedInvoice:
    """Validate and convert LLM-extracted fields into deterministic persistence values."""
    if extracted.document_category != "INVOICE":
        raise ExtractionParseError(
            "UNSUPPORTED_DOCUMENT_CATEGORY",
            f"Unsupported document category {extracted.document_category!r}; expected 'INVOICE'.",
        )

    invoice_number = _clean_optional_str(
        extracted.invoice_number, max_length=128, field_name="invoice_number"
    )
    if invoice_number is None:
        raise ExtractionParseError(
            "MISSING_INVOICE_NUMBER",
            "Extracted document is missing invoice_number.",
        )

    if extracted.amount_major_str is None:
        raise ExtractionParseError(
            "MISSING_AMOUNT",
            "Extracted document is missing amount_major_str.",
        )

    if extracted.currency is None:
        raise ExtractionParseError(
            "MISSING_CURRENCY",
            "Extracted document is missing currency.",
        )

    amount_minor, currency = parse_amount_major_to_minor(
        extracted.amount_major_str, extracted.currency
    )

    return ParsedExtractedInvoice(
        vendor_code=_clean_optional_str(
            extracted.vendor_code, max_length=64, field_name="vendor_code"
        ),
        vendor_name=_clean_optional_str(
            extracted.vendor_name, max_length=255, field_name="vendor_name"
        ),
        invoice_number=invoice_number,
        po_number_ref=_clean_optional_str(
            extracted.po_number_ref, max_length=64, field_name="po_number_ref"
        ),
        amount_minor=amount_minor,
        currency=currency,
        extracted_iban=_clean_optional_str(
            extracted.extracted_iban, max_length=34, field_name="extracted_iban"
        ),
        document_category="INVOICE",
    )
