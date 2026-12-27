"""Model-agnostic LLM extraction and explanation gateway.

Note: Provider SDK imports (such as ``google.genai``) are strictly isolated
inside ``app/llm/providers/`` and never imported at package level.
"""

from app.llm.gateway import LLMGateway, create_llm_gateway
from app.llm.parser import (
    ExtractionParseError,
    ParsedExtractedInvoice,
    parse_amount_major_to_minor,
    parse_extracted_invoice,
)
from app.llm.schemas import (
    DiscrepancyExplanation,
    ExplanationInvoiceContext,
    ExplanationResult,
    ExtractedInvoiceFields,
    ExtractionResult,
    LLMError,
    LLMProviderError,
    LLMTimeoutError,
    LLMUsageMetadata,
    LLMValidationError,
)

__all__ = [
    "DiscrepancyExplanation",
    "ExplanationInvoiceContext",
    "ExplanationResult",
    "ExtractedInvoiceFields",
    "ExtractionParseError",
    "ExtractionResult",
    "LLMError",
    "LLMGateway",
    "LLMProviderError",
    "LLMTimeoutError",
    "LLMUsageMetadata",
    "LLMValidationError",
    "ParsedExtractedInvoice",
    "create_llm_gateway",
    "parse_amount_major_to_minor",
    "parse_extracted_invoice",
]
