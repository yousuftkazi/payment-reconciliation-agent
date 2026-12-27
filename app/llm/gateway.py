from typing import Protocol

from app.core.config import Settings, get_settings
from app.llm.schemas import (
    ExplanationInvoiceContext,
    ExplanationResult,
    ExtractionResult,
    LLMProviderError,
)
from app.rules.schemas import ReconciliationDecision


class LLMGateway(Protocol):
    """Provider-agnostic gateway for structured extraction and explanation."""

    def extract_invoice(self, raw_text: str) -> ExtractionResult: ...

    def explain_reconciliation(
        self,
        invoice_summary: ExplanationInvoiceContext,
        decision: ReconciliationDecision,
    ) -> ExplanationResult: ...


def create_llm_gateway(settings: Settings | None = None) -> LLMGateway:
    """Instantiate the configured LLM gateway provider lazily."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()

    if provider == "gemini":
        from app.llm.providers.gemini import GeminiLLMGateway

        api_key = (
            cfg.gemini_api_key.get_secret_value() if cfg.gemini_api_key is not None else None
        )
        return GeminiLLMGateway(
            api_key=api_key,
            model=cfg.llm_model,
            timeout_ms=cfg.llm_timeout_ms,
            max_retries=cfg.llm_max_retries,
        )

    raise LLMProviderError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider!r}.")
