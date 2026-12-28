from typing import Protocol

from app.core.config import Settings, get_settings
from app.core.telemetry import trace_llm_call
from app.llm.schemas import (
    ExplanationInvoiceContext,
    ExplanationResult,
    ExtractionResult,
    LLMProviderError,
    LLMTimeoutError,
    LLMValidationError,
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


class TracedLLMGateway:
    """Decorator emitting allowlisted OpenTelemetry spans/metrics for any LLMGateway."""

    def __init__(self, inner: LLMGateway) -> None:
        self._inner = inner

    def extract_invoice(self, raw_text: str) -> ExtractionResult:
        with trace_llm_call("extract_invoice") as llm_trace:
            try:
                result = self._inner.extract_invoice(raw_text)
            except LLMTimeoutError as exc:
                llm_trace.record_failure("timeout", error_type=type(exc).__name__)
                raise
            except LLMProviderError as exc:
                llm_trace.record_failure("provider_error", error_type=type(exc).__name__)
                raise
            except LLMValidationError as exc:
                llm_trace.record_failure("validation_error", error_type=type(exc).__name__)
                raise
            usage = result.usage
            llm_trace.record_success(
                provider=usage.provider,
                model=usage.model,
                prompt_version=usage.prompt_version,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                latency_ms=usage.latency_ms,
                outcome="ok",
            )
            return result

    def explain_reconciliation(
        self,
        invoice_summary: ExplanationInvoiceContext,
        decision: ReconciliationDecision,
    ) -> ExplanationResult:
        with trace_llm_call("explain_reconciliation") as llm_trace:
            try:
                result = self._inner.explain_reconciliation(invoice_summary, decision)
            except Exception as exc:
                llm_trace.record_failure("error", error_type=type(exc).__name__)
                raise
            usage = result.usage
            llm_trace.record_success(
                provider=usage.provider,
                model=usage.model,
                prompt_version=usage.prompt_version,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                latency_ms=usage.latency_ms,
                outcome="ok",
            )
            return result

    def close(self) -> None:
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            close_fn()


def ensure_traced_gateway(gateway: LLMGateway) -> LLMGateway:
    """Wrap an LLMGateway with TracedLLMGateway if not already traced."""
    if isinstance(gateway, TracedLLMGateway):
        return gateway
    return TracedLLMGateway(gateway)


def create_llm_gateway(settings: Settings | None = None) -> LLMGateway:
    """Instantiate the configured LLM gateway provider lazily."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()

    if provider == "gemini":
        from app.llm.providers.gemini import GeminiLLMGateway

        api_key = (
            cfg.gemini_api_key.get_secret_value() if cfg.gemini_api_key is not None else None
        )
        raw_gateway = GeminiLLMGateway(
            api_key=api_key,
            model=cfg.llm_model,
            timeout_ms=cfg.llm_timeout_ms,
            max_retries=cfg.llm_max_retries,
        )
        return ensure_traced_gateway(raw_gateway)

    raise LLMProviderError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider!r}.")
