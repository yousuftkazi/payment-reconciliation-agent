"""OpenTelemetry tracing and metrics with strict secret/PII allowlists.

Design invariants:
- Default OFF (no-op providers) when ``OTEL_ENABLED=false`` so tests and local
  CLI runs stay silent unless explicitly opted in.
- Module-level active providers let ``telemetry_test_context()`` attach fresh
  ``InMemorySpanExporter`` / ``InMemoryMetricReader`` instances per test without
  hitting OpenTelemetry's one-shot global ``set_tracer_provider`` restriction.
- Double-instrumentation guards (``WeakSet``) protect FastAPI apps and
  SQLAlchemy engines across repeated lifespan startups in tests.
- Strict allowlist-only domain attributes: NEVER attach raw invoice text,
  IBANs, ``Authorization`` headers, JWTs, secrets, approval reasons, or
  explanation text to any span, event, or metric label.
- NEVER call ``span.record_exception(exc)``; record only ``error.type`` using
  ``type(exc).__name__`` to prevent untrusted payload or secret leaks.
"""

import importlib.util
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from weakref import WeakSet

from fastapi import FastAPI
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.instrumentation.sqlalchemy.engine import EngineTracer
from opentelemetry.metrics import Meter, NoOpMeterProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    InMemoryMetricReader,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.metrics.db_metrics import (
    create_db_client_connection_count,
)
from opentelemetry.trace import NoOpTracerProvider, Span, Status, StatusCode, Tracer
from sqlalchemy.engine import Engine

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

_INSTRUMENTATION_SCOPE = "payment-reconciliation-agent"

_tracer_provider: TracerProvider | NoOpTracerProvider = NoOpTracerProvider()
_meter_provider: MeterProvider | NoOpMeterProvider = NoOpMeterProvider()
_owned_providers: list[Any] = []
_instrumented_apps: WeakSet[Any] = WeakSet()
_instrumented_engines: WeakSet[Any] = WeakSet()

LLMOperation = Literal["extract_invoice", "explain_reconciliation"]


def get_tracer() -> Tracer:
    """Return a tracer from the currently active provider."""
    return _tracer_provider.get_tracer(_INSTRUMENTATION_SCOPE)


def get_meter() -> Meter:
    """Return a meter from the currently active provider."""
    return _meter_provider.get_meter(_INSTRUMENTATION_SCOPE)


def _resolve_otlp_signal_endpoint(base_endpoint: str | None, signal_path: str) -> str | None:
    if base_endpoint is None:
        return None
    stripped = base_endpoint.rstrip("/")
    if stripped.endswith(f"/v1/{signal_path}"):
        return stripped
    if "/v1/" in stripped:
        return stripped
    return f"{stripped}/v1/{signal_path}"


def _build_providers(settings: Settings) -> tuple[TracerProvider, MeterProvider]:
    resource = Resource.create({"service.name": settings.otel_service_name})
    exporter_kind = settings.otel_exporter

    tracer_provider = TracerProvider(resource=resource)
    metric_readers: list[MetricReader] = []

    if exporter_kind == "console":
        tracer_provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        metric_readers.append(PeriodicExportingMetricReader(ConsoleMetricExporter()))
    elif exporter_kind == "otlp":
        traces_endpoint = _resolve_otlp_signal_endpoint(
            settings.otel_exporter_otlp_endpoint, "traces"
        )
        metrics_endpoint = _resolve_otlp_signal_endpoint(
            settings.otel_exporter_otlp_endpoint, "metrics"
        )
        span_exporter = (
            OTLPSpanExporter(endpoint=traces_endpoint)
            if traces_endpoint is not None
            else OTLPSpanExporter()
        )
        metric_exporter = (
            OTLPMetricExporter(endpoint=metrics_endpoint)
            if metrics_endpoint is not None
            else OTLPMetricExporter()
        )
        tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
        metric_readers.append(PeriodicExportingMetricReader(metric_exporter))

    meter_provider = MeterProvider(resource=resource, metric_readers=metric_readers)
    return tracer_provider, meter_provider


def _instrument_app_and_engine(
    *,
    app: FastAPI | None,
    engine: Engine | None,
    tracer_provider: TracerProvider | NoOpTracerProvider,
    meter_provider: MeterProvider | NoOpMeterProvider,
) -> None:
    if (
        app is not None
        and app not in _instrumented_apps
        and not getattr(app, "_is_instrumented_by_opentelemetry", False)
    ):
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            excluded_urls="/health",
        )
        _instrumented_apps.add(app)

    if engine is not None and engine not in _instrumented_engines:
        # Disable SQL commenter and never capture bound parameter literals.
        # In sync-only environments without greenlet, SQLAlchemyInstrumentor's
        # unconditional patch of sqlalchemy.ext.asyncio raises ImportError;
        # attach EngineTracer directly to the sync Engine in that case.
        if importlib.util.find_spec("greenlet") is not None:
            instrumentor = SQLAlchemyInstrumentor()
            if not instrumentor.is_instrumented_by_opentelemetry:
                instrumentor.instrument(
                    engine=engine,
                    tracer_provider=tracer_provider,
                    meter_provider=meter_provider,
                    enable_commenter=False,
                )
            else:
                sqla_tracer = tracer_provider.get_tracer("opentelemetry.instrumentation.sqlalchemy")
                sqla_meter = meter_provider.get_meter("opentelemetry.instrumentation.sqlalchemy")
                EngineTracer(
                    sqla_tracer,
                    engine,
                    create_db_client_connection_count(sqla_meter),
                    enable_commenter=False,
                )
        else:
            sqla_tracer = tracer_provider.get_tracer("opentelemetry.instrumentation.sqlalchemy")
            sqla_meter = meter_provider.get_meter("opentelemetry.instrumentation.sqlalchemy")
            EngineTracer(
                sqla_tracer,
                engine,
                create_db_client_connection_count(sqla_meter),
                enable_commenter=False,
            )
        _instrumented_engines.add(engine)


def configure_telemetry(
    *,
    app: FastAPI | None = None,
    engine: Engine | None = None,
    settings: Settings | None = None,
) -> bool:
    """Configure OpenTelemetry tracing/metrics if enabled in settings.

    Returns True if telemetry is active, False if disabled (no-op mode).
    Safe to call multiple times on the same app/engine instances.
    """
    global _tracer_provider, _meter_provider

    cfg = settings or get_settings()
    if not cfg.otel_enabled:
        return False

    if not _owned_providers:
        tracer_provider, meter_provider = _build_providers(cfg)
        _tracer_provider = tracer_provider
        _meter_provider = meter_provider
        _owned_providers.extend([tracer_provider, meter_provider])

    _instrument_app_and_engine(
        app=app,
        engine=engine,
        tracer_provider=_tracer_provider,
        meter_provider=_meter_provider,
    )
    return True


def shutdown_telemetry() -> None:
    """Flush and shut down owned OpenTelemetry providers and reset to no-op."""
    global _tracer_provider, _meter_provider

    providers = list(_owned_providers)
    _owned_providers.clear()
    _tracer_provider = NoOpTracerProvider()
    _meter_provider = NoOpMeterProvider()

    for provider in providers:
        try:
            shutdown = getattr(provider, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            logger.warning("Failed to shut down OpenTelemetry provider cleanly.")


@contextmanager
def telemetry_test_context() -> Iterator[tuple[InMemorySpanExporter, InMemoryMetricReader]]:
    """Temporarily bind in-memory OTel span/metric exporters for isolated tests."""
    global _tracer_provider, _meter_provider

    prev_tracer_provider = _tracer_provider
    prev_meter_provider = _meter_provider

    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider(resource=Resource.create({"service.name": "test-recon"}))
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(
        resource=Resource.create({"service.name": "test-recon"}),
        metric_readers=[metric_reader],
    )

    _tracer_provider = tracer_provider
    _meter_provider = meter_provider
    try:
        yield span_exporter, metric_reader
    finally:
        _tracer_provider = prev_tracer_provider
        _meter_provider = prev_meter_provider
        span_exporter.clear()
        tracer_provider.shutdown()
        meter_provider.shutdown()


def _mark_span_error(span: Span, exc: BaseException) -> None:
    error_type = type(exc).__name__
    span.set_attribute("error.type", error_type)
    span.set_status(Status(StatusCode.ERROR, error_type))


@dataclass
class LLMTraceRecorder:
    """Allowlisted attribute/metric recorder for one LLM gateway call."""

    span: Span
    operation: LLMOperation
    _recorded: bool = False
    provider: str = "unknown"
    model: str = "unknown"
    outcome: str = "error"
    latency_ms: int = 0

    def record_success(
        self,
        *,
        provider: str,
        model: str,
        prompt_version: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        outcome: str = "ok",
    ) -> None:
        self.provider = provider
        self.model = model
        self.outcome = outcome
        self.latency_ms = max(0, int(latency_ms))
        self.span.set_attribute("llm.provider", provider)
        self.span.set_attribute("llm.model", model)
        self.span.set_attribute("llm.prompt_version", prompt_version)
        self.span.set_attribute("llm.input_tokens", max(0, int(input_tokens)))
        self.span.set_attribute("llm.output_tokens", max(0, int(output_tokens)))
        self.span.set_attribute("llm.latency_ms", self.latency_ms)
        self.span.set_attribute("llm.outcome", outcome)

        meter = get_meter()
        token_counter = meter.create_counter(
            "recon.llm.tokens",
            unit="tokens",
            description="LLM tokens consumed by operation and direction.",
        )
        base_attrs = {
            "llm.operation": self.operation,
            "llm.provider": provider,
            "llm.model": model,
        }
        token_counter.add(max(0, int(input_tokens)), {**base_attrs, "llm.token_type": "input"})
        token_counter.add(max(0, int(output_tokens)), {**base_attrs, "llm.token_type": "output"})
        self._recorded = True

    def record_failure(
        self,
        outcome: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        error_type: str | None = None,
        latency_ms: int | None = None,
    ) -> None:
        if provider is not None:
            self.provider = provider
            self.span.set_attribute("llm.provider", provider)
        if model is not None:
            self.model = model
            self.span.set_attribute("llm.model", model)
        if latency_ms is not None:
            self.latency_ms = max(0, int(latency_ms))
            self.span.set_attribute("llm.latency_ms", self.latency_ms)
        self.outcome = outcome
        self.span.set_attribute("llm.outcome", outcome)
        if error_type is not None:
            self.span.set_attribute("error.type", error_type)
            self.span.set_status(Status(StatusCode.ERROR, error_type))
        self._recorded = True


@contextmanager
def trace_llm_call(operation: LLMOperation) -> Iterator[LLMTraceRecorder]:
    """Emit allowlisted span and metrics around an LLM gateway call."""
    start = time.perf_counter()
    with get_tracer().start_as_current_span(f"llm.{operation}") as span:
        recorder = LLMTraceRecorder(span=span, operation=operation)
        try:
            yield recorder
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            if not recorder._recorded:
                recorder.record_failure(
                    "error",
                    error_type=type(exc).__name__,
                    latency_ms=elapsed_ms,
                )
            else:
                _mark_span_error(span, exc)
            raise
        finally:
            elapsed_ms = recorder.latency_ms or int((time.perf_counter() - start) * 1000)
            metric_attrs = {
                "llm.operation": operation,
                "llm.provider": recorder.provider,
                "llm.model": recorder.model,
                "llm.outcome": recorder.outcome,
            }
            meter = get_meter()
            meter.create_counter(
                "recon.llm.calls",
                unit="1",
                description="Total LLM gateway calls.",
            ).add(1, metric_attrs)
            meter.create_histogram(
                "recon.llm.latency_ms",
                unit="ms",
                description="LLM gateway call latency in milliseconds.",
            ).record(elapsed_ms, metric_attrs)


@dataclass
class EvaluationTraceRecorder:
    """Allowlisted attribute recorder for deterministic reconciliation."""

    span: Span
    status: str = "error"
    rule_id: str = "unknown"
    reason_code: str = "unknown"

    def record_decision(self, *, status: str, rule_id: str, reason_code: str) -> None:
        self.status = status
        self.rule_id = rule_id
        self.reason_code = reason_code
        self.span.set_attribute("reconciliation.status", status)
        self.span.set_attribute("reconciliation.rule_id", rule_id)
        self.span.set_attribute("reconciliation.reason_code", reason_code)


@contextmanager
def trace_reconciliation_evaluation(tenant_id: str) -> Iterator[EvaluationTraceRecorder]:
    """Emit allowlisted span and metrics around deterministic rule evaluation."""
    start = time.perf_counter()
    with get_tracer().start_as_current_span("reconciliation.evaluate") as span:
        span.set_attribute("tenant.id", tenant_id)
        recorder = EvaluationTraceRecorder(span=span)
        try:
            yield recorder
        except Exception as exc:
            _mark_span_error(span, exc)
            raise
        finally:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            metric_attrs = {
                "tenant.id": tenant_id,
                "reconciliation.status": recorder.status,
                "reconciliation.rule_id": recorder.rule_id,
                "reconciliation.reason_code": recorder.reason_code,
            }
            meter = get_meter()
            meter.create_counter(
                "recon.evaluations",
                unit="1",
                description="Total deterministic reconciliation evaluations.",
            ).add(1, metric_attrs)
            meter.create_histogram(
                "recon.evaluation.duration_ms",
                unit="ms",
                description="Deterministic reconciliation evaluation duration in milliseconds.",
            ).record(elapsed_ms, metric_attrs)


@dataclass
class MCPToolTraceRecorder:
    """Allowlisted attribute recorder for read-only MCP tool invocations."""

    span: Span
    outcome: str = "error"
    latency_ms: int = 0

    def record_outcome(self, outcome: str, *, latency_ms: int) -> None:
        self.outcome = outcome
        self.latency_ms = max(0, int(latency_ms))
        self.span.set_attribute("mcp.outcome", outcome)


@contextmanager
def trace_mcp_tool_call(tenant_id: str, tool_name: str) -> Iterator[MCPToolTraceRecorder]:
    """Emit allowlisted span and metrics around a read-only MCP tool call."""
    start = time.perf_counter()
    with get_tracer().start_as_current_span("mcp.tool_call") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("mcp.tool_name", tool_name)
        recorder = MCPToolTraceRecorder(span=span)
        try:
            yield recorder
        except Exception as exc:
            _mark_span_error(span, exc)
            raise
        finally:
            elapsed_ms = recorder.latency_ms or int((time.perf_counter() - start) * 1000)
            metric_attrs = {
                "tenant.id": tenant_id,
                "mcp.tool_name": tool_name,
                "mcp.outcome": recorder.outcome,
            }
            meter = get_meter()
            meter.create_counter(
                "recon.mcp.tool_calls",
                unit="1",
                description="Total read-only MCP tool calls.",
            ).add(1, metric_attrs)
            meter.create_histogram(
                "recon.mcp.tool_latency_ms",
                unit="ms",
                description="Read-only MCP tool latency in milliseconds.",
            ).record(elapsed_ms, metric_attrs)


@dataclass
class ApprovalTraceRecorder:
    """Allowlisted attribute recorder for human approval decisions."""

    span: Span
    outcome: str = "error"

    def record_outcome(self, outcome: str) -> None:
        self.outcome = outcome
        self.span.set_attribute("approval.outcome", outcome)


@contextmanager
def trace_approval_decision(
    tenant_id: str,
    decision: str,
    actor_type: str,
) -> Iterator[ApprovalTraceRecorder]:
    """Emit allowlisted span and metrics around a human approval decision."""
    with get_tracer().start_as_current_span("reconciliation.approval") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("approval.decision", decision)
        span.set_attribute("actor.type", actor_type)
        recorder = ApprovalTraceRecorder(span=span)
        try:
            yield recorder
        except Exception as exc:
            _mark_span_error(span, exc)
            raise
        finally:
            meter = get_meter()
            meter.create_counter(
                "recon.approvals",
                unit="1",
                description="Total reconciliation approval decision attempts.",
            ).add(
                1,
                {
                    "tenant.id": tenant_id,
                    "approval.decision": decision,
                    "actor.type": actor_type,
                    "approval.outcome": recorder.outcome,
                },
            )
