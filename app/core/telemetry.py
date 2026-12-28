"""OpenTelemetry tracing and metrics with strict secret/PII allowlists.

Design invariants:
- Default OFF (no-op providers) when ``OTEL_ENABLED=false`` so tests and local
  CLI runs stay silent unless explicitly opted in.
- Module-level delegating TracerProvider/MeterProvider proxies ensure FastAPI
  and SQLAlchemy auto-instrumentors always route to the currently active
  provider across lifespan restarts and ``telemetry_test_context()`` swaps.
- ``_SanitizingSpanExporter`` wraps every span exporter to strip
  ``exception.message``, ``exception.stacktrace``, sensitive header keys, and
  raw error status descriptions before spans leave the process.
- Metric instruments are cached per active MeterProvider; ``tenant.id`` lives
  on trace spans only (never on metric labels) to keep cardinality bounded.
- Double-instrumentation guards (``WeakSet``) protect FastAPI apps and
  SQLAlchemy engines across repeated lifespan startups in tests.
- Strict allowlist-only domain attributes: NEVER attach raw invoice text,
  IBANs, ``Authorization`` headers, JWTs, secrets, approval reasons, or
  explanation text to any span, event, or metric label.
"""

import importlib.util
import logging
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from weakref import WeakSet

from fastapi import FastAPI
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.instrumentation.sqlalchemy.engine import EngineTracer
from opentelemetry.metrics import (
    CallbackOptions,
    Counter,
    Histogram,
    Meter,
    MeterProvider,
    NoOpMeterProvider,
    ObservableCounter,
    ObservableGauge,
    ObservableUpDownCounter,
    UpDownCounter,
)
from opentelemetry.sdk.metrics import MeterProvider as SDKMeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    InMemoryMetricReader,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.metrics.db_metrics import (
    create_db_client_connection_count,
)
from opentelemetry.trace import (
    Link,
    NoOpTracerProvider,
    Span,
    SpanKind,
    Status,
    StatusCode,
    Tracer,
    TracerProvider,
    use_span,
)
from opentelemetry.util import types as otel_types
from sqlalchemy.engine import Engine

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

_INSTRUMENTATION_SCOPE = "payment-reconciliation-agent"
_OTLP_SIGNAL_SUFFIX_RE = re.compile(r"/v1/(?:traces|metrics|logs)$", re.IGNORECASE)

_FORBIDDEN_SPAN_ATTR_KEYS = frozenset(
    {
        "exception.message",
        "exception.stacktrace",
        "http.request.header.authorization",
        "http.request.header.cookie",
        "http.response.header.set-cookie",
    }
)
_FORBIDDEN_SPAN_ATTR_SUFFIXES = (
    ".authorization",
    ".cookie",
    ".set-cookie",
    ".secret",
    ".api_key",
)

_tracer_provider: SDKTracerProvider | NoOpTracerProvider = NoOpTracerProvider()
_meter_provider: SDKMeterProvider | NoOpMeterProvider = NoOpMeterProvider()
_owned_providers: list[Any] = []
_instrumented_apps: WeakSet[Any] = WeakSet()
_instrumented_engines: WeakSet[Any] = WeakSet()

LLMOperation = Literal["extract_invoice", "explain_reconciliation"]


def _is_forbidden_attr_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _FORBIDDEN_SPAN_ATTR_KEYS or lowered.endswith(_FORBIDDEN_SPAN_ATTR_SUFFIXES)


def _sanitize_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if attributes is None:
        return None
    return {
        key: value
        for key, value in attributes.items()
        if not _is_forbidden_attr_key(key)
    }


def _sanitize_span(span: ReadableSpan) -> ReadableSpan:
    """Strip exception messages, stacktraces, and sensitive headers from a span."""
    raw_attrs = dict(span.attributes) if span.attributes else {}
    safe_attrs = _sanitize_attributes(raw_attrs) or {}

    detected_error_type: str | None = None
    if isinstance(safe_attrs.get("error.type"), str) and safe_attrs["error.type"]:
        detected_error_type = str(safe_attrs["error.type"])

    safe_events: list[Event] = []
    for event in span.events or ():
        ev_attrs = dict(event.attributes) if event.attributes else {}
        if event.name == "exception":
            exc_type = ev_attrs.get("exception.type")
            if isinstance(exc_type, str) and exc_type and detected_error_type is None:
                detected_error_type = exc_type
            filtered: dict[str, Any] = {}
            if "exception.type" in ev_attrs:
                filtered["exception.type"] = ev_attrs["exception.type"]
            if "exception.escaped" in ev_attrs:
                filtered["exception.escaped"] = ev_attrs["exception.escaped"]
            safe_events.append(
                Event(name=event.name, attributes=filtered, timestamp=event.timestamp)
            )
        else:
            safe_events.append(
                Event(
                    name=event.name,
                    attributes=_sanitize_attributes(ev_attrs),
                    timestamp=event.timestamp,
                )
            )

    status = span.status
    if status.status_code == StatusCode.ERROR and status.description:
        safe_description = detected_error_type or "error"
        status = Status(StatusCode.ERROR, safe_description)

    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=safe_attrs,
        events=safe_events,
        links=span.links,
        kind=span.kind,
        status=status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class _SanitizingSpanExporter(SpanExporter):
    """Wrap any SpanExporter so sensitive fields are stripped before export."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        sanitized = [_sanitize_span(span) for span in spans]
        return self._inner.export(sanitized)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


class _DelegatingTracer(Tracer):
    """Tracer proxy that always delegates to the active module TracerProvider."""

    def __init__(
        self,
        instrumenting_module_name: str,
        instrumenting_library_version: str | None = None,
        schema_url: str | None = None,
        attributes: otel_types.Attributes = None,
    ) -> None:
        self._name = instrumenting_module_name
        self._version = instrumenting_library_version
        self._schema_url = schema_url
        self._attributes = attributes

    def _current(self) -> Tracer:
        return _tracer_provider.get_tracer(
            self._name,
            self._version,
            self._schema_url,
            self._attributes,
        )

    def start_span(
        self,
        name: str,
        context: Context | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: otel_types.Attributes = None,
        links: Sequence[Link] | None = (),
        start_time: int | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
    ) -> Span:
        return self._current().start_span(
            name=name,
            context=context,
            kind=kind,
            attributes=attributes,
            links=links,
            start_time=start_time,
            record_exception=record_exception,
            set_status_on_exception=set_status_on_exception,
        )

    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        context: Context | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: otel_types.Attributes = None,
        links: Sequence[Link] | None = (),
        start_time: int | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
        end_on_exit: bool = True,
    ) -> Iterator[Span]:
        span = self.start_span(
            name=name,
            context=context,
            kind=kind,
            attributes=attributes,
            links=links,
            start_time=start_time,
            record_exception=record_exception,
            set_status_on_exception=set_status_on_exception,
        )
        with use_span(
            span,
            end_on_exit=end_on_exit,
            record_exception=record_exception,
            set_status_on_exception=set_status_on_exception,
        ) as active_span:
            yield active_span


class _DelegatingTracerProvider(TracerProvider):
    """TracerProvider proxy passed to auto-instrumentors to survive restarts."""

    def get_tracer(
        self,
        instrumenting_module_name: str,
        instrumenting_library_version: str | None = None,
        schema_url: str | None = None,
        attributes: otel_types.Attributes = None,
    ) -> Tracer:
        return _DelegatingTracer(
            instrumenting_module_name=instrumenting_module_name,
            instrumenting_library_version=instrumenting_library_version,
            schema_url=schema_url,
            attributes=attributes,
        )


class _DelegatingCounter(Counter):
    def __init__(
        self,
        meter: "_DelegatingMeter",
        name: str,
        unit: str,
        description: str,
    ) -> None:
        super().__init__(name, unit=unit, description=description)
        self._meter = meter
        self._instrument_name = name
        self._instrument_unit = unit
        self._instrument_description = description
        self._cache: tuple[int, Counter] | None = None

    def _current(self) -> Counter:
        provider_id = id(_meter_provider)
        if self._cache is None or self._cache[0] != provider_id:
            counter = self._meter._current_meter().create_counter(
                self._instrument_name,
                unit=self._instrument_unit,
                description=self._instrument_description,
            )
            self._cache = (provider_id, counter)
        return self._cache[1]

    def add(
        self,
        amount: int | float,
        attributes: otel_types.Attributes = None,
        context: Context | None = None,
    ) -> None:
        self._current().add(amount, attributes=attributes, context=context)


class _DelegatingUpDownCounter(UpDownCounter):
    def __init__(
        self,
        meter: "_DelegatingMeter",
        name: str,
        unit: str,
        description: str,
    ) -> None:
        super().__init__(name, unit=unit, description=description)
        self._meter = meter
        self._instrument_name = name
        self._instrument_unit = unit
        self._instrument_description = description
        self._cache: tuple[int, UpDownCounter] | None = None

    def _current(self) -> UpDownCounter:
        provider_id = id(_meter_provider)
        if self._cache is None or self._cache[0] != provider_id:
            counter = self._meter._current_meter().create_up_down_counter(
                self._instrument_name,
                unit=self._instrument_unit,
                description=self._instrument_description,
            )
            self._cache = (provider_id, counter)
        return self._cache[1]

    def add(
        self,
        amount: int | float,
        attributes: otel_types.Attributes = None,
        context: Context | None = None,
    ) -> None:
        self._current().add(amount, attributes=attributes, context=context)


class _DelegatingHistogram(Histogram):
    def __init__(
        self,
        meter: "_DelegatingMeter",
        name: str,
        unit: str,
        description: str,
        explicit_bucket_boundaries_advisory: Sequence[float] | None = None,
    ) -> None:
        super().__init__(name, unit=unit, description=description)
        self._meter = meter
        self._instrument_name = name
        self._instrument_unit = unit
        self._instrument_description = description
        self._advisory = explicit_bucket_boundaries_advisory
        self._cache: tuple[int, Histogram] | None = None

    def _current(self) -> Histogram:
        provider_id = id(_meter_provider)
        if self._cache is None or self._cache[0] != provider_id:
            hist = self._meter._current_meter().create_histogram(
                self._instrument_name,
                unit=self._instrument_unit,
                description=self._instrument_description,
                explicit_bucket_boundaries_advisory=self._advisory,
            )
            self._cache = (provider_id, hist)
        return self._cache[1]

    def record(
        self,
        amount: int | float,
        attributes: otel_types.Attributes = None,
        context: Context | None = None,
    ) -> None:
        self._current().record(amount, attributes=attributes, context=context)


class _DelegatingMeter(Meter):
    """Meter proxy delegating instruments to the active module MeterProvider."""

    def __init__(
        self,
        name: str,
        version: str | None = None,
        schema_url: str | None = None,
        attributes: otel_types.Attributes = None,
    ) -> None:
        super().__init__(name, version=version, schema_url=schema_url)
        self._attributes = attributes

    def _current_meter(self) -> Meter:
        return _meter_provider.get_meter(
            self.name,
            self.version,
            self.schema_url,
            self._attributes,
        )

    def create_counter(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> Counter:
        return _DelegatingCounter(self, name, unit, description)

    def create_up_down_counter(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> UpDownCounter:
        return _DelegatingUpDownCounter(self, name, unit, description)

    def create_histogram(
        self,
        name: str,
        unit: str = "",
        description: str = "",
        explicit_bucket_boundaries_advisory: Sequence[float] | None = None,
    ) -> Histogram:
        return _DelegatingHistogram(
            self,
            name,
            unit,
            description,
            explicit_bucket_boundaries_advisory=explicit_bucket_boundaries_advisory,
        )

    def create_gauge(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> Any:
        return self._current_meter().create_gauge(name, unit=unit, description=description)

    def create_observable_counter(
        self,
        name: str,
        callbacks: Sequence[Any] | None = None,
        unit: str = "",
        description: str = "",
    ) -> ObservableCounter:
        return self._current_meter().create_observable_counter(
            name, callbacks=callbacks, unit=unit, description=description
        )

    def create_observable_gauge(
        self,
        name: str,
        callbacks: Sequence[CallbackOptions] | None = None,
        unit: str = "",
        description: str = "",
    ) -> ObservableGauge:
        return self._current_meter().create_observable_gauge(
            name, callbacks=callbacks, unit=unit, description=description
        )

    def create_observable_up_down_counter(
        self,
        name: str,
        callbacks: Sequence[Any] | None = None,
        unit: str = "",
        description: str = "",
    ) -> ObservableUpDownCounter:
        return self._current_meter().create_observable_up_down_counter(
            name, callbacks=callbacks, unit=unit, description=description
        )


class _DelegatingMeterProvider(MeterProvider):
    """MeterProvider proxy passed to auto-instrumentors to survive restarts."""

    def get_meter(
        self,
        name: str,
        version: str | None = None,
        schema_url: str | None = None,
        attributes: otel_types.Attributes = None,
    ) -> Meter:
        return _DelegatingMeter(
            name=name,
            version=version,
            schema_url=schema_url,
            attributes=attributes,
        )


_DELEGATING_TRACER_PROVIDER = _DelegatingTracerProvider()
_DELEGATING_METER_PROVIDER = _DelegatingMeterProvider()


@dataclass(frozen=True)
class _DomainMetrics:
    llm_calls: Counter
    llm_tokens: Counter
    llm_latency_ms: Histogram
    evaluations: Counter
    evaluation_duration_ms: Histogram
    mcp_tool_calls: Counter
    mcp_tool_latency_ms: Histogram
    approvals: Counter


_domain_metrics_cache: tuple[int, _DomainMetrics] | None = None


def _get_domain_metrics() -> _DomainMetrics:
    """Return cached metric instruments bound to the active MeterProvider."""
    global _domain_metrics_cache
    provider_id = id(_meter_provider)
    if _domain_metrics_cache is not None and _domain_metrics_cache[0] == provider_id:
        return _domain_metrics_cache[1]

    meter = get_meter()
    bundle = _DomainMetrics(
        llm_calls=meter.create_counter(
            "recon.llm.calls",
            unit="1",
            description="Total LLM gateway calls.",
        ),
        llm_tokens=meter.create_counter(
            "recon.llm.tokens",
            unit="tokens",
            description="LLM tokens consumed by operation and direction.",
        ),
        llm_latency_ms=meter.create_histogram(
            "recon.llm.latency_ms",
            unit="ms",
            description="LLM gateway call latency in milliseconds.",
        ),
        evaluations=meter.create_counter(
            "recon.evaluations",
            unit="1",
            description="Total deterministic reconciliation evaluations.",
        ),
        evaluation_duration_ms=meter.create_histogram(
            "recon.evaluation.duration_ms",
            unit="ms",
            description="Deterministic reconciliation evaluation duration in milliseconds.",
        ),
        mcp_tool_calls=meter.create_counter(
            "recon.mcp.tool_calls",
            unit="1",
            description="Total read-only MCP tool calls.",
        ),
        mcp_tool_latency_ms=meter.create_histogram(
            "recon.mcp.tool_latency_ms",
            unit="ms",
            description="Read-only MCP tool latency in milliseconds.",
        ),
        approvals=meter.create_counter(
            "recon.approvals",
            unit="1",
            description="Total reconciliation approval decision attempts.",
        ),
    )
    _domain_metrics_cache = (provider_id, bundle)
    return bundle


def get_tracer() -> Tracer:
    """Return a tracer from the currently active provider."""
    return _tracer_provider.get_tracer(_INSTRUMENTATION_SCOPE)


def get_meter() -> Meter:
    """Return a meter from the currently active provider."""
    return _meter_provider.get_meter(_INSTRUMENTATION_SCOPE)


def _resolve_otlp_signal_endpoint(base_endpoint: str | None, signal_path: str) -> str | None:
    """Resolve a per-signal OTLP HTTP URL, normalizing any trailing /v1/<signal> suffix."""
    if base_endpoint is None:
        return None
    stripped = _OTLP_SIGNAL_SUFFIX_RE.sub("", base_endpoint.rstrip("/"))
    return f"{stripped}/v1/{signal_path}"


def _build_providers(settings: Settings) -> tuple[SDKTracerProvider, SDKMeterProvider]:
    resource = Resource.create({"service.name": settings.otel_service_name})
    exporter_kind = settings.otel_exporter

    tracer_provider = SDKTracerProvider(resource=resource)
    metric_readers: list[MetricReader] = []

    if exporter_kind == "console":
        tracer_provider.add_span_processor(
            SimpleSpanProcessor(_SanitizingSpanExporter(ConsoleSpanExporter()))
        )
        metric_readers.append(PeriodicExportingMetricReader(ConsoleMetricExporter()))
    elif exporter_kind == "otlp":
        traces_endpoint = _resolve_otlp_signal_endpoint(
            settings.otel_exporter_otlp_endpoint, "traces"
        )
        metrics_endpoint = _resolve_otlp_signal_endpoint(
            settings.otel_exporter_otlp_endpoint, "metrics"
        )
        raw_span_exporter = (
            OTLPSpanExporter(endpoint=traces_endpoint)
            if traces_endpoint is not None
            else OTLPSpanExporter()
        )
        metric_exporter = (
            OTLPMetricExporter(endpoint=metrics_endpoint)
            if metrics_endpoint is not None
            else OTLPMetricExporter()
        )
        tracer_provider.add_span_processor(
            BatchSpanProcessor(_SanitizingSpanExporter(raw_span_exporter))
        )
        metric_readers.append(PeriodicExportingMetricReader(metric_exporter))

    meter_provider = SDKMeterProvider(resource=resource, metric_readers=metric_readers)
    return tracer_provider, meter_provider


def instrument_app_and_engine(
    *,
    app: FastAPI | None = None,
    engine: Engine | None = None,
) -> None:
    """Attach FastAPI and SQLAlchemy auto-instrumentation using delegating proxies.

    Guarded by WeakSets so repeated calls on the same app or engine are no-ops.
    """
    if (
        app is not None
        and app not in _instrumented_apps
        and not getattr(app, "_is_instrumented_by_opentelemetry", False)
    ):
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=_DELEGATING_TRACER_PROVIDER,
            meter_provider=_DELEGATING_METER_PROVIDER,
            excluded_urls="/health",
        )
        # FastAPIInstrumentor replaces build_middleware_stack(); clear any
        # already-built Starlette cache so the OTel middleware actually mounts.
        app.middleware_stack = None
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
                    tracer_provider=_DELEGATING_TRACER_PROVIDER,
                    meter_provider=_DELEGATING_METER_PROVIDER,
                    enable_commenter=False,
                )
            else:
                sqla_tracer = _DELEGATING_TRACER_PROVIDER.get_tracer(
                    "opentelemetry.instrumentation.sqlalchemy"
                )
                sqla_meter = _DELEGATING_METER_PROVIDER.get_meter(
                    "opentelemetry.instrumentation.sqlalchemy"
                )
                EngineTracer(
                    sqla_tracer,
                    engine,
                    create_db_client_connection_count(sqla_meter),
                    enable_commenter=False,
                )
        else:
            sqla_tracer = _DELEGATING_TRACER_PROVIDER.get_tracer(
                "opentelemetry.instrumentation.sqlalchemy"
            )
            sqla_meter = _DELEGATING_METER_PROVIDER.get_meter(
                "opentelemetry.instrumentation.sqlalchemy"
            )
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
    global _tracer_provider, _meter_provider, _domain_metrics_cache

    cfg = settings or get_settings()
    if not cfg.otel_enabled:
        return False

    if not _owned_providers:
        tracer_provider, meter_provider = _build_providers(cfg)
        _tracer_provider = tracer_provider
        _meter_provider = meter_provider
        _domain_metrics_cache = None
        _owned_providers.extend([tracer_provider, meter_provider])

    instrument_app_and_engine(app=app, engine=engine)
    return True


def shutdown_telemetry() -> None:
    """Flush and shut down owned OpenTelemetry providers and reset to no-op."""
    global _tracer_provider, _meter_provider, _domain_metrics_cache

    if not _owned_providers:
        return

    providers = list(_owned_providers)
    _owned_providers.clear()
    _tracer_provider = NoOpTracerProvider()
    _meter_provider = NoOpMeterProvider()
    _domain_metrics_cache = None

    for provider in providers:
        try:
            shutdown = getattr(provider, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            logger.warning("Failed to shut down OpenTelemetry provider cleanly.")


@contextmanager
def telemetry_test_context() -> Iterator[tuple[InMemorySpanExporter, InMemoryMetricReader]]:
    """Temporarily bind in-memory OTel span/metric exporters (with sanitizer) for tests."""
    global _tracer_provider, _meter_provider, _domain_metrics_cache

    prev_tracer_provider = _tracer_provider
    prev_meter_provider = _meter_provider
    prev_metrics_cache = _domain_metrics_cache

    span_exporter = InMemorySpanExporter()
    tracer_provider = SDKTracerProvider(resource=Resource.create({"service.name": "test-recon"}))
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(_SanitizingSpanExporter(span_exporter))
    )

    metric_reader = InMemoryMetricReader()
    meter_provider = SDKMeterProvider(
        resource=Resource.create({"service.name": "test-recon"}),
        metric_readers=[metric_reader],
    )

    _tracer_provider = tracer_provider
    _meter_provider = meter_provider
    _domain_metrics_cache = None
    try:
        yield span_exporter, metric_reader
    finally:
        _tracer_provider = prev_tracer_provider
        _meter_provider = prev_meter_provider
        _domain_metrics_cache = prev_metrics_cache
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

        metrics = _get_domain_metrics()
        base_attrs = {
            "llm.operation": self.operation,
            "llm.provider": provider,
            "llm.model": model,
        }
        metrics.llm_tokens.add(
            max(0, int(input_tokens)), {**base_attrs, "llm.token_type": "input"}
        )
        metrics.llm_tokens.add(
            max(0, int(output_tokens)), {**base_attrs, "llm.token_type": "output"}
        )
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
            metrics = _get_domain_metrics()
            metrics.llm_calls.add(1, metric_attrs)
            metrics.llm_latency_ms.record(elapsed_ms, metric_attrs)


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
    """Emit allowlisted span (with tenant.id) and bounded-cardinality metrics."""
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
            # Omit tenant.id from metric labels to keep series cardinality bounded.
            metric_attrs = {
                "reconciliation.status": recorder.status,
                "reconciliation.rule_id": recorder.rule_id,
                "reconciliation.reason_code": recorder.reason_code,
            }
            metrics = _get_domain_metrics()
            metrics.evaluations.add(1, metric_attrs)
            metrics.evaluation_duration_ms.record(elapsed_ms, metric_attrs)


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
    """Emit allowlisted span (with tenant.id) and bounded-cardinality metrics."""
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
            # Omit tenant.id from metric labels to keep series cardinality bounded.
            metric_attrs = {
                "mcp.tool_name": tool_name,
                "mcp.outcome": recorder.outcome,
            }
            metrics = _get_domain_metrics()
            metrics.mcp_tool_calls.add(1, metric_attrs)
            metrics.mcp_tool_latency_ms.record(elapsed_ms, metric_attrs)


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
    """Emit allowlisted span (with tenant.id) and bounded-cardinality metrics."""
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
            # Omit tenant.id from metric labels to keep series cardinality bounded.
            metrics = _get_domain_metrics()
            metrics.approvals.add(
                1,
                {
                    "approval.decision": decision,
                    "actor.type": actor_type,
                    "approval.outcome": recorder.outcome,
                },
            )
