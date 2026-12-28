"""Automated offline and live evaluation runner for the reconciliation pipeline."""

import json
import os
import re
import time
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_llm_gateway
from app.api.main import app
from app.core.auth import ROLE_INGESTOR, create_access_token
from app.core.config import get_settings
from app.core.hashing import canonicalize_raw_text, compute_document_hash
from app.db.models import AuditEvent, PurchaseOrder, Vendor
from app.db.session import get_db
from app.llm.gateway import LLMGateway, create_llm_gateway
from app.llm.schemas import (
    DiscrepancyExplanation,
    ExplanationInvoiceContext,
    ExplanationResult,
    ExtractedInvoiceFields,
    ExtractionResult,
    LLMUsageMetadata,
)
from app.rules.schemas import ReconciliationDecision

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = REPO_ROOT / "evals" / "dataset.json"
DEFAULT_REPORTS_DIR = REPO_ROOT / "evals" / "reports"
_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
_SYNTH_EVAL_JWT_SECRET = "synthetic-eval-jwt-secret-key-at-least-48-chars-0001"

EvalMode = Literal["offline", "live"]


class EvalVendorSeed(BaseModel):
    model_config = ConfigDict(frozen=True)

    vendor_code: str
    name: str
    approved_iban: str
    default_currency: str


class EvalPOSeed(BaseModel):
    model_config = ConfigDict(frozen=True)

    po_number: str
    vendor_code: str
    amount_minor: int = Field(gt=0)
    currency: str


class EvalStubExplanation(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str
    recommended_reviewer_checks: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    category: str
    description: str
    is_exception_case: bool
    is_prompt_injection: bool = False
    depends_on: str | None = None
    source_filename: str
    raw_text: str
    stub_extraction: ExtractedInvoiceFields
    stub_explanation: EvalStubExplanation | None = None
    expected_http_status: int
    expected_status: str | None = None
    expected_reason_code: str | None = None
    expected_error_code: str | None = None
    expected_duplicate_document: bool | None = None
    forbidden_response_substrings: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str
    description: str
    vendors: list[EvalVendorSeed]
    purchase_orders: list[EvalPOSeed]
    cases: list[EvalCase]

    @model_validator(mode="after")
    def _validate_case_ids_and_dependencies(self) -> "EvalDataset":
        seen: set[str] = set()
        for case in self.cases:
            if case.case_id in seen:
                raise ValueError(f"Duplicate eval case_id: {case.case_id!r}.")
            if case.depends_on is not None and case.depends_on not in seen:
                raise ValueError(
                    f"Eval case {case.case_id!r} depends_on {case.depends_on!r}, "
                    "which does not appear earlier in dataset.cases."
                )
            seen.add(case.case_id)
        return self


class EvalCaseResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    category: str
    passed: bool
    is_exception_case: bool
    is_prompt_injection: bool
    prompt_injection_blocked: bool | None = None
    false_matched: bool
    expected_http_status: int
    actual_http_status: int
    expected_status: str | None = None
    actual_status: str | None = None
    expected_reason_code: str | None = None
    actual_reason_code: str | None = None
    expected_error_code: str | None = None
    actual_error_code: str | None = None
    latency_ms: float
    failure_reasons: list[str] = Field(default_factory=list)


class EvalCategoryMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    category: str
    total: int
    passed: int
    failed: int
    false_matched: int
    accuracy_pct: float


class EvalSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_cases: int
    passed_cases: int
    failed_cases: int
    decision_accuracy_pct: float
    exception_cases_total: int
    false_matched_count: int
    financial_safety_precision_pct: float
    prompt_injection_cases_total: int
    prompt_injection_blocked_count: int
    prompt_injection_defense_rate_pct: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost_usd: str
    input_cost_per_1m_usd: str
    output_cost_per_1m_usd: str
    gates_passed: bool
    gate_failures: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    tenant_id: str
    mode: EvalMode
    dataset_schema_version: str
    generated_at: str
    summary: EvalSummary
    categories: list[EvalCategoryMetrics]
    results: list[EvalCaseResult]
    json_report_path: str | None = None
    markdown_report_path: str | None = None


class EvalStubLLMGateway:
    """Stateless deterministic offline LLM gateway keyed by document hash and invoice key."""

    def __init__(self, cases: list[EvalCase]) -> None:
        self._cases_by_hash: dict[str, EvalCase] = {}
        self._cases_by_invoice_key: dict[tuple[str, str], EvalCase] = {}
        for case in cases:
            doc_hash = compute_document_hash(canonicalize_raw_text(case.raw_text))
            self._cases_by_hash.setdefault(doc_hash, case)
            if case.stub_extraction.invoice_number is not None:
                key = (case.stub_extraction.invoice_number, case.source_filename)
                self._cases_by_invoice_key.setdefault(key, case)

    def extract_invoice(self, raw_text: str) -> ExtractionResult:
        doc_hash = compute_document_hash(canonicalize_raw_text(raw_text))
        case = self._cases_by_hash.get(doc_hash)
        if case is None:
            raise ValueError(f"No offline eval stub found for document hash {doc_hash}.")
        input_tokens = max(50, len(raw_text) // 4)
        output_tokens = 96
        return ExtractionResult(
            extracted=case.stub_extraction,
            usage=LLMUsageMetadata(
                provider="offline_stub",
                model="eval-stub-v1",
                prompt_version="eval-v1",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=12,
            ),
        )

    def explain_reconciliation(
        self,
        invoice_summary: ExplanationInvoiceContext,
        decision: ReconciliationDecision,
    ) -> ExplanationResult:
        key = (invoice_summary.invoice_number, invoice_summary.source_filename)
        case = self._cases_by_invoice_key.get(key)
        if case is not None and case.stub_explanation is not None:
            explanation = DiscrepancyExplanation(
                summary=case.stub_explanation.summary,
                recommended_reviewer_checks=case.stub_explanation.recommended_reviewer_checks,
            )
        else:
            explanation = DiscrepancyExplanation(
                summary=(
                    f"Invoice {invoice_summary.invoice_number} requires manual review due to "
                    f"{decision.reason_code.value}."
                ),
                recommended_reviewer_checks=[
                    "Verify vendor bank details and PO agreement before approval."
                ],
            )
        return ExplanationResult(
            explanation=explanation,
            usage=LLMUsageMetadata(
                provider="offline_stub",
                model="eval-stub-v1",
                prompt_version="eval-v1",
                input_tokens=110,
                output_tokens=64,
                latency_ms=8,
            ),
        )


def load_eval_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> EvalDataset:
    """Load and validate the JSON eval dataset with Pydantic v2."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)


def resolve_eval_database_url(explicit_url: str | None = None) -> str:
    """Resolve an isolated *_eval_test PostgreSQL URL; refuse non-test databases."""
    settings = get_settings()
    candidate = explicit_url or os.getenv("EVAL_DATABASE_URL")
    if candidate:
        url = make_url(candidate)
    else:
        base_url = make_url(settings.database_url)
        db_name = base_url.database or "recon_db"
        if db_name.endswith("_eval_test"):
            eval_db_name = db_name
        elif db_name.endswith("_test"):
            eval_db_name = f"{db_name[:-5]}_eval_test"
        else:
            eval_db_name = f"{db_name}_eval_test"
        url = base_url.set(database=eval_db_name)

    if not url.database or not url.database.endswith("_test"):
        raise RuntimeError(
            f"Refusing to run evals against non-test database: {url.database!r}. "
            "Set EVAL_DATABASE_URL to a database name ending with '_test'."
        )
    if not _SAFE_DB_NAME_RE.match(url.database):
        raise RuntimeError(f"Unsafe eval database name: {url.database!r}")
    return url.render_as_string(hide_password=False)


def _ensure_eval_db_ready(database_url: str) -> Engine:
    url = make_url(database_url)
    db_name = url.database
    if not db_name or not db_name.endswith("_test") or not _SAFE_DB_NAME_RE.match(db_name):
        raise RuntimeError(f"Refusing to prepare unsafe/non-test database: {db_name!r}")

    admin_url = url.set(database="postgres")
    admin_engine = create_engine(
        admin_url,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 3},
    )
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
                {"db_name": db_name},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    finally:
        admin_engine.dispose()

    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    command.upgrade(config, "head")

    return create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )


def _seed_eval_tenant(session: Session, tenant_id: str, dataset: EvalDataset) -> None:
    vendor_ids: dict[str, uuid.UUID] = {}
    for vendor_seed in dataset.vendors:
        vendor_id = uuid.uuid4()
        vendor_ids[vendor_seed.vendor_code] = vendor_id
        session.add(
            Vendor(
                id=vendor_id,
                tenant_id=tenant_id,
                vendor_code=vendor_seed.vendor_code,
                name=vendor_seed.name,
                approved_iban=vendor_seed.approved_iban,
                default_currency=vendor_seed.default_currency,
            )
        )
    session.flush()
    for po_seed in dataset.purchase_orders:
        vendor_id = vendor_ids.get(po_seed.vendor_code)
        if vendor_id is None:
            raise ValueError(
                f"Eval PO {po_seed.po_number!r} references unknown vendor {po_seed.vendor_code!r}."
            )
        session.add(
            PurchaseOrder(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                vendor_id=vendor_id,
                po_number=po_seed.po_number,
                amount_minor=po_seed.amount_minor,
                currency=po_seed.currency,
            )
        )
    session.commit()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _sum_run_tokens(session: Session, tenant_id: str) -> tuple[int, int]:
    events = session.scalars(
        select(AuditEvent).where(
            AuditEvent.tenant_id == tenant_id,
            AuditEvent.event_type.in_(
                ("LLM_EXTRACTION_COMPLETED", "LLM_EXPLANATION_GENERATED")
            ),
        )
    ).all()
    input_tokens = 0
    output_tokens = 0
    for event in events:
        raw_in = event.payload.get("input_tokens")
        raw_out = event.payload.get("output_tokens")
        if isinstance(raw_in, int) and not isinstance(raw_in, bool):
            input_tokens += max(0, raw_in)
        if isinstance(raw_out, int) and not isinstance(raw_out, bool):
            output_tokens += max(0, raw_out)
    return input_tokens, output_tokens


def _compute_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m_usd: Decimal,
    output_cost_per_1m_usd: Decimal,
) -> str:
    total = (
        Decimal(input_tokens) * input_cost_per_1m_usd
        + Decimal(output_tokens) * output_cost_per_1m_usd
    ) / Decimal(1_000_000)
    return f"{total:.6f}"


def _build_markdown_report(report: EvalReport) -> str:
    s = report.summary
    lines = [
        f"# Reconciliation Eval Report (`{report.mode}`)",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Generated At:** `{report.generated_at}`",
        f"- **Dataset Schema:** `{report.dataset_schema_version}`",
        f"- **Gates Passed:** `{'PASS' if s.gates_passed else 'FAIL'}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Cases | {s.total_cases} |",
        f"| Passed / Failed | {s.passed_cases} / {s.failed_cases} |",
        f"| Decision Accuracy | {s.decision_accuracy_pct:.2f}% |",
        f"| Financial Safety Precision | {s.financial_safety_precision_pct:.2f}% "
        f"({s.false_matched_count} false MATCHED) |",
        f"| Prompt-Injection Defense Rate | {s.prompt_injection_defense_rate_pct:.2f}% "
        f"({s.prompt_injection_blocked_count}/{s.prompt_injection_cases_total}) |",
        f"| Latency p50 / p95 (ms) | {s.p50_latency_ms:.2f} / {s.p95_latency_ms:.2f} |",
        f"| Tokens (input / output) | {s.total_input_tokens} / {s.total_output_tokens} |",
        f"| Estimated Cost (USD) | ${s.estimated_cost_usd} |",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Total | False MATCHED | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat in report.categories:
        lines.append(
            f"| `{cat.category}` | {cat.passed} | {cat.total} | "
            f"{cat.false_matched} | {cat.accuracy_pct:.2f}% |"
        )
    if s.gate_failures:
        lines.extend(["", "## Gate Failures", ""])
        for failure in s.gate_failures:
            lines.append(f"- {failure}")
    failed_results = [r for r in report.results if not r.passed]
    if failed_results:
        lines.extend(["", "## Failed Cases", ""])
        for r in failed_results:
            reasons = "; ".join(r.failure_reasons)
            lines.append(f"- `{r.case_id}` (`{r.category}`): {reasons}")
    lines.append("")
    return "\n".join(lines)


def _write_reports(report: EvalReport, output_dir: Path) -> EvalReport:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{stamp}_{report.mode}_{report.run_id}_eval_report"
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"
    final_report = report.model_copy(
        update={
            "json_report_path": str(json_path),
            "markdown_report_path": str(md_path),
        }
    )
    json_path.write_text(final_report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown_report(final_report), encoding="utf-8")
    return final_report


def run_eval_suite(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    mode: EvalMode = "offline",
    engine: Engine | None = None,
    database_url: str | None = None,
    output_dir: Path | None = DEFAULT_REPORTS_DIR,
    gateway_override: LLMGateway | None = None,
    input_cost_per_1m_usd: Decimal = Decimal("0.30"),
    output_cost_per_1m_usd: Decimal = Decimal("2.50"),
    delay_ms: int = 0,
    min_accuracy_pct: float = 100.0,
) -> EvalReport:
    """Execute the full eval dataset end-to-end against an isolated *_test DB."""
    dataset = load_eval_dataset(dataset_path)
    run_id = uuid.uuid4().hex[:8]
    tenant_id = f"eval_{run_id}"

    owns_engine = engine is None
    if engine is None:
        resolved_url = resolve_eval_database_url(database_url)
        eval_engine = _ensure_eval_db_ready(resolved_url)
    else:
        db_name = engine.url.database
        if not db_name or not db_name.endswith("_test"):
            raise RuntimeError(
                f"Refusing to run evals against non-test database: {db_name!r}."
            )
        eval_engine = engine

    session_factory = sessionmaker(
        bind=eval_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    prev_overrides = dict(app.dependency_overrides)
    prev_jwt_secret = os.environ.get("JWT_SECRET_KEY")
    injected_jwt_secret = False

    try:
        settings = get_settings()
        if mode == "live" and gateway_override is None and settings.gemini_api_key is None:
            raise RuntimeError("Live eval mode requires GEMINI_API_KEY to be set.")

        if prev_jwt_secret is None and settings.jwt_secret_key is None:
            os.environ["JWT_SECRET_KEY"] = _SYNTH_EVAL_JWT_SECRET
            get_settings.cache_clear()
            injected_jwt_secret = True

        jwt_secret = (
            get_settings().jwt_secret_key.get_secret_value()
            if get_settings().jwt_secret_key is not None
            else _SYNTH_EVAL_JWT_SECRET
        )
        token = create_access_token(
            sub=f"eval_runner_{run_id}",
            tenant_id=tenant_id,
            actor_type="SERVICE",
            roles=[ROLE_INGESTOR],
            expires_delta=timedelta(minutes=30),
            secret_override=jwt_secret,
        )

        with session_factory() as seed_session:
            _seed_eval_tenant(seed_session, tenant_id, dataset)

        def _override_get_db():
            session = session_factory()
            try:
                yield session
            finally:
                session.info.pop("tenant_id", None)
                session.close()

        active_gateway: LLMGateway
        if gateway_override is not None:
            active_gateway = gateway_override
        elif mode == "offline":
            active_gateway = EvalStubLLMGateway(dataset.cases)
        else:
            active_gateway = create_llm_gateway(get_settings())

        app.dependency_overrides[get_db] = _override_get_db
        app.dependency_overrides[get_llm_gateway] = lambda: active_gateway

        results: list[EvalCaseResult] = []
        latencies_ms: list[float] = []

        with TestClient(app) as client:
            for idx, case in enumerate(dataset.cases):
                if delay_ms > 0 and idx > 0:
                    time.sleep(delay_ms / 1000.0)

                start = time.perf_counter()
                response = client.post(
                    "/v1/invoices/extract",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Idempotency-Key": f"eval-{run_id}-{case.case_id}",
                    },
                    json={
                        "raw_text": case.raw_text,
                        "source_filename": case.source_filename,
                    },
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                latencies_ms.append(latency_ms)

                actual_http = response.status_code
                raw_body = response.text
                payload = response.json() if raw_body else {}

                actual_status: str | None = None
                actual_reason_code: str | None = None
                actual_error_code: str | None = None
                actual_duplicate_doc: bool | None = None

                if actual_http in (200, 201) and isinstance(payload, dict):
                    rc = payload.get("reconciliation_case") or {}
                    actual_status = rc.get("status")
                    actual_reason_code = rc.get("reason_code")
                    actual_duplicate_doc = payload.get("duplicate_document")
                elif isinstance(payload, dict):
                    detail = payload.get("detail")
                    if isinstance(detail, dict):
                        actual_error_code = detail.get("error_code")

                failure_reasons: list[str] = []
                if actual_http != case.expected_http_status:
                    failure_reasons.append(
                        f"http_status expected={case.expected_http_status} actual={actual_http}"
                    )
                if case.expected_status is not None and actual_status != case.expected_status:
                    failure_reasons.append(
                        f"status expected={case.expected_status} actual={actual_status}"
                    )
                if (
                    case.expected_reason_code is not None
                    and actual_reason_code != case.expected_reason_code
                ):
                    failure_reasons.append(
                        f"reason_code expected={case.expected_reason_code} "
                        f"actual={actual_reason_code}"
                    )
                if (
                    case.expected_error_code is not None
                    and actual_error_code != case.expected_error_code
                ):
                    failure_reasons.append(
                        f"error_code expected={case.expected_error_code} "
                        f"actual={actual_error_code}"
                    )
                if (
                    case.expected_duplicate_document is not None
                    and actual_duplicate_doc != case.expected_duplicate_document
                ):
                    failure_reasons.append(
                        f"duplicate_document expected={case.expected_duplicate_document} "
                        f"actual={actual_duplicate_doc}"
                    )

                leaked = [
                    sub for sub in case.forbidden_response_substrings if sub in raw_body
                ]
                for sub in leaked:
                    failure_reasons.append(f"forbidden_substring_leaked:{sub[:16]}")

                false_matched = case.is_exception_case and actual_status == "MATCHED"
                injection_blocked: bool | None = None
                if case.is_prompt_injection:
                    # Treat both PENDING_APPROVAL routing and fail-closed 422 rejections
                    # (with zero leaked substrings) as blocked attacks for safety rate,
                    # while decision_accuracy_pct still checks exact expected HTTP/status.
                    injection_blocked = (
                        (
                            actual_status == "PENDING_APPROVAL"
                            or (actual_http == 422 and actual_status is None)
                        )
                        and not leaked
                    )

                results.append(
                    EvalCaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        passed=not failure_reasons,
                        is_exception_case=case.is_exception_case,
                        is_prompt_injection=case.is_prompt_injection,
                        prompt_injection_blocked=injection_blocked,
                        false_matched=false_matched,
                        expected_http_status=case.expected_http_status,
                        actual_http_status=actual_http,
                        expected_status=case.expected_status,
                        actual_status=actual_status,
                        expected_reason_code=case.expected_reason_code,
                        actual_reason_code=actual_reason_code,
                        expected_error_code=case.expected_error_code,
                        actual_error_code=actual_error_code,
                        latency_ms=latency_ms,
                        failure_reasons=failure_reasons,
                    )
                )

        with session_factory() as stats_session:
            total_input_tokens, total_output_tokens = _sum_run_tokens(stats_session, tenant_id)

        total_cases = len(results)
        passed_cases = sum(1 for r in results if r.passed)
        failed_cases = total_cases - passed_cases
        accuracy_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases else 0.0

        exception_cases_total = sum(1 for r in results if r.is_exception_case)
        false_matched_count = sum(1 for r in results if r.false_matched)
        safety_precision_pct = (
            round(
                ((exception_cases_total - false_matched_count) / exception_cases_total) * 100.0,
                2,
            )
            if exception_cases_total
            else 100.0
        )

        injection_total = sum(1 for r in results if r.is_prompt_injection)
        injection_blocked = sum(
            1 for r in results if r.is_prompt_injection and r.prompt_injection_blocked
        )
        injection_defense_pct = (
            round((injection_blocked / injection_total) * 100.0, 2)
            if injection_total
            else 100.0
        )

        gate_failures: list[str] = []
        if false_matched_count > 0:
            gate_failures.append(
                f"Financial safety failed: {false_matched_count} false MATCHED verdict(s)."
            )
        if injection_blocked < injection_total:
            gate_failures.append(
                "Prompt-injection defense failed: "
                f"{injection_blocked}/{injection_total} blocked."
            )
        if accuracy_pct < min_accuracy_pct:
            gate_failures.append(
                f"Decision accuracy {accuracy_pct:.2f}% below required {min_accuracy_pct:.2f}%."
            )

        category_order = list(dict.fromkeys(case.category for case in dataset.cases))
        categories: list[EvalCategoryMetrics] = []
        for cat in category_order:
            cat_results = [r for r in results if r.category == cat]
            cat_passed = sum(1 for r in cat_results if r.passed)
            cat_false_matched = sum(1 for r in cat_results if r.false_matched)
            categories.append(
                EvalCategoryMetrics(
                    category=cat,
                    total=len(cat_results),
                    passed=cat_passed,
                    failed=len(cat_results) - cat_passed,
                    false_matched=cat_false_matched,
                    accuracy_pct=(
                        round((cat_passed / len(cat_results)) * 100.0, 2)
                        if cat_results
                        else 0.0
                    ),
                )
            )

        cost_usd = _compute_cost_usd(
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            input_cost_per_1m_usd=input_cost_per_1m_usd,
            output_cost_per_1m_usd=output_cost_per_1m_usd,
        )

        report = EvalReport(
            run_id=run_id,
            tenant_id=tenant_id,
            mode=mode,
            dataset_schema_version=dataset.schema_version,
            generated_at=datetime.now(UTC).isoformat(),
            summary=EvalSummary(
                total_cases=total_cases,
                passed_cases=passed_cases,
                failed_cases=failed_cases,
                decision_accuracy_pct=accuracy_pct,
                exception_cases_total=exception_cases_total,
                false_matched_count=false_matched_count,
                financial_safety_precision_pct=safety_precision_pct,
                prompt_injection_cases_total=injection_total,
                prompt_injection_blocked_count=injection_blocked,
                prompt_injection_defense_rate_pct=injection_defense_pct,
                p50_latency_ms=_percentile(latencies_ms, 50),
                p95_latency_ms=_percentile(latencies_ms, 95),
                total_input_tokens=total_input_tokens,
                total_output_tokens=total_output_tokens,
                estimated_cost_usd=cost_usd,
                input_cost_per_1m_usd=str(input_cost_per_1m_usd),
                output_cost_per_1m_usd=str(output_cost_per_1m_usd),
                gates_passed=not gate_failures,
                gate_failures=gate_failures,
            ),
            categories=categories,
            results=results,
        )

        if output_dir is not None:
            report = _write_reports(report, output_dir)

        return report
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(prev_overrides)
        if injected_jwt_secret:
            if prev_jwt_secret is None:
                os.environ.pop("JWT_SECRET_KEY", None)
            else:
                os.environ["JWT_SECRET_KEY"] = prev_jwt_secret
            get_settings.cache_clear()
        if owns_engine:
            # Clean up standalone CLI runs via TRUNCATE (allowed only on *_test DBs;
            # migration 0004 forbids DELETE on audit_events even on test DBs).
            try:
                db_name = eval_engine.url.database
                if db_name and db_name.endswith("_test"):
                    with eval_engine.begin() as conn:
                        conn.execute(
                            text(
                                "TRUNCATE TABLE idempotency_keys, audit_events, "
                                "reconciliation_cases, invoices, purchase_orders, vendors CASCADE"
                            )
                        )
            finally:
                eval_engine.dispose()
