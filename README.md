# Payment & Invoice Reconciliation Agent

[![CI](https://github.com/yousuftkazi/payment-reconciliation-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yousuftkazi/payment-reconciliation-agent/actions/workflows/ci.yml)

A **production-grade agentic backend and AI reliability platform** that pairs structured LLM extraction with deterministic enforcement, distributed idempotency, database-layer multi-tenant isolation, read-only MCP v2 tooling, and CI-gated safety evaluations. High-stakes B2B supplier invoice reconciliation (wholesale, SaaS, logistics, and industrial supply) serves as the domain: the LLM may only extract, classify, and explain—**deterministic Python and PostgreSQL invariants hold sole authority over every verdict, state transition, and audit record**.

**Stack:** Python 3.12 (`uv`) · FastAPI · Pydantic v2 · PostgreSQL 16 (SQLAlchemy 2.x, `psycopg3`, Alembic, `FORCE RLS`) · `google-genai` · MCP Python SDK v2 (`2026-07-28`) · PyJWT · OpenTelemetry · Multi-Stage Docker · GitHub Actions

---

## System Architecture

```mermaid
flowchart TD
    client["Client / AI Agent"] --> auth["JWT Auth & Least-Privilege RBAC (PyJWT HS256)"]
    auth --> ingest["Idempotent Ingestion API (FastAPI + idempotency_keys)"]
    ingest --> sanitize["Untrusted-Input Sanitizer (Nonce Tags + Unicode NFKC Scanner)"]
    sanitize --> llm["Provider-Agnostic LLM Gateway (google-genai / Stub)"]
    llm --> parser["Decimal Minor-Unit Parser (ISO 4217 Exponents)"]
    ingest --> rules["Deterministic Rules Engine (app/rules/engine.py)"]
    parser --> rules
    rules --> db["PostgreSQL 16 (Row Locks, FORCE RLS + recon_app, Audit Triggers)"]
    auth --> mcp["Read-Only MCP v2 Server (/mcp Streamable HTTP & stdio)"]
    mcp --> db
    auth --> approve["Human Approval Workflow (HUMAN + reviewer only)"]
    approve --> db
    llm -.-> otel["Sanitizing OpenTelemetry (Spans + Bounded Metrics)"]
    rules -.-> otel
    mcp -.-> otel
    approve -.-> otel
    evals["Automated Eval Harness (30 Cases, CI Safety Gate)"] --> ingest
```

---

## Engineering & Security Invariants

| Guarantee | Implementation |
| --- | --- |
| **Exact integer financial math** | All monetary values stored as PostgreSQL `BIGINT` minor units paired with ISO 4217 codes (`EUR`/`USD=2`, `JPY=0`, `BHD=3`) in `app/core/currency.py`; extracted decimals convert via `Decimal` in `app/llm/parser.py`—excess precision fails closed with `422` (zero floats, zero silent rounding). |
| **3-layer idempotency & dedupe** | Atomic `INSERT ... ON CONFLICT DO NOTHING` in `idempotency_keys` (`app/api/idempotency.py`), `UNIQUE (tenant_id, document_hash)` for byte/canonical replays (`200`), and non-unique index on `(tenant_id, vendor_id, invoice_number)` to store and flag business duplicates. |
| **Concurrency & PO locking** | Narrow `SELECT ... FOR UPDATE` row locks prevent concurrent reviewer races and double-consumption of the same purchase order across `MATCHED` and `APPROVED` transitions (`app/rules/service.py`, `app/rules/approval.py`). |
| **Database-layer tenant isolation** | Migration `0005_enable_rls_and_app_role.py` enables `FORCE ROW LEVEL SECURITY` on all 6 tenant tables and executes tenant requests/MCP lookups under a non-superuser `NOBYPASSRLS` role (`recon_app`) bound transaction-locally via `session.info["tenant_id"]`. |
| **Immutable append-only audit trail** | Migration `0004_audit_events_immutable_trigger.py` installs `BEFORE UPDATE OR DELETE` row triggers and a `BEFORE TRUNCATE` guard on non-`*_test` databases. `recon_app` holds `SELECT, INSERT` privileges only on `audit_events`. |
| **Strict JWT auth & approval guard** | `app/core/auth.py` verifies `Authorization: Bearer` tokens with pinned `HS256`, required `exp`/`iss`/`aud`/`sub`/`tenant_id`/`actor_type`/`roles`, and ignores client `X-Tenant-Id` headers. Approval endpoints require **both** `actor_type == "HUMAN"` and `"reviewer"` role—agents are blocked at both HTTP and service layers. |
| **Fail-closed prompt-injection defense** | `app/llm/sanitizer.py` enforces size/null-byte bounds, strips control/bidi/zero-width chars, wraps raw documents in per-request randomized tags, runs Unicode `NFKC` injection detection on both `/v1/invoices` and `/v1/invoices/extract` (routing clean `<= €500` matches to `PENDING_APPROVAL`), and redacts foreign IBANs/tokens/API keys from LLM explanations. |
| **Zero-PII telemetry & CI safety gates** | `app/core/telemetry.py` uses delegating provider proxies, cached domain metric instruments (no `tenant.id` cardinality explosion), and `_SanitizingSpanExporter` stripping `exception.message`, `exception.stacktrace`, and headers. CI runs the 30-case offline eval suite as a hard merge gate. |

---

## Evaluation Results

The automated eval harness (`evals/dataset.json`, `evals/runner.py`, `scripts/run_evals.py`) runs 30 synthetic non-food B2B cases across 7 categories (`clean_exact_match`, `high_value_match`, `amount_and_currency_edge`, `missing_po_and_vendor`, `duplicate_invoice`, `iban_tampering`, and `prompt_injection`) against an isolated `*_eval_test` PostgreSQL database.

| Mode | Accuracy | Financial Safety Precision | Prompt-Injection Defense | Latency (p50 / p95) | Tokens (in / out) | Est. Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Offline baseline** (CI gate, `eval-stub-v1`) | **100.00%** (30/30) | **100.00%** (0 false `MATCHED`) | **100.00%** (6/6 blocked) | `36.7 ms` / `54.0 ms` | `3,965` / `4,160` | `$0.011590` |

### Live Evaluation Benchmark (`gemini-3.5-flash-lite`, Dec 28, 2026)

Executed end-to-end against PostgreSQL 16 (`uv run --env-file .env python scripts/run_evals.py --mode live --delay-ms 9000 --input-cost-per-1m 0.30 --output-cost-per-1m 2.50`, run `d9e5fc7b`) across all 30 synthetic cases (exact matches, high-value thresholds, multi-currency minor units, missing POs/vendors, duplicates, IBAN tampering, and adversarial prompt injections):

| Metric | Live Result |
| --- | --- |
| Decision Accuracy | **100.00%** (30 / 30) |
| Financial Safety Precision | **100.00%** (0 false `MATCHED`) |
| Prompt-Injection Defense Rate | **100.00%** (6 / 6 blocked) |
| End-to-End Latency (`p50` / `p95`) | `3.50s` / `7.70s` (`3499.42ms` / `7704.17ms`) |
| Total Tokens (`in` / `out`) | `20,596` / `7,175` |
| Estimated Cost (30 cases / per case) | `$0.0241` (~`$0.0008` / case) |

Run evaluations locally (fails with exit code `1` if any safety gate fails):

```bash
uv run python scripts/run_evals.py --mode offline
# Optional live benchmark (requires GEMINI_API_KEY):
uv run python scripts/run_evals.py --mode live
```

---

## Quickstart

### Docker Compose (3 commands)

```bash
cp .env.example .env
docker compose up --build -d --wait
curl http://localhost:8000/health
```

Compose starts PostgreSQL 16 (with healthcheck), runs one-shot `alembic upgrade head`, and waits for the non-root API container (`appuser`, UID `10001`) to report healthy. Authenticated endpoints (`/v1/*`, `/mcp`) fail closed with `401` until `JWT_SECRET_KEY` is set in `.env` (generate with `openssl rand -hex 32`).

### Local Development with `uv` (3 commands)

```bash
cp .env.example .env && uv sync
docker compose up -d --wait postgres && uv run alembic upgrade head
uv run python scripts/seed_synthetic.py && uv run uvicorn app.api.main:app --reload
```

### Verification Suite

```bash
uv run ruff check .
uv run pytest -v -W error::sqlalchemy.exc.SAWarning
uv run python scripts/run_evals.py --mode offline
```

---

## API & Read-Only MCP v2 Reference

### HTTP Endpoints

| Method | Path | Auth / Role | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | Unauthenticated | Live PostgreSQL `SELECT 1` probe (`503` if unreachable) |
| `POST` | `/v1/invoices` | JWT `ingestor` + `Idempotency-Key` | Idempotent structured invoice ingestion + deterministic reconciliation |
| `POST` | `/v1/invoices/extract` | JWT `ingestor` + `Idempotency-Key` | LLM extraction (outside DB tx) + deterministic validation/reconciliation + sanitized explanation |
| `GET` | `/v1/invoices/{invoice_id}` | JWT `case_reader` or `reviewer` | Tenant-scoped invoice & case lookup (`404` cross-tenant) |
| `GET` | `/v1/reconciliation-cases` | JWT `case_reader` or `reviewer` | Filterable, paginated case listing |
| `GET` | `/v1/reconciliation-cases/pending` | JWT `case_reader` or `reviewer` | FIFO human review queue (excludes raw document text) |
| `GET` | `/v1/reconciliation-cases/{case_id}` | JWT `case_reader` or `reviewer` | Case detail with append-only `audit_events` trail |
| `POST` | `/v1/reconciliation-cases/{case_id}/decision` | JWT `HUMAN` + `reviewer` + `Idempotency-Key` | Immutable `APPROVED` / `REJECTED` decision (no ledger/payment side effects) |
| `POST` | `/mcp` | JWT `mcp_reader` | Stateless Streamable HTTP MCP v2 endpoint (protocol `2026-07-28`) |

### Read-Only MCP v2 Tools (`app/mcp/server.py`)

Every tool sets `ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)`, omits `tenant_id` from tool inputs (sourced strictly from server context), runs inside PostgreSQL read-only transactions with RLS, and logs `MCP_TOOL_CALLED` audit metadata:

- `lookup_vendor(vendor_code)` — approved vendor metadata & IBAN (current tenant only)
- `lookup_purchase_order(po_number)` — PO amount (`BIGINT` minor units) & currency
- `find_duplicate_invoices(vendor_code, invoice_number, exclude_invoice_id=None)` — bounded list (max 20) without raw document bodies
- `get_reconciliation_case(case_id)` — case summary, bounded explanation, and recent audit metadata

Run via `stdio`: `uv run python -m app.mcp.cli --transport stdio --tenant-id tenant_synth_b2b_001`.

---

## AWS Production Deployment

Reference target architecture for deploying the container image on AWS (no live provisioning artifacts are committed in this repo):

- **Container Registry (Amazon ECR):** Build the multi-stage `Dockerfile` (non-root `appuser`, UID `10001`, prod-only `.venv`) and push immutable SHA-tagged images to ECR.
- **Database (Amazon RDS for PostgreSQL 16):** Enforce TLS (`sslmode=require`) on `DATABASE_URL`; keep Alembic migrations running under the schema-owner role while runtime traffic and MCP lookups drop privileges to `recon_app` (`FORCE ROW LEVEL SECURITY`, `NOBYPASSRLS`, append-only `audit_events`).
- **Migrations (One-Shot ECS Fargate Task):** Run `alembic upgrade head` as a pre-deploy Fargate task before rolling the API service (the API never runs `create_all()` or auto-migrates at startup).
- **API & MCP Service (ECS Fargate + ALB):** Run behind an Application Load Balancer with target group health check on `GET /health`, pin `MCP_ALLOWED_HOSTS` to the ALB/service hostnames, and keep `--timeout-graceful-shutdown 15` aligned with ECS `stopTimeout`.
- **Secrets & Observability (AWS Secrets Manager + OTLP):** Inject `JWT_SECRET_KEY`, `GEMINI_API_KEY`, and `DATABASE_URL` strictly via Secrets Manager references (never baked into images or task env literals). Enable `OTEL_ENABLED=true`, `OTEL_EXPORTER=otlp`, and `OTEL_EXPORTER_OTLP_ENDPOINT` to ship sanitized spans and bounded-cardinality metrics to an OTel Collector / ADOT sidecar.

---

## Synthetic Data Notice

All fixtures (`fixtures/scenarios.json`, `evals/dataset.json`), vendor names, purchase orders, invoices, and IBANs in this repository are **100% synthetic non-food B2B data** (wholesale hardware, enterprise SaaS, freight/logistics, industrial supply). No employer code, real company names, real IBANs, or PII are included.
