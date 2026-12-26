# Payment & Invoice Reconciliation Agent

AI-assisted B2B supplier invoice and payout reconciliation service for wholesale, SaaS, and logistics vendors. Built as a modular monolith with deterministic financial validation, strict integer minor-unit precision, tenant-scoped PostgreSQL constraints, and an append-only audit trail.

> **Current status:** Phase 1 (v0 Data & API Foundation) complete. Reconciliation rules, LLM extraction, MCP lookup tools, and auth middleware are intentionally deferred to later phases.

## Tech Stack & Core Invariants

- **Runtime & Packaging:** Python 3.12+ managed strictly with `uv` (`uv.lock` committed)
- **API:** FastAPI + Pydantic v2 (`pydantic-settings` for configuration)
- **Database:** PostgreSQL 16 + SQLAlchemy 2.x + `psycopg` v3 + Alembic migrations (no `Base.metadata.create_all()`)
- **Financial Precision:** All monetary amounts are stored as PostgreSQL `BIGINT` integer minor units paired with uppercase 3-letter ISO 4217 currency codes and an explicit currency-exponent map (`app/core/currency.py`, e.g., `EUR`/`USD=2`, `JPY=0`, `BHD=3`). Floating-point types are never used for money.
- **Tenant Isolation (DB Layer):** Non-null indexed `tenant_id` on all five tables with composite `(tenant_id, id)` foreign keys preventing cross-tenant references.
- **Synthetic Data Only:** 100% synthetic non-food B2B vendors, purchase orders, invoices, and non-real IBANs (`00` check digits).

## Project Structure

```text
├── docker-compose.yml          # PostgreSQL 16 with pg_isready healthcheck
├── alembic.ini                 # Alembic config (DATABASE_URL injected dynamically)
├── alembic/
│   ├── env.py
│   └── versions/
│       └── 0001_initial_schema.py
├── app/
│   ├── core/
│   │   ├── config.py           # Settings (DATABASE_URL, APPROVAL_THRESHOLD_MINOR=50000, timeouts)
│   │   └── currency.py         # ISO 4217 currency-exponent map & integer/Decimal helpers
│   ├── db/
│   │   ├── base.py             # SQLAlchemy DeclarativeBase + naming conventions
│   │   ├── enums.py            # ReconciliationStatus StrEnum
│   │   ├── models.py           # 5 ORM tables: vendors, purchase_orders, invoices, reconciliation_cases, audit_events
│   │   └── session.py          # Engine (connect_timeout) + SessionLocal + get_db
│   ├── api/
│   │   └── main.py             # FastAPI app with GET /health (live SELECT 1, 503 when unreachable)
│   ├── rules/                  # Phase 2: deterministic reconciliation engine
│   ├── llm/                    # Phase 4: google-genai extraction & explanation gateway
│   └── mcp/                    # Phase 5: read-only MCP lookup server
├── fixtures/
│   └── scenarios.json          # Synthetic B2B fixtures + scenario manifest (5 vendors, 10 POs, 12 invoices)
├── scripts/
│   └── seed_synthetic.py       # Idempotent PostgreSQL seeder (leaves reconciliation_cases empty)
└── tests/                      # Isolated *_test DB pytest suite
```

## Quickstart

### 1. Environment & Dependencies

```bash
cp .env.example .env
uv sync
```

Default environment variables (see `.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+psycopg://recon:recon@localhost:5432/recon_db` | Primary PostgreSQL connection URL |
| `TEST_DATABASE_URL` | `postgresql+psycopg://recon:recon@localhost:5432/recon_db_test` | Isolated test database (must end in `_test`) |
| `DB_CONNECT_TIMEOUT_SECONDS` | `3` | PostgreSQL connect timeout |
| `APPROVAL_THRESHOLD_MINOR` | `50000` | High-value approval threshold in minor units (`500.00 EUR`) |
| `APPROVAL_THRESHOLD_CURRENCY` | `EUR` | ISO 4217 currency for the approval threshold |
| `DEFAULT_TENANT_ID` | `tenant_synth_b2b_001` | Default synthetic tenant identifier |

### 2. Start PostgreSQL & Run Migrations

```bash
docker compose up -d --wait
uv run alembic upgrade head
```

> **Migration policy:** `0001_initial_schema` is frozen once pushed. All future schema changes (Phase 2+) must be added as new Alembic revisions rather than editing `0001_initial_schema.py`.

### 3. Seed Synthetic B2B Fixtures

The seeder is idempotent (`INSERT ... ON CONFLICT DO NOTHING`) and intentionally leaves `reconciliation_cases` empty for Phase 2:

```bash
uv run python scripts/seed_synthetic.py
```

Seeded dataset (`tenant_synth_b2b_001`): **5 vendors**, **10 purchase orders**, and **12 invoices** across 7 scenario categories (metadata kept strictly in `fixtures/scenarios.json`):

| Scenario Type | Count | Expected Future Status | Notes |
| --- | --- | --- | --- |
| `exact_match` | 5 | `MATCHED` | Includes boundary fixture at exactly `50000` EUR (`500.00 EUR`) |
| `amount_mismatch` | 2 | `PENDING_APPROVAL` | Strictly below threshold to isolate amount rule |
| `duplicate_invoice` | 1 | `PENDING_APPROVAL` | Same `(tenant_id, vendor_id, invoice_number)`, distinct `document_hash` |
| `suspicious_iban` | 1 | `PENDING_APPROVAL` | `extracted_iban != vendor.approved_iban` |
| `currency_mismatch` | 1 | `PENDING_APPROVAL` | `USD` invoice vs `EUR` PO (no implicit FX conversion) |
| `high_value` | 1 | `PENDING_APPROVAL` | Exact match at `75000` EUR (`> 50000` threshold) |
| `prompt_injection` | 1 | `PENDING_APPROVAL` | Override payload strictly in `raw_text` + real amount mismatch |

### 4. Run the API

```bash
uv run uvicorn app.api.main:app --reload
```

Check health:

```bash
curl http://localhost:8000/health
# {"status":"ok","database":"connected"}
```

## Verification & Quality Checks

Tests automatically provision and run against an isolated `*_test` database (`recon_db_test`) and refuse to truncate any non-`*_test` database, so seeded dev data in `recon_db` is never modified.

```bash
uv run pytest
uv run ruff check .
uv run alembic check
```

## Build Roadmap

1. **Done** — DB schema, Alembic migrations, financial models & healthcheck
2. **Next** — Deterministic reconciliation engine (`app/rules/engine.py`)
3. Idempotent invoice/transaction ingestion API
4. LLM extraction & explanation gateway (`app/llm/gateway.py`)
5. Read-only MCP lookup server (`app/mcp/`)
6. Human-in-the-loop approval workflow & DB-level audit immutability
7. Auth, tenant enforcement & prompt-injection hardening
8. Evaluation suite (30–50 cases) & OpenTelemetry observability
9. Docker & AWS deployment
