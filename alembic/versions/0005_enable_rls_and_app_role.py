"""Enable PostgreSQL Row-Level Security on all tenant-scoped tables and create recon_app role.

Revision ID: 0005_enable_rls_and_app_role
Revises: 0004_audit_events_immutable
Create Date: 2026-12-28 00:15:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005_enable_rls_and_app_role"
down_revision: str | None = "0004_audit_events_immutable"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OPERATIONAL_TABLES: tuple[str, ...] = (
    "vendors",
    "purchase_orders",
    "invoices",
    "reconciliation_cases",
    "idempotency_keys",
)
_ALL_TENANT_TABLES: tuple[str, ...] = (*_OPERATIONAL_TABLES, "audit_events")
_TENANT_EXPR = "tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')"


def upgrade() -> None:
    # Create non-superuser, NOBYPASSRLS role idempotently (roles are cluster-global).
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'recon_app') THEN
                CREATE ROLE recon_app NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
            END IF;
        END $$;
        """
    )
    op.execute(
        """
        DO $$
        BEGIN
            IF current_user <> 'recon_app' THEN
                EXECUTE format('GRANT recon_app TO %I', current_user);
            END IF;
        END $$;
        """
    )
    op.execute("GRANT USAGE ON SCHEMA public TO recon_app;")

    for table in _OPERATIONAL_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation_{table} ON {table}
            FOR ALL
            USING ({_TENANT_EXPR})
            WITH CHECK ({_TENANT_EXPR});
            """
        )
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO recon_app;")

    # audit_events is strictly append-only (SELECT + INSERT policies & grants only).
    op.execute("ALTER TABLE audit_events ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE audit_events FORCE ROW LEVEL SECURITY;")
    op.execute(
        f"""
        CREATE POLICY tenant_isolation_audit_events_select ON audit_events
        FOR SELECT
        USING ({_TENANT_EXPR});
        """
    )
    op.execute(
        f"""
        CREATE POLICY tenant_isolation_audit_events_insert ON audit_events
        FOR INSERT
        WITH CHECK ({_TENANT_EXPR});
        """
    )
    op.execute("GRANT SELECT, INSERT ON audit_events TO recon_app;")


def downgrade() -> None:
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'recon_app') THEN
                REVOKE ALL PRIVILEGES ON TABLE
                    vendors,
                    purchase_orders,
                    invoices,
                    reconciliation_cases,
                    idempotency_keys,
                    audit_events
                FROM recon_app;
                REVOKE USAGE ON SCHEMA public FROM recon_app;
                IF current_user <> 'recon_app' THEN
                    EXECUTE format('REVOKE recon_app FROM %I', current_user);
                END IF;
            END IF;
        END $$;
        """
    )

    op.execute("DROP POLICY IF EXISTS tenant_isolation_audit_events_insert ON audit_events;")
    op.execute("DROP POLICY IF EXISTS tenant_isolation_audit_events_select ON audit_events;")
    for table in _OPERATIONAL_TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table};")

    for table in _ALL_TENANT_TABLES:
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")
    # Note: Do not DROP ROLE recon_app here because PostgreSQL roles are cluster-global
    # and may still be referenced by grants in sibling databases (e.g., recon_db / *_test).
