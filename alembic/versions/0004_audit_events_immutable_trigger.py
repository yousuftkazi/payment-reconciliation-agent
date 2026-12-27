"""Add DB-level immutability triggers on audit_events.

Revision ID: 0004_audit_events_immutable
Revises: 0003_add_idempotency_keys
Create Date: 2026-12-27 22:30:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004_audit_events_immutable"
down_revision: str | None = "0003_add_idempotency_keys"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE OR REPLACE FUNCTION prevent_audit_events_mutation()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION 'audit_events is append-only; % is not allowed', TG_OP
                USING ERRCODE = '55000';
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_audit_events_immutable
        BEFORE UPDATE OR DELETE ON audit_events
        FOR EACH ROW
        EXECUTE FUNCTION prevent_audit_events_mutation();
        """
    )
    op.execute(
        """
        CREATE OR REPLACE FUNCTION prevent_audit_events_truncate()
        RETURNS TRIGGER AS $$
        BEGIN
            IF current_database() NOT LIKE '%\\_test' ESCAPE '\\' THEN
                RAISE EXCEPTION
                    'audit_events is append-only; TRUNCATE is not allowed on database %',
                    current_database()
                    USING ERRCODE = '55000';
            END IF;
            RETURN NULL;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_audit_events_no_truncate
        BEFORE TRUNCATE ON audit_events
        FOR EACH STATEMENT
        EXECUTE FUNCTION prevent_audit_events_truncate();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_audit_events_no_truncate ON audit_events;")
    op.execute("DROP FUNCTION IF EXISTS prevent_audit_events_truncate();")
    op.execute("DROP TRIGGER IF EXISTS trg_audit_events_immutable ON audit_events;")
    op.execute("DROP FUNCTION IF EXISTS prevent_audit_events_mutation();")
