"""Add idempotency_keys table and idempotency_status enum.

Revision ID: 0003_add_idempotency_keys
Revises: 0002_source_refs_object_default
Create Date: 2026-12-26 21:55:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_add_idempotency_keys"
down_revision: str | None = "0002_source_refs_object_default"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

IDEMPOTENCY_STATUS_VALUES = ("IN_PROGRESS", "COMPLETED", "FAILED")

idempotency_status_enum = postgresql.ENUM(
    *IDEMPOTENCY_STATUS_VALUES,
    name="idempotency_status",
    create_type=False,
)


def upgrade() -> None:
    idempotency_status_enum.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "idempotency_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("endpoint", sa.String(length=128), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=False),
        sa.Column(
            "status",
            idempotency_status_enum,
            server_default=sa.text("'IN_PROGRESS'"),
            nullable=False,
        ),
        sa.Column("response_status_code", sa.Integer(), nullable=True),
        sa.Column("response_body", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "char_length(request_fingerprint) = 64",
            name=op.f("ck_idempotency_keys_request_fingerprint_sha256_len"),
        ),
        sa.CheckConstraint(
            "response_status_code IS NULL OR "
            "(response_status_code >= 100 AND response_status_code < 600)",
            name=op.f("ck_idempotency_keys_response_status_code_http"),
        ),
        sa.CheckConstraint(
            "status != 'COMPLETED' OR "
            "(response_status_code IS NOT NULL AND response_body IS NOT NULL)",
            name=op.f("ck_idempotency_keys_completed_has_response"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_idempotency_keys")),
        sa.UniqueConstraint(
            "tenant_id",
            "endpoint",
            "idempotency_key",
            name="uq_idempotency_keys_tenant_endpoint_key",
        ),
    )
    op.create_index(
        op.f("ix_idempotency_keys_tenant_id"),
        "idempotency_keys",
        ["tenant_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_idempotency_keys_expires_at"),
        "idempotency_keys",
        ["expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_idempotency_keys_expires_at"), table_name="idempotency_keys")
    op.drop_index(op.f("ix_idempotency_keys_tenant_id"), table_name="idempotency_keys")
    op.drop_table("idempotency_keys")

    idempotency_status_enum.drop(op.get_bind(), checkfirst=True)
