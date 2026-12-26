"""Update reconciliation_cases.source_refs server_default to JSON object '{}'.

Revision ID: 0002_source_refs_object_default
Revises: 0001_initial_schema
Create Date: 2026-12-26 17:45:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_source_refs_object_default"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "reconciliation_cases",
        "source_refs",
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        existing_nullable=False,
        server_default=sa.text("'{}'::jsonb"),
    )


def downgrade() -> None:
    op.alter_column(
        "reconciliation_cases",
        "source_refs",
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        existing_nullable=False,
        server_default=sa.text("'[]'::jsonb"),
    )
