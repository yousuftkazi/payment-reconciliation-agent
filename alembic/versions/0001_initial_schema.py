"""Initial schema for payment reconciliation agent (Phase 1).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-26 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

RECONCILIATION_STATUS_VALUES = (
    "RECEIVED",
    "ANALYZED",
    "MATCHED",
    "EXCEPTION",
    "PENDING_APPROVAL",
    "APPROVED",
    "REJECTED",
)

reconciliation_status_enum = postgresql.ENUM(
    *RECONCILIATION_STATUS_VALUES,
    name="reconciliation_status",
    create_type=False,
)


def upgrade() -> None:
    reconciliation_status_enum.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "vendors",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("vendor_code", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("approved_iban", sa.String(length=34), nullable=False),
        sa.Column("default_currency", sa.String(length=3), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "char_length(default_currency) = 3 AND default_currency = UPPER(default_currency)",
            name=op.f("ck_vendors_default_currency_iso3"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_vendors")),
        sa.UniqueConstraint("tenant_id", "id", name="uq_vendors_tenant_id_id"),
        sa.UniqueConstraint("tenant_id", "vendor_code", name="uq_vendors_tenant_vendor_code"),
    )
    op.create_index(op.f("ix_vendors_tenant_id"), "vendors", ["tenant_id"], unique=False)

    op.create_table(
        "purchase_orders",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("vendor_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("po_number", sa.String(length=64), nullable=False),
        sa.Column("amount_minor", sa.BigInteger(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "amount_minor > 0",
            name=op.f("ck_purchase_orders_amount_minor_positive"),
        ),
        sa.CheckConstraint(
            "char_length(currency) = 3 AND currency = UPPER(currency)",
            name=op.f("ck_purchase_orders_currency_iso3"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "vendor_id"],
            ["vendors.tenant_id", "vendors.id"],
            name="fk_purchase_orders_tenant_vendor",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_purchase_orders")),
        sa.UniqueConstraint("tenant_id", "id", name="uq_purchase_orders_tenant_id_id"),
        sa.UniqueConstraint("tenant_id", "po_number", name="uq_purchase_orders_tenant_po_number"),
    )
    op.create_index(
        op.f("ix_purchase_orders_tenant_id"), "purchase_orders", ["tenant_id"], unique=False
    )
    op.create_index(
        op.f("ix_purchase_orders_vendor_id"), "purchase_orders", ["vendor_id"], unique=False
    )

    op.create_table(
        "invoices",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("vendor_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("invoice_number", sa.String(length=128), nullable=False),
        sa.Column("po_number_ref", sa.String(length=64), nullable=True),
        sa.Column("amount_minor", sa.BigInteger(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("extracted_iban", sa.String(length=34), nullable=True),
        sa.Column("document_hash", sa.String(length=64), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("source_filename", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "amount_minor > 0",
            name=op.f("ck_invoices_amount_minor_positive"),
        ),
        sa.CheckConstraint(
            "char_length(currency) = 3 AND currency = UPPER(currency)",
            name=op.f("ck_invoices_currency_iso3"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "vendor_id"],
            ["vendors.tenant_id", "vendors.id"],
            name="fk_invoices_tenant_vendor",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_invoices")),
        sa.UniqueConstraint("tenant_id", "id", name="uq_invoices_tenant_id_id"),
        sa.UniqueConstraint("tenant_id", "document_hash", name="uq_invoices_tenant_document_hash"),
    )
    op.create_index(op.f("ix_invoices_tenant_id"), "invoices", ["tenant_id"], unique=False)
    op.create_index(op.f("ix_invoices_vendor_id"), "invoices", ["vendor_id"], unique=False)
    op.create_index(
        "ix_invoices_tenant_vendor_invoice_number",
        "invoices",
        ["tenant_id", "vendor_id", "invoice_number"],
        unique=False,
    )

    op.create_table(
        "reconciliation_cases",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("invoice_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("purchase_order_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "status",
            reconciliation_status_enum,
            server_default=sa.text("'RECEIVED'"),
            nullable=False,
        ),
        sa.Column("rule_id", sa.String(length=64), nullable=True),
        sa.Column("reason_code", sa.String(length=64), nullable=True),
        sa.Column("discrepancy_minor_units", sa.BigInteger(), nullable=True),
        sa.Column("discrepancy_currency", sa.String(length=3), nullable=True),
        sa.Column(
            "source_refs",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "rule_findings",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("explanation", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "discrepancy_currency IS NULL OR "
            "(char_length(discrepancy_currency) = 3 "
            "AND discrepancy_currency = UPPER(discrepancy_currency))",
            name=op.f("ck_reconciliation_cases_discrepancy_currency_iso3"),
        ),
        sa.CheckConstraint(
            "discrepancy_minor_units IS NULL OR discrepancy_currency IS NOT NULL",
            name=op.f("ck_reconciliation_cases_discrepancy_currency_required"),
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "invoice_id"],
            ["invoices.tenant_id", "invoices.id"],
            name="fk_reconciliation_cases_tenant_invoice",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "purchase_order_id"],
            ["purchase_orders.tenant_id", "purchase_orders.id"],
            name="fk_reconciliation_cases_tenant_po",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reconciliation_cases")),
        sa.UniqueConstraint("invoice_id", name=op.f("uq_reconciliation_cases_invoice_id")),
    )
    op.create_index(
        op.f("ix_reconciliation_cases_tenant_id"),
        "reconciliation_cases",
        ["tenant_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_reconciliation_cases_purchase_order_id"),
        "reconciliation_cases",
        ["purchase_order_id"],
        unique=False,
    )
    op.create_index(
        "ix_reconciliation_cases_tenant_status",
        "reconciliation_cases",
        ["tenant_id", "status"],
        unique=False,
    )

    op.create_table(
        "audit_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("entity_type", sa.String(length=64), nullable=False),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("actor_type", sa.String(length=32), nullable=False),
        sa.Column("actor_id", sa.String(length=128), nullable=False),
        sa.Column("document_hash", sa.String(length=64), nullable=True),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_audit_events")),
    )
    op.create_index(op.f("ix_audit_events_tenant_id"), "audit_events", ["tenant_id"], unique=False)
    op.create_index(
        "ix_audit_events_tenant_entity",
        "audit_events",
        ["tenant_id", "entity_type", "entity_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_audit_events_tenant_entity", table_name="audit_events")
    op.drop_index(op.f("ix_audit_events_tenant_id"), table_name="audit_events")
    op.drop_table("audit_events")

    op.drop_index("ix_reconciliation_cases_tenant_status", table_name="reconciliation_cases")
    op.drop_index(
        op.f("ix_reconciliation_cases_purchase_order_id"), table_name="reconciliation_cases"
    )
    op.drop_index(op.f("ix_reconciliation_cases_tenant_id"), table_name="reconciliation_cases")
    op.drop_table("reconciliation_cases")

    op.drop_index("ix_invoices_tenant_vendor_invoice_number", table_name="invoices")
    op.drop_index(op.f("ix_invoices_vendor_id"), table_name="invoices")
    op.drop_index(op.f("ix_invoices_tenant_id"), table_name="invoices")
    op.drop_table("invoices")

    op.drop_index(op.f("ix_purchase_orders_vendor_id"), table_name="purchase_orders")
    op.drop_index(op.f("ix_purchase_orders_tenant_id"), table_name="purchase_orders")
    op.drop_table("purchase_orders")

    op.drop_index(op.f("ix_vendors_tenant_id"), table_name="vendors")
    op.drop_table("vendors")

    reconciliation_status_enum.drop(op.get_bind(), checkfirst=True)
