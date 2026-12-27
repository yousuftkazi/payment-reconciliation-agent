import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ENUM as PG_ENUM
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.enums import IdempotencyStatus, ReconciliationStatus

reconciliation_status_enum = PG_ENUM(
    ReconciliationStatus,
    name="reconciliation_status",
    create_type=False,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)

idempotency_status_enum = PG_ENUM(
    IdempotencyStatus,
    name="idempotency_status",
    create_type=False,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)


class Vendor(Base):
    __tablename__ = "vendors"
    __table_args__ = (
        UniqueConstraint("tenant_id", "id", name="uq_vendors_tenant_id_id"),
        UniqueConstraint("tenant_id", "vendor_code", name="uq_vendors_tenant_vendor_code"),
        CheckConstraint(
            "char_length(default_currency) = 3 AND default_currency = UPPER(default_currency)",
            name="default_currency_iso3",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    vendor_code: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    approved_iban: Mapped[str] = mapped_column(String(34), nullable=False)
    default_currency: Mapped[str] = mapped_column(String(3), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    purchase_orders: Mapped[list["PurchaseOrder"]] = relationship(
        back_populates="vendor",
        foreign_keys="[PurchaseOrder.tenant_id, PurchaseOrder.vendor_id]",
    )
    invoices: Mapped[list["Invoice"]] = relationship(
        back_populates="vendor",
        foreign_keys="[Invoice.tenant_id, Invoice.vendor_id]",
    )


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    __table_args__ = (
        UniqueConstraint("tenant_id", "id", name="uq_purchase_orders_tenant_id_id"),
        UniqueConstraint("tenant_id", "po_number", name="uq_purchase_orders_tenant_po_number"),
        ForeignKeyConstraint(
            ["tenant_id", "vendor_id"],
            ["vendors.tenant_id", "vendors.id"],
            name="fk_purchase_orders_tenant_vendor",
            ondelete="RESTRICT",
        ),
        CheckConstraint("amount_minor > 0", name="amount_minor_positive"),
        CheckConstraint(
            "char_length(currency) = 3 AND currency = UPPER(currency)",
            name="currency_iso3",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    vendor_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        nullable=False,
        index=True,
    )
    po_number: Mapped[str] = mapped_column(String(64), nullable=False)
    amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    vendor: Mapped[Vendor] = relationship(
        back_populates="purchase_orders",
        foreign_keys="[PurchaseOrder.tenant_id, PurchaseOrder.vendor_id]",
    )
    reconciliation_cases: Mapped[list["ReconciliationCase"]] = relationship(
        back_populates="purchase_order",
        foreign_keys="[ReconciliationCase.tenant_id, ReconciliationCase.purchase_order_id]",
        overlaps="invoice,reconciliation_case",
    )


class Invoice(Base):
    __tablename__ = "invoices"
    __table_args__ = (
        UniqueConstraint("tenant_id", "id", name="uq_invoices_tenant_id_id"),
        UniqueConstraint("tenant_id", "document_hash", name="uq_invoices_tenant_document_hash"),
        ForeignKeyConstraint(
            ["tenant_id", "vendor_id"],
            ["vendors.tenant_id", "vendors.id"],
            name="fk_invoices_tenant_vendor",
            ondelete="RESTRICT",
        ),
        Index(
            "ix_invoices_tenant_vendor_invoice_number",
            "tenant_id",
            "vendor_id",
            "invoice_number",
        ),
        CheckConstraint("amount_minor > 0", name="amount_minor_positive"),
        CheckConstraint(
            "char_length(currency) = 3 AND currency = UPPER(currency)",
            name="currency_iso3",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    vendor_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    invoice_number: Mapped[str] = mapped_column(String(128), nullable=False)
    po_number_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    extracted_iban: Mapped[str | None] = mapped_column(String(34), nullable=True)
    document_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    vendor: Mapped[Vendor | None] = relationship(
        back_populates="invoices",
        foreign_keys="[Invoice.tenant_id, Invoice.vendor_id]",
    )
    reconciliation_case: Mapped["ReconciliationCase | None"] = relationship(
        back_populates="invoice",
        foreign_keys="[ReconciliationCase.tenant_id, ReconciliationCase.invoice_id]",
        overlaps="purchase_order,reconciliation_cases",
    )


class ReconciliationCase(Base):
    __tablename__ = "reconciliation_cases"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "invoice_id"],
            ["invoices.tenant_id", "invoices.id"],
            name="fk_reconciliation_cases_tenant_invoice",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "purchase_order_id"],
            ["purchase_orders.tenant_id", "purchase_orders.id"],
            name="fk_reconciliation_cases_tenant_po",
            ondelete="RESTRICT",
        ),
        Index("ix_reconciliation_cases_tenant_status", "tenant_id", "status"),
        CheckConstraint(
            "discrepancy_currency IS NULL OR "
            "(char_length(discrepancy_currency) = 3 "
            "AND discrepancy_currency = UPPER(discrepancy_currency))",
            name="discrepancy_currency_iso3",
        ),
        CheckConstraint(
            "discrepancy_minor_units IS NULL OR discrepancy_currency IS NOT NULL",
            name="discrepancy_currency_required",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    invoice_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        nullable=False,
        unique=True,
    )
    purchase_order_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    status: Mapped[ReconciliationStatus] = mapped_column(
        reconciliation_status_enum,
        nullable=False,
        default=ReconciliationStatus.RECEIVED,
        server_default=text(f"'{ReconciliationStatus.RECEIVED.value}'"),
    )
    rule_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reason_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    discrepancy_minor_units: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    discrepancy_currency: Mapped[str | None] = mapped_column(String(3), nullable=True)
    source_refs: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    rule_findings: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    invoice: Mapped[Invoice] = relationship(
        back_populates="reconciliation_case",
        foreign_keys="[ReconciliationCase.tenant_id, ReconciliationCase.invoice_id]",
        overlaps="purchase_order,reconciliation_cases",
    )
    purchase_order: Mapped[PurchaseOrder | None] = relationship(
        back_populates="reconciliation_cases",
        foreign_keys="[ReconciliationCase.tenant_id, ReconciliationCase.purchase_order_id]",
        overlaps="invoice,reconciliation_case",
    )


class AuditEvent(Base):
    """Append-only audit trail (UPDATE/DELETE blocked by trigger in 0004_audit_events_immutable)."""

    __tablename__ = "audit_events"
    __table_args__ = (
        Index(
            "ix_audit_events_tenant_entity",
            "tenant_id",
            "entity_type",
            "entity_id",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_type: Mapped[str] = mapped_column(String(32), nullable=False)
    actor_id: Mapped[str] = mapped_column(String(128), nullable=False)
    document_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class IdempotencyKey(Base):
    """Stores atomic idempotency claims and replayable HTTP responses per tenant/endpoint."""

    __tablename__ = "idempotency_keys"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id",
            "endpoint",
            "idempotency_key",
            name="uq_idempotency_keys_tenant_endpoint_key",
        ),
        CheckConstraint(
            "char_length(request_fingerprint) = 64",
            name="request_fingerprint_sha256_len",
        ),
        CheckConstraint(
            "response_status_code IS NULL OR "
            "(response_status_code >= 100 AND response_status_code < 600)",
            name="response_status_code_http",
        ),
        CheckConstraint(
            "status != 'COMPLETED' OR "
            "(response_status_code IS NOT NULL AND response_body IS NOT NULL)",
            name="completed_has_response",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    endpoint: Mapped[str] = mapped_column(String(128), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    request_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[IdempotencyStatus] = mapped_column(
        idempotency_status_enum,
        nullable=False,
        default=IdempotencyStatus.IN_PROGRESS,
        server_default=text(f"'{IdempotencyStatus.IN_PROGRESS.value}'"),
    )
    response_status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_body: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
