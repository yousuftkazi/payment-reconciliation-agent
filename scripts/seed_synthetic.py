"""Idempotent synthetic fixture seeder for Phase 1.

Usage:
    uv run python scripts/seed_synthetic.py
    uv run python -m scripts.seed_synthetic
"""

import hashlib
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sqlalchemy import select  # noqa: E402
from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.core.currency import validate_currency_code  # noqa: E402
from app.db.models import Invoice, PurchaseOrder, Vendor  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402

DEFAULT_FIXTURES_PATH = REPO_ROOT / "fixtures" / "scenarios.json"


@dataclass(frozen=True)
class SeedSummary:
    tenant_id: str
    vendors_inserted: int
    purchase_orders_inserted: int
    invoices_inserted: int


def compute_document_hash(raw_text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for invoice raw text."""
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def load_fixtures(fixtures_path: Path | None = None) -> dict[str, Any]:
    path = fixtures_path or DEFAULT_FIXTURES_PATH
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def _verify_no_vendor_drift(
    session: Session, tenant_id: str, expected_rows: list[dict[str, Any]]
) -> None:
    existing_by_code = {
        v.vendor_code: v
        for v in session.scalars(select(Vendor).where(Vendor.tenant_id == tenant_id)).all()
    }
    for expected in expected_rows:
        code = expected["vendor_code"]
        existing = existing_by_code.get(code)
        if existing is None:
            continue
        diffs: list[str] = []
        for field in ("name", "approved_iban", "default_currency"):
            actual_val = getattr(existing, field)
            if actual_val != expected[field]:
                diffs.append(f"{field}: db={actual_val!r} != fixture={expected[field]!r}")
        if diffs:
            raise ValueError(
                f"Seed drift detected for vendor {code!r} ({'; '.join(diffs)}). "
                "Reset the database before re-seeding."
            )


def _verify_no_po_drift(
    session: Session, tenant_id: str, expected_rows: list[dict[str, Any]]
) -> None:
    existing_by_po = {
        po.po_number: po
        for po in session.scalars(
            select(PurchaseOrder).where(PurchaseOrder.tenant_id == tenant_id)
        ).all()
    }
    for expected in expected_rows:
        po_number = expected["po_number"]
        existing = existing_by_po.get(po_number)
        if existing is None:
            continue
        diffs: list[str] = []
        for field in ("vendor_id", "amount_minor", "currency"):
            actual_val = getattr(existing, field)
            if actual_val != expected[field]:
                diffs.append(f"{field}: db={actual_val!r} != fixture={expected[field]!r}")
        if diffs:
            raise ValueError(
                f"Seed drift detected for purchase order {po_number!r} ({'; '.join(diffs)}). "
                "Reset the database before re-seeding."
            )


def _verify_no_invoice_drift(
    session: Session, tenant_id: str, expected_rows: list[dict[str, Any]]
) -> None:
    existing_invoices = session.scalars(
        select(Invoice).where(Invoice.tenant_id == tenant_id)
    ).all()
    existing_by_key = {(inv.invoice_number, inv.source_filename): inv for inv in existing_invoices}
    existing_by_hash = {inv.document_hash: inv for inv in existing_invoices}

    compare_fields = (
        "vendor_id",
        "invoice_number",
        "source_filename",
        "po_number_ref",
        "amount_minor",
        "currency",
        "extracted_iban",
        "document_hash",
        "raw_text",
    )
    for expected in expected_rows:
        natural_key = (expected["invoice_number"], expected["source_filename"])
        existing = existing_by_key.get(natural_key) or existing_by_hash.get(
            expected["document_hash"]
        )
        if existing is None:
            continue
        diffs: list[str] = []
        for field in compare_fields:
            actual_val = getattr(existing, field)
            if actual_val != expected[field]:
                diffs.append(f"{field}: db={actual_val!r} != fixture={expected[field]!r}")
        if diffs:
            raise ValueError(
                f"Seed drift detected for invoice {natural_key!r} ({'; '.join(diffs)}). "
                "Reset the database before re-seeding."
            )


def seed_database(session: Session, fixtures_path: Path | None = None) -> SeedSummary:
    """Idempotently seed synthetic vendors, purchase orders, and invoices.

    Raises ValueError if existing rows in the DB diverge from fixtures on any natural key.
    Leaves reconciliation_cases intentionally empty so Phase 2 computes verdicts.
    """
    data = load_fixtures(fixtures_path)
    tenant_id = str(data["tenant_id"])

    vendor_rows: list[dict[str, Any]] = []
    for vendor in data["vendors"]:
        vendor_rows.append(
            {
                "id": uuid.uuid4(),
                "tenant_id": tenant_id,
                "vendor_code": vendor["vendor_code"],
                "name": vendor["name"],
                "approved_iban": vendor["approved_iban"],
                "default_currency": validate_currency_code(vendor["default_currency"]),
            }
        )

    vendors_inserted = 0
    if vendor_rows:
        stmt = (
            pg_insert(Vendor)
            .values(vendor_rows)
            .on_conflict_do_nothing(index_elements=["tenant_id", "vendor_code"])
            .returning(Vendor.id)
        )
        vendors_inserted = len(session.scalars(stmt).all())
        if vendors_inserted < len(vendor_rows):
            _verify_no_vendor_drift(session, tenant_id, vendor_rows)

    vendor_id_by_code = {
        row.vendor_code: row.id
        for row in session.execute(
            select(Vendor.vendor_code, Vendor.id).where(Vendor.tenant_id == tenant_id)
        )
    }

    po_rows: list[dict[str, Any]] = []
    for po in data["purchase_orders"]:
        vendor_code = po["vendor_code"]
        if vendor_code not in vendor_id_by_code:
            raise ValueError(f"Purchase order {po['po_number']} references unknown {vendor_code}")
        po_rows.append(
            {
                "id": uuid.uuid4(),
                "tenant_id": tenant_id,
                "vendor_id": vendor_id_by_code[vendor_code],
                "po_number": po["po_number"],
                "amount_minor": int(po["amount_minor"]),
                "currency": validate_currency_code(po["currency"]),
            }
        )

    purchase_orders_inserted = 0
    if po_rows:
        stmt = (
            pg_insert(PurchaseOrder)
            .values(po_rows)
            .on_conflict_do_nothing(index_elements=["tenant_id", "po_number"])
            .returning(PurchaseOrder.id)
        )
        purchase_orders_inserted = len(session.scalars(stmt).all())
        if purchase_orders_inserted < len(po_rows):
            _verify_no_po_drift(session, tenant_id, po_rows)

    invoice_rows: list[dict[str, Any]] = []
    for invoice in data["invoices"]:
        vendor_code = invoice.get("vendor_code")
        if vendor_code is not None and vendor_code not in vendor_id_by_code:
            raise ValueError(
                f"Invoice {invoice['invoice_number']} references unknown {vendor_code}"
            )
        vendor_id = vendor_id_by_code[vendor_code] if vendor_code is not None else None
        raw_text = str(invoice["raw_text"])
        invoice_rows.append(
            {
                "id": uuid.uuid4(),
                "tenant_id": tenant_id,
                "vendor_id": vendor_id,
                "invoice_number": invoice["invoice_number"],
                "po_number_ref": invoice.get("po_number_ref"),
                "amount_minor": int(invoice["amount_minor"]),
                "currency": validate_currency_code(invoice["currency"]),
                "extracted_iban": invoice.get("extracted_iban"),
                "document_hash": compute_document_hash(raw_text),
                "raw_text": raw_text,
                "source_filename": invoice["source_filename"],
            }
        )

    invoices_inserted = 0
    if invoice_rows:
        # Check natural-key drift before insert so raw_text edits fail instead of adding extra rows
        _verify_no_invoice_drift(session, tenant_id, invoice_rows)
        stmt = (
            pg_insert(Invoice)
            .values(invoice_rows)
            .on_conflict_do_nothing(index_elements=["tenant_id", "document_hash"])
            .returning(Invoice.id)
        )
        invoices_inserted = len(session.scalars(stmt).all())
        if invoices_inserted < len(invoice_rows):
            _verify_no_invoice_drift(session, tenant_id, invoice_rows)

    session.flush()
    return SeedSummary(
        tenant_id=tenant_id,
        vendors_inserted=vendors_inserted,
        purchase_orders_inserted=purchase_orders_inserted,
        invoices_inserted=invoices_inserted,
    )


def main() -> None:
    with SessionLocal() as session:
        with session.begin():
            summary = seed_database(session)
    print(
        f"Seeded tenant={summary.tenant_id}: "
        f"vendors_inserted={summary.vendors_inserted}, "
        f"purchase_orders_inserted={summary.purchase_orders_inserted}, "
        f"invoices_inserted={summary.invoices_inserted}"
    )


if __name__ == "__main__":
    main()
