from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session, SessionTransaction, sessionmaker

from app.core.config import get_settings
from app.rules.schemas import TENANT_ID_RE

_settings = get_settings()

engine = create_engine(
    _settings.database_url,
    pool_pre_ping=True,
    connect_args={"connect_timeout": _settings.db_connect_timeout_seconds},
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def _validate_rls_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str):
        raise ValueError("tenant_id must be a non-empty string.")
    normalized = tenant_id.strip()
    if not TENANT_ID_RE.match(normalized):
        raise ValueError("tenant_id must be 1-64 characters matching [A-Za-z0-9._:-].")
    return normalized


@event.listens_for(Session, "after_begin")
def _apply_tenant_rls_on_begin(
    session: Session,
    _transaction: SessionTransaction,
    connection: Connection,
) -> None:
    """Bind transaction-local PostgreSQL RLS tenant context on every new transaction.

    Registered once at the Session class level (not per request) so it covers
    both production SessionLocal and isolated test sessionmakers, including
    multi-transaction endpoints like POST /v1/invoices/extract.
    """
    tenant_id = session.info.get("tenant_id")
    if isinstance(tenant_id, str) and tenant_id:
        # Drop superuser privileges inside every tenant-scoped transaction so
        # PostgreSQL RLS policies and append-only audit_events grants are enforced.
        connection.execute(text("SET LOCAL ROLE recon_app"))
        connection.execute(
            text("SELECT set_config('app.current_tenant_id', :tenant_id, true)"),
            {"tenant_id": tenant_id},
        )


def set_tenant_context(session: Session, tenant_id: str) -> None:
    """Bind tenant_id for PostgreSQL RLS on the session and current transaction.

    Stores ``tenant_id`` in ``session.info`` so future transactions on the same
    session automatically activate ``recon_app`` and apply
    ``set_config('app.current_tenant_id', ..., true)`` via the Session-level
    ``after_begin`` listener, and immediately applies both if a transaction is
    already active.
    """
    normalized = _validate_rls_tenant_id(tenant_id)
    session.info["tenant_id"] = normalized
    if session.in_transaction():
        session.execute(text("SET LOCAL ROLE recon_app"))
        session.execute(
            text("SELECT set_config('app.current_tenant_id', :tenant_id, true)"),
            {"tenant_id": normalized},
        )


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session per request and ensure cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.info.pop("tenant_id", None)
        db.close()
