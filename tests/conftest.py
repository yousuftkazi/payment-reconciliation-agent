import os
import re
from collections.abc import Generator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from tests.auth_helpers import TEST_JWT_SECRET

REPO_ROOT = Path(__file__).resolve().parents[1]
_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


@pytest.fixture(scope="session", autouse=True)
def _configure_test_jwt_secret() -> Generator[None, None, None]:
    """Configure a synthetic JWT_SECRET_KEY for tests (never uses production secrets)."""
    previous = os.environ.get("JWT_SECRET_KEY")
    os.environ["JWT_SECRET_KEY"] = TEST_JWT_SECRET
    get_settings.cache_clear()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("JWT_SECRET_KEY", None)
        else:
            os.environ["JWT_SECRET_KEY"] = previous
        get_settings.cache_clear()


def get_test_database_url() -> str:
    """Resolve and validate the isolated test database URL (must end in '_test')."""
    settings = get_settings()
    explicit = os.getenv("TEST_DATABASE_URL") or settings.test_database_url
    if explicit:
        url = make_url(explicit)
    else:
        base_url = make_url(settings.database_url)
        db_name = base_url.database or "recon_db"
        test_db_name = db_name if db_name.endswith("_test") else f"{db_name}_test"
        url = base_url.set(database=test_db_name)

    if not url.database or not url.database.endswith("_test"):
        raise RuntimeError(
            f"Refusing to run destructive tests against non-test database: {url.database!r}. "
            "Set TEST_DATABASE_URL to a database name ending with '_test'."
        )
    if not _SAFE_DB_NAME_RE.match(url.database):
        raise RuntimeError(f"Unsafe test database name: {url.database!r}")
    return url.render_as_string(hide_password=False)


def ensure_test_database_exists(test_db_url: str) -> None:
    url = make_url(test_db_url)
    db_name = url.database
    if not db_name or not db_name.endswith("_test") or not _SAFE_DB_NAME_RE.match(db_name):
        raise RuntimeError(f"Refusing to create unsafe/non-test database: {db_name!r}")

    admin_url = url.set(database="postgres")
    admin_engine = create_engine(
        admin_url,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 3},
    )
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
                {"db_name": db_name},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    finally:
        admin_engine.dispose()


def drop_test_database(test_db_url: str) -> None:
    url = make_url(test_db_url)
    db_name = url.database
    if not db_name or not db_name.endswith("_test") or not _SAFE_DB_NAME_RE.match(db_name):
        raise RuntimeError(f"Refusing to drop unsafe/non-test database: {db_name!r}")

    admin_url = url.set(database="postgres")
    admin_engine = create_engine(
        admin_url,
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 3},
    )
    try:
        with admin_engine.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
    finally:
        admin_engine.dispose()


def get_alembic_config(database_url: str | None = None) -> Config:
    target_url = database_url or get_test_database_url()
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", target_url.replace("%", "%%"))
    return config


@pytest.fixture(scope="session")
def test_engine() -> Generator[Engine, None, None]:
    test_db_url = get_test_database_url()
    ensure_test_database_exists(test_db_url)
    eng = create_engine(
        test_db_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture(scope="session")
def migrated_database(test_engine: Engine) -> None:
    """Apply Alembic migrations to the isolated *_test database once per session."""
    command.upgrade(get_alembic_config(), "head")


@pytest.fixture()
def db_session(
    test_engine: Engine, migrated_database: None
) -> Generator[Session, None, None]:
    """Provide a clean test DB session; refuses to truncate any non-*_test database."""
    db_name = test_engine.url.database
    if not db_name or not db_name.endswith("_test"):
        raise RuntimeError(f"Refusing to truncate non-test database: {db_name!r}")

    with test_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE idempotency_keys, audit_events, reconciliation_cases, "
                "invoices, purchase_orders, vendors CASCADE"
            )
        )

    session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
