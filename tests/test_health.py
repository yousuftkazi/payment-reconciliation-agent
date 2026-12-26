import time
from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.main import app
from app.db.session import get_db


def test_health_returns_200_with_live_db(
    test_engine: Engine, migrated_database: None
) -> None:
    session_factory = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)

    def _override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        client = TestClient(app)
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


def test_health_returns_503_against_unreachable_postgres() -> None:
    unreachable_engine = create_engine(
        "postgresql+psycopg://secret_user:secret_pass@127.0.0.1:1/recon_db_test",
        connect_args={"connect_timeout": 1},
    )
    session_factory = sessionmaker(bind=unreachable_engine, autoflush=False, autocommit=False)

    def _override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    started = time.monotonic()
    try:
        client = TestClient(app)
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()
        unreachable_engine.dispose()
    elapsed = time.monotonic() - started

    assert response.status_code == 503
    assert response.json() == {"status": "error", "database": "unreachable"}
    assert "secret_pass" not in response.text
    assert elapsed < 5.0
