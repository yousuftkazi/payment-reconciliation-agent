import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.routing import Route

from app.api.deps import close_cached_llm_gateway
from app.api.routes import cases, invoices
from app.core.config import get_settings
from app.core.telemetry import configure_telemetry, shutdown_telemetry
from app.db.session import engine, get_db
from app.mcp import create_mcp_http_app, mcp_server

logger = logging.getLogger(__name__)

mcp_http_app = create_mcp_http_app(mcp_server)


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    database: Literal["connected", "unreachable"]


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_telemetry(app=_app, engine=engine, settings=get_settings())
    try:
        async with mcp_http_app.lifespan():
            yield
    finally:
        close_cached_llm_gateway()
        shutdown_telemetry()


app = FastAPI(
    title="Payment & Invoice Reconciliation Agent",
    version="0.1.0",
    lifespan=_lifespan,
)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Fail closed without leaking credentials, Authorization headers, or stack traces."""
    logger.error("Unhandled API exception (%s)", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


app.include_router(invoices.router)
app.include_router(cases.router)


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(db: Annotated[Session, Depends(get_db)]) -> HealthResponse | JSONResponse:
    """Verify API and PostgreSQL database connectivity (unauthenticated)."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "database": "unreachable"},
        )
    return HealthResponse(status="ok", database="connected")


# Register only /mcp and /mcp/ directly (instead of a catch-all "/" mount) so
# POST /mcp works with zero 307 redirect while FastAPI's native 405 Method Not
# Allowed and 404 responses on /health and /v1/* remain completely intact.
app.router.routes.append(
    Route("/mcp", endpoint=mcp_http_app, methods=["GET", "POST", "DELETE"])
)
app.router.routes.append(
    Route("/mcp/", endpoint=mcp_http_app, methods=["GET", "POST", "DELETE"])
)
