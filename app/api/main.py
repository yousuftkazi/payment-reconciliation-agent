from typing import Annotated, Literal

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.routes import cases, invoices
from app.db.session import get_db


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    database: Literal["connected", "unreachable"]


app = FastAPI(title="Payment & Invoice Reconciliation Agent", version="0.1.0")
app.include_router(invoices.router)
app.include_router(cases.router)


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(db: Annotated[Session, Depends(get_db)]) -> HealthResponse | JSONResponse:
    """Verify API and PostgreSQL database connectivity."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "database": "unreachable"},
        )
    return HealthResponse(status="ok", database="connected")
