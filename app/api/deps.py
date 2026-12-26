from typing import Annotated

from fastapi import Header, HTTPException


def get_tenant_id(
    x_tenant_id: Annotated[str, Header(alias="X-Tenant-Id")],
) -> str:
    """Extract and validate tenant_id from the X-Tenant-Id header.

    Security note: Phase 7 authentication middleware will replace this header
    dependency with verified JWT/token claims; callers must never pass
    ``tenant_id`` inside request JSON bodies.
    """
    normalized = x_tenant_id.strip()
    if not normalized or len(normalized) > 64:
        raise HTTPException(
            status_code=422,
            detail="X-Tenant-Id header must be a non-empty string up to 64 characters.",
        )
    return normalized


def get_idempotency_key(
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
) -> str:
    """Extract and validate the required Idempotency-Key header."""
    normalized = idempotency_key.strip()
    if not normalized or len(normalized) > 128:
        raise HTTPException(
            status_code=422,
            detail="Idempotency-Key header must be a non-empty string up to 128 characters.",
        )
    return normalized
