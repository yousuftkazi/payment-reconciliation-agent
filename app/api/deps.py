import re
from functools import lru_cache
from typing import Annotated

from fastapi import Header, HTTPException

from app.core.config import get_settings
from app.llm.gateway import LLMGateway, create_llm_gateway

_TENANT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def get_tenant_id(
    x_tenant_id: Annotated[str, Header(alias="X-Tenant-Id")],
) -> str:
    """Extract and validate tenant_id from the X-Tenant-Id header.

    Security note: Phase 7 authentication middleware will replace this header
    dependency with verified JWT/token claims; callers must never pass
    ``tenant_id`` inside request JSON bodies.
    """
    normalized = x_tenant_id.strip()
    if not _TENANT_ID_RE.match(normalized):
        raise HTTPException(
            status_code=422,
            detail="X-Tenant-Id header must be 1-64 characters matching [A-Za-z0-9._:-].",
        )
    return normalized


def get_idempotency_key(
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
) -> str:
    """Extract and validate the required Idempotency-Key header."""
    normalized = idempotency_key.strip()
    if (
        not normalized
        or len(normalized) > 128
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in normalized)
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "Idempotency-Key header must be 1-128 printable characters "
                "without ASCII control characters."
            ),
        )
    return normalized


@lru_cache(maxsize=1)
def _get_cached_llm_gateway() -> LLMGateway:
    return create_llm_gateway(get_settings())


def get_llm_gateway() -> LLMGateway:
    """Provide the cached model-agnostic LLM gateway (overridable in tests)."""
    return _get_cached_llm_gateway()


def close_cached_llm_gateway() -> None:
    """Close and clear the cached LLM gateway client pool on application shutdown."""
    if _get_cached_llm_gateway.cache_info().currsize > 0:
        gateway = _get_cached_llm_gateway()
        close_fn = getattr(gateway, "close", None)
        if callable(close_fn):
            close_fn()
    _get_cached_llm_gateway.cache_clear()
