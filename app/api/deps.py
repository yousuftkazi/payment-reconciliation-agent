import re
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, HTTPException

from app.core.config import get_settings
from app.llm.gateway import LLMGateway, create_llm_gateway
from app.rules.schemas import ActorContext

_TENANT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_ACTOR_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
_VALID_ACTOR_TYPES = frozenset({"HUMAN", "AGENT", "SYSTEM"})

__all__ = [
    "ActorContext",
    "close_cached_llm_gateway",
    "get_actor_context",
    "get_idempotency_key",
    "get_llm_gateway",
    "get_tenant_id",
]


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


def get_actor_context(
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    x_actor_type: Annotated[str, Header(alias="X-Actor-Type")],
    x_actor_id: Annotated[str, Header(alias="X-Actor-Id")],
) -> ActorContext:
    """Extract explicit actor identity from X-Tenant-Id, X-Actor-Type, and X-Actor-Id.

    Security note: Phase 7 authentication middleware will replace this header
    extraction with verified JWT/bearer token claims without changing any
    downstream approval service logic. Callers must never pass ``tenant_id``,
    ``actor_type``, or ``actor_id`` inside JSON request bodies.
    """
    normalized_type = x_actor_type.strip().upper()
    if normalized_type not in _VALID_ACTOR_TYPES:
        raise HTTPException(
            status_code=422,
            detail="X-Actor-Type header must be one of HUMAN, AGENT, or SYSTEM.",
        )

    normalized_actor_id = x_actor_id.strip()
    if not _ACTOR_ID_RE.match(normalized_actor_id):
        raise HTTPException(
            status_code=422,
            detail="X-Actor-Id header must be 1-128 characters matching [A-Za-z0-9._:@/-].",
        )

    return ActorContext(
        tenant_id=tenant_id,
        actor_type=normalized_type,  # type: ignore[arg-type]
        actor_id=normalized_actor_id,
    )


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
