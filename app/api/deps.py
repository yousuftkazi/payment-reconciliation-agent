"""FastAPI authentication, RBAC, tenant-RLS, and shared dependencies."""

from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.auth import (
    ROLE_CASE_READER,
    ROLE_INGESTOR,
    ROLE_REVIEWER,
    AuthenticationError,
    AuthPrincipal,
    PrincipalActorType,
    extract_bearer_token,
    verify_access_token,
)
from app.core.config import get_settings
from app.db.session import get_db, set_tenant_context
from app.llm.gateway import LLMGateway, create_llm_gateway
from app.rules.schemas import ActorContext

__all__ = [
    "ActorContext",
    "AuthPrincipal",
    "close_cached_llm_gateway",
    "get_current_principal",
    "get_idempotency_key",
    "get_llm_gateway",
    "get_reviewer_actor_context",
    "get_tenant_db",
    "require_case_reader",
    "require_ingestor",
    "require_roles",
]


def get_current_principal(request: Request) -> AuthPrincipal:
    """Authenticate the caller strictly from ``Authorization: Bearer <token>``.

    Client-supplied ``X-Tenant-Id``, ``X-Actor-Type``, and ``X-Actor-Id``
    headers (and any body tenant/actor fields) are completely ignored.
    """
    auth_headers = request.headers.getlist("authorization")
    try:
        token = extract_bearer_token(auth_headers)
        return verify_access_token(token)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def require_roles(
    *allowed_roles: str,
    required_actor_type: PrincipalActorType | None = None,
) -> Callable[[AuthPrincipal], AuthPrincipal]:
    """Return a FastAPI dependency enforcing least-privilege roles and optional actor_type."""

    def _guard(
        principal: Annotated[AuthPrincipal, Depends(get_current_principal)],
    ) -> AuthPrincipal:
        if required_actor_type is not None and principal.actor_type != required_actor_type:
            raise HTTPException(status_code=403, detail="Insufficient permissions.")
        if allowed_roles and not principal.has_any_role(allowed_roles):
            raise HTTPException(status_code=403, detail="Insufficient permissions.")
        return principal

    return _guard


require_ingestor = require_roles(ROLE_INGESTOR)
require_case_reader = require_roles(ROLE_CASE_READER, ROLE_REVIEWER)
_require_human_reviewer = require_roles(ROLE_REVIEWER, required_actor_type="HUMAN")


def get_reviewer_actor_context(
    principal: Annotated[AuthPrincipal, Depends(_require_human_reviewer)],
) -> ActorContext:
    """Convert a verified HUMAN reviewer JWT principal into a service-layer ActorContext."""
    return ActorContext(
        tenant_id=principal.tenant_id,
        actor_type=principal.actor_type,
        actor_id=principal.sub,
    )


def get_tenant_db(
    db: Annotated[Session, Depends(get_db)],
    principal: Annotated[AuthPrincipal, Depends(get_current_principal)],
) -> Session:
    """Bind verified principal.tenant_id to PostgreSQL RLS on the request DB session."""
    set_tenant_context(db, principal.tenant_id)
    return db


def get_idempotency_key(request: Request) -> str:
    """Extract and validate a single required Idempotency-Key header."""
    values = request.headers.getlist("idempotency-key")
    if len(values) != 1:
        raise HTTPException(
            status_code=422,
            detail="Exactly one valid Idempotency-Key header is required.",
        )
    normalized = values[0].strip()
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
