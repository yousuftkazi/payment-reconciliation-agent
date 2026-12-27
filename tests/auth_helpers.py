"""Shared signed-JWT helpers for Phase 7+ API and MCP integration tests."""

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from app.core.auth import (
    ROLE_CASE_READER,
    ROLE_INGESTOR,
    ROLE_MCP_READER,
    ROLE_REVIEWER,
    PrincipalActorType,
    create_access_token,
)

TEST_JWT_SECRET = "synthetic-test-jwt-secret-key-at-least-48-chars-0001"
ALL_TEST_ROLES: tuple[str, ...] = (
    ROLE_INGESTOR,
    ROLE_CASE_READER,
    ROLE_REVIEWER,
    ROLE_MCP_READER,
)


def make_bearer_token(
    tenant_id: str,
    *,
    sub: str = "reviewer.alice",
    actor_type: PrincipalActorType = "HUMAN",
    roles: Sequence[str] = ALL_TEST_ROLES,
    expires_delta: timedelta = timedelta(minutes=30),
    secret: str | None = None,
    algorithm: str | None = None,
    issuer: str | None = None,
    audience: str | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Mint a signed JWT for tests."""
    return create_access_token(
        sub=sub,
        tenant_id=tenant_id,
        actor_type=actor_type,
        roles=roles,
        expires_delta=expires_delta,
        secret_override=secret if secret is not None else TEST_JWT_SECRET,
        algorithm_override=algorithm,
        issuer_override=issuer,
        audience_override=audience,
        extra_claims=extra_claims,
    )


def make_auth_headers(
    tenant_id: str,
    *,
    sub: str = "reviewer.alice",
    actor_type: PrincipalActorType = "HUMAN",
    roles: Sequence[str] = ALL_TEST_ROLES,
    idempotency_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    **token_kwargs: Any,
) -> dict[str, str]:
    """Build Authorization Bearer headers (and optional Idempotency-Key) for tests."""
    token = make_bearer_token(
        tenant_id,
        sub=sub,
        actor_type=actor_type,
        roles=roles,
        **token_kwargs,
    )
    headers: dict[str, str] = {"Authorization": f"Bearer {token}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    if extra_headers:
        headers.update(extra_headers)
    return headers
