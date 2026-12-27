"""Strict PyJWT bearer token authentication and principal schema.

Security invariants:
- Uses PyJWT exclusively (never python-jose).
- Always pins ``algorithms=[settings.jwt_algorithm]`` (blocks alg=none / confusion).
- Requires and validates ``exp``, ``iss``, ``aud``, and ``sub``.
- Fails closed with generic ``AuthenticationError`` if ``JWT_SECRET_KEY`` is unset
  or verification fails — never leaks secrets, raw tokens, or verification details.
"""

import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app.core.config import Settings, get_settings
from app.rules.schemas import ACTOR_ID_RE, TENANT_ID_RE

logger = logging.getLogger(__name__)

PrincipalActorType = Literal["HUMAN", "AGENT", "SERVICE"]

ROLE_INGESTOR = "ingestor"
ROLE_CASE_READER = "case_reader"
ROLE_REVIEWER = "reviewer"
ROLE_MCP_READER = "mcp_reader"


class AuthenticationError(Exception):
    """Raised when bearer credentials are missing, malformed, expired, or invalid."""


class AuthorizationError(PermissionError):
    """Raised when an authenticated principal lacks required roles or actor_type."""


class AuthPrincipal(BaseModel):
    """Verified JWT principal — the sole source of tenant_id and actor identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sub: str
    tenant_id: str
    actor_type: PrincipalActorType
    roles: tuple[str, ...]

    @field_validator("sub")
    @classmethod
    def _validate_sub(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("sub must be a string.")
        stripped = value.strip()
        if not ACTOR_ID_RE.match(stripped):
            raise ValueError("sub must be 1-128 characters matching [A-Za-z0-9._:@/-].")
        return stripped

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant_id(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("tenant_id must be a string.")
        stripped = value.strip()
        if not TENANT_ID_RE.match(stripped):
            raise ValueError("tenant_id must be 1-64 characters matching [A-Za-z0-9._:-].")
        return stripped

    @field_validator("roles", mode="before")
    @classmethod
    def _validate_roles(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError("roles claim must be a list of role strings.")
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Each role in roles claim must be a string.")
            role = item.strip()
            if not role or len(role) > 64:
                raise ValueError("Role names must be 1-64 non-blank characters.")
            if role not in seen:
                seen.add(role)
                cleaned.append(role)
        return tuple(cleaned)

    def has_any_role(self, allowed_roles: Sequence[str]) -> bool:
        return any(role in self.roles for role in allowed_roles)


def extract_bearer_token(authorization_headers: Sequence[str]) -> str:
    """Extract a single Bearer token from raw Authorization header values."""
    if not authorization_headers:
        raise AuthenticationError("Authentication required.")
    if len(authorization_headers) > 1:
        raise AuthenticationError("Authentication required.")

    raw = authorization_headers[0].strip()
    parts = raw.split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise AuthenticationError("Authentication required.")
    token = parts[1].strip()
    if not token or any(ch.isspace() for ch in token):
        raise AuthenticationError("Authentication required.")
    return token


def verify_access_token(
    token: str,
    settings: Settings | None = None,
) -> AuthPrincipal:
    """Verify a signed JWT and return the validated AuthPrincipal (fail-closed)."""
    cfg = settings or get_settings()
    if cfg.jwt_secret_key is None:
        logger.error("JWT authentication failed closed: JWT_SECRET_KEY is not configured.")
        raise AuthenticationError("Authentication required.")

    secret = cfg.jwt_secret_key.get_secret_value()
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[cfg.jwt_algorithm],
            issuer=cfg.jwt_issuer,
            audience=cfg.jwt_audience,
            leeway=0,
            options={
                "require": ["exp", "iss", "aud", "sub", "tenant_id", "actor_type", "roles"],
                "verify_signature": True,
                "verify_exp": True,
                "verify_nbf": True,
                "verify_iss": True,
                "verify_aud": True,
            },
        )
    except jwt.PyJWTError as exc:
        raise AuthenticationError("Authentication required.") from exc

    if not isinstance(claims, dict):
        raise AuthenticationError("Authentication required.")

    try:
        return AuthPrincipal(
            sub=claims.get("sub"),
            tenant_id=claims.get("tenant_id"),
            actor_type=claims.get("actor_type"),
            roles=claims.get("roles"),
        )
    except ValidationError as exc:
        raise AuthenticationError("Authentication required.") from exc


def create_access_token(
    *,
    sub: str,
    tenant_id: str,
    actor_type: PrincipalActorType,
    roles: Sequence[str],
    settings: Settings | None = None,
    expires_delta: timedelta = timedelta(minutes=30),
    secret_override: str | None = None,
    algorithm_override: str | None = None,
    issuer_override: str | None = None,
    audience_override: str | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Mint a signed JWT for authenticated service tooling and tests."""
    cfg = settings or get_settings()
    if secret_override is not None:
        secret = secret_override
    elif cfg.jwt_secret_key is not None:
        secret = cfg.jwt_secret_key.get_secret_value()
    else:
        raise ValueError("JWT_SECRET_KEY must be configured to mint access tokens.")

    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": sub,
        "tenant_id": tenant_id,
        "actor_type": actor_type,
        "roles": list(roles),
        "iss": issuer_override if issuer_override is not None else cfg.jwt_issuer,
        "aud": audience_override if audience_override is not None else cfg.jwt_audience,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)

    algorithm = algorithm_override if algorithm_override is not None else cfg.jwt_algorithm
    return jwt.encode(payload, secret, algorithm=algorithm)
