"""Request-scoped tenant context for the read-only MCP lookup server.

Security note: Phase 7 authentication middleware will populate this context
from verified JWT/bearer token claims instead of the X-Tenant-Id header.
Tools must never accept ``tenant_id`` as an LLM-supplied argument.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from mcp.server.mcpserver.exceptions import ToolError

current_tenant_id: ContextVar[str | None] = ContextVar("mcp_current_tenant_id", default=None)
current_actor_identity: ContextVar[tuple[str, str] | None] = ContextVar(
    "mcp_current_actor_identity", default=None
)

_DEFAULT_ACTOR_IDENTITY = ("MCP_CLIENT", "mcp_read_only_server")
_TENANT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def validate_tenant_id(tenant_id: str) -> str:
    """Validate and normalize a tenant identifier."""
    if not isinstance(tenant_id, str):
        raise ValueError("tenant_id must be 1-64 characters matching [A-Za-z0-9._:-].")
    normalized = tenant_id.strip()
    if not _TENANT_ID_RE.match(normalized):
        raise ValueError("tenant_id must be 1-64 characters matching [A-Za-z0-9._:-].")
    return normalized


def require_tenant_id() -> str:
    """Return the bound tenant_id or fail closed with ToolError."""
    raw = current_tenant_id.get()
    if raw is None:
        raise ToolError("Tenant context is required.")
    try:
        return validate_tenant_id(raw)
    except ValueError as exc:
        raise ToolError("Tenant context is required.") from exc


@contextmanager
def bind_tenant_context(tenant_id: str) -> Iterator[str]:
    """Bind a validated tenant_id for the duration of the context block."""
    normalized = validate_tenant_id(tenant_id)
    token = current_tenant_id.set(normalized)
    try:
        yield normalized
    finally:
        current_tenant_id.reset(token)


def get_actor_identity() -> tuple[str, str]:
    """Return the bound (actor_type, actor_id) or the default MCP_CLIENT identity."""
    return current_actor_identity.get() or _DEFAULT_ACTOR_IDENTITY
