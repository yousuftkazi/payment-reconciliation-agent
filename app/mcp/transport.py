"""Stateless Streamable HTTP transport and JWT auth ASGI middleware for MCP."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.auth import (
    ROLE_MCP_READER,
    AuthenticationError,
    extract_bearer_token,
    verify_access_token,
)
from app.core.config import get_settings
from app.mcp.context import current_actor_identity, current_tenant_id
from app.mcp.server import mcp_server

_DEFAULT_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


class MCPTenantBindingMiddleware:
    """Authenticate MCP HTTP requests via verified JWT and bind tenant ContextVar.

    Security invariants:
    - Requires a single valid ``Authorization: Bearer <token>`` header (401 on failure).
    - Requires the ``mcp_reader`` role (403 on insufficient permissions).
    - Completely ignores any client-supplied ``X-Tenant-Id`` header; tenant scoping
      comes exclusively from verified JWT claims.
    - Always resets ``current_tenant_id`` in ``finally``.
    """

    def __init__(
        self,
        server: MCPServer,
        *,
        streamable_http_path: str = "/mcp",
        host: str = "127.0.0.1",
        allowed_hosts: list[str] | None = None,
    ) -> None:
        self._server = server
        self._streamable_http_path = streamable_http_path
        self._host = host
        if allowed_hosts is not None:
            self._allowed_hosts = list(allowed_hosts)
        else:
            configured = list(get_settings().mcp_allowed_hosts)
            if host not in _DEFAULT_LOCAL_HOSTS:
                pattern = f"{host}:*" if ":" not in host else host
                if pattern not in configured:
                    configured.append(pattern)
            self._allowed_hosts = configured
        self._inner_app: ASGIApp = self._build_inner_app()

    def _build_inner_app(self) -> ASGIApp:
        transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=self._allowed_hosts,
        )
        return self._server.streamable_http_app(
            streamable_http_path=self._streamable_http_path,
            stateless_http=True,
            json_response=True,
            host=self._host,
            transport_security=transport_security,
        )

    def refresh_http_app(self) -> None:
        """Rebuild the inner Starlette app so each lifespan gets a fresh session manager."""
        self._inner_app = self._build_inner_app()

    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        """Refresh the HTTP app and run its StreamableHTTP session manager."""
        self.refresh_http_app()
        async with self._server.session_manager.run():
            yield

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._inner_app(scope, receive, send)
            return

        path = scope.get("path", "")
        trailing_slash_path = f"{self._streamable_http_path}/"
        if path not in (self._streamable_http_path, trailing_slash_path):
            await self._inner_app(scope, receive, send)
            return

        auth_headers = [
            header_value.decode("latin-1")
            for header_name, header_value in scope.get("headers", [])
            if header_name.lower() == b"authorization"
        ]
        try:
            token = extract_bearer_token(auth_headers)
            principal = verify_access_token(token)
        except AuthenticationError:
            response = JSONResponse(
                status_code=401,
                content={"detail": "Authentication required."},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        if not principal.has_any_role((ROLE_MCP_READER,)):
            response = JSONResponse(
                status_code=403,
                content={"detail": "Insufficient permissions."},
            )
            await response(scope, receive, send)
            return

        forward_scope = scope
        if path == trailing_slash_path:
            forward_scope = {**scope, "path": self._streamable_http_path}

        token_ctx = current_tenant_id.set(principal.tenant_id)
        actor_ctx = current_actor_identity.set((principal.actor_type, principal.sub))
        try:
            await self._inner_app(forward_scope, receive, send)
        finally:
            current_actor_identity.reset(actor_ctx)
            current_tenant_id.reset(token_ctx)


def create_mcp_http_app(
    server: MCPServer = mcp_server,
    *,
    streamable_http_path: str = "/mcp",
    host: str = "127.0.0.1",
    allowed_hosts: list[str] | None = None,
) -> MCPTenantBindingMiddleware:
    """Create the stateless Streamable HTTP MCP ASGI app with JWT tenant binding."""
    return MCPTenantBindingMiddleware(
        server,
        streamable_http_path=streamable_http_path,
        host=host,
        allowed_hosts=allowed_hosts,
    )
