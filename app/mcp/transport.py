"""Stateless Streamable HTTP transport and tenant-binding ASGI middleware for MCP."""

from mcp.server import MCPServer
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.mcp.context import current_tenant_id, validate_tenant_id
from app.mcp.server import mcp_server


class MCPTenantBindingMiddleware:
    """Bind validated X-Tenant-Id header to current_tenant_id for /mcp requests.

    Security note: Phase 7 authentication middleware will replace the
    X-Tenant-Id header check with verified JWT/bearer token claims.
    """

    def __init__(
        self,
        server: MCPServer,
        *,
        streamable_http_path: str = "/mcp",
        host: str = "127.0.0.1",
    ) -> None:
        self._server = server
        self._streamable_http_path = streamable_http_path
        self._host = host
        self._inner_app: ASGIApp = self._build_inner_app()

    def _build_inner_app(self) -> ASGIApp:
        return self._server.streamable_http_app(
            streamable_http_path=self._streamable_http_path,
            stateless_http=True,
            json_response=True,
            host=self._host,
        )

    def refresh_http_app(self) -> None:
        """Rebuild the inner Starlette app so each lifespan gets a fresh session manager."""
        self._inner_app = self._build_inner_app()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._inner_app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path not in (self._streamable_http_path, f"{self._streamable_http_path}/"):
            await self._inner_app(scope, receive, send)
            return

        raw_tenant_id: str | None = None
        for header_name, header_value in scope.get("headers", []):
            if header_name.lower() == b"x-tenant-id":
                raw_tenant_id = header_value.decode("latin-1")
                break

        if raw_tenant_id is None:
            response = JSONResponse(
                status_code=400,
                content={"detail": "Valid X-Tenant-Id header is required for MCP requests."},
            )
            await response(scope, receive, send)
            return

        try:
            tenant_id = validate_tenant_id(raw_tenant_id)
        except ValueError:
            response = JSONResponse(
                status_code=400,
                content={"detail": "Valid X-Tenant-Id header is required for MCP requests."},
            )
            await response(scope, receive, send)
            return

        token = current_tenant_id.set(tenant_id)
        try:
            await self._inner_app(scope, receive, send)
        finally:
            current_tenant_id.reset(token)


def create_mcp_http_app(
    server: MCPServer = mcp_server,
    *,
    streamable_http_path: str = "/mcp",
    host: str = "127.0.0.1",
) -> MCPTenantBindingMiddleware:
    """Create the stateless Streamable HTTP MCP ASGI app with tenant binding."""
    return MCPTenantBindingMiddleware(
        server,
        streamable_http_path=streamable_http_path,
        host=host,
    )
