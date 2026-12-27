"""CLI entrypoint for running the read-only MCP server (stdio or streamable-http)."""

import argparse
import logging
import os
import sys

import uvicorn

from app.mcp.context import bind_tenant_context, validate_tenant_id
from app.mcp.server import mcp_server
from app.mcp.transport import create_mcp_http_app


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the read-only payment reconciliation MCP lookup server."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for streamable-http mode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Bind port for streamable-http mode (default: 8001).",
    )
    parser.add_argument(
        "--tenant-id",
        default=None,
        help="Tenant ID for local stdio sessions (or set MCP_STDIO_TENANT_ID).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.transport == "stdio":
        raw_tenant_id = (
            args.tenant_id if args.tenant_id is not None else os.getenv("MCP_STDIO_TENANT_ID")
        )
        if raw_tenant_id is None:
            parser.error("stdio mode requires --tenant-id or MCP_STDIO_TENANT_ID.")
        try:
            tenant_id = validate_tenant_id(raw_tenant_id)
        except ValueError as exc:
            parser.error(f"Invalid tenant_id for stdio mode: {exc}")
        # Never write logs or banners to stdout when running over stdio transport.
        logging.basicConfig(stream=sys.stderr, level=logging.INFO, force=True)
        with bind_tenant_context(tenant_id):
            mcp_server.run(transport="stdio")
        return

    app = create_mcp_http_app(mcp_server, host=args.host)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
