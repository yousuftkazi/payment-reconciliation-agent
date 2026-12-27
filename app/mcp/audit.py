"""Append-only audit logging for read-only MCP tool invocations."""

import hashlib
import json
import uuid
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AuditEvent
from app.db.session import set_tenant_context


def record_mcp_tool_audit(
    session_factory: sessionmaker[Session],
    *,
    tenant_id: str,
    tool_name: str,
    sanitized_args: dict[str, Any],
    outcome: str,
    latency_ms: int,
    result_count: int | None = None,
    entity_id: uuid.UUID | None = None,
    actor_type: str = "MCP_CLIENT",
    actor_id: str = "mcp_read_only_server",
) -> None:
    """Append an MCP_TOOL_CALLED audit event in a short dedicated transaction.

    Only argument keys and a SHA-256 digest of the canonicalized arguments are
    stored — raw argument values, secrets, and invoice bodies are never logged.
    """
    canonical_args = json.dumps(
        sanitized_args, sort_keys=True, separators=(",", ":"), default=str
    )
    args_sha256 = hashlib.sha256(canonical_args.encode("utf-8")).hexdigest()
    arg_keys = sorted(sanitized_args.keys())
    resolved_entity_id = entity_id or uuid.uuid5(uuid.NAMESPACE_URL, f"mcp-tool:{tool_name}")

    session = session_factory()
    try:
        set_tenant_context(session, tenant_id)
        event = AuditEvent(
            tenant_id=tenant_id,
            entity_type="mcp_tool",
            entity_id=resolved_entity_id,
            event_type="MCP_TOOL_CALLED",
            actor_type=actor_type,
            actor_id=actor_id,
            document_hash=None,
            payload={
                "tool_name": tool_name,
                "arg_keys": arg_keys,
                "args_sha256": args_sha256,
                "outcome": outcome,
                "latency_ms": max(0, int(latency_ms)),
                "result_count": result_count,
            },
        )
        session.add(event)
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.info.pop("tenant_id", None)
        session.close()
