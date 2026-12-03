"""One JSON payload describing every tool an agent can use.

Combines three sources so an external runtime (or a UI) can show and route over one flat list:

* `skills`: in-process skills from a `SkillRegistry` (source `local`),
* `uc_functions`: skills published as Unity Catalog functions (`framework.uc_publish`),
* `mcp_tools`: tools discovered on MCP servers (`framework.mcp`), live via `list_tools`.

The payload is JSON-serialisable end to end.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient

    from framework.mcp import MCPServer
    from framework.skills import SkillRegistry
    from framework.uc_publish import SkillUCBinding


def build_tool_catalog(
    registry: SkillRegistry | None = None,
    uc_bindings: list[SkillUCBinding] | None = None,
    mcp_servers: list[MCPServer] | None = None,
    client: WorkspaceClient | None = None,
) -> dict[str, Any]:
    """Build the catalog. MCP servers that fail to list are reported under `errors`, not raised."""
    mcp_tools, errors = _mcp_tools(mcp_servers or [], client)
    return {
        "skills": _skills(registry),
        "uc_functions": _uc_functions(uc_bindings or []),
        "mcp_tools": mcp_tools,
        "errors": errors,
        "generated_at": datetime.now(UTC).isoformat(),
    }


def _skills(registry: SkillRegistry | None) -> list[dict[str, Any]]:
    if registry is None:
        return []
    return [
        {"name": d.name, "description": d.description, "version": d.version, "tags": list(d.tags),
         "input_schema": dict(d.input_schema), "output_schema": dict(d.output_schema), "source": d.source}
        for d in registry.list_skills() if d.source == "local"
    ]


def _uc_functions(bindings: list[SkillUCBinding]) -> list[dict[str, Any]]:
    return [
        {"skill_name": b.skill_name, "full_name": b.full_name, "connection": b.connection, "path": b.path,
         "comment": b.comment,
         "parameters": [{"name": c.name, "uc_type": c.uc_type, "comment": c.comment, "default": c.default}
                        for c in b.input_columns]}
        for b in bindings
    ]


def _mcp_tools(servers: list[MCPServer], client: WorkspaceClient | None) -> tuple[list[dict], list[dict]]:
    from framework.mcp import client_for

    tools, errors = [], []
    for server in servers:
        try:
            listed = client_for(server, client).list_tools()
        except Exception as exc:  # noqa: BLE001 - one unreachable server must not hide the others
            errors.append({"server": server.name, "url": server.url, "error": str(exc)[:300]})
            continue
        tools += [
            {"name": t.name, "description": t.description or "", "server": server.name,
             "server_kind": server.kind, "server_url": server.url, "input_schema": dict(t.inputSchema or {})}
            for t in listed
        ]
    return tools, errors
