"""MCP tools on Databricks: where they live, how to find them, how to call them.

**Recommended path: Unity Gateway MCP services.** An MCP service is a Unity Catalog object
(`catalog.schema.service`) that fronts an MCP server with UC permissions, rate limits, audit and
managed credentials. Built-in services live in `system.ai` (Genie One, Databricks SQL, GitHub,
Slack, Atlassian, web search, ...), and you register your own external or custom servers next to
your other assets. Clients call `<workspace>/ai-gateway/mcp-services/<catalog>.<schema>.<service>`
with the `ai-gateway` OAuth scope.

**Workspace MCP endpoints (not governed by Unity Gateway).** `/api/2.0/mcp/functions/...` (UC
functions), `/api/2.0/mcp/ai-search/...` (AI Search, formerly Vector Search) and
`/api/2.0/mcp/external/<connection>` remain available where a workspace admin enabled managed
MCP servers. They are off by default for workspaces created after 2026-10-19, and the legacy Genie
endpoint `/api/2.0/mcp/genie/...` is deprecated in favour of `system.ai.genie_one_mcp`.

Calls go through the official clients: `databricks_mcp.DatabricksMCPClient` for direct use and
`databricks_langchain.DatabricksMultiServerMCPClient` for LangChain/LangGraph tools. Both take a
`WorkspaceClient`, so OAuth refresh is handled by the SDK. Personal access tokens work for
workspace and external servers, never for custom MCP servers hosted on Databricks Apps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from databricks.sdk import WorkspaceClient

from framework.config import workspace_client, workspace_host

ServerKind = Literal["gateway", "functions", "ai_search", "external", "custom"]

# Built-in Unity Gateway MCP services. Availability depends on workspace previews; use
# list_mcp_services(parent="schemas/system.ai") to see what your workspace exposes.
SYSTEM_MCP_SERVICES = {
    "genie": "system.ai.genie_one_mcp",
    "dbsql": "system.ai.dbsql",
    "web_search": "system.ai.web_search",
    "sandbox": "system.ai.sandbox",
    "github": "system.ai.github",
}


@dataclass(frozen=True)
class MCPServer:
    """An MCP server an agent may use: a name for the model, its URL and how it is governed."""

    name: str
    url: str
    kind: ServerKind
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def governed_by_gateway(self) -> bool:
        return self.kind == "gateway"


def _host(client: WorkspaceClient | None) -> str:
    return workspace_host(client or workspace_client())


def gateway_service(full_name: str, *, name: str | None = None, client: WorkspaceClient | None = None,
                    workspace_id: str | None = None) -> MCPServer:
    """A Unity Gateway MCP service, e.g. `main.agents.jira` or `system.ai.dbsql`."""
    if full_name.count(".") != 2:
        raise ValueError(f"MCP service name must be catalog.schema.service, got {full_name!r}")
    url = f"{_host(client)}/ai-gateway/mcp-services/{full_name}"
    if workspace_id:
        url += f"?o={workspace_id}"
    return MCPServer(name=name or full_name.split(".")[-1], url=url, kind="gateway",
                     metadata={"service": full_name})


def system_service(key: str, *, client: WorkspaceClient | None = None) -> MCPServer:
    """A built-in `system.ai` MCP service by short key (`genie`, `dbsql`, `web_search`, ...)."""
    full = SYSTEM_MCP_SERVICES.get(key, key if key.startswith("system.ai.") else f"system.ai.{key}")
    return gateway_service(full, name=key, client=client)


def uc_functions(catalog: str, schema: str, function: str | None = None, *,
                 client: WorkspaceClient | None = None) -> MCPServer:
    """UC functions in a schema (or one function) on the workspace MCP endpoint."""
    path = f"{catalog}/{schema}" + (f"/{function}" if function else "")
    return MCPServer(name=f"uc-functions-{schema}" + (f"-{function}" if function else ""),
                     url=f"{_host(client)}/api/2.0/mcp/functions/{path}", kind="functions",
                     metadata={"catalog": catalog, "schema": schema, "function": function})


def ai_search(catalog: str, schema: str, index: str | None = None, *,
              client: WorkspaceClient | None = None) -> MCPServer:
    """AI Search (formerly Vector Search) indexes on the workspace MCP endpoint."""
    path = f"{catalog}/{schema}" + (f"/{index}" if index else "")
    return MCPServer(name=f"ai-search-{schema}" + (f"-{index}" if index else ""),
                     url=f"{_host(client)}/api/2.0/mcp/ai-search/{path}", kind="ai_search",
                     metadata={"catalog": catalog, "schema": schema, "index": index})


def external_connection(connection: str, *, client: WorkspaceClient | None = None) -> MCPServer:
    """A third-party MCP server behind a UC connection (credentials stay in the connection).

    Prefer registering it as a Unity Gateway MCP service (`gateway_service`) so it also gets
    rate limits and shows up next to the built-in services.
    """
    return MCPServer(name=connection, url=f"{_host(client)}/api/2.0/mcp/external/{connection}",
                     kind="external", metadata={"connection": connection})


def custom_app(name: str, app_url: str) -> MCPServer:
    """A custom MCP server hosted as a Databricks App (OAuth only, no PAT)."""
    url = app_url.rstrip("/")
    return MCPServer(name=name, url=url if url.endswith("/mcp") else f"{url}/mcp", kind="custom")


def list_mcp_services(parent: str = "schemas/system.ai", *,
                      client: WorkspaceClient | None = None) -> list[MCPServer]:
    """Discover the Unity Gateway MCP services under a schema (UC permissions apply)."""
    wc = client or workspace_client()
    servers = []
    for svc in wc.ai_gateway.list_mcp_services(parent=parent):
        full = (svc.name or "").removeprefix("mcp-services/")
        if full.count(".") == 2:
            server = gateway_service(full, client=wc)
            servers.append(MCPServer(server.name, server.url, "gateway",
                                     {**server.metadata, "comment": svc.comment or ""}))
    return servers


def ensure_auth_compatible(server: MCPServer, client: WorkspaceClient | None = None) -> None:
    """Fail early when a PAT is used against a custom (Databricks Apps) MCP server."""
    auth_type = ((client or workspace_client()).config.auth_type or "").lower()
    if server.kind == "custom" and auth_type == "pat":
        raise ValueError(f"{server.name}: custom MCP servers on Databricks Apps need OAuth, not a PAT.")


def auth_mode(client: WorkspaceClient | None = None) -> str:
    """`u2m`, `m2m` or `pat`, for the `mcp.auth_mode` trace tag."""
    auth_type = ((client or workspace_client()).config.auth_type or "").lower()
    if auth_type == "pat":
        return "pat"
    if "m2m" in auth_type or "client-secret" in auth_type or "oidc" in auth_type:
        return "m2m"
    return "u2m"


def client_for(server: MCPServer, client: WorkspaceClient | None = None):
    """A `databricks_mcp.DatabricksMCPClient` for direct `list_tools` / `call_tool` use."""
    from databricks_mcp import DatabricksMCPClient

    wc = client or workspace_client()
    ensure_auth_compatible(server, wc)
    return DatabricksMCPClient(server_url=server.url, workspace_client=wc)


def call_tool(server: MCPServer, tool: str, arguments: dict[str, Any] | None = None,
              client: WorkspaceClient | None = None) -> Any:
    """Call one tool and tag the active trace with `mcp.*` metadata."""
    import time

    from framework.tracing import set_mcp_tags

    start = time.perf_counter()
    result = client_for(server, client).call_tool(tool, arguments or {})
    set_mcp_tags(server=server.name, server_type=server.kind, server_url=server.url, tool=tool,
                 latency_ms=int((time.perf_counter() - start) * 1000), auth_mode=auth_mode(client))
    return result


async def langchain_tools(servers: list[MCPServer], client: WorkspaceClient | None = None,
                          handle_tool_error: bool = True) -> list[Any]:
    """LangChain tools for every tool on the given servers (for LangGraph / LangChain agents)."""
    from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient

    wc = client or workspace_client()
    for server in servers:
        ensure_auth_compatible(server, wc)
    mcp_client = DatabricksMultiServerMCPClient([
        DatabricksMCPServer(name=s.name, url=s.url, workspace_client=wc, handle_tool_error=handle_tool_error)
        for s in servers
    ])
    return await mcp_client.get_tools()
