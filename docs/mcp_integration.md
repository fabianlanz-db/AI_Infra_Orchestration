# MCP integration

`framework.mcp` describes where MCP servers live and calls them through the official clients
(`databricks_mcp.DatabricksMCPClient`, `databricks_langchain.DatabricksMultiServerMCPClient`). It
adds no protocol code of its own.

## Choosing a server kind

| Kind | Helper | Governed by | Typical use |
|---|---|---|---|
| Unity Gateway MCP service | `gateway_service`, `system_service`, `list_mcp_services` | UC permissions, gateway rate limits, audit | The default for every tool |
| UC functions | `uc_functions(catalog, schema[, function])` | UC `EXECUTE` | Your SQL or Python functions, including skills published with `framework.uc_publish` |
| AI Search | `ai_search(catalog, schema[, index])` | UC `SELECT` on the index | Retrieval for MCP-only clients |
| External connection | `external_connection(name)` | UC `USE CONNECTION` | Third-party servers not yet registered as services |
| Custom app | `custom_app(name, url)` | App permissions, OAuth only | MCP servers you host on Databricks Apps |

## Authentication

All helpers take a `WorkspaceClient`, so the SDK's unified auth applies: OAuth U2M for people,
OAuth M2M or workload identity federation for services, a PAT only for local development.
`ensure_auth_compatible` rejects a PAT for custom app servers early, because Apps accept only
OAuth. `auth_mode()` labels the call for the `mcp.auth_mode` tag.

On behalf of the user: inside a Databricks App, build a `WorkspaceClient` from the forwarded user
token to call MCP tools as the signed-in user, so UC permissions apply per person. Agent Bricks does
this for tools declared with `auth = "user"` in `agent.toml`.

## Tool catalog for external agents

`framework.catalog.build_tool_catalog(registry, uc_bindings, servers)` returns one JSON payload with
local skills, published UC functions and live MCP tool listings. A server that cannot be listed is
reported under `errors` instead of failing the whole catalog.
