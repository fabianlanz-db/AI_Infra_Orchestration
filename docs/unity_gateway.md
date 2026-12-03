# Unity Gateway: governed models and MCP tools

Unity Gateway is the control plane every agent call goes through in this template. It governs two
kinds of services, both Unity Catalog objects with permissions, audit and usage tracking.

## Model services

A model service (`catalog.schema.service`, or a built-in `system.ai.*` service) fronts one or more
foundation models. The bundle deploys `agent_llm` in your schema (`resources/backend.yml`) with:

| Setting | In this template | Why |
|---|---|---|
| Routing | 100% to `system.ai.databricks-claude-sonnet-5-5` | One place to change or A/B the model |
| Fallback | `system.ai.databricks-claude-haiku-5-5` | Agents keep answering when the primary is degraded or rate limited |
| Rate limits | 60 requests per calling identity per minute, 2M tokens per minute for the service | Protects shared capacity from one runaway agent |
| Inference table | `<schema>.agent_llm_*` | Every request and response, for audit and offline evaluation |

Agents call the service by name on the OpenAI-compatible route
`https://<workspace>/ai-gateway/mlflow/v1`. In code:

```python
from framework import llm

llm.chat([{"role": "user", "content": "Hello"}], model="main.agents.agent_llm")  # traced, retried
client = llm.gateway_client()            # openai.OpenAI for any OpenAI-compatible framework
model = llm.chat_model("main.agents.agent_llm")  # LangChain ChatDatabricks(use_ai_gateway=True)
```

Per-identity limits apply to whoever calls the gateway. An app that calls it as its own service
principal shares one bucket across all its users (and an agent turn makes several model calls), so
either raise the limit for that principal or call the gateway with the user's on-behalf-of token
when you need limits per person.

The runtime's identity needs `EXECUTE` on the service (`framework.grants.grant_runtime_access`).
Built-in `system.ai.*` services are available to every workspace user and need no grant.

## MCP services

An MCP service fronts an MCP server: built-in ones in `system.ai` (Genie One, Databricks SQL, web
search, GitHub, Slack, Atlassian, Google and Microsoft workspaces, ...) and the external or custom
servers you register in your own schema. Clients call
`https://<workspace>/ai-gateway/mcp-services/<catalog>.<schema>.<service>` with the `ai-gateway`
OAuth scope; credentials for third-party servers stay in the service's UC connection.

```python
from framework import mcp

mcp.list_mcp_services("schemas/system.ai")          # discover what this workspace exposes
dbsql = mcp.system_service("dbsql")                 # system.ai.dbsql
mine = mcp.gateway_service("main.agents.jira")      # a service you registered
tools = await mcp.langchain_tools([dbsql, mine])    # LangChain tools for a LangGraph agent
mcp.call_tool(dbsql, "execute_sql", {"query": "SELECT 1"})  # direct call, tagged mcp.* on the trace
```

Some built-ins (`dbsql`, `sandbox`, `web_search`) need the Enhanced Unity Gateway preview enabled by
an account admin. `list_mcp_services` only returns what the caller may use.

## Workspace MCP endpoints

UC functions (`/api/2.0/mcp/functions/<catalog>/<schema>[/<function>]`), AI Search indexes
(`/api/2.0/mcp/ai-search/<catalog>/<schema>[/<index>]`) and external servers behind a UC connection
(`/api/2.0/mcp/external/<connection>`) are also available as MCP endpoints. They are governed by UC
permissions but not by Unity Gateway policies, and a workspace admin must enable managed MCP
servers (off by default for workspaces created after 2026-10-19). The legacy Genie endpoint
`/api/2.0/mcp/genie/<space>` is deprecated: use `system.ai.genie_one_mcp`, or
`framework.adapters.langgraph.genie_tool(space_id)` to scope a tool to one space.
