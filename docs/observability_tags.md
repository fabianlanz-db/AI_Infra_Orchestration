# Observability tag schema

Stable contract for MLflow trace tags emitted by the framework. Downstream
consumers (observability dashboards, evaluation jobs, monitoring tools)
can rely on these keys and values being consistent across versions.

All tags are attached at **trace level** via `mlflow.update_current_trace`,
not span level, because most dashboard tools query at trace granularity.

Tagging is **best-effort**: outside an active span the helpers do nothing, and
when the MLflow backend is unreachable they log at `DEBUG` and return. Tagging
never blocks business logic.

Besides tags, every turn records its request and final answer on the root span
(`framework.tracing.set_turn_io`, `TurnOutput`), which is what judges, monitors
and the Traces UI read.

## Namespaces

| Namespace  | Purpose                                              |
|------------|------------------------------------------------------|
| `agent.*`  | Identity of the caller (in-workspace or external)    |
| `routing.*`| Router decision metadata                             |
| `skill.*`  | Skill execution metadata                             |
| `mcp.*`    | MCP tool invocation metadata                         |

## `agent.*`: caller identity

Emitted by `set_agent_tags(AgentContext)` and `with_agent_context(...)`.

| Key               | Type     | Values / notes                                                  |
|-------------------|----------|-----------------------------------------------------------------|
| `agent.id`        | string   | Stable identifier chosen by the caller                          |
| `agent.origin`    | string   | `internal` (in-workspace) or `external` (Pattern A)             |
| `agent.framework` | string   | `langgraph` / `dspy` / `agentbricks` / `openai` / `custom` / ... |
| `agent.version`   | string   | Semver-ish; defaults to `0.0.0`                                 |
| `agent.principal` | string   | User or service principal; omitted if unknown                   |

Propagation across service boundaries uses the W3C `traceparent` header (the
callee continues the caller's trace with `framework.tracing.continue_trace`)
plus these identity headers, built by `outbound_headers(ctx)`:

`x-agent-id`, `x-agent-origin`, `x-agent-framework`, `x-agent-version`, `x-agent-principal`

## `routing.*`: router decisions

Emitted by each router tier (`RuleBasedRouter`, `LexicalRouter`,
`EmbeddingRouter`, `LLMRouter`). `CompositeRouter` re-tags with the
winning tier's name so the trace reflects composite-adjusted latency.

| Key                    | Type    | Values / notes                                             |
|------------------------|---------|------------------------------------------------------------|
| `routing.tier`         | string  | `rule` / `lexical` / `embedding` / `llm` / custom          |
| `routing.chosen_skill` | string  | Skill name dispatched to; empty if no decision             |
| `routing.confidence`   | float   | `[0.0, 1.0]`, rounded to 4 decimals                        |
| `routing.latency_ms`   | int     | From composite if cascade; from tier otherwise             |
| `routing.alternatives` | string  | Comma-separated runner-up skill names                      |
| `routing.rationale`    | string  | Human-readable; truncated to 200 chars                     |

## `skill.*`: skill execution

Emitted by `run_routed_turn` after skill execution.

| Key                 | Type   | Values / notes                                         |
|---------------------|--------|--------------------------------------------------------|
| `skill.name`        | string | Matches `SkillDefinition.name`                         |
| `skill.source`      | string | `local` / `unity_catalog` / `mcp`                      |
| `skill.version`     | string | From `SkillDefinition.version`                         |
| `skill.latency_ms`  | int    | From `SkillResult.latency_ms`                          |

## `mcp.*`: MCP tool invocations

Emitted by `framework.mcp.call_tool` on every direct MCP tool call. Tools
called by a LangGraph agent appear as TOOL spans instead.

| Key               | Type   | Values / notes                                                       |
|-------------------|--------|----------------------------------------------------------------------|
| `mcp.server`      | string | Server name (`MCPServer.name`)                                       |
| `mcp.server_type` | string | `gateway` / `functions` / `ai_search` / `external` / `custom`        |
| `mcp.server_url`  | string | Actual HTTPS URL invoked (useful for pivoting by endpoint)           |
| `mcp.tool`        | string | Tool name on the server                                              |
| `mcp.latency_ms`  | int    | Wall-clock time of the call                                          |
| `mcp.auth_mode`   | string | `u2m` / `m2m` / `pat`                                                |

## Compatibility guarantees

Additions are backward-compatible. **Removing** or **renaming** a key is a
breaking change and will be called out in release notes.

## Downstream consumers

Traces stored in Unity Catalog land in OpenTelemetry tables in your schema
(`<prefix>_otel_spans`, `_otel_logs`, ...), so these tags can be queried in SQL,
in AI/BI dashboards and by Genie, next to `mlflow.search_traces`. Use them to:

- Attribute cost and latency to specific agents (`agent.id`, `agent.framework`)
- Compare router-tier hit rates (`routing.tier`, `routing.confidence`)
- Audit MCP tool usage per server and auth mode (`mcp.*`)
