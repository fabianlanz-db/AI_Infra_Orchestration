# AI Infra Orchestration

Templates for plugging any agent runtime into a governed Databricks agentic backend. Teams keep
their framework of choice (LangGraph, DSPy, Agent Bricks, an external service) and get the same
backend underneath: governed models and tools through Unity Gateway, memory in Lakebase,
retrieval on AI Search, and tracing, evaluation and monitoring in MLflow 3, all under Unity
Catalog.

The repository has three parts:

* **`framework/`**, a small Python package with one module per backend capability. It wraps the
  official Databricks libraries (`databricks-sdk`, `databricks-langchain`, `databricks-mcp`,
  `mlflow`) with the defaults and guardrails that production agents need.
* **A Databricks Asset Bundle** that deploys the shared backend: a Unity Gateway model service, a
  Lakebase project, a trace experiment stored in Unity Catalog, a quality-gate job, a monitoring job
  and a showcase app.
* **Templates and examples**: a LangGraph agent, an Agent Bricks overlay, DSPy and external runtime
  adapters, and a live smoke test that checks the whole stack.

## Architecture

```mermaid
flowchart LR
    subgraph Runtimes["Agent runtimes"]
        R1["LangGraph / LangChain v1"]
        R2["Agent Bricks app"]
        R3["DSPy program"]
        R4["External service<br/>(Pattern A)"]
    end

    subgraph Framework["framework/"]
        LLM["llm<br/>gateway model calls"]
        MCP["mcp<br/>gateway MCP services"]
        MEM["memory<br/>checkpoints + long-term"]
        RET["retrieval<br/>AI Search"]
        TR["tracing<br/>UC traces, tags, traceparent"]
        EV["evaluation<br/>scorers, gate, monitoring"]
        ORC["skills · router · uc_publish"]
    end

    subgraph Backend["Databricks backend (Unity Catalog governed)"]
        UGM["Unity Gateway<br/>model service"]
        UGT["Unity Gateway<br/>MCP services"]
        LB[("Lakebase<br/>Postgres + pgvector")]
        AIS["AI Search index"]
        ML["MLflow experiment<br/>traces in UC tables"]
        UCF["UC functions"]
    end

    Runtimes --> Framework
    LLM --> UGM
    MCP --> UGT
    MCP --> UCF
    MEM --> LB
    RET --> AIS
    TR --> ML
    EV --> ML
    ORC --> UCF
```

A turn in the showcase agent: the user's question goes to a LangGraph agent whose LLM is the
Unity Gateway model service. The agent recalls the user's facts from Lakebase, calls MCP and
retrieval tools, and pauses for human approval before a tool that changes something. The paused
state is checkpointed in Lakebase, so approval can resume on any replica. The whole turn is one
MLflow trace stored in Unity Catalog, and registered scorers grade it automatically.

## Which capability for which need

| Need | Use | Module |
|---|---|---|
| Call an LLM with fallback, rate limits and an audit table | Unity Gateway model service | `framework.llm` |
| Give an agent tools without writing integrations | Unity Gateway MCP services (`system.ai.*` and your own) | `framework.mcp` |
| Expose your own logic as a governed tool for every client | UC function over a UC HTTP connection | `framework.uc_publish` |
| Survive restarts and pause for approval | LangGraph checkpoints in Lakebase | `framework.memory.checkpointer` |
| Remember users across conversations | Semantic long-term memory in Lakebase | `framework.memory.LongTermMemory` |
| Ground answers in documents | AI Search hybrid retrieval | `framework.retrieval` |
| See every step of every turn | MLflow 3 tracing to Unity Catalog | `framework.tracing` |
| Block a bad release | Quality gate with judges and code scorers | `framework.evaluation.run_gate` |
| Catch regressions in production | Registered scorers on live traces | `framework.evaluation.start_monitoring` |
| Dispatch deterministically before the model | Rule, embedding, LLM and composite routers | `framework.router` |
| Least-privilege access for the runtime | UC, gateway, experiment and Lakebase grants | `framework.grants` |

## Quickstart

### 1. Deploy the backend

Requires the Databricks CLI (v0.270 or later) and `uv`.

```bash
make install
make deploy PROFILE=<profile>          # copies framework/ into the app, then `databricks bundle deploy`
make app-deploy PROFILE=<profile>      # start the showcase app; send it one message so trace tables exist
make app-grants PROFILE=<profile>      # least-privilege grants for the app (after that first turn)
make monitoring PROFILE=<profile>      # start production scorers on the trace experiment
make smoke PROFILE=<profile>           # live check of every capability
```

Set `catalog` and `warehouse_id` (and optionally the other bundle variables) in
`.databricks/bundle/dev/variable-overrides.json`, which is not committed. Use `make deploy` rather
than a bare `databricks bundle deploy`: the app needs the copy of `framework/` that `make app-build`
puts next to it. The bundle creates the schema
`<catalog>.<schema>`, the model service `<catalog>.<schema>.agent_llm`, the Lakebase project, the
experiment, the two jobs and the app `ai-infra-agent-showcase`. In development mode, names get a
`dev_<user>_` prefix.

### 2. Plug in a LangGraph agent (in the workspace or a Databricks App)

```python
from framework.adapters.langgraph import approval_command, build_agent, run_turn
from framework.memory import LongTermMemory, actor_key, async_checkpointer, async_long_term_store, memory_tools
from framework.tracing import configure_tracing
from framework import mcp

configure_tracing("/Shared/my-agent", uc_catalog="main", uc_schema="agents", warehouse_id="<id>")
memory = LongTermMemory(await async_long_term_store(), actor_key(user_email, salt="my-agent"))
tools = [*my_tools, *await mcp.langchain_tools([mcp.system_service("dbsql")]), *memory_tools(memory)]

agent = build_agent(tools, SYSTEM_PROMPT, model="main.agents.agent_llm",
                    checkpointer=await async_checkpointer(), require_approval={"create_ticket": True})
turn = await run_turn(agent, "Open a ticket for ORD-1001", thread_id)
if turn.interrupted:                      # a human approves, possibly much later, on any replica
    turn = await run_turn(agent, approval_command(turn.pending_approvals), thread_id)
```

`examples/support_agent.py` is a complete, runnable version, and `apps/showcase/` serves one as a
Databricks App with a chat, an approval card and a memory panel.

### 3. Or start from Agent Bricks

Agent Bricks runs code-first LangGraph agents as Databricks Apps with a managed Session Store,
UC trace storage and on-behalf-of-user tools. `templates/agentbricks_langgraph/` adds this
backend to a project generated with `agentbricks init`: the gateway model service, Lakebase
long-term memory, gateway MCP services, root-span outputs and the quality gate.

### 4. Or connect an external runtime (Pattern A)

```python
from framework.adapters.external import DatabricksBackend
from framework.tracing import AgentContext

backend = DatabricksBackend(AgentContext(id="planner", origin="external", framework="custom"))
with backend.turn({"question": q}, inbound_headers=request.headers) as span:
    answer = backend.chat([{"role": "user", "content": q}]).text
    span.set_outputs(answer)
```

The runtime authenticates as a service principal (OAuth M2M or workload identity federation) and
joins its own distributed trace through `traceparent`. See
[`docs/external_runtimes.md`](docs/external_runtimes.md). DSPy programs use
`framework.adapters.dspy.gateway_lm()` as their `dspy.LM`.

## Evaluate and monitor

```bash
agent-eval gate --agent examples.support_agent:predict --cases examples/eval_cases.json
make gate PROFILE=<profile>          # same gate as a serverless job
make monitoring PROFILE=<profile>    # code scorers on every trace, judges on a sample
```

Code scorers (tool failures, tool count, latency objective, empty answers, invented IDs, routing
accuracy) are free and deterministic. LLM judges cover safety, relevance, PII, tool-call quality,
correctness and your guidelines. See
[`docs/evaluation_and_monitoring.md`](docs/evaluation_and_monitoring.md).

## Repository layout

```
framework/                  the package (one module per capability)
  config.py llm.py mcp.py memory.py retrieval.py tracing.py grants.py
  skills.py catalog.py uc_publish.py router/
  evaluation/               code_scorers, judges, gate, monitoring
  adapters/                 langgraph, dspy, external
databricks.yml resources/   bundle: backend, jobs, app
apps/showcase/              FastAPI app: LangGraph agent, approval card, memory panel
templates/agentbricks_langgraph/   overlay for an `agentbricks init` project
examples/                   support agent and its evaluation set
scripts/                    smoke_test, grant_app_access, run_routing_eval, job wrappers for agent-eval
tests/unit/                 unit tests, no workspace needed
docs/                       capability guides
```

Guides: [Unity Gateway](docs/unity_gateway.md), [MCP](docs/mcp_integration.md),
[memory](docs/memory.md), [evaluation and monitoring](docs/evaluation_and_monitoring.md),
[observability tags](docs/observability_tags.md), [UC function publishing](docs/uc_function_publishing.md),
[skills and routing](docs/routing_architecture.md), [external runtimes](docs/external_runtimes.md).

## Upgrading from 0.x

Version 1.0 replaces the custom implementations with the official Databricks components. There are
no compatibility shims.

| 0.x | 1.0 |
|---|---|
| `fm_agent_utils.FmAgentClient` (serving endpoint, Llama 3.3) | `llm.chat` / `gateway_client` / `chat_model` on a Unity Gateway model service |
| `lakebase_utils.LakebaseMemoryStore` (password fallback, user probing) | `memory.lakebase_pool`, `checkpointer`, `LongTermMemory` (OAuth only) |
| `langgraph_adapter.LakebaseCheckpointer`, `DatabricksChatModel` | `databricks_langchain` `CheckpointSaver` and `ChatDatabricks` via `memory` and `llm` |
| `mcp_client`, `mcp_auth`, `mcp_servers`, `mcp_catalog_utils` | `framework.mcp` on `databricks-mcp`, with Unity Gateway MCP services |
| `vector_search_utils` (fixed columns) | `retrieval.search` (your columns) and `retrieval.retriever_tool` |
| `judge_hooks` (offline only) | `evaluation`: code scorers, MLflow 3 judges, gate, production monitoring |
| `uc_function_publisher` (token in a Python body) | `uc_publish` (SQL function over a UC HTTP connection) |
| `skill_registry`, `unified_catalog` | `skills` (typed tool args) and `catalog.build_tool_catalog` |
| Streamlit app with a vendored copy of the package | FastAPI app deployed by the bundle, same package |

## Verified

`make smoke` passed against a Databricks workspace on 2026-12-03 with `databricks-sdk` 0.172,
`mlflow` 3.18, `databricks-langchain` 0.23, `databricks-mcp` 0.9.2 and `langchain` 1.5.

## Development

```bash
make install && make lint && make test     # unit tests need no workspace
```

Installs go through your configured package index. CI runs lint, the unit tests and the routing
regression on Python 3.11 and 3.12.
