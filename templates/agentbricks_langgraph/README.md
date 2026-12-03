# Template: an Agent Bricks (LangGraph) agent on the governed backend

Agent Bricks runs a code-first LangGraph agent as a Databricks App with a managed Session Store,
Unity Catalog trace storage, UC function and Genie tools, and on-behalf-of-user auth. This
template adds the pieces from this repository on top of the project `agentbricks init`
generates. It does not replace the scaffold, so you keep upgrading Agent Bricks normally.

| Piece | Where it comes from |
|---|---|
| LLM | The bundle's Unity Gateway model service (`AGENT_MODEL_SERVICE`) |
| Conversation state, approval pauses | Agent Bricks Session Store (`agentbricks sessions bind`) |
| Long-term memory | Your Lakebase project via `framework.memory` (or `agentbricks memory bind`) |
| Data tools | UC functions and Genie in `agent.toml`, Unity Gateway MCP services via `AGENT_MCP_SERVICES` |
| Tracing | Agent Bricks tracing to Unity Catalog, root output set from `TurnOutput` |
| Quality gate, monitoring | `scripts/run_gate.py` and the `start_monitoring` job in this repo |

## Steps

1. Scaffold the agent and install this framework next to it:

   ```bash
   agentbricks init my-agent --framework langgraph
   cd my-agent
   uv add "ai-orchestration-framework @ git+https://github.com/fabianlanz-db/AI_Infra_Orchestration"
   ```

2. Copy `agent/backend.py` and `agent/predict.py` from this folder into `my-agent/agent/`, and merge
   `agent.toml.example` into `agent.toml`.

3. Make three edits to the generated `agent/agent.py`:

   ```python
   from agent.backend import MODEL as BACKEND_MODEL, TurnOutput, gateway_mcp_servers, memory_tools_for

   # (a) the LLM: the Unity Gateway model service unless Agent Bricks binds another one
   MODEL = resolve_model_service() or BACKEND_MODEL

   # (b) in create_agent_graph(): long-term memory and gateway MCP services
   mcp = await mcp_tools([*build_mcp_servers(), *gateway_mcp_servers()], workspace_client_for=workspace_client_for)
   tools = [*all_tools(), *await memory_tools_for(actor), *genie_tools(workspace_client_for=workspace_client_for), *mcp]

   # (c) in run_agent(): record the answer as the trace's root output
   final = TurnOutput()
   with start_trace(name="invoke", inputs=agent_input, session_id=session_id) as span:
       async for event in graph.astream(...):
           if event[0] == "updates":
               final.observe(event[1])
           yield event
       if span is not None and final.value is not None:
           span.set_outputs(final.value)
   ```

   Add the tools that change something to `REQUIRE_APPROVAL` (for example
   `{"create_ticket": True}`). When a turn proposes several of them, the client must send one
   decision per pending call.

4. Add the variables from `app.env.example` to `app.yaml`, then deploy and grant access:

   ```bash
   agentbricks deploy --allow-user-scope-update
   ```

   The app's service principal needs `EXECUTE` on the model service and a role on the Lakebase
   project; `framework.grants.grant_runtime_access` and `grant_lakebase_schemas` do both.

5. Gate and monitor with the `agent-eval` command the framework installs (write `eval_cases.json`
   like `examples/eval_cases.json` in this repository):

   ```bash
   uv run agent-eval gate --agent agent.predict:predict --cases eval_cases.json
   uv run agent-eval monitor --experiment /Shared/agentbricks_traces/my-agent --warehouse_id <id>
   ```

## Identity and memory

Long-term memory must be keyed by who is authenticated, never by what the request body claims.
Pass `memory_tools_for` the identity the runtime resolved from the signed-in user (in a Databricks
App, the `X-Forwarded-Email` header the platform sets). `memory_tools_for` hashes it with a per-app
salt, so the memory table holds no email addresses.

The generated adapter also accepts an `actor` inside `input`
(`{"input": {"actor": ..., "messages": [...]}}`; a top-level `actor` is rejected). Treat that field
as a hint for trusted server-side callers only, and override it with the authenticated identity
for requests that come from users. Without an actor, memory is scoped to the session.
