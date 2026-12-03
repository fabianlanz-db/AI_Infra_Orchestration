# External runtimes (Pattern A)

An agent runtime outside Databricks (a service on Kubernetes, an agent platform, a desktop app) uses
the same governed backend as an in-workspace agent. Nothing about the backend changes; only how the
runtime authenticates.

## Authentication

Create a service principal for the runtime and use OAuth M2M (`DATABRICKS_HOST`,
`DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`) or, better, workload identity federation from
your platform's identity provider, which needs no secret at all. The SDK picks either up from the
environment. Grant the principal what it calls with `framework.grants.grant_runtime_access`, and
create a Postgres role for it in the Lakebase project if it uses memory.

## One handle

```python
from framework.adapters.external import DatabricksBackend
from framework.memory import actor_key
from framework.tracing import AgentContext

backend = DatabricksBackend(AgentContext(id="planner", origin="external", framework="custom"))

with backend.turn({"question": q}, inbound_headers=request.headers) as span:
    tools = backend.list_tools(backend.mcp_services()[0])
    answer = backend.chat([{"role": "user", "content": q}]).text
    backend.memory(actor_key(user_id, salt="planner")).save("prefers short answers", "preference")
    span.set_outputs(answer)
```

## Distributed tracing

`backend.headers()` (or `tracing.outbound_headers`) returns a W3C `traceparent` for the active span
plus `x-agent-*` identity headers. On the receiving side, `tracing.continue_trace(headers)` makes new
spans children of the caller's span, so a call that crosses services appears as one MLflow trace.
If the runtime already uses OpenTelemetry, keep its context propagation; MLflow reads the same
`traceparent`.

## Networking

Calls go to the workspace host over HTTPS. For private connectivity use the workspace's private
endpoints (AWS PrivateLink, Azure Private Link, GCP Private Service Connect) and allow the runtime's
egress IPs in the workspace IP access lists.
