"""Pattern A: an agent runtime outside Databricks using the Databricks backend.

The runtime (a service on Kubernetes, a SaaS agent platform, a desktop app) authenticates as a
service principal with OAuth M2M (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`,
`DATABRICKS_CLIENT_SECRET`) or workload identity federation, and then uses the same governed
surfaces as in-workspace agents:

* LLM calls through a Unity Gateway model service (rate limits, fallback, inference table),
* tools through Unity Gateway MCP services and UC functions (UC permissions, audit),
* memory in Lakebase, retrieval on AI Search,
* traces in an MLflow experiment, joined to the caller's own trace through W3C `traceparent`.

:class:`DatabricksBackend` bundles those calls so the runtime needs one object. Every call made
inside :meth:`DatabricksBackend.turn` lands in one MLflow trace tagged with the caller's identity.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import mlflow
from databricks.sdk import WorkspaceClient

from framework import llm, mcp, retrieval
from framework.config import BackendConfig, workspace_client
from framework.tracing import AgentContext, continue_trace, outbound_headers, set_agent_tags, set_turn_io


@dataclass
class DatabricksBackend:
    """One handle on the governed backend for an external runtime."""

    agent: AgentContext
    config: BackendConfig = field(default_factory=BackendConfig.from_env)
    client: WorkspaceClient = field(default_factory=workspace_client)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> llm.ChatResponse:
        return llm.chat(messages, model=self.config.model_service, client=self.client, **kwargs)

    def mcp_services(self, parent: str = "schemas/system.ai") -> list[mcp.MCPServer]:
        return mcp.list_mcp_services(parent, client=self.client)

    def list_tools(self, server: mcp.MCPServer) -> list[Any]:
        return mcp.client_for(server, self.client).list_tools()

    def call_tool(self, server: mcp.MCPServer, tool: str, arguments: dict[str, Any] | None = None) -> Any:
        return mcp.call_tool(server, tool, arguments, client=self.client)

    def search(self, index: str, query: str, columns: list[str], top_k: int = 5) -> retrieval.RetrievalResult:
        return retrieval.search(index, query, columns, top_k=top_k, client=self.client)

    def memory(self, actor: str):
        """Long-term memory for one actor (sync store, opened on first use)."""
        from framework.memory import LongTermMemory, long_term_store

        if not hasattr(self, "_store"):
            self._store = long_term_store(self.config, self.client)
        return LongTermMemory(self._store, actor)

    @contextmanager
    def turn(self, request: Any, inbound_headers: dict[str, str] | None = None) -> Iterator[Any]:
        """Trace one turn. Pass the caller's headers to join its distributed trace.

        Yields the root span; call `span.set_outputs(answer)` (or `set_turn_io`) before leaving.
        """
        with continue_trace(inbound_headers), mlflow.start_span(name="external_turn", span_type="AGENT") as span:
            set_agent_tags(self.agent)
            set_turn_io(inputs=request)
            yield span

    def headers(self) -> dict[str, str]:
        """Headers for a downstream call that should join the current trace."""
        return outbound_headers(self.agent)
