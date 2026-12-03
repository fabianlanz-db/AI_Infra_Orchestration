"""Backend wiring for an Agent Bricks (LangGraph) agent, from the ai-orchestration-framework.

Drop this file into the `agent/` package that `agentbricks init` generated, then make the three
small edits to `agent/agent.py` described in the template README. It adds:

* the Unity Gateway model service as the agent's LLM (`MODEL`),
* long-term memory in your own Lakebase project with dedupe and forget (`memory_tools_for`),
  as an alternative to `agentbricks memory bind` when you want the rows in your project,
* the Unity Gateway MCP services listed in `AGENT_MCP_SERVICES` (`gateway_mcp_servers`),
* the final answer as the trace's root output (`TurnOutput`), so judges and monitors score it.

Sessions (checkpoints), tracing destination and UC function / Genie tools stay managed by Agent
Bricks through `agent.toml`.
"""

from __future__ import annotations

import os

from framework.config import BackendConfig
from framework.memory import LongTermMemory, async_long_term_store, memory_tools
from framework.tracing import TurnOutput  # noqa: F401 - re-exported for agent.py

CONFIG = BackendConfig.from_env()
MODEL = CONFIG.model_service
_store = None


async def memory_tools_for(actor: str) -> list:
    """remember / recall / forget bound to one actor, or [] when LAKEBASE_PROJECT is not set."""
    global _store
    if not CONFIG.lakebase_project:
        return []
    if _store is None:
        _store = await async_long_term_store(CONFIG)
    return memory_tools(LongTermMemory(_store, actor))


def gateway_mcp_servers() -> list:
    """`DatabricksMCPServer`s for the Unity Gateway MCP services in AGENT_MCP_SERVICES."""
    from databricks_langchain import DatabricksMCPServer

    from framework.config import workspace_client
    from framework.mcp import gateway_service

    names = [s.strip() for s in os.getenv("AGENT_MCP_SERVICES", "").split(",") if s.strip()]
    servers = [gateway_service(n) for n in names]
    return [DatabricksMCPServer(name=s.name, url=s.url, workspace_client=workspace_client()) for s in servers]
