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

import asyncio
import os

from framework.config import BackendConfig
from framework.memory import LongTermMemory, actor_key, async_long_term_store, memory_tools
from framework.tracing import TurnOutput  # noqa: F401 - re-exported for agent.py

CONFIG = BackendConfig.from_env()
MODEL = CONFIG.model_service
APP_SALT = os.getenv("DATABRICKS_APP_NAME", "agent")
# The async store's connection pool belongs to the event loop that opened it, so keep one per loop
# (the server has one loop; evaluation runs one per case).
_stores: dict[int, object] = {}
_locks: dict[int, asyncio.Lock] = {}


async def _store():
    loop = id(asyncio.get_running_loop())
    if loop not in _stores:
        async with _locks.setdefault(loop, asyncio.Lock()):
            if loop not in _stores:
                _stores[loop] = await async_long_term_store(CONFIG)
    return _stores[loop]


async def memory_tools_for(actor: str) -> list:
    """remember / recall / forget for one actor, or [] when LAKEBASE_PROJECT is not set.

    `actor` must come from the authenticated identity the runtime resolved, not from the request
    body. It is hashed with a per-app salt before it is stored, so the table holds no emails.
    """
    if not CONFIG.lakebase_project:
        return []
    return memory_tools(LongTermMemory(await _store(), actor_key(actor, salt=APP_SALT)))


def gateway_mcp_servers() -> list:
    """`DatabricksMCPServer`s for the Unity Gateway MCP services in AGENT_MCP_SERVICES."""
    from databricks_langchain import DatabricksMCPServer

    from framework.config import workspace_client
    from framework.mcp import gateway_service

    names = [s.strip() for s in os.getenv("AGENT_MCP_SERVICES", "").split(",") if s.strip()]
    servers = [gateway_service(n) for n in names]
    return [DatabricksMCPServer(name=s.name, url=s.url, workspace_client=workspace_client()) for s in servers]
