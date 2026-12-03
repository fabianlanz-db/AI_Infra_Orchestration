"""Showcase: a LangGraph agent on the governed backend, served as a Databricks App.

What it demonstrates, end to end:
* the LLM is the bundle's Unity Gateway model service (fallback, rate limits, inference table),
* tools: Unity Gateway MCP services, an optional AI Search index, long-term memory, and a
  `create_ticket` tool that waits for human approval,
* conversation state is checkpointed in Lakebase, so an approval can resume on any replica,
* long-term memory per signed-in user, stored under a hashed identity, visible in the UI,
* every turn is one MLflow trace in Unity Catalog, scored by the registered monitors.

Run locally: `make app-local` (uses your Databricks CLI profile).
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections import defaultdict
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from langchain_core.tools import InjectedToolCallId, tool
from pydantic import BaseModel

from framework import mcp, memory
from framework.adapters.langgraph import approval_command, build_agent, pending_approvals, run_turn
from framework.config import BackendConfig, workspace_client, workspace_host
from framework.tracing import configure_tracing

APP_NAME = os.getenv("DATABRICKS_APP_NAME", "ai-infra-agent-showcase")
SYSTEM_PROMPT = """You are an operations assistant for the people who use this app.

1. At the start of a conversation, call recall to load what you know about the user.
2. Ground every claim in tool results; never invent IDs, numbers or documents.
3. When the user states a preference or responsibility, save it with remember. When they say a
   saved fact is wrong, delete it with forget and save the correction.
4. Use the knowledge search and MCP tools when they help. Use create_ticket only when the user
   asks for follow-up work; a human approves each ticket before it is created.
Answer concisely: the conclusion first, then evidence as bullets, then the next action."""

state: dict = {}
# One turn at a time per thread in this process, so a double click cannot resume the same pause
# twice. Across replicas, the ticket insert is idempotent on the tool call ID.
_thread_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def _tickets_tool():
    @tool
    def create_ticket(title: str, details: str, priority: str = "P3",
                      tool_call_id: Annotated[str, InjectedToolCallId] = "") -> str:
        """Create a follow-up ticket (priority P1, P2 or P3). A human approves it first."""
        with state["pool"].connection() as conn:
            # Idempotent on the tool call: a resumed or replayed call returns the same ticket.
            row = conn.execute(
                "INSERT INTO agent_app.tickets (title, details, priority, tool_call_id) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (tool_call_id) DO UPDATE SET tool_call_id = EXCLUDED.tool_call_id RETURNING id",
                (title, details, priority, tool_call_id or None)).fetchone()
            conn.commit()
        return f"Created ticket TCK-{row['id']} ({priority}): {title}"

    return create_ticket


def _setup_tickets(pool) -> None:
    with pool.connection() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS agent_app")
        conn.execute("""CREATE TABLE IF NOT EXISTS agent_app.tickets (
            id BIGSERIAL PRIMARY KEY, title TEXT NOT NULL, details TEXT, priority TEXT,
            status TEXT NOT NULL DEFAULT 'open', created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            tool_call_id TEXT UNIQUE)""")
        has_column = conn.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_schema = 'agent_app' "
            "AND table_name = 'tickets' AND column_name = 'tool_call_id'").fetchone()
        if not has_column:  # upgrading an older table; needs its owner
            conn.execute("ALTER TABLE agent_app.tickets ADD COLUMN tool_call_id TEXT UNIQUE")
        conn.commit()


async def _mcp_tools() -> list:
    """Tools from each configured MCP service; one unreachable service is skipped, not fatal."""
    tools = []
    for name in [s.strip() for s in os.getenv("AGENT_MCP_SERVICES", "").split(",") if s.strip()]:
        try:
            tools += await mcp.langchain_tools([mcp.gateway_service(name)])
        except Exception as exc:  # noqa: BLE001
            print(f"MCP service {name} unavailable, continuing without it: {exc}")
    return tools


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = BackendConfig.from_env()
    state["cfg"] = cfg
    if cfg.experiment_name:
        state["experiment"] = configure_tracing(cfg.experiment_name, uc_catalog=cfg.catalog,
                                                uc_schema=cfg.schema, warehouse_id=cfg.warehouse_id)
    async with AsyncExitStack() as stack:
        state["store"] = await memory.async_long_term_store(cfg)
        stack.push_async_exit(state["store"].__aexit__)
        state["checkpointer"] = await memory.async_checkpointer(cfg)
        stack.push_async_exit(state["checkpointer"].__aexit__)
        state["pool"] = memory.lakebase_pool(cfg)
        stack.callback(state["pool"].close)
        _setup_tickets(state["pool"])
        state["mcp_tools"] = await _mcp_tools()
        state["static_tools"] = [_tickets_tool()]
        if index := os.getenv("KB_INDEX"):
            from framework.retrieval import retriever_tool

            state["static_tools"].append(
                retriever_tool(index, columns=[c for c in os.getenv("KB_COLUMNS", "").split(",") if c] or None))
        yield


app = FastAPI(title="AI Infra Orchestration showcase", lifespan=lifespan)


def _actor(request: Request) -> str:
    """The signed-in user, from the identity headers Databricks Apps set (never the request body).

    Deployed apps fail closed without them. Locally (no DATABRICKS_APP_PORT) the developer's
    identity is used, or LOCAL_USER.
    """
    identity = request.headers.get("x-forwarded-email") or request.headers.get("x-forwarded-user")
    if not identity and not os.getenv("DATABRICKS_APP_PORT"):
        identity = os.getenv("LOCAL_USER") or state.setdefault(
            "local_user", workspace_client().current_user.me().user_name)
    if not identity:
        raise HTTPException(401, "No user identity on the request")
    return memory.actor_key(identity, salt=APP_NAME)


def _own_thread(thread_id: str, actor: str) -> str:
    """Threads are named after their owner; refuse to touch anyone else's."""
    if not thread_id.startswith(f"{actor[:16]}-"):
        raise HTTPException(403, "This conversation belongs to another user")
    return thread_id


def _agent(actor: str):
    tools = [*state["static_tools"], *state["mcp_tools"],
             *memory.memory_tools(memory.LongTermMemory(state["store"], actor))]
    return build_agent(tools, SYSTEM_PROMPT, model=state["cfg"].model_service,
                       checkpointer=state["checkpointer"], require_approval={"create_ticket": True})


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str
    decision: str = "approve"
    message: str | None = None


def _payload(result, thread_id: str) -> dict:
    return {"thread_id": thread_id, "answer": result.answer, "pending": result.pending_approvals,
            "tools": result.tools_called, "trace_id": result.trace_id}


@app.post("/api/v1/chat")
async def chat(body: ChatRequest, request: Request) -> dict:
    actor = _actor(request)
    thread_id = _own_thread(body.thread_id, actor) if body.thread_id else f"{actor[:16]}-{uuid.uuid4()}"
    agent = _agent(actor)
    async with _thread_locks[thread_id]:
        if await pending_approvals(agent, thread_id, actor=actor):
            raise HTTPException(409, "Approve or reject the pending action before sending a new message")
        return _payload(await run_turn(agent, body.message, thread_id, actor=actor), thread_id)


@app.post("/api/v1/approve")
async def approve(body: ApprovalRequest, request: Request) -> dict:
    if body.decision not in ("approve", "reject"):
        raise HTTPException(400, "decision must be approve or reject")
    actor = _actor(request)
    thread_id = _own_thread(body.thread_id, actor)
    agent = _agent(actor)
    async with _thread_locks[thread_id]:
        pending = await pending_approvals(agent, thread_id, actor=actor)
        if not pending:
            raise HTTPException(409, "Nothing is waiting for approval in this conversation")
        command = approval_command(pending, body.decision, body.message)
        return _payload(await run_turn(agent, command, thread_id, actor=actor), thread_id)


@app.get("/api/v1/memory")
async def list_memory(request: Request, q: str | None = None) -> dict:
    actor = _actor(request)
    rows = await memory.LongTermMemory(state["store"], actor).alist(query=q)
    return {"rows": rows, "inspect_sql": memory.inspect_sql(actor),
            "lakebase_project": state["cfg"].lakebase_project}


@app.delete("/api/v1/memory/{key}")
async def delete_memory(key: str, request: Request) -> dict:
    """Delete one of the caller's facts by key (the UI's Forget button)."""
    await memory.LongTermMemory(state["store"], _actor(request)).adelete(key)
    return {"deleted": key}


@app.get("/api/v1/config")
def config() -> dict:
    cfg, exp = state["cfg"], state.get("experiment")
    return {"model_service": cfg.model_service, "lakebase_project": cfg.lakebase_project,
            "mcp_tools": [t.name for t in state["mcp_tools"]],
            "traces_url": f"{workspace_host()}/ml/experiments/{exp.experiment_id}/traces" if exp else None}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
