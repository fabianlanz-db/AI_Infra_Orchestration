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

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from framework import mcp, memory
from framework.adapters.langgraph import approval_command, build_agent, run_turn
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


def _tickets_tool():
    from langchain_core.tools import tool

    @tool
    def create_ticket(title: str, details: str, priority: str = "P3") -> str:
        """Create a follow-up ticket (priority P1, P2 or P3). A human approves it first."""
        with state["pool"].connection() as conn:
            row = conn.execute(
                "INSERT INTO agent_app.tickets (title, details, priority) VALUES (%s, %s, %s) RETURNING id",
                (title, details, priority)).fetchone()
            conn.commit()
        return f"Created ticket TCK-{row['id']} ({priority}): {title}"

    return create_ticket


def _setup_tickets(pool) -> None:
    with pool.connection() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS agent_app")
        conn.execute("""CREATE TABLE IF NOT EXISTS agent_app.tickets (
            id BIGSERIAL PRIMARY KEY, title TEXT NOT NULL, details TEXT, priority TEXT,
            status TEXT NOT NULL DEFAULT 'open', created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
        conn.commit()


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = BackendConfig.from_env()
    state["cfg"] = cfg
    if cfg.experiment_name:
        state["experiment"] = configure_tracing(cfg.experiment_name, uc_catalog=cfg.catalog,
                                                uc_schema=cfg.schema, warehouse_id=cfg.warehouse_id)
    state["store"] = await memory.async_long_term_store(cfg)
    state["checkpointer"] = await memory.async_checkpointer(cfg)
    state["pool"] = memory.lakebase_pool(cfg)
    _setup_tickets(state["pool"])
    servers = [mcp.gateway_service(s.strip()) for s in os.getenv("AGENT_MCP_SERVICES", "").split(",") if s.strip()]
    state["mcp_tools"] = await mcp.langchain_tools(servers) if servers else []
    state["static_tools"] = [_tickets_tool()]
    if index := os.getenv("KB_INDEX"):
        from framework.retrieval import retriever_tool

        state["static_tools"].append(retriever_tool(index, columns=[c for c in os.getenv("KB_COLUMNS", "").split(",") if c] or None))
    yield
    state["pool"].close()


app = FastAPI(title="AI Infra Orchestration showcase", lifespan=lifespan)


def _actor(request: Request) -> str:
    identity = request.headers.get("x-forwarded-email") or request.headers.get("x-forwarded-user")
    if not identity:
        identity = os.getenv("LOCAL_USER") or workspace_client().current_user.me().user_name
    return memory.actor_key(identity, salt=APP_NAME)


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
    pending: int
    decision: str = "approve"
    message: str | None = None


def _payload(result, thread_id: str) -> dict:
    return {"thread_id": thread_id, "answer": result.answer, "pending": result.pending_approvals,
            "tools": result.tools_called, "trace_id": result.trace_id}


@app.post("/api/v1/chat")
async def chat(body: ChatRequest, request: Request) -> dict:
    actor = _actor(request)
    thread_id = body.thread_id or f"{actor[:12]}-{uuid.uuid4()}"
    return _payload(await run_turn(_agent(actor), body.message, thread_id, actor=actor), thread_id)


@app.post("/api/v1/approve")
async def approve(body: ApprovalRequest, request: Request) -> dict:
    if body.decision not in ("approve", "reject"):
        raise HTTPException(400, "decision must be approve or reject")
    actor = _actor(request)
    command = approval_command(body.pending, body.decision, body.message)
    return _payload(await run_turn(_agent(actor), command, body.thread_id, actor=actor), body.thread_id)


@app.get("/api/v1/memory")
async def list_memory(request: Request, q: str | None = None) -> dict:
    actor = _actor(request)
    rows = await memory.LongTermMemory(state["store"], actor).alist(query=q)
    return {"rows": rows, "inspect_sql": memory.inspect_sql(actor),
            "lakebase_project": state["cfg"].lakebase_project}


@app.delete("/api/v1/memory")
async def forget_memory(request: Request, fact: str) -> dict:
    removed = await memory.LongTermMemory(state["store"], _actor(request)).aforget(fact)
    return {"removed": removed}


@app.get("/api/v1/config")
def config() -> dict:
    cfg, exp = state["cfg"], state.get("experiment")
    return {"model_service": cfg.model_service, "lakebase_project": cfg.lakebase_project,
            "mcp_tools": [t.name for t in state["mcp_tools"]],
            "traces_url": f"{workspace_host()}/ml/experiments/{exp.experiment_id}/traces" if exp else None}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
