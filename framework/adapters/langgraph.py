"""LangGraph / LangChain v1 agents on the Databricks backend.

:func:`build_agent` assembles a production-shaped agent from the backend pieces:

* the LLM is a Unity Gateway model service (`framework.llm.chat_model`),
* tools are any mix of LangChain tools, framework skills, MCP tools (`framework.mcp.langchain_tools`)
  and the long-term memory tools (`framework.memory.memory_tools`),
* listed tools pause for human approval (`HumanInTheLoopMiddleware`) and resume from the Lakebase
  checkpoint, on any replica, possibly much later,
* a failing tool call becomes a tool result instead of ending the turn (:class:`ToolErrorTolerance`).

:func:`run_turn` streams one turn, records the final answer (or the pending approval) as the
trace's root output, and returns it. :func:`approval_command` builds the resume payload with one
decision per pending tool call, which is what the middleware requires.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import mlflow

from framework.tracing import TurnOutput, set_turn_io

RETRY_DELAY_S = 2.0


def _tool_error_middleware(no_retry: frozenset[str] = frozenset()):
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage
    from langgraph.errors import GraphBubbleUp

    def error_message(request, error: Exception) -> ToolMessage:
        name = request.tool_call.get("name", "tool")
        return ToolMessage(
            content=(f"{name} failed: {error}. Retry it at most once if it is essential; otherwise continue "
                     "with the information from the other tools and say what is missing."),
            tool_call_id=request.tool_call["id"], name=name, status="error",
        )

    class ToolErrorTolerance(AgentMiddleware):
        """Retry a failed tool call once (async), then hand the error to the model as the result.

        Tools in `no_retry` (by default every tool that needs approval, since those change
        something) are never retried: a failure after a partial write must not run the write twice.
        Approval interrupts are control flow (`GraphBubbleUp`) and always pass through. The failure
        stays visible as an error span in the trace.
        """

        def wrap_tool_call(self, request, handler):
            try:
                return handler(request)
            except GraphBubbleUp:
                raise
            except Exception as error:  # noqa: BLE001
                return error_message(request, error)

        async def awrap_tool_call(self, request, handler):
            attempts = (2,) if request.tool_call.get("name") in no_retry else (1, 2)
            for attempt in attempts:
                try:
                    return await handler(request)
                except GraphBubbleUp:
                    raise
                except Exception as error:  # noqa: BLE001
                    if attempt == 2:
                        return error_message(request, error)
                    await asyncio.sleep(RETRY_DELAY_S)
            raise AssertionError("unreachable")

    return ToolErrorTolerance()


def build_agent(
    tools: Sequence[Any],
    system_prompt: str,
    *,
    model: Any = None,
    checkpointer: Any = None,
    require_approval: dict[str, Any] | None = None,
    middleware: Sequence[Any] = (),
    tolerate_tool_errors: bool = True,
    no_retry: Sequence[str] | None = None,
):
    """A LangChain v1 agent graph wired to the backend.

    `model` is a model-service name or a chat model (default: the configured model service).
    `require_approval` maps tool names to `True` (any decision) or a HITL config dict.
    `no_retry` lists tools whose failures are not retried; it defaults to the approval-gated tools,
    which are the ones with side effects.
    """
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware

    from framework.llm import chat_model

    llm = chat_model(model) if model is None or isinstance(model, str) else model
    stack = list(middleware)
    if require_approval:
        stack.append(HumanInTheLoopMiddleware(interrupt_on=require_approval))
    if tolerate_tool_errors:
        skip = frozenset(no_retry if no_retry is not None else (require_approval or {}))
        stack.append(_tool_error_middleware(skip))
    return create_agent(model=llm, tools=list(tools), system_prompt=system_prompt, middleware=stack,
                        checkpointer=checkpointer)


@dataclass
class TurnResult:
    answer: str | None
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    trace_id: str | None = None

    @property
    def interrupted(self) -> bool:
        return bool(self.pending_approvals)


def run_sync(coro: Any) -> Any:
    """Run a coroutine from sync code, also where an event loop already runs.

    `asyncio.run` fails inside notebooks and serverless job tasks (their kernel owns a running
    loop), which is exactly where evaluation `predict_fn`s run. There the coroutine runs on its own
    loop in a worker thread instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def thread_config(thread_id: str, actor: str | None = None) -> dict[str, Any]:
    configurable = {"thread_id": thread_id}
    if actor:
        configurable["user_id"] = actor
    return {"configurable": configurable}


def _pending(update: Any) -> list[dict[str, Any]]:
    pending = []
    for item in update.get("__interrupt__", []) if isinstance(update, dict) else []:
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            pending += value.get("action_requests", [])
    return pending


def _tool_names(update: Any) -> list[str]:
    names = []
    for payload in update.values() if isinstance(update, dict) else []:
        for message in payload.get("messages", []) if isinstance(payload, dict) else []:
            if getattr(message, "type", "") == "tool":
                names.append(message.name)
    return names


async def run_turn(agent: Any, user_input: str | Any, thread_id: str, *, actor: str | None = None) -> TurnResult:
    """Run one turn (or a resume `Command`) and return the answer or the pending approvals.

    The whole turn is one MLflow trace whose root span has the request as input and the final
    answer (or "Waiting for human approval: ...") as output.
    """
    payload = {"messages": [{"role": "user", "content": user_input}]} if isinstance(user_input, str) else user_input
    with mlflow.start_span(name="agent_turn", span_type="AGENT") as span:
        set_turn_io(inputs={"request": user_input if isinstance(user_input, str) else "resume",
                            "thread_id": thread_id})
        final, pending, tools = TurnOutput(), [], []
        async for update in agent.astream(payload, thread_config(thread_id, actor), stream_mode="updates"):
            final.observe(update)
            pending += _pending(update)
            tools += _tool_names(update)
        set_turn_io(outputs=final.value)
        return TurnResult(answer=final.value, pending_approvals=pending, tools_called=tools,
                          trace_id=span.trace_id)


async def pending_approvals(agent: Any, thread_id: str, *, actor: str | None = None) -> list[dict[str, Any]]:
    """Tool calls the thread is paused on, read from its checkpoint (empty when not paused).

    Check this before sending a new message (a new message on a paused thread leaves tool calls
    without results) and before resuming (resume only what is actually pending).
    """
    snapshot = await agent.aget_state(thread_config(thread_id, actor))
    pending: list[dict[str, Any]] = []
    for item in getattr(snapshot, "interrupts", ()) or ():
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            pending += value.get("action_requests", [])
    return pending


def approval_command(pending: list[dict[str, Any]] | int, decision: str = "approve", message: str | None = None):
    """Resume payload with one decision per pending tool call (`approve`, `reject` or `edit`)."""
    from langgraph.types import Command

    count = pending if isinstance(pending, int) else len(pending)
    item: dict[str, Any] = {"type": decision}
    if message and decision == "reject":
        item["message"] = message
    return Command(resume={"decisions": [dict(item) for _ in range(max(count, 1))]})


def genie_tool(space_id: str, name: str = "ask_genie", description: str | None = None,
               client: Any = None):
    """A tool that asks one Genie space a question in plain language (on behalf of the caller)."""
    from databricks_langchain import GenieAgent
    from langchain_core.tools import StructuredTool

    from framework.config import workspace_client

    genie = GenieAgent(genie_space_id=space_id, client=client or workspace_client())

    def ask(question: str) -> str:
        result = genie.invoke({"messages": [{"role": "user", "content": question}]})
        messages = result.get("messages", []) if isinstance(result, dict) else []
        return "\n\n".join(getattr(m, "content", str(m)) for m in messages) or str(result)

    return StructuredTool.from_function(
        func=ask, name=name,
        description=description or "Ask the Genie space an analytics question in plain language; returns the answer and the SQL it ran.",
    )
