"""MLflow 3 tracing for agent runtimes: destination, trace I/O, tags and cross-service context.

* :func:`configure_tracing` sends traces to an experiment whose traces are stored in Unity
  Catalog (OpenTelemetry tables in your schema), so they are governed like any other table and
  can be queried in SQL. It also turns on LangChain/LangGraph autologging when available.
* :func:`set_turn_io` records what the user asked and what the agent finally answered on the
  root span. Judges and the Traces UI read the root span, so a turn that ends inside a graph
  node (or on a human-approval interrupt) must set it explicitly. :class:`TurnOutput` derives it
  from a LangGraph `updates` stream.
* Stable tag namespaces (`agent.*`, `routing.*`, `skill.*`, `mcp.*`) for dashboards; see
  `docs/observability_tags.md`.
* Distributed tracing: :func:`outbound_headers` / :func:`continue_trace` carry W3C trace context
  across HTTP calls, so an external runtime and the Databricks side appear as one trace.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mlflow

if TYPE_CHECKING:
    from framework.router import RoutingDecision
    from framework.skills import SkillDefinition, SkillResult

logger = logging.getLogger(__name__)


# --- Destination -------------------------------------------------------------------------------


def configure_tracing(
    experiment_name: str,
    *,
    uc_catalog: str | None = None,
    uc_schema: str | None = None,
    warehouse_id: str | None = None,
    autolog_langchain: bool = True,
) -> Any:
    """Point tracing at `experiment_name`, with traces stored in `uc_catalog.uc_schema` when given.

    Binding an experiment to a UC location is permanent; an experiment already bound elsewhere
    keeps its location. The SQL warehouse is used to search UC-stored traces (UI, judges,
    monitoring). Returns the experiment.
    """
    mlflow.set_tracking_uri("databricks")
    if warehouse_id:
        os.environ.setdefault("MLFLOW_TRACING_SQL_WAREHOUSE_ID", warehouse_id)
    if uc_catalog and uc_schema:
        from mlflow.entities.trace_location import UnityCatalog

        existing = mlflow.get_experiment_by_name(experiment_name)
        if existing is None or not getattr(existing, "trace_location", None):
            experiment = mlflow.set_experiment(
                experiment_name=experiment_name,
                trace_location=UnityCatalog(catalog_name=uc_catalog, schema_name=uc_schema),
            )
        else:
            experiment = mlflow.set_experiment(experiment_id=existing.experiment_id)
    else:
        experiment = mlflow.set_experiment(experiment_name)
    if autolog_langchain:
        try:
            mlflow.langchain.autolog()
        except Exception as exc:  # noqa: BLE001 - LangChain is optional
            logger.debug("LangChain autolog not enabled: %s", exc)
    return experiment


# --- Turn inputs and outputs -------------------------------------------------------------------


def answer_text(message: Any) -> str:
    """User-visible text of a LangChain message (drops reasoning and tool-call blocks)."""
    blocks = getattr(message, "content_blocks", None)
    if blocks is None:
        content = getattr(message, "content", message)
        return strip_serialized_blocks(content if isinstance(content, str) else "")
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    return strip_serialized_blocks(text)


def strip_serialized_blocks(text: str) -> str:
    """Drop reasoning blocks that arrive serialized as JSON lists in front of the answer text."""
    if not text.startswith("[{"):
        return text
    decoder, pos, kept = json.JSONDecoder(), 0, []
    while pos < len(text):
        try:
            part, pos = decoder.raw_decode(text, pos)
        except ValueError:
            kept.append(text[pos:])
            break
        for block in part if isinstance(part, list) else [part]:
            if isinstance(block, dict) and block.get("type") == "text":
                kept.append(block.get("text", ""))
    return "".join(kept).strip()


class TurnOutput:
    """What a LangGraph turn ended with, observed from `stream_mode="updates"` events.

    `value` is the last non-empty model answer, or a description of the tool calls waiting for
    human approval when the turn pauses on an interrupt.
    """

    def __init__(self) -> None:
        self.value: str | None = None

    def observe(self, update: Any) -> None:
        if not isinstance(update, dict):
            return
        for node, payload in update.items():
            if node == "__interrupt__":
                self.value = _describe_interrupt(payload)
                continue
            messages = payload.get("messages", []) if isinstance(payload, dict) else []
            for message in messages if isinstance(messages, list) else [messages]:
                if getattr(message, "type", None) == "ai" and (text := answer_text(message)):
                    self.value = text


def _describe_interrupt(payload: Any) -> str:
    calls = []
    for item in payload if isinstance(payload, (list, tuple)) else [payload]:
        value = getattr(item, "value", item)
        requests = value.get("action_requests", []) if isinstance(value, dict) else []
        calls += [f"{r.get('name')}({r.get('args')})" for r in requests if isinstance(r, dict)]
    return "Waiting for human approval: " + ("; ".join(calls) or "pending tool call")


def set_turn_io(inputs: Any = None, outputs: Any = None) -> None:
    """Record request and final answer on the active root span (best effort)."""
    span = mlflow.get_current_active_span()
    if span is None:
        return
    if inputs is not None:
        span.set_inputs(inputs)
    if outputs is not None:
        span.set_outputs(outputs)


# --- Tag schema --------------------------------------------------------------------------------


@dataclass
class AgentContext:
    """Identity of the runtime invoking the backend."""

    id: str
    origin: str  # "internal" | "external"
    framework: str  # "langgraph" | "dspy" | "agentbricks" | "openai" | "custom" | ...
    version: str = "0.0.0"
    principal: str | None = None  # user or service principal


_AGENT_HEADER_KEYS = {
    "id": "x-agent-id",
    "origin": "x-agent-origin",
    "framework": "x-agent-framework",
    "version": "x-agent-version",
    "principal": "x-agent-principal",
}


def _apply_tags(tags: dict[str, Any]) -> None:
    """Tag the active trace. Instrumentation is best effort and never breaks business logic."""
    cleaned = {k: str(v) for k, v in tags.items() if v is not None and v != ""}
    if not cleaned or mlflow.get_current_active_span() is None:
        return
    try:
        mlflow.update_current_trace(tags=cleaned)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to apply trace tags: %s", exc)


def set_agent_tags(ctx: AgentContext) -> None:
    _apply_tags({
        "agent.id": ctx.id,
        "agent.origin": ctx.origin,
        "agent.framework": ctx.framework,
        "agent.version": ctx.version,
        "agent.principal": ctx.principal,
    })


def set_routing_tags(decision: RoutingDecision, tier_name: str, *, rationale_max_chars: int = 200) -> None:
    _apply_tags({
        "routing.tier": tier_name,
        "routing.chosen_skill": decision.skill_name,
        "routing.confidence": round(decision.confidence, 4),
        "routing.latency_ms": decision.latency_ms,
        "routing.alternatives": ",".join(decision.alternatives),
        "routing.rationale": (decision.rationale or "")[:rationale_max_chars],
    })


def set_skill_tags(result: SkillResult, definition: SkillDefinition) -> None:
    _apply_tags({
        "skill.name": result.skill_name,
        "skill.source": definition.source,
        "skill.version": definition.version,
        "skill.latency_ms": result.latency_ms,
    })


def set_mcp_tags(*, server: str, server_type: str, server_url: str, tool: str, latency_ms: int,
                 auth_mode: str) -> None:
    """`server_type`: gateway | functions | ai_search | external | custom. `auth_mode`: u2m | m2m | pat."""
    _apply_tags({
        "mcp.server": server,
        "mcp.server_type": server_type,
        "mcp.server_url": server_url,
        "mcp.tool": tool,
        "mcp.latency_ms": latency_ms,
        "mcp.auth_mode": auth_mode,
    })


@contextmanager
def with_agent_context(ctx: AgentContext | None) -> Iterator[None]:
    """Tag the active trace with the caller's identity; `None` is a no-op."""
    if ctx is not None:
        set_agent_tags(ctx)
    yield


# --- Cross-service context ---------------------------------------------------------------------


def build_agent_context_headers(ctx: AgentContext) -> dict[str, str]:
    headers = {_AGENT_HEADER_KEYS[k]: getattr(ctx, k) for k in ("id", "origin", "framework", "version")}
    if ctx.principal:
        headers[_AGENT_HEADER_KEYS["principal"]] = ctx.principal
    return headers


def agent_context_from_headers(headers: dict[str, str] | None) -> AgentContext | None:
    """Rebuild an `AgentContext` from inbound headers (case-insensitive); `None` if incomplete."""
    lower = {k.lower(): v for k, v in (headers or {}).items()}
    id_, origin, framework = (lower.get(_AGENT_HEADER_KEYS[k], "") for k in ("id", "origin", "framework"))
    if not (id_ and origin and framework):
        return None
    return AgentContext(id=id_, origin=origin, framework=framework,
                        version=lower.get(_AGENT_HEADER_KEYS["version"]) or "0.0.0",
                        principal=lower.get(_AGENT_HEADER_KEYS["principal"]) or None)


def outbound_headers(ctx: AgentContext | None = None) -> dict[str, str]:
    """Headers for an outbound call: W3C `traceparent` of the active span plus agent identity."""
    headers: dict[str, str] = {}
    try:
        headers.update(mlflow.tracing.get_tracing_context_headers_for_http_request())
    except Exception as exc:  # noqa: BLE001 - no active span
        logger.debug("No tracing context to propagate: %s", exc)
    if ctx is not None:
        headers.update(build_agent_context_headers(ctx))
    return headers


@contextmanager
def continue_trace(headers: dict[str, str] | None) -> Iterator[AgentContext | None]:
    """Server side: continue the caller's trace and expose its `AgentContext`.

    Spans created inside the block become children of the caller's span when a `traceparent`
    header is present.
    """
    headers = headers or {}
    ctx = agent_context_from_headers(headers)
    if any(k.lower() == "traceparent" for k in headers):
        with mlflow.tracing.set_tracing_context_from_http_request_headers(headers):
            yield ctx
    else:
        yield ctx
