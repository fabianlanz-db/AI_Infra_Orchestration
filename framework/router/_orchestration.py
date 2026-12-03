"""Routing orchestration: ``run_routed_turn``.

Internal module. Consumers should import from ``framework.router``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlflow

from framework.router._core import RouterClient, RoutingContext, RoutingDecision
from framework.skills import SkillInput, SkillRegistry, SkillResult
from framework.tracing import AgentContext, outbound_headers, set_agent_tags, set_skill_tags, set_turn_io


@dataclass
class RoutedTurnResult:
    """Full result from a routed turn (route + execute)."""

    routing: RoutingDecision
    result: SkillResult
    trace_headers: dict[str, str] = field(default_factory=dict)


def _answer(result: SkillResult) -> Any:
    out = result.output
    return out.get("text", out) if isinstance(out, dict) else out


@mlflow.trace(name="routed_turn", span_type="CHAIN")
def run_routed_turn(
    query: str,
    session_id: str,
    router: RouterClient,
    registry: SkillRegistry,
    agent_context: AgentContext | None = None,
    trace_id: str | None = None,
) -> RoutedTurnResult:
    """Route the query to a skill, run it, and record the turn on the trace.

    The trace gets `agent.*`, `routing.*` and `skill.*` tags and the skill's answer as its root
    output, so judges and dashboards see the routed turn as one unit. `trace_headers` carries
    W3C trace context for any downstream call the caller makes.
    """
    if agent_context is not None:
        set_agent_tags(agent_context)
    context = RoutingContext(session_id=session_id, available_skills=registry.list_skills())
    decision = router.route(query, context)
    skill = registry.get(decision.skill_name)
    if skill is None:
        result = SkillResult(output={"error": f"No skill matched (router chose {decision.skill_name!r})"},
                             latency_ms=0, skill_name=decision.skill_name)
    else:
        result = skill.execute(SkillInput(query=query, parameters=decision.parameters,
                                          session_id=session_id, trace_id=trace_id))
        set_skill_tags(result, skill.definition)
    set_turn_io(outputs={"skill": decision.skill_name, "answer": _answer(result)})
    return RoutedTurnResult(routing=decision, result=result, trace_headers=outbound_headers(agent_context))
