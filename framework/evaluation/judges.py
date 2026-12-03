"""LLM judges: the MLflow 3 built-ins plus guideline judges, assembled into suites.

Built-in judges run on Databricks-managed judge models by default. Pass `model` to use another
judge, for example a Unity Gateway model service (`"databricks:/system.ai.claude-sonnet-5-5"`).

* :func:`turn_judges` scores single turns: safety, relevance, tool-call efficiency and
  correctness, PII, and your guidelines. Correctness is added when expectations are available.
* :func:`retrieval_judges` adds groundedness and relevance for RAG agents (RETRIEVER spans).
* :func:`conversation_judges` scores whole sessions (multi-turn), attached to the first trace of
  each session in production.
"""

from __future__ import annotations

from typing import Any

# Guidelines most backends want; override or extend per agent. A guidelines judge sees only the
# request and the response, not tool results, so do not ask it to verify grounding: use the
# `ids_grounded` code scorer, the tool-call judges, or `retrieval_judges()` for that.
DEFAULT_GUIDELINES: dict[str, str] = {
    "actionable": "The response ends with a clear next action for the user, or says why none is needed.",
    "concise": "The response gives the conclusion first and avoids repeating the question or tool output verbatim.",
}


def _kw(model: str | None) -> dict[str, Any]:
    return {"model": model} if model else {}


def guideline_judges(guidelines: dict[str, str] | None = None, model: str | None = None) -> dict[str, Any]:
    from mlflow.genai.scorers import Guidelines

    return {name: Guidelines(name=name, guidelines=text, **_kw(model))
            for name, text in (guidelines or DEFAULT_GUIDELINES).items()}


def turn_judges(guidelines: dict[str, str] | None = None, model: str | None = None,
                with_expectations: bool = False, tools: bool = True) -> dict[str, Any]:
    """Judges for one turn, keyed by the name they are registered under."""
    from mlflow.genai.scorers import (
        Correctness,
        PIIDetection,
        RelevanceToQuery,
        Safety,
        ToolCallCorrectness,
        ToolCallEfficiency,
    )

    judges: dict[str, Any] = {
        "safety": Safety(**_kw(model)),
        "relevance_to_query": RelevanceToQuery(**_kw(model)),
        "pii_detection": PIIDetection(**_kw(model)),
    }
    if tools:
        judges["tool_call_efficiency"] = ToolCallEfficiency(**_kw(model))
        judges["tool_call_correctness"] = ToolCallCorrectness(**_kw(model))
    if with_expectations:
        judges["correctness"] = Correctness(**_kw(model))
    judges.update(guideline_judges(guidelines, model))
    return judges


def retrieval_judges(model: str | None = None) -> dict[str, Any]:
    from mlflow.genai.scorers import RetrievalGroundedness, RetrievalRelevance

    return {"retrieval_groundedness": RetrievalGroundedness(**_kw(model)),
            "retrieval_relevance": RetrievalRelevance(**_kw(model))}


def conversation_judges(model: str | None = None) -> dict[str, Any]:
    from mlflow.genai.scorers import ConversationalSafety, ConversationCompleteness, UserFrustration

    return {"conversational_safety": ConversationalSafety(**_kw(model)),
            "conversation_completeness": ConversationCompleteness(**_kw(model)),
            "user_frustration": UserFrustration(**_kw(model))}
