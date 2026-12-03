"""DSPy programs on the Databricks backend.

DSPy talks to any OpenAI-compatible endpoint, so a Unity Gateway model service plugs in as a
`dspy.LM`. Skills and long-term memory become `dspy.Tool`s for `dspy.ReAct`.

    import dspy
    from framework.adapters.dspy import gateway_lm, skill_tools

    dspy.configure(lm=gateway_lm())
    agent = dspy.ReAct("question -> answer", tools=skill_tools(registry))

Tokens from the SDK are short-lived OAuth tokens; call :func:`gateway_lm` again (it is cheap)
in processes that live longer than about 45 minutes, or per request.
"""

from __future__ import annotations

from typing import Any

from framework.config import BackendConfig
from framework.llm import bearer_token, gateway_base_url
from framework.skills import SkillInput, SkillRegistry


def _dspy():
    try:
        import dspy
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError("Install the DSPy extra: pip install 'ai-orchestration-framework[dspy]'") from exc
    return dspy


def gateway_lm(model: str | None = None, **kwargs: Any):
    """A `dspy.LM` for a Unity Gateway model service."""
    dspy = _dspy()
    name = model or BackendConfig.from_env().model_service
    return dspy.LM(f"openai/{name}", api_base=gateway_base_url(), api_key=bearer_token(), **kwargs)


def skill_tools(registry: SkillRegistry) -> list[Any]:
    """Every registered skill as a `dspy.Tool` taking a `query` string."""
    dspy = _dspy()
    tools = []
    for definition in registry.list_skills():
        skill = registry.get(definition.name)
        if skill is None:
            continue

        def run(query: str, _skill=skill) -> str:
            out = _skill.execute(SkillInput(query=query)).output
            return str(out.get("text", out)) if isinstance(out, dict) else str(out)

        tools.append(dspy.Tool(run, name=definition.name.replace("-", "_"), desc=definition.description))
    return tools


def memory_tools(memory: Any) -> list[Any]:
    """`remember`, `recall` and `forget` for one actor as `dspy.Tool`s (sync store)."""
    from framework.memory import (
        FORGET_DOC,
        RECALL_DOC,
        REMEMBER_DOC,
        _forgot_message,
        _recall_message,
        _saved_message,
    )

    dspy = _dspy()

    def remember(fact: str, category: str = "note") -> str:
        return _saved_message(fact, category, memory.save(fact, category))

    def recall(query: str) -> str:
        return _recall_message(memory.list(query=query, limit=5))

    def forget(description: str) -> str:
        return _forgot_message(memory.forget(description))

    return [dspy.Tool(remember, name="remember", desc=REMEMBER_DOC),
            dspy.Tool(recall, name="recall", desc=RECALL_DOC),
            dspy.Tool(forget, name="forget", desc=FORGET_DOC)]
