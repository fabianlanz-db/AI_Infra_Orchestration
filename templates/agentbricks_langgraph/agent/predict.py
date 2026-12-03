"""`predict_fn` for the quality gate: run the Agent Bricks graph in-process for one question.

    python scripts/run_gate.py --agent agent.predict:predict --cases eval_cases.json
"""

from __future__ import annotations

import uuid

from agent.agent import configure, run_agent
from framework.adapters.langgraph import run_sync
from framework.tracing import TurnOutput

_configured = False


def predict(question: str) -> str:
    global _configured
    if not _configured:
        configure()
        _configured = True

    async def go() -> str:
        final = TurnOutput()
        payload = {"messages": [{"role": "user", "content": question}]}
        async for event in run_agent(payload, session_id=f"eval-{uuid.uuid4()}", actor="eval"):
            if isinstance(event, tuple) and event[0] == "updates":
                final.observe(event[1])
        return final.value or ""

    return run_sync(go())
