"""Live end-to-end check of every backend capability against a deployed bundle.

    DATABRICKS_CONFIG_PROFILE=<profile> python scripts/smoke_test.py --target dev

Prints PASS or FAIL per capability and exits non-zero if any check fails. It writes only test
data (a memory actor `smoke-test` that it deletes again, and a few traces).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import traceback
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _bundle import resolve  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str):
    def wrap(fn):
        def run(*args, **kwargs):
            start = time.time()
            try:
                detail = fn(*args, **kwargs)
                RESULTS.append((name, True, f"{detail} ({time.time() - start:.1f}s)"))
                return detail
            except Exception as exc:  # noqa: BLE001 - report and continue
                RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
                traceback.print_exc(limit=3)
        return run
    return wrap


@check("Unity Gateway model service")
def gateway(model: str) -> str:
    from framework import llm

    reply = llm.chat([{"role": "user", "content": "Reply with exactly: ok"}], model=model, max_tokens=10)
    assert reply.text.strip(), "empty reply"
    return f"{model} answered in {reply.latency_ms} ms"


@check("Unity Gateway MCP services")
def mcp_services(services: list[str]) -> str:
    from framework import mcp

    found = [s.name for s in mcp.list_mcp_services()]
    assert found, "no system.ai MCP services visible"
    target = mcp.gateway_service(services[0]) if services else mcp.system_service("dbsql")
    tools = [t.name for t in mcp.client_for(target).list_tools()]
    assert tools, f"{target.name} listed no tools"
    return f"{len(found)} system.ai services; {target.name}: {', '.join(tools)}"


@check("Lakebase long-term memory")
def long_term_memory() -> str:
    from framework.memory import LongTermMemory, actor_key, long_term_store

    mem = LongTermMemory(long_term_store(), actor_key("smoke-test", salt="smoke"))
    first = mem.save("I am responsible for the nightly backup jobs", "responsibility")
    again = mem.save("I am responsible for the nightly backup jobs", "responsibility")
    assert again["replaced"] and again["key"] == first["key"], "duplicate fact was not updated in place"
    hits = mem.list(query="what am I responsible for")
    assert hits and "backup" in hits[0]["fact"], "semantic recall missed the fact"
    assert mem.forget("nightly backup jobs"), "forget did not delete"
    assert not mem.list(), "memory not empty after forget"
    return f"save, dedupe, recall (score {hits[0]['score']}), forget"


@check("LangGraph agent: tools, approval, Lakebase checkpoint")
def agent_turn(model: str) -> tuple[str, list[str]]:
    from examples.support_agent import make_agent
    from framework.adapters.langgraph import approval_command, run_turn
    from framework.memory import async_checkpointer

    async def go():
        agent = make_agent(model=model, checkpointer=await async_checkpointer())
        thread = f"smoke-{uuid.uuid4()}"
        first = await run_turn(agent, "ORD-1001 is late, please open a ticket so someone follows up.", thread)
        assert "lookup_order" in first.tools_called, f"no lookup: {first.tools_called}"
        assert first.interrupted, "ticket tool did not pause for approval"
        # A fresh agent object resumes from the Lakebase checkpoint, as another replica would.
        resumed = await run_turn(make_agent(model=model, checkpointer=await async_checkpointer()),
                                 approval_command(first.pending_approvals), thread)
        assert "open_ticket" in resumed.tools_called and resumed.answer, "resume did not run the tool"
        return resumed.answer[:80], [first.trace_id, resumed.trace_id]

    answer, trace_ids = asyncio.run(go())
    agent_turn.trace_ids = trace_ids
    return f"approved and resumed: {answer!r}"


@check("MLflow traces in Unity Catalog + code scorers")
def traces(trace_ids: list[str]) -> str:
    import mlflow

    from framework.evaluation.code_scorers import answer_not_empty, tool_calls_succeeded

    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_ids[-1])
    assert trace and trace.data.spans, "trace not persisted"
    assert trace.data.response, "root span has no output"
    ok = tool_calls_succeeded(trace=trace).value
    answered = answer_not_empty(trace=trace, outputs=trace.data.response).value
    assert ok == "yes" and answered == "yes", f"scorers: tool_calls_succeeded={ok}, answer_not_empty={answered}"
    return f"{len(trace.data.spans)} spans, root output set, scorers pass"


@check("Production monitoring")
def monitoring(experiment: str) -> str:
    import mlflow
    from mlflow.genai.scorers import list_scorers

    exp = mlflow.get_experiment_by_name(experiment)
    active = [s.name for s in list_scorers(experiment_id=exp.experiment_id) if (s.sample_rate or 0) > 0]
    assert active, "no active scorers; run `make monitoring`"
    return f"{len(active)} active scorers: {', '.join(sorted(active))}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    deployed = resolve(parser.parse_args().target)
    deployed.export_env()
    from framework.tracing import configure_tracing

    configure_tracing(deployed.experiment_name, uc_catalog=deployed.catalog, uc_schema=deployed.schema,
                      warehouse_id=deployed.warehouse_id)
    gateway(deployed.model_service)
    mcp_services(deployed.mcp_services)
    long_term_memory()
    agent_turn(deployed.model_service)
    if getattr(agent_turn, "trace_ids", None):
        traces(agent_turn.trace_ids)
    monitoring(deployed.experiment_name)
    print()
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return 0 if all(ok for _, ok, _ in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
