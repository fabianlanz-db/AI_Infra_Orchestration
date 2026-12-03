import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from framework.adapters.langgraph import _pending, _tool_error_middleware, approval_command, run_turn
from framework.tracing import TurnOutput, strip_serialized_blocks


def test_approval_command_has_one_decision_per_pending_call():
    cmd = approval_command([{"name": "a"}, {"name": "b"}])
    assert cmd.resume == {"decisions": [{"type": "approve"}, {"type": "approve"}]}
    rejected = approval_command(1, "reject", "not now")
    assert rejected.resume == {"decisions": [{"type": "reject", "message": "not now"}]}


def test_pending_reads_action_requests():
    update = {"__interrupt__": [SimpleNamespace(value={"action_requests": [{"name": "open_ticket", "args": {}}]})]}
    assert _pending(update) == [{"name": "open_ticket", "args": {}}]
    assert _pending({"model": {}}) == []


def test_turn_output_tracks_answer_and_interrupt():
    out = TurnOutput()
    out.observe({"model": {"messages": [AIMessage(content="Here you go")]}})
    assert out.value == "Here you go"
    out.observe({"__interrupt__": [SimpleNamespace(value={"action_requests": [{"name": "t", "args": {"x": 1}}]})]})
    assert out.value == "Waiting for human approval: t({'x': 1})"


def test_strip_serialized_reasoning_blocks():
    text = '[{"type": "reasoning", "summary": []}][{"type": "text", "text": "Hi"}] there'
    assert strip_serialized_blocks(text) == "Hi there"


class _FakeAgent:
    def __init__(self, updates):
        self.updates = updates

    async def astream(self, payload, config, stream_mode):
        assert stream_mode == "updates" and config["configurable"]["thread_id"] == "t1"
        for u in self.updates:
            yield u


def test_run_turn_collects_tools_answer_and_pending():
    updates = [
        {"tools": {"messages": [ToolMessage(content="{}", tool_call_id="1", name="lookup_order")]}},
        {"model": {"messages": [AIMessage(content="ORD-1 is late")]}},
        {"__interrupt__": [SimpleNamespace(value={"action_requests": [{"name": "open_ticket", "args": {}}]})]},
    ]
    result = asyncio.run(run_turn(_FakeAgent(updates), "hi", "t1"))
    assert result.tools_called == ["lookup_order"]
    assert result.interrupted and result.pending_approvals[0]["name"] == "open_ticket"
    assert result.answer.startswith("Waiting for human approval")


def _request(name):
    return SimpleNamespace(tool_call={"name": name, "id": "call-1"})


def test_tool_errors_become_results_and_side_effecting_tools_are_not_retried(monkeypatch):
    import framework.adapters.langgraph as lg

    monkeypatch.setattr(lg, "RETRY_DELAY_S", 0)
    middleware = _tool_error_middleware(frozenset({"create_ticket"}))
    calls = {"n": 0}

    async def failing(_request):
        calls["n"] += 1
        raise RuntimeError("boom")

    msg = asyncio.run(middleware.awrap_tool_call(_request("create_ticket"), failing))
    assert calls["n"] == 1 and msg.status == "error" and "boom" in msg.content

    calls["n"] = 0
    asyncio.run(middleware.awrap_tool_call(_request("lookup_order"), failing))
    assert calls["n"] == 2  # read-only tools get one retry


def test_pending_approvals_reads_checkpoint_interrupts():
    from framework.adapters.langgraph import pending_approvals

    class _Agent:
        async def aget_state(self, config):
            assert config["configurable"] == {"thread_id": "t", "user_id": "a"}
            return SimpleNamespace(interrupts=(SimpleNamespace(value={"action_requests": [{"name": "x"}]}),))

    assert asyncio.run(pending_approvals(_Agent(), "t", actor="a")) == [{"name": "x"}]


def test_judge_keys_match_scorer_names():
    from framework.evaluation import conversation_judges, retrieval_judges, turn_judges

    for judges in (turn_judges(with_expectations=True), conversation_judges(), retrieval_judges()):
        assert all(key == scorer.name for key, scorer in judges.items())


def test_run_sync_works_with_and_without_a_running_loop():
    from framework.adapters.langgraph import run_sync

    async def value():
        return 42

    assert run_sync(value()) == 42

    async def inside_a_loop():
        return run_sync(value())  # like a notebook or serverless job kernel

    assert asyncio.run(inside_a_loop()) == 42
