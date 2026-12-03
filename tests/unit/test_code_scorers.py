import json

from framework.evaluation.code_scorers import (
    answer_not_empty,
    ids_grounded,
    routing_accuracy,
    tool_call_count,
    tool_calls_succeeded,
    within_latency_slo,
)
from tests.unit.fakes import FakeSpan, FakeTrace


def test_tool_calls_succeeded_detects_error_span_and_error_status():
    ok = FakeTrace([FakeSpan("lookup", "TOOL", {"status": "success"})])
    assert tool_calls_succeeded(trace=ok).value == "yes"
    bad = FakeTrace([FakeSpan("lookup", "TOOL", json.dumps({"status": "error"})), FakeSpan("x", "TOOL", error=True)])
    fb = tool_calls_succeeded(trace=bad)
    assert fb.value == "no" and "lookup" in fb.rationale and "x" in fb.rationale


def test_tool_call_count_excludes_memory_tools():
    trace = FakeTrace([FakeSpan("recall", "TOOL"), FakeSpan("lookup", "TOOL"), FakeSpan("remember", "TOOL")])
    assert tool_call_count(trace=trace).value == 1


def test_latency_slo():
    assert within_latency_slo(trace=FakeTrace([], duration_ms=59_000)).value == "yes"
    assert within_latency_slo(trace=FakeTrace([], duration_ms=61_000)).value == "no"


def test_answer_not_empty_reads_json_encoded_outputs_and_falls_back_to_model_span():
    assert answer_not_empty(trace=FakeTrace([]), outputs=json.dumps("All good")).value == "yes"
    model = FakeSpan("llm", "CHAT_MODEL", {"choices": [{"message": {"content": "From the model"}}]})
    assert answer_not_empty(trace=FakeTrace([model]), outputs=None).value == "yes"
    assert answer_not_empty(trace=FakeTrace([]), outputs="").value == "no"


def test_ids_grounded_flags_invented_ids():
    tool = FakeSpan("lookup", "TOOL", {"order_id": "ORD-1001"})
    trace = FakeTrace([tool], request={"question": "Where is ORD-1001?"})
    assert ids_grounded(trace=trace, outputs="ORD-1001 is late.").value == "yes"
    fb = ids_grounded(trace=trace, outputs="ORD-1001 is late, see also TCK-777.")
    assert fb.value == "no" and "TCK-777" in fb.rationale


def test_routing_accuracy_reads_tag():
    trace = FakeTrace([], tags={"routing.chosen_skill": "search"})
    assert routing_accuracy(trace=trace, expectations={"expected_skill": "search"}).value == "yes"
    assert routing_accuracy(trace=trace, expectations={"expected_skill": "memory"}).value == "no"
    assert routing_accuracy(trace=trace, expectations={}).value == "yes"
