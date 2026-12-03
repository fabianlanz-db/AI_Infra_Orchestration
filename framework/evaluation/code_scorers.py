"""Deterministic scorers over MLflow traces: free, instant and reproducible.

They complement LLM judges with checks that need no model call: did a tool fail, how many tools
grounded the answer, was the latency objective met, is there an answer at all, did every ID in
the answer come from a tool. The same functions run in pre-deployment evaluation
(`mlflow.genai.evaluate`) and in production monitoring (`framework.evaluation.monitoring`).

Registered scorers are stored as source code and run on their own, so each function keeps its
imports, helpers and constants inside its body. To adapt one (for example the ID pattern or the
latency objective), copy it into your project and edit the constant. Span outputs can be dicts
(live traces) or JSON strings (traces read back from Unity Catalog); both are handled.
"""

from __future__ import annotations

from mlflow.genai.scorers import scorer


@scorer
def tool_calls_succeeded(trace):
    """'yes' when no tool call failed (error span or a tool result with status 'error')."""
    import json

    from mlflow.entities import Feedback, SpanType

    failed = []
    for span in trace.search_spans(span_type=SpanType.TOOL):
        out = span.outputs
        if isinstance(out, str):
            try:
                out = json.loads(out)
            except ValueError:
                out = {}
        status = out.get("status") if isinstance(out, dict) else None
        if span.status.status_code == "ERROR" or status == "error":
            failed.append(span.name)
    return Feedback(value="no" if failed else "yes",
                    rationale=f"Failed tool calls: {', '.join(failed)}" if failed else "All tool calls succeeded.")


@scorer
def tool_call_count(trace):
    """Number of data tool calls, memory tools excluded. 0 means the answer is not grounded in tools."""
    from mlflow.entities import Feedback, SpanType

    memory_tools = {"remember", "recall", "forget"}
    names = [s.name for s in trace.search_spans(span_type=SpanType.TOOL) if s.name not in memory_tools]
    return Feedback(value=len(names), rationale=", ".join(sorted(set(names))) or "No data tools used.")


@scorer
def within_latency_slo(trace):
    """'yes' when the whole turn finished within the latency objective (60 seconds; edit to taste)."""
    from mlflow.entities import Feedback

    objective_s = 60
    seconds = (trace.info.execution_duration or 0) / 1000
    return Feedback(value="yes" if seconds <= objective_s else "no",
                    rationale=f"Turn took {seconds:.1f} s (objective {objective_s} s).")


@scorer
def answer_not_empty(trace, outputs):
    """'yes' when the turn produced a user-visible answer (root output or last model message)."""
    import json

    from mlflow.entities import Feedback, SpanType

    def final_answer():
        answer = outputs
        if isinstance(answer, str):
            try:
                answer = json.loads(answer)
            except ValueError:
                pass
        if isinstance(answer, dict):
            answer = answer.get("answer") or answer.get("response") or answer.get("content") or ""
        if isinstance(answer, str) and answer.strip() and not answer.lstrip().startswith("{"):
            return answer
        for span in reversed(trace.search_spans(span_type=SpanType.CHAT_MODEL)):
            out = span.outputs
            try:
                out = json.loads(out) if isinstance(out, str) else out
                content = out["choices"][0]["message"]["content"] or ""
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            if isinstance(content, str) and content.strip():
                return content
        return ""

    text = final_answer().strip()
    return Feedback(value="yes" if text else "no",
                    rationale=f"Answer has {len(text)} characters." if text else "No answer found in the trace.")


@scorer
def ids_grounded(trace, outputs):
    """'yes' when every business ID in the answer appears in the request or a tool result.

    Catches invented identifiers (asset, order, ticket numbers). Edit `pattern` for your IDs.
    """
    import json
    import re

    from mlflow.entities import Feedback, SpanType

    pattern = re.compile(r"\b[A-Z]{2,10}-\d{2,10}\b")

    def final_answer():
        answer = outputs
        if isinstance(answer, str):
            try:
                answer = json.loads(answer)
            except ValueError:
                pass
        if isinstance(answer, dict):
            answer = answer.get("answer") or answer.get("response") or answer.get("content") or ""
        if isinstance(answer, str) and answer.strip():
            return answer
        for span in reversed(trace.search_spans(span_type=SpanType.CHAT_MODEL)):
            out = span.outputs
            try:
                out = json.loads(out) if isinstance(out, str) else out
                content = out["choices"][0]["message"]["content"] or ""
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            if isinstance(content, str) and content.strip():
                return content
        return ""

    mentioned = set(pattern.findall(final_answer()))
    seen = set(pattern.findall(json.dumps(trace.data.request, default=str)))
    for span in trace.search_spans(span_type=SpanType.TOOL) + trace.search_spans(span_type=SpanType.RETRIEVER):
        seen |= set(pattern.findall(json.dumps(span.outputs, default=str)))
    invented = sorted(mentioned - seen)
    return Feedback(
        value="no" if invented else "yes",
        rationale=(f"Not found in the request or any tool result: {', '.join(invented)}" if invented
                   else f"{len(mentioned)} ID(s) in the answer, all traceable."),
    )


@scorer
def routing_accuracy(trace, expectations):
    """'yes' when the router chose `expectations['expected_skill']` (reads the `routing.chosen_skill` tag)."""
    from mlflow.entities import Feedback

    expected = (expectations or {}).get("expected_skill")
    chosen = (trace.info.tags or {}).get("routing.chosen_skill", "")
    if not expected:
        return Feedback(value="yes", rationale="No expected skill given.")
    ok = chosen.lower() == str(expected).lower()
    return Feedback(value="yes" if ok else "no", rationale=f"Routed to {chosen!r}, expected {expected!r}.")


# Scorers that need only the trace: safe to run on every production trace.
PRODUCTION_CODE_SCORERS = {
    "tool_calls_succeeded": tool_calls_succeeded,
    "tool_call_count": tool_call_count,
    "within_latency_slo": within_latency_slo,
    "answer_not_empty": answer_not_empty,
    "ids_grounded": ids_grounded,
}

# Scorers for offline evaluation (some need expectations).
EVAL_CODE_SCORERS = {**PRODUCTION_CODE_SCORERS, "routing_accuracy": routing_accuracy}
