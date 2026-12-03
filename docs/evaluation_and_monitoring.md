# Evaluation and monitoring

The same scorers run in two places: before deployment, as a gate on a fixed dataset, and after
deployment, on live traces. `framework.evaluation` provides both kinds of scorers and both loops.

## Scorers

**Code scorers** (`framework/evaluation/code_scorers.py`) are plain Python over the trace. They cost
nothing, run instantly and give the same answer every time, so they run on every production trace.

| Scorer | Checks |
|---|---|
| `tool_calls_succeeded` | No tool span failed and no tool returned status `error` |
| `tool_call_count` | How many data tools grounded the answer (memory tools excluded) |
| `within_latency_slo` | The turn finished within 60 seconds |
| `answer_not_empty` | The turn produced a user-visible answer |
| `ids_grounded` | Every business ID in the answer (pattern `ABC-123`) came from the request or a tool result |
| `routing_accuracy` | The router chose `expectations.expected_skill` (offline only) |

Registered scorers are stored as source and run on their own, so each keeps its imports and
constants inside the function. Copy one into your project to change a constant (the ID pattern,
the latency objective).

**LLM judges** (`framework/evaluation/judges.py`) cover what needs judgement: `turn_judges()` returns
safety, relevance, PII detection, tool-call efficiency and correctness, and guideline judges
(`actionable` and `concise` by default); `retrieval_judges()` and `conversation_judges()` add RAG
and multi-turn judges. A guidelines judge sees only the request and the response, so it cannot
check grounding; that is what `ids_grounded`, the tool-call judges and `RetrievalGroundedness` do. They run on Databricks-managed judge models unless you pass `model`.

## Before deployment: the quality gate

```bash
agent-eval gate --agent examples.support_agent:predict --cases examples/eval_cases.json
```

`run_gate` calls `mlflow.genai.evaluate`, logs the run to the experiment, and fails closed: a gated
scorer below its threshold, or one that produced no score, fails the gate (exit code 1). The
`quality_gate` job runs the same command on serverless compute; run it in CI before deploying.
`agent-eval` is installed with the package, so it works in any project that depends on it.

## After deployment: production monitoring

```bash
make monitoring   # or: agent-eval monitor --experiment <name> --warehouse_id <id>
```

`start_monitoring` registers each scorer on the trace experiment and starts it with a sampling rate
(1.0 for code scorers and safety, 0.2 for the other judges by default). It is idempotent: running
it again updates sampling instead of registering duplicates. Results appear on each trace after 15
to 20 minutes; `stop_monitoring` sets the sample rate to 0 without unregistering.

Traces stored in Unity Catalog are read through a SQL warehouse; pass `warehouse_id` (the bundle
variable) so the monitor can query them.

## Why the root span matters

Judges and the Traces UI read the trace's root span. A LangGraph turn that pauses for approval
ends inside a middleware node, so without help its root output is that node's state and relevance
judges score it as unhelpful. `run_turn` and `TurnOutput` record the final answer (or "Waiting for
human approval: ...") as the root output.
