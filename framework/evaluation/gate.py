"""Evaluation as a deployment gate.

:func:`run_gate` runs `mlflow.genai.evaluate` on a dataset with any mix of LLM judges and code
scorers, logs the result to the active experiment, and fails closed: a gated scorer that did not
produce a score counts as a failure. Run it in CI or a job before `agentbricks deploy` (or any
other deploy step); see `resources/jobs.yml`.

`mean` of a yes/no judge is the share of 'yes'. Numeric scorers are compared as they are.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GateResult:
    passed: bool
    metrics: dict[str, float]
    failing: dict[str, float] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    run_id: str | None = None

    def summary(self) -> str:
        if self.passed:
            return f"Quality gate passed: {self.metrics}"
        return f"Quality gate failed: failing={self.failing}, missing={self.missing}"


def _means(raw: dict[str, Any]) -> dict[str, float]:
    out = {}
    for key, value in raw.items():
        if key.endswith("/mean") and value is not None:
            try:
                out[key.split("/")[0]] = float(value)
            except (TypeError, ValueError):
                continue
    return out


def evaluate_gate(metrics: dict[str, float], thresholds: dict[str, float]) -> GateResult:
    """Compare mean scores with minimum thresholds (pure; used by :func:`run_gate`)."""
    missing = sorted(set(thresholds) - set(metrics))
    failing = {k: metrics[k] for k, minimum in thresholds.items() if k in metrics and metrics[k] < minimum}
    return GateResult(passed=not missing and not failing, metrics=metrics, failing=failing, missing=missing)


def run_gate(
    data: list[dict[str, Any]],
    predict_fn: Callable[..., Any],
    scorers: dict[str, Any] | list[Any],
    thresholds: dict[str, float],
    *,
    raise_on_fail: bool = True,
) -> GateResult:
    """Evaluate `predict_fn` on `data` (records with `inputs` and optional `expectations`)."""
    import mlflow

    scorer_list = list(scorers.values()) if isinstance(scorers, dict) else list(scorers)
    result = mlflow.genai.evaluate(data=data, predict_fn=predict_fn, scorers=scorer_list)
    gate = evaluate_gate(_means(result.metrics), thresholds)
    gate.run_id = getattr(result, "run_id", None)
    if raise_on_fail and not gate.passed:
        raise RuntimeError(gate.summary())
    return gate
