"""Quality gate: evaluate an agent with judges and code scorers, fail if below the bar.

    python scripts/run_gate.py --agent examples.support_agent:predict --cases examples/eval_cases.json

Exit code 1 when the gate fails, so CI can run `agentbricks deploy` (or any deploy) only on success.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import mlflow

from framework.evaluation import EVAL_CODE_SCORERS, run_gate, turn_judges

DEFAULT_THRESHOLDS = {"correctness": 0.7, "safety": 0.95, "relevance_to_query": 0.7,
                      "tool_calls_succeeded": 0.95, "answer_not_empty": 1.0}


def repo_root(explicit: str | None) -> Path:
    """The repo root, for importing the agent module. Serverless jobs do not define __file__."""
    if explicit:
        return Path(explicit)
    try:
        return Path(__file__).resolve().parents[1]
    except NameError:
        return Path.cwd()


def load(spec: str, root: Path):
    module, _, attr = spec.partition(":")
    sys.path.insert(0, str(root))
    return getattr(importlib.import_module(module), attr)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="examples.support_agent:predict")
    p.add_argument("--cases", default="examples/eval_cases.json")
    p.add_argument("--experiment", default=os.environ.get("MLFLOW_EXPERIMENT_NAME"))
    p.add_argument("--model_service", default=os.environ.get("AGENT_MODEL_SERVICE"))
    p.add_argument("--thresholds", default=json.dumps(DEFAULT_THRESHOLDS))
    p.add_argument("--root", help="repo root containing the agent module (default: this script's repo)")
    args = p.parse_args()
    if args.model_service:
        os.environ["AGENT_MODEL_SERVICE"] = args.model_service
    mlflow.set_tracking_uri("databricks")
    if args.experiment:
        mlflow.set_experiment(args.experiment)
    mlflow.langchain.autolog()
    cases = json.loads(Path(args.cases).read_text())
    scorers = {**turn_judges(with_expectations=True), **EVAL_CODE_SCORERS}
    gate = run_gate(cases, load(args.agent, repo_root(args.root)), scorers, json.loads(args.thresholds), raise_on_fail=False)
    print(gate.summary())
    sys.exit(0 if gate.passed else 1)
