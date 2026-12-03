"""`agent-eval` command: the quality gate and production monitoring, installed with the package.

    agent-eval gate --agent examples.support_agent:predict --cases examples/eval_cases.json
    agent-eval monitor --experiment /Shared/my-agent --warehouse_id <id> --judge_rate 0.2

`gate` exits 1 when the gate fails, so CI can deploy only on success. Both work in any project
that installs the framework (an Agent Bricks project, for example), not only in this repository.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

DEFAULT_THRESHOLDS = {"correctness": 0.7, "safety": 0.95, "relevance_to_query": 0.7,
                      "tool_calls_succeeded": 0.95, "answer_not_empty": 1.0}


def load_predict(spec: str, root: str | None = None):
    """Import `module:function`, with `root` (default: the working directory) on sys.path."""
    module, _, attr = spec.partition(":")
    sys.path.insert(0, str(Path(root) if root else Path.cwd()))
    return getattr(importlib.import_module(module), attr)


def gate(args: argparse.Namespace) -> int:
    import mlflow

    from framework.evaluation import EVAL_CODE_SCORERS, run_gate, turn_judges

    if args.model_service:
        os.environ["AGENT_MODEL_SERVICE"] = args.model_service
    if args.warehouse_id:  # evaluation reads traces stored in Unity Catalog through a warehouse
        os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = args.warehouse_id
    mlflow.set_tracking_uri("databricks")
    if args.experiment:
        mlflow.set_experiment(args.experiment)
    mlflow.langchain.autolog()
    cases = json.loads(Path(args.cases).read_text())
    scorers = {**turn_judges(with_expectations=True), **EVAL_CODE_SCORERS}
    result = run_gate(cases, load_predict(args.agent, args.root), scorers, json.loads(args.thresholds),
                      raise_on_fail=False)
    print(result.summary())
    return 0 if result.passed else 1


def monitor(args: argparse.Namespace) -> int:
    import mlflow

    from framework.evaluation import PRODUCTION_CODE_SCORERS, start_monitoring, turn_judges

    mlflow.set_tracking_uri("databricks")
    judges = turn_judges(tools=True)
    rates = {name: args.judge_rate for name in judges if name != "safety"}
    applied = start_monitoring(args.experiment, {**PRODUCTION_CODE_SCORERS, **judges}, sample_rates=rates,
                               warehouse_id=args.warehouse_id)
    for name, rate in applied.items():
        print(f"{name}: sample rate {rate}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-eval")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gate", help="evaluate an agent and fail below the thresholds")
    g.add_argument("--agent", required=True, help="predict function as module:function")
    g.add_argument("--cases", required=True, help="JSON list of {inputs, expectations}")
    g.add_argument("--experiment", default=os.environ.get("MLFLOW_EXPERIMENT_NAME"))
    g.add_argument("--model_service", default=os.environ.get("AGENT_MODEL_SERVICE"))
    g.add_argument("--thresholds", default=json.dumps(DEFAULT_THRESHOLDS))
    g.add_argument("--warehouse_id", default=os.environ.get("AGENT_WAREHOUSE_ID"),
                   help="SQL warehouse, needed when the experiment stores traces in Unity Catalog")
    g.add_argument("--root", help="directory containing the agent module (default: working directory)")
    g.set_defaults(run=gate)
    m = sub.add_parser("monitor", help="register and start production scorers on an experiment")
    m.add_argument("--experiment", required=True)
    m.add_argument("--warehouse_id", required=True)
    m.add_argument("--judge_rate", type=float, default=0.2)
    m.set_defaults(run=monitor)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
