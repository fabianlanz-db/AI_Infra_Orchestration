"""Register and start production scorers on the trace experiment (idempotent).

Code scorers run on every trace; LLM judges on a sample. Run as the `start_monitoring` job
(resources/jobs.yml) or locally with `--target dev`.
"""

from __future__ import annotations

import argparse

from framework.evaluation import PRODUCTION_CODE_SCORERS, start_monitoring, turn_judges


def main(experiment: str, warehouse_id: str, judge_rate: float) -> None:
    judges = turn_judges(tools=True)
    scorers = {**PRODUCTION_CODE_SCORERS, **judges}
    rates = {name: judge_rate for name in judges if name != "safety"}
    for name, rate in start_monitoring(experiment, scorers, sample_rates=rates, warehouse_id=warehouse_id).items():
        print(f"{name}: sample rate {rate}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment")
    parser.add_argument("--warehouse_id")
    parser.add_argument("--judge_rate", type=float, default=0.2)
    parser.add_argument("--target", help="resolve experiment and warehouse from the bundle instead")
    args = parser.parse_args()
    if args.target:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).parent))
        from _bundle import resolve

        d = resolve(args.target)
        args.experiment, args.warehouse_id = d.experiment_name, d.warehouse_id
    main(args.experiment, args.warehouse_id, args.judge_rate)
