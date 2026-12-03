"""Quality gate for the bundle job and local runs; see `framework/evaluation/cli.py` (`agent-eval gate`).

    python scripts/run_gate.py --agent examples.support_agent:predict --cases examples/eval_cases.json --root .
"""

import sys

from framework.evaluation.cli import main

# Exit only on failure: serverless job kernels treat SystemExit(0) as a failed task.
if code := main(["gate", *sys.argv[1:]]):
    sys.exit(code)
