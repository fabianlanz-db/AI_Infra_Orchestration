"""Quality gate for the bundle job and local runs; see `framework/evaluation/cli.py` (`agent-eval gate`).

    python scripts/run_gate.py --agent examples.support_agent:predict --cases examples/eval_cases.json --root .
"""

import sys

from framework.evaluation.cli import main

sys.exit(main(["gate", *sys.argv[1:]]))
