"""Start production monitoring (`agent-eval monitor`); `--target dev` resolves names from the bundle.

    python scripts/start_monitoring.py --experiment <name> --warehouse_id <id>
    python scripts/start_monitoring.py --target dev
"""

import sys

from framework.evaluation.cli import main

args = sys.argv[1:]
if "--target" in args:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from _bundle import resolve

    i = args.index("--target")
    deployed = resolve(args[i + 1])
    args = args[:i] + args[i + 2:] + ["--experiment", deployed.experiment_name, "--warehouse_id", deployed.warehouse_id]
# Exit only on failure: serverless job kernels treat SystemExit(0) as a failed task.
if code := main(["monitor", *args]):
    sys.exit(code)
