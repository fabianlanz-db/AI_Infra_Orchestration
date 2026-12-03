import os
import sys
import tempfile

# Repo root importable; keep MLflow local and quiet so unit tests never reach a workspace.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
_tmp = tempfile.mkdtemp(prefix="mlflow-tests-")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_tmp}/mlflow.db"
for var in ("DATABRICKS_CONFIG_PROFILE", "MLFLOW_EXPERIMENT_NAME", "LAKEBASE_PROJECT"):
    os.environ.pop(var, None)
