"""Resolve deployed resource names from `databricks bundle summary` (dev mode adds name prefixes)."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass


@dataclass
class Deployed:
    catalog: str
    schema: str
    model_service: str
    lakebase_project: str
    warehouse_id: str
    experiment_name: str
    experiment_id: str
    app_name: str | None
    mcp_services: list[str]

    def export_env(self) -> None:
        """Set the framework's environment variables for this deployment."""
        os.environ.update({
            "AGENT_CATALOG": self.catalog, "AGENT_SCHEMA": self.schema,
            "AGENT_MODEL_SERVICE": self.model_service, "LAKEBASE_PROJECT": self.lakebase_project,
            "AGENT_WAREHOUSE_ID": self.warehouse_id, "MLFLOW_TRACING_SQL_WAREHOUSE_ID": self.warehouse_id,
            "MLFLOW_EXPERIMENT_NAME": self.experiment_name, "MLFLOW_TRACKING_URI": "databricks",
        })


def resolve(target: str = "dev") -> Deployed:
    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE")
    cmd = ["databricks", "bundle", "summary", "-t", target, "-o", "json"] + (["--profile", profile] if profile else [])
    summary = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    var = {k: v.get("value", v.get("default")) for k, v in summary["variables"].items()}
    res = summary["resources"]
    schema = res["schemas"]["agent"]["name"]
    exp = res["experiments"]["agent_traces"]
    app = res.get("apps", {}).get("showcase", {})
    return Deployed(
        catalog=var["catalog"], schema=schema, model_service=f"{var['catalog']}.{schema}.agent_llm",
        lakebase_project=var["lakebase_project"], warehouse_id=var["warehouse_id"],
        experiment_name=exp["name"], experiment_id=exp["id"], app_name=app.get("name"),
        mcp_services=[s.strip() for s in (var.get("mcp_services") or "").split(",") if s.strip()],
    )
