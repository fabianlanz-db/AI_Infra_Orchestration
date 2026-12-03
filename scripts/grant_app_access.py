"""Give the showcase app's service principal least-privilege access to the backend."""

from __future__ import annotations

import argparse

from _bundle import resolve
from databricks.sdk import WorkspaceClient

from framework.grants import grant_lakebase_schemas, grant_runtime_access
from framework.memory import CHECKPOINT_SCHEMA, MEMORY_SCHEMA, lakebase_pool

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dev")
    d = resolve(parser.parse_args().target)
    w = WorkspaceClient()
    app = w.apps.get(d.app_name)
    principal = app.service_principal_client_id
    for line in grant_runtime_access(w, principal, catalog=d.catalog, schema=d.schema,
                                     model_services=[d.model_service], mcp_services=d.mcp_services,
                                     experiment_id=d.experiment_id):
        print(f"granted to {app.name} ({principal}): {line}")
    d.export_env()
    for line in grant_lakebase_schemas(lakebase_pool(), principal, [MEMORY_SCHEMA, CHECKPOINT_SCHEMA, "agent_app"]):
        print(f"granted to {app.name}: {line}")
