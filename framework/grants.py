"""Least-privilege access for an agent runtime's identity.

A deployed agent runs as its own principal (a Databricks App's service principal, or the service
principal of an external runtime). :func:`grant_runtime_access` gives it exactly what the backend
pieces need and nothing more:

* `USE CATALOG` / `USE SCHEMA` on the agent's schema, `SELECT` on listed tables,
* `EXECUTE` on listed UC functions (tools),
* `EXECUTE` on Unity Gateway model services and MCP services it calls,
* `CAN_EDIT` on the trace experiment, and `MODIFY`/`SELECT` on its UC trace tables' schema.

Lakebase access for Apps comes from the app's `postgres` resource, which creates a Postgres role
for the service principal. :func:`grant_lakebase_schemas` then shares the agent schemas with that
role when someone else (a developer, CI) created them. External runtimes need a role created in
the Lakebase project.
"""

from __future__ import annotations

from collections.abc import Iterable

from databricks.sdk import WorkspaceClient


def _grant(client: WorkspaceClient, kind: str, name: str, principal: str, privileges: list[str]) -> None:
    from databricks.sdk.service.catalog import PermissionsChange, Privilege

    client.grants.update(securable_type=kind, full_name=name,
                         changes=[PermissionsChange(principal=principal, add=[Privilege(p) for p in privileges])])


def _grant_gateway(client: WorkspaceClient, kind: str, name: str, principal: str) -> None:
    """EXECUTE on a Unity Gateway service (`model-service` or `mcp-service`)."""
    client.api_client.do("PATCH", f"/api/2.1/unity-catalog/permissions/{kind}/{name}",
                         body={"changes": [{"principal": principal, "add": ["EXECUTE"]}]})


def grant_runtime_access(
    client: WorkspaceClient,
    principal: str,
    *,
    catalog: str,
    schema: str,
    tables: Iterable[str] = (),
    functions: Iterable[str] = (),
    model_services: Iterable[str] = (),
    mcp_services: Iterable[str] = (),
    trace_tables: bool = True,
    experiment_id: str | None = None,
) -> list[str]:
    """Apply the grants; returns a log of what was granted. `principal` is an application ID or name."""
    done = []
    _grant(client, "catalog", catalog, principal, ["USE_CATALOG"])
    done.append(f"catalog {catalog}: USE_CATALOG")
    schema_privs = ["USE_SCHEMA"] + (["SELECT", "MODIFY"] if trace_tables else [])
    _grant(client, "schema", f"{catalog}.{schema}", principal, schema_privs)
    done.append(f"schema {catalog}.{schema}: {', '.join(schema_privs)}")
    for table in tables:
        _grant(client, "table", f"{catalog}.{schema}.{table}", principal, ["SELECT"])
        done.append(f"table {table}: SELECT")
    for fn in functions:
        _grant(client, "function", fn if fn.count(".") == 2 else f"{catalog}.{schema}.{fn}", principal, ["EXECUTE"])
        done.append(f"function {fn}: EXECUTE")
    for service in model_services:
        if not service.startswith("system.ai."):  # built-in services are governed at the account level
            _grant_gateway(client, "model-service", service, principal)
            done.append(f"model service {service}: EXECUTE")
    for service in mcp_services:
        if not service.startswith("system.ai."):
            _grant_gateway(client, "mcp-service", service, principal)
            done.append(f"MCP service {service}: EXECUTE")
    if experiment_id:
        from databricks.sdk.service.ml import ExperimentAccessControlRequest, ExperimentPermissionLevel

        client.experiments.update_permissions(experiment_id=experiment_id, access_control_list=[
            ExperimentAccessControlRequest(service_principal_name=principal,
                                           permission_level=ExperimentPermissionLevel.CAN_EDIT)])
        done.append(f"experiment {experiment_id}: CAN_EDIT")
    return done


def grant_lakebase_schemas(pool, role: str, schemas: Iterable[str]) -> list[str]:
    """Give a Lakebase Postgres role full use of the agent's schemas (run as their owner).

    `role` is the Postgres role of the runtime identity; for a Databricks App with a `postgres`
    resource it is the app's service principal client ID. Schemas are created if missing, and
    default privileges cover tables the owner creates later.
    """
    from psycopg import sql

    done = []
    with pool.connection() as conn:
        for schema in schemas:
            s, r = sql.Identifier(schema), sql.Identifier(role)
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(s))
            conn.execute(sql.SQL("GRANT USAGE, CREATE ON SCHEMA {} TO {}").format(s, r))
            conn.execute(sql.SQL("GRANT ALL ON ALL TABLES IN SCHEMA {} TO {}").format(s, r))
            conn.execute(sql.SQL("GRANT ALL ON ALL SEQUENCES IN SCHEMA {} TO {}").format(s, r))
            conn.execute(sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA {} GRANT ALL ON TABLES TO {}").format(s, r))
            conn.execute(sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA {} GRANT ALL ON SEQUENCES TO {}").format(s, r))
            done.append(f"Lakebase schema {schema}: ALL to {role}")
        conn.commit()
    return done
