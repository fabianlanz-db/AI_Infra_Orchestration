"""Publish skills as Unity Catalog functions, so every MCP client can call them under UC governance.

A published skill is a SQL function in your schema whose body calls the skill's HTTP service
through a **Unity Catalog HTTP connection** (`http_request(conn => ...)`). The connection holds
the host and the credential (bearer token, OAuth M2M, or per-user OAuth), so no token appears in
the function body and access is controlled with `USE CONNECTION` and `EXECUTE` grants.

Once created, the function is

* an MCP tool on the UC functions endpoint (`framework.mcp.uc_functions(catalog, schema)`),
* a tool for Agent Bricks (`[[tools]] source = {kind = "uc_function", ...}` in `agent.toml`), and
* callable from SQL, notebooks and Genie like any other function, with lineage and audit.

The skill itself can run anywhere that speaks HTTP: a Model Serving endpoint, a Databricks App,
or an external service. Create the connection once, for example::

    CREATE CONNECTION skills_api TYPE HTTP
    OPTIONS (host 'https://<workspace-host>', port '443', base_path '/serving-endpoints',
             bearer_token secret('<scope>', '<key>'));
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient

    from framework.skills import SkillDefinition

PayloadStyle = Literal["serving", "json"]
_JSON_TO_UC = {"string": "STRING", "integer": "INT", "number": "DOUBLE", "boolean": "BOOLEAN"}


@dataclass
class UCColumn:
    """One parameter of the published function."""

    name: str
    uc_type: str = "STRING"
    comment: str = ""
    default: str | None = None  # raw SQL literal, e.g. "5" or "'en'" or "NULL"


@dataclass
class SkillUCBinding:
    """How one skill becomes one UC function. Construction has no side effects.

    `payload_style="serving"` posts `{"dataframe_records": [{"query": ..., "parameters": {...}}]}`
    (Model Serving custom models); `"json"` posts `{"query": ..., "parameters": {...}}` (Apps and
    plain HTTP services). The function returns the response body as a string.
    """

    skill_name: str
    catalog: str
    schema: str
    function_name: str
    connection: str
    path: str
    input_columns: list[UCColumn]
    comment: str = ""
    query_column: str = "query"
    payload_style: PayloadStyle = "json"
    method: str = "POST"
    extra_headers: dict[str, str] = field(default_factory=dict)

    @property
    def full_name(self) -> str:
        return f"{self.catalog}.{self.schema}.{self.function_name}"


def binding_from_definition(definition: SkillDefinition, *, catalog: str, schema: str, connection: str,
                            path: str, payload_style: PayloadStyle = "json") -> SkillUCBinding:
    """Derive a binding from a skill's JSON Schema `input_schema`."""
    props = definition.input_schema.get("properties") or {"query": {"type": "string"}}
    required = set(definition.input_schema.get("required", []))
    columns = []
    # SQL needs parameters with defaults after those without, so required ones come first.
    for name, spec in sorted(props.items(), key=lambda kv: kv[0] not in required):
        default = spec.get("default")
        if name in required:
            literal = None
        elif default is None:
            literal = "NULL"
        elif isinstance(default, bool):
            literal = "TRUE" if default else "FALSE"
        else:
            literal = _lit(default) if isinstance(default, str) else str(default)
        columns.append(UCColumn(name=name, uc_type=_JSON_TO_UC.get(spec.get("type", "string"), "STRING"),
                                comment=spec.get("description", ""), default=literal))
    query_column = "query" if "query" in props else next(iter(props))
    return SkillUCBinding(skill_name=definition.name, catalog=catalog, schema=schema,
                          function_name=definition.name.replace("-", "_"), connection=connection, path=path,
                          input_columns=columns, comment=definition.description, query_column=query_column,
                          payload_style=payload_style)


def _q(identifier: str) -> str:
    return f"`{identifier.replace('`', '``')}`"


def _lit(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _validate(b: SkillUCBinding) -> None:
    names = [c.name for c in b.input_columns]
    if not names:
        raise ValueError(f"{b.skill_name}: input_columns cannot be empty")
    if b.query_column not in names:
        raise ValueError(f"{b.skill_name}: query_column {b.query_column!r} not in {names}")
    if len(set(names)) != len(names):
        raise ValueError(f"{b.skill_name}: duplicate input columns {names}")
    if not b.path.startswith("/"):
        raise ValueError(f"{b.skill_name}: path must start with '/' (got {b.path!r})")


def _payload_expr(b: SkillUCBinding) -> str:
    params = [c.name for c in b.input_columns if c.name != b.query_column]
    parameters = (f"named_struct({', '.join(f'{_lit(p)}, {_q(p)}' for p in params)})" if params
                  else "map()")
    body = f"named_struct('query', {_q(b.query_column)}, 'parameters', {parameters})"
    if b.payload_style == "serving":
        body = f"named_struct('dataframe_records', array({body}))"
    return f"to_json({body})"


def render_function_sql(b: SkillUCBinding) -> str:
    """The `CREATE OR REPLACE FUNCTION` statement for a binding (pure, no workspace calls)."""
    _validate(b)
    cols = []
    for c in b.input_columns:
        col = f"{_q(c.name)} {c.uc_type}"
        if c.default is not None:
            col += f" DEFAULT {c.default}"
        if c.comment:
            col += f" COMMENT {_lit(c.comment)}"
        cols.append(col)
    headers = {"Content-Type": "application/json", **b.extra_headers}
    header_map = "map(" + ", ".join(f"{_lit(k)}, {_lit(v)}" for k, v in headers.items()) + ")"
    comment = f"\nCOMMENT {_lit(b.comment)}" if b.comment else ""
    fq = ".".join(_q(p) for p in (b.catalog, b.schema, b.function_name))
    return (
        f"CREATE OR REPLACE FUNCTION {fq}(\n  " + ",\n  ".join(cols) + "\n)\n"
        f"RETURNS STRING{comment}\n"
        f"RETURN http_request(\n"
        f"  conn => {_lit(b.connection)},\n"
        f"  method => {_lit(b.method)},\n"
        f"  path => {_lit(b.path)},\n"
        f"  headers => {header_map},\n"
        f"  json => {_payload_expr(b)}\n"
        f").text"
    )


def publish_skill(binding: SkillUCBinding, client: WorkspaceClient, warehouse_id: str) -> str:
    """Create or replace the function through a SQL warehouse; returns `catalog.schema.function`."""
    from databricks.sdk.service.sql import StatementState

    result = client.statement_execution.execute_statement(
        warehouse_id=warehouse_id, statement=render_function_sql(binding), wait_timeout="50s")
    state = result.status.state if result.status else None
    if state != StatementState.SUCCEEDED:
        error = result.status.error.message if result.status and result.status.error else None
        raise RuntimeError(f"Publishing {binding.full_name} failed: state={state}, error={error!r}")
    return binding.full_name


def publish_bindings(bindings: list[SkillUCBinding], client: WorkspaceClient, warehouse_id: str) -> list[str]:
    return [publish_skill(b, client, warehouse_id) for b in bindings]
