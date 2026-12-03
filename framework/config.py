"""One place for the backend settings every module reads.

A runtime describes the Databricks backend it plugs into with a handful of environment variables
(set them in `app.yaml`, the bundle, or a `.env` file for local work). Nothing here holds a
secret: authentication always comes from the Databricks SDK's unified auth (OAuth U2M for people,
OAuth M2M or workload identity for services).

| Variable | Meaning | Default |
|---|---|---|
| `AGENT_CATALOG`, `AGENT_SCHEMA` | Unity Catalog home of the agent's assets | required for UC features |
| `AGENT_MODEL_SERVICE` | Unity Gateway model service the agent calls | `system.ai.claude-sonnet-5-5` |
| `AGENT_JUDGE_MODEL` | Model service for LLM judges | same as `AGENT_MODEL_SERVICE` |
| `AGENT_EMBEDDING_ENDPOINT` | Embedding endpoint for semantic memory and routing | `databricks-gte-large-en` |
| `LAKEBASE_PROJECT`, `LAKEBASE_BRANCH` | Lakebase Autoscaling project and branch | branch `production` |
| `AGENT_WAREHOUSE_ID` | SQL warehouse for UC trace search and UC publishing | none |
| `MLFLOW_EXPERIMENT_NAME` | Experiment that receives traces | none |
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from databricks.sdk import WorkspaceClient

# Built-in Unity Gateway model service (what agents call). The bundle's own service routes to the
# underlying UC model `system.ai.databricks-claude-sonnet-5-5`; the names differ by design.
DEFAULT_MODEL_SERVICE = "system.ai.claude-sonnet-5-5"
DEFAULT_EMBEDDING_ENDPOINT = "databricks-gte-large-en"
DEFAULT_EMBEDDING_DIMS = 1024


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value else default


@dataclass(frozen=True)
class BackendConfig:
    """Settings for the Databricks agentic backend. Build it with :meth:`from_env`."""

    catalog: str | None = None
    schema: str | None = None
    model_service: str = DEFAULT_MODEL_SERVICE
    judge_model: str | None = None
    embedding_endpoint: str = DEFAULT_EMBEDDING_ENDPOINT
    embedding_dims: int = DEFAULT_EMBEDDING_DIMS
    lakebase_project: str | None = None
    lakebase_branch: str = "production"
    warehouse_id: str | None = None
    experiment_name: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> BackendConfig:
        model = _env("AGENT_MODEL_SERVICE", DEFAULT_MODEL_SERVICE) or DEFAULT_MODEL_SERVICE
        return cls(
            catalog=_env("AGENT_CATALOG"),
            schema=_env("AGENT_SCHEMA"),
            model_service=model,
            judge_model=_env("AGENT_JUDGE_MODEL", model),
            embedding_endpoint=_env("AGENT_EMBEDDING_ENDPOINT", DEFAULT_EMBEDDING_ENDPOINT)
            or DEFAULT_EMBEDDING_ENDPOINT,
            embedding_dims=int(_env("AGENT_EMBEDDING_DIMS", str(DEFAULT_EMBEDDING_DIMS)) or 1024),
            lakebase_project=_env("LAKEBASE_PROJECT"),
            lakebase_branch=_env("LAKEBASE_BRANCH", "production") or "production",
            warehouse_id=_env("AGENT_WAREHOUSE_ID") or _env("MLFLOW_TRACING_SQL_WAREHOUSE_ID"),
            experiment_name=_env("MLFLOW_EXPERIMENT_NAME"),
        )

    def uc_name(self, name: str) -> str:
        """Fully qualified `catalog.schema.name` in the agent's schema."""
        if not (self.catalog and self.schema):
            raise ValueError("Set AGENT_CATALOG and AGENT_SCHEMA to use Unity Catalog assets.")
        return f"{self.catalog}.{self.schema}.{name}"

    def require_lakebase(self) -> tuple[str, str]:
        if not self.lakebase_project:
            raise ValueError("Set LAKEBASE_PROJECT (and optionally LAKEBASE_BRANCH) to use Lakebase.")
        return self.lakebase_project, self.lakebase_branch


@lru_cache(maxsize=1)
def workspace_client() -> WorkspaceClient:
    """The process-wide `WorkspaceClient`.

    Resolving auth makes blocking network calls (and, locally, may spawn `databricks auth token`),
    so build the client once and share it; the SDK refreshes tokens itself.
    """
    return WorkspaceClient()


def workspace_host(client: WorkspaceClient | None = None) -> str:
    host = (client or workspace_client()).config.host or ""
    host = host.rstrip("/")
    return host if host.startswith(("http://", "https://")) else f"https://{host}"
