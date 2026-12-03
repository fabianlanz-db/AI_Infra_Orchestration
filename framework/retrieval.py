"""Retrieval over AI Search (formerly Vector Search) indexes in Unity Catalog.

Three ways in, depending on the runtime:

* :func:`search` for any Python runtime: hybrid (keyword plus semantic) query returning rows as
  dicts with the columns you ask for, traced as a RETRIEVER span.
* :func:`retriever_tool` for LangChain/LangGraph: `databricks_langchain.VectorSearchRetrieverTool`.
* MCP for any MCP client: `framework.mcp.ai_search(catalog, schema, index)`.

Nothing here assumes a particular document schema; pass the columns your index has.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import mlflow
from databricks.sdk import WorkspaceClient

from framework.config import workspace_client


@dataclass
class RetrievalResult:
    rows: list[dict[str, Any]]
    latency_ms: int
    index: str

    def context_block(self, text_column: str = "content", max_rows: int | None = None) -> str:
        """Rows rendered for a prompt: metadata line, then the text column."""
        blocks = []
        for row in self.rows[:max_rows]:
            meta = ", ".join(f"{k}={v}" for k, v in row.items() if k not in (text_column, "score"))
            blocks.append(f"[{meta}]\n{row.get(text_column, '')}")
        return "\n\n".join(blocks)


@mlflow.trace(name="ai_search", span_type="RETRIEVER")
def search(index: str, query: str, columns: list[str], *, top_k: int = 5, query_type: str = "HYBRID",
           filters: dict[str, Any] | None = None, client: WorkspaceClient | None = None) -> RetrievalResult:
    """Query an index (`catalog.schema.index`) and return the requested columns plus `score`."""
    import json

    start = time.perf_counter()
    response = (client or workspace_client()).vector_search_indexes.query_index(
        index_name=index, columns=columns, query_text=query, num_results=top_k, query_type=query_type,
        filters_json=json.dumps(filters) if filters else None,
    )
    names = [c.name for c in (response.manifest.columns or [])] if response.manifest else columns + ["score"]
    rows = [dict(zip(names, r, strict=False)) for r in (response.result.data_array or [])] if response.result else []
    return RetrievalResult(rows=rows, latency_ms=int((time.perf_counter() - start) * 1000), index=index)


def retriever_tool(index: str, *, name: str = "search_knowledge", description: str | None = None,
                   columns: list[str] | None = None, top_k: int = 5, **kwargs: Any):
    """A LangChain retriever tool on an AI Search index (hybrid search by default)."""
    from databricks_langchain import VectorSearchRetrieverTool

    return VectorSearchRetrieverTool(
        index_name=index, tool_name=name, num_results=top_k, columns=columns, query_type="HYBRID",
        tool_description=description or f"Search the {index.split('.')[-1]} knowledge index.", **kwargs,
    )


def health(index: str, client: WorkspaceClient | None = None) -> tuple[bool, str]:
    try:
        info = (client or workspace_client()).vector_search_indexes.get_index(index_name=index)
        ready = getattr(getattr(info, "status", None), "ready", None)
        return bool(ready if ready is not None else True), f"Index {index}: {'ready' if ready else 'not ready'}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Index {index}: {exc}"
