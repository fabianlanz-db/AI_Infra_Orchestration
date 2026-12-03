"""Templates for plugging any agent runtime into a governed Databricks agentic backend.

Modules, one per backend capability:

* `framework.config`: backend settings from the environment
* `framework.llm`: Unity Gateway model services
* `framework.mcp`: Unity Gateway MCP services and workspace MCP endpoints
* `framework.memory`: Lakebase checkpoints and long-term semantic memory
* `framework.retrieval`: AI Search (Vector Search)
* `framework.tracing`: MLflow 3 tracing, tags and distributed context
* `framework.skills`, `framework.router`, `framework.catalog`, `framework.uc_publish`: orchestration
* `framework.evaluation`: code scorers, judges, deployment gate, production monitoring
* `framework.adapters`: LangGraph, DSPy and external runtimes
"""

__version__ = "1.0.0"
