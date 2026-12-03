"""Skills: runtime-neutral units of work that any agent framework can discover and call.

A skill is any object with `name`, `definition`, `execute(SkillInput) -> SkillResult` and
`health()`. Register skills in a :class:`SkillRegistry`, then

* route to them with `framework.router` (rule, lexical, embedding, LLM or a cascade),
* hand them to LangChain/LangGraph with :func:`to_langchain_tool` (typed arguments from
  `input_schema`),
* publish them as Unity Catalog functions with `framework.uc_publish`, which makes them MCP tools
  for every client, or
* export them with `framework.catalog.build_tool_catalog` for external agents.

Discovery defaults to keyword overlap. :func:`databricks_embedder` upgrades it to semantic
similarity with a Databricks embedding endpoint.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import mlflow

from framework._text_utils import extract_terms

Embedder = Callable[[list[str]], list[list[float]]]

_JSON_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list,
               "object": dict}


@dataclass
class SkillDefinition:
    """Metadata describing a skill.

    `input_schema` is a JSON Schema object (`{"type": "object", "properties": {...},
    "required": [...]}`); it drives typed tool arguments and UC function parameters.
    """

    name: str
    description: str
    version: str = "1.0.0"
    tags: list[str] = field(default_factory=list)
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    source: str = "local"  # "local" | "unity_catalog" | "mcp"
    mcp_server: str | None = None


@dataclass
class SkillInput:
    query: str
    parameters: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    trace_id: str | None = None


@dataclass
class SkillResult:
    output: Any
    latency_ms: int
    skill_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SkillClient(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def definition(self) -> SkillDefinition: ...

    def execute(self, input: SkillInput) -> SkillResult: ...

    def health(self) -> tuple[bool, str]: ...


class FunctionSkill:
    """Wrap a plain Python function as a skill: `fn(query, **parameters) -> Any`."""

    def __init__(self, definition: SkillDefinition, fn: Callable[..., Any],
                 health: Callable[[], tuple[bool, str]] | None = None) -> None:
        self._definition = definition
        self._fn = fn
        self._health = health

    @property
    def name(self) -> str:
        return self._definition.name

    @property
    def definition(self) -> SkillDefinition:
        return self._definition

    def execute(self, input: SkillInput) -> SkillResult:
        start = time.perf_counter()
        with mlflow.start_span(name=self.name, span_type="TOOL") as span:
            span.set_inputs({"query": input.query, **input.parameters})
            output = self._fn(input.query, **input.parameters)
            span.set_outputs(output)
        return SkillResult(output=output, latency_ms=int((time.perf_counter() - start) * 1000),
                           skill_name=self.name)

    def health(self) -> tuple[bool, str]:
        return self._health() if self._health else (True, f"{self.name} ready")


def keyword_score(query: str, definition: SkillDefinition) -> float:
    """Share of the query's terms that appear in the skill's name, description or tags."""
    query_terms = extract_terms(query)
    if not query_terms:
        return 0.0
    target = extract_terms(f"{definition.name} {definition.description} {' '.join(definition.tags)}")
    return len(query_terms & target) / len(query_terms)


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = sum(x * x for x in a) ** 0.5, sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def skill_text(d: SkillDefinition) -> str:
    return f"{d.name}. {d.description}. tags: {', '.join(d.tags)}"


class SkillRegistry:
    """In-memory skill registry with keyword or semantic discovery."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self._skills: dict[str, SkillClient] = {}
        self._embedder = embedder
        self._embedding_cache: dict[str, list[float]] = {}

    def configure_embedder(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._embedding_cache.clear()

    def register(self, skill: SkillClient) -> None:
        self._skills[skill.name] = skill
        self._embedding_cache.pop(skill.name, None)

    def unregister(self, name: str) -> None:
        self._skills.pop(name, None)
        self._embedding_cache.pop(name, None)

    def get(self, name: str) -> SkillClient | None:
        return self._skills.get(name)

    def list_skills(self) -> list[SkillDefinition]:
        return [s.definition for s in self._skills.values()]

    def discover(self, query: str, top_k: int = 5) -> list[SkillDefinition]:
        """Skills ranked by relevance to `query` (semantic when an embedder is configured)."""
        defs = self.list_skills()
        if self._embedder is None:
            scored = [(keyword_score(query, d), d) for d in defs]
        else:
            missing = [d for d in defs if d.name not in self._embedding_cache]
            if missing:
                vectors = self._embedder([skill_text(d) for d in missing])
                self._embedding_cache.update({d.name: v for d, v in zip(missing, vectors, strict=True)})
            [qvec] = self._embedder([query])
            scored = [(_cosine(qvec, self._embedding_cache[d.name]), d) for d in defs]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [d for score, d in scored[:top_k] if score > 0]

    def health(self) -> tuple[bool, str]:
        return True, f"Skill registry active with {len(self._skills)} skill(s)"


def databricks_embedder(endpoint: str | None = None) -> Embedder:
    """An embedder backed by a Databricks embedding endpoint (default from `BackendConfig`)."""
    from databricks_langchain import DatabricksEmbeddings

    from framework.config import BackendConfig

    embeddings = DatabricksEmbeddings(endpoint=endpoint or BackendConfig.from_env().embedding_endpoint)
    return embeddings.embed_documents


def _args_model(definition: SkillDefinition):
    """A pydantic model for the tool arguments, from the JSON Schema `input_schema`."""
    from pydantic import Field, create_model

    props = definition.input_schema.get("properties") or {"query": {"type": "string"}}
    required = set(definition.input_schema.get("required", ["query"] if "query" in props else []))
    fields: dict[str, Any] = {}
    for name, spec in props.items():
        py_type = _JSON_TYPES.get(spec.get("type", "string"), str)
        default = ... if name in required else spec.get("default")
        annotation = py_type if name in required else py_type | None
        fields[name] = (annotation, Field(default, description=spec.get("description", "")))
    return create_model(f"{definition.name.replace('-', '_').title()}Args", **fields)


def to_langchain_tool(skill: SkillClient):
    """A LangChain `StructuredTool` with typed arguments for any skill."""
    from langchain_core.tools import StructuredTool

    definition = skill.definition

    def run(**kwargs: Any) -> Any:
        query = str(kwargs.pop("query", "") or "")
        result = skill.execute(SkillInput(query=query, parameters={k: v for k, v in kwargs.items()
                                                                   if v is not None}))
        return result.output

    return StructuredTool.from_function(
        func=run, name=definition.name.replace("-", "_"), description=definition.description,
        args_schema=_args_model(definition),
    )


def registry_tools(registry: SkillRegistry) -> list[Any]:
    """Every registered skill as a LangChain tool."""
    return [to_langchain_tool(s) for s in (registry.get(d.name) for d in registry.list_skills()) if s]
