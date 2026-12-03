"""Small fakes shared by the unit tests (no workspace, no network)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any


@dataclass
class Item:
    key: str
    value: dict[str, Any]
    score: float | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class FakeStore:
    """BaseStore look-alike: scores are word-overlap similarity, so tests can steer them."""

    def __init__(self) -> None:
        self.rows: dict[tuple, dict[str, Item]] = {}

    @staticmethod
    def _score(query: str, fact: str) -> float:
        a, b = set(query.lower().split()), set(fact.lower().split())
        return len(a & b) / max(len(a | b), 1)

    def search(self, namespace, query=None, limit=10):
        items = list(self.rows.get(namespace, {}).values())
        if query is None:
            return [Item(i.key, i.value, None, i.updated_at) for i in items][:limit]
        scored = [Item(i.key, i.value, self._score(query, i.value["fact"]), i.updated_at) for i in items]
        return sorted(scored, key=lambda i: i.score, reverse=True)[:limit]

    def put(self, namespace, key, value):
        self.rows.setdefault(namespace, {})[key] = Item(key, value)

    def delete(self, namespace, key):
        self.rows.get(namespace, {}).pop(key, None)

    async def asearch(self, namespace, query=None, limit=10):
        return self.search(namespace, query=query, limit=limit)

    async def aput(self, namespace, key, value):
        self.put(namespace, key, value)

    async def adelete(self, namespace, key):
        self.delete(namespace, key)


class FakeSpan:
    def __init__(self, name: str, span_type: str, outputs: Any = None, error: bool = False) -> None:
        self.name, self.span_type, self.outputs = name, span_type, outputs
        self.status = SimpleNamespace(status_code="ERROR" if error else "OK")


class FakeTrace:
    def __init__(self, spans: list[FakeSpan], request: Any = None, duration_ms: int = 1000,
                 tags: dict[str, str] | None = None) -> None:
        self._spans = spans
        self.data = SimpleNamespace(request=request or {}, spans=spans)
        self.info = SimpleNamespace(execution_duration=duration_ms, tags=tags or {})

    def search_spans(self, span_type=None, name=None):
        return [s for s in self._spans
                if (span_type is None or s.span_type == span_type) and (name is None or s.name == name)]


def fake_workspace(auth_type: str = "oauth-m2m", host: str = "https://example.cloud.databricks.com"):
    return SimpleNamespace(config=SimpleNamespace(host=host, auth_type=auth_type,
                                                  authenticate=lambda: {"Authorization": "Bearer t0k"}))
