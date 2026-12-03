"""Agent memory in Lakebase: conversation checkpoints and long-term semantic memory.

Lakebase Autoscaling (serverless Postgres with pgvector) holds two kinds of agent state:

* **Short-term state**: LangGraph checkpoints per conversation thread, so a conversation (and a
  paused human approval) survives restarts and can resume on another replica.
  :func:`checkpointer` / :func:`async_checkpointer` return `databricks_langchain` savers.
* **Long-term memory**: facts about a user that carry across conversations (preferences,
  responsibilities, findings), recalled by meaning rather than exact words.
  :class:`LongTermMemory` wraps `DatabricksStore` with the rules that keep it clean:
  restating a known fact updates it instead of adding a duplicate, a similar fact is reported so
  the agent can replace it, and a user can ask the agent to forget something.

Connections authenticate with short-lived Databricks OAuth credentials minted by the SDK, so
there is no database password anywhere. Checkpoints and memory live in their own Postgres schemas
(`agent_checkpoints`, `agent_memory`). Whoever creates a schema owns it: when a developer and a
deployed app share a project, grant the app's role access with
`framework.grants.grant_lakebase_schemas` (see `docs/memory.md`).

Similarity thresholds were measured on `databricks-gte-large-en` embeddings of the fact text: the
same fact scores 0.99 to 1.0, a paraphrase about 0.88, a correction ("no longer owns ...") 0.96 and
an unrelated fact of the same kind 0.78 to 0.92. Scores cannot separate a paraphrase from a
correction, so only near-identical facts are updated in place.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any

from databricks.sdk import WorkspaceClient

from framework.config import BackendConfig, workspace_client

DUPLICATE_SCORE = 0.97
SIMILAR_SCORE = 0.85
FORGET_SCORE = 0.8
MEMORY_SCHEMA = "agent_memory"
CHECKPOINT_SCHEMA = "agent_checkpoints"
CATEGORIES = ("preference", "responsibility", "finding", "note")


# --- Connections -------------------------------------------------------------------------------


def _lakebase_kwargs(cfg: BackendConfig | None, client: WorkspaceClient | None) -> dict[str, Any]:
    project, branch = (cfg or BackendConfig.from_env()).require_lakebase()
    return {"project": project, "branch": branch, "workspace_client": client or workspace_client()}


def lakebase_pool(cfg: BackendConfig | None = None, client: WorkspaceClient | None = None, **pool_kwargs):
    """A psycopg connection pool to Lakebase with rotating OAuth credentials (for app tables)."""
    from databricks_ai_bridge.lakebase import LakebasePool

    return LakebasePool(**_lakebase_kwargs(cfg, client), **pool_kwargs)


def checkpointer(cfg: BackendConfig | None = None, client: WorkspaceClient | None = None,
                 schema: str = CHECKPOINT_SCHEMA, setup: bool = True):
    """LangGraph `CheckpointSaver` on Lakebase (sync graphs)."""
    from databricks_langchain import CheckpointSaver

    saver = CheckpointSaver(**_lakebase_kwargs(cfg, client), schema=schema)
    if setup:
        saver.setup()
    return saver


async def async_checkpointer(cfg: BackendConfig | None = None, client: WorkspaceClient | None = None,
                             schema: str = CHECKPOINT_SCHEMA, setup: bool = True):
    """LangGraph `AsyncCheckpointSaver` on Lakebase, opened for the process lifetime."""
    from databricks_langchain import AsyncCheckpointSaver

    saver = AsyncCheckpointSaver(**_lakebase_kwargs(cfg, client), schema=schema)
    await saver.__aenter__()
    if setup:
        await saver.setup()
    return saver


def _store_kwargs(cfg: BackendConfig | None, client: WorkspaceClient | None, schema: str) -> dict[str, Any]:
    cfg = cfg or BackendConfig.from_env()
    return {
        **_lakebase_kwargs(cfg, client),
        "schema": schema,
        "embedding_endpoint": cfg.embedding_endpoint,
        "embedding_dims": cfg.embedding_dims,
        # Embed only the fact text. Embedding the whole value (category, timestamp) blurs the
        # similarity: an identical fact then scores about 0.74 instead of 1.0.
        "embedding_fields": ["fact"],
    }


def long_term_store(cfg: BackendConfig | None = None, client: WorkspaceClient | None = None,
                    schema: str = MEMORY_SCHEMA, setup: bool = True):
    """Semantic `DatabricksStore` (pgvector) for long-term memory, sync API."""
    from databricks_langchain import DatabricksStore

    store = DatabricksStore(**_store_kwargs(cfg, client, schema))
    if setup:
        store.setup()
    return store


async def async_long_term_store(cfg: BackendConfig | None = None, client: WorkspaceClient | None = None,
                                schema: str = MEMORY_SCHEMA, setup: bool = True):
    """Semantic `AsyncDatabricksStore`, opened for the process lifetime."""
    from databricks_langchain import AsyncDatabricksStore

    store = AsyncDatabricksStore(**_store_kwargs(cfg, client, schema))
    await store.__aenter__()
    if setup:
        await store.setup()
    return store


# --- Identity ----------------------------------------------------------------------------------


def actor_key(identity: str, salt: str = "") -> str:
    """A stable, non-reversible key for a user identity (email or principal ID).

    Memory rows are stored under this key, so the table holds no email addresses. Use a per-app
    salt so the same person gets unrelated keys in different agents.
    """
    return hashlib.sha256(f"{salt}:{identity}".encode()).hexdigest()


def namespace_for(actor: str) -> tuple[str, str]:
    return ("users", actor)


# --- Long-term memory --------------------------------------------------------------------------


def _row(item: Any) -> dict[str, Any]:
    value = item.value or {}
    score = getattr(item, "score", None)
    return {
        "key": item.key,
        "fact": value.get("fact", ""),
        "category": value.get("category", "note"),
        "saved_at": value.get("saved_at"),
        "updated_at": item.updated_at.isoformat() if getattr(item, "updated_at", None) else None,
        "score": round(score, 3) if score is not None else None,
    }


def _plan_save(similar: list[Any]) -> tuple[str, bool, dict[str, Any] | None]:
    """Decide key and outcome of a save from the best existing match."""
    score = (similar[0].score or 0) if similar else 0
    replaced = score >= DUPLICATE_SCORE
    key = similar[0].key if replaced else str(uuid.uuid4())
    related = _row(similar[0]) if SIMILAR_SCORE <= score < DUPLICATE_SCORE else None
    return key, replaced, related


def _value(fact: str, category: str) -> dict[str, Any]:
    if category not in CATEGORIES:
        category = "note"
    return {"fact": fact, "category": category, "saved_at": datetime.now(UTC).isoformat()}


def _sort_recent(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: r["updated_at"] or "", reverse=True)


class LongTermMemory:
    """Facts about one actor, on a (sync or async) `DatabricksStore`.

    Use the plain methods with :func:`long_term_store` and the `a`-prefixed ones with
    :func:`async_long_term_store`. Each returns plain dicts, so the same calls back an agent's
    memory tools, a UI memory panel and an audit job.
    """

    def __init__(self, store: Any, actor: str) -> None:
        self.store = store
        self.actor = actor
        self.namespace = namespace_for(actor)

    # sync
    def list(self, query: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        rows = [_row(i) for i in self.store.search(self.namespace, query=query or None, limit=limit)]
        return rows if query else _sort_recent(rows)

    def save(self, fact: str, category: str = "note") -> dict[str, Any]:
        key, replaced, related = _plan_save(self.store.search(self.namespace, query=fact, limit=1))
        self.store.put(self.namespace, key, _value(fact, category))
        return {"key": key, "replaced": replaced, "similar": related}

    def forget(self, description: str) -> dict[str, Any] | None:
        best = self.store.search(self.namespace, query=description, limit=1)
        if not best or (best[0].score or 0) < FORGET_SCORE:
            return None
        self.store.delete(self.namespace, best[0].key)
        return _row(best[0])

    def delete(self, key: str) -> None:
        """Delete one fact by key (for UIs and audits; the agent uses `forget`)."""
        self.store.delete(self.namespace, key)

    # async
    async def adelete(self, key: str) -> None:
        await self.store.adelete(self.namespace, key)

    async def alist(self, query: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        items = await self.store.asearch(self.namespace, query=query or None, limit=limit)
        rows = [_row(i) for i in items]
        return rows if query else _sort_recent(rows)

    async def asave(self, fact: str, category: str = "note") -> dict[str, Any]:
        key, replaced, related = _plan_save(await self.store.asearch(self.namespace, query=fact, limit=1))
        await self.store.aput(self.namespace, key, _value(fact, category))
        return {"key": key, "replaced": replaced, "similar": related}

    async def aforget(self, description: str) -> dict[str, Any] | None:
        best = await self.store.asearch(self.namespace, query=description, limit=1)
        if not best or (best[0].score or 0) < FORGET_SCORE:
            return None
        await self.store.adelete(self.namespace, best[0].key)
        return _row(best[0])


def _saved_message(fact: str, category: str, saved: dict[str, Any]) -> str:
    message = f"{'Updated' if saved['replaced'] else 'Remembered'} ({category}): {fact}"
    if saved["similar"]:
        message += (f"\nA similar memory is also stored: \"{saved['similar']['fact']}\". If the new "
                    "fact replaces it, call forget for the old one.")
    return message


def _recall_message(rows: list[dict[str, Any]]) -> str:
    return "\n".join(f"- ({r['category']}) {r['fact']}" for r in rows) or "No saved memories."


def _forgot_message(removed: dict[str, Any] | None) -> str:
    if removed is None:
        return "No saved memory matches that closely enough; nothing was deleted."
    return f"Forgot ({removed['category']}): {removed['fact']}"


REMEMBER_DOC = """Save a durable fact about this user for future conversations.

Use for preferences (report format, preferred site), responsibilities (what they own) and
findings worth recalling later. category: preference, responsibility, finding or note. Saving the
same fact again updates it instead of adding a duplicate."""
RECALL_DOC = "Recall saved facts about this user that are relevant to the query (semantic search)."
FORGET_DOC = """Delete a saved fact that is wrong or outdated, when the user asks you to forget it.

description: the fact to forget, in the user's words. Save the corrected fact afterwards with
remember if there is one."""


def memory_tools(memory: LongTermMemory, asynchronous: bool = True) -> list[Any]:
    """`remember`, `recall` and `forget` as LangChain tools bound to one actor.

    The actor is captured in the closures and never shown to the model.
    """
    from langchain_core.tools import StructuredTool

    if asynchronous:
        async def remember(fact: str, category: str = "note") -> str:
            return _saved_message(fact, category, await memory.asave(fact, category))

        async def recall(query: str) -> str:
            return _recall_message(await memory.alist(query=query, limit=5))

        async def forget(description: str) -> str:
            return _forgot_message(await memory.aforget(description))

        make = StructuredTool.from_function
        return [make(coroutine=remember, name="remember", description=REMEMBER_DOC),
                make(coroutine=recall, name="recall", description=RECALL_DOC),
                make(coroutine=forget, name="forget", description=FORGET_DOC)]

    def remember_sync(fact: str, category: str = "note") -> str:
        return _saved_message(fact, category, memory.save(fact, category))

    def recall_sync(query: str) -> str:
        return _recall_message(memory.list(query=query, limit=5))

    def forget_sync(description: str) -> str:
        return _forgot_message(memory.forget(description))

    make = StructuredTool.from_function
    return [make(func=remember_sync, name="remember", description=REMEMBER_DOC),
            make(func=recall_sync, name="recall", description=RECALL_DOC),
            make(func=forget_sync, name="forget", description=FORGET_DOC)]


def inspect_sql(actor: str, schema: str = MEMORY_SCHEMA) -> str:
    """SQL a reviewer can run in the Lakebase SQL editor to see one actor's memory."""
    prefix = ".".join(namespace_for(actor))
    return (f"SELECT key, value->>'category' AS category, value->>'fact' AS fact, updated_at\n"
            f"FROM {schema}.store\nWHERE prefix = '{prefix}'\nORDER BY updated_at DESC\nLIMIT 100;")
