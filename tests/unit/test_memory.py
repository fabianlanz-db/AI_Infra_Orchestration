import pytest

from framework.memory import (
    FORGET_SCORE,
    LongTermMemory,
    actor_key,
    inspect_sql,
    memory_tools,
    namespace_for,
)
from tests.unit.fakes import FakeStore


def _memory():
    return LongTermMemory(FakeStore(), actor_key("ada@example.com", salt="app"))


def test_actor_key_is_stable_salted_and_not_reversible():
    a = actor_key("ada@example.com", salt="app")
    assert a == actor_key("ada@example.com", salt="app")
    assert a != actor_key("ada@example.com", salt="other-app")
    assert len(a) == 64 and "ada" not in a


def test_save_same_fact_updates_in_place():
    m = _memory()
    first = m.save("I own the Berlin fleet", "responsibility")
    again = m.save("I own the Berlin fleet", "responsibility")
    assert again["replaced"] and again["key"] == first["key"]
    assert len(m.list()) == 1


def test_save_reports_similar_fact_without_replacing():
    m = _memory()
    m.save("reports as short bullet points please", "preference")
    # 6 of 7 words overlap: similar (>= 0.85) but not a duplicate (< 0.97)
    saved = m.save("reports as short bullet points please thanks", "preference")
    assert not saved["replaced"]
    assert saved["similar"]["fact"] == "reports as short bullet points please"
    assert len(m.list()) == 2


def test_forget_needs_a_close_match():
    m = _memory()
    m.save("I own the Berlin fleet", "responsibility")
    assert m.forget("something unrelated entirely") is None
    removed = m.forget("I own the Berlin fleet")
    assert removed["fact"] == "I own the Berlin fleet" and removed["score"] >= FORGET_SCORE
    assert m.list() == []


def test_unknown_category_becomes_note():
    m = _memory()
    m.save("likes tea", "favourite-drink")
    assert m.list()[0]["category"] == "note"


async def test_async_tools_round_trip():
    m = _memory()
    remember, recall, forget = memory_tools(m)
    assert "Remembered (preference)" in await remember.ainvoke({"fact": "use metric units", "category": "preference"})
    assert "Updated" in await remember.ainvoke({"fact": "use metric units", "category": "preference"})
    assert "- (preference) use metric units" in await recall.ainvoke({"query": "metric units"})
    assert "Forgot" in await forget.ainvoke({"description": "use metric units"})
    assert await recall.ainvoke({"query": "units"}) == "No saved memories."


def test_sync_tools():
    m = _memory()
    remember, recall, _ = memory_tools(m, asynchronous=False)
    remember.invoke({"fact": "on call on Mondays", "category": "responsibility"})
    assert "on call on Mondays" in recall.invoke({"query": "on call"})


def test_actors_are_isolated():
    store = FakeStore()
    LongTermMemory(store, "a").save("fact for a")
    assert LongTermMemory(store, "b").list() == []


def test_inspect_sql_targets_actor_prefix():
    sql = inspect_sql("abc")
    assert "prefix = 'users.abc'" in sql and "LIMIT 100" in sql
    assert namespace_for("abc") == ("users", "abc")


def test_lakebase_requires_project(monkeypatch):
    from framework.config import BackendConfig
    from framework.memory import _lakebase_kwargs

    with pytest.raises(ValueError, match="LAKEBASE_PROJECT"):
        _lakebase_kwargs(BackendConfig(), client=object())


def test_delete_by_key():
    m = _memory()
    key = m.save("fact one")["key"]
    m.delete(key)
    assert m.list() == []
