"""Identity and ownership rules of the showcase app (no workspace: only pure helpers)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

spec = importlib.util.spec_from_file_location(
    "showcase_app", Path(__file__).resolve().parents[2] / "apps" / "showcase" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def _request(**headers):
    return SimpleNamespace(headers=headers)


def test_actor_comes_from_forwarded_identity_and_is_hashed():
    actor = app._actor(_request(**{"x-forwarded-email": "ada@example.com"}))
    assert len(actor) == 64 and "ada" not in actor


def test_deployed_app_fails_closed_without_identity(monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_PORT", "8000")
    with pytest.raises(HTTPException) as err:
        app._actor(_request())
    assert err.value.status_code == 401


def test_threads_belong_to_their_owner():
    actor = "a" * 64
    own = f"{actor[:16]}-123"
    assert app._own_thread(own, actor) == own
    with pytest.raises(HTTPException) as err:
        app._own_thread(f"{'b' * 16}-123", actor)
    assert err.value.status_code == 403


def test_ticket_tool_builds_and_hides_the_tool_call_id_from_the_model():
    ticket = app._tickets_tool()
    assert ticket.name == "create_ticket"
    assert set(ticket.args) == {"title", "details", "priority"}
