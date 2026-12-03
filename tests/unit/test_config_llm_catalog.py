from types import SimpleNamespace

import pytest

from framework import llm
from framework.catalog import build_tool_catalog
from framework.config import DEFAULT_MODEL_SERVICE, BackendConfig
from framework.skills import FunctionSkill, SkillDefinition, SkillRegistry
from framework.uc_publish import SkillUCBinding, UCColumn
from tests.unit.fakes import fake_workspace


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("AGENT_CATALOG", "main")
    monkeypatch.setenv("AGENT_SCHEMA", "agents")
    monkeypatch.setenv("AGENT_MODEL_SERVICE", "main.agents.agent_llm")
    monkeypatch.setenv("LAKEBASE_PROJECT", "memory")
    cfg = BackendConfig.from_env()
    assert cfg.uc_name("tool") == "main.agents.tool"
    assert cfg.judge_model == "main.agents.agent_llm"
    assert cfg.require_lakebase() == ("memory", "production")


def test_config_defaults_and_errors(monkeypatch):
    for v in ("AGENT_CATALOG", "AGENT_SCHEMA", "AGENT_MODEL_SERVICE"):
        monkeypatch.delenv(v, raising=False)
    cfg = BackendConfig.from_env()
    assert cfg.model_service == DEFAULT_MODEL_SERVICE
    with pytest.raises(ValueError):
        cfg.uc_name("x")


def test_gateway_url_and_token():
    w = fake_workspace()
    assert llm.gateway_base_url(w) == "https://example.cloud.databricks.com/ai-gateway/mlflow/v1"
    assert llm.bearer_token(w) == "t0k"


def test_chat_retries_transient_errors(monkeypatch):
    class RateLimitError(Exception):
        pass

    attempts = {"n": 0}

    def create(**params):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RateLimitError("slow down")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None)

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "gateway_client", lambda client=None: fake)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    reply = llm.chat([{"role": "user", "content": "hi"}], model="m")
    assert reply.text == "ok" and attempts["n"] == 2


def test_catalog_combines_sources_and_reports_unreachable_servers(monkeypatch):
    reg = SkillRegistry()
    reg.register(FunctionSkill(SkillDefinition(name="echo", description="Echo"), lambda q: q))
    binding = SkillUCBinding(skill_name="echo", catalog="c", schema="s", function_name="echo", connection="x",
                             path="/echo", input_columns=[UCColumn("query")])
    from framework import mcp

    good, bad = mcp.custom_app("good", "https://good"), mcp.custom_app("bad", "https://bad")

    class _Client:
        def __init__(self, server):
            self.server = server

        def list_tools(self):
            if self.server.name == "bad":
                raise ConnectionError("unreachable")
            return [SimpleNamespace(name="t1", description="d", inputSchema={"type": "object"})]

    monkeypatch.setattr(mcp, "client_for", lambda server, client=None: _Client(server))
    payload = build_tool_catalog(reg, [binding], [good, bad])
    assert [s["name"] for s in payload["skills"]] == ["echo"]
    assert payload["uc_functions"][0]["full_name"] == "c.s.echo"
    assert payload["mcp_tools"][0]["server"] == "good"
    assert payload["errors"][0]["server"] == "bad"
