from types import SimpleNamespace

import pytest

from framework import mcp
from tests.unit.fakes import fake_workspace

W = fake_workspace()
HOST = "https://example.cloud.databricks.com"


def test_gateway_service_url_and_validation():
    s = mcp.gateway_service("main.agents.jira", client=W)
    assert s.url == f"{HOST}/ai-gateway/mcp-services/main.agents.jira"
    assert s.kind == "gateway" and s.governed_by_gateway and s.name == "jira"
    with pytest.raises(ValueError):
        mcp.gateway_service("jira", client=W)


def test_system_services_by_key():
    assert mcp.system_service("genie", client=W).url.endswith("/ai-gateway/mcp-services/system.ai.genie_one_mcp")
    assert mcp.system_service("dbsql", client=W).url.endswith("system.ai.dbsql")
    assert mcp.system_service("slack", client=W).url.endswith("system.ai.slack")


def test_workspace_endpoints_use_current_paths():
    assert mcp.uc_functions("c", "s", client=W).url == f"{HOST}/api/2.0/mcp/functions/c/s"
    assert mcp.uc_functions("c", "s", "fn", client=W).url.endswith("/functions/c/s/fn")
    assert mcp.ai_search("c", "s", "idx", client=W).url == f"{HOST}/api/2.0/mcp/ai-search/c/s/idx"
    assert mcp.external_connection("github", client=W).url == f"{HOST}/api/2.0/mcp/external/github"
    assert mcp.custom_app("mine", "https://app.example.com/").url == "https://app.example.com/mcp"


def test_host_without_scheme_gets_https():
    w = fake_workspace(host="example.cloud.databricks.com/")
    assert mcp.uc_functions("c", "s", client=w).url.startswith("https://example.cloud.databricks.com/api")


def test_custom_app_rejects_pat():
    with pytest.raises(ValueError, match="OAuth"):
        mcp.ensure_auth_compatible(mcp.custom_app("x", "https://a"), fake_workspace(auth_type="pat"))
    mcp.ensure_auth_compatible(mcp.system_service("dbsql", client=W), fake_workspace(auth_type="pat"))


@pytest.mark.parametrize("auth_type,mode", [("pat", "pat"), ("oauth-m2m", "m2m"), ("databricks-cli", "u2m")])
def test_auth_mode(auth_type, mode):
    assert mcp.auth_mode(fake_workspace(auth_type=auth_type)) == mode


def test_list_mcp_services_maps_names():
    services = [SimpleNamespace(name="mcp-services/system.ai.dbsql", comment="SQL"),
                SimpleNamespace(name="mcp-services/broken", comment=None)]
    w = fake_workspace()
    w.ai_gateway = SimpleNamespace(list_mcp_services=lambda parent: services)
    found = mcp.list_mcp_services(client=w)
    assert [s.name for s in found] == ["dbsql"]
    assert found[0].metadata["comment"] == "SQL"
