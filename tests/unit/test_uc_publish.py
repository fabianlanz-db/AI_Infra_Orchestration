import pytest

from framework.skills import SkillDefinition
from framework.uc_publish import SkillUCBinding, UCColumn, binding_from_definition, render_function_sql


def _definition():
    return SkillDefinition(name="order-status", description="Look up an order's status",
                           input_schema={"type": "object", "properties": {
                               "query": {"type": "string", "description": "Order ID"},
                               "top_k": {"type": "integer", "default": 3},
                               "lang": {"type": "string", "default": "en"}}, "required": ["query"]})


def test_binding_from_definition_maps_types_and_defaults():
    b = binding_from_definition(_definition(), catalog="c", schema="s", connection="skills_api", path="/order")
    assert b.function_name == "order_status" and b.full_name == "c.s.order_status"
    cols = {c.name: c for c in b.input_columns}
    assert cols["query"].uc_type == "STRING" and cols["query"].default is None
    assert cols["top_k"].uc_type == "INT" and cols["top_k"].default == "3"
    assert cols["lang"].default == "'en'"


def test_render_uses_http_connection_not_tokens():
    sql = render_function_sql(binding_from_definition(_definition(), catalog="c", schema="s",
                                                      connection="skills_api", path="/order"))
    assert sql.startswith("CREATE OR REPLACE FUNCTION `c`.`s`.`order_status`(")
    assert "conn => 'skills_api'" in sql and "path => '/order'" in sql
    assert "named_struct('query', `query`, 'parameters', named_struct('top_k', `top_k`, 'lang', `lang`))" in sql
    assert "TOKEN" not in sql.upper().replace("TO_JSON", "")
    assert sql.rstrip().endswith(").text")


def test_serving_payload_wraps_dataframe_records():
    b = binding_from_definition(_definition(), catalog="c", schema="s", connection="x", path="/p",
                                payload_style="serving")
    assert "named_struct('dataframe_records', array(" in render_function_sql(b)


def test_comment_quotes_are_escaped():
    b = SkillUCBinding(skill_name="s", catalog="c", schema="s", function_name="f", connection="x", path="/p",
                       input_columns=[UCColumn("query", comment="it's")], comment="Bob's skill")
    sql = render_function_sql(b)
    assert "COMMENT 'it\\'s'" in sql and "COMMENT 'Bob\\'s skill'" in sql


@pytest.mark.parametrize("kwargs,match", [
    ({"input_columns": []}, "empty"),
    ({"query_column": "missing"}, "query_column"),
    ({"path": "no-slash"}, "path"),
    ({"input_columns": [UCColumn("query"), UCColumn("query")]}, "duplicate"),
])
def test_validation(kwargs, match):
    base = {"skill_name": "s", "catalog": "c", "schema": "s", "function_name": "f", "connection": "x",
            "path": "/p", "input_columns": [UCColumn("query")]}
    with pytest.raises(ValueError, match=match):
        render_function_sql(SkillUCBinding(**{**base, **kwargs}))


def test_required_params_first_and_string_defaults_escaped():
    d = SkillDefinition(name="s", description="d", input_schema={"type": "object", "properties": {
        "lang": {"type": "string", "default": "it's"}, "flag": {"type": "boolean", "default": True},
        "query": {"type": "string"}}, "required": ["query"]})
    b = binding_from_definition(d, catalog="c", schema="s", connection="x", path="/p")
    assert [c.name for c in b.input_columns][0] == "query"
    cols = {c.name: c.default for c in b.input_columns}
    assert cols["lang"] == "'it\\'s'" and cols["flag"] == "TRUE"
