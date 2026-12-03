from framework.skills import (
    SkillDefinition,
    SkillInput,
    SkillRegistry,
    SkillResult,
    keyword_score,
)


class _FakeSkill:
    def __init__(self, name: str, description: str, tags: list[str]) -> None:
        self._name = name
        self._desc = description
        self._tags = tags

    @property
    def name(self) -> str:
        return self._name

    @property
    def definition(self) -> SkillDefinition:
        return SkillDefinition(name=self._name, description=self._desc, tags=self._tags)

    def execute(self, input: SkillInput) -> SkillResult:
        return SkillResult(output={"echo": input.query}, latency_ms=0, skill_name=self._name)

    def health(self) -> tuple[bool, str]:
        return True, "ok"


def _registry() -> SkillRegistry:
    reg = SkillRegistry()
    reg.register(_FakeSkill("search", "Retrieve documents via Vector Search.", ["retrieval", "search"]))
    reg.register(_FakeSkill("memory", "Read conversation history from Lakebase.", ["memory", "history"]))
    reg.register(_FakeSkill("generate", "Generate text with an FM endpoint.", ["llm", "generate"]))
    return reg


def test_register_and_get():
    reg = _registry()
    assert reg.get("search") is not None
    assert reg.get("does-not-exist") is None


def test_list_skills_returns_definitions():
    reg = _registry()
    names = {d.name for d in reg.list_skills()}
    assert names == {"search", "memory", "generate"}


def test_discover_ranks_by_overlap():
    reg = _registry()
    top = reg.discover("find relevant documents", top_k=2)
    assert top[0].name == "search"
    assert len(top) <= 2


def test_keyword_score_zero_when_no_overlap():
    defn = SkillDefinition(name="x", description="unrelated description", tags=[])
    assert keyword_score("", defn) == 0.0


def test_unregister_removes_skill():
    reg = _registry()
    reg.unregister("search")
    assert reg.get("search") is None


def test_semantic_discover_uses_embedder():
    vectors = {"search": [1.0, 0.0], "memory": [0.0, 1.0], "generate": [0.5, 0.5]}

    def embed(texts):
        out = []
        for t in texts:
            name = t.split(".")[0]
            out.append(vectors.get(name, [0.0, 1.0]))  # the query looks like "memory"
        return out

    reg = _registry()
    reg.configure_embedder(embed)
    assert reg.discover("what did we talk about", top_k=1)[0].name == "memory"


def test_function_skill_and_langchain_tool_have_typed_args():
    from framework.skills import FunctionSkill, to_langchain_tool

    definition = SkillDefinition(
        name="order-status", description="Order status",
        input_schema={"type": "object", "properties": {
            "query": {"type": "string", "description": "Order ID"},
            "verbose": {"type": "boolean", "default": False}}, "required": ["query"]})
    skill = FunctionSkill(definition, lambda query, verbose=False: {"order": query, "verbose": verbose})
    tool = to_langchain_tool(skill)
    assert tool.name == "order_status"
    assert set(tool.args) == {"query", "verbose"}
    assert tool.invoke({"query": "ORD-1"}) == {"order": "ORD-1", "verbose": False}
