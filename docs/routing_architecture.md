# Skills and routing

Most agents let the model pick tools, and for those `framework.adapters.langgraph.build_agent` is
all you need. Explicit routing is for the cases where you want a deterministic, cheap and auditable
dispatch step in front of the model, for example a gateway service that sends each request to one
of several specialised agents or skills.

## Skills

`framework.skills` defines the contract every skill satisfies (`name`, `definition`,
`execute(SkillInput) -> SkillResult`, `health()`), a `FunctionSkill` that wraps any Python function,
and a `SkillRegistry`.

`SkillDefinition.input_schema` is a JSON Schema object. It drives typed tool arguments
(`to_langchain_tool`, `registry_tools`), DSPy tools (`adapters.dspy.skill_tools`) and UC function
parameters (`uc_publish.binding_from_definition`), so a skill is declared once and used everywhere.

Discovery (`registry.discover(query)`) scores keyword overlap by default; configure an embedder
(`skills.databricks_embedder()`) for semantic discovery on a Databricks embedding endpoint.

## Routers

| Router | How it decides | Latency | Use for |
|---|---|---|---|
| `RuleBasedRouter` | Regex rules, first match wins | under 1 ms | Known intents, compliance routes |
| `LexicalRouter` | Term overlap with name, description, tags | about 1 ms | Cheap fallback |
| `EmbeddingRouter` | Cosine similarity of embeddings | one embedding call | Paraphrased intents |
| `LLMRouter` | A Unity Gateway model service picks the skill | one LLM call | Ambiguous requests |
| `CompositeRouter` | Tries tiers in order, each with a minimum confidence | sum of tiers tried | Production |

```python
from framework.router import CompositeRouter, EmbeddingRouter, LLMRouter, RuleBasedRouter, run_routed_turn
from framework.skills import databricks_embedder

router = CompositeRouter()
router.add_tier(RuleBasedRouter(rules=[(r"\bticket\b", "create-ticket")]), min_confidence=0.9)
router.add_tier(EmbeddingRouter(databricks_embedder()), min_confidence=0.5)
router.add_tier(LLMRouter(), min_confidence=0.3)

turn = run_routed_turn(query, session_id, router, registry, agent_context=ctx)
```

`run_routed_turn` produces one MLflow trace with `routing.*`, `skill.*` and `agent.*` tags and the
skill's answer as the root output, and returns W3C trace headers for downstream calls.

## Evaluating routing

* Offline, in CI: `python scripts/run_routing_eval.py --min_accuracy 0.8` routes a labelled set with
  stub skills and fails below the threshold.
* On real traces: the `routing_accuracy` code scorer compares the `routing.chosen_skill` tag with
  `expectations.expected_skill` inside `mlflow.genai.evaluate`.
