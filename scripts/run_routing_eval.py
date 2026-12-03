"""Routing accuracy regression: does the router pick the expected skill?

Runs offline (stub skills, rule and lexical tiers, no workspace) and exits non-zero below the
threshold, so it can run in CI on every change to skill descriptions or routing rules. To score
routing on real traces instead, use the `routing_accuracy` code scorer with
`mlflow.genai.evaluate` (it reads the `routing.chosen_skill` tag).

    python scripts/run_routing_eval.py --min_accuracy 0.8
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from framework.router import CompositeRouter, LexicalRouter, RoutingContext, RuleBasedRouter  # noqa: E402
from framework.skills import FunctionSkill, SkillDefinition, SkillRegistry  # noqa: E402

CASES = [
    {"query": "search for turbine maintenance alerts", "expected_skill": "knowledge-search"},
    {"query": "find documents about cooling system failures", "expected_skill": "knowledge-search"},
    {"query": "retrieve knowledge base entries for vibration issues", "expected_skill": "knowledge-search"},
    {"query": "show me my conversation history", "expected_skill": "memory-recall"},
    {"query": "what did we discuss in the last session", "expected_skill": "memory-recall"},
    {"query": "remember what I asked about earlier", "expected_skill": "memory-recall"},
    {"query": "summarize the maintenance report for unit 7", "expected_skill": "generate"},
    {"query": "explain the root cause of the thermal anomaly", "expected_skill": "generate"},
    {"query": "write a brief analysis of the sensor data trends", "expected_skill": "generate"},
    {"query": "generate a risk assessment for the compressor", "expected_skill": "generate"},
]


def registry() -> SkillRegistry:
    reg = SkillRegistry()
    for name, description, tags in [
        ("knowledge-search", "Retrieve documents from an AI Search index with hybrid matching.",
         ["retrieval", "rag", "search", "find", "documents"]),
        ("memory-recall", "Recall what the user said or saved in earlier conversations.",
         ["memory", "session", "history", "remember", "conversation"]),
        ("generate", "Generate text with a Unity Gateway model service.",
         ["generation", "llm", "summarize", "explain", "write", "analyze"]),
    ]:
        reg.register(FunctionSkill(SkillDefinition(name=name, description=description, tags=tags),
                                   lambda query: {"stub": True}))
    return reg


def router() -> CompositeRouter:
    composite = CompositeRouter()
    composite.add_tier(RuleBasedRouter(rules=[
        (r"\b(search|find|retrieve|documents?|knowledge)\b", "knowledge-search"),
        (r"\b(history|session|remember|discussed?|conversation)\b", "memory-recall"),
    ]), min_confidence=0.9)
    composite.add_tier(LexicalRouter(min_confidence=0.1), min_confidence=0.3)
    return composite


def run(min_accuracy: float) -> bool:
    context = RoutingContext(available_skills=registry().list_skills())
    chooser = router()
    correct = 0
    for case in CASES:
        decision = chooser.route(case["query"], context)
        ok = decision.skill_name == case["expected_skill"]
        correct += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {case['query'][:50]!r} -> {decision.skill_name or '-'} "
              f"(expected {case['expected_skill']}, confidence {decision.confidence:.2f})")
    accuracy = correct / len(CASES)
    print(f"Routing accuracy: {correct}/{len(CASES)} ({accuracy:.0%}), minimum {min_accuracy:.0%}")
    return accuracy >= min_accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_accuracy", type=float, default=0.8)
    sys.exit(0 if run(parser.parse_args().min_accuracy) else 1)
