"""A minimal LangGraph agent on the backend, used by the quickstart and the quality gate.

Replace the two tools with your own (or with MCP tools from `framework.mcp.langchain_tools`);
everything else (gateway model, approval, error tolerance, tracing) stays the same.
"""

from __future__ import annotations

import asyncio
import json
import uuid

from langchain_core.tools import tool

from framework.adapters.langgraph import build_agent, run_turn

ORDERS = {
    "ORD-1001": {"status": "delayed", "carrier": "DHL", "eta_days": 3},
    "ORD-1002": {"status": "delivered", "carrier": "UPS", "eta_days": 0},
    "ORD-1003": {"status": "in_transit", "carrier": "FedEx", "eta_days": 1},
}

SYSTEM_PROMPT = """You are a customer support agent. Look up orders with lookup_order before answering
questions about them and never guess a status. Open a ticket only when the customer asks for
follow-up or an order is delayed and they want action; a human approves each ticket.
Answer in two or three sentences."""


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status, carrier and ETA by its ID (e.g. ORD-1001)."""
    order = ORDERS.get(order_id.strip().upper())
    return json.dumps({"order_id": order_id, **order}) if order else json.dumps({"order_id": order_id, "error": "not found"})


@tool
def open_ticket(order_id: str, summary: str) -> str:
    """Open a support ticket for an order. Requires human approval."""
    return f"Opened ticket TCK-{abs(hash(order_id)) % 9000 + 1000} for {order_id}: {summary}"


def make_agent(model: str | None = None, checkpointer=None):
    if checkpointer is None:
        from langgraph.checkpoint.memory import InMemorySaver

        checkpointer = InMemorySaver()
    return build_agent([lookup_order, open_ticket], SYSTEM_PROMPT, model=model, checkpointer=checkpointer,
                       require_approval={"open_ticket": True})


def predict(question: str) -> str:
    """`predict_fn` for mlflow.genai.evaluate: one turn, returns the answer (or the pending approval)."""
    result = asyncio.run(run_turn(make_agent(), question, f"eval-{uuid.uuid4()}"))
    return result.answer or ""


if __name__ == "__main__":
    print(predict("Where is my order ORD-1001?"))
