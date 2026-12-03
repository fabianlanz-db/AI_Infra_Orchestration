"""LLM access through Unity Gateway model services.

A model service is a Unity Catalog object (`catalog.schema.service`, or a built-in
`system.ai.*` service) that fronts one or more foundation models with traffic routing, a
fallback, rate limits, guardrails and an inference table. Agents call the service by name on the
OpenAI-compatible route `<workspace>/ai-gateway/mlflow/v1`, so changing or upgrading the model is a
governance change on the service, not a code change in the agent.

Three entry points, one per kind of runtime:

* :func:`gateway_client` returns an `openai.OpenAI` client for any OpenAI-compatible framework
  (DSPy, OpenAI Agents SDK, CrewAI, plain HTTP).
* :func:`chat` is a small, traced convenience call with retry on transient errors.
* :func:`chat_model` returns a LangChain `ChatDatabricks` bound to the gateway.

See `resources/model_service.yml` for a service with a fallback, per-user rate limits and an
inference table, deployed by the bundle.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import mlflow
from databricks.sdk import WorkspaceClient

from framework.config import BackendConfig, workspace_client, workspace_host

logger = logging.getLogger(__name__)

GATEWAY_PATH = "/ai-gateway/mlflow/v1"
_RETRYABLE = {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError"}
_MAX_ATTEMPTS = 3


@dataclass
class ChatResponse:
    text: str
    model: str
    latency_ms: int
    usage: dict[str, int] | None = None


def gateway_base_url(client: WorkspaceClient | None = None) -> str:
    return workspace_host(client) + GATEWAY_PATH


def bearer_token(client: WorkspaceClient | None = None) -> str:
    """A current OAuth (or PAT) bearer token from the SDK's unified auth."""
    header = (client or workspace_client()).config.authenticate().get("Authorization", "")
    if not header.startswith("Bearer "):
        raise RuntimeError("Databricks auth did not return a Bearer token; check your SDK auth config.")
    return header.removeprefix("Bearer ")


def gateway_client(client: WorkspaceClient | None = None, timeout: float = 120.0):
    """An `openai.OpenAI` client pointed at Unity Gateway.

    The token is read when the client is built; build a new client per request (cheap) or use
    :func:`chat`, which does so, in long-running processes.
    """
    from openai import OpenAI

    return OpenAI(api_key=bearer_token(client), base_url=gateway_base_url(client), timeout=timeout)


@mlflow.trace(name="gateway_chat", span_type="CHAT_MODEL")
def chat(
    messages: list[dict[str, Any]],
    model: str | None = None,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    client: WorkspaceClient | None = None,
) -> ChatResponse:
    """One chat completion through a Unity Gateway model service, retried on transient errors."""
    model = model or BackendConfig.from_env().model_service
    params: dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        params["temperature"] = temperature
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    start = time.perf_counter()
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            completion = gateway_client(client).chat.completions.create(**params)
            break
        except Exception as exc:
            if type(exc).__name__ not in _RETRYABLE or attempt == _MAX_ATTEMPTS:
                raise
            backoff = 0.5 * 2 ** (attempt - 1)
            logger.warning("Gateway call failed (%s); retry %d in %.1fs", type(exc).__name__, attempt, backoff)
            time.sleep(backoff)
    text = completion.choices[0].message.content if completion.choices else ""
    usage = completion.usage.model_dump() if getattr(completion, "usage", None) else None
    return ChatResponse(text=text or "", model=model, latency_ms=int((time.perf_counter() - start) * 1000),
                        usage=usage)


def chat_model(model: str | None = None, client: WorkspaceClient | None = None, **kwargs: Any):
    """LangChain chat model for a Unity Gateway model service (`ChatDatabricks`, gateway mode)."""
    from databricks_langchain import ChatDatabricks

    return ChatDatabricks(
        endpoint=model or BackendConfig.from_env().model_service,
        workspace_client=client or workspace_client(),
        use_ai_gateway=True,
        **kwargs,
    )


def health(model: str | None = None, client: WorkspaceClient | None = None) -> tuple[bool, str]:
    """Check the model service exists (metadata only, no tokens spent)."""
    name = model or BackendConfig.from_env().model_service
    try:
        (client or workspace_client()).ai_gateway.get_model_service(name=f"model-services/{name}")
        return True, f"Model service {name} reachable"
    except Exception as exc:  # noqa: BLE001 - health checks report, they do not raise
        return False, f"Model service {name}: {exc}"
