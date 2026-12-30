"""Model-agnostic LLM layer.

The agent keeps its conversation in one neutral format. Each adapter converts that format to its
provider's API, so switching between Azure AI Foundry deployments (GPT, DeepSeek, Llama and
other models on the OpenAI v1 endpoint), OpenAI and Claude is a configuration change.

Neutral messages:
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool = False


@dataclass
class AssistantTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    async def complete(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantTurn: ...


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"_invalid_json": raw}
    return value if isinstance(value, dict) else {"_invalid_json": raw}


# --------------------------------------------------------------------------- OpenAI-compatible


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in m["tool_calls"]
                ]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": "user", "content": m["content"]})
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
        for t in tools
    ]


class OpenAICompatibleLLM:
    """Chat Completions with function calling: Azure AI Foundry v1 endpoint or OpenAI."""

    def __init__(self, client: Any, model: str, temperature: float | None = None, max_tokens: int = 1024) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def complete(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(system, messages),
            "max_completion_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = await self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=_parse_arguments(tc.function.arguments))
            for tc in (message.tool_calls or [])
            if getattr(tc, "type", "function") == "function"
        ]
        return AssistantTurn(text=message.content or "", tool_calls=calls)


# --------------------------------------------------------------------------- Anthropic (Claude)


def to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            # Consecutive tool results belong in one user turn.
            if (
                out
                and out[-1]["role"] == "user"
                and isinstance(out[-1]["content"], list)
                and all(b.get("type") == "tool_result" for b in out[-1]["content"])
            ):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": m["content"]})
    return out


class AnthropicLLM:
    def __init__(self, client: Any, model: str, temperature: float | None = None, max_tokens: int = 1024) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def complete(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system": system,
            "max_tokens": self.max_tokens,
            "messages": to_anthropic_messages(messages),
        }
        if tools:
            kwargs["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = await self.client.messages.create(**kwargs)
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, arguments=dict(b.input)) for b in response.content if b.type == "tool_use"]
        return AssistantTurn(text=text, tool_calls=calls)


# --------------------------------------------------------------------------- offline demo model


class MockLLM:
    """Keyword-driven stand-in so the full flow can be demoed and tested without API keys."""

    async def complete(self, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> AssistantTurn:
        last = messages[-1]
        if last["role"] == "tool":
            return AssistantTurn(text=self._summarise(last["name"], last["content"]))
        text = last["content"]
        lower = text.lower()
        names = {t.name for t in tools}

        def call(name: str, **args: Any) -> AssistantTurn:
            if name not in names:
                return AssistantTurn(text="That tool is not available right now.")
            return AssistantTurn(text="", tool_calls=[ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=args)])

        if item := self._chosen_catalog_item(messages, lower):
            return call("order_catalog_item", item_sys_id=item["sys_id"], quantity=1, variables={"justification": text[:200]})
        if m := re.search(r"\bINC\d{7}\b", text, re.I):
            return call("get_incident", number=m.group(0).upper())
        if m := re.search(r"\bREQ\d{7}\b", text, re.I):
            return call("get_request_status", number=m.group(0).upper())
        if any(w in lower for w in ("broken", "not working", "error", "crash", "down", "incident", "flicker")):
            return call("create_incident", short_description=text[:150], description=text, urgency="3", impact="3")
        if any(w in lower for w in ("request", "order", "need a", "new laptop", "monitor", "access to")):
            return call("search_catalog_items", query=text)
        return call("search_knowledge_base", query=text)

    @staticmethod
    def _chosen_catalog_item(messages: list[dict[str, Any]], lower: str) -> dict[str, Any] | None:
        """If the last tool result was a catalog search, match the user's reply to one of its items."""
        previous_tools = [m for m in messages[:-1] if m["role"] == "tool"]
        if not previous_tools or previous_tools[-1]["name"] != "search_catalog_items":
            return None
        try:
            items = json.loads(previous_tools[-1]["content"])
        except json.JSONDecodeError:
            return None
        if isinstance(items, dict):
            items = items.get("results", [])
        for item in items if isinstance(items, list) else []:
            if item.get("name", "").lower() in lower or lower.strip(" .!") in item.get("name", "").lower():
                return item
        return None

    @staticmethod
    def _summarise(tool: str, content: str) -> str:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return f"The {tool} tool reported: {content}"
        if isinstance(data, dict) and "results" in data:
            data = data["results"]
        if tool == "search_knowledge_base":
            if not data:
                return "I couldn't find a matching knowledge article. I can raise an incident if you'd like."
            top = data[0]
            return f"{top['title']} ({top['number']}): {top['summary']}"
        if tool in ("create_incident", "order_catalog_item"):
            return f"Done. Your ticket number is {data['number']}."
        if tool == "search_catalog_items":
            if not data:
                return "I couldn't find a matching catalog item."
            options = ", ".join(f"{d['name']}" for d in data[:3])
            return f"I found these catalog items: {options}. Which one should I order?"
        if tool in ("get_incident", "get_request_status"):
            return f"{data['number']} is currently '{data['state']}'. Last updated {data['updated']}."
        return json.dumps(data)


# --------------------------------------------------------------------------- factory


def build_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider
    if provider == "mock":
        return MockLLM()
    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=settings.anthropic_api_key or None, base_url=settings.anthropic_base_url or None)
        return AnthropicLLM(client, settings.llm_model, settings.llm_temperature, settings.llm_max_tokens)

    from openai import AsyncOpenAI

    if provider == "openai":
        client = AsyncOpenAI(api_key=settings.openai_api_key or None)
    else:  # foundry
        if not settings.foundry_base_url:
            raise ValueError("FOUNDRY_BASE_URL is required, e.g. https://<resource>.openai.azure.com/openai/v1/")
        api_key: Any = settings.foundry_api_key
        if settings.foundry_use_entra_id:
            from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider

            api_key = get_bearer_token_provider(DefaultAzureCredential(), settings.foundry_token_scope)
        if not api_key:
            raise ValueError("Set FOUNDRY_API_KEY or FOUNDRY_USE_ENTRA_ID=true.")
        client = AsyncOpenAI(base_url=settings.foundry_base_url, api_key=api_key)
    return OpenAICompatibleLLM(client, settings.llm_model, settings.llm_temperature, settings.llm_max_tokens)
