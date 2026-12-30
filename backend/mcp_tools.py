"""MCP client side: discover the ServiceNow tools and call them on the model's behalf."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from .llm import ToolSpec

MAX_RESULT_CHARS = 6000


def _join_parts(parts: list[str]) -> str:
    """Several JSON text parts (a list result) become one JSON array; anything else is joined as text."""
    if len(parts) > 1:
        try:
            return json.dumps([json.loads(p) for p in parts])
        except json.JSONDecodeError:
            pass
    return "\n".join(parts)


class ConnectedTools:
    def __init__(self, client: Client, tools: list[Any]) -> None:
        self._client = client
        self.specs: dict[str, ToolSpec] = {}
        for t in tools:
            annotations = t.annotations
            self.specs[t.name] = ToolSpec(
                name=t.name,
                description=t.description or "",
                parameters=t.input_schema or {"type": "object", "properties": {}},
                # Treat a tool as a write unless the server explicitly marks it read-only.
                read_only=bool(annotations and annotations.read_only_hint),
            )

    def is_read_only(self, name: str) -> bool:
        spec = self.specs.get(name)
        return bool(spec and spec.read_only)

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run a tool and return (text for the model, succeeded)."""
        if name not in self.specs:
            return f"Unknown tool '{name}'.", False
        if "_invalid_json" in arguments:
            return "The tool arguments were not valid JSON. Send them again as a JSON object.", False
        result = await self._client.call_tool(name, arguments)
        parts = [p for p in (getattr(c, "text", "") for c in getattr(result, "content", []) or []) if p]
        text = _join_parts(parts) or json.dumps({"ok": not getattr(result, "is_error", False)})
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + "\n...[truncated]"
        return text, not getattr(result, "is_error", False)


class MCPToolGateway:
    """Connects to the MCP server: a Streamable HTTP URL, or an in-process server in tests."""

    def __init__(self, target: Any, api_key: str = "") -> None:
        self.target = target
        self.api_key = api_key

    def _server(self) -> Any:
        if isinstance(self.target, str) and self.api_key:
            http = create_mcp_http_client(headers={"Authorization": f"Bearer {self.api_key}"})
            return streamable_http_client(self.target, http_client=http)
        return self.target

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[ConnectedTools]:
        async with Client(self._server()) as client:
            listed = await client.list_tools()
            yield ConnectedTools(client, listed.tools)
