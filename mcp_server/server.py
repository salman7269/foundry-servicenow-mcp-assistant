"""MCP server that exposes ServiceNow IT service desk actions as tools.

Read-only tools are annotated with ``readOnlyHint``; the backend uses that annotation to decide
which calls need the user's approval before they run.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .servicenow import LiveServiceNow, MockServiceNow, ServiceNowBackend, ServiceNowError

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)


def backend_from_env() -> ServiceNowBackend:
    mode = os.getenv("SERVICENOW_MODE", "mock").lower()
    if mode == "mock":
        return MockServiceNow()
    if mode != "live":
        raise ValueError("SERVICENOW_MODE must be 'mock' or 'live'.")
    instance = os.getenv("SERVICENOW_INSTANCE_URL", "")
    if not instance.startswith("https://"):
        raise ValueError("SERVICENOW_INSTANCE_URL must be an https:// URL, e.g. https://dev12345.service-now.com")
    return LiveServiceNow(
        instance_url=instance,
        username=os.getenv("SERVICENOW_USERNAME", ""),
        password=os.getenv("SERVICENOW_PASSWORD", ""),
        oauth_token=os.getenv("SERVICENOW_OAUTH_TOKEN", ""),
        caller_id=os.getenv("SERVICENOW_CALLER_ID", ""),
    )


def build_server(backend: ServiceNowBackend | None = None) -> MCPServer:
    sn = backend or backend_from_env()
    server = MCPServer(
        name="servicenow-itsm",
        version="1.0.0",
        instructions=(
            "IT service desk tools for ServiceNow. Search the knowledge base before raising tickets for "
            "how-to questions. Only report ticket numbers that these tools return."
        ),
    )

    async def guarded(coro: Any) -> Any:
        try:
            return await coro
        except ServiceNowError as exc:
            # Reported to the client as a tool error the model can read and recover from.
            raise ToolError(str(exc)) from exc

    @server.tool(annotations=READ_ONLY)
    async def search_knowledge_base(
        query: Annotated[str, Field(description="Plain-language description of the problem or question")],
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> dict[str, Any]:
        """Search published knowledge-base articles. Returns article number, title and a short summary."""
        results = await guarded(sn.search_knowledge(query, limit))
        return {"count": len(results), "results": results}

    @server.tool(annotations=WRITES)
    async def create_incident(
        short_description: Annotated[str, Field(min_length=5, max_length=160, description="One-line summary of the issue")],
        description: Annotated[str, Field(max_length=4000, description="Details, steps already tried, error messages")] = "",
        urgency: Literal["1", "2", "3"] = "3",
        impact: Literal["1", "2", "3"] = "3",
        category: Literal["inquiry", "software", "hardware", "network", "database"] = "inquiry",
    ) -> dict[str, Any]:
        """Create an incident when something is broken. Urgency/impact: 1 = high, 2 = medium, 3 = low."""
        return await guarded(sn.create_incident(short_description, description, urgency, impact, category))

    @server.tool(annotations=READ_ONLY)
    async def get_incident(
        number: Annotated[str, Field(description="Incident number, e.g. INC0010001")],
    ) -> dict[str, Any]:
        """Get the current state, priority and assignee of an incident."""
        return await guarded(sn.get_incident(number))

    @server.tool(annotations=READ_ONLY)
    async def search_catalog_items(
        query: Annotated[str, Field(description="What the user wants to request, e.g. 'laptop' or 'software access'")],
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> dict[str, Any]:
        """Find Service Catalog items that can be requested. Returns sys_id, name and description."""
        results = await guarded(sn.search_catalog(query, limit))
        return {"count": len(results), "results": results}

    @server.tool(annotations=WRITES)
    async def order_catalog_item(
        item_sys_id: Annotated[str, Field(description="sys_id from search_catalog_items")],
        quantity: Annotated[int, Field(ge=1, le=10)] = 1,
        variables: Annotated[dict[str, str] | None, Field(description="Item variables such as a justification")] = None,
    ) -> dict[str, Any]:
        """Raise a service request by ordering a catalog item. Returns the REQ number."""
        return await guarded(sn.order_item(item_sys_id, quantity, variables or {}))

    @server.tool(annotations=READ_ONLY)
    async def get_request_status(
        number: Annotated[str, Field(description="Request number, e.g. REQ0010001")],
    ) -> dict[str, Any]:
        """Get the state and stage of a service request."""
        return await guarded(sn.get_request(number))

    return server
