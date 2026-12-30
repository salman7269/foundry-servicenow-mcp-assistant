import pytest

from backend.mcp_tools import MCPToolGateway
from mcp_server.server import build_server
from mcp_server.servicenow import MockServiceNow


@pytest.fixture
def servicenow() -> MockServiceNow:
    return MockServiceNow()


@pytest.fixture
def gateway(servicenow: MockServiceNow) -> MCPToolGateway:
    # In-process MCP server: same protocol path as production, no network.
    return MCPToolGateway(build_server(servicenow))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
