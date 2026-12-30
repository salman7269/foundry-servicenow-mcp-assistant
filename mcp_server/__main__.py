"""Run the ServiceNow MCP server: ``python -m mcp_server --transport http --port 8001``."""

from __future__ import annotations

import argparse
import os
import secrets

import anyio
import uvicorn
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from .server import build_server


class BearerTokenMiddleware(BaseHTTPMiddleware):
    """Rejects requests without the shared MCP_API_KEY when one is configured."""

    def __init__(self, app, token: str) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self._expected = f"Bearer {token}"

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        if not secrets.compare_digest(request.headers.get("authorization", ""), self._expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=VALUE lines from .env without overriding variables that are already set."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ServiceNow MCP server")
    parser.add_argument("--transport", choices=["http", "stdio"], default="http")
    parser.add_argument("--host", default=os.getenv("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MCP_PORT", "8001")))
    args = parser.parse_args()

    server = build_server()
    if args.transport == "stdio":
        anyio.run(server.run_stdio_async)
        return

    allowed = [h.strip() for h in os.getenv("MCP_ALLOWED_HOSTS", "localhost:*,127.0.0.1:*").split(",") if h.strip()]
    app = server.streamable_http_app(
        host=args.host,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=allowed),
    )
    token = os.getenv("MCP_API_KEY", "")
    if token:
        app.add_middleware(BearerTokenMiddleware, token=token)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
