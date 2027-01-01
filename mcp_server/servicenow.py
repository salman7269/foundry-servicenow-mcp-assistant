"""ServiceNow access layer used by the MCP server.

Two interchangeable backends share one interface:

* ``LiveServiceNow`` calls a real instance through the Table API and the Service Catalog API.
* ``MockServiceNow`` keeps everything in memory, so the whole project runs with no instance.
"""

from __future__ import annotations

import html
import itertools
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

#: Release tag for this integration. Sent on every ServiceNow call, so an administrator
#: reading the instance's audit log can tell which build made a change and when.
BUILD_TAG = "fsm.harrier.2026-01"

TICKET_NUMBER = re.compile(r"^(INC|REQ|RITM)\d{7}$")
_TAGS = re.compile(r"<[^>]+>")


class ServiceNowError(RuntimeError):
    """Raised when ServiceNow rejects a request or returns something unexpected."""


def validate_number(number: str, prefix: str) -> str:
    """Accept only well-formed ticket numbers, so user text never reaches an encoded query."""
    value = number.strip().upper()
    if not TICKET_NUMBER.match(value) or not value.startswith(prefix):
        raise ServiceNowError(f"'{number}' is not a valid {prefix} number (expected {prefix} followed by 7 digits).")
    return value


def clean_search_text(text: str) -> str:
    """Strip characters that have meaning in ServiceNow encoded queries (^ and =)."""
    cleaned = re.sub(r"[\^=]", " ", text).strip()
    if not cleaned:
        raise ServiceNowError("Search text is empty.")
    return cleaned[:200]


def plain_text(value: str, limit: int = 1200) -> str:
    text = html.unescape(_TAGS.sub(" ", value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


class ServiceNowBackend(Protocol):
    async def search_knowledge(self, query: str, limit: int) -> list[dict[str, Any]]: ...
    async def create_incident(
        self, short_description: str, description: str, urgency: str, impact: str, category: str
    ) -> dict[str, Any]: ...
    async def get_incident(self, number: str) -> dict[str, Any]: ...
    async def search_catalog(self, query: str, limit: int) -> list[dict[str, Any]]: ...
    async def order_item(self, item_sys_id: str, quantity: int, variables: dict[str, str]) -> dict[str, Any]: ...
    async def get_request(self, number: str) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- live


@dataclass
class LiveServiceNow:
    """Thin async client over the ServiceNow REST APIs."""

    instance_url: str
    username: str = ""
    password: str = ""
    oauth_token: str = ""
    caller_id: str = ""
    timeout: float = 20.0
    _client: httpx.AsyncClient | None = field(default=None, init=False, repr=False)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            # ServiceNow logs the User-Agent against every change. Identifying the
            # integration by name and build turns an unexplained audit entry into one
            # an administrator can trace without guessing.
            headers = {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": f"foundry-servicenow-assistant/{BUILD_TAG}",
            }
            auth: httpx.Auth | None = None
            if self.oauth_token:
                headers["Authorization"] = f"Bearer {self.oauth_token}"
            elif self.username:
                auth = httpx.BasicAuth(self.username, self.password)
            else:
                raise ServiceNowError("Set SERVICENOW_OAUTH_TOKEN or SERVICENOW_USERNAME/SERVICENOW_PASSWORD.")
            self._client = httpx.AsyncClient(
                base_url=self.instance_url.rstrip("/"), headers=headers, auth=auth, timeout=self.timeout
            )
        return self._client

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._http().request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ServiceNowError(f"Could not reach ServiceNow: {exc.__class__.__name__}") from exc
        if response.status_code >= 400:
            detail = ""
            try:
                detail = response.json().get("error", {}).get("message", "")
            except ValueError:
                pass
            raise ServiceNowError(f"ServiceNow returned {response.status_code}. {detail}".strip())
        return response.json().get("result")

    async def search_knowledge(self, query: str, limit: int) -> list[dict[str, Any]]:
        q = clean_search_text(query)
        rows = await self._request(
            "GET",
            "/api/now/table/kb_knowledge",
            params={
                "sysparm_query": f"workflow_state=published^short_descriptionLIKE{q}^ORtextLIKE{q}",
                "sysparm_fields": "number,short_description,text,sys_id",
                "sysparm_limit": str(limit),
            },
        )
        return [
            {"number": r.get("number"), "title": r.get("short_description"), "summary": plain_text(r.get("text", ""))}
            for r in rows or []
        ]

    async def create_incident(
        self, short_description: str, description: str, urgency: str, impact: str, category: str
    ) -> dict[str, Any]:
        body = {
            "short_description": short_description,
            "description": description,
            "urgency": urgency,
            "impact": impact,
            "category": category,
        }
        if self.caller_id:
            body["caller_id"] = self.caller_id
        row = await self._request("POST", "/api/now/table/incident", json=body)
        return {"number": row.get("number"), "sys_id": row.get("sys_id"), "state": "New"}

    async def get_incident(self, number: str) -> dict[str, Any]:
        value = validate_number(number, "INC")
        rows = await self._request(
            "GET",
            "/api/now/table/incident",
            params={
                "sysparm_query": f"number={value}",
                "sysparm_fields": "number,short_description,state,priority,assigned_to,sys_updated_on",
                "sysparm_display_value": "true",
                "sysparm_limit": "1",
            },
        )
        if not rows:
            raise ServiceNowError(f"No incident found with number {value}.")
        r = rows[0]
        assigned = r.get("assigned_to")
        return {
            "number": r.get("number"),
            "short_description": r.get("short_description"),
            "state": r.get("state"),
            "priority": r.get("priority"),
            "assigned_to": assigned.get("display_value") if isinstance(assigned, dict) else assigned or "Unassigned",
            "updated": r.get("sys_updated_on"),
        }

    async def search_catalog(self, query: str, limit: int) -> list[dict[str, Any]]:
        rows = await self._request(
            "GET",
            "/api/sn_sc/servicecatalog/items",
            params={"sysparm_text": clean_search_text(query), "sysparm_limit": str(limit)},
        )
        return [
            {"sys_id": r.get("sys_id"), "name": r.get("name"), "description": plain_text(r.get("short_description", ""), 300)}
            for r in rows or []
        ]

    async def order_item(self, item_sys_id: str, quantity: int, variables: dict[str, str]) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{32}", item_sys_id):
            raise ServiceNowError("item_sys_id must be the 32-character sys_id returned by search_catalog_items.")
        row = await self._request(
            "POST",
            f"/api/sn_sc/servicecatalog/items/{item_sys_id}/order_now",
            json={"sysparm_quantity": str(quantity), "variables": variables},
        )
        return {"number": row.get("request_number") or row.get("number"), "sys_id": row.get("request_id") or row.get("sys_id")}

    async def get_request(self, number: str) -> dict[str, Any]:
        value = validate_number(number, "REQ")
        rows = await self._request(
            "GET",
            "/api/now/table/sc_request",
            params={
                "sysparm_query": f"number={value}",
                "sysparm_fields": "number,short_description,request_state,stage,sys_updated_on",
                "sysparm_display_value": "true",
                "sysparm_limit": "1",
            },
        )
        if not rows:
            raise ServiceNowError(f"No request found with number {value}.")
        r = rows[0]
        return {
            "number": r.get("number"),
            "short_description": r.get("short_description"),
            "state": r.get("request_state"),
            "stage": r.get("stage"),
            "updated": r.get("sys_updated_on"),
        }


# --------------------------------------------------------------------------- mock

_STOPWORDS = {
    "how",
    "the",
    "and",
    "for",
    "with",
    "can",
    "you",
    "what",
    "why",
    "does",
    "need",
    "new",
    "want",
    "please",
    "help",
    "keeps",
    "get",
}

_KB = [
    (
        "KB0010001",
        "Reset your network password",
        "Open the self-service portal, choose 'Forgot password', verify with MFA and pick a new password of at least 12 characters. The new password syncs to email and VPN within 15 minutes.",
    ),
    (
        "KB0010002",
        "Connect to the corporate VPN",
        "Install the VPN client from the software centre, sign in with your network account and approve the MFA prompt. If the connection drops, check that your password has not expired.",
    ),
    (
        "KB0010003",
        "Outlook keeps asking for credentials",
        "Close Outlook, clear saved credentials in Credential Manager, then reopen Outlook and sign in again. If prompts continue, raise an incident with the email category.",
    ),
    (
        "KB0010004",
        "Set up multi-factor authentication",
        "Install the authenticator app, scan the QR code from the security portal and approve a test notification. Keep a backup method such as a phone number registered.",
    ),
    (
        "KB0010005",
        "Printer shows offline",
        "Check the printer is powered on and connected to the network, remove and re-add it from Settings > Printers, then print a test page.",
    ),
]

_CATALOG = [
    (
        "8f2a1c7e0b9d4e3fa1b2c3d4e5f60718",
        "Standard laptop",
        "Business laptop with docking station, for new joiners or replacement.",
    ),
    ("1b3c5d7e9f0a2b4c6d8e0f1a3b5c7d9e", "External monitor", "24-inch monitor with cables."),
    ("a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5", "Software access request", "Request a licence or access to an approved application."),
    ("5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b", "Mobile phone", "Company mobile phone with data plan."),
]


@dataclass
class MockServiceNow:
    """In-memory stand-in for a ServiceNow instance, seeded with sample data."""

    incidents: dict[str, dict[str, Any]] = field(default_factory=dict)
    requests: dict[str, dict[str, Any]] = field(default_factory=dict)
    _inc_seq: itertools.count = field(default_factory=lambda: itertools.count(10001), repr=False)
    _req_seq: itertools.count = field(default_factory=lambda: itertools.count(10001), repr=False)

    @staticmethod
    def _matches(query: str, *fields: str) -> int:
        words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2 and w not in _STOPWORDS}
        tokens = set(re.findall(r"[a-z0-9]+", " ".join(fields).lower()))
        return sum(1 for w in words if any(t.startswith(w) for t in tokens))

    async def search_knowledge(self, query: str, limit: int) -> list[dict[str, Any]]:
        q = clean_search_text(query)
        scored = sorted(((self._matches(q, t, b), n, t, b) for n, t, b in _KB), reverse=True)
        return [{"number": n, "title": t, "summary": b} for s, n, t, b in scored if s > 0][:limit]

    async def create_incident(
        self, short_description: str, description: str, urgency: str, impact: str, category: str
    ) -> dict[str, Any]:
        number = f"INC{next(self._inc_seq):07d}"
        self.incidents[number] = {
            "number": number,
            "short_description": short_description,
            "description": description,
            "state": "New",
            "priority": {"1": "2 - High", "2": "3 - Moderate"}.get(urgency, "4 - Low"),
            "impact": impact,
            "category": category,
            "assigned_to": "Unassigned",
            "updated": _now(),
        }
        return {"number": number, "sys_id": f"mock-{number.lower()}", "state": "New"}

    async def get_incident(self, number: str) -> dict[str, Any]:
        value = validate_number(number, "INC")
        if value not in self.incidents:
            raise ServiceNowError(f"No incident found with number {value}.")
        r = self.incidents[value]
        return {k: r[k] for k in ("number", "short_description", "state", "priority", "assigned_to", "updated")}

    async def search_catalog(self, query: str, limit: int) -> list[dict[str, Any]]:
        q = clean_search_text(query)
        scored = sorted(((self._matches(q, n, d), s, n, d) for s, n, d in _CATALOG), reverse=True)
        return [{"sys_id": s, "name": n, "description": d} for sc, s, n, d in scored if sc > 0][:limit]

    async def order_item(self, item_sys_id: str, quantity: int, variables: dict[str, str]) -> dict[str, Any]:
        item = next((c for c in _CATALOG if c[0] == item_sys_id), None)
        if item is None:
            raise ServiceNowError("Unknown catalog item. Use the sys_id returned by search_catalog_items.")
        number = f"REQ{next(self._req_seq):07d}"
        self.requests[number] = {
            "number": number,
            "short_description": f"{quantity} x {item[1]}",
            "state": "Pending Approval",
            "stage": "Waiting for approval",
            "variables": variables,
            "updated": _now(),
        }
        return {"number": number, "sys_id": f"mock-{number.lower()}"}

    async def get_request(self, number: str) -> dict[str, Any]:
        value = validate_number(number, "REQ")
        if value not in self.requests:
            raise ServiceNowError(f"No request found with number {value}.")
        r = self.requests[value]
        return {k: r[k] for k in ("number", "short_description", "state", "stage", "updated")}
