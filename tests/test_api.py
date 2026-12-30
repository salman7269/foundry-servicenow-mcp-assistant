from fastapi.testclient import TestClient

from backend.agent import Agent
from backend.config import Settings
from backend.llm import MockLLM
from backend.main import create_app


def make_client(gateway) -> TestClient:
    settings = Settings(llm_provider="mock")
    return TestClient(create_app(agent=Agent(MockLLM(), gateway), settings=settings))


def test_health(gateway):
    assert make_client(gateway).get("/health").json()["status"] == "ok"


def test_knowledge_question_end_to_end(gateway):
    client = make_client(gateway)
    data = client.post("/api/chat", json={"message": "How do I connect to the VPN?"}).json()
    assert "KB0010002" in data["reply"]
    assert data["tool_events"][0]["name"] == "search_knowledge_base"
    assert data["pending_actions"] == []


def test_incident_requires_approval_end_to_end(gateway, servicenow):
    client = make_client(gateway)
    first = client.post("/api/chat", json={"message": "My laptop screen is flickering and not working"}).json()
    assert first["pending_actions"][0]["name"] == "create_incident"

    blocked = client.post("/api/chat", json={"session_id": first["session_id"], "message": "hello"})
    assert blocked.status_code == 409

    done = client.post("/api/approve", json={"session_id": first["session_id"], "approved": True}).json()
    assert "INC0010001" in done["reply"]
    assert "INC0010001" in servicenow.incidents


def test_catalog_request_flow(gateway, servicenow):
    client = make_client(gateway)
    found = client.post("/api/chat", json={"message": "I need a new laptop"}).json()
    assert "Standard laptop" in found["reply"]
    order = client.post("/api/chat", json={"session_id": found["session_id"], "message": "Standard laptop"}).json()
    assert order["pending_actions"][0]["name"] == "order_catalog_item"
    done = client.post("/api/approve", json={"session_id": found["session_id"], "approved": True}).json()
    assert "REQ0010001" in done["reply"]
    assert "REQ0010001" in servicenow.requests


def test_validation_and_unknown_session(gateway):
    client = make_client(gateway)
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/approve", json={"session_id": "nope", "approved": True}).status_code == 404


def test_web_ui_is_served(gateway):
    assert "IT Service Desk Assistant" in make_client(gateway).get("/").text
