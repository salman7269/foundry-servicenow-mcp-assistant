import httpx
import pytest

from mcp_server.servicenow import BUILD_TAG, LiveServiceNow, MockServiceNow, ServiceNowError, clean_search_text, validate_number

pytestmark = pytest.mark.anyio


def test_validate_number_rejects_query_injection():
    assert validate_number(" inc0010001 ", "INC") == "INC0010001"
    for bad in ["INC1^ORnumber!=x", "REQ0010001", "INC001", ""]:
        with pytest.raises(ServiceNowError):
            validate_number(bad, "INC")


def test_clean_search_text_strips_encoded_query_operators():
    assert "^" not in clean_search_text("vpn^ORshort_description=x")
    with pytest.raises(ServiceNowError):
        clean_search_text("^^==")


async def test_mock_incident_lifecycle():
    sn = MockServiceNow()
    created = await sn.create_incident("Screen flickers", "Since this morning", "2", "3", "hardware")
    assert created["number"] == "INC0010001"
    fetched = await sn.get_incident("INC0010001")
    assert fetched["state"] == "New" and fetched["priority"] == "3 - Moderate"
    with pytest.raises(ServiceNowError):
        await sn.get_incident("INC0099999")


async def test_mock_catalog_order_and_status():
    sn = MockServiceNow()
    items = await sn.search_catalog("new laptop", 5)
    assert items[0]["name"] == "Standard laptop"
    order = await sn.order_item(items[0]["sys_id"], 1, {"justification": "new joiner"})
    status = await sn.get_request(order["number"])
    assert status["state"] == "Pending Approval"


async def test_mock_knowledge_search_ranks_relevant_article():
    results = await MockServiceNow().search_knowledge("how do I connect to the vpn", 3)
    assert results[0]["number"] == "KB0010002"


async def test_live_client_builds_expected_requests():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/now/table/incident" and request.method == "POST":
            return httpx.Response(201, json={"result": {"number": "INC0012345", "sys_id": "abc"}})
        if request.url.path == "/api/now/table/kb_knowledge":
            return httpx.Response(
                200, json={"result": [{"number": "KB1", "short_description": "VPN", "text": "<p>Use the <b>client</b></p>"}]}
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    sn = LiveServiceNow(instance_url="https://dev.example.service-now.com", username="u", password="p")
    sn._client = httpx.AsyncClient(base_url=sn.instance_url, transport=httpx.MockTransport(handler))

    created = await sn.create_incident("VPN down", "", "1", "2", "network")
    assert created["number"] == "INC0012345"
    kb = await sn.search_knowledge("vpn", 3)
    assert kb[0]["summary"] == "Use the client"
    assert "workflow_state=published" in seen[1].url.params["sysparm_query"]
    with pytest.raises(ServiceNowError, match="404"):
        await sn.get_incident("INC0000001")


async def test_every_call_identifies_the_integration():
    """ServiceNow logs the User-Agent against each change.

    Without it an administrator sees an unexplained audit entry and has to guess which
    system made it. The build tag is asserted here so a later refactor of the header
    block cannot drop it quietly.
    """
    client = LiveServiceNow(instance_url="https://example.service-now.com", oauth_token="t")
    http = client._http()
    assert BUILD_TAG in http.headers["User-Agent"]
    await http.aclose()
