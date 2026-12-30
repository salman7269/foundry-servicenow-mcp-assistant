import json

import pytest

from backend.agent import Agent, PendingApprovalError, Session
from backend.llm import AssistantTurn, ToolCall, to_anthropic_messages, to_openai_messages

pytestmark = pytest.mark.anyio


class ScriptedLLM:
    """Returns pre-set turns and records what it was shown."""

    def __init__(self, *turns: AssistantTurn) -> None:
        self.turns = list(turns)
        self.seen: list[list[dict]] = []

    async def complete(self, system, messages, tools):
        self.seen.append([dict(m) for m in messages])
        self.tool_names = {t.name for t in tools}
        return self.turns.pop(0)


async def test_tools_are_discovered_with_read_only_flags(gateway):
    async with gateway.connect() as tools:
        assert tools.is_read_only("search_knowledge_base")
        assert not tools.is_read_only("create_incident")
        assert not tools.is_read_only("order_catalog_item")


async def test_read_only_tool_runs_without_approval(gateway):
    llm = ScriptedLLM(
        AssistantTurn("", [ToolCall("c1", "search_knowledge_base", {"query": "vpn"})]),
        AssistantTurn("See KB0010002."),
    )
    reply = await Agent(llm, gateway).send(Session("s"), "How do I use the VPN?")
    assert reply.reply == "See KB0010002."
    assert not reply.pending
    assert reply.events[0].ok and "KB0010002" in reply.events[0].result


async def test_write_tool_waits_for_approval_then_runs(gateway, servicenow):
    llm = ScriptedLLM(
        AssistantTurn(
            "I'll raise an incident.", [ToolCall("c1", "create_incident", {"short_description": "Laptop screen flickers"})]
        ),
        AssistantTurn("Created INC0010001."),
    )
    agent, session = Agent(llm, gateway), Session("s")
    first = await agent.send(session, "My screen flickers")
    assert [c.name for c in first.pending] == ["create_incident"]
    assert servicenow.incidents == {}  # nothing written yet

    with pytest.raises(PendingApprovalError):
        await agent.send(session, "hello?")

    second = await agent.resolve(session, approved=True)
    assert second.reply == "Created INC0010001."
    assert "INC0010001" in servicenow.incidents


async def test_declined_action_is_not_executed(gateway, servicenow):
    llm = ScriptedLLM(
        AssistantTurn("", [ToolCall("c1", "create_incident", {"short_description": "Printer offline"})]),
        AssistantTurn("Okay, I won't raise it."),
    )
    agent, session = Agent(llm, gateway), Session("s")
    await agent.send(session, "printer is offline")
    reply = await agent.resolve(session, approved=False)
    assert reply.reply == "Okay, I won't raise it."
    assert servicenow.incidents == {}
    assert "declined" in llm.seen[-1][-1]["content"]


async def test_tool_errors_are_returned_to_the_model(gateway):
    llm = ScriptedLLM(
        AssistantTurn("", [ToolCall("c1", "get_incident", {"number": "INC1^ORx"}), ToolCall("c2", "no_such_tool", {})]),
        AssistantTurn("That number doesn't look right."),
    )
    reply = await Agent(llm, gateway).send(Session("s"), "status of INC1^ORx")
    assert [e.ok for e in reply.events] == [False, False]
    assert "not a valid INC number" in reply.events[0].result


async def test_round_limit_stops_runaway_loops(gateway):
    loop_turn = AssistantTurn("", [ToolCall("c", "search_knowledge_base", {"query": "vpn"})])
    llm = ScriptedLLM(*[loop_turn] * 3)
    reply = await Agent(llm, gateway, max_rounds=3).send(Session("s"), "vpn")
    assert "tool-call limit" in reply.reply


def test_message_conversion_for_each_provider():
    history = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "name": "get_incident", "arguments": {"number": "INC0010001"}},
                {"id": "b", "name": "get_request_status", "arguments": {"number": "REQ0010001"}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "name": "get_incident", "content": "{}"},
        {"role": "tool", "tool_call_id": "b", "name": "get_request_status", "content": "{}"},
    ]
    oa = to_openai_messages("sys", history)
    assert oa[0] == {"role": "system", "content": "sys"}
    assert json.loads(oa[2]["tool_calls"][0]["function"]["arguments"]) == {"number": "INC0010001"}
    assert [m["role"] for m in oa] == ["system", "user", "assistant", "tool", "tool"]

    an = to_anthropic_messages(history)
    assert [m["role"] for m in an] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in an[2]["content"]] == ["a", "b"]
    assert an[1]["content"][0]["type"] == "tool_use"
