"""Tool-calling agent loop with human approval for actions that change ServiceNow data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .llm import LLMClient, ToolCall
from .mcp_tools import ConnectedTools, MCPToolGateway

SYSTEM_PROMPT = """You are an IT service desk assistant. You work in ServiceNow through the tools provided.

- For how-to questions, search the knowledge base first and cite the article number.
- Raise an incident only when something is broken, and a service request only when the user wants something new.
- If the request is too vague to file, ask one short follow-up question first.
- Never invent ticket numbers, article numbers or statuses. Report only what the tools return.
- If a tool fails, explain the problem plainly and suggest the next step.
- Keep replies short and practical."""


class PendingApprovalError(RuntimeError):
    """The session is waiting for the user to approve or decline an action."""


@dataclass
class ToolEvent:
    name: str
    arguments: dict[str, Any]
    ok: bool
    result: str


@dataclass
class Session:
    id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending: list[ToolCall] = field(default_factory=list)


@dataclass
class AgentReply:
    reply: str
    events: list[ToolEvent] = field(default_factory=list)
    pending: list[ToolCall] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        gateway: MCPToolGateway,
        max_rounds: int = 6,
        require_approval: bool = True,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.gateway = gateway
        self.max_rounds = max_rounds
        self.require_approval = require_approval
        self.system_prompt = system_prompt

    async def send(self, session: Session, text: str) -> AgentReply:
        if session.pending:
            raise PendingApprovalError("Approve or decline the pending action first.")
        session.messages.append({"role": "user", "content": text})
        async with self.gateway.connect() as tools:
            return await self._loop(session, tools, [])

    async def resolve(self, session: Session, approved: bool) -> AgentReply:
        if not session.pending:
            raise PendingApprovalError("There is no pending action.")
        pending, session.pending = session.pending, []
        events: list[ToolEvent] = []
        async with self.gateway.connect() as tools:
            for call in pending:
                if approved:
                    await self._execute(session, tools, call, events)
                else:
                    self._record(session, call, "The user declined this action. Do not retry it unless they ask again.")
            return await self._loop(session, tools, events)

    async def _loop(self, session: Session, tools: ConnectedTools, events: list[ToolEvent]) -> AgentReply:
        specs = list(tools.specs.values())
        for _ in range(self.max_rounds):
            turn = await self.llm.complete(self.system_prompt, session.messages, specs)
            session.messages.append(
                {"role": "assistant", "content": turn.text, "tool_calls": [asdict(c) for c in turn.tool_calls]}
            )
            if not turn.tool_calls:
                return AgentReply(reply=turn.text, events=events)

            needs_approval = [
                c for c in turn.tool_calls if self.require_approval and c.name in tools.specs and not tools.is_read_only(c.name)
            ]
            for call in turn.tool_calls:
                if call not in needs_approval:
                    await self._execute(session, tools, call, events)
            if needs_approval:
                session.pending = needs_approval
                return AgentReply(
                    reply=turn.text or "I'm ready to make this change in ServiceNow. Please approve or decline it.",
                    events=events,
                    pending=needs_approval,
                )
        return AgentReply(
            reply="I couldn't finish this within the tool-call limit. Please try rephrasing the request.", events=events
        )

    async def _execute(self, session: Session, tools: ConnectedTools, call: ToolCall, events: list[ToolEvent]) -> None:
        text, ok = await tools.call(call.name, call.arguments)
        events.append(ToolEvent(call.name, call.arguments, ok, text[:500]))
        self._record(session, call, text)

    @staticmethod
    def _record(session: Session, call: ToolCall, content: str) -> None:
        session.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content})
