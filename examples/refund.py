from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import InMemoryRunner
from google.genai import types
from pushary_google_adk import PusharyApprovals

APP_NAME = "refunds"
DEMO_API_KEY = "pk_demo.sk_demo"


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str | None = "call_1"


class ScriptedModel(BaseLlm):
    model: str = "scripted"
    turns: list[list[ToolCall]]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        calls = self.turns.pop(0) if self.turns else []
        parts = [types.Part(function_call=types.FunctionCall(id=call.id, name=call.name, args=call.args)) for call in calls]
        yield LlmResponse(content=types.Content(role="model", parts=parts or [types.Part(text="Finished.")]))


@dataclass
class FakePushary:
    answer: str | None
    status: str = "answered"
    verdict: str = "requires_human"
    requests: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)

    def transport(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        body = kwargs.get("body") or {}
        self.requests.append((method, path, body))
        if path == "/authorize":
            return {"verdict": self.verdict}
        if method == "POST" and path == "/decisions":
            return {"decisionId": "dec_1", "status": "pending", "answered": False, "value": None, "type": body["type"]}
        answered = self.status == "answered"
        return {"decisionId": "dec_1", "status": self.status, "answered": answered, "value": self.answer, "type": "confirm"}

    def asked(self) -> list[dict[str, Any]]:
        return [body for method, path, body in self.requests if method == "POST" and path == "/decisions"]


@contextmanager
def pushary_answering(fake: FakePushary) -> Iterator[FakePushary]:
    with patch("pushary.client.PusharyServer._request", fake.transport):
        yield fake


def refund_agent(executions: list[str], turns: Sequence[Sequence[ToolCall]]) -> LlmAgent:
    def issue_refund(order_id: str) -> dict[str, str]:
        """Refund an order."""
        executions.append(order_id)
        return {"status": "refunded"}

    return LlmAgent(name="refunds", model=ScriptedModel(turns=[list(turn) for turn in turns]), tools=[issue_refund])


async def run_agent(
    agent: LlmAgent, plugins: list[BasePlugin], *, user_id: str = "customer_demo", messages: int = 1
) -> list[Event]:
    runner = InMemoryRunner(app=App(name=APP_NAME, root_agent=agent, plugins=plugins))
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=user_id)
    message = types.Content(role="user", parts=[types.Part(text="Refund order_123")])
    return [
        event
        for _ in range(messages)
        async for event in runner.run_async(user_id=user_id, session_id=session.id, new_message=message)
    ]


def demo(answer: str) -> None:
    executions: list[str] = []
    with pushary_answering(FakePushary(answer=answer)) as fake:
        approvals = PusharyApprovals(
            tools=["issue_refund"], external_id=lambda context: context.user_id, api_key=DEMO_API_KEY
        )
        agent = refund_agent(executions, [[ToolCall("issue_refund", {"order_id": "order_123"})]])
        asyncio.run(run_agent(agent, [approvals]))
    assert [asked["externalId"] for asked in fake.asked()] == ["customer_demo"]
    assert executions == (["order_123"] if answer == "yes" else [])
    print(f"Simulated phone answer {answer!r}: {len(executions)} refund executions.")


if __name__ == "__main__":
    demo("yes")
    demo("no")
