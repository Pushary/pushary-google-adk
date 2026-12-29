from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import pushary_google_adk
import pytest
from google.adk.agents import LlmAgent, LiveRequestQueue, ParallelAgent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import AgentTool, FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pushary import PusharyError
from pushary.adapters import DENIED_BY_POLICY, DENIED_REFUSED, DENIED_STOPPED, DENIED_UNANSWERED

from examples.refund import (
    DEMO_API_KEY, FakePushary, ScriptedModel, ToolCall, pushary_answering, refund_agent, run_agent,
)
from pushary_google_adk import PusharyApprovals

REFUND = ToolCall("issue_refund", {"order_id": "order_123"})


def approvals(**options: Any) -> PusharyApprovals:
    return PusharyApprovals(**{"tools": ["issue_refund"], "external_id": "customer_1", "api_key": DEMO_API_KEY, **options})


def tool_results(events: list[Event]) -> list[Any]:
    return [response.response for event in events for response in event.get_function_responses()]


def run_refund(fake: FakePushary, **options: Any) -> tuple[list[str], list[Any]]:
    executions: list[str] = []
    with pushary_answering(fake):
        events = asyncio.run(run_agent(refund_agent(executions, [[REFUND]]), [approvals(**options)]))
    return executions, tool_results(events)


@dataclass
class RememberingPushary(FakePushary):
    stored_answers: dict[str, str | None] = field(default_factory=dict)

    def transport(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if path == "/authorize":
            return {"verdict": "requires_human"}
        answer = self.stored_answers.setdefault(kwargs["body"]["idempotencyKey"], self.answer)
        return {"decisionId": "dec_1", "status": "answered", "answered": True, "value": answer, "type": "confirm"}


def test_a_yes_runs_the_tool_once() -> None:
    fake = FakePushary(answer="yes")
    assert run_refund(fake) == (["order_123"], [{"status": "refunded"}])
    [asked] = fake.asked()
    assert (asked["externalId"], asked["toolName"], asked["type"]) == ("customer_1", "issue_refund", "confirm")
    assert asked["question"].startswith("Approve issue_refund?")
    assert "order_123" in asked["question"]


@pytest.mark.parametrize(
    ("fake", "reason"),
    [
        (FakePushary(answer="no"), DENIED_REFUSED),
        (FakePushary(answer=None, status="pending"), DENIED_UNANSWERED),
        (FakePushary(answer=None, status="expired"), DENIED_UNANSWERED),
        (FakePushary(answer=None, status="stopped"), DENIED_STOPPED),
        (FakePushary(answer="maybe"), DENIED_REFUSED),
        (FakePushary(answer="yes please"), DENIED_REFUSED),
        (FakePushary(answer="yes", verdict="deny"), DENIED_BY_POLICY),
    ],
    ids=["no", "silence", "expired", "stopped", "maybe", "yes please", "policy"],
)
def test_anything_but_a_yes_keeps_the_tool_from_running(
    monkeypatch: pytest.MonkeyPatch, fake: FakePushary, reason: str
) -> None:
    monkeypatch.setattr(pushary_google_adk, "SHORTEST_TIMEOUT_SECONDS", 1)
    executions, [result] = run_refund(fake, timeout_seconds=1)
    assert executions == []
    assert reason in result["error"]


def test_a_rule_that_allows_runs_the_tool_without_asking() -> None:
    fake = FakePushary(answer="no", verdict="allow")
    executions, _results = run_refund(fake)
    assert executions == ["order_123"]
    assert fake.asked() == []


class UnreachablePushary(FakePushary):
    def transport(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        raise PusharyError("Request to Pushary failed: connection refused")


def failing_resolver(_context: ToolContext) -> str:
    raise KeyError("customer_id")


@pytest.mark.parametrize(
    ("fake", "options"),
    [
        (UnreachablePushary(answer=None), {}),
        (FakePushary(answer="yes"), {"external_id": lambda _context: None}),
        (FakePushary(answer="yes"), {"external_id": failing_resolver}),
        (FakePushary(answer="yes"), {"question": lambda _name, _args: 1 / 0}),
    ],
    ids=["unreachable", "nobody to ask", "resolver fails", "question fails"],
)
def test_a_failure_denies_the_call_and_the_run_goes_on(fake: FakePushary, options: dict[str, Any]) -> None:
    executions, [result] = run_refund(fake, **options)
    assert executions == []
    assert "denied" in result["error"]
    assert fake.asked() == []


def test_the_adk_user_can_be_the_approver() -> None:
    fake = FakePushary(answer="yes")
    with pushary_answering(fake):
        plugin = approvals(external_id=lambda context: context.user_id)
        asyncio.run(run_agent(refund_agent([], [[REFUND]]), [plugin], user_id="customer_9"))
    assert [asked["externalId"] for asked in fake.asked()] == ["customer_9"]


def test_an_unprotected_tool_runs_without_asking() -> None:
    fake = FakePushary(answer="no")
    executions, _results = run_refund(fake, tools=["delete_account"])
    assert executions == ["order_123"]
    assert fake.requests == []


@pytest.mark.parametrize("same_id", ["functions.issue_refund:0", "call_1"])
def test_a_repeated_call_id_never_reuses_an_earlier_yes(same_id: str) -> None:
    fake = RememberingPushary(answer="yes")
    call = ToolCall("issue_refund", REFUND.args, same_id)
    executions: list[str] = []
    with pushary_answering(fake):
        asyncio.run(run_agent(refund_agent(executions, [[call], [call]]), [approvals()]))
        fake.answer = "no"
        asyncio.run(run_agent(refund_agent(executions, [[call]]), [approvals()]))
    assert len(fake.stored_answers) == 3
    assert executions == ["order_123", "order_123"]


def test_equal_calls_in_one_turn_each_get_their_own_question() -> None:
    fake = RememberingPushary(answer="yes")
    with pushary_answering(fake):
        asyncio.run(run_agent(refund_agent([], [[REFUND, REFUND]]), [approvals()]))
    assert len(fake.stored_answers) == 2


def test_the_same_call_asked_again_keeps_its_answer() -> None:
    fake = RememberingPushary(answer="yes")

    class Repeating(PusharyApprovals):
        async def before_tool_callback(self, **call: Any) -> dict[str, Any] | None:
            await super().before_tool_callback(**call)
            return await super().before_tool_callback(**call)

    executions: list[str] = []
    with pushary_answering(fake):
        repeating = Repeating(tools=["issue_refund"], external_id="customer_1", api_key=DEMO_API_KEY)
        asyncio.run(run_agent(refund_agent(executions, [[REFUND]]), [repeating]))
    assert executions == ["order_123"]
    assert len(fake.stored_answers) == 1


@dataclass
class MeetingPushary(FakePushary):
    meeting: threading.Barrier = field(default_factory=lambda: threading.Barrier(2, timeout=5))

    def transport(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if path == "/decisions":
            self.meeting.wait()
        return super().transport(method, path, **kwargs)


def test_calls_in_one_turn_wait_side_by_side() -> None:
    calls = [ToolCall("issue_refund", {"order_id": order}, order) for order in ("order_1", "order_2")]
    executions: list[str] = []
    with pushary_answering(MeetingPushary(answer="yes")):
        asyncio.run(run_agent(refund_agent(executions, [calls]), [approvals()]))
    assert sorted(executions) == ["order_1", "order_2"]


def test_the_same_call_in_parallel_agents_asks_once_for_each() -> None:
    fake = RememberingPushary(answer="yes")
    executions: list[str] = []
    twins = [refund_agent(executions, [[REFUND]]).model_copy(update={"name": name}) for name in ("first", "second", "third")]
    with pushary_answering(fake):
        asyncio.run(run_agent(ParallelAgent(name="together", sub_agents=twins), [approvals()]))
    assert len(executions) == 3
    assert len(fake.stored_answers) == 3


class ScriptedLiveConnection(BaseLlmConnection):
    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = calls
        self._tool_finished = asyncio.Event()

    async def send_history(self, history: list[types.Content]) -> None:
        return None

    async def send_content(self, content: types.Content) -> None:
        if any(part.function_response for part in content.parts or []):
            self._tool_finished.set()

    async def send_realtime(self, blob: Any) -> None:
        return None

    async def close(self) -> None:
        return None

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
        calls = [types.Part(function_call=types.FunctionCall(id=call.id, name=call.name, args=call.args)) for call in self._calls]
        yield LlmResponse(content=types.Content(role="model", parts=calls))
        await self._tool_finished.wait()
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Finished.")]))


class LiveModel(ScriptedModel):
    @asynccontextmanager
    async def connect(self, llm_request: Any) -> AsyncIterator[BaseLlmConnection]:
        yield ScriptedLiveConnection(self.turns[0])


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_live_mode_asks_before_the_tool_runs(answer: str) -> None:
    executions: list[str] = []
    agent = refund_agent(executions, []).model_copy(update={"model": LiveModel(turns=[[REFUND]])})

    async def talk() -> list[Any]:
        runner = InMemoryRunner(app=App(name="live", root_agent=agent, plugins=[approvals()]))
        session = await runner.session_service.create_session(app_name="live", user_id="customer_1")
        live = runner.run_live(user_id="customer_1", session_id=session.id, live_request_queue=LiveRequestQueue())
        async with aclosing(live) as events:
            async for event in events:
                if responses := event.get_function_responses():
                    return [response.response for response in responses]
        return []

    fake = FakePushary(answer=answer)
    with pushary_answering(fake):
        [result] = asyncio.run(asyncio.wait_for(talk(), 20))
    assert executions == (["order_123"] if answer == "yes" else [])
    assert ("error" in result) == (answer == "no")
    assert len(fake.asked()) == 1


def test_a_cancelled_run_does_not_keep_the_process_alive() -> None:
    released = threading.Event()

    class SilentPushary(FakePushary):
        def transport(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            released.wait(20)
            return super().transport(method, path, **kwargs)

    async def cancel_while_waiting() -> list[threading.Thread]:
        run = asyncio.create_task(run_agent(refund_agent(executions, [[REFUND]]), [approvals()]))
        while not (waiting := [thread for thread in threading.enumerate() if thread.name == "pushary-approval"]):
            await asyncio.sleep(0.01)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        return waiting

    executions: list[str] = []
    with pushary_answering(SilentPushary(answer="yes")):
        waiting = asyncio.run(cancel_while_waiting())
        assert all(thread.daemon for thread in waiting)
        released.set()
        for thread in waiting:
            thread.join(5)
    assert executions == []


def test_a_tool_inside_a_nested_agent_is_protected() -> None:
    executions: list[str] = []
    parent = LlmAgent(
        name="parent",
        model=ScriptedModel(turns=[[ToolCall("refunds", {"request": "Refund order_123"}, "call_0")]]),
        tools=[AgentTool(refund_agent(executions, [[REFUND]]))],
    )
    fake = FakePushary(answer="no")
    with pushary_answering(fake):
        asyncio.run(run_agent(parent, [approvals()]))
    assert executions == []
    assert len(fake.asked()) == 1


def test_adk_confirmation_still_applies_after_the_yes() -> None:
    executions: list[str] = []

    def issue_refund(order_id: str) -> str:
        """Refund an order."""
        executions.append(order_id)
        return "refunded"

    agent = LlmAgent(
        name="refunds",
        model=ScriptedModel(turns=[[REFUND]]),
        tools=[FunctionTool(issue_refund, require_confirmation=True)],
    )
    fake = FakePushary(answer="yes")
    with pushary_answering(fake):
        events = asyncio.run(run_agent(agent, [approvals()]))
    assert executions == []
    assert len(fake.asked()) == 1
    assert "adk_request_confirmation" in [call.name for event in events for call in event.get_function_calls()]


def confirmation(call_id: str | None) -> types.Content:
    confirmed = types.FunctionResponse(id=call_id, name="adk_request_confirmation", response={"confirmed": True})
    return types.Content(role="user", parts=[types.Part(function_response=confirmed)])


def test_adk_confirmation_sent_twice_never_runs_two_calls_on_one_yes() -> None:
    executions: list[str] = []

    def issue_refund(order_id: str) -> str:
        """Refund an order."""
        executions.append(order_id)
        return "refunded"

    agent = LlmAgent(
        name="refunds",
        model=ScriptedModel(turns=[[REFUND]]),
        tools=[FunctionTool(issue_refund, require_confirmation=True)],
    )

    async def confirm(times: int) -> list[int]:
        runner = InMemoryRunner(app=App(name="twice", root_agent=agent, plugins=[approvals()]))
        session = await runner.session_service.create_session(app_name="twice", user_id="customer_1")
        send = types.Content(role="user", parts=[types.Part(text="Refund order_123")])
        questions = []
        for _ in range(times + 1):
            events = [e async for e in runner.run_async(user_id="customer_1", session_id=session.id, new_message=send)]
            questions.append(len(fake.stored_answers))
            asked = [call.id for event in events for call in event.get_function_calls() if call.name == "adk_request_confirmation"]
            send = confirmation(asked[0]) if asked else send
        return questions

    fake = RememberingPushary(answer="yes")
    with pushary_answering(fake):
        questions = asyncio.run(confirm(times=2))
    assert questions[:2] == [1, 1]
    assert 1 <= len(executions) <= len(fake.stored_answers)


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_a_tool_node_in_a_graph_is_protected(answer: str) -> None:
    workflow = pytest.importorskip("google.adk.workflow", reason="Graphs need google-adk 2")
    executions: list[str] = []

    def issue_refund(order_id: str) -> str:
        """Refund an order."""
        executions.append(order_id)
        return "refunded"

    def choose_order(node_input: Any) -> dict[str, str]:
        return {"order_id": "order_123"}

    graph = workflow.Workflow(
        name="graph", edges=[(workflow.START, choose_order, FunctionTool(issue_refund))]
    )
    fake = FakePushary(answer=answer)
    with pushary_answering(fake):
        asyncio.run(run_agent(graph, [approvals()]))
    assert executions == (["order_123"] if answer == "yes" else [])
    assert len(fake.asked()) == 1


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"tools": []}, ValueError),
        ({"tools": "issue_refund"}, TypeError),
        ({"external_id": " "}, ValueError),
        ({"api_key": None}, ValueError),
        ({"timeout_seconds": 55}, ValueError),
        ({"fallback": {"team": {}, "afterSeconds": 300}}, ValueError),
        ({"fallback": {"team": {}, "afterSeconds": 30}, "timeout_seconds": 600}, ValueError),
    ],
)
def test_a_wrong_setup_fails_at_once(monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], error: type[Exception]) -> None:
    monkeypatch.delenv("PUSHARY_API_KEY", raising=False)
    with pytest.raises(error):
        approvals(**options)
