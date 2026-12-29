from __future__ import annotations

import asyncio
from typing import Any

import pushary_google_adk
import pytest
from google.adk.agents import LlmAgent

from examples.refund import DEMO_API_KEY, FakePushary, ScriptedModel, ToolCall, pushary_answering, run_agent
from pushary import PusharyError
from pushary_google_adk import pushary_tool


def ask(fake: FakePushary, timeout_seconds: int = 60, **args: Any) -> str:
    agent = LlmAgent(
        name="asker",
        model=ScriptedModel(turns=[[ToolCall("ask_human", {"question": "Which size?", **args})]]),
        tools=[pushary_tool(lambda context: context.user_id, api_key=DEMO_API_KEY, timeout_seconds=timeout_seconds)],
    )
    with pushary_answering(fake):
        events = asyncio.run(run_agent(agent, [], user_id="customer_9"))
    [response] = [response for event in events for response in event.get_function_responses()]
    assert response.response is not None
    return str(response.response["result"])


@pytest.mark.parametrize(
    ("args", "answer", "expected"),
    [
        ({}, "yes", "approved"),
        ({}, "no", "declined"),
        ({"kind": "select", "options": ["S", "M"]}, "M", "answered: M"),
        ({"kind": "input"}, "Blue", "answered: Blue"),
    ],
)
def test_the_model_reads_the_answer(args: dict[str, Any], answer: str, expected: str) -> None:
    fake = FakePushary(answer=answer)
    assert expected in ask(fake, **args)
    [asked] = fake.asked()
    assert (asked["externalId"], asked["type"]) == ("customer_9", args.get("kind", "confirm"))


def test_silence_is_not_a_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pushary_google_adk, "SHORTEST_TIMEOUT_SECONDS", 1)
    assert "NOT approved" in ask(FakePushary(answer=None, status="pending"), timeout_seconds=1)


def test_an_outage_is_not_a_yes_and_does_not_end_the_run() -> None:
    class UnreachablePushary(FakePushary):
        def transport(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            raise PusharyError("Request to Pushary failed: connection refused")

    assert "NOT approved" in ask(UnreachablePushary(answer=None))


def test_the_model_cannot_choose_who_is_asked() -> None:
    declaration = pushary_tool("customer_1", api_key=DEMO_API_KEY)._get_declaration()
    assert declaration is not None
    schema = declaration.parameters_json_schema or (declaration.parameters.to_json_dict() if declaration.parameters else {})
    assert set(schema["properties"]) == {"question", "kind", "options"}
