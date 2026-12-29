from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pushary_google_adk
import pytest
from google.adk.events.event import Event
from google.genai import types

from pushary_google_adk import _requesting_event, _wait_in_thread


def call_event(event_id: str) -> Event:
    call = types.FunctionCall(id="call_1", name="issue_refund", args={})
    return Event(id=event_id, author="refunds", content=types.Content(role="model", parts=[types.Part(function_call=call)]))


def result_event(event_id: str) -> Event:
    result = types.FunctionResponse(id="call_1", name="issue_refund", response={})
    return Event(id=event_id, author="refunds", content=types.Content(role="user", parts=[types.Part(function_response=result)]))


def requesting(*events: Event, confirmed: bool = False) -> str:
    context: Any = SimpleNamespace(
        function_call_id="call_1",
        tool_confirmation=SimpleNamespace(confirmed=True) if confirmed else None,
        session=SimpleNamespace(events=list(events)),
    )
    return _requesting_event(context)


def test_a_call_is_named_by_the_event_that_asked_for_it() -> None:
    assert requesting(call_event("now")) == "now"
    assert requesting(call_event("before"), result_event("done"), call_event("now")) == "now"


def test_a_finished_call_with_the_same_id_is_never_reused() -> None:
    assert requesting(call_event("before"), result_event("done")) != "before"


def test_two_open_calls_with_the_same_id_never_share_a_name() -> None:
    names = {requesting(call_event("first"), call_event("second")) for _ in range(2)}
    assert len(names - {"first", "second"}) == 2


def test_a_rerun_after_adk_confirmation_keeps_its_name_only_when_the_id_is_unique() -> None:
    assert requesting(call_event("now"), result_event("needs confirmation"), confirmed=True) == "now"
    names = {
        requesting(call_event("first"), call_event("second"), result_event("needs confirmation"), confirmed=True)
        for _ in range(2)
    }
    assert len(names - {"first", "second"}) == 2


def test_a_second_adk_confirmation_of_a_finished_call_gets_a_new_name() -> None:
    finished = (call_event("now"), result_event("needs confirmation"), result_event("done"))
    assert requesting(*finished, confirmed=True) != "now"


def test_a_wait_cancelled_before_it_starts_asks_nobody(monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[Any] = []
    monkeypatch.setattr(pushary_google_adk, "Thread", lambda target, **_: SimpleNamespace(start=lambda: held.append(target)))
    asked: list[str] = []

    async def cancel_first() -> None:
        wait = asyncio.create_task(_wait_in_thread(lambda: asked.append("asked")))
        await asyncio.sleep(0)
        wait.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait

    asyncio.run(cancel_first())
    held[0]()
    assert asked == []
