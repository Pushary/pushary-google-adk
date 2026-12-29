from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection
from concurrent.futures import Future
from contextvars import copy_context
from threading import Thread
from typing import Any, Literal, Optional, TypeVar, Union
from uuid import uuid4

from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from pushary.adapters import (
    DENIED_UNANSWERED,
    AdapterKernel,
    ApprovalAsk,
    describe_answer,
    render_approval_question,
)

__version__ = "0.1.0"
__all__ = [
    "PusharyApprovals",
    "pushary_tool",
    "connect",
    "ApprovalQuestion",
    "ExternalId",
    "ExternalIdResolver",
    "QuestionKind",
    "__version__",
]

_kernel = AdapterKernel("the Google ADK helpers")
connect = _kernel.connect

ExternalIdResolver = Callable[[ToolContext], Optional[str]]
ExternalId = Union[str, ExternalIdResolver]
ApprovalQuestion = Callable[[str, dict[str, Any]], str]
QuestionKind = Literal["confirm", "select", "input"]

ASK_HUMAN_TOOL = "ask_human"
DEFAULT_PLUGIN_NAME = "pushary_approvals"
SHORTEST_TIMEOUT_SECONDS = 60
DEFAULT_TIMEOUT_SECONDS = 60
APPROVAL_UNAVAILABLE = "Approval could not be obtained, so this was denied."
QUESTION_UNAVAILABLE = "The question could not be asked. This is NOT approved."
NO_PROTECTED_TOOLS = "Pushary: name at least one tool for PusharyApprovals to protect."
TOOLS_MUST_BE_NAMES = "Pushary: pass tools as a list of tool names, not one string."

_logger = logging.getLogger(__name__)
_Result = TypeVar("_Result")


async def _wait_in_thread(function: Callable[[], _Result]) -> _Result:
    outcome: Future[_Result] = Future()
    context = copy_context()

    def run() -> None:
        if not outcome.set_running_or_notify_cancel():
            return
        try:
            outcome.set_result(context.run(function))
        except BaseException as error:
            outcome.set_exception(error)

    Thread(target=run, name="pushary-approval", daemon=True).start()
    return await asyncio.wrap_future(outcome)


def _checked_timeout(timeout_seconds: int, fallback: dict[str, Any] | None) -> int:
    if timeout_seconds < SHORTEST_TIMEOUT_SECONDS:
        raise ValueError(f"Pushary: timeout_seconds must be at least {SHORTEST_TIMEOUT_SECONDS}.")
    fallback_after = fallback.get("afterSeconds") if fallback else None
    if fallback_after is not None and not SHORTEST_TIMEOUT_SECONDS <= fallback_after < timeout_seconds:
        raise ValueError(
            f"Pushary: the fallback's afterSeconds must be at least {SHORTEST_TIMEOUT_SECONDS} and below timeout_seconds."
        )
    return timeout_seconds


def _protected_names(tools: Collection[str]) -> frozenset[str]:
    if isinstance(tools, str):
        raise TypeError(TOOLS_MUST_BE_NAMES)
    names = frozenset(tools)
    if not names:
        raise ValueError(NO_PROTECTED_TOOLS)
    return names


def _checked_external_id(external_id: ExternalId) -> ExternalId:
    return external_id if callable(external_id) else _kernel.require_external_id(external_id)


def _resolve_external_id(external_id: ExternalId, tool_context: ToolContext) -> str:
    return _kernel.require_external_id(external_id(tool_context) if callable(external_id) else external_id)


def _requesting_event(tool_context: ToolContext) -> str:
    call_id = tool_context.function_call_id
    expected_results = 1 if tool_context.tool_confirmation is not None else 0
    results = 0
    requesting: list[Event] = []
    for event in reversed(tool_context.session.events):
        results += sum(response.id == call_id for response in event.get_function_responses())
        if results > expected_results:
            break
        requesting += [event for call in event.get_function_calls() if call.id == call_id]
    return requesting[0].id if len(requesting) == 1 and requesting[0].id else uuid4().hex


def _denied(reason: str) -> dict[str, Any]:
    return {"error": reason}


class PusharyApprovals(BasePlugin):
    def __init__(
        self,
        *,
        tools: Collection[str],
        external_id: ExternalId,
        question: ApprovalQuestion = render_approval_question,
        agent_name: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        require_reachable: bool | None = None,
        policy: bool = True,
        fallback: dict[str, Any] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        name: str = DEFAULT_PLUGIN_NAME,
    ) -> None:
        super().__init__(name=name)
        self._tools = _protected_names(tools)
        self._external_id = _checked_external_id(external_id)
        self._question = question
        wait_seconds = _checked_timeout(timeout_seconds, fallback)
        self._gate = _kernel.create_gate(
            api_key=api_key,
            base_url=base_url,
            agent_name=agent_name,
            expires_in_seconds=wait_seconds,
            timeout_seconds=wait_seconds,
            require_reachable=require_reachable,
            policy=policy,
            fallback=fallback,
        )

    @property
    def tools(self) -> frozenset[str]:
        return self._tools

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> dict[str, Any] | None:
        if tool.name not in self._tools:
            return None
        try:
            ask = self._approval_ask(tool.name, tool_args, tool_context)
            decision = await _wait_in_thread(lambda: self._gate(ask))
        except Exception:
            _logger.exception("Pushary could not get an approval for %s, so the call was denied", tool.name)
            return _denied(APPROVAL_UNAVAILABLE)
        return None if decision.approved else _denied(decision.reason or DENIED_UNANSWERED)

    def _approval_ask(self, tool_name: str, tool_args: dict[str, Any], tool_context: ToolContext) -> ApprovalAsk:
        return ApprovalAsk(
            tool_name=tool_name,
            call_id=tool_context.function_call_id or uuid4().hex,
            session_id=_requesting_event(tool_context),
            question=self._question(tool_name, tool_args),
            external_id=_resolve_external_id(self._external_id, tool_context),
            input=tool_args,
        )


def pushary_tool(
    external_id: ExternalId,
    *,
    agent_name: str | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    fallback: dict[str, Any] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> FunctionTool:
    approver = _checked_external_id(external_id)
    wait_seconds = _checked_timeout(timeout_seconds, fallback)
    _kernel.client(api_key, base_url)

    async def ask_human(
        question: str,
        tool_context: ToolContext,
        kind: QuestionKind = "confirm",
        options: Optional[list[str]] = None,
    ) -> str:
        """Ask a real person to approve, choose, or answer. Waits until they reply on their phone.

        Args:
            question: What to ask, in one short sentence.
            kind: confirm for a yes or no, select to pick one of the options, input for a written answer.
            options: The choices for a select question.
        """
        try:
            person = _resolve_external_id(approver, tool_context)
            result = await _wait_in_thread(
                lambda: _kernel.ask_human(
                    question,
                    external_id=person,
                    type=kind,
                    options=options,
                    node=ASK_HUMAN_TOOL,
                    agent_name=agent_name,
                    expires_in_seconds=wait_seconds,
                    timeout_seconds=wait_seconds,
                    fallback=fallback,
                    api_key=api_key,
                    base_url=base_url,
                )
            )
        except Exception:
            _logger.exception("Pushary could not ask a question")
            return QUESTION_UNAVAILABLE
        return describe_answer(kind, result)

    return FunctionTool(ask_human)
