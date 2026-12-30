"""The NeMo Agent Toolkit adapter: runs workflow.yml's `tool_calling_agent`."""

from __future__ import annotations

from typing import Any

from nat.data_models.api_server import ChatRequest
from nat.data_models.intermediate_step import IntermediateStep

from agent.crusoe import REQUEST_PARAMS
from agent.events import RunTracker, StepTranslator
from agent.harness.base import Emit, HarnessId, StepLimitReached, Turn
from agent.harness.drivers import package_version
from agent.harness.prompts import TOOLS


class NatHarness:
    """NAT builds the workflow's LLM and tools once, at startup, so this adapter can't
    take drivers per turn. The model reads the panel's temperature, output cap, and
    thinking setting from the request-scoped REQUEST_PARAMS. The step limit stays
    workflow.yml's max_iterations."""

    id: HarnessId = "nat"

    def __init__(self, sessions: Any) -> None:
        self._sessions = sessions

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "name": "NeMo Agent Toolkit", "agent": "tool_calling_agent",
                "version": package_version("nvidia-nat"), "max_steps": "workflow.yml",
                "tools": TOOLS}

    async def run(self, turn: Turn, tracker: RunTracker, emit: Emit) -> str:
        token = REQUEST_PARAMS.set(turn.params.model_dump(  # type: ignore[arg-type]
            include={"temperature", "max_tokens", "thinking"}))
        try:
            return await self._run(turn, tracker, emit)
        finally:
            # Later calls in this task, such as a guardrail check, have their own settings.
            REQUEST_PARAMS.reset(token)

    async def _run(self, turn: Turn, tracker: RunTracker, emit: Emit) -> str:
        translator = StepTranslator(tracker)
        # Whether the last LLM call asked for tools that haven't run.
        waiting = False
        request = ChatRequest.model_validate({"messages": turn.messages})
        async with self._sessions.session(conversation_id=turn.chat_id) as session:
            async with session.run(request) as runner:
                def on_step(step: IntermediateStep) -> None:
                    nonlocal waiting
                    for event in translator.translate(step):
                        if event["type"] == "llm_end":
                            waiting = bool(event["tool_calls"])
                        elif event["type"] == "tool_start":
                            waiting = False
                        emit(event)

                runner.context.intermediate_step_manager.subscribe(on_step)
                answer: str = await runner.result(to_type=str)
        if waiting:
            # At max_iterations, NAT returns an apology as if it were the model's answer.
            limit = getattr(self._sessions.config.workflow, "max_iterations", None)
            raise StepLimitReached(
                f"Stopped at the step limit ({limit} rounds of tool calls) before the model "
                "answered. Raise max_iterations in workflow.yml, or ask a narrower question.")
        return answer
