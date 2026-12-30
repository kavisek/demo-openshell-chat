"""The orchestrator: holds the harness adapters and owns one turn's lifecycle."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Iterable
from typing import Any

from agent.config import Settings
from agent.events import Event, RunTracker
from agent.harness.adk import AdkHarness
from agent.harness.base import Emit, Harness, StepLimitReached, Turn
from agent.harness.deep_agents import DeepAgentsHarness
from agent.harness.drivers import CrusoeModel, SandboxShell
from agent.harness.guardrails import REFUSALS, Guard, GuardrailError, NemoGuard, Stage
from agent.harness.nat import NatHarness
from agent.harness.strands import StrandsHarness
from agent.sandboxes import SandboxManager

# Harness errors that mean the run hit its step limit, by class name: Google ADK raises
# LlmCallsLimitExceededError.
_STEP_LIMIT_ERRORS = {"LlmCallsLimitExceededError"}


log = logging.getLogger(__name__)


def step_limit_detail(max_steps: int) -> str:
    return (f"Stopped at the step limit ({max_steps} LLM calls) before the model answered. "
            "Raise Steps in the panel's settings, or ask a narrower question.")


class HarnessRunner:
    """Streams one turn of any harness as events, ending with `final` or `error`.

    It has no harness logic of its own. It picks the adapter, gives it a fresh
    tracker, relays its events, and makes sure the run stops when the client goes
    away.

    When a turn has guardrails on, it also checks the message before the run and the
    answer after it. Until the answer passes, it holds back the model's text."""

    def __init__(self, harnesses: Iterable[Harness],
                 tracker: Callable[[], RunTracker] = RunTracker,
                 guard: Guard | None = None) -> None:
        self._harnesses: dict[str, Harness] = {h.id: h for h in harnesses}
        self._tracker = tracker
        self._guard = guard

    def describe(self) -> list[dict[str, Any]]:
        return [h.describe() for h in self._harnesses.values()]

    def __contains__(self, harness_id: str) -> bool:
        return harness_id in self._harnesses

    @property
    def has_guardrails(self) -> bool:
        return self._guard is not None

    async def _allowed(self, stage: Stage, turn: Turn, tracker: RunTracker, emit: Emit,
                       answer: str = "") -> bool:
        """Checks one side of a turn. If it's blocked, ends the turn with a refusal."""
        if self._guard is None:
            raise RuntimeError("Guardrails aren't available.")
        emit(tracker.guardrail_start(stage))
        verdict = await self._guard.check(stage, turn.messages[-1]["content"], answer)
        emit(tracker.guardrail_end(stage, verdict.blocked, verdict.usage, verdict.rail,
                                   verdict.rails, verdict.reason))
        if verdict.blocked:
            emit({"type": "final", "content": REFUSALS[stage], **tracker.summary()})
        return not verdict.blocked

    async def stream(self, harness_id: str, turn: Turn,
                     start: dict[str, Any] | None = None) -> AsyncIterator[Event]:
        harness = self._harnesses[harness_id]
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Event | None] = asyncio.Queue()
        tracker = self._tracker()

        def emit(event: Event) -> None:
            # Frameworks can emit from callback threads, so hop onto the loop.
            loop.call_soon_threadsafe(queue.put_nowait, event)

        guarded = turn.params.guardrails
        held: list[Event] = []

        def emit_guarded(event: Event) -> None:
            # `final` repeats the answer, so its tokens don't need to be kept.
            if event["type"] == "thinking":
                held.append(event)
            elif event["type"] != "token":
                emit(event)

        async def work() -> None:
            try:
                if guarded and not await self._allowed("input", turn, tracker, emit):
                    return
                answer = await harness.run(turn, tracker, emit_guarded if guarded else emit)
                if not answer.strip() and tracker.llm_calls >= turn.params.max_steps:
                    # Some harnesses end quietly at the limit, with no answer.
                    emit({"type": "error", "detail": step_limit_detail(turn.params.max_steps),
                          **tracker.summary()})
                else:
                    if guarded and answer.strip():
                        if not await self._allowed("output", turn, tracker, emit, answer):
                            return
                        for event in held:
                            emit(event)
                    emit({"type": "final", "content": answer, **tracker.summary()})
            except Exception as error:
                if isinstance(error, (StepLimitReached, GuardrailError)):
                    detail = str(error)
                elif type(error).__name__ in _STEP_LIMIT_ERRORS:
                    detail = step_limit_detail(turn.params.max_steps)
                elif guarded:
                    # An error can quote the model's unchecked text, as NAT's does when
                    # the output is cut off.
                    log.exception("A guarded run failed.")
                    detail = (f"{type(error).__name__}: the details are in the agent's log, "
                              "because Guardrails hasn't checked them.")
                else:
                    detail = f"{type(error).__name__}: {error}"
                emit({"type": "error", "detail": detail, **tracker.summary()})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(work())
        try:
            yield {"type": "run_start", "run_id": uuid.uuid4().hex, "chat_id": turn.chat_id,
                   "harness": harness_id, "params": turn.params.model_dump(), **(start or {})}
            while (event := await queue.get()) is not None:
                yield event
        finally:
            # Deterministic cleanup: a closed stream cancels the run.
            if not task.done():
                task.cancel()


def build_runner(sessions: Any, llm: Any, manager: Callable[[], SandboxManager],
                 settings: Settings) -> HarnessRunner:
    """The composition root: wires the real drivers into every adapter."""
    shell = SandboxShell(manager, settings.shell_timeout_seconds,
                         settings.shell_max_output_chars)
    harnesses: list[Harness] = [NatHarness(sessions)]
    guard: Guard | None = None
    if getattr(llm, "type", None) == "crusoe":
        model = CrusoeModel.from_nat(llm)
        harnesses += [DeepAgentsHarness(model, shell), AdkHarness(model, shell),
                      StrandsHarness(model, shell)]
        if model.api_key:
            guard = NemoGuard(model, settings.guardrails_file)
    return HarnessRunner(harnesses, guard=guard)
