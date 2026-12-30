"""The Google ADK adapter: an `LlmAgent` run by an ADK `Runner`, with the model
called through LiteLLM."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from agent.events import RunTracker, usage_from_adk
from agent.harness.base import Emit, HarnessId, Turn
from agent.harness.drivers import CrusoeModel, SandboxShell, clip, package_version
from agent.harness.prompts import SHELL_DOC, SYSTEM_PROMPT, TOOLS, WEB_SEARCH_DOC

APP = "chat"
USER = "chat"

# Runs a turn: (agent, session_service, session_id, message, max_llm_calls) -> events.
RunFn = Callable[[Any, Any, str, Any, int], AsyncIterator[Any]]


def run_agent(agent: Any, sessions: Any, session_id: str, message: Any,
              max_llm_calls: int) -> AsyncIterator[Any]:
    from google.adk.agents.run_config import RunConfig, StreamingMode  # type: ignore[attr-defined]
    from google.adk.runners import Runner

    runner = Runner(agent=agent, app_name=APP, session_service=sessions)
    events: AsyncIterator[Any] = runner.run_async(
        user_id=USER, session_id=session_id, new_message=message,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE, max_llm_calls=max_llm_calls))
    return events


class AdkHarness:
    id: HarnessId = "adk"

    def __init__(self, model: CrusoeModel, shell: SandboxShell,
                 run: RunFn = run_agent) -> None:
        self._model = model
        self._shell = shell
        self._run = run

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "name": "Google ADK", "agent": "LlmAgent",
                "version": package_version("google-adk"), "max_steps": "param",
                "tools": TOOLS}

    async def run(self, turn: Turn, tracker: RunTracker, emit: Emit) -> str:
        from google.adk.agents import LlmAgent
        from google.adk.events import Event as AdkEvent
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        async def shell(command: str) -> str:
            return await self._shell.run(turn.chat_id, command)

        async def web_search(query: str) -> str:
            return await self._shell.web_search(turn.chat_id, query)

        shell.__doc__ = SHELL_DOC
        web_search.__doc__ = WEB_SEARCH_DOC
        model_name = self._model.model_name
        call: int | None = None

        def start_call() -> int:
            nonlocal call
            if call is None:
                call, event = tracker.llm_start(model_name)
                emit(event)
            return call

        def before_model(callback_context: Any, llm_request: Any) -> None:
            # ADK's first event arrives with the first token, which would leave the wait
            # for the model out of the call's time. ADK also runs this callback just
            # before it stops at the step limit, when no call follows.
            if tracker.llm_calls < turn.params.max_steps:
                start_call()

        agent = LlmAgent(name="chat", model=self._model.litellm(turn.params),
                         instruction=SYSTEM_PROMPT, tools=[shell, web_search],
                         before_model_callback=before_model)

        # ADK keeps history in a session. The UI sends the whole conversation each
        # turn, so replay the earlier turns into a fresh in-memory session.
        sessions = InMemorySessionService()
        session = await sessions.create_session(app_name=APP, user_id=USER)
        *history, last = turn.messages
        for m in history:
            role = "user" if m["role"] == "user" else "model"
            await sessions.append_event(session, AdkEvent(
                author="user" if role == "user" else agent.name,
                content=types.Content(role=role, parts=[types.Part(text=m["content"])])))
        message = types.Content(role="user", parts=[types.Part(text=last["content"])])

        answer = ""
        async for ev in self._run(agent, sessions, session.id, message, turn.params.max_steps):
            parts = ev.content.parts if ev.content and ev.content.parts else []
            responses = [p.function_response for p in parts if p.function_response]
            if responses:
                for r in responses:
                    result = (r.response or {}).get("result", r.response)
                    text = result if isinstance(result, str) else str(result)
                    emit(tracker.tool_end(r.id or r.name or "tool", r.name or "tool",
                                          clip(text, self._shell.max_output_chars)))
                continue
            if call is None and getattr(ev, "error_code", None):
                continue  # ADK reports the step limit as an event, and then raises it.
            current = start_call()
            if ev.partial:
                for p in parts:
                    if p.text:
                        emit({"type": "thinking" if p.thought else "token", "call": current,
                              "delta": p.text})
                continue
            # The non-partial event closes the LLM call with its full text and usage.
            function_calls = [p.function_call for p in parts if p.function_call]
            emit(tracker.llm_end(current, model_name, usage_from_adk(ev.usage_metadata),
                                 [{"name": fc.name, "args": fc.args or {}}
                                  for fc in function_calls]))
            call = None
            for fc in function_calls:
                emit(tracker.tool_start(fc.id or fc.name or "tool", fc.name or "tool",
                                        dict(fc.args or {})))
            if not function_calls:
                answer = "".join(p.text or "" for p in parts if not p.thought) or answer
        return answer
