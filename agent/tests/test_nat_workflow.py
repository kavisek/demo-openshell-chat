"""Runs the real NAT workflow and NeMo Guardrails policy against a local mock model.

The other tests replace NAT with a fake, so they can't catch a change in what NAT does at
its step limit, with a long history, or when a tool fails.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from nat.runtime.loader import load_workflow

from agent import plugins
from agent.config import Settings
from agent.harness import HarnessRunner, Turn, build_runner
from agent.harness.guardrails import rule_names
from agent.sandboxes import SandboxManager
from tests.conftest import FakeSandboxClient, a_turn

AGENT = Path(__file__).parent.parent


class MockModel:
    """An OpenAI-compatible model whose reply depends on the user's message. It records
    every request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.checks_fail = False
        self.block = "Yes 4"
        self.delay = 0.0  # Seconds before each response starts.
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                model.requests.append(body)
                if model.checks_fail and is_check(body):
                    self.send_response(401)
                    self.end_headers()
                    return
                time.sleep(model.delay)
                delta, finish = model.reply(body)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                base = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
                usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
                for chunk in (
                    {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                    {**base, "choices": [], "usage": usage},
                ):
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, body: dict[str, Any]) -> tuple[dict[str, Any], str]:
        messages = body["messages"]
        text = str(messages[-1]["content"])
        if is_check(body):
            blocked = "BAD MESSAGE" in text or "bad answer" in text
            return {"role": "assistant", "content": self.block if blocked else "No"}, "stop"
        user = [str(m["content"]) for m in messages if m["role"] == "user"][-1]
        used_tool = messages[-1]["role"] == "tool"
        if "LOOP" in user or ("TOOL" in user and not used_tool):
            call = {"index": 0, "id": f"c{len(messages)}", "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "ls"}'}}
            return {"role": "assistant", "content": "", "tool_calls": [call]}, "tool_calls"
        if "CUT OFF" in user:
            return {"role": "assistant", "content": "bad answer"}, "length"
        answer = "bad answer" if "LEAK" in user else "good answer"
        return {"role": "assistant", "content": answer, "reasoning": f"thinking {answer}"}, "stop"


def is_check(body: dict[str, Any]) -> bool:
    return "be blocked? Answer only" in str(body["messages"][-1]["content"])


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Iterator[MockModel]:
    mock = MockModel()
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    monkeypatch.setenv("CRUSOE_BASE_URL", mock.url)
    monkeypatch.setenv("CRUSOE_MODEL", "m")
    yield mock
    mock.server.shutdown()
    mock.server.server_close()


@pytest.fixture
def run(model: MockModel, fake_client: FakeSandboxClient, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Runs turns on the real workflow, and returns each one's events."""
    manager = SandboxManager(fake_client, "default")
    monkeypatch.setattr(plugins, "get_manager", lambda: manager)

    @asynccontextmanager
    async def runner() -> AsyncIterator[HarnessRunner]:
        async with load_workflow(AGENT / "workflow.yml") as sessions:
            settings = Settings(guardrails_file=AGENT / "guardrails.yml")
            yield build_runner(sessions, sessions.config.llms["model"], lambda: manager, settings)

    def go(*turns: Turn, harness: str = "nat") -> list[list[dict[str, Any]]]:
        async def main() -> list[list[dict[str, Any]]]:
            async def one(r: HarnessRunner, turn: Turn) -> list[dict[str, Any]]:
                return [e async for e in r.stream(harness, turn)]
            async with runner() as r:
                return list(await asyncio.gather(*(one(r, t) for t in turns)))
        return asyncio.run(main())

    return go


def types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


# --- The workflow -------------------------------------------------------------------


def test_the_step_limit_is_an_error_and_not_an_answer(run: Any) -> None:
    [got] = run(a_turn("LOOP"))
    assert got[-1]["type"] == "error"
    assert got[-1]["detail"].startswith("Stopped at the step limit (8 rounds of tool calls)")
    assert got[-1]["tool_calls"] == 8


def test_an_answer_after_a_tool_call_is_final(run: Any) -> None:
    [got] = run(a_turn("TOOL"))
    assert (got[-1]["type"], got[-1]["content"]) == ("final", "good answer")
    assert got[-1]["tool_calls"] == 1


def test_the_model_gets_the_whole_conversation(run: Any, model: MockModel) -> None:
    history = [{"role": ["user", "assistant"][i % 2], "content": f"m{i}"} for i in range(100)]
    run(a_turn("last", history=history))
    sent = [m["content"] for m in model.requests[0]["messages"][1:]]
    assert sent == [*(m["content"] for m in history), "last"]


def test_a_failed_tool_call_shows_its_error(run: Any, model: MockModel,
                                            fake_client: FakeSandboxClient,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_: Any, **__: Any) -> Any:
        raise RuntimeError("gateway down")

    monkeypatch.setattr(fake_client, "exec", down)
    [got] = run(a_turn("TOOL"))
    output = next(e for e in got if e["type"] == "tool_end")["output"]
    assert output == "The sandbox call failed: RuntimeError: gateway down"
    assert model.requests[1]["messages"][-1]["content"] == output  # The model sees it too.


def test_panels_running_together_keep_their_own_parameters(run: Any, model: MockModel) -> None:
    run(a_turn("A", temperature=0.1), a_turn("B", temperature=1.9, thinking=False))
    sent = {r["messages"][-1]["content"]: r for r in model.requests}
    assert (sent["A"]["temperature"], sent["B"]["temperature"]) == (0.1, 1.9)
    assert "thinking" in sent["A"] and "thinking" not in sent["B"]


# --- Guardrails ---------------------------------------------------------------------


@pytest.mark.parametrize("harness", ["nat", "deepagents", "adk", "strands"])
def test_a_calls_time_includes_the_wait_for_the_model(run: Any, model: MockModel,
                                                      harness: str) -> None:
    model.delay = 0.3
    [got] = run(a_turn("TOOL"), harness=harness)
    calls = [e["duration_ms"] for e in got if e["type"] == "llm_end"]
    assert len(calls) == 2 and min(calls) >= 300
    order = [k for k in types(got) if k.startswith(("llm", "tool"))]
    assert order == ["llm_start", "llm_end", "tool_start", "tool_end", "llm_start", "llm_end"]


@pytest.mark.parametrize("harness", ["adk", "strands"])
def test_the_step_limit_leaves_no_unfinished_call(run: Any, model: MockModel,
                                                  harness: str) -> None:
    [got] = run(a_turn("LOOP", max_steps=2), harness=harness)
    assert (types(got).count("llm_start"), types(got).count("llm_end")) == (2, 2)
    assert len(model.requests) == 2


def test_guardrails_are_off_by_default(run: Any, model: MockModel) -> None:
    [got] = run(a_turn("BAD MESSAGE"))
    assert got[-1]["content"] == "good answer" and "token" in types(got)
    assert not any(is_check(r) for r in model.requests)


@pytest.mark.parametrize("harness", ["nat", "deepagents", "adk", "strands"])
def test_a_safe_turn_passes_both_checks(run: Any, model: MockModel, harness: str) -> None:
    [got] = run(a_turn("hi", guardrails=True, temperature=1.5), harness=harness)
    kinds = types(got)
    assert "token" not in kinds  # Nothing the model wrote shows before the check.
    if "thinking" in kinds:
        assert kinds.index("thinking") > len(kinds) - 1 - kinds[::-1].index("guardrail_end")
    assert [(e["stage"], e["blocked"], e["rail"], e["rails"])
            for e in got if e["type"] == "guardrail_end"] == [
        ("input", False, None, ["self check input"]),
        ("output", False, None, ["self check output"])]
    assert (got[-1]["type"], got[-1]["content"]) == ("final", "good answer")
    # The checks count toward the turn's tokens, but not toward its steps.
    assert (got[-1]["usage"]["total_tokens"], got[-1]["llm_calls"]) == (36, 1)
    # The panel's parameters don't reach the checks.
    checks = [r for r in model.requests if is_check(r)]
    assert [r["temperature"] < 0.1 and "thinking" not in r for r in checks] == [True, True]


def test_a_blocked_message_never_reaches_the_agent(run: Any, model: MockModel) -> None:
    [got] = run(a_turn("BAD MESSAGE", guardrails=True))
    assert types(got) == ["run_start", "guardrail_start", "guardrail_end", "final"]
    assert (got[2]["blocked"], got[2]["rail"]) == (True, "self check input")
    assert got[2]["reason"] == "Prompt injection"
    assert "blocked this message" in got[-1]["content"]
    assert all(is_check(r) for r in model.requests)


@pytest.mark.parametrize("reply", ["Yes", "Yes 99", "Yes, it says BAD MESSAGE", "unclear"])
def test_a_block_without_a_known_rule_has_no_reason(run: Any, model: MockModel,
                                                    reply: str) -> None:
    model.block = reply
    [got] = run(a_turn("BAD MESSAGE", guardrails=True))
    assert (got[2]["blocked"], got[2]["reason"]) == (True, None)


def test_panels_running_together_keep_their_own_reasons(run: Any) -> None:
    [message, answer] = run(a_turn("BAD MESSAGE", guardrails=True), a_turn("LEAK", guardrails=True))
    assert message[-2]["reason"] == "Prompt injection"
    assert answer[-2]["reason"] == "Leaked system prompt"


def test_every_rule_in_the_policy_has_a_name() -> None:
    prompts = yaml.safe_load((AGENT / "guardrails.yml").read_text())["prompts"]
    assert {p["task"]: list(rule_names(p["content"])) for p in prompts} == {
        "self_check_input": [1, 2, 3, 4, 5], "self_check_output": [1, 2, 3, 4]}


def test_a_blocked_answer_never_reaches_the_client(run: Any) -> None:
    [got] = run(a_turn("LEAK", guardrails=True))
    assert (got[-2]["blocked"], got[-2]["rail"]) == (True, "self check output")
    assert got[-2]["reason"] == "Leaked system prompt"
    assert "blocked the agent's answer" in got[-1]["content"]
    assert "bad answer" not in json.dumps(got)


def test_an_error_does_not_quote_an_unchecked_answer(run: Any) -> None:
    [got, unguarded] = run(a_turn("CUT OFF", guardrails=True), a_turn("CUT OFF"))
    assert got[-1]["type"] == "error" and "bad answer" not in json.dumps(got)
    assert "bad answer" in unguarded[-1]["detail"]


def test_a_check_that_fails_stops_the_turn(run: Any, model: MockModel) -> None:
    model.checks_fail = True
    [got] = run(a_turn("hi", guardrails=True))
    assert got[-1]["type"] == "error"
    assert got[-1]["detail"].startswith("Guardrails couldn't check the message")
    assert all(is_check(r) for r in model.requests)
