"""Runs the real NAT workflow against a local mock model.

The other tests replace NAT with a fake, so they can't catch a change in what NAT does at
its step limit, with a long history, or when a tool fails.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from nat.runtime.loader import load_workflow

from agent import plugins
from agent.config import Settings
from agent.harness import HarnessRunner, Turn, build_runner
from agent.sandboxes import SandboxManager
from tests.conftest import FakeSandboxClient, a_turn

AGENT = Path(__file__).parent.parent


class MockModel:
    """An OpenAI-compatible model whose reply depends on the user's message. It records
    every request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                model.requests.append(body)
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
        user = [m["content"] for m in messages if m["role"] == "user"][-1]
        used_tool = messages[-1]["role"] == "tool"
        if "LOOP" in user or ("TOOL" in user and not used_tool):
            call = {"index": 0, "id": f"c{len(messages)}", "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "ls"}'}}
            return {"role": "assistant", "content": "", "tool_calls": [call]}, "tool_calls"
        return {"role": "assistant", "content": "good answer"}, "stop"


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
            yield build_runner(sessions, sessions.config.llms["model"], lambda: manager, Settings())

    def go(*turns: Turn, harness: str = "nat") -> list[list[dict[str, Any]]]:
        async def main() -> list[list[dict[str, Any]]]:
            async def one(r: HarnessRunner, turn: Turn) -> list[dict[str, Any]]:
                return [e async for e in r.stream(harness, turn)]
            async with runner() as r:
                return list(await asyncio.gather(*(one(r, t) for t in turns)))
        return asyncio.run(main())

    return go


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
