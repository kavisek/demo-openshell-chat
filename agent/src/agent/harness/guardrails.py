"""NeMo Guardrails: checks a turn's message and answer, for any harness.

`HarnessRunner` calls a `Guard` around a run when the panel's `guardrails` parameter is
on. The policy is in guardrails.yml. A check that can't run raises `GuardrailError`, so a
turn never continues unchecked.
"""

from __future__ import annotations

import logging
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook

from agent.events import USAGE_FIELDS, usage_from_langchain
from agent.harness.base import RunParams
from agent.harness.drivers import CrusoeModel

Stage = Literal["input", "output"]

REFUSALS: dict[Stage, str] = {
    "input": "NeMo Guardrails blocked this message, so it wasn't sent to the agent.",
    "output": "NeMo Guardrails blocked the agent's answer.",
}

log = logging.getLogger(__name__)


class _CheckRecorder(UsageMetadataCallbackHandler):
    """Keeps the token usage and the last reply of one check's LLM calls."""

    reply = ""

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        super().on_llm_end(response, **kwargs)
        if response.generations and response.generations[0]:
            self.reply = response.generations[0][0].text


# LangChain adds this context's recorder to every LLM call. NeMo Guardrails has its own
# record of calls, explain(), but every request shares it, so panels could mix.
_recorder: ContextVar[_CheckRecorder | None] = ContextVar("guardrail_recorder", default=None)
register_configure_hook(_recorder, inheritable=True)


@dataclass(frozen=True)
class Verdict:
    """One check's result. `rails` are the rails set up for the stage, and `rail` is the
    one that blocked, or None. `reason` names the rule that the model says was broken."""

    blocked: bool
    rail: str | None = None
    rails: tuple[str, ...] = ()
    reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


def rule_names(prompt: str) -> dict[int, str]:
    """The numbered rules of a guardrails.yml prompt, such as "4. Prompt injection: ..."."""
    return {int(n): name for n, name in re.findall(r"^\s*(\d+)\. ([^:\n]+):", prompt, re.M)}


def broken_rule(reply: str, rules: dict[int, str]) -> str | None:
    """The rule a check's reply names, as in "Yes 4". It never returns the reply's own
    text, which could repeat what was blocked."""
    number = re.search(r"\d+", reply)
    return rules.get(int(number[0])) if number else None


class GuardrailError(Exception):
    """A check couldn't run."""

    def __init__(self, stage: Stage, cause: BaseException) -> None:
        while cause.__cause__ is not None:
            cause = cause.__cause__
        subject = "message" if stage == "input" else "answer"
        super().__init__(f"Guardrails couldn't check the {subject}, so the turn stopped "
                         f"({type(cause).__name__}).")


class Guard(Protocol):
    """Checks a user message, or an answer to it."""

    async def check(self, stage: Stage, message: str, answer: str = "") -> Verdict: ...


class NemoGuard:
    """Runs guardrails.yml's rails on a Crusoe model."""

    def __init__(self, model: CrusoeModel, policy: Path) -> None:
        # NeMo Guardrails reports usage to NVIDIA unless told not to.
        os.environ.setdefault("NEMO_GUARDRAILS_NO_USAGE_STATS", "1")
        from nemoguardrails import Guardrails, RailsConfig
        from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter

        llm = model.langchain(RunParams(temperature=0, thinking=False))
        config = RailsConfig.from_content(yaml_content=policy.read_text())
        self._names: dict[Stage, tuple[str, ...]] = {
            "input": tuple(config.rails.input.flows), "output": tuple(config.rails.output.flows)}
        prompts = {p.task: p.content or "" for p in config.prompts or []}
        self._rules: dict[Stage, dict[int, str]] = {
            "input": rule_names(prompts.get("self_check_input", "")),
            "output": rule_names(prompts.get("self_check_output", ""))}
        # The IORails engine doesn't accept a LangChain model.
        self._rails = Guardrails(config, llm=LangChainLLMAdapter(llm), use_iorails=False)

    async def check(self, stage: Stage, message: str, answer: str = "") -> Verdict:
        from nemoguardrails.rails.llm.options import RailStatus, RailType

        messages = [{"role": "user", "content": message}]
        if stage == "output":
            messages.append({"role": "assistant", "content": answer})
        recorder = _CheckRecorder()
        token = _recorder.set(recorder)
        try:
            result = await self._rails.check_async(messages, [RailType(stage)])
        except Exception as error:
            log.exception("The %s guardrail failed.", stage)
            raise GuardrailError(stage, error) from error
        finally:
            _recorder.reset(token)
            # The engine caches every conversation it sees, and each check is standalone.
            self._rails.events_history_cache.clear()
        usage: dict[str, Any] = dict.fromkeys(USAGE_FIELDS, 0)
        for metadata in recorder.usage_metadata.values():
            for key, value in usage_from_langchain(metadata).items():
                usage[key] += value
        blocked = result.status == RailStatus.BLOCKED
        reason = broken_rule(recorder.reply, self._rules[stage]) if blocked else None
        return Verdict(blocked=blocked, rail=result.rail, rails=self._names[stage],
                       reason=reason, usage=usage)
