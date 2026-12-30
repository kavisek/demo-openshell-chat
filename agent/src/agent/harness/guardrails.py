"""NeMo Guardrails: checks a turn's message and answer, for any harness.

`HarnessRunner` calls a `Guard` around a run when the panel's `guardrails` parameter is
on. The policy is in guardrails.yml. A check that can't run raises `GuardrailError`, so a
turn never continues unchecked.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from agent.events import USAGE_FIELDS, usage_from_langchain
from agent.harness.base import RunParams
from agent.harness.drivers import CrusoeModel

Stage = Literal["input", "output"]

REFUSALS: dict[Stage, str] = {
    "input": "NeMo Guardrails blocked this message, so it wasn't sent to the agent.",
    "output": "NeMo Guardrails blocked the agent's answer.",
}

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Verdict:
    blocked: bool
    usage: dict[str, int] = field(default_factory=dict)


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
        # The IORails engine doesn't accept a LangChain model.
        self._rails = Guardrails(config, llm=LangChainLLMAdapter(llm), use_iorails=False)

    async def check(self, stage: Stage, message: str, answer: str = "") -> Verdict:
        from langchain_core.callbacks import get_usage_metadata_callback
        from nemoguardrails.rails.llm.options import RailStatus, RailType

        messages = [{"role": "user", "content": message}]
        if stage == "output":
            messages.append({"role": "assistant", "content": answer})
        try:
            with get_usage_metadata_callback() as used:
                result = await self._rails.check_async(messages, [RailType(stage)])
        except Exception as error:
            log.exception("The %s guardrail failed.", stage)
            raise GuardrailError(stage, error) from error
        finally:
            # The engine caches every conversation it sees, and each check is standalone.
            self._rails.events_history_cache.clear()
        usage: dict[str, Any] = dict.fromkeys(USAGE_FIELDS, 0)
        for metadata in used.usage_metadata.values():
            for key, value in usage_from_langchain(metadata).items():
                usage[key] += value
        return Verdict(blocked=result.status == RailStatus.BLOCKED, usage=usage)
