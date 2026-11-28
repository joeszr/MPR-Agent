"""Scripted decisions for demo mode.

``MockLLM`` replaces only the "what should the model decide next" step. Tool calls still go
through :class:`rf_copilot.agent.tools.ToolRunner`, so budget reservation, argument
validation, citation assembly and the numeric consistency check are the production ones.
"""

import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rf_copilot.agent.tools import TOOL_NAMES
from .client import LLMReply, Message, ToolCall

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCRIPT = ROOT / 'data' / 'demo' / 'mock_script.yaml'
LAST_JOB_ID = '$last_job_id'


class MockStep(BaseModel):
    """One scripted decision: call a tool, or say something and stop."""

    model_config = ConfigDict(extra='forbid')

    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    say: str | None = None

    @model_validator(mode='after')
    def exactly_one_action(self):
        if (self.tool is None) == (self.say is None):
            raise ValueError("a step must set exactly one of 'tool' or 'say'")
        if self.tool is not None and self.tool not in TOOL_NAMES:
            raise ValueError(f"unknown tool '{self.tool}'; known: {sorted(TOOL_NAMES)}")
        if self.say is not None and self.args:
            raise ValueError("a 'say' step takes no args")
        return self


class MockRule(BaseModel):
    """Keywords that select a script, and the steps to replay."""

    model_config = ConfigDict(extra='forbid')

    match: list[str] = Field(min_length=1)
    steps: list[MockStep] = Field(min_length=1)

    @model_validator(mode='after')
    def ends_with_a_message(self):
        if self.steps[-1].say is None:
            raise ValueError("every step list must end with a 'say' step")
        return self

    def score(self, text: str) -> int:
        """Number of keywords present; higher wins, ties go to the earlier rule."""
        lowered = text.lower()
        return sum(1 for word in self.match if word.lower() in lowered)


class MockScript(BaseModel):
    """A set of keyword rules plus the fallback used when nothing matches."""

    model_config = ConfigDict(extra='forbid')

    version: int = 1
    default: list[MockStep] = Field(min_length=1)
    rules: list[MockRule] = Field(default_factory=list)

    @model_validator(mode='after')
    def default_ends_with_a_message(self):
        if self.default[-1].say is None:
            raise ValueError("the default steps must end with a 'say' step")
        return self

    def select(self, text: str) -> list[MockStep]:
        best = max(self.rules, key=lambda rule: rule.score(text), default=None)
        if best is None or best.score(text) == 0:
            return self.default
        return best.steps


def load_script(path: Path | str | None = None) -> MockScript:
    """Read and validate a script; a broken script must fail at startup, not mid-demo."""
    target = Path(path) if path is not None else DEFAULT_SCRIPT
    if not target.is_absolute() and not target.exists():
        target = ROOT / target
    if not target.exists():
        raise FileNotFoundError(f'mock script not found: {target}')
    payload = yaml.safe_load(target.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'mock script must be a mapping: {target}')
    return MockScript.model_validate(payload)


class MockLLM:
    """Deterministic LLM stand-in: same interface, scripted tool decisions."""

    def __init__(self, script: MockScript, max_turns: int = 12):
        self._script = script
        self._max_turns = max_turns
        self.calls = 0

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        steps, turn = self._plan(messages)
        step = steps[min(turn, len(steps) - 1)]
        self.calls += 1
        if step.say is not None:
            return LLMReply(text=step.say)
        arguments = _resolve(step.args, messages)
        logger.debug('mock decision turn=%s tool=%s', turn, step.tool)
        return LLMReply(tool_calls=[ToolCall(id=f'mock-{turn}-{step.tool}',
                                             name=str(step.tool), arguments=arguments)])


    def _plan(self, messages: list[Message]) -> tuple[list[MockStep], int]:
        """Pick the rule for the current question and how far into it this session is.

        The rule comes from the latest user message. A follow-up with no keyword ("继续")
        resumes the most recent matching question, but only while that script is still
        unfinished (e.g. a submission that returned waiting); otherwise it gets the default.
        The turn counts assistant messages after that question, not the whole history.
        """
        users = [index for index, message in enumerate(messages) if message.role == 'user']
        for position, index in enumerate(reversed(users)):
            text = messages[index].content
            if not any(rule.score(text) for rule in self._script.rules):
                continue
            steps = self._script.select(text)
            turn = sum(1 for message in messages[index + 1:] if message.role == 'assistant')
            if position == 0 or turn < len(steps) - 1:
                return steps, turn
            break
        latest = users[-1] if users else -1
        return self._script.default, sum(
            1 for message in messages[latest + 1:] if message.role == 'assistant')


def _resolve(args: dict[str, Any], messages: list[Message]) -> dict[str, Any]:
    """Replace the `$last_job_id` placeholder with the id returned by the last tool call."""
    if LAST_JOB_ID not in args.values():
        return args
    job_id = _last_job_id(messages)
    return {key: job_id if value == LAST_JOB_ID else value for key, value in args.items()}


def _last_job_id(messages: list[Message]) -> Any:
    # Tool results are always JSON written by ToolRunner.
    for message in reversed(messages):
        if message.role == 'tool':
            payload = json.loads(message.content)
            if isinstance(payload, dict) and payload.get('job_id'):
                return payload['job_id']
    raise ValueError(f'mock script used {LAST_JOB_ID} but no earlier tool result carried '
                     'a job_id')
