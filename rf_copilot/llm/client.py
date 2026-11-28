"""OpenAI-compatible chat completions with tool calls and bounded retries."""

import json
import time
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field

Role = Literal['system', 'user', 'assistant', 'tool']


class LLMError(RuntimeError):
    """A completion failed in a way the caller cannot retry locally."""


class ToolCall(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    model_config = ConfigDict(extra='forbid')

    role: Role
    content: str = ''
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class LLMReply(BaseModel):
    model_config = ConfigDict(extra='forbid')

    text: str = ''
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        """Return one assistant reply for the given conversation."""


class OpenAICompatibleClient:
    """Minimal ``/chat/completions`` client; retries timeouts, 429 and 5xx once."""

    @property
    def model(self) -> str:
        return self._model

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60,
                 max_retries: int = 1, transport: httpx.BaseTransport | None = None,
                 temperature: float = 0.0, max_tokens: int = 1024,
                 extra_body: dict[str, Any] | None = None):
        self._model = model
        self._extra_body = dict(extra_body or {})
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max(0, max_retries)
        self._client = httpx.Client(
            base_url=base_url.rstrip('/'), timeout=timeout_s, transport=transport,
            headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'})

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        payload: dict[str, Any] = {
            'model': self._model,
            'messages': [_message_payload(message) for message in messages],
            # Deterministic decisions and a bounded reply: the budget check relies on
            # max_tokens to bound what one call can cost.
            'temperature': self._temperature,
            'max_tokens': self._max_tokens,
        }
        # Provider-specific fields (e.g. DeepSeek's thinking switch) go first so the
        # conversation and tool list below can never be replaced by configuration.
        payload = {**self._extra_body, **payload}
        if tools:
            payload['tools'] = tools
        response = self._post(payload)
        try:
            body = response.json()
            choice = body['choices'][0]['message']
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f'malformed completion: {response.text[:200]}') from exc
        usage = body.get('usage') or {}
        return LLMReply(
            text=choice.get('content') or '',
            tool_calls=_tool_calls(choice.get('tool_calls') or []),
            input_tokens=usage.get('prompt_tokens'),
            output_tokens=usage.get('completion_tokens'),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> 'OpenAICompatibleClient':
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post('/chat/completions', json=payload)
            except httpx.HTTPError as exc:
                if attempt < self._max_retries:
                    time.sleep(_backoff(attempt))
                    continue
                raise LLMError(f'transport error: {type(exc).__name__}') from exc
            if response.status_code in (401, 403):
                raise LLMError(f'authentication failed: HTTP {response.status_code}')
            transient = response.status_code == 429 or response.status_code >= 500
            if transient and attempt < self._max_retries:
                time.sleep(_backoff(attempt))
                continue
            if response.is_error:
                raise LLMError(
                    f'completion failed: HTTP {response.status_code} {response.text[:200]}')
            return response
        raise LLMError('completion failed after retries')


def _backoff(attempt: int) -> float:
    return min(0.5 * 2 ** attempt, 2.0)


def _message_payload(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {'role': message.role, 'content': message.content}
    if message.tool_calls:
        payload['tool_calls'] = [
            {'id': call.id, 'type': 'function',
             'function': {'name': call.name,
                          'arguments': json.dumps(call.arguments, ensure_ascii=False)}}
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        payload['tool_call_id'] = message.tool_call_id
    return payload


def _tool_calls(items: list[dict[str, Any]]) -> list[ToolCall]:
    calls = []
    for index, item in enumerate(items):
        function = item.get('function') or {}
        raw = function.get('arguments')
        try:
            arguments = json.loads(raw) if isinstance(raw, str) and raw else raw
        except json.JSONDecodeError as exc:
            raise LLMError(f'malformed tool arguments for {function.get("name")!r}: '
                           f'{exc.msg}') from exc
        calls.append(ToolCall(
            id=str(item.get('id') or f'call_{index}'),
            name=str(function.get('name') or ''),
            arguments=arguments if isinstance(arguments, dict) else {},
        ))
    return calls
