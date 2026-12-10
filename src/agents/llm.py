"""LLM provider configuration and client. Kept apart from the investigation logic.

One provider is supported: Groq's OpenAI-compatible chat completions API, asked for a
JSON object (``response_format={"type": "json_object"}``). Requests go through the
standard library (``urllib``), so no SDK dependency is needed; tests pass their own
``Transport``.

Configuration comes only from environment variables; nothing secret is written in code:

* ``AUDITGRAPH_LLM_PROVIDER`` - ``groq`` (the only option for now; the default).
* ``GROQ_API_KEY`` - required. Never logged, never included in errors or ``repr``.
* ``AUDITGRAPH_LLM_MODEL`` - optional, default ``DEFAULT_GROQ_MODEL``.
* ``AUDITGRAPH_LLM_TIMEOUT_SECONDS`` - optional, default 60.

Errors are typed: ``LLMConfigurationError`` (missing or invalid settings),
``LLMProviderError`` (network, HTTP or rate-limit failures, with ``status``) and
``LLMResponseError`` (a provider payload without usable content).
"""

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, Protocol

PROVIDER_ENV: Final = "AUDITGRAPH_LLM_PROVIDER"
GROQ_API_KEY_ENV: Final = "GROQ_API_KEY"
MODEL_ENV: Final = "AUDITGRAPH_LLM_MODEL"
TIMEOUT_ENV: Final = "AUDITGRAPH_LLM_TIMEOUT_SECONDS"

GROQ_PROVIDER: Final = "groq"
GROQ_CHAT_COMPLETIONS_URL: Final = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL: Final = "llama-3.3-70b-versatile"
DEFAULT_TIMEOUT_SECONDS: Final = 60.0
MAX_OUTPUT_TOKENS: Final = 4_096
MAX_RESPONSE_BYTES: Final = 1_000_000


class LLMError(RuntimeError):
    """Base class for LLM failures. Messages never contain credentials."""


class LLMConfigurationError(LLMError):
    pass


class LLMProviderError(LLMError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class LLMResponseError(LLMError):
    pass


class LLMClient(Protocol):
    """What the investigator needs from a provider: one JSON-object completion."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply, expected to be one JSON object, as text."""
        ...


# (url, headers, body, timeout) -> (HTTP status, response body)
Transport = Callable[[str, Mapping[str, str], bytes, float], tuple[int, bytes]]


def urllib_transport(
    url: str, headers: Mapping[str, str], body: bytes, timeout: float
) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise LLMConfigurationError("LLM requests must use https")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https only
            return response.status, response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        return error.code, error.read(MAX_RESPONSE_BYTES + 1)


@dataclass(frozen=True)
class GroqSettings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_GROQ_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise LLMConfigurationError(f"{GROQ_API_KEY_ENV} is empty")
        if not self.model.strip():
            raise LLMConfigurationError("the LLM model name is empty")
        if not 0 < self.timeout_seconds <= 600:
            raise LLMConfigurationError("the LLM timeout must be between 0 and 600 seconds")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> "GroqSettings":
        env = os.environ if environment is None else environment
        api_key = env.get(GROQ_API_KEY_ENV, "")
        if not api_key.strip():
            raise LLMConfigurationError(
                f"{GROQ_API_KEY_ENV} is not set; the AI investigator is unavailable"
            )
        timeout_text = env.get(TIMEOUT_ENV, "").strip()
        try:
            timeout = float(timeout_text) if timeout_text else DEFAULT_TIMEOUT_SECONDS
        except ValueError as error:
            raise LLMConfigurationError(f"{TIMEOUT_ENV} must be a number of seconds") from error
        return cls(
            api_key=api_key.strip(),
            model=env.get(MODEL_ENV, "").strip() or DEFAULT_GROQ_MODEL,
            timeout_seconds=timeout,
        )


class GroqClient:
    """Groq chat completions in JSON-object mode, at temperature 0."""

    provider = GROQ_PROVIDER

    def __init__(self, settings: GroqSettings, transport: Transport = urllib_transport) -> None:
        self._settings = settings
        self._transport = transport

    @property
    def model(self) -> str:
        return self._settings.model

    def __repr__(self) -> str:
        return f"GroqClient(model={self.model!r})"

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        body = json.dumps(
            {
                "model": self._settings.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "response_format": {"type": "json_object"},
            }
        ).encode()
        headers = {
            "Authorization": f"Bearer {self._settings.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            status, payload = self._transport(
                GROQ_CHAT_COMPLETIONS_URL, headers, body, self._settings.timeout_seconds
            )
        except LLMError:
            raise
        except (OSError, TimeoutError) as error:
            raise LLMProviderError(
                f"could not reach the {self.provider} API ({type(error).__name__})"
            ) from error
        if len(payload) > MAX_RESPONSE_BYTES:
            raise LLMResponseError(
                f"the {self.provider} response exceeded {MAX_RESPONSE_BYTES} bytes"
            )
        if status != 200:
            raise LLMProviderError(_http_error_message(self.provider, status), status)
        return _message_content(self.provider, payload)


def _http_error_message(provider: str, status: int) -> str:
    if status in (401, 403):
        return f"the {provider} API rejected the credentials (HTTP {status})"
    if status == 429:
        return f"the {provider} API rate limit was reached (HTTP 429); try again later"
    if status >= 500:
        return f"the {provider} API failed (HTTP {status})"
    return f"the {provider} API refused the request (HTTP {status})"


def _message_content(provider: str, payload: bytes) -> str:
    try:
        data = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LLMResponseError(f"the {provider} API returned a non-JSON payload") from error
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMResponseError(f"the {provider} API returned no message content") from error
    if choice.get("finish_reason") == "length":
        raise LLMResponseError(f"the {provider} reply was cut off at the token limit")
    if not isinstance(content, str) or not content.strip():
        raise LLMResponseError(f"the {provider} API returned an empty message")
    return content


def client_from_environment(environment: Mapping[str, str] | None = None) -> LLMClient:
    """The configured provider's client. Raises ``LLMConfigurationError`` if unusable."""
    env = os.environ if environment is None else environment
    provider = env.get(PROVIDER_ENV, GROQ_PROVIDER).strip().lower() or GROQ_PROVIDER
    if provider != GROQ_PROVIDER:
        raise LLMConfigurationError(
            f"unsupported LLM provider {provider!r}; supported: {GROQ_PROVIDER}"
        )
    return GroqClient(GroqSettings.from_environment(env))
