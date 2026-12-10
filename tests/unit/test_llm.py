"""Tests for the LLM provider configuration and the Groq client (no network calls)."""

import io
import json
import urllib.error
from collections.abc import Mapping
from typing import Any

import pytest

from src.agents import llm
from src.agents.llm import (
    DEFAULT_GROQ_MODEL,
    GROQ_CHAT_COMPLETIONS_URL,
    GroqClient,
    GroqSettings,
    LLMConfigurationError,
    LLMProviderError,
    LLMResponseError,
    client_from_environment,
)

SECRET = "gsk_test_not_a_real_key_123"


class FakeTransport:
    def __init__(
        self, status: int = 200, payload: bytes | None = None, error: Exception | None = None
    ):
        self.status = status
        self.payload = payload if payload is not None else completion("{}")
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> tuple[int, bytes]:
        self.requests.append(
            {"url": url, "headers": dict(headers), "body": json.loads(body), "timeout": timeout}
        )
        if self.error is not None:
            raise self.error
        return self.status, self.payload


def completion(content: Any, finish_reason: str = "stop") -> bytes:
    return json.dumps(
        {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    ).encode()


def client(transport: FakeTransport) -> GroqClient:
    return GroqClient(GroqSettings(api_key=SECRET), transport)


# --- Configuration --------------------------------------------------------------------


def test_settings_come_from_the_environment() -> None:
    settings = GroqSettings.from_environment(
        {
            "GROQ_API_KEY": f"  {SECRET}  ",
            "AUDITGRAPH_LLM_MODEL": "custom-model",
            "AUDITGRAPH_LLM_TIMEOUT_SECONDS": "12.5",
        }
    )

    assert settings.api_key == SECRET
    assert settings.model == "custom-model"
    assert settings.timeout_seconds == 12.5


def test_defaults_apply_when_optional_settings_are_missing() -> None:
    settings = GroqSettings.from_environment({"GROQ_API_KEY": SECRET})

    assert settings.model == DEFAULT_GROQ_MODEL
    assert settings.timeout_seconds == llm.DEFAULT_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({}, "GROQ_API_KEY is not set"),
        ({"GROQ_API_KEY": "   "}, "GROQ_API_KEY is not set"),
        ({"GROQ_API_KEY": SECRET, "AUDITGRAPH_LLM_TIMEOUT_SECONDS": "soon"}, "number"),
        ({"GROQ_API_KEY": SECRET, "AUDITGRAPH_LLM_TIMEOUT_SECONDS": "0"}, "between"),
        ({"GROQ_API_KEY": SECRET, "AUDITGRAPH_LLM_TIMEOUT_SECONDS": "601"}, "between"),
    ],
)
def test_invalid_configuration_is_refused(environment: dict[str, str], message: str) -> None:
    with pytest.raises(LLMConfigurationError, match=message):
        GroqSettings.from_environment(environment)


def test_direct_settings_are_validated() -> None:
    with pytest.raises(LLMConfigurationError, match="empty"):
        GroqSettings(api_key="")
    with pytest.raises(LLMConfigurationError, match="model"):
        GroqSettings(api_key=SECRET, model=" ")


def test_the_key_never_appears_in_representations() -> None:
    settings = GroqSettings(api_key=SECRET)

    assert SECRET not in repr(settings)
    assert SECRET not in repr(GroqClient(settings))


def test_client_from_environment_selects_groq_and_rejects_other_providers() -> None:
    made = client_from_environment({"GROQ_API_KEY": SECRET})

    assert (made.provider, made.model) == ("groq", DEFAULT_GROQ_MODEL)
    assert (
        client_from_environment(
            {"GROQ_API_KEY": SECRET, "AUDITGRAPH_LLM_PROVIDER": " GROQ "}
        ).provider
        == "groq"
    )
    with pytest.raises(LLMConfigurationError, match="unsupported LLM provider 'openai'"):
        client_from_environment({"GROQ_API_KEY": SECRET, "AUDITGRAPH_LLM_PROVIDER": "openai"})
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        client_from_environment({})


def test_client_from_environment_reads_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    monkeypatch.delenv("AUDITGRAPH_LLM_PROVIDER", raising=False)

    assert client_from_environment().provider == "groq"
    assert GroqSettings.from_environment().api_key == SECRET


# --- Requests -------------------------------------------------------------------------


def test_request_asks_for_one_json_object_deterministically() -> None:
    transport = FakeTransport(payload=completion('{"ok": true}'))

    reply = client(transport).complete_json("system text", "user text")

    assert reply == '{"ok": true}'
    (request,) = transport.requests
    assert request["url"] == GROQ_CHAT_COMPLETIONS_URL
    assert request["headers"]["Authorization"] == f"Bearer {SECRET}"
    body = request["body"]
    assert body["model"] == DEFAULT_GROQ_MODEL
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "tools" not in body and "functions" not in body


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "rejected the credentials"),
        (403, "rejected the credentials"),
        (429, "rate limit"),
        (500, "API failed"),
        (503, "API failed"),
        (400, "refused the request"),
    ],
)
def test_http_errors_are_typed_and_never_leak_the_key(status: int, message: str) -> None:
    transport = FakeTransport(status=status, payload=json.dumps({"error": SECRET}).encode())

    with pytest.raises(LLMProviderError, match=message) as excinfo:
        client(transport).complete_json("s", "u")

    assert excinfo.value.status == status
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("error", [OSError("connection refused"), TimeoutError()])
def test_network_failures_are_provider_errors(error: Exception) -> None:
    with pytest.raises(LLMProviderError, match="could not reach") as excinfo:
        client(FakeTransport(error=error)).complete_json("s", "u")

    assert excinfo.value.status is None


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"<html>gateway</html>", "non-JSON payload"),
        (json.dumps({"choices": []}).encode(), "no message content"),
        (json.dumps({"id": "x"}).encode(), "no message content"),
        (json.dumps({"choices": [{"message": None}]}).encode(), "no message content"),
        (completion(""), "empty message"),
        (completion(None), "empty message"),
        (completion('{"a": 1'), "cut off"),
        (b"x" * (llm.MAX_RESPONSE_BYTES + 1), "exceeded"),
    ],
)
def test_malformed_provider_payloads_are_response_errors(payload: bytes, message: str) -> None:
    if message == "cut off":
        payload = completion('{"a": 1', finish_reason="length")

    with pytest.raises(LLMResponseError, match=message):
        client(FakeTransport(payload=payload)).complete_json("s", "u")


def test_transport_configuration_errors_pass_through() -> None:
    with pytest.raises(LLMConfigurationError, match="https"):
        client(
            FakeTransport(error=LLMConfigurationError("LLM requests must use https"))
        ).complete_json("s", "u")


# --- urllib transport -----------------------------------------------------------------


def test_urllib_transport_refuses_plain_http() -> None:
    with pytest.raises(LLMConfigurationError, match="https"):
        llm.urllib_transport("http://example.invalid", {}, b"{}", 1.0)


def test_urllib_transport_returns_status_and_body(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response(io.BytesIO):
        status = 200

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> Response:
        seen["method"], seen["timeout"] = request.get_method(), timeout
        return Response(b'{"ok": 1}')

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    assert llm.urllib_transport("https://example.invalid", {}, b"{}", 3.0) == (200, b'{"ok": 1}')
    assert seen == {"method": "POST", "timeout": 3.0}


def test_urllib_transport_reports_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(
            request.full_url,
            429,
            "Too Many Requests",
            {},
            io.BytesIO(b"slow down"),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", failing)

    assert llm.urllib_transport("https://example.invalid", {}, b"{}", 3.0) == (429, b"slow down")
