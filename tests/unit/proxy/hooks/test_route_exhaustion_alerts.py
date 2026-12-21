import json
from collections.abc import AsyncIterator, Mapping
from types import MappingProxyType

import pytest
from fastapi import HTTPException

from litellm.proxy.hooks.route_exhaustion_alerts import (
    AlertTransport,
    JsonWebhookTransport,
    RouteExhaustionAlertCallback,
    TelegramBotTransport,
    format_telegram_message,
)

PROMPT_SENTINEL = "PROMPT_SENTINEL_SECRET"
SECRET_SENTINEL = "SECRET_SENTINEL_VALUE"
UPSTREAM_ECHO = "UPSTREAM_ERROR_ECHO_SENTINEL"
API_KEY_SENTINEL = "sk-test-not-a-real-key"
URL_SENTINEL = "http://127.0.0.1:18080/base-order1/v1"
FORBIDDEN_KEYS = {
    "messages",
    "prompt",
    "prompts",
    "request",
    "request_data",
    "request_body",
    "api_key",
    "headers",
    "traceback",
    "traceback_str",
    "authorization",
    "cookie",
    "cookies",
}


class RecordingTransport(AlertTransport):
    def __init__(self, fail_with: Exception | None = None):
        self.events: list[dict[str, object]] = []
        self.fail_with = fail_with

    async def send(self, event: Mapping[str, object]) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.events.append(json.loads(json.dumps(event)))


class ProviderError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class MessageResponseError(ProviderError):
    pass


def _assert_safe(value: object) -> None:
    dumped = json.dumps(value, ensure_ascii=False)
    lowered = dumped.lower()
    for token in (
        PROMPT_SENTINEL,
        SECRET_SENTINEL,
        UPSTREAM_ECHO,
        API_KEY_SENTINEL,
        URL_SENTINEL,
        "messages:",
        "prompt_echo=",
    ):
        assert token.lower() not in lowered, f"leaked {token}"
    assert "://" not in dumped

    def walk(item: object) -> None:
        if isinstance(item, Mapping):
            for key, nested in item.items():
                assert str(key).lower() not in FORBIDDEN_KEYS, f"forbidden key {key}"
                walk(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                walk(nested)
        elif isinstance(item, str):
            assert not item.startswith("data:")

    walk(value)


def _deployment_kwargs(
    request_id: str,
    *,
    deployment_group: str,
    deployment_id: str,
    order: int,
    public_group: str | None = None,
    call_stream: bool = False,
) -> dict[str, object]:
    public = public_group if public_group is not None else deployment_group
    return {
        "litellm_call_id": request_id,
        "model": "openai/mock-shared",
        "order": order,
        "api_key": API_KEY_SENTINEL,
        "api_base": URL_SENTINEL,
        "stream": call_stream,
        "messages": [{"role": "user", "content": f"{PROMPT_SENTINEL} {SECRET_SENTINEL}"}],
        "model_info": {"id": deployment_id},
        "metadata": {
            "deployment_model_name": deployment_group,
            "model_group": public,
            "original_model_group": public,
            "deployment": "openai/mock-shared",
            "api_base": URL_SENTINEL,
            "model_info": {"id": deployment_id},
        },
    }


def _failure_request_data(
    request_id: str,
    *,
    deployment_group: str,
    deployment_id: str,
    order: int,
    public_group: str | None = None,
) -> Mapping[str, object]:
    data = _deployment_kwargs(
        request_id,
        deployment_group=deployment_group,
        deployment_id=deployment_id,
        order=order,
        public_group=public_group,
    )
    return MappingProxyType(data)


def _failure_logging_kwargs(
    request_id: str,
    *,
    deployment_id: str,
    group: str,
    status_code: object,
    error_class: object,
) -> dict[str, object]:
    return {
        "litellm_call_id": request_id,
        "messages": [{"role": "user", "content": PROMPT_SENTINEL}],
        "api_key": API_KEY_SENTINEL,
        "standard_logging_object": {
            "litellm_call_id": request_id,
            "model_id": deployment_id,
            "model_group": group,
            "messages": [{"role": "user", "content": PROMPT_SENTINEL}],
            "error_information": {
                "error_code": status_code,
                "error_class": error_class,
                "error_message": f"raw {UPSTREAM_ECHO} {PROMPT_SENTINEL} {URL_SENTINEL}",
                "traceback": "Traceback with secret",
            },
        },
    }


@pytest.mark.asyncio
async def test_total_failure_sends_single_safe_event_and_preserves_status() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-total", deployment_group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_post_call_failure_deployment_hook(
        _failure_request_data("req-total", deployment_group="base", deployment_id="dep-base-order1", order=1),
        ProviderError("ORDER1_FAILED", status_code=503),
        None,
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-total", deployment_group="base", deployment_id="dep-base-order2", order=2),
        None,
    )
    await callback.async_post_call_failure_deployment_hook(
        _failure_request_data("req-total", deployment_group="base", deployment_id="dep-base-order2", order=2),
        ProviderError("ORDER2_FAILED", status_code=502),
        None,
    )

    original = ProviderError(
        f"ORDER2_FAILED prompt_echo={PROMPT_SENTINEL} {SECRET_SENTINEL} {UPSTREAM_ECHO} {URL_SENTINEL}",
        status_code=502,
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-total", "model": "base", "stream": True, "messages": []},
        original,
        None,
        traceback_str="raw traceback",
    )

    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["event"] == "litellm_route_exhausted"
    assert event["model_group"] == "base"
    assert event["status_code"] == 502
    assert event["error_type"] == "ProviderError"
    assert event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": 503,
            "error_type": "ProviderError",
        },
        {
            "attempt": 2,
            "deployment_id": "dep-base-order2",
            "order": 2,
            "status_code": 502,
            "error_type": "ProviderError",
        },
    ]
    _assert_safe(event)
    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
        "attempts": event["attempts"],
        "error_type": "ProviderError",
    }
    _assert_safe(response.detail)

    duplicate = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-total", "model": "base"},
        original,
        None,
    )
    assert duplicate is None
    assert len(transport.events) == 1
    assert callback._states == {}


@pytest.mark.asyncio
async def test_pre_output_stream_failure_uses_logged_attempt_outcomes() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    for order, deployment_id in ((1, "dep-base-order1"), (2, "dep-base-order2")):
        await callback.async_pre_call_deployment_hook(
            _deployment_kwargs(
                "req-stream", deployment_group="base", deployment_id=deployment_id, order=order, call_stream=True
            ),
            None,
        )
    await callback.async_log_failure_event(
        _failure_logging_kwargs(
            "req-stream",
            deployment_id="dep-base-order1",
            group="base",
            status_code="mock_mid",
            error_class="APIError",
        ),
        None,
        None,
        None,
    )
    await callback.async_log_failure_event(
        _failure_logging_kwargs(
            "req-stream",
            deployment_id="dep-base-order2",
            group="base",
            status_code=502,
            error_class="BadGatewayError",
        ),
        None,
        None,
        None,
    )

    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-stream", "model": "base", "stream": True},
        MessageResponseError(f"raw {UPSTREAM_ECHO}", status_code=502),
        None,
    )

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": None,
            "error_type": "APIError",
        },
        {
            "attempt": 2,
            "deployment_id": "dep-base-order2",
            "order": 2,
            "status_code": 502,
            "error_type": "BadGatewayError",
        },
    ]
    assert event["error_type"] == "MessageResponseError"
    _assert_safe(event)
    _assert_safe(response.detail)


@pytest.mark.asyncio
async def test_metadata_spoof_and_foreign_group_do_not_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    foreign = _deployment_kwargs(
        "req-foreign", deployment_group="legacy-old", deployment_id="dep-legacy_order1", order=1
    )
    await callback.async_pre_call_deployment_hook(foreign, None)
    await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-foreign", "model": "base"},
        ProviderError("foreign failure", status_code=502),
        None,
    )

    spoofed = _deployment_kwargs("req-spoof", deployment_group="smart", deployment_id="dep-smart-order1", order=1)
    metadata = spoofed["metadata"]
    assert isinstance(metadata, dict)
    metadata["model_group"] = "base"
    metadata["requested_model"] = "base"
    await callback.async_pre_call_deployment_hook(spoofed, None)
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-spoof", "model": "base"},
        ProviderError("smart failure", status_code=502),
        None,
    )

    assert isinstance(response, HTTPException)
    assert len(transport.events) == 1
    assert transport.events[0]["model_group"] == "smart"
    assert [attempt["deployment_id"] for attempt in transport.events[0]["attempts"]] == ["dep-smart-order1"]
    assert callback._states == {}


@pytest.mark.asyncio
async def test_alias_resolves_to_target_group_and_keeps_public_name() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs(
            "req-alias",
            deployment_group="base",
            deployment_id="dep-base-order1",
            order=1,
            public_group="base-alias",
        ),
        None,
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-alias", "model": "base-alias", "stream": True},
        ProviderError("ORDER1_FAILED", status_code=503),
        None,
    )

    assert isinstance(response, HTTPException)
    assert response.status_code == 503
    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["model_group"] == "base"
    assert event["requested_model"] == "base-alias"
    assert event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": 503,
            "error_type": "ProviderError",
        }
    ]


@pytest.mark.asyncio
async def test_fallback_success_and_request_success_cleanup_without_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-fallback", deployment_group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_post_call_failure_deployment_hook(
        _failure_request_data("req-fallback", deployment_group="base", deployment_id="dep-base-order1", order=1),
        ProviderError("ORDER1_FAILED", status_code=503),
        None,
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-fallback", deployment_group="base", deployment_id="dep-base-order2", order=2),
        None,
    )
    await callback.async_post_call_success_hook({"litellm_call_id": "req-fallback", "model": "base"}, None, object())
    stale = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-fallback", "model": "base"},
        ProviderError("should not alert", status_code=502),
        None,
    )

    assert stale is None
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_parallel_requests_are_isolated_and_duplicate_failure_sends_once() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-base", deployment_group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-smart", deployment_group="smart", deployment_id="dep-smart-order1", order=1),
        None,
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-base", deployment_group="base", deployment_id="dep-base-order2", order=2),
        None,
    )
    await callback.async_post_call_failure_deployment_hook(
        _failure_request_data("req-base", deployment_group="base", deployment_id="dep-base-order1", order=1),
        ProviderError("base one", status_code=503),
        None,
    )
    await callback.async_post_call_failure_deployment_hook(
        _failure_request_data("req-smart", deployment_group="smart", deployment_id="dep-smart-order1", order=1),
        ProviderError("smart one", status_code=429),
        None,
    )
    await callback.async_post_call_failure_deployment_hook(
        _failure_request_data("req-base", deployment_group="base", deployment_id="dep-base-order2", order=2),
        ProviderError("base two", status_code=502),
        None,
    )

    base_response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-base", "model": "base"},
        ProviderError("base final", status_code=502),
        None,
    )
    smart_response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-smart", "model": "smart"},
        ProviderError("smart final", status_code=429),
        None,
    )
    duplicate = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-smart", "model": "smart"},
        ProviderError("smart final", status_code=429),
        None,
    )

    assert isinstance(base_response, HTTPException)
    assert isinstance(smart_response, HTTPException)
    assert duplicate is None
    assert len(transport.events) == 2
    by_group = {str(event["model_group"]): event for event in transport.events}
    assert set(by_group) == {"base", "smart"}
    assert [attempt["deployment_id"] for attempt in by_group["base"]["attempts"]] == [
        "dep-base-order1",
        "dep-base-order2",
    ]
    assert [attempt["status_code"] for attempt in by_group["base"]["attempts"]] == [503, 502]
    assert [attempt["deployment_id"] for attempt in by_group["smart"]["attempts"]] == ["dep-smart-order1"]
    assert by_group["smart"]["attempts"][0]["status_code"] == 429
    assert callback._states == {}


@pytest.mark.asyncio
async def test_partial_stream_output_suppresses_alert_but_sanitizes_client_error() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs(
            "req-partial",
            deployment_group="base",
            deployment_id="dep-base-order1",
            order=1,
            call_stream=True,
        ),
        None,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        yield {"choices": [{"delta": {"content": "PARTIAL_CONTENT"}}]}
        raise ProviderError(f"stream broke prompt_echo={PROMPT_SENTINEL} {UPSTREAM_ECHO}", status_code=500)

    collected: list[object] = []
    with pytest.raises(ProviderError):
        async for chunk in callback.async_post_call_streaming_iterator_hook(
            None, upstream(), {"litellm_call_id": "req-partial", "stream": True}
        ):
            collected.append(chunk)
    assert collected == [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "PARTIAL_CONTENT"}}]},
    ]
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-partial", "model": "base", "stream": True},
        ProviderError(f"stream broke prompt_echo={PROMPT_SENTINEL} {UPSTREAM_ECHO}", status_code=500),
        None,
    )

    assert transport.events == []
    assert isinstance(response, HTTPException)
    assert response.status_code == 500
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
        "attempts": [
            {
                "attempt": 1,
                "deployment_id": "dep-base-order1",
                "order": 1,
                "status_code": 500,
                "error_type": "ProviderError",
            }
        ],
        "error_type": "ProviderError",
    }
    _assert_safe(response.detail)
    assert callback._states == {}


@pytest.mark.asyncio
async def test_partial_tool_call_suppresses_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs(
            "req-tool",
            deployment_group="smart",
            deployment_id="dep-smart-order1",
            order=1,
            call_stream=True,
        ),
        None,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"tool_calls": [{"id": "call_1", "function": {"name": "read"}}]}}]}
        raise ProviderError("tool stream broke", status_code=500)

    with pytest.raises(ProviderError):
        async for _ in callback.async_post_call_streaming_iterator_hook(
            None, upstream(), {"litellm_call_id": "req-tool", "stream": True}
        ):
            pass
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-tool", "model": "smart", "stream": True},
        ProviderError("tool stream broke", status_code=500),
        None,
    )

    assert isinstance(response, HTTPException)
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_role_only_chunk_before_failure_is_not_partial_and_alerts() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs(
            "req-role",
            deployment_group="base",
            deployment_id="dep-base-order1",
            order=1,
            call_stream=True,
        ),
        None,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        raise ProviderError("stream broke before content", status_code=503)

    with pytest.raises(ProviderError):
        async for _ in callback.async_post_call_streaming_iterator_hook(
            None, upstream(), {"litellm_call_id": "req-role", "stream": True}
        ):
            pass
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-role", "model": "base", "stream": True},
        ProviderError("stream broke before content", status_code=503),
        None,
    )

    assert isinstance(response, HTTPException)
    assert len(transport.events) == 1
    assert transport.events[0]["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": 503,
            "error_type": "ProviderError",
        }
    ]


@pytest.mark.asyncio
async def test_streaming_success_cleans_up_state_without_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs(
            "req-stream-ok",
            deployment_group="base",
            deployment_id="dep-base-order1",
            order=1,
            call_stream=True,
        ),
        None,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"content": "OK"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    chunks = [
        chunk
        async for chunk in callback.async_post_call_streaming_iterator_hook(
            None, upstream(), {"litellm_call_id": "req-stream-ok", "stream": True}
        )
    ]

    assert len(chunks) == 2
    assert callback._states == {}
    assert transport.events == []


@pytest.mark.asyncio
async def test_preexisting_client_error_without_attempts_does_not_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-no-attempts", "model": "base"},
        ProviderError("bad request", status_code=400),
        None,
    )

    assert response is None
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_ttl_cleanup_discards_stale_state_and_no_alert_after_expiry() -> None:
    now = 100.0

    def clock() -> float:
        return now

    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport, state_ttl_seconds=10.0, clock=clock)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-stale", deployment_group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    now = 111.0
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-fresh", deployment_group="smart", deployment_id="dep-smart-order1", order=1),
        None,
    )
    assert "req-stale" not in callback._states

    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-stale", "model": "base"},
        ProviderError("stale failure", status_code=502),
        None,
    )
    assert response is None
    assert transport.events == []


@pytest.mark.asyncio
async def test_missing_status_code_does_not_invent_500_for_client_error() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-no-status", deployment_group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-no-status", "model": "base"},
        ProviderError("unknown status"),
        None,
    )
    assert response is None
    assert len(transport.events) == 1
    assert "status_code" not in transport.events[0]
    assert transport.events[0]["attempts"][0]["status_code"] is None


@pytest.mark.asyncio
async def test_transport_failure_does_not_break_client_error_and_sends_once() -> None:
    transport = RecordingTransport(fail_with=RuntimeError("transport down"))
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-transport", deployment_group="smart", deployment_id="dep-smart-order1", order=1),
        None,
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-transport", "model": "smart"},
        ProviderError("upstream failed", status_code=429),
        None,
    )
    assert isinstance(response, HTTPException)
    assert response.status_code == 429
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_non_chat_call_type_is_ignored() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    model_info = {"id": "dep-base-order1"}
    await callback.async_pre_call_deployment_hook(
        {
            "litellm_call_id": "req-embedding",
            "order": 1,
            "model_info": model_info,
            "metadata": {"deployment_model_name": "base", "model_group": "base", "model_info": model_info},
        },
        "embedding",
    )
    assert callback._states == {}
    assert transport.events == []


def test_format_telegram_message_is_safe_and_contains_attempts() -> None:
    event = {
        "event": "litellm_route_exhausted",
        "model_group": "base",
        "status_code": 502,
        "error_type": "BadGatewayError",
        "attempts": [
            {
                "attempt": 1,
                "deployment_id": "dep-base-order1",
                "order": 1,
                "status_code": 503,
                "error_type": "ServiceUnavailableError",
            },
            {
                "attempt": 2,
                "deployment_id": "dep-base-order2",
                "order": 2,
                "status_code": 502,
                "error_type": "BadGatewayError",
            },
        ],
        "messages": [{"role": "user", "content": UPSTREAM_ECHO}],
        "url": URL_SENTINEL,
    }
    text = format_telegram_message(event)
    assert "LiteLLM route exhausted: base" in text
    assert "final status: 502" in text
    assert "final error: BadGatewayError" in text
    assert "order=1 deployment=dep-base-order1 status=503" in text
    assert "order=2 deployment=dep-base-order2 status=502" in text
    assert UPSTREAM_ECHO not in text
    assert URL_SENTINEL not in text
    _assert_safe(text)


def test_format_telegram_message_redacts_unsafe_values() -> None:
    event = {
        "model_group": "base",
        "error_type": "https://evil.example/x",
        "attempts": [
            {
                "attempt": 1,
                "deployment_id": "http://127.0.0.1/secret",
                "order": "not-an-int",
                "status_code": "not-a-status",
                "error_type": f"bad type {UPSTREAM_ECHO}",
            },
            "not-a-mapping",
        ],
    }
    text = format_telegram_message(event)
    assert "LiteLLM route exhausted: base" in text
    assert "http" not in text
    assert "evil" not in text
    assert "secret" not in text
    assert UPSTREAM_ECHO not in text
    assert "final error" not in text


@pytest.mark.asyncio
async def test_telegram_bot_transport_uses_injected_sender_and_safe_text() -> None:
    sent: list[tuple[str, Mapping[str, object]]] = []

    async def sender(url: str, payload: Mapping[str, object]) -> None:
        sent.append((url, payload))

    transport = TelegramBotTransport(
        "TEST_BOT_TOKEN_NOT_REAL",
        "test-chat",
        sender=sender,
        api_base="http://127.0.0.1:18080",
    )
    event = {
        "event": "litellm_route_exhausted",
        "model_group": "base",
        "status_code": 502,
        "attempts": [{"attempt": 1, "deployment_id": "dep-base-order1", "order": 1, "status_code": 503}],
    }
    await transport.send(event)
    assert len(sent) == 1
    url, payload = sent[0]
    assert url.endswith("/botTEST_BOT_TOKEN_NOT_REAL/sendMessage")
    assert payload["chat_id"] == "test-chat"
    assert payload["disable_web_page_preview"] is True
    assert "dep-base-order1" in payload["text"]


@pytest.mark.asyncio
async def test_json_webhook_transport_uses_injected_sender_with_event_payload() -> None:
    sent: list[tuple[str, Mapping[str, object]]] = []

    async def sender(url: str, payload: Mapping[str, object]) -> None:
        sent.append((url, payload))

    transport = JsonWebhookTransport("http://127.0.0.1:18080/sink", sender=sender)
    event = {"event": "litellm_route_exhausted", "model_group": "base", "attempts": []}
    await transport.send(event)
    assert sent == [("http://127.0.0.1:18080/sink", event)]
