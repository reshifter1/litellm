import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest
from fastapi import HTTPException

from litellm.proxy.hooks.route_exhaustion_alerts import (
    AlertTransport,
    DisabledTransport,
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
    def __init__(self, fail_with: Optional[Exception] = None):
        self.events: List[Dict[str, Any]] = []
        self.fail_with = fail_with

    async def send(self, event: Dict[str, Any]) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.events.append(json.loads(json.dumps(event)))


class ProviderError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _assert_safe(value: Any) -> None:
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

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            for key, nested in item.items():
                assert str(key).lower() not in FORBIDDEN_KEYS, f"forbidden key {key}"
                walk(nested)
        elif isinstance(item, list):
            for nested in item:
                walk(nested)
        elif isinstance(item, str):
            assert not item.startswith("data:")

    walk(value)


def _pre_call_data(request_id: str, model: str, stream: bool = False) -> Dict[str, Any]:
    return {
        "litellm_call_id": request_id,
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": f"{PROMPT_SENTINEL} {SECRET_SENTINEL}"}],
    }


def _deployment_kwargs(
    request_id: str,
    *,
    group: str,
    deployment_id: str,
    order: int,
    upstream_model: str = "openai/mock-shared",
    api_base: str = URL_SENTINEL,
) -> Dict[str, Any]:
    return {
        "litellm_call_id": request_id,
        "model": upstream_model,
        "order": order,
        "api_key": API_KEY_SENTINEL,
        "api_base": api_base,
        "messages": [{"role": "user", "content": f"{PROMPT_SENTINEL} {SECRET_SENTINEL}"}],
        "model_info": {"id": deployment_id},
        "metadata": {
            "deployment_model_name": group,
            "model_group": group,
            "deployment": upstream_model,
            "api_base": api_base,
            "model_info": {"id": deployment_id},
        },
    }


def _failure_logging_kwargs(
    request_id: str,
    *,
    deployment_id: str,
    group: str,
    status_code: Optional[str],
    error_class: Optional[str],
) -> Dict[str, Any]:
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
async def test_total_failure_sends_single_safe_event_and_preserves_status():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-total", "base", stream=True), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-total", group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-total", group="base", deployment_id="dep-base-order2", order=2),
        None,
    )
    await callback.async_log_failure_event(
        _failure_logging_kwargs(
            "req-total",
            deployment_id="dep-base-order1",
            group="base",
            status_code="503",
            error_class="ServiceUnavailableError",
        ),
        None,
        None,
        None,
    )
    await callback.async_log_failure_event(
        _failure_logging_kwargs(
            "req-total",
            deployment_id="dep-base-order2",
            group="base",
            status_code="502",
            error_class="BadGatewayError",
        ),
        None,
        None,
        None,
    )

    original = ProviderError(
        f"ORDER2_FAILED prompt_echo={PROMPT_SENTINEL} {SECRET_SENTINEL} {UPSTREAM_ECHO} {URL_SENTINEL}",
        status_code=502,
    )
    request_data = {
        "litellm_call_id": "req-total",
        "model": "base",
        "stream": True,
        "messages": [{"role": "user", "content": PROMPT_SENTINEL}],
        "metadata": {"model_group": "base"},
    }
    response = await callback.async_post_call_failure_hook(request_data, original, None, traceback_str="raw traceback")

    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["model_group"] == "base"
    assert event["status_code"] == 502
    assert event["error_type"] == "ProviderError"
    assert event["attempts"] == [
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
    ]
    _assert_safe(event)

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert response.detail["model_group"] == "base"
    assert response.detail["attempts"] == event["attempts"]
    _assert_safe(response.detail)

    duplicate = await callback.async_post_call_failure_hook(request_data, original, None)
    assert duplicate is None
    assert len(transport.events) == 1
    assert callback._states == {}


@pytest.mark.asyncio
async def test_narrow_attempt_outcome_hook_fills_deployment_statuses():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-narrow", "smart"), "acompletion")
    for order, deployment_id, status, error_type in (
        (1, "dep-smart-order1", 503, "ServiceUnavailableError"),
        (2, "dep-smart-order2", 502, "BadGatewayError"),
    ):
        await callback.async_pre_call_deployment_hook(
            _deployment_kwargs("req-narrow", group="smart", deployment_id=deployment_id, order=order),
            None,
        )
        await callback.async_route_attempt_failed(
            request_id="req-narrow",
            deployment_id=deployment_id,
            order=order,
            status_code=status,
            error_type=error_type,
            model_group="smart",
        )

    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-narrow", "model": "smart", "stream": False},
        ProviderError("raw failure", status_code=502),
        None,
    )
    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert len(transport.events) == 1
    assert transport.events[0]["model_group"] == "smart"
    assert transport.events[0]["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-smart-order1",
            "order": 1,
            "status_code": 503,
            "error_type": "ServiceUnavailableError",
        },
        {
            "attempt": 2,
            "deployment_id": "dep-smart-order2",
            "order": 2,
            "status_code": 502,
            "error_type": "BadGatewayError",
        },
    ]
    assert response.detail["attempts"] == transport.events[0]["attempts"]


@pytest.mark.asyncio
async def test_alias_resolution_to_target_group_alerts_with_resolved_group():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-alias", "base-alias"), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-alias", group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_route_attempt_failed(
        request_id="req-alias",
        deployment_id="dep-base-order1",
        status_code=503,
        error_type="ServiceUnavailableError",
        model_group="base",
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-alias", "model": "base-alias", "stream": True},
        ProviderError("raw alias failure", status_code=503),
        None,
    )
    assert isinstance(response, HTTPException)
    assert response.status_code == 503
    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["model_group"] == "base"
    assert event["requested_model"] == "base-alias"
    assert event["attempts"][0]["deployment_id"] == "dep-base-order1"
    assert event["attempts"][0]["order"] == 1
    assert event["attempts"][0]["status_code"] == 503
    _assert_safe(event)


@pytest.mark.asyncio
async def test_foreign_group_and_unknown_request_do_not_alert():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-foreign", "legacy-old"), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs(
            "req-foreign",
            group="legacy-old",
            deployment_id="dep-legacy-order1",
            order=1,
            upstream_model="openai/mock-old-model",
        ),
        None,
    )
    await callback.async_route_attempt_failed(
        request_id="req-foreign",
        deployment_id="dep-legacy-order1",
        status_code=503,
        model_group="legacy-old",
    )
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-foreign", "model": "legacy-old"},
            ProviderError("legacy failure", status_code=503),
            None,
        )
        is None
    )
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-unknown", "model": "base"},
            ProviderError("unknown", status_code=500),
            None,
        )
        is None
    )
    assert (
        await callback.async_post_call_failure_hook(
            {"model": "base"},
            ProviderError("no request id", status_code=500),
            None,
        )
        is None
    )
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_fallback_success_cleans_state_and_never_alerts():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-success", "base", stream=True), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-success", group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-success", group="base", deployment_id="dep-base-order2", order=2),
        None,
    )
    await callback.async_post_call_success_hook({"litellm_call_id": "req-success"}, None, object())
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-success", "model": "base"},
            ProviderError("late failure", status_code=500),
            None,
        )
        is None
    )
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_success_event_cleans_streaming_state():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(
        None, None, _pre_call_data("req-success-event", "base", stream=True), "acompletion"
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-success-event", group="base", deployment_id="dep-base-order1", order=1),
        None,
    )
    await callback.async_log_success_event({"litellm_call_id": "req-success-event"}, object(), None, None)
    assert callback._states == {}
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-success-event", "model": "base"},
            ProviderError("late", status_code=500),
            None,
        )
        is None
    )
    assert transport.events == []


@pytest.mark.asyncio
async def test_preexisting_client_error_without_attempts_does_not_alert():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-client-error", "base"), "acompletion")
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-client-error", "model": "base"},
            ProviderError("bad request", status_code=400),
            None,
        )
        is None
    )
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_parallel_requests_isolated_and_duplicate_failure_sends_once():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-a", "base"), "acompletion")
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-b", "smart"), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-a", group="base", deployment_id="dep-base-order1", order=1), None
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-b", group="smart", deployment_id="dep-smart-order1", order=1), None
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-a", group="base", deployment_id="dep-base-order2", order=2), None
    )
    await callback.async_route_attempt_failed(
        request_id="req-a", deployment_id="dep-base-order1", status_code=503, model_group="base"
    )
    await callback.async_route_attempt_failed(
        request_id="req-b", deployment_id="dep-smart-order1", status_code=429, model_group="smart"
    )
    await callback.async_route_attempt_failed(
        request_id="req-a", deployment_id="dep-base-order2", status_code=502, model_group="base"
    )

    a_hash = {"litellm_call_id": "req-a", "model": "base", "stream": True}
    b_hash = {"litellm_call_id": "req-b", "model": "smart", "stream": True}
    results = await asyncio.gather(
        callback.async_post_call_failure_hook(a_hash, ProviderError("a", status_code=502), None),
        callback.async_post_call_failure_hook(a_hash, ProviderError("a duplicate", status_code=502), None),
        callback.async_post_call_failure_hook(b_hash, ProviderError("b", status_code=429), None),
    )
    assert len(transport.events) == 2
    by_group = {event["model_group"]: event for event in transport.events}
    assert set(by_group) == {"base", "smart"}
    assert [a["deployment_id"] for a in by_group["base"]["attempts"]] == [
        "dep-base-order1",
        "dep-base-order2",
    ]
    assert [a["status_code"] for a in by_group["base"]["attempts"]] == [503, 502]
    assert [a["deployment_id"] for a in by_group["smart"]["attempts"]] == ["dep-smart-order1"]
    assert by_group["smart"]["attempts"][0]["status_code"] == 429
    assert sum(1 for result in results if isinstance(result, HTTPException)) == 2
    assert callback._states == {}


@pytest.mark.asyncio
async def test_partial_stream_output_suppresses_telegram_alert():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    await callback.async_pre_call_hook(None, None, _pre_call_data("req-partial", "base", stream=True), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-partial", group="base", deployment_id="dep-base-order1", order=1), None
    )

    async def broken_stream():
        yield {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        yield {"choices": [{"index": 0, "delta": {"content": "PARTIAL_CONTENT_SENTINEL"}}]}
        raise ProviderError(f"stream broke {PROMPT_SENTINEL} {SECRET_SENTINEL} {URL_SENTINEL}", status_code=500)

    collected = []
    with pytest.raises(ProviderError):
        async for chunk in callback.async_post_call_streaming_iterator_hook(
            None, broken_stream(), {"litellm_call_id": "req-partial", "model": "base", "stream": True}
        ):
            collected.append(chunk)
    assert len(collected) == 2

    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-partial", "model": "base", "stream": True},
        ProviderError(f"stream broke {PROMPT_SENTINEL}", status_code=500),
        None,
    )
    assert response is None
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_partial_tool_call_suppresses_alert():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_hook(
        None, None, _pre_call_data("req-tool-partial", "base", stream=True), "acompletion"
    )
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-tool-partial", group="base", deployment_id="dep-base-order1", order=1), None
    )

    async def broken_stream():
        yield {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        yield {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_first",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"q":"secret"}'},
                            }
                        ]
                    },
                }
            ]
        }
        raise ProviderError("broken tool stream", status_code=500)

    with pytest.raises(ProviderError):
        async for _ in callback.async_post_call_streaming_iterator_hook(
            None, broken_stream(), {"litellm_call_id": "req-tool-partial", "model": "base", "stream": True}
        ):
            pass
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-tool-partial", "model": "base", "stream": True},
            ProviderError("broken tool stream", status_code=500),
            None,
        )
        is None
    )
    assert transport.events == []


@pytest.mark.asyncio
async def test_role_only_chunk_before_failure_is_not_partial_and_alerts():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-role-only", "base", stream=True), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-role-only", group="base", deployment_id="dep-base-order1", order=1), None
    )

    async def broken_before_content():
        yield {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        raise ProviderError("stream error before content", status_code=503)

    with pytest.raises(ProviderError):
        async for _ in callback.async_post_call_streaming_iterator_hook(
            None, broken_before_content(), {"litellm_call_id": "req-role-only", "model": "base", "stream": True}
        ):
            pass
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-role-only", "model": "base", "stream": True},
        ProviderError("stream error before content", status_code=503),
        None,
    )
    assert isinstance(response, HTTPException)
    assert response.status_code == 503
    assert len(transport.events) == 1
    assert transport.events[0]["attempts"][0]["deployment_id"] == "dep-base-order1"
    assert transport.events[0]["attempts"][0]["status_code"] == 503


@pytest.mark.asyncio
async def test_streaming_success_cleans_up_state():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-stream-ok", "base", stream=True), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-stream-ok", group="base", deployment_id="dep-base-order1", order=1), None
    )

    async def good_stream():
        yield {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        yield {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}

    chunks = [
        chunk
        async for chunk in callback.async_post_call_streaming_iterator_hook(
            None, good_stream(), {"litellm_call_id": "req-stream-ok", "model": "base", "stream": True}
        )
    ]
    assert len(chunks) == 2
    assert callback._states == {}
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-stream-ok", "model": "base"},
            ProviderError("late", status_code=500),
            None,
        )
        is None
    )
    assert transport.events == []


@pytest.mark.asyncio
async def test_ttl_cleanup_discards_stale_state_and_no_alert_after_expiry():
    now = [1000.0]
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport, state_ttl_seconds=10.0, clock=lambda: now[0])
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-stale", "base"), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-stale", group="base", deployment_id="dep-base-order1", order=1), None
    )
    now[0] += 20.0
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-fresh", "smart"), "acompletion")
    assert "req-stale" not in callback._states
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-stale", "model": "base"},
            ProviderError("stale", status_code=500),
            None,
        )
        is None
    )
    assert transport.events == []


@pytest.mark.asyncio
async def test_missing_status_code_does_not_invent_500_for_client_error():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-no-code", "base"), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-no-code", group="base", deployment_id="dep-base-order1", order=1), None
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-no-code", "model": "base"},
        ProviderError("raw error without status"),
        None,
    )
    assert response is None
    assert len(transport.events) == 1
    assert "status_code" not in transport.events[0]
    assert transport.events[0]["attempts"][0]["status_code"] is None


@pytest.mark.asyncio
async def test_transport_failure_does_not_break_client_error_and_sends_once():
    transport = RecordingTransport(fail_with=RuntimeError("sink down"))
    callback = RouteExhaustionAlertCallback(transport=transport)
    await callback.async_pre_call_hook(None, None, _pre_call_data("req-sink-fail", "base"), "acompletion")
    await callback.async_pre_call_deployment_hook(
        _deployment_kwargs("req-sink-fail", group="base", deployment_id="dep-base-order1", order=1), None
    )
    response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "req-sink-fail", "model": "base"},
        ProviderError("last provider failure", status_code=429),
        None,
    )
    assert isinstance(response, HTTPException)
    assert response.status_code == 429
    assert (
        await callback.async_post_call_failure_hook(
            {"litellm_call_id": "req-sink-fail", "model": "base"},
            ProviderError("duplicate", status_code=429),
            None,
        )
        is None
    )
    assert transport.events == []


def test_format_telegram_message_is_safe_and_contains_attempts():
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
        "raw_error": f"{UPSTREAM_ECHO} {PROMPT_SENTINEL} {URL_SENTINEL}",
        "prompt": PROMPT_SENTINEL,
    }
    text = format_telegram_message(event)
    assert "LiteLLM route exhausted: base" in text
    assert "final status: 502" in text
    assert "final error: BadGatewayError" in text
    assert "order=1 deployment=dep-base-order1 status=503" in text
    assert "order=2 deployment=dep-base-order2 status=502" in text
    _assert_safe(text)
    assert UPSTREAM_ECHO not in text

    malicious = {
        "model_group": "base",
        "attempts": [
            {
                "deployment_id": "http://127.0.0.1/secret",
                "order": 1,
                "status_code": 500,
                "error_type": "https://evil.example/x",
            }
        ],
    }
    safe_text = format_telegram_message(malicious)
    assert "http" not in safe_text
    assert "evil" not in safe_text


@pytest.mark.asyncio
async def test_telegram_bot_transport_uses_injected_sender_and_safe_text():
    sent = []

    async def fake_sender(url: str, payload: Dict[str, Any]) -> None:
        sent.append((url, payload))

    transport = TelegramBotTransport(
        bot_token="TEST_BOT_TOKEN_NOT_REAL",
        chat_id="test-chat",
        sender=fake_sender,
    )
    event = {
        "model_group": "base",
        "status_code": 503,
        "attempts": [{"attempt": 1, "deployment_id": "dep-base-order1", "order": 1, "status_code": 503}],
    }
    await transport.send(event)
    assert len(sent) == 1
    url, payload = sent[0]
    assert url.endswith("/botTEST_BOT_TOKEN_NOT_REAL/sendMessage")
    assert payload["chat_id"] == "test-chat"
    assert payload["disable_web_page_preview"] is True
    assert "dep-base-order1" in payload["text"]
    _assert_safe(payload["text"])


@pytest.mark.asyncio
async def test_json_webhook_transport_uses_injected_sender_with_event_payload():
    sent = []

    async def fake_sender(url: str, event: Dict[str, Any]) -> None:
        sent.append((url, event))

    transport = JsonWebhookTransport("http://127.0.0.1:18080/sink", sender=fake_sender)
    event = {
        "model_group": "base",
        "attempts": [{"attempt": 1, "deployment_id": "dep-base-order1", "order": 1, "status_code": 503}],
    }
    await transport.send(event)
    assert sent == [("http://127.0.0.1:18080/sink", event)]
    await DisabledTransport().send(event)
