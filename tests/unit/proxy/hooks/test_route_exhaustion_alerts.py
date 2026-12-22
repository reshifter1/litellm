import asyncio
import gc
import json
import weakref
from collections.abc import AsyncIterator, Mapping
from types import MappingProxyType, SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from litellm.exceptions import RateLimitError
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


class SubscriptionLimitError(Exception):
    def __init__(
        self,
        headers: Mapping[str, str],
        status_code: int = 429,
        message: str = f"limit exceeded prompt_echo={PROMPT_SENTINEL} {SECRET_SENTINEL}",
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(headers=dict(headers))


class ProxyRequest:
    def __init__(self, client_call_id: str, model: str):
        self.client_call_id = client_call_id
        self.logging_obj = SimpleNamespace(litellm_call_id=client_call_id)
        self.data: dict[str, object] = {
            "litellm_call_id": client_call_id,
            "model": model,
            "metadata": {"litellm_call_id": client_call_id, "order": 99},
            "litellm_logging_obj": self.logging_obj,
        }

    async def bind(self, callback: RouteExhaustionAlertCallback) -> "ProxyRequest":
        await callback.async_pre_call_hook(None, None, self.data, "acompletion")
        return self

    def deployment_kwargs(
        self,
        *,
        deployment_group: str,
        deployment_id: str,
        order: int,
        public_group: str | None = None,
        call_stream: bool = False,
        previous_models: list[object] | None = None,
        metadata_order: int | None = None,
    ) -> dict[str, object]:
        public = public_group if public_group is not None else deployment_group
        metadata: dict[str, object] = {
            "deployment_model_name": deployment_group,
            "model_group": public,
            "original_model_group": public,
            "deployment": "openai/mock-shared",
            "api_base": URL_SENTINEL,
            "model_info": {"id": deployment_id},
        }
        if previous_models is not None:
            metadata["previous_models"] = previous_models
        if metadata_order is not None:
            metadata["order"] = metadata_order
        return {
            "litellm_call_id": self.client_call_id,
            "litellm_logging_obj": self.logging_obj,
            "model": "openai/mock-shared",
            "order": order,
            "api_key": API_KEY_SENTINEL,
            "api_base": URL_SENTINEL,
            "stream": call_stream,
            "messages": [{"role": "user", "content": f"{PROMPT_SENTINEL} {SECRET_SENTINEL}"}],
            "model_info": {"id": deployment_id},
            "metadata": metadata,
        }

    def failure_deployment_data(self, kwargs: dict[str, object]) -> Mapping[str, object]:
        return MappingProxyType(kwargs)

    def failure_data(self) -> dict[str, object]:
        self.data.pop("litellm_logging_obj", None)
        return self.data

    async def fail(
        self,
        callback: RouteExhaustionAlertCallback,
        exception: Exception,
    ) -> object | None:
        return await callback.async_post_call_failure_hook(self.failure_data(), exception, None)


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
        "exception_string",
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


async def _prepare_request(
    callback: RouteExhaustionAlertCallback,
    client_call_id: str,
    model: str,
    *,
    deployment_group: str,
    deployment_id: str,
    order: int = 1,
    public_group: str | None = None,
    call_stream: bool = False,
    previous_models: list[object] | None = None,
    metadata_order: int | None = None,
    deployment_order: int | None = None,
) -> tuple[ProxyRequest, dict[str, object]]:
    request = await ProxyRequest(client_call_id, model).bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group=deployment_group,
        deployment_id=deployment_id,
        order=order if deployment_order is None else deployment_order,
        public_group=public_group,
        call_stream=call_stream,
        previous_models=previous_models,
        metadata_order=metadata_order,
    )
    await callback.async_pre_call_deployment_hook(kwargs, None)
    return request, kwargs


@pytest.mark.asyncio
async def test_total_failure_sends_single_safe_event_and_preserves_status() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-total", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base", deployment_id="dep-base-order1", order=1, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs),
        ProviderError("ORDER1_FAILED", status_code=503),
        None,
    )
    second_kwargs = request.deployment_kwargs(
        deployment_group="base", deployment_id="dep-base-order2", order=2, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(second_kwargs),
        ProviderError("ORDER2_FAILED", status_code=502),
        None,
    )

    original = ProviderError(
        f"ORDER2_FAILED prompt_echo={PROMPT_SENTINEL} {SECRET_SENTINEL} {UPSTREAM_ECHO} {URL_SENTINEL}",
        status_code=502,
    )
    response = await request.fail(callback, original)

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
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_pre_output_sse_attempt_outcome_comes_from_server_breadcrumb() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-stream", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base", deployment_id="dep-base-order1", order=1, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    breadcrumb = [
        {
            "deployment_id": "dep-base-order1",
            "exception_type": "APIConnectionError",
            "exception_string": f"raw {UPSTREAM_ECHO} {PROMPT_SENTINEL} {URL_SENTINEL}",
            "attempted_retries": 0,
        }
    ]
    second_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order2",
        order=2,
        call_stream=True,
        previous_models=breadcrumb,
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(second_kwargs),
        ProviderError("ORDER2_FAILED", status_code=502),
        None,
    )

    response = await request.fail(callback, ProviderError(f"raw {UPSTREAM_ECHO}", status_code=502))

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
            "error_type": "APIConnectionError",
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
    _assert_safe(response.detail)


@pytest.mark.asyncio
async def test_delayed_logging_callback_is_not_awaited_or_used_for_outcomes() -> None:
    class DelayedLoggingCallback(RouteExhaustionAlertCallback):
        def __init__(self, transport: AlertTransport):
            super().__init__(transport=transport)
            self.log_started = asyncio.Event()
            self.log_release = asyncio.Event()

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            self.log_started.set()
            await self.log_release.wait()

    transport = RecordingTransport()
    callback = DelayedLoggingCallback(transport)
    request = await ProxyRequest("req-delayed", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base", deployment_id="dep-base-order1", order=1, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    second_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order2",
        order=2,
        call_stream=True,
        previous_models=[
            {
                "deployment_id": "dep-base-order1",
                "exception_type": "InternalServerError",
                "exception_string": f"raw {UPSTREAM_ECHO}",
            }
        ],
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(second_kwargs),
        ProviderError("second failed", status_code=502),
        None,
    )
    worker = asyncio.create_task(callback.async_log_failure_event({}, None, None, None))
    await asyncio.wait_for(callback.log_started.wait(), timeout=1)
    assert not worker.done()

    response = await asyncio.wait_for(
        request.fail(callback, ProviderError("second failed", status_code=502)),
        timeout=1,
    )

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert len(transport.events) == 1
    assert transport.events[0]["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": None,
            "error_type": "InternalServerError",
        },
        {
            "attempt": 2,
            "deployment_id": "dep-base-order2",
            "order": 2,
            "status_code": 502,
            "error_type": "ProviderError",
        },
    ]
    callback.log_release.set()
    await worker
    assert len(transport.events) == 1
    assert callback._states == {}


@pytest.mark.asyncio
async def test_states_use_server_binding_and_isolate_same_external_id() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    shared_id = "same-external-call-id"
    barrier = asyncio.Barrier(3)

    async def run_request(
        model: str,
        attempts: list[tuple[str, str, str, int, int]],
        final_status: int,
    ) -> tuple[ProxyRequest, object | None, object | None, int, tuple[str, ...]]:
        request = await ProxyRequest(shared_id, model).bind(callback)
        await barrier.wait()
        for index in range(2):
            if index < len(attempts):
                group, deployment_id, deployment_group, order, failure_status = attempts[index]
                kwargs = request.deployment_kwargs(
                    deployment_group=group,
                    deployment_id=deployment_id,
                    order=order,
                    public_group=deployment_group,
                    metadata_order=99,
                )
                await callback.async_pre_call_deployment_hook(kwargs, None)
                await callback.async_post_call_failure_deployment_hook(
                    request.failure_deployment_data(kwargs),
                    ProviderError("attempt failed", status_code=failure_status),
                    None,
                )
            await barrier.wait()
        active_count = len(callback._states)
        active_tokens = tuple(callback._states)
        await barrier.wait()
        response = await request.fail(callback, ProviderError("final failed", status_code=final_status))
        duplicate = await callback.async_post_call_failure_hook(
            request.data, ProviderError("final failed", status_code=final_status), None
        )
        return request, response, duplicate, active_count, active_tokens

    results = await asyncio.gather(
        run_request(
            "base",
            [
                ("base", "dep-base-a1", "base", 1, 503),
                ("base", "dep-base-a2", "base", 2, 502),
            ],
            502,
        ),
        run_request(
            "base",
            [
                ("base", "dep-base-b1", "base", 1, 429),
                ("base", "dep-base-b2", "base", 2, 503),
            ],
            503,
        ),
        run_request("smart", [("smart", "dep-smart-c1", "smart", 1, 503)], 503),
    )
    base_a, base_b, smart_c = results
    request_a, response_a, duplicate_a, active_count_a, active_tokens_a = base_a
    _, response_b, duplicate_b, active_count_b, active_tokens_b = base_b
    _, response_c, duplicate_c, active_count_c, active_tokens_c = smart_c

    assert active_count_a == active_count_b == active_count_c == 3
    for tokens in (active_tokens_a, active_tokens_b, active_tokens_c):
        assert shared_id not in tokens
        assert all(len(token) == 32 and token != shared_id for token in tokens)
    assert isinstance(response_a, HTTPException)
    assert isinstance(response_b, HTTPException)
    assert isinstance(response_c, HTTPException)
    assert duplicate_a is None
    assert duplicate_b is None
    assert duplicate_c is None
    assert len(transport.events) == 3
    by_group_and_attempts = {
        (
            event["model_group"],
            tuple(attempt["deployment_id"] for attempt in event["attempts"]),
        ): event
        for event in transport.events
    }
    event_a = by_group_and_attempts[("base", ("dep-base-a1", "dep-base-a2"))]
    event_b = by_group_and_attempts[("base", ("dep-base-b1", "dep-base-b2"))]
    event_c = by_group_and_attempts[("smart", ("dep-smart-c1",))]
    assert [attempt["status_code"] for attempt in event_a["attempts"]] == [503, 502]
    assert [attempt["status_code"] for attempt in event_b["attempts"]] == [429, 503]
    assert event_c["status_code"] == 503
    assert response_a.detail["attempts"] == event_a["attempts"]
    assert response_b.detail["attempts"] == event_b["attempts"]
    assert response_c.detail["attempts"] == event_c["attempts"]
    assert request_a.data.get("litellm_call_id") == shared_id
    assert callback._states == {}
    assert callback._request_token.get() is None
    assert not hasattr(callback, "_bindings")


@pytest.mark.asyncio
async def test_role_only_sse_error_then_http_failure_uses_exception_chain_outcome() -> None:
    class EarlyStreamError(Exception):
        pass

    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-role-http", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
        call_stream=True,
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    second_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order2",
        order=2,
        call_stream=True,
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(second_kwargs),
        ProviderError("second failed", status_code=502),
        None,
    )
    from litellm.exceptions import MidStreamFallbackError

    first_error = MidStreamFallbackError(
        message="early stream failed",
        model="base",
        llm_provider="openai",
        original_exception=EarlyStreamError("early"),
    )
    final_error = ProviderError("second failed", status_code=502)
    final_error.__context__ = first_error
    response = await request.fail(callback, final_error)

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
            "error_type": "EarlyStreamError",
        },
        {
            "attempt": 2,
            "deployment_id": "dep-base-order2",
            "order": 2,
            "status_code": 502,
            "error_type": "ProviderError",
        },
    ]
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
        "attempts": event["attempts"],
        "error_type": "ProviderError",
    }
    _assert_safe(event)
    _assert_safe(response.detail)


@pytest.mark.asyncio
async def test_role_only_sse_error_total_keeps_stream_types_and_unknown_status() -> None:
    class FirstStreamError(Exception):
        pass

    class SecondStreamError(Exception):
        pass

    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-role-total", "base").bind(callback)
    for order, deployment_id in ((1, "dep-base-order1"), (2, "dep-base-order2")):
        kwargs = request.deployment_kwargs(
            deployment_group="base",
            deployment_id=deployment_id,
            order=order,
            call_stream=True,
        )
        await callback.async_pre_call_deployment_hook(kwargs, None)
    from litellm.exceptions import MidStreamFallbackError

    first_error = MidStreamFallbackError(
        message="first early stream failed",
        model="base",
        llm_provider="openai",
        original_exception=FirstStreamError("first"),
    )
    second_error = MidStreamFallbackError(
        message="second early stream failed",
        model="base",
        llm_provider="openai",
        original_exception=SecondStreamError("second"),
    )
    second_error.__context__ = first_error
    final_tail = SecondStreamError("second")
    second_error.original_exception = final_tail
    # The failure hook sees the unwrapped final provider exception whose cause is the second wrapper.
    final_tail.__cause__ = second_error
    response = await request.fail(callback, final_tail)

    assert isinstance(response, HTTPException)
    assert response.status_code == 500
    assert len(transport.events) == 1
    event = transport.events[0]
    assert "status_code" not in event
    assert event["error_type"] == "SecondStreamError"
    assert event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": None,
            "error_type": "FirstStreamError",
        },
        {
            "attempt": 2,
            "deployment_id": "dep-base-order2",
            "order": 2,
            "status_code": None,
            "error_type": "SecondStreamError",
        },
    ]
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
        "attempts": event["attempts"],
        "error_type": "SecondStreamError",
    }
    _assert_safe(event)
    _assert_safe(response.detail)


@pytest.mark.asyncio
async def test_order_comes_from_attempt_ordinal_not_client_fields() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-order", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=77,
        metadata_order=77,
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    fail_first = dict(first_kwargs)
    fail_first["order"] = 88
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(fail_first),
        ProviderError("first failed", status_code=503),
        None,
    )
    second_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order2",
        order=55,
        metadata_order=55,
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    fail_second = dict(second_kwargs)
    fail_second["order"] = 66
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(fail_second),
        ProviderError("second failed", status_code=502),
        None,
    )
    response = await request.fail(callback, ProviderError("final failed", status_code=502))
    assert isinstance(response, HTTPException)
    assert len(transport.events) == 1
    event = transport.events[0]
    assert [attempt["order"] for attempt in event["attempts"]] == [1, 2]
    assert [attempt["order"] for attempt in response.detail["attempts"]] == [1, 2]
    assert request.data["metadata"]["order"] == 99


@pytest.mark.asyncio
async def test_missing_numeric_status_returns_neutral_safe_http_response_without_history_status() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request, _ = await _prepare_request(
        callback,
        "req-no-status",
        "base",
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
    )
    response = await request.fail(callback, ProviderError(f"unknown {UPSTREAM_ECHO}"))

    assert isinstance(response, HTTPException)
    assert response.status_code == 500
    assert len(transport.events) == 1
    event = transport.events[0]
    assert "status_code" not in event
    assert event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": None,
            "error_type": "ProviderError",
        }
    ]
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
        "attempts": event["attempts"],
        "error_type": "ProviderError",
    }
    _assert_safe(event)
    _assert_safe(response.detail)


@pytest.mark.asyncio
async def test_missing_numeric_status_partial_stream_returns_neutral_safe_response_without_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request, _ = await _prepare_request(
        callback,
        "req-no-status-partial",
        "base",
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
        call_stream=True,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"content": "PARTIAL_CONTENT"}}]}
        raise ProviderError(f"stream broke {UPSTREAM_ECHO}")

    collected: list[object] = []
    with pytest.raises(ProviderError):
        async for chunk in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data):
            collected.append(chunk)
    assert collected == [{"choices": [{"delta": {"content": "PARTIAL_CONTENT"}}]}]

    response = await request.fail(callback, ProviderError(f"stream broke {UPSTREAM_ECHO}"))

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
                "status_code": None,
                "error_type": "ProviderError",
            }
        ],
        "error_type": "ProviderError",
    }
    _assert_safe(response.detail)
    assert callback._states == {}


@pytest.mark.asyncio
async def test_metadata_spoof_does_not_change_policy_group() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-spoof", "base").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="smart",
        deployment_id="dep-smart-order1",
        order=1,
        public_group="base",
        metadata_order=1,
    )
    await callback.async_pre_call_deployment_hook(kwargs, None)
    response = await request.fail(callback, ProviderError("smart failure", status_code=502))

    assert isinstance(response, HTTPException)
    assert len(transport.events) == 1
    assert transport.events[0]["model_group"] == "smart"
    assert [attempt["deployment_id"] for attempt in transport.events[0]["attempts"]] == ["dep-smart-order1"]
    assert response.detail["model_group"] == "smart"


@pytest.mark.asyncio
async def test_foreign_group_and_unknown_request_do_not_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    foreign_request = await ProxyRequest("req-foreign", "legacy").bind(callback)
    foreign_kwargs = foreign_request.deployment_kwargs(
        deployment_group="legacy-old", deployment_id="dep-legacy_order1", order=1
    )
    await callback.async_pre_call_deployment_hook(foreign_kwargs, None)
    foreign_response = await foreign_request.fail(callback, ProviderError("foreign failure", status_code=502))
    unknown_response = await callback.async_post_call_failure_hook(
        {"litellm_call_id": "unknown-request", "model": "base"},
        ProviderError("unknown failure", status_code=502),
        None,
    )

    assert foreign_response is None
    assert unknown_response is None
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_alias_resolves_to_target_group_and_keeps_public_name() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request, _ = await _prepare_request(
        callback,
        "req-alias",
        "base-alias",
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
        public_group="base-alias",
    )
    response = await request.fail(callback, ProviderError("ORDER1_FAILED", status_code=503))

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
    request = await ProxyRequest("req-fallback", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order1", order=1)
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs),
        ProviderError("ORDER1_FAILED", status_code=503),
        None,
    )
    second_kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order2", order=2)
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_success_hook(request.data, None, object())
    stale = await request.fail(callback, ProviderError("should not alert", status_code=502))

    assert stale is None
    assert transport.events == []
    assert callback._states == {}
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_partial_stream_output_suppresses_alert_but_sanitizes_client_error() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request, _ = await _prepare_request(
        callback,
        "req-partial",
        "base",
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
        call_stream=True,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        yield {"choices": [{"delta": {"content": "PARTIAL_CONTENT"}}]}
        raise ProviderError(f"stream broke prompt_echo={PROMPT_SENTINEL} {UPSTREAM_ECHO}", status_code=500)

    collected: list[object] = []
    with pytest.raises(ProviderError):
        async for chunk in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data):
            collected.append(chunk)
    assert collected == [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "PARTIAL_CONTENT"}}]},
    ]
    response = await request.fail(
        callback,
        ProviderError(f"stream broke prompt_echo={PROMPT_SENTINEL} {UPSTREAM_ECHO}", status_code=500),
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
    request, _ = await _prepare_request(
        callback,
        "req-tool",
        "smart",
        deployment_group="smart",
        deployment_id="dep-smart-order1",
        order=1,
        call_stream=True,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"tool_calls": [{"id": "call_1", "function": {"name": "read"}}]}}]}
        raise ProviderError("tool stream broke", status_code=500)

    with pytest.raises(ProviderError):
        async for _ in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data):
            pass
    response = await request.fail(callback, ProviderError("tool stream broke", status_code=500))

    assert isinstance(response, HTTPException)
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_role_only_chunk_before_failure_is_not_partial_and_alerts() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request, _ = await _prepare_request(
        callback,
        "req-role",
        "base",
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
        call_stream=True,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        raise ProviderError("stream broke before content", status_code=503)

    with pytest.raises(ProviderError):
        async for _ in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data):
            pass
    response = await request.fail(callback, ProviderError("stream broke before content", status_code=503))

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
    request, _ = await _prepare_request(
        callback,
        "req-stream-ok",
        "base",
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
        call_stream=True,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"content": "OK"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    chunks = [chunk async for chunk in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data)]

    assert len(chunks) == 2
    assert callback._states == {}
    assert callback._request_token.get() is None
    assert transport.events == []


@pytest.mark.asyncio
async def test_preexisting_client_error_without_attempts_does_not_alert() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-no-attempts", "base").bind(callback)

    response = await request.fail(callback, ProviderError("bad request", status_code=400))

    assert response is None
    assert transport.events == []
    assert callback._states == {}
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_ttl_cleanup_discards_stale_state_and_no_alert_after_expiry() -> None:
    now = [100.0]

    def clock() -> float:
        return now[0]

    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport, state_ttl_seconds=10.0, clock=clock)
    stale_ready = asyncio.Event()
    release_stale = asyncio.Event()

    async def stale_lifecycle() -> tuple[ProxyRequest, object | None]:
        stale_request = await ProxyRequest("req-stale", "base").bind(callback)
        stale_kwargs = stale_request.deployment_kwargs(
            deployment_group="base", deployment_id="dep-base-order1", order=1
        )
        await callback.async_pre_call_deployment_hook(stale_kwargs, None)
        stale_ready.set()
        await release_stale.wait()
        response = await stale_request.fail(callback, ProviderError("stale failure", status_code=502))
        return stale_request, response

    async def fresh_lifecycle() -> ProxyRequest:
        await stale_ready.wait()
        now[0] = 111.0
        fresh_request = await ProxyRequest("req-fresh", "smart").bind(callback)
        fresh_kwargs = fresh_request.deployment_kwargs(
            deployment_group="smart", deployment_id="dep-smart-order1", order=1
        )
        await callback.async_pre_call_deployment_hook(fresh_kwargs, None)
        release_stale.set()
        return fresh_request

    stale_task = asyncio.create_task(stale_lifecycle())
    fresh_task = asyncio.create_task(fresh_lifecycle())
    stale_request, response = await stale_task
    fresh_request = await fresh_task

    assert response is None
    assert len(callback._states) == 1
    assert not hasattr(callback, "_bindings")
    assert transport.events == []
    assert stale_request.data.get("litellm_call_id") == "req-stale"
    assert fresh_request.data.get("litellm_call_id") == "req-fresh"


@pytest.mark.asyncio
async def test_transport_failure_does_not_break_client_error_and_sends_once() -> None:
    transport = RecordingTransport(fail_with=RuntimeError("transport down"))
    callback = RouteExhaustionAlertCallback(transport=transport)
    request, _ = await _prepare_request(
        callback,
        "req-transport",
        "smart",
        deployment_group="smart",
        deployment_id="dep-smart-order1",
        order=1,
    )
    response = await request.fail(callback, ProviderError("upstream failed", status_code=429))
    assert isinstance(response, HTTPException)
    assert response.status_code == 429
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_non_chat_call_type_is_ignored() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    logging_obj = SimpleNamespace(litellm_call_id="req-embedding")
    data = {"litellm_call_id": "req-embedding", "litellm_logging_obj": logging_obj, "model": "base"}
    await callback.async_pre_call_hook(None, None, data, "embedding")
    kwargs = {
        "litellm_call_id": "req-embedding",
        "litellm_logging_obj": logging_obj,
        "order": 1,
        "model_info": {"id": "dep-base-order1"},
        "metadata": {"deployment_model_name": "base", "model_group": "base"},
    }
    await callback.async_pre_call_deployment_hook(kwargs, "embedding")
    assert callback._states == {}
    assert callback._request_token.get() is None
    assert transport.events == []


@pytest.mark.asyncio
async def test_replaced_request_dict_without_logging_obj_keeps_safe_target_failure() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-replaced", "base").bind(callback)
    replacement: dict[str, object] = {
        "litellm_call_id": request.client_call_id,
        "model": "base",
        "metadata": dict(request.data.get("metadata", {})),
        "litellm_logging_obj": request.logging_obj,
        "request_sentinel": "REPLACED_REQUEST_SENTINEL",
    }
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
    )
    kwargs["litellm_logging_obj"] = replacement["litellm_logging_obj"]
    kwargs["metadata"]["deployment_model_name"] = "base"
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(kwargs),
        ProviderError("ORDER1_FAILED", status_code=503),
        None,
    )
    replacement.pop("litellm_logging_obj", None)
    response = await callback.async_post_call_failure_hook(
        replacement,
        ProviderError("final failure", status_code=503),
        None,
    )

    assert isinstance(response, HTTPException)
    assert response.status_code == 503
    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order1",
            "order": 1,
            "status_code": 503,
            "error_type": "ProviderError",
        }
    ]
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
        "attempts": event["attempts"],
        "error_type": "ProviderError",
    }
    _assert_safe(event)
    _assert_safe(response.detail)
    assert callback._states == {}
    assert callback._request_token.get() is None
    assert not hasattr(callback, "_bindings")


@pytest.mark.asyncio
async def test_multiple_foreign_group_sse_success_leaves_no_state_or_token() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    groups = ("legacy", "legacy", "smm", "smm")
    for index, group in enumerate(groups):
        request = await ProxyRequest(f"req-foreign-sse-{index}", group).bind(callback)
        kwargs = request.deployment_kwargs(
            deployment_group=group,
            deployment_id=f"dep-{group}-order1",
            order=1,
            call_stream=True,
        )
        await callback.async_pre_call_deployment_hook(kwargs, None)
        assert callback._states == {}

        async def upstream(expected_group: str = group, expected_index: int = index) -> AsyncIterator[object]:
            yield {"choices": [{"delta": {"content": f"FOREIGN_{expected_group}_{expected_index}"}}]}
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        chunks = [
            chunk async for chunk in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data)
        ]
        assert len(chunks) == 2
        assert callback._states == {}
        assert callback._request_token.get() is None
    assert transport.events == []
    assert not hasattr(callback, "_bindings")


@pytest.mark.asyncio
async def test_callback_does_not_retain_request_payload_or_metadata() -> None:
    class PayloadSentinel:
        pass

    sentinel = PayloadSentinel()
    sentinel_ref = weakref.ref(sentinel)
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-retain", "base").bind(callback)
    request.data["request_sentinel"] = sentinel
    metadata = request.data["metadata"]
    assert isinstance(metadata, dict)
    metadata["request_sentinel"] = sentinel
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order1",
        order=1,
    )
    kwargs_metadata = kwargs["metadata"]
    assert isinstance(kwargs_metadata, dict)
    kwargs_metadata["request_sentinel"] = sentinel
    await callback.async_pre_call_deployment_hook(kwargs, None)
    response = await request.fail(callback, ProviderError("final failure", status_code=502))

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert len(transport.events) == 1
    _assert_safe(transport.events[0])
    _assert_safe(response.detail)
    assert callback._states == {}
    assert callback._request_token.get() is None

    del kwargs, metadata, kwargs_metadata, request, response, sentinel
    gc.collect()
    assert sentinel_ref() is None


@pytest.mark.asyncio
async def test_confirmed_subscription_exhaustion_signals_even_on_successful_fallback() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-subscription-fallback", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base", deployment_id="dep-base-order1", order=1, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs),
        SubscriptionLimitError(
            {
                "anthropic-ratelimit-unified-status": "rejected",
                "anthropic-ratelimit-unified-overage-status": "rejected",
                "anthropic-ratelimit-unified-reset": "2026-12-22T20:00:00Z",
                "anthropic-ratelimit-unified-note": f"SECRET {SECRET_SENTINEL}",
            }
        ),
        None,
    )
    second_kwargs = request.deployment_kwargs(
        deployment_group="base", deployment_id="dep-base-order2", order=2, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_success_hook(request.data, None, object())

    assert transport.events == [
        {
            "event": "litellm_subscription_exhausted",
            "model_group": "base",
            "attempt": 1,
            "order": 1,
            "deployment_id": "dep-base-order1",
            "status_code": 429,
            "error_type": "SubscriptionLimitError",
            "subscription_status": "rejected",
            "overage_status": "rejected",
            "window_reset": "2026-12-22T20:00:00Z",
        }
    ]
    _assert_safe(transport.events[0])
    text = format_telegram_message(transport.events[0])
    assert "LiteLLM subscription exhausted: base" in text
    assert "deployment: dep-base-order1" in text
    assert "subscription status: rejected" in text
    assert "window reset: 2026-12-22T20:00:00Z" in text
    _assert_safe(text)
    assert callback._states == {}
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_subscription_exhaustion_deduplicates_one_window_and_separates_subscriptions() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    async def exhaust(deployment_id: str, reset: str) -> None:
        request = await ProxyRequest(f"req-{deployment_id}-{reset}", "base").bind(callback)
        kwargs = request.deployment_kwargs(deployment_group="base", deployment_id=deployment_id, order=1)
        await callback.async_pre_call_deployment_hook(kwargs, None)
        await callback.async_post_call_failure_deployment_hook(
            request.failure_deployment_data(kwargs),
            SubscriptionLimitError(
                {
                    "anthropic-ratelimit-unified-status": "rejected",
                    "anthropic-ratelimit-unified-reset": reset,
                }
            ),
            None,
        )
        await callback.async_post_call_success_hook(request.data, None, object())

    await exhaust("dep-base-order1", "2026-12-22T20:00:00Z")
    await exhaust("dep-base-order1", "2026-12-22T20:00:00Z")
    assert len(transport.events) == 1
    await exhaust("dep-base-order1", "2026-12-22T21:00:00Z")
    assert len(transport.events) == 2
    assert transport.events[1]["window_reset"] == "2026-12-22T21:00:00Z"
    await exhaust("dep-base-order2", "2026-12-22T21:00:00Z")
    assert len(transport.events) == 3
    assert [event["deployment_id"] for event in transport.events] == [
        "dep-base-order1",
        "dep-base-order1",
        "dep-base-order2",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "headers"),
    [
        (429, {}),
        (403, {"anthropic-ratelimit-unified-status": "allowed"}),
        (429, {"anthropic-ratelimit-unified-status": "allowed_warning"}),
        (429, {"anthropic-ratelimit-unified-overage-status": "rejected"}),
        (429, {"retry-after": "60"}),
        (None, None),
    ],
)
async def test_ordinary_failures_do_not_signal_subscription_exhaustion(
    status_code: int | None, headers: Mapping[str, str] | None
) -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-ordinary-failure", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order1", order=1)
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    exception: Exception = (
        ProviderError(f"network error {UPSTREAM_ECHO}", status_code=status_code)
        if headers is None
        else SubscriptionLimitError(headers, status_code=status_code if status_code is not None else 429)
    )
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs), exception, None
    )
    second_kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order2", order=2)
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_success_hook(request.data, None, object())

    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_explicit_non_oauth_stamp_does_not_signal_subscription_exhaustion() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-api-key-limit", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order1", order=1)
    metadata = first_kwargs["metadata"]
    assert isinstance(metadata, dict)
    metadata["used_client_oauth_token"] = False
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs),
        SubscriptionLimitError(
            {
                "anthropic-ratelimit-unified-status": "rejected",
                "anthropic-ratelimit-unified-reset": "2026-12-22T20:00:00Z",
            }
        ),
        None,
    )
    await callback.async_post_call_success_hook(request.data, None, object())

    assert transport.events == []


@pytest.mark.asyncio
async def test_confirmed_signal_reads_structured_headers_from_litellm_rate_limit_response() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-real-rate-limit", "base").bind(callback)
    kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order1", order=1)
    await callback.async_pre_call_deployment_hook(kwargs, None)
    response = httpx.Response(
        429,
        headers={
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-reset": "2026-12-22T20:00:00Z",
        },
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    error = RateLimitError(
        f"rate limited {UPSTREAM_ECHO} {PROMPT_SENTINEL}",
        llm_provider="anthropic",
        model="claude-test",
        response=response,
    )
    await callback.async_post_call_failure_deployment_hook(request.failure_deployment_data(kwargs), error, None)
    await callback.async_post_call_success_hook(request.data, None, object())

    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["event"] == "litellm_subscription_exhausted"
    assert event["status_code"] == 429
    assert event["error_type"] == "RateLimitError"
    assert event["window_reset"] == "2026-12-22T20:00:00Z"
    _assert_safe(event)


@pytest.mark.asyncio
async def test_confirmed_subscription_exhaustion_keeps_separate_single_route_exhausted_signal() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request = await ProxyRequest("req-subscription-total", "smart").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="smart", deployment_id="dep-smart-order1", order=1, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs),
        SubscriptionLimitError(
            {
                "anthropic-ratelimit-unified-status": "rejected",
                "anthropic-ratelimit-unified-reset": "2026-12-22T20:00:00Z",
            }
        ),
        None,
    )
    second_kwargs = request.deployment_kwargs(
        deployment_group="smart", deployment_id="dep-smart-order2", order=2, call_stream=True
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(second_kwargs),
        ProviderError("ORDER2_FAILED", status_code=502),
        None,
    )
    response = await request.fail(
        callback,
        ProviderError(f"ORDER2_FAILED {UPSTREAM_ECHO} {PROMPT_SENTINEL}", status_code=502),
    )

    assert [event["event"] for event in transport.events] == [
        "litellm_subscription_exhausted",
        "litellm_route_exhausted",
    ]
    assert transport.events[0]["deployment_id"] == "dep-smart-order1"
    route_event = transport.events[1]
    assert route_event["model_group"] == "smart"
    assert route_event["status_code"] == 502
    assert len(route_event["attempts"]) == 2
    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    for event in transport.events:
        _assert_safe(event)
    _assert_safe(response.detail)


@pytest.mark.asyncio
async def test_prefixed_overage_in_use_header_is_confirmed_signal_once_without_known_reset() -> None:
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)

    async def exhaust() -> None:
        request = await ProxyRequest("req-overage", "base").bind(callback)
        kwargs = request.deployment_kwargs(deployment_group="base", deployment_id="dep-base-order1", order=1)
        await callback.async_pre_call_deployment_hook(kwargs, None)
        await callback.async_post_call_failure_deployment_hook(
            request.failure_deployment_data(kwargs),
            SubscriptionLimitError(
                {
                    "llm_provider-anthropic-ratelimit-unified-status": "allowed",
                    "llm_provider-anthropic-ratelimit-unified-overage-in-use": "true",
                    "anthropic-ratelimit-unified-reset": f"raw {SECRET_SENTINEL}",
                }
            ),
            None,
        )
        await callback.async_post_call_success_hook(request.data, None, object())

    await exhaust()
    await exhaust()

    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["event"] == "litellm_subscription_exhausted"
    assert event["subscription_status"] == "allowed"
    assert event["overage_in_use"] is True
    assert "window_reset" not in event
    _assert_safe(event)
    text = format_telegram_message(event)
    assert "overage in use: true" in text
    assert SECRET_SENTINEL not in text
    _assert_safe(text)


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
