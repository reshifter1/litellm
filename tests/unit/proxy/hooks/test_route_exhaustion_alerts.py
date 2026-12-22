import asyncio
import gc
import json
import time
import weakref
from collections.abc import AsyncIterator, Mapping
from types import MappingProxyType, SimpleNamespace

import httpx
import pytest
import respx
from fastapi import HTTPException

import litellm
from litellm.proxy.hooks.route_exhaustion_alerts import (
    GO_USAGE_URL,
    AlertTransport,
    GoUsageHttpAdapter,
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


class MockGoUsageReader:
    def __init__(self, responses: Mapping[str, object]):
        self.responses = dict(responses)
        self.calls: list[str] = []

    async def __call__(self, subscription: str) -> object:
        self.calls.append(subscription)
        value = self.responses.get(subscription)
        if isinstance(value, list):
            value = value.pop(0)
        if callable(value):
            value = value()
        if isinstance(value, BaseException):
            raise value
        return value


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
        deployment_model: str = "openai/mock-shared",
        custom_llm_provider: str | None = None,
    ) -> dict[str, object]:
        public = public_group if public_group is not None else deployment_group
        metadata: dict[str, object] = {
            "deployment_model_name": deployment_group,
            "model_group": public,
            "original_model_group": public,
            "deployment": deployment_model,
            "api_base": URL_SENTINEL,
            "model_info": {"id": deployment_id},
        }
        setattr(self.logging_obj, "_litellm_deployment_group", deployment_group)
        setattr(self.logging_obj, "_litellm_deployment_id", deployment_id)
        if hasattr(self.logging_obj, "_litellm_deployment_order"):
            delattr(self.logging_obj, "_litellm_deployment_order")
        if custom_llm_provider is not None:
            metadata["custom_llm_provider"] = custom_llm_provider
        if previous_models is not None:
            metadata["previous_models"] = previous_models
        if metadata_order is not None:
            metadata["order"] = metadata_order
        return {
            "litellm_call_id": self.client_call_id,
            "litellm_logging_obj": self.logging_obj,
            "model": deployment_model,
            "order": order,
            "api_key": API_KEY_SENTINEL,
            "api_base": URL_SENTINEL,
            "stream": call_stream,
            "messages": [{"role": "user", "content": f"{PROMPT_SENTINEL} {SECRET_SENTINEL}"}],
            "model_info": {"id": deployment_id},
            "metadata": metadata,
            "custom_llm_provider": custom_llm_provider,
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
    with pytest.raises(ProviderError):  # noqa: PT012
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
    with pytest.raises(ProviderError):  # noqa: PT012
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


def _go_usage_body(
    rolling: tuple[str, float | int, str] = ("ok", 0, "2026-12-22T20:00:00Z"),
    weekly: tuple[str, float | int, str] = ("ok", 0, "2026-12-23T00:00:00Z"),
    monthly: tuple[str, float | int, str] = ("ok", 0, "2027-01-01T00:00:00Z"),
    *,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "usage": {
            "rolling": {"status": rolling[0], "percent": rolling[1], "resetsAt": rolling[2]},
            "weekly": {"status": weekly[0], "percent": weekly[1], "resetsAt": weekly[2]},
            "monthly": {"status": monthly[0], "percent": monthly[1], "resetsAt": monthly[2]},
        }
    }
    if extra is not None:
        body.update(extra)
    return body


def _reader_result(status: int, body: object) -> dict[str, object]:
    return {"status": status, "body": body if isinstance(body, str) else json.dumps(body)}


async def _run_go_failure(
    callback: RouteExhaustionAlertCallback,
    *,
    client_call_id: str,
    deployment_id: str,
    model_group: str = "base",
    status_code: int = 429,
    deployment_model: str = "opencode_go/glm-5.3",
    custom_llm_provider: str = "opencode_go",
    message: str = f"go failure {UPSTREAM_ECHO}",
) -> tuple[ProxyRequest, dict[str, object]]:
    request = await ProxyRequest(client_call_id, model_group).bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group=model_group,
        deployment_id=deployment_id,
        order=1,
        deployment_model=deployment_model,
        custom_llm_provider=custom_llm_provider,
    )
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError(message, status_code=status_code),
        None,
    )
    await callback.async_post_call_success_hook(request.data, None, object())
    return request, kwargs


@pytest.mark.asyncio
async def test_go_limit_confirmation_survives_successful_reserve_and_is_off_critical_path() -> None:
    transport = RecordingTransport()
    release_reader = asyncio.Event()

    class GatedReader:
        def __init__(self):
            self.calls: list[str] = []

        async def __call__(self, subscription: str) -> object:
            self.calls.append(subscription)
            await release_reader.wait()
            return _reader_result(
                200,
                _go_usage_body(
                    weekly=("rate-limited", 100, "2026-12-23T00:00:00+00:00"),
                    extra={"secret": SECRET_SENTINEL, "prompt": PROMPT_SENTINEL},
                ),
            )

    reader = GatedReader()
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-1": "cred_go_a"},
    )
    request = await ProxyRequest("req-go-fallback", "base").bind(callback)
    first_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-go-1",
        order=1,
        deployment_model="opencode_go/glm-5.3",
        custom_llm_provider="opencode_go",
    )
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(first_kwargs),
        ProviderError(f"go failed {UPSTREAM_ECHO}", status_code=429),
        None,
    )
    await asyncio.sleep(0)
    assert reader.calls == ["cred_go_a"]
    assert transport.events == []

    second_kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order2",
        order=2,
        deployment_model="openai/mock-shared",
    )
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_success_hook(request.data, None, object())
    assert callback._states == {}
    assert callback._request_token.get() is None
    assert transport.events == []

    release_reader.set()
    await callback.wait_for_background_tasks()
    assert transport.events == [
        {
            "model_group": "base",
            "subscription": "cred_go_a",
            "deployment_id": "dep-go-1",
            "attempt": 1,
            "order": 1,
            "event": "litellm_subscription_exhausted",
            "provider": "opencode_go",
            "windows": [
                {
                    "name": "weekly",
                    "status": "rate-limited",
                    "percent": 100,
                    "reset_at": "2026-12-23T00:00:00.000Z",
                }
            ],
        }
    ]
    event = transport.events[0]
    _assert_safe(event)
    text = format_telegram_message(event)
    assert "LiteLLM subscription exhausted: base" in text
    assert "subscription: cred_go_a" in text
    assert "window weekly: status=rate-limited percent=100 reset=2026-12-23T00:00:00.000Z" in text
    _assert_safe(text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_status", "reader_result"),
    [
        (429, _reader_result(429, _go_usage_body(monthly=("rate-limited", 100, "2027-01-01T00:00:00Z")))),
        (403, _reader_result(403, {"error": {"type": "OtherError"}})),
        (403, _reader_result(200, _go_usage_body())),
        (403, _reader_result(401, {"error": {"type": "EntitlementError"}})),
        (429, _reader_result(200, _go_usage_body())),
        (429, _reader_result(200, "not-json")),
        (429, {"status": 0, "body": ""}),
        (429, None),
    ],
)
async def test_ordinary_go_failure_429_or_403_without_confirmed_usage_is_not_limit(
    failure_status: int, reader_result: object
) -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader({"dep-go-1": reader_result})
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-1": "dep-go-1"},
    )
    await _run_go_failure(
        callback,
        client_call_id="req-go-unconfirmed",
        deployment_id="dep-go-1",
        status_code=failure_status,
    )
    await callback.wait_for_background_tasks()

    assert reader.calls == ["dep-go-1"]
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_go_usage_200_confirms_rolling_weekly_monthly_exhausted_windows() -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader(
        {
            "cred_go_a": _reader_result(
                200,
                _go_usage_body(
                    rolling=("rate-limited", 0, "2026-12-22T20:00:00Z"),
                    weekly=("ok", 100, "2026-12-23T00:00:00+00:00"),
                    monthly=("rate-limited", 100, "2027-01-01T00:00:00Z"),
                ),
            )
        }
    )
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-1": "cred_go_a"},
    )
    await _run_go_failure(callback, client_call_id="req-go-windows", deployment_id="dep-go-1")
    await callback.wait_for_background_tasks()

    assert len(transport.events) == 1
    event = transport.events[0]
    assert [window["name"] for window in event["windows"]] == ["rolling", "weekly", "monthly"]
    assert [window["status"] for window in event["windows"]] == [
        "rate-limited",
        "ok",
        "rate-limited",
    ]
    assert [window["reset_at"] for window in event["windows"]] == [
        "2026-12-22T20:00:00.000Z",
        "2026-12-23T00:00:00.000Z",
        "2027-01-01T00:00:00.000Z",
    ]
    _assert_safe(event)


@pytest.mark.asyncio
async def test_go_subscription_dedupe_uses_subscription_window_and_resets_at() -> None:
    transport = RecordingTransport()
    weekly_r1 = _reader_result(200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z")))
    weekly_r2 = _reader_result(200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-30T00:00:00Z")))
    monthly_r3 = _reader_result(200, _go_usage_body(monthly=("rate-limited", 100, "2027-02-01T00:00:00Z")))
    reader = MockGoUsageReader(
        {
            "cred_go_a": [weekly_r1, weekly_r1, weekly_r2, monthly_r3],
            "cred_go_b": [weekly_r2],
        }
    )
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={
            "dep-go-1": "cred_go_a",
            "dep-go-2": "cred_go_a",
            "dep-go-3": "cred_go_b",
        },
    )

    await _run_go_failure(callback, client_call_id="req-go-1", deployment_id="dep-go-1")
    await callback.wait_for_background_tasks()
    await _run_go_failure(callback, client_call_id="req-go-2", deployment_id="dep-go-2")
    await callback.wait_for_background_tasks()
    await _run_go_failure(callback, client_call_id="req-go-3", deployment_id="dep-go-1")
    await callback.wait_for_background_tasks()
    await _run_go_failure(callback, client_call_id="req-go-4", deployment_id="dep-go-3")
    await callback.wait_for_background_tasks()
    await _run_go_failure(callback, client_call_id="req-go-5", deployment_id="dep-go-1")
    await callback.wait_for_background_tasks()

    assert reader.calls == ["cred_go_a", "cred_go_a", "cred_go_a", "cred_go_b", "cred_go_a"]
    assert len(transport.events) == 4
    assert [event["subscription"] for event in transport.events] == [
        "cred_go_a",
        "cred_go_a",
        "cred_go_b",
        "cred_go_a",
    ]
    assert [event["windows"][0]["name"] for event in transport.events] == [
        "weekly",
        "weekly",
        "weekly",
        "monthly",
    ]
    assert [event["windows"][0]["reset_at"] for event in transport.events] == [
        "2026-12-23T00:00:00.000Z",
        "2026-12-30T00:00:00.000Z",
        "2026-12-30T00:00:00.000Z",
        "2027-02-01T00:00:00.000Z",
    ]
    for event in transport.events:
        _assert_safe(event)


@pytest.mark.asyncio
async def test_go_403_entitlement_error_is_separate_access_lost_signal() -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader(
        {
            "cred_go_a": [
                _reader_result(403, {"error": {"code": "EntitlementError", "message": SECRET_SENTINEL}}),
                _reader_result(403, {"error": {"type": "EntitlementError"}}),
            ]
        }
    )
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-1": "cred_go_a"},
    )

    await _run_go_failure(callback, client_call_id="req-go-access-1", deployment_id="dep-go-1", status_code=403)
    await callback.wait_for_background_tasks()
    await _run_go_failure(callback, client_call_id="req-go-access-2", deployment_id="dep-go-1", status_code=403)
    await callback.wait_for_background_tasks()

    assert len(transport.events) == 1
    event = transport.events[0]
    assert event == {
        "model_group": "base",
        "subscription": "cred_go_a",
        "deployment_id": "dep-go-1",
        "attempt": 1,
        "order": 1,
        "event": "litellm_subscription_access_lost",
        "provider": "opencode_go",
        "usage_status": 403,
        "reason": "EntitlementError",
    }
    _assert_safe(event)
    text = format_telegram_message(event)
    assert "LiteLLM subscription access lost: base" in text
    assert "usage status: 403" in text
    assert "reason: EntitlementError" in text
    assert SECRET_SENTINEL not in text
    _assert_safe(text)


@pytest.mark.asyncio
async def test_go_usage_reader_failure_is_isolated_and_safe(caplog) -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader({"cred_go_a": RuntimeError(f"reader down {SECRET_SENTINEL} {UPSTREAM_ECHO}")})
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-1": "cred_go_a"},
    )
    request = await ProxyRequest("req-go-reader-fail", "base").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-go-1",
        order=1,
        deployment_model="opencode_go/glm-5.3",
        custom_llm_provider="opencode_go",
    )
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError("go failed", status_code=429),
        None,
    )
    response = await request.fail(callback, ProviderError("go failed", status_code=429))
    await callback.wait_for_background_tasks()

    assert isinstance(response, HTTPException)
    assert response.status_code == 429
    assert [event["event"] for event in transport.events] == ["litellm_route_exhausted"]
    _assert_safe(transport.events[0])
    _assert_safe(response.detail)
    assert SECRET_SENTINEL not in caplog.text
    assert UPSTREAM_ECHO not in caplog.text
    assert callback._states == {}
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_confirmed_go_limit_keeps_single_separate_route_exhausted_event_on_full_failure() -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader(
        {"cred_go_a": _reader_result(200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z")))}
    )
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-1": "cred_go_a"},
    )
    request = await ProxyRequest("req-go-total", "base").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-go-1",
        order=1,
        deployment_model="opencode_go/glm-5.3",
        custom_llm_provider="opencode_go",
    )
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError(f"go failed {UPSTREAM_ECHO} {PROMPT_SENTINEL}", status_code=429),
        None,
    )
    response = await request.fail(
        callback, ProviderError(f"final failed {UPSTREAM_ECHO} {PROMPT_SENTINEL}", status_code=502)
    )
    await callback.wait_for_background_tasks()

    events = [event["event"] for event in transport.events]
    assert events.count("litellm_route_exhausted") == 1
    assert events.count("litellm_subscription_exhausted") == 1
    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    for event in transport.events:
        _assert_safe(event)
    _assert_safe(response.detail)
    assert callback._states == {}


@pytest.mark.asyncio
async def test_chatgpt_and_client_error_type_metadata_are_not_classified_without_go_confirmation() -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader(
        {"dep-chatgpt": _reader_result(200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z")))}
    )
    callback = RouteExhaustionAlertCallback(transport=transport, go_usage_reader=reader)
    request = await ProxyRequest("req-chatgpt", "base").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-chatgpt",
        order=1,
        deployment_model="chatgpt/gpt-6.3-astra",
    )
    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    metadata["error_type"] = "provider.go-limit"
    metadata["subscription"] = "dep-chatgpt"
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError("usage limit", status_code=429),
        None,
    )
    await callback.async_post_call_success_hook(request.data, None, object())
    await callback.wait_for_background_tasks()

    assert reader.calls == []
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_go_usage_http_adapter_uses_fixed_url_server_binding_and_single_request() -> None:
    calls: list[tuple[str, dict[str, str], float]] = []
    api_key = f"go-usage-key-{SECRET_SENTINEL}"
    usage_body = json.dumps(_go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z")))

    async def http_get(url: str, headers: Mapping[str, str], timeout: float) -> object:
        calls.append((url, dict(headers), timeout))
        if len(calls) == 1:
            return SimpleNamespace(status_code=200, text=usage_body)
        return SimpleNamespace(
            status_code=302,
            headers={"location": f"https://evil.example/{SECRET_SENTINEL}"},
            text="",
        )

    adapter = GoUsageHttpAdapter(
        {"cred_native_go": api_key},
        http_get=http_get,
        timeout_seconds=2.5,
        max_response_bytes=4096,
        session="server-session-1",
        user_agent="server-agent/1.0",
    )

    result = await adapter("cred_native_go")
    assert result == {"status": 200, "body": usage_body}
    assert calls == [
        (
            GO_USAGE_URL,
            {
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "x-opencode-session": "server-session-1",
                "User-Agent": "server-agent/1.0",
            },
            2.5,
        )
    ]
    assert SECRET_SENTINEL not in json.dumps(result)
    assert await adapter("cred_unknown") is None
    assert await adapter(f"bad {SECRET_SENTINEL}") is None
    assert len(calls) == 1

    redirected = await adapter("cred_native_go")
    assert len(calls) == 2
    assert redirected == {"status": 302, "body": ""}
    assert calls[1][0] == GO_USAGE_URL


@pytest.mark.asyncio
async def test_go_usage_http_adapter_bounds_timeout_response_and_isolates_errors() -> None:
    secret = f"go-usage-secret-{SECRET_SENTINEL}"

    async def slow_get(url: str, headers: Mapping[str, str], timeout: float) -> object:
        await asyncio.sleep(1)
        return SimpleNamespace(status_code=200, text="{}")

    started = time.monotonic()
    slow_adapter = GoUsageHttpAdapter({"cred_go": secret}, http_get=slow_get, timeout_seconds=0.01)
    assert await slow_adapter("cred_go") == {"status": 0, "body": ""}
    assert time.monotonic() - started < 0.5

    async def huge_get(url: str, headers: Mapping[str, str], timeout: float) -> object:
        return SimpleNamespace(
            status_code=200,
            text=json.dumps(_go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z"))) + "x" * 1024,
        )

    huge_adapter = GoUsageHttpAdapter({"cred_go": secret}, http_get=huge_get, timeout_seconds=1, max_response_bytes=128)
    assert await huge_adapter("cred_go") == {"status": 200, "body": ""}

    async def broken_get(url: str, headers: Mapping[str, str], timeout: float) -> object:
        raise RuntimeError(f"boom {secret}")

    broken_adapter = GoUsageHttpAdapter({"cred_go": secret}, http_get=broken_get, timeout_seconds=1)
    result = await broken_adapter("cred_go")
    assert result == {"status": 0, "body": ""}
    assert secret not in repr(result)


@pytest.mark.asyncio
async def test_callback_integration_with_synthetic_native_go_reserve_dedup_and_errors() -> None:
    transport = RecordingTransport()
    usage_responses: list[object] = [
        (200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z"))),
        (200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z"))),
        (403, {"error": {"type": "EntitlementError", "message": SECRET_SENTINEL}}),
        RuntimeError(f"usage reader failed {UPSTREAM_ECHO} {SECRET_SENTINEL}"),
    ]
    usage_calls: list[tuple[str, dict[str, str], float]] = []
    usage_key = f"go-usage-key-{SECRET_SENTINEL}"

    async def usage_http_get(url: str, headers: Mapping[str, str], timeout: float) -> object:
        usage_calls.append((url, dict(headers), timeout))
        item = usage_responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        status, body = item if isinstance(item, tuple) else (0, "")
        assert isinstance(status, int)
        return SimpleNamespace(
            status_code=status,
            text=body if isinstance(body, str) else json.dumps(body),
        )

    reader = GoUsageHttpAdapter(
        {"cred_native_go": usage_key},
        http_get=usage_http_get,
        timeout_seconds=1.5,
        max_response_bytes=4096,
        session="server-go-session",
        user_agent="server-go-agent/1.0",
    )
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-native-go": "cred_native_go"},
    )

    async def reserved_request(index: int) -> tuple[object, str]:
        request = await ProxyRequest(f"req-native-go-{index}", "base").bind(callback)
        kwargs = request.deployment_kwargs(
            deployment_group="base",
            deployment_id="dep-native-go",
            order=1,
            deployment_model="opencode_go/deepseek-v4.1-flash",
            custom_llm_provider="opencode_go",
        )
        await callback.async_pre_call_deployment_hook(kwargs, None)
        with pytest.raises(litellm.RateLimitError) as excinfo:
            await litellm.acompletion(
                model="opencode_go/deepseek-v4.1-flash",
                api_key="synthetic-native-go-key",
                api_base="https://opencode.ai/inference/go/openai/v1",
                messages=[{"role": "user", "content": f"native go {index} {PROMPT_SENTINEL}"}],
                max_retries=0,
            )
        native_error = excinfo.value
        assert native_error.status_code == 429
        await callback.async_post_call_failure_deployment_hook(
            request.failure_deployment_data(kwargs), native_error, None
        )
        reserve = await litellm.acompletion(
            model="openai/gpt-4o-mini",
            api_key="synthetic-openai-key",
            api_base="https://api.openai.com/v1",
            messages=[{"role": "user", "content": "reserve"}],
            max_retries=0,
        )
        reserve_kwargs = request.deployment_kwargs(
            deployment_group="base",
            deployment_id="dep-reserve",
            order=2,
            deployment_model="openai/gpt-4o-mini",
            custom_llm_provider="openai",
        )
        await callback.async_pre_call_deployment_hook(reserve_kwargs, None)
        await callback.async_post_call_success_hook(request.data, None, reserve)
        await callback.wait_for_background_tasks()
        return reserve, str(reserve.choices[0].message.content)

    reserve_body = {
        "id": "chatcmpl-reserve",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "FALLBACK_OK"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with respx.mock(using="httpx") as mock:
        go_route = mock.post("https://opencode.ai/inference/go/openai/v1/chat/completions").mock(
            return_value=httpx.Response(
                429,
                json={
                    "error": {
                        "message": f"Usage limit reached {PROMPT_SENTINEL}",
                        "type": "rate_limit_error",
                    }
                },
            )
        )
        reserve_route = mock.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=reserve_body)
        )
        _reserve1, text1 = await reserved_request(1)
        assert text1 == "FALLBACK_OK"
        assert len(transport.events) == 1
        assert transport.events[0]["event"] == "litellm_subscription_exhausted"
        assert go_route.call_count == 1
        assert reserve_route.call_count == 1

        _reserve2, text2 = await reserved_request(2)
        assert text2 == "FALLBACK_OK"
        assert len(transport.events) == 1
        assert go_route.call_count == 2
        assert reserve_route.call_count == 2

        _reserve3, text3 = await reserved_request(3)
        assert text3 == "FALLBACK_OK"
        assert [event["event"] for event in transport.events] == [
            "litellm_subscription_exhausted",
            "litellm_subscription_access_lost",
        ]
        assert go_route.call_count == 3
        assert reserve_route.call_count == 3

        _reserve4, text4 = await reserved_request(4)
        assert text4 == "FALLBACK_OK"
        assert len(transport.events) == 2
        assert go_route.call_count == 4
        assert reserve_route.call_count == 4

    assert len(usage_calls) == 4
    assert all(url == GO_USAGE_URL for url, _headers, _timeout in usage_calls)
    assert all(timeout == 1.5 for _url, _headers, timeout in usage_calls)
    assert all(headers["Authorization"] == f"Bearer {usage_key}" for _url, headers, _timeout in usage_calls)
    assert all(headers["x-opencode-session"] == "server-go-session" for _url, headers, _timeout in usage_calls)
    assert all(headers["User-Agent"] == "server-go-agent/1.0" for _url, headers, _timeout in usage_calls)
    assert [event["event"] for event in transport.events] == [
        "litellm_subscription_exhausted",
        "litellm_subscription_access_lost",
    ]
    limit_event, access_event = transport.events
    assert limit_event["subscription"] == "cred_native_go"
    assert limit_event["deployment_id"] == "dep-native-go"
    assert limit_event["windows"] == [
        {
            "name": "weekly",
            "status": "rate-limited",
            "percent": 100,
            "reset_at": "2026-12-23T00:00:00.000Z",
        }
    ]
    assert access_event["subscription"] == "cred_native_go"
    assert access_event["reason"] == "EntitlementError"
    for event in transport.events:
        _assert_safe(event)
        text = format_telegram_message(event)
        _assert_safe(text)
        assert usage_key not in text
        assert "synthetic-native-go-key" not in text
    assert callback._states == {}
    assert callback._request_token.get() is None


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


@pytest.mark.asyncio
async def test_strict_isolation_ignores_metadata_spoof_for_smm() -> None:
    transport = RecordingTransport()

    async def reader(subscription: str) -> object:
        raise AssertionError("usage reader must not be called for SMM")

    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"known_go_id": "cred_go"},
    )
    request = await ProxyRequest("req-smm-spoof", "smm").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="smm",
        deployment_id="dep-smm",
        order=1,
        public_group="base",
        deployment_model="openrouter/mock-smm",
        custom_llm_provider="openrouter",
    )
    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    metadata.update(
        {
            "deployment_model_name": "base",
            "model_group": "base",
            "original_model_group": "base",
            "model_info": {"id": "known_go_id"},
            "custom_llm_provider": "opencode_go",
            "deployment": "opencode_go/deepseek-v4.1-flash",
            "subscription": "cred_go",
            "order": 99,
        }
    )
    assert not any(str(key).startswith("_litellm_deployment") for key in metadata)

    await callback.async_pre_call_deployment_hook(kwargs, None)
    assert callback._states == {}
    assert not hasattr(request.logging_obj, callback._TOKEN_ATTRIBUTE)

    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError("smm failure before output", status_code=502),
        None,
    )

    async def upstream() -> AsyncIterator[object]:
        yield {"choices": [{"delta": {"content": "SMM_BEFORE"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    chunks = [chunk async for chunk in callback.async_post_call_streaming_iterator_hook(None, upstream(), request.data)]
    assert chunks == [
        {"choices": [{"delta": {"content": "SMM_BEFORE"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    response = await request.fail(callback, ProviderError("smm final error", status_code=502))
    assert response is None
    assert transport.events == []
    assert callback._states == {}
    assert callback._request_token.get() is None
    assert not hasattr(request.logging_obj, callback._TOKEN_ATTRIBUTE)


@pytest.mark.asyncio
async def test_go_usage_requires_explicit_known_server_deployment_id_mapping() -> None:
    transport = RecordingTransport()
    reader_calls: list[str] = []

    async def reader(subscription: str) -> object:
        reader_calls.append(subscription)
        return _reader_result(200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z")))

    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"known_go_id": "cred_go"},
    )
    request = await ProxyRequest("req-unknown-go", "base").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="unknown_go_id",
        order=1,
        deployment_model="opencode_go/glm-5.3",
        custom_llm_provider="opencode_go",
    )
    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    metadata.update(
        {
            "model_info": {"id": "known_go_id"},
            "custom_llm_provider": "opencode_go",
            "deployment": "opencode_go/glm-5.3",
            "subscription": "cred_go",
        }
    )

    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError("go 429", status_code=429),
        None,
    )
    await callback.async_post_call_success_hook(request.data, None, object())
    await callback.wait_for_background_tasks()

    assert reader_calls == []
    assert transport.events == []
    assert callback._states == {}


@pytest.mark.asyncio
async def test_attempt_ordinal_and_server_order_are_distinct_when_cooldown_skips_first_deployment() -> None:
    transport = RecordingTransport()
    reader = MockGoUsageReader(
        {"cred_go": _reader_result(200, _go_usage_body(weekly=("rate-limited", 100, "2026-12-23T00:00:00Z")))}
    )
    callback = RouteExhaustionAlertCallback(
        transport=transport,
        go_usage_reader=reader,
        go_subscription_by_deployment={"dep-go-order2": "cred_go"},
    )
    request = await ProxyRequest("req-order2-only", "base").bind(callback)
    kwargs = request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-go-order2",
        order=2,
        deployment_model="opencode_go/glm-5.3",
        custom_llm_provider="opencode_go",
    )
    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    setattr(request.logging_obj, "_litellm_deployment_order", 2)
    kwargs["order"] = 99
    metadata["order"] = 99
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        request.failure_deployment_data(kwargs),
        ProviderError("go 429", status_code=429),
        None,
    )
    await callback.async_post_call_success_hook(request.data, None, object())
    await callback.wait_for_background_tasks()

    assert transport.events == [
        {
            "model_group": "base",
            "subscription": "cred_go",
            "deployment_id": "dep-go-order2",
            "attempt": 1,
            "order": 2,
            "event": "litellm_subscription_exhausted",
            "provider": "opencode_go",
            "windows": [
                {
                    "name": "weekly",
                    "status": "rate-limited",
                    "percent": 100,
                    "reset_at": "2026-12-23T00:00:00.000Z",
                }
            ],
        }
    ]

    total_request = await ProxyRequest("req-order2-total", "base").bind(callback)
    total_kwargs = total_request.deployment_kwargs(
        deployment_group="base",
        deployment_id="dep-base-order2",
        order=2,
    )
    total_metadata = total_kwargs["metadata"]
    assert isinstance(total_metadata, dict)
    setattr(total_request.logging_obj, "_litellm_deployment_order", 2)
    total_kwargs["order"] = 99
    total_metadata["order"] = 99
    await callback.async_pre_call_deployment_hook(total_kwargs, None)
    response = await total_request.fail(callback, ProviderError("final failure", status_code=502))

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert len(transport.events) == 2
    route_event = transport.events[1]
    assert route_event["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "dep-base-order2",
            "order": 2,
            "status_code": 502,
            "error_type": "ProviderError",
        }
    ]
    assert response.detail["attempts"] == route_event["attempts"]
