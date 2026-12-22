import json
import logging
import traceback
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from litellm.proxy.hooks import owner_alert_transport
from litellm.proxy.hooks.owner_alert_transport import (
    OwnerAlertTransport,
    OwnerAlertTransportError,
)
from litellm.proxy.hooks.route_exhaustion_alerts import (
    GO_USAGE_URL,
    GoUsageHttpAdapter,
    RouteExhaustionAlertCallback,
    format_telegram_message,
)

TOKEN_SENTINEL = "123456789:TEST_TOKEN_NOT_REAL"
CHAT_ID_SENTINEL = "700000001"
PROXY_SENTINEL = "http://proxy-user:proxy-pass@127.0.0.1:18081"
TIMEOUT_SECONDS = 3.5
RAW_PROMPT_SENTINEL = "RAW_PROMPT_SENTINEL"
RAW_KEY_SENTINEL = "sk-test-not-a-real-key"
RESPONSE_SENTINEL = "RESPONSE_BODY_SENTINEL"
EVENT: dict[str, object] = {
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
        }
    ],
}


def _make_transport(
    handler: Callable[[httpx.Request], object],
    *,
    bot_token: str = TOKEN_SENTINEL,
    chat_id: str = CHAT_ID_SENTINEL,
    proxy_url: str = PROXY_SENTINEL,
    timeout_seconds: float = TIMEOUT_SECONDS,
) -> tuple[OwnerAlertTransport, list[tuple[str, float]]]:
    factory_calls: list[tuple[str, float]] = []

    def client_factory(configured_proxy: str, configured_timeout: float) -> httpx.AsyncClient:
        factory_calls.append((configured_proxy, configured_timeout))
        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=httpx.Timeout(configured_timeout),
            follow_redirects=False,
            trust_env=False,
        )

    transport = OwnerAlertTransport(
        bot_token=bot_token,
        chat_id=chat_id,
        proxy_url=proxy_url,
        timeout_seconds=timeout_seconds,
        client_factory=client_factory,
    )
    return transport, factory_calls


def _assert_sanitized_error(exc: BaseException, forbidden: tuple[str, ...]) -> None:
    assert isinstance(exc, OwnerAlertTransportError)
    rendered = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    text = f"{exc}\n{exc!r}\n{rendered}"
    for value in forbidden:
        assert value not in text
    assert exc.__context__ is None
    assert exc.__cause__ is None


@pytest.mark.asyncio
async def test_send_posts_safe_formatted_message_to_fixed_recipient() -> None:
    requests: list[httpx.Request] = []
    bodies: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        bodies.append(await request.aread())
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    transport, factory_calls = _make_transport(handler)
    event = {
        **EVENT,
        "messages": [{"role": "user", "content": RAW_PROMPT_SENTINEL}],
        "prompt": RAW_PROMPT_SENTINEL,
        "url": "https://upstream.invalid/v1",
        "api_key": RAW_KEY_SENTINEL,
        "headers": {"Authorization": f"Bearer {RAW_KEY_SENTINEL}"},
        "traceback": f"Traceback {RAW_KEY_SENTINEL}",
        "chat_id": "999999999",
        "recipient": "999999999",
        "owner_chat_id": "999999999",
        "proxy_url": "http://evil.invalid:3128",
        "text": "client override text",
    }

    result = await transport.send(event)

    assert result is None
    assert len(requests) == 1
    assert len(bodies) == 1
    assert factory_calls == [(PROXY_SENTINEL, TIMEOUT_SECONDS)]
    assert requests[0].method == "POST"
    assert str(requests[0].url) == f"https://api.telegram.org/bot{TOKEN_SENTINEL}/sendMessage"
    expected_text = format_telegram_message(event)
    assert "LiteLLM route exhausted: base" in expected_text
    payload = json.loads(bodies[0])
    assert payload == {
        "chat_id": CHAT_ID_SENTINEL,
        "text": expected_text,
        "disable_web_page_preview": True,
    }
    forbidden = (
        RAW_PROMPT_SENTINEL,
        RAW_KEY_SENTINEL,
        "upstream.invalid",
        "999999999",
        "evil.invalid",
        "client override text",
    )
    for value in forbidden:
        assert value not in payload["text"]


@pytest.mark.asyncio
async def test_each_transport_keeps_its_own_fixed_recipient_and_token() -> None:
    received_a: list[tuple[str, object]] = []
    received_b: list[tuple[str, object]] = []

    async def handler_a(request: httpx.Request) -> httpx.Response:
        received_a.append((str(request.url), json.loads(await request.aread())["chat_id"]))
        return httpx.Response(200, json={"ok": True})

    async def handler_b(request: httpx.Request) -> httpx.Response:
        received_b.append((str(request.url), json.loads(await request.aread())["chat_id"]))
        return httpx.Response(200, json={"ok": True})

    token_a = "111111111:TEST_TOKEN_A"
    token_b = "222222222:TEST_TOKEN_B"
    transport_a, _ = _make_transport(
        handler_a,
        bot_token=token_a,
        chat_id="800000001",
        proxy_url="http://127.0.0.1:18081",
    )
    transport_b, _ = _make_transport(
        handler_b,
        bot_token=token_b,
        chat_id="800000002",
        proxy_url="http://127.0.0.1:18082",
    )
    event = {"event": "litellm_route_exhausted", "model_group": "smart", "chat_id": "999999999"}

    await transport_a.send(event)
    await transport_b.send(event)

    assert received_a == [(f"https://api.telegram.org/bot{token_a}/sendMessage", "800000001")]
    assert received_b == [(f"https://api.telegram.org/bot{token_b}/sendMessage", "800000002")]


@pytest.mark.parametrize(
    "overrides",
    [
        {"bot_token": ""},
        {"bot_token": "TEST_WITHOUT_COLON"},
        {"bot_token": TOKEN_SENTINEL + "/path"},
        {"bot_token": TOKEN_SENTINEL + "?x=1"},
        {"bot_token": TOKEN_SENTINEL + " "},
        {"chat_id": ""},
        {"chat_id": "0"},
        {"chat_id": "-100123"},
        {"chat_id": "owner_username"},
        {"chat_id": True},
        {"chat_id": "123 456"},
        {"proxy_url": ""},
        {"proxy_url": "   "},
        {"proxy_url": "ftp://proxy-user:proxy-pass@127.0.0.1:18081"},
        {"proxy_url": "http://proxy-user:proxy-pass@:18081"},
        {"proxy_url": "http://127.0.0.1:notaport"},
        {"proxy_url": "http://127.0.0.1:18081\n"},
        {"proxy_url": "http://127.0.0.1:18081?x=1"},
        {"proxy_url": "http://127.0.0.1:18081#fragment"},
        {"timeout_seconds": 0},
        {"timeout_seconds": -1.0},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": True},
    ],
)
def test_constructor_rejects_invalid_server_parameters(overrides: Mapping[str, object]) -> None:
    parameters: dict[str, object] = {
        "bot_token": TOKEN_SENTINEL,
        "chat_id": CHAT_ID_SENTINEL,
        "proxy_url": PROXY_SENTINEL,
        "timeout_seconds": TIMEOUT_SECONDS,
    }
    parameters.update(overrides)
    with pytest.raises(ValueError, match=r"invalid|required") as exc_info:
        OwnerAlertTransport(**parameters)
    message = str(exc_info.value)
    for value in (TOKEN_SENTINEL, "TEST_TOKEN_NOT_REAL", PROXY_SENTINEL, "proxy-pass", "notaport"):
        assert value not in message


def test_constructor_requires_explicit_proxy() -> None:
    with pytest.raises(TypeError):
        OwnerAlertTransport(bot_token=TOKEN_SENTINEL, chat_id=CHAT_ID_SENTINEL)


def test_default_client_factory_uses_explicit_proxy_and_no_redirect_or_env(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(owner_alert_transport.httpx, "AsyncClient", FakeClient)
    client = owner_alert_transport._default_http_client(PROXY_SENTINEL, TIMEOUT_SECONDS)

    assert isinstance(client, FakeClient)
    assert captured["proxy"] == PROXY_SENTINEL
    assert captured["follow_redirects"] is False
    assert captured["trust_env"] is False
    timeout = captured["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout == httpx.Timeout(TIMEOUT_SECONDS)
    assert "mounts" not in captured
    assert "transport" not in captured
    assert "verify" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (200, json.dumps({"ok": False, "description": f"denied {TOKEN_SENTINEL} {RESPONSE_SENTINEL}"}).encode()),
        (200, json.dumps({"ok": "true", "description": RESPONSE_SENTINEL}).encode()),
        (200, json.dumps({"ok": 1, "description": RESPONSE_SENTINEL}).encode()),
        (200, json.dumps({"result": {"message_id": 1}, "description": RESPONSE_SENTINEL}).encode()),
        (200, json.dumps([True, RESPONSE_SENTINEL]).encode()),
        (200, f"not-json {RESPONSE_SENTINEL}".encode()),
        (200, b""),
        (
            429,
            json.dumps(
                {"ok": False, "description": f"rate limited {RESPONSE_SENTINEL}", "parameters": {"retry_after": 3}}
            ).encode(),
        ),
        (500, json.dumps({"ok": True, "description": RESPONSE_SENTINEL}).encode()),
    ],
)
async def test_send_requires_http_200_and_ok_true_without_retry_or_body_leak(status_code: int, body: bytes) -> None:
    request_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(status_code, content=body)

    transport, factory_calls = _make_transport(handler)
    with pytest.raises(OwnerAlertTransportError) as exc_info:
        await transport.send(EVENT)

    assert request_count == 1
    assert len(factory_calls) == 1
    _assert_sanitized_error(
        exc_info.value,
        (TOKEN_SENTINEL, "TEST_TOKEN_NOT_REAL", PROXY_SENTINEL, "proxy-pass", RESPONSE_SENTINEL),
    )
    if status_code == 200:
        assert "telegram alert response was not accepted" in str(exc_info.value)
    else:
        assert f"HTTP {status_code}" in str(exc_info.value)


@pytest.mark.asyncio
async def test_send_rejects_oversized_response_body() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (owner_alert_transport._MAX_RESPONSE_BYTES + 1))

    transport, _ = _make_transport(handler)
    with pytest.raises(OwnerAlertTransportError) as exc_info:
        await transport.send(EVENT)
    _assert_sanitized_error(exc_info.value, (TOKEN_SENTINEL, PROXY_SENTINEL))
    assert "too large" in str(exc_info.value)


@pytest.mark.asyncio
async def test_send_rejects_redirect_without_following_it() -> None:
    request_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            302,
            headers={"Location": f"https://redirect.invalid/{TOKEN_SENTINEL}?proxy={PROXY_SENTINEL}"},
            json={"ok": True, "description": RESPONSE_SENTINEL},
        )

    transport, factory_calls = _make_transport(handler)
    with pytest.raises(OwnerAlertTransportError) as exc_info:
        await transport.send(EVENT)

    assert request_count == 1
    assert len(factory_calls) == 1
    _assert_sanitized_error(
        exc_info.value,
        (TOKEN_SENTINEL, PROXY_SENTINEL, "redirect.invalid", RESPONSE_SENTINEL),
    )
    assert "HTTP 302" in str(exc_info.value)


@pytest.mark.asyncio
async def test_send_timeout_is_single_attempt_and_sanitized() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout(f"timeout {TOKEN_SENTINEL} {PROXY_SENTINEL}")

    transport, factory_calls = _make_transport(handler)
    with pytest.raises(OwnerAlertTransportError) as exc_info:
        await transport.send(EVENT)

    assert attempts == 1
    assert factory_calls == [(PROXY_SENTINEL, TIMEOUT_SECONDS)]
    _assert_sanitized_error(exc_info.value, (TOKEN_SENTINEL, PROXY_SENTINEL, "proxy-pass"))
    assert str(exc_info.value) == "telegram alert request failed"


@pytest.mark.asyncio
async def test_send_wraps_proxy_exception_without_secret_in_context_or_traceback() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ProxyError(f"proxy failed {PROXY_SENTINEL} for url {request.url}")

    transport, factory_calls = _make_transport(handler)
    with pytest.raises(OwnerAlertTransportError) as exc_info:
        await transport.send(EVENT)

    assert attempts == 1
    assert len(factory_calls) == 1
    _assert_sanitized_error(
        exc_info.value,
        (TOKEN_SENTINEL, "TEST_TOKEN_NOT_REAL", PROXY_SENTINEL, "proxy-pass", "proxy-user"),
    )
    assert str(exc_info.value) == "telegram alert request failed"


@pytest.mark.asyncio
async def test_httpx_and_httpcore_logs_are_suppressed_only_during_send(caplog: pytest.LogCaptureFixture) -> None:
    logger_names = (
        "httpx",
        "httpcore",
        "httpcore.connection",
        "httpcore.http11",
        "httpcore.http2",
        "httpcore.proxy",
        "httpcore.socks",
    )
    for name in logger_names:
        caplog.set_level(logging.DEBUG, logger=name)
    markers = ("POST_SEND_HTTPX_MARKER", "POST_SEND_HTTPCORE_MARKER")

    async def handler(request: httpx.Request) -> httpx.Response:
        logging.getLogger("httpcore.proxy").debug("proxy connect %s token %s", PROXY_SENTINEL, TOKEN_SENTINEL)
        logging.getLogger("httpcore.http11").info("request headers %s", TOKEN_SENTINEL)
        return httpx.Response(200, json={"ok": True})

    transport, _ = _make_transport(handler)
    await transport.send(EVENT)

    assert TOKEN_SENTINEL not in caplog.text
    assert "TEST_TOKEN_NOT_REAL" not in caplog.text
    assert PROXY_SENTINEL not in caplog.text
    assert "proxy-pass" not in caplog.text
    assert "127.0.0.1:18081" not in caplog.text

    logging.getLogger("httpx").info("probe %s", markers[0])
    logging.getLogger("httpcore.http11").info("probe %s", markers[1])
    assert markers[0] in caplog.text
    assert markers[1] in caplog.text
    assert TOKEN_SENTINEL not in caplog.text
    assert PROXY_SENTINEL not in caplog.text


class GoRateLimitError(Exception):
    status_code = 429


class ServiceUnavailableError(Exception):
    status_code = 503


class BadGatewayError(Exception):
    status_code = 502


def _usage_body() -> dict[str, object]:
    return {
        "usage": {
            "weekly": {
                "status": "rate-limited",
                "percent": 100,
                "resetsAt": "2026-12-23T00:00:00Z",
            }
        }
    }


def _go_http_get(handler: Callable[[httpx.Request], Awaitable[httpx.Response]]) -> Callable:
    async def http_get(url: str, headers: Mapping[str, str], timeout: float) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.get(url, headers=headers)

    return http_get


def _deployment_kwargs(
    data: Mapping[str, object],
    *,
    deployment_id: str,
    order: int,
    deployment_model: str = "openai/mock",
    provider: str | None = None,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "deployment_model_name": "base",
        "model_group": "base",
        "original_model_group": "base",
        "deployment": deployment_model,
        "api_base": "https://upstream.invalid/v1",
        "model_info": {"id": deployment_id},
    }
    logging_obj = data.get("litellm_logging_obj")
    if logging_obj is not None:
        setattr(logging_obj, "_litellm_deployment_group", "base")
        setattr(logging_obj, "_litellm_deployment_id", deployment_id)
        if hasattr(logging_obj, "_litellm_deployment_order"):
            delattr(logging_obj, "_litellm_deployment_order")
    if provider is not None:
        metadata["custom_llm_provider"] = provider
    return {
        "litellm_call_id": data.get("litellm_call_id"),
        "litellm_logging_obj": data.get("litellm_logging_obj"),
        "model": deployment_model,
        "order": order,
        "api_key": RAW_KEY_SENTINEL,
        "api_base": "https://upstream.invalid/v1",
        "messages": [{"role": "user", "content": f"{RAW_PROMPT_SENTINEL} {RAW_KEY_SENTINEL}"}],
        "model_info": {"id": deployment_id},
        "metadata": metadata,
        "custom_llm_provider": provider,
    }


async def _bind_request(callback: RouteExhaustionAlertCallback, call_id: str) -> dict[str, object]:
    logging_obj = SimpleNamespace(litellm_call_id=call_id)
    data: dict[str, object] = {
        "litellm_call_id": call_id,
        "model": "base",
        "metadata": {"litellm_call_id": call_id, "order": 99},
        "litellm_logging_obj": logging_obj,
    }
    await callback.async_pre_call_hook(None, None, data, "acompletion")
    return data


@pytest.mark.asyncio
async def test_callback_go_adapter_owner_transport_mock_http_chain_reserve_dedup_and_full_failure() -> None:
    usage_responses = [(200, _usage_body()), (200, _usage_body())]
    go_requests: list[httpx.Request] = []

    async def go_handler(request: httpx.Request) -> httpx.Response:
        go_requests.append(request)
        status, body = usage_responses.pop(0)
        return httpx.Response(status, json=body)

    usage_key = f"go-usage-key-{RAW_KEY_SENTINEL}"
    go_adapter = GoUsageHttpAdapter(
        {"cred_native_go": usage_key},
        http_get=_go_http_get(go_handler),
        timeout_seconds=1.5,
    )
    telegram_requests: list[tuple[httpx.Request, dict[str, object]]] = []

    async def telegram_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(await request.aread())
        telegram_requests.append((request, payload))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(telegram_requests)}})

    owner_transport, factory_calls = _make_transport(telegram_handler)
    callback = RouteExhaustionAlertCallback(
        transport=owner_transport,
        go_usage_reader=go_adapter,
        go_subscription_by_deployment={"dep-native-go": "cred_native_go"},
    )

    async def fail_go_then_reserve_success(index: int) -> None:
        data = await _bind_request(callback, f"req-native-go-{index}")
        go_kwargs = _deployment_kwargs(
            data,
            deployment_id="dep-native-go",
            order=1,
            deployment_model="opencode_go/deepseek-v4.1-flash",
            provider="opencode_go",
        )
        await callback.async_pre_call_deployment_hook(go_kwargs, None)
        await callback.async_post_call_failure_deployment_hook(
            MappingProxyType(go_kwargs),
            GoRateLimitError(f"go limit {RAW_PROMPT_SENTINEL} {RAW_KEY_SENTINEL}"),
            None,
        )
        reserve_kwargs = _deployment_kwargs(
            data,
            deployment_id="dep-reserve",
            order=2,
            deployment_model="openai/gpt-4o-mini",
            provider="openai",
        )
        await callback.async_pre_call_deployment_hook(reserve_kwargs, None)
        await callback.async_post_call_success_hook(data, None, object())
        await callback.wait_for_background_tasks()

    await fail_go_then_reserve_success(1)
    assert len(go_requests) == 1
    assert go_requests[0].method == "GET"
    assert str(go_requests[0].url) == GO_USAGE_URL
    assert go_requests[0].headers["authorization"] == f"Bearer {usage_key}"
    assert len(telegram_requests) == 1
    assert factory_calls == [(PROXY_SENTINEL, TIMEOUT_SECONDS)]
    request, payload = telegram_requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"https://api.telegram.org/bot{TOKEN_SENTINEL}/sendMessage"
    assert set(payload) == {"chat_id", "text", "disable_web_page_preview"}
    assert payload["chat_id"] == CHAT_ID_SENTINEL
    assert payload["disable_web_page_preview"] is True
    text = str(payload["text"])
    assert "LiteLLM subscription exhausted: base" in text
    assert "subscription: cred_native_go" in text
    assert "deployment: dep-native-go" in text
    assert "window weekly: status=rate-limited percent=100" in text
    assert callback._states == {}
    assert callback._request_token.get() is None

    await fail_go_then_reserve_success(2)
    assert len(go_requests) == 2
    assert len(telegram_requests) == 1
    assert len(factory_calls) == 1
    assert callback._states == {}

    data = await _bind_request(callback, "req-full-failure")
    first_kwargs = _deployment_kwargs(data, deployment_id="dep-base-order1", order=1)
    await callback.async_pre_call_deployment_hook(first_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(first_kwargs),
        ServiceUnavailableError(f"first {RAW_PROMPT_SENTINEL}"),
        None,
    )
    second_kwargs = _deployment_kwargs(data, deployment_id="dep-base-order2", order=2)
    await callback.async_pre_call_deployment_hook(second_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(second_kwargs),
        BadGatewayError(f"second {RAW_PROMPT_SENTINEL}"),
        None,
    )
    failure_data = {key: value for key, value in data.items() if key != "litellm_logging_obj"}
    response = await callback.async_post_call_failure_hook(
        failure_data,
        BadGatewayError(f"final {RAW_PROMPT_SENTINEL} {RAW_KEY_SENTINEL}"),
        None,
    )

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert response.detail == {
        "error": "All configured routes failed",
        "model_group": "base",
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
        "error_type": "BadGatewayError",
    }
    assert len(go_requests) == 2
    assert len(telegram_requests) == 2
    assert len(factory_calls) == 2
    _, full_payload = telegram_requests[1]
    assert full_payload["chat_id"] == CHAT_ID_SENTINEL
    full_text = str(full_payload["text"])
    assert "LiteLLM route exhausted: base" in full_text
    assert "final status: 502" in full_text
    assert "final error: BadGatewayError" in full_text
    assert "attempt 1: order=1 deployment=dep-base-order1 status=503 error=ServiceUnavailableError" in full_text
    assert "attempt 2: order=2 deployment=dep-base-order2 status=502 error=BadGatewayError" in full_text
    for value in (
        RAW_PROMPT_SENTINEL,
        RAW_KEY_SENTINEL,
        usage_key,
        TOKEN_SENTINEL,
        PROXY_SENTINEL,
        "upstream.invalid",
    ):
        assert value not in text
        assert value not in full_text
        assert value not in json.dumps(response.detail)
    assert callback._states == {}
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_callback_chain_transport_failure_logs_are_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    for name in (
        "httpx",
        "httpcore",
        "httpcore.connection",
        "httpcore.http11",
        "httpcore.http2",
        "httpcore.proxy",
        "httpcore.socks",
    ):
        caplog.set_level(logging.DEBUG, logger=name)
    usage_key = f"go-usage-key-{RAW_KEY_SENTINEL}"
    failure_body_secret = "TELEGRAM_FAILURE_BODY_SECRET"

    async def go_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_usage_body())

    go_adapter = GoUsageHttpAdapter(
        {"cred_native_go": usage_key},
        http_get=_go_http_get(go_handler),
        timeout_seconds=1.5,
    )
    telegram_attempts = 0

    async def failing_telegram_handler(request: httpx.Request) -> httpx.Response:
        nonlocal telegram_attempts
        telegram_attempts += 1
        return httpx.Response(
            500,
            json={
                "ok": False,
                "description": f"{failure_body_secret} {TOKEN_SENTINEL} {PROXY_SENTINEL} {usage_key}",
            },
        )

    owner_transport, factory_calls = _make_transport(failing_telegram_handler)
    callback = RouteExhaustionAlertCallback(
        transport=owner_transport,
        go_usage_reader=go_adapter,
        go_subscription_by_deployment={"dep-native-go": "cred_native_go"},
    )

    data = await _bind_request(callback, "req-log-subscription")
    go_kwargs = _deployment_kwargs(
        data,
        deployment_id="dep-native-go",
        order=1,
        deployment_model="opencode_go/deepseek-v4.1-flash",
        provider="opencode_go",
    )
    await callback.async_pre_call_deployment_hook(go_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(go_kwargs),
        GoRateLimitError(f"limit {RAW_PROMPT_SENTINEL} {RAW_KEY_SENTINEL}"),
        None,
    )
    await callback.wait_for_background_tasks()
    await callback.async_post_call_success_hook(data, None, object())

    assert telegram_attempts == 1
    assert len(factory_calls) == 1
    assert "subscription alert transport failed: OwnerAlertTransportError" in caplog.text

    route_data = await _bind_request(callback, "req-log-route-failure")
    route_kwargs = _deployment_kwargs(route_data, deployment_id="dep-base-order1", order=1)
    await callback.async_pre_call_deployment_hook(route_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(
        MappingProxyType(route_kwargs),
        ServiceUnavailableError(f"failed {RAW_PROMPT_SENTINEL} {RAW_KEY_SENTINEL}"),
        None,
    )
    route_failure_data = {key: value for key, value in route_data.items() if key != "litellm_logging_obj"}
    response = await callback.async_post_call_failure_hook(
        route_failure_data,
        BadGatewayError(f"final {RAW_PROMPT_SENTINEL} {RAW_KEY_SENTINEL}"),
        None,
    )

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert telegram_attempts == 2
    assert "route exhaustion alert transport failed: OwnerAlertTransportError" in caplog.text
    for secret in (
        TOKEN_SENTINEL,
        "TEST_TOKEN_NOT_REAL",
        PROXY_SENTINEL,
        "proxy-pass",
        "proxy-user",
        usage_key,
        RAW_KEY_SENTINEL,
        RAW_PROMPT_SENTINEL,
        failure_body_secret,
        "upstream.invalid",
    ):
        assert secret not in caplog.text
        assert secret not in str(response.detail)
    assert callback._states == {}


def test_dockerfile_patch_covers_all_changed_runtime_files_and_streamcost() -> None:
    repo = Path(__file__).resolve().parents[4]
    patch = (repo / "Dockerfile.patch").read_text()
    assert (
        "FROM ghcr.io/berriai/litellm:v1.114.2@sha256:bbd6a42197374609fba9da8ca2e4a48d96cae2c60662d94ecd4627fe3481bec3"
        in patch
    )
    installs = [
        ("litellm/cost/entry.py", "cost_entry.py", "$LITELLM_DIR/cost/entry.py"),
        (
            "litellm/litellm_core_utils/streaming_chunk_builder_utils.py",
            "streaming_chunk_builder_utils.py",
            "$LITELLM_DIR/litellm_core_utils/streaming_chunk_builder_utils.py",
        ),
        (
            "litellm/proxy/hooks/route_exhaustion_alerts.py",
            "route_exhaustion_alerts.py",
            "$LITELLM_DIR/proxy/hooks/route_exhaustion_alerts.py",
        ),
        (
            "litellm/proxy/hooks/owner_alert_transport.py",
            "owner_alert_transport.py",
            "$LITELLM_DIR/proxy/hooks/owner_alert_transport.py",
        ),
        (
            "litellm/proxy/hooks/barabashka_alerts.py",
            "barabashka_alerts.py",
            "$LITELLM_DIR/proxy/hooks/barabashka_alerts.py",
        ),
        (
            "litellm/litellm_core_utils/routing_common_utils.py",
            "routing_common_utils.py",
            "$LITELLM_DIR/litellm_core_utils/routing_common_utils.py",
        ),
        ("litellm/router_attempt.py", "router_attempt.py", "$LITELLM_DIR/router_attempt.py"),
        (
            "litellm/router_rust/invoke/shaping.py",
            "router_rust_invoke_shaping.py",
            "$LITELLM_DIR/router_rust/invoke/shaping.py",
        ),
    ]
    for source, temp_name, destination in installs:
        assert f"COPY --chown=65532:65532 {source} /tmp/patch/{temp_name}" in patch
        assert f'cp /tmp/patch/{temp_name} "{destination}" && \\' in patch
        assert patch.count(f'"{destination}"') >= 2
        assert (repo / source).is_file()
    assert "COPY --chown=65532:65532 litellm/images/main.py /tmp/patch/images_main.py" in patch
    for line in patch.splitlines():
        if line.startswith("COPY "):
            assert (repo / line.split()[2]).is_file()


def test_router_attempt_stamps_trusted_routing_on_logging_obj_not_metadata() -> None:
    from litellm.router_attempt import attempt_kwargs

    logging_obj = SimpleNamespace()
    deployment = {
        "model_name": "base",
        "model_info": {"id": "dep-server"},
        "litellm_params": {"model": "openai/mock", "order": 2},
    }
    kwargs = attempt_kwargs(
        "completion",
        {"messages": [], "litellm_logging_obj": logging_obj},
        deployment,
        model_group="base",
        default_litellm_params={},
        timeout=None,
    )
    metadata = kwargs["metadata"]
    assert isinstance(metadata, dict)
    assert not any(str(key).startswith("_litellm_deployment") for key in metadata)
    assert logging_obj._litellm_deployment_group == "base"
    assert logging_obj._litellm_deployment_id == "dep-server"
    assert logging_obj._litellm_deployment_order == 2
