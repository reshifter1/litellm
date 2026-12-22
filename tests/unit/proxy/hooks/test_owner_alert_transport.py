import json
import logging
import traceback
from collections.abc import Callable, Mapping

import httpx
import pytest

from litellm.proxy.hooks import owner_alert_transport
from litellm.proxy.hooks.owner_alert_transport import (
    OwnerAlertTransport,
    OwnerAlertTransportError,
)
from litellm.proxy.hooks.route_exhaustion_alerts import format_telegram_message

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
