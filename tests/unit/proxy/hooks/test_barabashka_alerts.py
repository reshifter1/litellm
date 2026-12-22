import json
import logging
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from litellm.proxy.hooks import barabashka_alerts
from litellm.proxy.hooks.barabashka_alerts import (
    BARABASHKA_NOTIFY_URL,
    BarabashkaAlertCallback,
    BarabashkaAlertError,
    BarabashkaAlertTransport,
    build_proxy_handler_instance,
    project_v1_event,
    validate_v1_event,
)
from litellm.proxy.hooks.route_exhaustion_alerts import GO_USAGE_URL

FAKE_TOKEN = "a" * 64
FAKE_GO_KEY_1 = "fake-go-key-1"
FAKE_GO_KEY_2 = "fake-go-key-2"
EVENT_ID = "12345678-1234-4234-8234-123456789abc"
SECRET_SENTINEL = "SECRET_SENTINEL_NOT_REAL"
PROMPT_SENTINEL = "PROMPT_SENTINEL_NOT_REAL"
RESPONSE_SENTINEL = "RESPONSE_SENTINEL_NOT_REAL"


def _make_transport(
    handler: Callable[[httpx.Request], object],
    *,
    token: str = FAKE_TOKEN,
    timeout_seconds: float = 3.5,
    event_id_factory: Callable[[], str] | None = None,
) -> tuple[BarabashkaAlertTransport, list[float]]:
    factory_calls: list[float] = []

    def client_factory(timeout: float) -> httpx.AsyncClient:
        factory_calls.append(timeout)
        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        )

    transport = BarabashkaAlertTransport(
        token,
        timeout_seconds=timeout_seconds,
        client_factory=client_factory,
        event_id_factory=event_id_factory,
    )
    return transport, factory_calls


def _assert_sanitized_error(exc: BaseException, forbidden: tuple[str, ...]) -> None:
    assert isinstance(exc, BarabashkaAlertError)
    rendered = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    text = f"{exc}\n{exc!r}\n{rendered}"
    for value in forbidden:
        assert value not in text
    assert exc.__context__ is None
    assert exc.__cause__ is None


async def _record_success(recorded: list[tuple[httpx.Request, bytes]], request: httpx.Request) -> httpx.Response:
    recorded.append((request, await request.aread()))
    return httpx.Response(200, json={"ok": True})


def _valid_route_payload() -> dict[str, object]:
    return {
        "v": 1,
        "event": "litellm_route_exhausted",
        "model_group": "base",
        "event_id": EVENT_ID,
        "status_code": 502,
        "attempts": [
            {
                "attempt": 1,
                "order": 1,
                "deployment_id": "go_sub_1",
                "status_code": 503,
            }
        ],
    }


def _valid_exhausted_payload() -> dict[str, object]:
    return {
        "v": 1,
        "event": "litellm_subscription_exhausted",
        "model_group": "base",
        "event_id": EVENT_ID,
        "deployment_id": "go_sub_1",
        "attempt": 1,
        "order": 1,
        "windows": [
            {
                "name": "weekly",
                "percent": 100,
                "reset_at": "2026-12-23T00:00:00Z",
            }
        ],
    }


def _valid_access_lost_payload() -> dict[str, object]:
    return {
        "v": 1,
        "event": "litellm_subscription_access_lost",
        "model_group": "base",
        "event_id": EVENT_ID,
        "deployment_id": "go_sub_1",
        "attempt": 1,
        "order": 1,
    }


def test_default_client_factory_is_direct_https_without_proxy_or_disabled_tls(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(barabashka_alerts.httpx, "AsyncClient", FakeClient)
    client = barabashka_alerts._default_http_client(4.0)

    assert isinstance(client, FakeClient)
    assert captured["timeout"] == httpx.Timeout(4.0)
    assert captured["follow_redirects"] is False
    assert captured["trust_env"] is False
    assert "proxy" not in captured
    assert "mounts" not in captured
    assert "transport" not in captured
    assert "verify" not in captured
    assert BARABASHKA_NOTIFY_URL == "https://150.241.77.183/litellm/notify"
    assert "?" not in BARABASHKA_NOTIFY_URL
    assert barabashka_alerts._MAX_REQUEST_BYTES == 16384


@pytest.mark.asyncio
async def test_transport_projects_subscription_exhausted_v1_exactly() -> None:
    recorded: list[tuple[httpx.Request, bytes]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        return await _record_success(recorded, request)

    transport, factory_calls = _make_transport(handler, event_id_factory=lambda: EVENT_ID)
    internal_event: dict[str, object] = {
        "event": "litellm_subscription_exhausted",
        "model_group": "base",
        "subscription": "sub_go_1",
        "deployment_id": "go_sub_1",
        "attempt": 1,
        "order": 2,
        "provider": "opencode_go",
        "requested_model": "base-alias",
        "error_type": "RateLimitError",
        "event_id": "client-supplied-event-id",
        "topic": "forum-topic",
        "text": "free text must not be sent",
        "messages": [{"role": "user", "content": PROMPT_SENTINEL}],
        "api_key": SECRET_SENTINEL,
        "windows": [
            {
                "name": "weekly",
                "status": "rate-limited",
                "percent": 100,
                "reset_at": "2026-12-23T00:00:00Z",
            },
            {
                "name": "monthly",
                "status": "ok",
                "percent": 100,
                "reset_at": "2026-12-24T00:00:00.123Z",
            },
        ],
    }

    await transport.send(internal_event)

    assert len(recorded) == 1
    assert factory_calls == [3.5]
    request, raw_body = recorded[0]
    assert request.method == "POST"
    assert str(request.url) == BARABASHKA_NOTIFY_URL
    assert request.headers["authorization"] == f"Bearer {FAKE_TOKEN}"
    assert request.headers["content-type"] == "application/json"
    assert len(raw_body) <= 16384
    assert json.loads(raw_body) == {
        "v": 1,
        "event": "litellm_subscription_exhausted",
        "model_group": "base",
        "event_id": EVENT_ID,
        "deployment_id": "go_sub_1",
        "attempt": 1,
        "order": 2,
        "windows": [
            {
                "name": "weekly",
                "percent": 100,
                "reset_at": "2026-12-23T00:00:00Z",
            },
            {
                "name": "monthly",
                "percent": 100,
                "reset_at": "2026-12-24T00:00:00.123Z",
            },
        ],
    }
    rendered = raw_body.decode()
    for forbidden in (
        "client-supplied-event-id",
        PROMPT_SENTINEL,
        SECRET_SENTINEL,
        "forum-topic",
        "free text must not be sent",
        '"provider"',
        '"subscription"',
        '"requested_model"',
        '"error_type"',
        '"status"',
    ):
        assert forbidden not in rendered


@pytest.mark.asyncio
async def test_transport_projects_access_lost_without_any_extra_fields() -> None:
    recorded: list[tuple[httpx.Request, bytes]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        return await _record_success(recorded, request)

    transport, _ = _make_transport(handler, event_id_factory=lambda: EVENT_ID)
    await transport.send(
        {
            "event": "litellm_subscription_access_lost",
            "model_group": "base",
            "deployment_id": "go_sub_1",
            "attempt": 3,
            "order": 7,
            "subscription": "go_sub_1",
            "provider": "opencode_go",
            "usage_status": 403,
            "reason": "EntitlementError",
            "requested_model": "base-alias",
            "windows": [{"name": "weekly", "percent": 100, "reset_at": "2026-12-23T00:00:00Z"}],
        }
    )

    assert len(recorded) == 1
    assert json.loads(recorded[0][1]) == {
        "v": 1,
        "event": "litellm_subscription_access_lost",
        "model_group": "base",
        "event_id": EVENT_ID,
        "deployment_id": "go_sub_1",
        "attempt": 3,
        "order": 7,
    }


@pytest.mark.asyncio
async def test_transport_projects_base_and_smart_route_attempts() -> None:
    recorded: list[tuple[httpx.Request, bytes]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        return await _record_success(recorded, request)

    transport, _ = _make_transport(handler, event_id_factory=lambda: EVENT_ID)
    await transport.send(
        {
            "event": "litellm_route_exhausted",
            "model_group": "base",
            "requested_model": "base-alias",
            "status_code": 502,
            "error_type": "BadGatewayError",
            "attempts": [
                {
                    "attempt": 99,
                    "order": 2,
                    "deployment_id": "go_sub_2",
                    "status_code": 503,
                    "error_type": "ServiceUnavailableError",
                },
                {
                    "attempt": 98,
                    "order": 1,
                    "deployment_id": "go_sub_1",
                    "status_code": 399,
                    "error_type": "OtherError",
                },
            ],
            "messages": [{"role": "user", "content": PROMPT_SENTINEL}],
            "api_key": SECRET_SENTINEL,
        }
    )
    await transport.send(
        {
            "event": "litellm_route_exhausted",
            "model_group": "smart",
            "requested_model": "smart-alias",
            "status_code": None,
            "error_type": "TurnError",
            "attempts": [
                {
                    "attempt": 1,
                    "order": 3,
                    "deployment_id": "928b9d9b-runtime-hash",
                    "status_code": 500,
                    "error_type": "InternalServerError",
                },
                {
                    "attempt": 2,
                    "order": 4,
                    "deployment_id": "another-runtime-hash",
                    "status_code": 401,
                    "error_type": "AuthenticationError",
                },
            ],
            "api_key": SECRET_SENTINEL,
        }
    )

    assert len(recorded) == 2
    assert json.loads(recorded[0][1]) == {
        "v": 1,
        "event": "litellm_route_exhausted",
        "model_group": "base",
        "event_id": EVENT_ID,
        "status_code": 502,
        "attempts": [
            {
                "attempt": 1,
                "order": 2,
                "deployment_id": "go_sub_2",
                "status_code": 503,
            },
            {
                "attempt": 2,
                "order": 1,
                "deployment_id": "go_sub_1",
                "status_code": None,
            },
        ],
    }
    assert json.loads(recorded[1][1]) == {
        "v": 1,
        "event": "litellm_route_exhausted",
        "model_group": "smart",
        "event_id": EVENT_ID,
        "status_code": None,
        "attempts": [
            {
                "attempt": 1,
                "order": 3,
                "deployment_id": "smart_1",
                "status_code": 500,
            },
            {
                "attempt": 2,
                "order": 4,
                "deployment_id": "smart_1",
                "status_code": 401,
            },
        ],
    }
    for _, body in recorded:
        rendered = body.decode()
        for forbidden in (
            PROMPT_SENTINEL,
            SECRET_SENTINEL,
            "requested_model",
            "error_type",
            "runtime-hash",
            "base-alias",
            "smart-alias",
        ):
            assert forbidden not in rendered


@pytest.mark.asyncio
async def test_transport_generates_fresh_lowercase_uuid4_event_id_per_event() -> None:
    recorded: list[tuple[httpx.Request, bytes]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        return await _record_success(recorded, request)

    transport, _ = _make_transport(handler)
    await transport.send({**_valid_exhausted_payload(), "event_id": "client-chosen"})
    await transport.send({**_valid_exhausted_payload(), "event_id": "client-chosen"})

    ids = [json.loads(body)["event_id"] for _, body in recorded]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert all(barabashka_alerts._valid_event_id(event_id) for event_id in ids)
    assert all(event_id != "client-chosen" for event_id in ids)


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (lambda p: p.update({"event": "litellm_free_text"}), ValueError),
        (lambda p: p.update({"model_group": "smart"}), ValueError),
        (lambda p: p.update({"unknown": "x"}), ValueError),
        (lambda p: p.update({"v": True}), ValueError),
        (lambda p: p.update({"event_id": "12345678-1234-4234-8234-123456789ABC"}), ValueError),
        (lambda p: p.update({"event_id": "12345678-1234-1234-8234-123456789abc"}), ValueError),
        (lambda p: p.update({"deployment_id": "go_sub_0"}), ValueError),
        (lambda p: p.update({"deployment_id": "go_sub_01"}), ValueError),
        (lambda p: p.update({"deployment_id": "go_sub_10000"}), ValueError),
        (lambda p: p.update({"deployment_id": "dep-base"}), ValueError),
        (lambda p: p.update({"attempt": 0}), ValueError),
        (lambda p: p.update({"attempt": True}), ValueError),
        (lambda p: p.update({"order": 10000}), ValueError),
        (lambda p: p.update({"windows": []}), ValueError),
        (lambda p: p.update({"windows": [p["windows"][0]] * 2}), ValueError),
        (lambda p: p.update({"windows": [p["windows"][0]] * 4}), ValueError),
        (lambda p: p["windows"][0].update({"name": "daily"}), ValueError),
        (lambda p: p["windows"][0].update({"percent": True}), ValueError),
        (lambda p: p["windows"][0].update({"percent": -1}), ValueError),
        (lambda p: p["windows"][0].update({"percent": 101}), ValueError),
        (lambda p: p["windows"][0].update({"percent": float("nan")}), ValueError),
        (lambda p: p["windows"][0].update({"percent": float("inf")}), ValueError),
        (lambda p: p["windows"][0].update({"reset_at": "2026-12-23T00:00:00+00:00"}), ValueError),
        (lambda p: p["windows"][0].update({"reset_at": "not-a-dateZ"}), ValueError),
        (lambda p: p["windows"][0].update({"status": "rate-limited"}), ValueError),
    ],
)
def test_validate_v1_event_rejects_invalid_exhausted_payloads(
    mutator: Callable[[dict[str, object]], object], expected_error: type[Exception]
) -> None:
    payload = _valid_exhausted_payload()
    mutator(payload)
    with pytest.raises(expected_error, match="invalid alert event"):
        validate_v1_event(payload)


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (lambda p: p.update({"status_code": 399}), ValueError),
        (lambda p: p.update({"status_code": 600}), ValueError),
        (lambda p: p.update({"status_code": True}), ValueError),
        (lambda p: p.update({"attempts": []}), ValueError),
        (lambda p: p.update({"attempts": [p["attempts"][0]] * 33}), ValueError),
        (lambda p: p["attempts"][0].update({"attempt": 2}), ValueError),
        (lambda p: p["attempts"][0].update({"order": 0}), ValueError),
        (lambda p: p["attempts"][0].update({"deployment_id": "dep-base"}), ValueError),
        (lambda p: p["attempts"][0].update({"status_code": 200}), ValueError),
        (lambda p: p["attempts"][0].update({"error_type": "BadGatewayError"}), ValueError),
        (lambda p: p.update({"model_group": "smart"}), ValueError),
        (lambda p: p.update({"model_group": "smm"}), ValueError),
        (lambda p: p.update({"error_type": "BadGatewayError"}), ValueError),
        (lambda p: p.update({"requested_model": "base-alias"}), ValueError),
    ],
)
def test_validate_v1_event_rejects_invalid_route_payloads(
    mutator: Callable[[dict[str, object]], object], expected_error: type[Exception]
) -> None:
    payload = _valid_route_payload()
    mutator(payload)
    with pytest.raises(expected_error, match="invalid alert event"):
        validate_v1_event(payload)


def test_validate_v1_event_accepts_smart_route_with_fixed_deployment_id_and_null_status() -> None:
    payload: dict[str, object] = {
        "v": 1,
        "event": "litellm_route_exhausted",
        "model_group": "smart",
        "event_id": EVENT_ID,
        "status_code": None,
        "attempts": [
            {
                "attempt": 1,
                "order": 9999,
                "deployment_id": "smart_1",
                "status_code": None,
            }
        ],
    }
    validate_v1_event(payload)
    payload_bad = {**payload, "attempts": [{**payload["attempts"][0], "deployment_id": "smart_2"}]}
    with pytest.raises(ValueError, match="invalid alert event"):
        validate_v1_event(payload_bad)


def test_validate_v1_event_accepts_access_lost_only_base_fields() -> None:
    validate_v1_event(_valid_access_lost_payload())
    payload = _valid_access_lost_payload()
    payload["usage_status"] = 403
    with pytest.raises(ValueError, match="invalid alert event"):
        validate_v1_event(payload)


@pytest.mark.asyncio
async def test_transport_rejects_invalid_event_without_http_request() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json={"ok": True})

    transport, _ = _make_transport(handler)
    with pytest.raises(BarabashkaAlertError, match="event rejected") as exc_info:
        await transport.send(
            {
                "event": "litellm_subscription_exhausted",
                "model_group": "base",
                "deployment_id": "dep-base",
                "attempt": 1,
                "order": 1,
                "windows": [{"name": "weekly", "percent": 100, "reset_at": "2026-12-23T00:00:00Z"}],
            }
        )
    assert requests == 0
    _assert_sanitized_error(exc_info.value, (FAKE_TOKEN, SECRET_SENTINEL))


@pytest.mark.parametrize(
    "token",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        "a" * 63 + " ",
        "a" * 63 + "\n",
        "0x" + "a" * 62,
        None,
        True,
    ],
)
def test_transport_rejects_invalid_notify_token_without_leaking_value(token: object) -> None:
    with pytest.raises(ValueError, match="invalid notify token") as exc_info:
        BarabashkaAlertTransport(token)  # type: ignore[arg-type]
    if isinstance(token, str) and token:
        assert token not in str(exc_info.value)
        assert token not in repr(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body", "message_fragment"),
    [
        (200, json.dumps({"ok": False, "detail": RESPONSE_SENTINEL}).encode(), "not accepted"),
        (200, json.dumps({"ok": True, "detail": RESPONSE_SENTINEL}).encode(), "not accepted"),
        (200, json.dumps({"ok": 1}).encode(), "not accepted"),
        (200, json.dumps({"ok": True, "error": RESPONSE_SENTINEL}).encode(), "not accepted"),
        (200, json.dumps(["ok", RESPONSE_SENTINEL]).encode(), "not accepted"),
        (200, f"not-json {RESPONSE_SENTINEL}".encode(), "not accepted"),
        (200, b"", "not accepted"),
        (500, json.dumps({"ok": True, "detail": RESPONSE_SENTINEL}).encode(), "HTTP 500"),
        (302, json.dumps({"ok": True, "detail": RESPONSE_SENTINEL}).encode(), "HTTP 302"),
    ],
)
async def test_transport_requires_http_200_and_exact_ok_true_response_without_retry(
    status_code: int, body: bytes, message_fragment: str
) -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        await request.aread()
        if status_code == 302:
            return httpx.Response(302, headers={"Location": f"https://redirect.invalid/{FAKE_TOKEN}"}, content=body)
        return httpx.Response(status_code, content=body)

    transport, factory_calls = _make_transport(handler)
    with pytest.raises(BarabashkaAlertError, match=message_fragment) as exc_info:
        await transport.send(_valid_exhausted_payload())

    assert requests == 1
    assert factory_calls == [3.5]
    _assert_sanitized_error(exc_info.value, (FAKE_TOKEN, RESPONSE_SENTINEL, "redirect.invalid", BARABASHKA_NOTIFY_URL))


@pytest.mark.asyncio
async def test_transport_rejects_oversized_response_body() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        return httpx.Response(200, content=b"x" * (barabashka_alerts._MAX_RESPONSE_BYTES + 1))

    transport, _ = _make_transport(handler)
    with pytest.raises(BarabashkaAlertError, match="too large") as exc_info:
        await transport.send(_valid_exhausted_payload())
    _assert_sanitized_error(exc_info.value, (FAKE_TOKEN, BARABASHKA_NOTIFY_URL))


@pytest.mark.asyncio
async def test_transport_enforces_16384_request_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json={"ok": True})

    transport, _ = _make_transport(handler)
    monkeypatch.setattr(barabashka_alerts, "_MAX_REQUEST_BYTES", 32)
    with pytest.raises(BarabashkaAlertError, match="event rejected"):
        await transport.send(_valid_exhausted_payload())
    assert requests == 0


@pytest.mark.asyncio
async def test_transport_single_attempt_and_sanitized_timeout_or_transport_exception() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout(f"timeout {FAKE_TOKEN} {BARABASHKA_NOTIFY_URL} {RESPONSE_SENTINEL}")

    transport, factory_calls = _make_transport(handler)
    with pytest.raises(BarabashkaAlertError, match="request failed") as exc_info:
        await transport.send(_valid_exhausted_payload())
    assert attempts == 1
    assert factory_calls == [3.5]
    _assert_sanitized_error(
        exc_info.value,
        (FAKE_TOKEN, BARABASHKA_NOTIFY_URL, RESPONSE_SENTINEL),
    )


@pytest.mark.asyncio
async def test_transport_suppresses_httpx_and_httpcore_logs_during_send(caplog: pytest.LogCaptureFixture) -> None:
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
        logging.getLogger("httpx").debug("request %s token %s", BARABASHKA_NOTIFY_URL, FAKE_TOKEN)
        logging.getLogger("httpcore.http11").info("headers %s", FAKE_TOKEN)
        await request.aread()
        return httpx.Response(200, json={"ok": True})

    transport, _ = _make_transport(handler)
    await transport.send(_valid_exhausted_payload())

    assert FAKE_TOKEN not in caplog.text
    assert BARABASHKA_NOTIFY_URL not in caplog.text

    logging.getLogger("httpx").info("probe %s", markers[0])
    logging.getLogger("httpcore.http11").info("probe %s", markers[1])
    assert markers[0] in caplog.text
    assert markers[1] in caplog.text
    assert FAKE_TOKEN not in caplog.text


class GoRateLimitError(Exception):
    status_code = 429


class FinalProviderError(Exception):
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


def _deployment_kwargs(
    data: Mapping[str, object],
    *,
    deployment_id: str,
    order: int,
    group: str = "base",
    deployment_model: str = "opencode_go/deepseek-v4.1-flash",
    provider: str | None = "opencode_go",
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "deployment_model_name": group,
        "model_group": group,
        "original_model_group": group,
        "deployment": deployment_model,
        "api_base": "https://upstream.invalid/v1",
        "model_info": {"id": deployment_id},
    }
    logging_obj = data.get("litellm_logging_obj")
    if logging_obj is not None:
        setattr(logging_obj, "_litellm_deployment_group", group)
        setattr(logging_obj, "_litellm_deployment_id", deployment_id)
        setattr(logging_obj, "_litellm_deployment_order", order)
    if provider is not None:
        metadata["custom_llm_provider"] = provider
    return {
        "litellm_call_id": data.get("litellm_call_id"),
        "litellm_logging_obj": data.get("litellm_logging_obj"),
        "model": deployment_model,
        "order": order,
        "api_key": SECRET_SENTINEL,
        "api_base": "https://upstream.invalid/v1",
        "messages": [{"role": "user", "content": PROMPT_SENTINEL}],
        "model_info": {"id": deployment_id},
        "metadata": metadata,
        "custom_llm_provider": provider,
    }


async def _bind_request(callback: BarabashkaAlertCallback, call_id: str, model: str = "base") -> dict[str, object]:
    logging_obj = SimpleNamespace(litellm_call_id=call_id)
    data: dict[str, object] = {
        "litellm_call_id": call_id,
        "model": model,
        "metadata": {"litellm_call_id": call_id, "order": 99},
        "litellm_logging_obj": logging_obj,
    }
    await callback.async_pre_call_hook(None, None, data, "acompletion")
    return data


@pytest.mark.asyncio
async def test_disabled_callback_is_passthrough_when_token_is_missing_or_invalid() -> None:
    callback = build_proxy_handler_instance(environ={"OPENCODE_GO_API_KEY_1": FAKE_GO_KEY_1})
    assert callback._barabashka_enabled is False

    data = await _bind_request(callback, "req-disabled")
    assert callback._states == {}
    kwargs = _deployment_kwargs(data, deployment_id="go_sub_1", order=1)
    assert await callback.async_pre_call_deployment_hook(kwargs, None) is None
    await callback.async_post_call_failure_deployment_hook(kwargs, GoRateLimitError("limit"), None)
    assert callback._states == {}
    assert await callback.async_post_call_failure_hook(data, FinalProviderError("final"), None) is None

    async def upstream():
        yield {"choices": [{"delta": {"content": "UNCHANGED"}}]}

    chunks = [chunk async for chunk in callback.async_post_call_streaming_iterator_hook(None, upstream(), data)]
    assert chunks == [{"choices": [{"delta": {"content": "UNCHANGED"}}]}]

    bad_token_callback = build_proxy_handler_instance(environ={"LITELLM_NOTIFY_TOKEN": "A" * 64})
    assert bad_token_callback._barabashka_enabled is False


@pytest.mark.asyncio
async def test_env_builder_maps_go_sub_n_to_opencode_go_api_key_n_and_mock_http_chain() -> None:
    notify_requests: list[httpx.Request] = []
    notify_bodies: list[bytes] = []
    go_requests: list[httpx.Request] = []

    async def notify_handler(request: httpx.Request) -> httpx.Response:
        notify_requests.append(request)
        notify_bodies.append(await request.aread())
        return httpx.Response(200, json={"ok": True})

    async def go_handler(request: httpx.Request) -> httpx.Response:
        go_requests.append(request)
        return httpx.Response(200, json=_usage_body())

    async def http_get(url: str, headers: Mapping[str, str], timeout: float) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(go_handler),
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.get(url, headers=headers)

    def notify_factory(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(notify_handler),
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        )

    callback = build_proxy_handler_instance(
        environ={
            "LITELLM_NOTIFY_TOKEN": FAKE_TOKEN,
            "OPENCODE_GO_API_KEY_1": FAKE_GO_KEY_1,
            "OPENCODE_GO_API_KEY_2": FAKE_GO_KEY_2,
            "OPENCODE_GO_API_KEY_01": "ignored-leading-zero",
            "OPENCODE_GO_API_KEY_0": "ignored-zero",
            "NOTIFY_TOKEN": "other-token-not-used",
        },
        client_factory=notify_factory,
        http_get=http_get,
        event_id_factory=lambda: EVENT_ID,
    )
    assert callback._barabashka_enabled is True
    assert callback._go_subscription_by_deployment == {"go_sub_1": "go_sub_1", "go_sub_2": "go_sub_2"}

    data = await _bind_request(callback, "req-go-subscription")
    kwargs = _deployment_kwargs(data, deployment_id="go_sub_1", order=1)
    await callback.async_pre_call_deployment_hook(kwargs, None)
    await callback.async_post_call_failure_deployment_hook(kwargs, GoRateLimitError("go 429"), None)
    await callback.async_post_call_success_hook(data, None, object())
    await callback.wait_for_background_tasks()

    assert len(go_requests) == 1
    assert str(go_requests[0].url) == GO_USAGE_URL
    assert go_requests[0].headers["authorization"] == f"Bearer {FAKE_GO_KEY_1}"
    assert len(notify_requests) == 1
    assert notify_requests[0].headers["authorization"] == f"Bearer {FAKE_TOKEN}"
    assert json.loads(notify_bodies[0]) == {
        "v": 1,
        "event": "litellm_subscription_exhausted",
        "model_group": "base",
        "event_id": EVENT_ID,
        "deployment_id": "go_sub_1",
        "attempt": 1,
        "order": 1,
        "windows": [
            {
                "name": "weekly",
                "percent": 100,
                "reset_at": "2026-12-23T00:00:00.000Z",
            }
        ],
    }

    data = await _bind_request(callback, "req-base-full-failure")
    first = _deployment_kwargs(data, deployment_id="go_sub_1", order=1)
    await callback.async_pre_call_deployment_hook(first, None)
    await callback.async_post_call_failure_deployment_hook(first, GoRateLimitError("first"), None)
    second = _deployment_kwargs(data, deployment_id="go_sub_2", order=2)
    await callback.async_pre_call_deployment_hook(second, None)
    await callback.async_post_call_failure_deployment_hook(second, FinalProviderError("second"), None)
    response = await callback.async_post_call_failure_hook(data, FinalProviderError("final"), None)

    assert isinstance(response, HTTPException)
    assert response.status_code == 502
    assert response.detail["attempts"] == [
        {
            "attempt": 1,
            "deployment_id": "go_sub_1",
            "order": 1,
            "status_code": 429,
            "error_type": "GoRateLimitError",
        },
        {
            "attempt": 2,
            "deployment_id": "go_sub_2",
            "order": 2,
            "status_code": 502,
            "error_type": "FinalProviderError",
        },
    ]
    assert len(notify_requests) == 2
    route_body = json.loads(notify_bodies[1])
    assert route_body == {
        "v": 1,
        "event": "litellm_route_exhausted",
        "model_group": "base",
        "event_id": EVENT_ID,
        "status_code": 502,
        "attempts": [
            {"attempt": 1, "order": 1, "deployment_id": "go_sub_1", "status_code": 429},
            {"attempt": 2, "order": 2, "deployment_id": "go_sub_2", "status_code": 502},
        ],
    }
    assert PROMPT_SENTINEL not in notify_bodies[1].decode()
    assert SECRET_SENTINEL not in notify_bodies[1].decode()
    assert FAKE_GO_KEY_1 not in notify_bodies[1].decode()

    usage_count_before_smart = len(go_requests)
    smart_data = await _bind_request(callback, "req-smart", model="smart")
    smart_kwargs = _deployment_kwargs(
        smart_data,
        deployment_id="go_sub_1",
        order=3,
        group="smart",
        deployment_model="chatgpt/gpt-6.3-astra",
        provider=None,
    )
    await callback.async_pre_call_deployment_hook(smart_kwargs, None)
    await callback.async_post_call_failure_deployment_hook(smart_kwargs, FinalProviderError("smart failed"), None)
    smart_response = await callback.async_post_call_failure_hook(smart_data, FinalProviderError("smart final"), None)

    assert isinstance(smart_response, HTTPException)
    assert len(go_requests) == usage_count_before_smart
    assert len(notify_requests) == 3
    assert json.loads(notify_bodies[2]) == {
        "v": 1,
        "event": "litellm_route_exhausted",
        "model_group": "smart",
        "event_id": EVENT_ID,
        "status_code": 502,
        "attempts": [
            {"attempt": 1, "order": 3, "deployment_id": "smart_1", "status_code": 502},
        ],
    }
    assert callback._states == {}
    assert callback._request_token.get() is None


@pytest.mark.asyncio
async def test_smm_and_foreign_groups_never_send_or_touch_state() -> None:
    notify_requests = 0
    go_requests = 0

    async def notify_handler(request: httpx.Request) -> httpx.Response:
        nonlocal notify_requests
        notify_requests += 1
        return httpx.Response(200, json={"ok": True})

    async def go_handler(request: httpx.Request) -> httpx.Response:
        nonlocal go_requests
        go_requests += 1
        return httpx.Response(200, json=_usage_body())

    async def http_get(url: str, headers: Mapping[str, str], timeout: float) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(go_handler),
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.get(url, headers=headers)

    def notify_factory(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(notify_handler),
            timeout=httpx.Timeout(timeout),
            follow_redirects=False,
            trust_env=False,
        )

    callback = BarabashkaAlertCallback(
        notify_token=FAKE_TOKEN,
        go_api_keys={1: FAKE_GO_KEY_1},
        client_factory=notify_factory,
        http_get=http_get,
    )
    for group, call_id in (("smm", "req-smm"), ("legacy-old", "req-legacy")):
        data = await _bind_request(callback, call_id, model=group)
        kwargs = _deployment_kwargs(data, deployment_id="go_sub_1", order=1, group=group)
        await callback.async_pre_call_deployment_hook(kwargs, None)
        await callback.async_post_call_failure_deployment_hook(kwargs, GoRateLimitError("failed"), None)
        await callback.async_post_call_failure_hook(data, FinalProviderError("final"), None)
        await callback.wait_for_background_tasks()

    assert notify_requests == 0
    assert go_requests == 0
    assert callback._states == {}
    assert callback._request_token.get() is None


def test_barabashka_module_has_no_direct_telegram_or_bot_token_path() -> None:
    source = Path(barabashka_alerts.__file__).read_text()
    assert "api.telegram.org" not in source
    assert "TelegramBotTransport" not in source
    assert "OwnerAlertTransport" not in source
    assert "TELEGRAM_BOT_TOKEN" not in source
    assert "OWNER_ALERT_TELEGRAM" not in source


@pytest.mark.parametrize("timeout", [0, -1.0, float("nan"), float("inf"), True, "5"])
def test_transport_rejects_invalid_timeout_without_leaking_token(timeout: object) -> None:
    with pytest.raises(ValueError, match="invalid alert timeout") as exc_info:
        BarabashkaAlertTransport(FAKE_TOKEN, timeout_seconds=timeout)  # type: ignore[arg-type]
    assert FAKE_TOKEN not in str(exc_info.value)


def test_proxy_loads_exact_callback_name_from_package_without_local_module(tmp_path: Path) -> None:
    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.common_utils.callback_utils import initialize_callbacks_on_proxy
    from litellm.proxy.types_utils.utils import get_instance_fn

    entry = "litellm.proxy.hooks.barabashka_alerts.proxy_handler_instance"
    config_path = str(tmp_path / "config.yaml")
    loaded = get_instance_fn(entry, config_path)
    assert loaded is barabashka_alerts.proxy_handler_instance
    assert isinstance(loaded, CustomLogger)
    assert not (tmp_path / "litellm").exists()

    original_callbacks = litellm.callbacks
    litellm.callbacks = []
    try:
        initialize_callbacks_on_proxy(
            value=[entry],
            premium_user=False,
            config_file_path=config_path,
            litellm_settings={"callbacks": [entry]},
            callback_specific_params={},
        )
        assert litellm.callbacks == [barabashka_alerts.proxy_handler_instance]
    finally:
        litellm.callbacks = original_callbacks


def test_dockerfile_patch_is_required_for_barabashka_runtime_file() -> None:
    repo = Path(__file__).resolve().parents[4]
    patch = (repo / "Dockerfile.patch").read_text()
    source = "litellm/proxy/hooks/barabashka_alerts.py"
    destination = "$LITELLM_DIR/proxy/hooks/barabashka_alerts.py"
    assert (repo / source).is_file()
    assert f"COPY --chown=65532:65532 {source} /tmp/patch/barabashka_alerts.py" in patch
    assert f'cp /tmp/patch/barabashka_alerts.py "{destination}" && \\' in patch
    assert patch.count(f'"{destination}"') >= 2
