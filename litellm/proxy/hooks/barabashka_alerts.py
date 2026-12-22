from __future__ import annotations

import json
import logging
import math
import os
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Final

import httpx

from litellm.proxy.hooks.route_exhaustion_alerts import (
    AlertTransport,
    GoHttpGetter,
    GoUsageHttpAdapter,
    RouteExhaustionAlertCallback,
    _RequestState,
)
from litellm.types.utils import CallTypes

BARABASHKA_NOTIFY_URL: Final = "https://150.241.77.183/litellm/notify"
LITELLM_NOTIFY_TOKEN_ENV: Final = "LITELLM_NOTIFY_TOKEN"

_EVENT_SUBSCRIPTION_EXHAUSTED: Final = "litellm_subscription_exhausted"
_EVENT_SUBSCRIPTION_ACCESS_LOST: Final = "litellm_subscription_access_lost"
_EVENT_ROUTE_EXHAUSTED: Final = "litellm_route_exhausted"
_ALLOWED_EVENTS: Final = frozenset(
    {
        _EVENT_SUBSCRIPTION_EXHAUSTED,
        _EVENT_SUBSCRIPTION_ACCESS_LOST,
        _EVENT_ROUTE_EXHAUSTED,
    }
)
_ALLOWED_GROUPS: Final = frozenset({"base", "smart"})
_SUBSCRIPTION_GROUPS: Final = frozenset({"base"})
_ALLOWED_WINDOW_NAMES: Final = frozenset({"rolling", "weekly", "monthly"})
_SMART_DEPLOYMENT_ID: Final = "smart_1"

_TOKEN_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_GO_API_KEY_ENV_RE: Final = re.compile(r"^OPENCODE_GO_API_KEY_([1-9][0-9]{0,3})$")
_GO_SUB_DEPLOYMENT_RE: Final = re.compile(r"^go_sub_([1-9][0-9]{0,3})$")
_UUID4_RE: Final = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_RESET_AT_RE: Final = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")
_GO_NUMBER_RE: Final = re.compile(r"^[1-9][0-9]{0,3}$")

_MAX_REQUEST_BYTES: Final = 16384
_MAX_RESPONSE_BYTES: Final = 64 * 1024
_DEFAULT_TIMEOUT_SECONDS: Final = 5.0
_MAX_WINDOWS: Final = 3
_MAX_ATTEMPTS: Final = 32
_MAX_GO_NUMBER: Final = 9999
_MIN_STATUS_CODE: Final = 400
_MAX_STATUS_CODE: Final = 599

_TRANSPORT_LOGGER_NAMES: Final = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)
_suppress_transport_logs: Final = ContextVar("barabashka_alert_transport_suppress_logs", default=False)

HttpClientFactory = Callable[[float], httpx.AsyncClient]
EventIdFactory = Callable[[], str]


class BarabashkaAlertError(RuntimeError):
    pass


class _SuppressTransportLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _suppress_transport_logs.get()


@contextmanager
def _suppress_transport_logging() -> Iterator[None]:
    token = _suppress_transport_logs.set(True)
    log_filter = _SuppressTransportLogFilter()
    loggers = [logging.getLogger(name) for name in _TRANSPORT_LOGGER_NAMES]
    for logger in loggers:
        logger.addFilter(log_filter)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(log_filter)
        _suppress_transport_logs.reset(token)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_go_sub_deployment_id(value: object) -> bool:
    return isinstance(value, str) and _GO_SUB_DEPLOYMENT_RE.fullmatch(value) is not None


def _valid_percent(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        numeric = float(value)
    except OverflowError:
        return False
    return math.isfinite(numeric) and 0 <= value <= 100


def _valid_reset_at(value: object) -> bool:
    if not isinstance(value, str) or _RESET_AT_RE.fullmatch(value) is None:
        return False
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0


def _valid_event_id(value: object) -> bool:
    if not isinstance(value, str) or _UUID4_RE.fullmatch(value) is None:
        return False
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == value


def _valid_status_code(value: object) -> bool:
    if value is None:
        return True
    return _is_int(value) and _MIN_STATUS_CODE <= value <= _MAX_STATUS_CODE


def _project_status_code(value: object) -> int | None:
    if _is_int(value) and _MIN_STATUS_CODE <= value <= _MAX_STATUS_CODE:
        return value
    return None


def _new_event_id() -> str:
    return str(uuid.uuid4())


def validate_v1_event(payload: object) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("invalid alert event")
    event = payload.get("event")
    if not isinstance(event, str) or event not in _ALLOWED_EVENTS:
        raise ValueError("invalid alert event")
    required_fields: set[str] = {"v", "event", "model_group", "event_id"}
    if event in (_EVENT_SUBSCRIPTION_EXHAUSTED, _EVENT_SUBSCRIPTION_ACCESS_LOST):
        required_fields.update({"deployment_id", "attempt", "order"})
    if event == _EVENT_SUBSCRIPTION_EXHAUSTED:
        required_fields.add("windows")
    if event == _EVENT_ROUTE_EXHAUSTED:
        required_fields.update({"status_code", "attempts"})
    if set(payload.keys()) != required_fields:
        raise ValueError("invalid alert event")

    if not _is_int(payload.get("v")) or payload.get("v") != 1:
        raise ValueError("invalid alert event")
    if not _valid_event_id(payload.get("event_id")):
        raise ValueError("invalid alert event")
    model_group = payload.get("model_group")
    allowed_groups = _SUBSCRIPTION_GROUPS if event != _EVENT_ROUTE_EXHAUSTED else _ALLOWED_GROUPS
    if not isinstance(model_group, str) or model_group not in allowed_groups:
        raise ValueError("invalid alert event")

    if event in (_EVENT_SUBSCRIPTION_EXHAUSTED, _EVENT_SUBSCRIPTION_ACCESS_LOST):
        if not _valid_go_sub_deployment_id(payload.get("deployment_id")):
            raise ValueError("invalid alert event")
        for field_name in ("attempt", "order"):
            value = payload.get(field_name)
            if not _is_int(value) or not 1 <= value <= _MAX_GO_NUMBER:
                raise ValueError("invalid alert event")
        if event == _EVENT_SUBSCRIPTION_EXHAUSTED:
            windows = payload.get("windows")
            if not isinstance(windows, list) or not 1 <= len(windows) <= _MAX_WINDOWS:
                raise ValueError("invalid alert event")
            seen_windows: set[tuple[object, object, object]] = set()
            for window in windows:
                if not isinstance(window, Mapping) or set(window.keys()) != {"name", "percent", "reset_at"}:
                    raise ValueError("invalid alert event")
                name = window.get("name")
                percent = window.get("percent")
                reset_at = window.get("reset_at")
                if not isinstance(name, str) or name not in _ALLOWED_WINDOW_NAMES:
                    raise ValueError("invalid alert event")
                if not _valid_percent(percent) or not _valid_reset_at(reset_at):
                    raise ValueError("invalid alert event")
                window_key = (name, percent, reset_at)
                if window_key in seen_windows:
                    raise ValueError("invalid alert event")
                seen_windows.add(window_key)
        return

    if not _valid_status_code(payload.get("status_code")):
        raise ValueError("invalid alert event")
    attempts = payload.get("attempts")
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= _MAX_ATTEMPTS:
        raise ValueError("invalid alert event")
    for index, attempt in enumerate(attempts, 1):
        if not isinstance(attempt, Mapping) or set(attempt.keys()) != {
            "attempt",
            "order",
            "deployment_id",
            "status_code",
        }:
            raise ValueError("invalid alert event")
        if attempt.get("attempt") != index or not _is_int(attempt.get("attempt")):
            raise ValueError("invalid alert event")
        order = attempt.get("order")
        if not _is_int(order) or not 1 <= order <= _MAX_GO_NUMBER:
            raise ValueError("invalid alert event")
        deployment_id = attempt.get("deployment_id")
        if model_group == "smart":
            if deployment_id != _SMART_DEPLOYMENT_ID:
                raise ValueError("invalid alert event")
        elif not _valid_go_sub_deployment_id(deployment_id):
            raise ValueError("invalid alert event")
        if not _valid_status_code(attempt.get("status_code")):
            raise ValueError("invalid alert event")


def project_v1_event(
    event: Mapping[str, object],
    *,
    event_id_factory: EventIdFactory = _new_event_id,
) -> dict[str, object]:
    if not isinstance(event, Mapping):
        raise ValueError("invalid alert event")
    event_name = event.get("event")
    if not isinstance(event_name, str) or event_name not in _ALLOWED_EVENTS:
        raise ValueError("invalid alert event")
    event_id = event_id_factory()
    payload: dict[str, object] = {
        "v": 1,
        "event": event_name,
        "model_group": event.get("model_group"),
        "event_id": event_id,
    }
    if event_name in (_EVENT_SUBSCRIPTION_EXHAUSTED, _EVENT_SUBSCRIPTION_ACCESS_LOST):
        payload["deployment_id"] = event.get("deployment_id")
        payload["attempt"] = event.get("attempt")
        payload["order"] = event.get("order")
        if event_name == _EVENT_SUBSCRIPTION_EXHAUSTED:
            raw_windows = event.get("windows")
            if not isinstance(raw_windows, (list, tuple)):
                raise ValueError("invalid alert event")
            windows: list[dict[str, object]] = []
            for raw_window in raw_windows:
                if not isinstance(raw_window, Mapping):
                    raise ValueError("invalid alert event")
                windows.append(
                    {
                        "name": raw_window.get("name"),
                        "percent": raw_window.get("percent"),
                        "reset_at": raw_window.get("reset_at"),
                    }
                )
            payload["windows"] = windows
    else:
        model_group = event.get("model_group")
        raw_attempts = event.get("attempts")
        if not isinstance(raw_attempts, (list, tuple)):
            raise ValueError("invalid alert event")
        attempts: list[dict[str, object]] = []
        for index, raw_attempt in enumerate(raw_attempts, 1):
            if not isinstance(raw_attempt, Mapping):
                raise ValueError("invalid alert event")
            deployment_id = raw_attempt.get("deployment_id")
            if model_group == "smart":
                deployment_id = _SMART_DEPLOYMENT_ID
            order = raw_attempt.get("order")
            if order is None:
                order = index
            attempts.append(
                {
                    "attempt": index,
                    "order": order,
                    "deployment_id": deployment_id,
                    "status_code": _project_status_code(raw_attempt.get("status_code")),
                }
            )
        payload["status_code"] = _project_status_code(event.get("status_code"))
        payload["attempts"] = attempts
    validate_v1_event(payload)
    return payload


def _validate_notify_token(token: object) -> str:
    if not isinstance(token, str) or _TOKEN_RE.fullmatch(token) is None:
        raise ValueError("invalid notify token")
    return token


def _validate_timeout_seconds(timeout_seconds: object) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("invalid alert timeout")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid alert timeout")
    return value


def _default_http_client(timeout_seconds: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
        trust_env=False,
    )


class BarabashkaAlertTransport(AlertTransport):
    def __init__(
        self,
        token: str,
        *,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        client_factory: HttpClientFactory | None = None,
        event_id_factory: EventIdFactory | None = None,
    ) -> None:
        self._token = _validate_notify_token(token)
        self._timeout_seconds = _validate_timeout_seconds(timeout_seconds)
        if client_factory is not None and not callable(client_factory):
            raise ValueError("invalid HTTP client factory")
        if event_id_factory is not None and not callable(event_id_factory):
            raise ValueError("invalid event id factory")
        self._client_factory: HttpClientFactory = client_factory if client_factory is not None else _default_http_client
        self._event_id_factory: EventIdFactory = event_id_factory if event_id_factory is not None else _new_event_id
        self._url = BARABASHKA_NOTIFY_URL

    def _build_request_body(self, event: Mapping[str, object]) -> bytes:
        payload = project_v1_event(event, event_id_factory=self._event_id_factory)
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(body) > _MAX_REQUEST_BYTES:
            raise ValueError("alert payload too large")
        return body

    async def send(self, event: Mapping[str, object]) -> None:
        body: bytes | None = None
        try:
            body = self._build_request_body(event)
        except Exception:
            body = None
        if body is None:
            raise BarabashkaAlertError("barabashka alert event rejected")
        error: BarabashkaAlertError | None = None
        try:
            with _suppress_transport_logging():
                await self._send_once(body)
        except BarabashkaAlertError as exc:
            error = exc
        except Exception:
            error = BarabashkaAlertError("barabashka alert request failed")
        if error is not None:
            raise error

    async def _send_once(self, body: bytes) -> None:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        async with self._client_factory(self._timeout_seconds) as client:
            async with client.stream("POST", self._url, content=body, headers=headers) as response:
                if response.status_code != 200:
                    raise BarabashkaAlertError(f"barabashka alert failed with HTTP {response.status_code}")
                received = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(received) + len(chunk) > _MAX_RESPONSE_BYTES:
                        raise BarabashkaAlertError("barabashka alert response was too large")
                    received.extend(chunk)
        document: object = None
        try:
            document = json.loads(bytes(received))
        except ValueError:
            document = None
        if not (isinstance(document, dict) and set(document.keys()) == {"ok"} and document.get("ok") is True):
            raise BarabashkaAlertError("barabashka alert response was not accepted")


def _normalize_go_api_keys(go_api_keys: Mapping[int | str, str] | None) -> dict[int, str]:
    normalized: dict[int, str] = {}
    if go_api_keys is None:
        return normalized
    for raw_n, api_key in go_api_keys.items():
        if isinstance(raw_n, bool):
            continue
        if isinstance(raw_n, int):
            number = raw_n
        elif isinstance(raw_n, str) and _GO_NUMBER_RE.fullmatch(raw_n) is not None:
            number = int(raw_n)
        else:
            continue
        if not 1 <= number <= _MAX_GO_NUMBER:
            continue
        if (
            not isinstance(api_key, str)
            or not api_key
            or len(api_key) > 4096
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key)
        ):
            continue
        normalized[number] = api_key
    return normalized


def _go_api_keys_from_environ(environ: Mapping[str, str]) -> dict[int, str]:
    keys: dict[int, str] = {}
    for name, value in environ.items():
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        match = _GO_API_KEY_ENV_RE.fullmatch(name)
        if match is None:
            continue
        keys[int(match.group(1))] = value
    return _normalize_go_api_keys(keys)


class BarabashkaAlertCallback(RouteExhaustionAlertCallback):
    def __init__(
        self,
        *,
        notify_token: str | None = None,
        go_api_keys: Mapping[int | str, str] | None = None,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        client_factory: HttpClientFactory | None = None,
        http_get: GoHttpGetter | None = None,
        event_id_factory: EventIdFactory | None = None,
    ) -> None:
        self._barabashka_enabled = False
        if notify_token is None:
            super().__init__()
            return
        try:
            transport = BarabashkaAlertTransport(
                notify_token,
                timeout_seconds=timeout_seconds,
                client_factory=client_factory,
                event_id_factory=event_id_factory,
            )
        except ValueError:
            super().__init__()
            return
        api_keys = _normalize_go_api_keys(go_api_keys)
        api_key_by_subscription = {f"go_sub_{number}": api_key for number, api_key in api_keys.items()}
        go_subscription_by_deployment = {subscription: subscription for subscription in api_key_by_subscription}
        reader = (
            GoUsageHttpAdapter(api_key_by_subscription, http_get=http_get, timeout_seconds=timeout_seconds)
            if api_key_by_subscription
            else None
        )
        super().__init__(
            transport=transport,
            go_usage_reader=reader,
            go_subscription_by_deployment=go_subscription_by_deployment,
        )
        self._barabashka_enabled = True

    def _schedule_go_usage_check(self, state: _RequestState, deployment_id: object) -> None:
        if state.model_group != "base":
            return
        super()._schedule_go_usage_check(state, deployment_id)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: object,
        cache: object,
        data: dict[str, object],
        call_type: object,
    ) -> object | None:
        if not self._barabashka_enabled:
            return None
        return await super().async_pre_call_hook(user_api_key_dict, cache, data, call_type)

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if not self._barabashka_enabled:
            return None
        return await super().async_pre_call_deployment_hook(kwargs, call_type)

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: CallTypes | None,
        fallback_depth: int | None = None,
    ) -> None:
        if not self._barabashka_enabled:
            return
        await super().async_post_call_failure_deployment_hook(request_data, exception, call_type, fallback_depth)

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: object,
        response: object,
    ) -> object | None:
        if not self._barabashka_enabled:
            return None
        return await super().async_post_call_success_hook(data, user_api_key_dict, response)

    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: object,
        traceback_str: str | None = None,
    ) -> object | None:
        if not self._barabashka_enabled:
            return None
        return await super().async_post_call_failure_hook(
            request_data, original_exception, user_api_key_dict, traceback_str
        )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterable[object],
        request_data: Mapping[str, object],
    ) -> AsyncGenerator[object, None]:
        if not self._barabashka_enabled:
            async for chunk in response:
                yield chunk
            return
        async for chunk in super().async_post_call_streaming_iterator_hook(user_api_key_dict, response, request_data):
            yield chunk


def build_proxy_handler_instance(
    environ: Mapping[str, str] | None = None,
    *,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    client_factory: HttpClientFactory | None = None,
    http_get: GoHttpGetter | None = None,
    event_id_factory: EventIdFactory | None = None,
) -> BarabashkaAlertCallback:
    environment = os.environ if environ is None else environ
    token = environment.get(LITELLM_NOTIFY_TOKEN_ENV)
    if not isinstance(token, str) or _TOKEN_RE.fullmatch(token) is None:
        return BarabashkaAlertCallback()
    return BarabashkaAlertCallback(
        notify_token=token,
        go_api_keys=_go_api_keys_from_environ(environment),
        timeout_seconds=timeout_seconds,
        client_factory=client_factory,
        http_get=http_get,
        event_id_factory=event_id_factory,
    )


proxy_handler_instance = build_proxy_handler_instance()
