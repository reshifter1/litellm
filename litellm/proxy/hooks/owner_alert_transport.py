from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final
from urllib.parse import urlsplit

import httpx

from litellm.proxy.hooks.route_exhaustion_alerts import format_telegram_message

_TELEGRAM_API_BASE: Final = "https://api.telegram.org"
_BOT_TOKEN_RE: Final = re.compile(r"[0-9]{1,32}:[A-Za-z0-9_-]{1,256}")
_PERSONAL_CHAT_ID_RE: Final = re.compile(r"[1-9][0-9]{0,19}")
_PROXY_SCHEMES: Final = frozenset({"http", "https", "socks5", "socks5h"})
_MAX_RESPONSE_BYTES: Final = 64 * 1024
_TRANSPORT_LOGGER_NAMES: Final = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)
_suppress_transport_logs: Final = ContextVar("owner_alert_transport_suppress_logs", default=False)

HttpClientFactory = Callable[[str, float], httpx.AsyncClient]


class OwnerAlertTransportError(RuntimeError):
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


def _validate_bot_token(bot_token: object) -> str:
    if not isinstance(bot_token, str) or _BOT_TOKEN_RE.fullmatch(bot_token) is None:
        raise ValueError("invalid Telegram bot token")
    return bot_token


def _validate_chat_id(chat_id: object) -> str:
    if isinstance(chat_id, bool):
        raise ValueError("invalid personal Telegram recipient")
    if isinstance(chat_id, int):
        if chat_id <= 0:
            raise ValueError("invalid personal Telegram recipient")
        value = str(chat_id)
    elif isinstance(chat_id, str):
        value = chat_id
    else:
        raise ValueError("invalid personal Telegram recipient")
    if _PERSONAL_CHAT_ID_RE.fullmatch(value) is None:
        raise ValueError("invalid personal Telegram recipient")
    return value


def _validate_proxy_url(proxy_url: object) -> str:
    if not isinstance(proxy_url, str) or not proxy_url or len(proxy_url) > 2048:
        raise ValueError("explicit proxy URL is required")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in proxy_url):
        raise ValueError("invalid explicit proxy URL")
    try:
        parsed = urlsplit(proxy_url)
        port = parsed.port
    except ValueError:
        parsed = None
        port = None
    if parsed is None:
        raise ValueError("invalid explicit proxy URL")
    if parsed.scheme.lower() not in _PROXY_SCHEMES or not parsed.hostname:
        raise ValueError("invalid explicit proxy URL")
    if port is not None and not 0 < port < 65536:
        raise ValueError("invalid explicit proxy URL")
    if parsed.query or parsed.fragment:
        raise ValueError("invalid explicit proxy URL")
    return proxy_url


def _validate_timeout_seconds(timeout_seconds: object) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("invalid alert timeout")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid alert timeout")
    return value


def _default_http_client(proxy_url: str, timeout_seconds: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        proxy=proxy_url,
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
        trust_env=False,
    )


class OwnerAlertTransport:
    def __init__(
        self,
        *,
        bot_token: str,
        chat_id: str | int,
        proxy_url: str,
        timeout_seconds: float = 5.0,
        client_factory: HttpClientFactory | None = None,
    ) -> None:
        token = _validate_bot_token(bot_token)
        self._chat_id = _validate_chat_id(chat_id)
        self._proxy_url = _validate_proxy_url(proxy_url)
        self._timeout_seconds = _validate_timeout_seconds(timeout_seconds)
        if client_factory is not None and not callable(client_factory):
            raise ValueError("invalid HTTP client factory")
        self._client_factory: HttpClientFactory = client_factory if client_factory is not None else _default_http_client
        self._url = f"{_TELEGRAM_API_BASE}/bot{token}/sendMessage"

    async def send(self, event: Mapping[str, object]) -> None:
        error: OwnerAlertTransportError | None = None
        try:
            payload: dict[str, object] = {
                "chat_id": self._chat_id,
                "text": format_telegram_message(event),
                "disable_web_page_preview": True,
            }
            with _suppress_transport_logging():
                await self._send_once(payload)
        except OwnerAlertTransportError as exc:
            error = exc
        except Exception:
            error = OwnerAlertTransportError("telegram alert request failed")
        if error is not None:
            raise error

    async def _send_once(self, payload: Mapping[str, object]) -> None:
        async with self._client_factory(self._proxy_url, self._timeout_seconds) as client:
            async with client.stream("POST", self._url, json=payload) as response:
                if response.status_code != 200:
                    raise OwnerAlertTransportError(f"telegram alert failed with HTTP {response.status_code}")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                        raise OwnerAlertTransportError("telegram alert response was too large")
                    body.extend(chunk)
        document: object = None
        try:
            document = json.loads(bytes(body))
        except ValueError:
            document = None
        if not isinstance(document, dict) or document.get("ok") is not True:
            raise OwnerAlertTransportError("telegram alert response was not accepted")
