import asyncio
import inspect
import json
import math
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import CallTypes

_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_STATUS_IN_TEXT_RE = re.compile(r"(?<!\d)([1-5]\d\d)(?!\d)")
_CHAT_CALL_TYPES = frozenset({"completion", "acompletion"})
_ALLOWED_ROUTE_ERROR = "All configured routes failed"


def _safe_label(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or not _SAFE_LABEL_RE.match(candidate):
        return None
    return candidate


def _safe_error_type(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or not _SAFE_TYPE_RE.match(candidate):
        return None
    return candidate


def _coerce_status_code(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 100 <= value <= 599 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            code = int(text)
            return code if 100 <= code <= 599 else None
        match = _STATUS_IN_TEXT_RE.search(text)
        if match is not None:
            return int(match.group(1))
    return None


def _effective_exception(exception: BaseException) -> BaseException:
    from litellm.exceptions import MidStreamFallbackError

    current: BaseException = exception
    seen: set[int] = set()
    while (
        isinstance(current, MidStreamFallbackError)
        and isinstance(current.original_exception, BaseException)
        and id(current) not in seen
    ):
        seen.add(id(current))
        current = current.original_exception
    return current


def _extract_status_code(exception: BaseException) -> int | None:
    effective = _effective_exception(exception)
    for attribute in ("status_code", "code"):
        status = _coerce_status_code(getattr(effective, attribute, None))
        if status is not None:
            return status
    response = getattr(effective, "response", None)
    return _coerce_status_code(getattr(response, "status_code", None))


def _exception_outcome(exception: BaseException) -> tuple[int | None, str | None]:
    effective = _effective_exception(exception)
    return _extract_status_code(effective), _safe_error_type(type(effective).__name__)


_SUBSCRIPTION_EXHAUSTED_EVENT = "litellm_subscription_exhausted"
_SUBSCRIPTION_ACCESS_LOST_EVENT = "litellm_subscription_access_lost"
_GO_PROVIDER = "opencode_go"
_GO_WINDOW_NAMES = ("rolling", "weekly", "monthly")
_GO_TZ_SUFFIX_RE = re.compile(r"(?:[zZ]|[+-]\d{2}:\d{2})$")
_MAX_GO_DEDUPE_KEYS = 512
_GO_USAGE_BODY_LIMIT = 1_000_000

GoUsageReader = Callable[[str], Awaitable[object]]
GoHttpGetter = Callable[[str, Mapping[str, str], float], object]
GO_USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
_DEFAULT_GO_USAGE_TIMEOUT = 5.0
_MAX_GO_USAGE_TIMEOUT = 30.0
_DEFAULT_GO_USAGE_MAX_BYTES = 64 * 1024
_GO_USAGE_HTTP_BODY_LIMIT = _GO_USAGE_BODY_LIMIT


def _go_percent(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        finite = math.isfinite(float(value))
    except OverflowError:
        return None
    if not finite or value < 0 or value > 100:
        return None
    return value


def _parse_go_reset_at(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or _GO_TZ_SUFFIX_RE.search(text) is None:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    utc = parsed.astimezone(timezone.utc)
    return f"{utc.strftime('%Y-%m-%dT%H:%M:%S')}.{utc.microsecond // 1000:03d}Z"


def _parse_go_usage_windows(body: object) -> list[dict[str, object]]:
    """Parse the official OpenCode Go usage payload into confirmed exhausted windows only."""
    if not isinstance(body, str) or len(body) > _GO_USAGE_BODY_LIMIT:
        return []
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return []
    if not isinstance(payload, dict):
        return []
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    windows: list[dict[str, object]] = []
    for name in _GO_WINDOW_NAMES:
        raw = usage.get(name)
        if not isinstance(raw, dict):
            continue
        status = _safe_label(raw.get("status"))
        percent = _go_percent(raw.get("percent"))
        reset_at = _parse_go_reset_at(raw.get("resetsAt"))
        if status is None or percent is None or reset_at is None:
            continue
        if status != "ok" or percent >= 100:
            windows.append(
                {
                    "name": name,
                    "status": status,
                    "percent": percent,
                    "reset_at": reset_at,
                }
            )
    return windows


def _is_go_entitlement_body(body: object) -> bool:
    if not isinstance(body, str) or len(body) > _GO_USAGE_BODY_LIMIT:
        return False
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return False
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if not isinstance(error, dict):
        return False
    for field_name in ("type", "code", "name"):
        value = error.get(field_name)
        if isinstance(value, str) and value.strip():
            return value.strip() == "EntitlementError"
    return False


def _go_reader_result(result: object) -> tuple[int | None, str | None]:
    if result is None:
        return None, None
    if isinstance(result, Mapping):
        status = result.get("status")
        body = result.get("body", result.get("text"))
    elif isinstance(result, (list, tuple)) and len(result) == 2:
        status, body = result
    else:
        status = getattr(result, "status", None)
        body = getattr(result, "body", getattr(result, "text", None))
    if isinstance(status, bool) or not isinstance(status, int):
        return None, None
    return status, body if isinstance(body, str) else None


def _bounded_positive_float(value: object, default: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        numeric = float(value)
    except OverflowError:
        return default
    if not math.isfinite(numeric) or numeric <= 0:
        return default
    return min(numeric, maximum)


def _bounded_positive_int(value: object, default: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return default
    return min(value, maximum)


def _safe_header_text(value: object, *, limit: int = 256) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or len(text) > limit or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return ""
    return text


class GoUsageHttpAdapter:
    """Opt-in official Go usage reader; tests inject ``http_get`` instead of network."""

    USAGE_URL = GO_USAGE_URL

    def __init__(
        self,
        api_key_by_subscription: Mapping[str, str],
        *,
        http_get: GoHttpGetter | None = None,
        timeout_seconds: float = _DEFAULT_GO_USAGE_TIMEOUT,
        max_response_bytes: int = _DEFAULT_GO_USAGE_MAX_BYTES,
        session: str = "",
        user_agent: str = "",
    ):
        self._api_key_by_subscription = {
            str(subscription): str(api_key) for subscription, api_key in api_key_by_subscription.items()
        }
        self._http_get: GoHttpGetter = http_get if callable(http_get) else self._default_http_get
        self._timeout_seconds = _bounded_positive_float(
            timeout_seconds, _DEFAULT_GO_USAGE_TIMEOUT, _MAX_GO_USAGE_TIMEOUT
        )
        self._max_response_bytes = _bounded_positive_int(
            max_response_bytes, _DEFAULT_GO_USAGE_MAX_BYTES, _GO_USAGE_HTTP_BODY_LIMIT
        )
        self._session = _safe_header_text(session)
        self._user_agent = _safe_header_text(user_agent)

    async def _default_http_get(
        self, url: str, headers: Mapping[str, str], timeout_seconds: float
    ) -> Mapping[str, object]:
        import httpx

        timeout = httpx.Timeout(timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            async with client.stream("GET", url, headers=headers) as response:
                chunks: list[bytes] = []
                received = 0
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > self._max_response_bytes:
                        return {"status_code": response.status_code, "text": ""}
                    chunks.append(chunk)
                text = b"".join(chunks).decode(response.encoding or "utf-8", "replace")
                return {"status_code": response.status_code, "text": text}

    @staticmethod
    def _response_parts(response: object) -> tuple[int | None, str | None]:
        if isinstance(response, Mapping):
            status = response.get("status_code", response.get("status"))
            body = response.get("text", response.get("body"))
        else:
            status = getattr(response, "status_code", getattr(response, "status", None))
            body = getattr(response, "text", None)
            if body is None:
                body = getattr(response, "body", getattr(response, "content", None))
        if isinstance(status, bool) or not isinstance(status, int):
            return None, None
        if isinstance(body, bytes):
            body = body.decode("utf-8", "replace")
        return status, body if isinstance(body, str) else None

    async def __call__(self, subscription: str) -> object:
        safe_subscription = _safe_label(subscription)
        if safe_subscription is None:
            return None
        api_key = self._api_key_by_subscription.get(safe_subscription)
        if (
            not isinstance(api_key, str)
            or not api_key
            or len(api_key) > 4096
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key)
        ):
            return None
        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        if self._session:
            headers["x-opencode-session"] = self._session
        if self._user_agent:
            headers["User-Agent"] = self._user_agent
        try:
            call = self._http_get(self.USAGE_URL, headers, self._timeout_seconds)
            if inspect.isawaitable(call):
                response = await asyncio.wait_for(call, timeout=self._timeout_seconds)
            else:
                response = call
        except Exception:
            return {"status": 0, "body": ""}
        try:
            status, body = self._response_parts(response)
            if status is None:
                return {"status": 0, "body": ""}
            if body and len(body.encode("utf-8", "replace")) > self._max_response_bytes:
                body = ""
            return {"status": status, "body": body or ""}
        except Exception:
            return {"status": 0, "body": ""}


def _stream_failure_types(exception: BaseException) -> tuple[list[str], bool, str | None]:
    from litellm.exceptions import MidStreamFallbackError

    final_wrapper: MidStreamFallbackError | None = None
    if isinstance(exception, MidStreamFallbackError):
        final_wrapper = exception
    else:
        for candidate in (getattr(exception, "__cause__", None), getattr(exception, "__context__", None)):
            if isinstance(candidate, MidStreamFallbackError) and candidate.original_exception is exception:
                final_wrapper = candidate
                break
    stream_origin = final_wrapper is not None
    final_type = _safe_error_type(type(_effective_exception(exception)).__name__) if stream_origin else None
    skip_id = id(final_wrapper) if final_wrapper is not None else None
    collected: list[str] = []
    seen: set[int] = set()

    def walk(obj: object) -> None:
        if not isinstance(obj, BaseException) or id(obj) in seen:
            return
        seen.add(id(obj))
        for child in (getattr(obj, "__context__", None), getattr(obj, "__cause__", None)):
            if isinstance(child, BaseException):
                walk(child)
        if isinstance(obj, MidStreamFallbackError) and id(obj) != skip_id:
            inner_type = _safe_error_type(type(_effective_exception(obj)).__name__)
            if inner_type is not None:
                collected.append(inner_type)

    walk(exception)
    if stream_origin and final_type is not None:
        collected.append(final_type)
    return collected, stream_origin, final_type


def _as_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    return None


def _extract_metadata(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    for key in ("metadata", "litellm_metadata"):
        metadata = _as_mapping(kwargs.get(key))
        if metadata is not None:
            return metadata
    return {}


def _is_chat_call_type(call_type: object) -> bool:
    if call_type is None:
        return True
    value = getattr(call_type, "value", call_type)
    return isinstance(value, str) and value in _CHAT_CALL_TYPES


def _delta_has_output(delta: object) -> bool:
    mapping = _as_mapping(delta)
    if mapping is not None:
        content = mapping.get("content")
        if isinstance(content, str) and content:
            return True
        reasoning = mapping.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            return True
        tool_calls = mapping.get("tool_calls")
        if isinstance(tool_calls, (list, tuple)) and len(tool_calls) > 0:
            return True
        if tool_calls:
            return True
        function_call = mapping.get("function_call")
        return function_call is not None and function_call != ""
    content = getattr(delta, "content", None)
    if isinstance(content, str) and content:
        return True
    reasoning = getattr(delta, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning:
        return True
    tool_calls = getattr(delta, "tool_calls", None)
    if isinstance(tool_calls, (list, tuple)) and len(tool_calls) > 0:
        return True
    if tool_calls:
        return True
    function_call = getattr(delta, "function_call", None)
    return function_call is not None and function_call != ""


def _chunk_has_output(chunk: object) -> bool:
    mapping = _as_mapping(chunk)
    if mapping is not None:
        choices = mapping.get("choices")
    else:
        model_dump = getattr(chunk, "model_dump", None)
        if callable(model_dump):
            try:
                payload = model_dump(mode="json", exclude_none=True)
            except TypeError:
                payload = model_dump()
            payload_mapping = _as_mapping(payload)
            choices = payload_mapping.get("choices") if payload_mapping is not None else None
        else:
            choices = getattr(chunk, "choices", None)
    if not isinstance(choices, (list, tuple)):
        return False
    for choice in choices:
        choice_mapping = _as_mapping(choice)
        delta = choice_mapping.get("delta") if choice_mapping is not None else getattr(choice, "delta", None)
        if delta is not None and _delta_has_output(delta):
            return True
        text = choice_mapping.get("text") if choice_mapping is not None else getattr(choice, "text", None)
        if isinstance(text, str) and text:
            return True
    return False


def format_telegram_message(event: Mapping[str, object]) -> str:
    model_group = _safe_label(event.get("model_group")) or "unknown"
    event_name = event.get("event")
    if event_name in (_SUBSCRIPTION_EXHAUSTED_EVENT, _SUBSCRIPTION_ACCESS_LOST_EVENT):
        if event_name == _SUBSCRIPTION_ACCESS_LOST_EVENT:
            lines = [f"LiteLLM subscription access lost: {model_group}"]
        else:
            lines = [f"LiteLLM subscription exhausted: {model_group}"]
        subscription = _safe_label(event.get("subscription"))
        if subscription is not None:
            lines.append(f"subscription: {subscription}")
        deployment_id = _safe_label(event.get("deployment_id"))
        if deployment_id is not None:
            lines.append(f"deployment: {deployment_id}")
        if event_name == _SUBSCRIPTION_ACCESS_LOST_EVENT:
            usage_status = _coerce_status_code(event.get("usage_status"))
            if usage_status is not None:
                lines.append(f"usage status: {usage_status}")
            reason = _safe_label(event.get("reason"))
            if reason is not None:
                lines.append(f"reason: {reason}")
        else:
            windows = event.get("windows")
            if isinstance(windows, (list, tuple)):
                for window in windows:
                    window_mapping = _as_mapping(window)
                    if window_mapping is None:
                        continue
                    name = window_mapping.get("name")
                    if not isinstance(name, str) or name not in _GO_WINDOW_NAMES:
                        continue
                    status = _safe_label(window_mapping.get("status")) or "unknown"
                    percent = _go_percent(window_mapping.get("percent"))
                    parts = [f"window {name}: status={status}"]
                    if percent is not None:
                        parts.append(f"percent={percent:g}")
                    reset_at = _parse_go_reset_at(window_mapping.get("reset_at"))
                    if reset_at is not None:
                        parts.append(f"reset={reset_at}")
                    lines.append(" ".join(parts))
        text = "\n".join(lines)
        if len(text) > 3500:
            text = text[:3497] + "..."
        return text
    lines = [f"LiteLLM route exhausted: {model_group}"]
    status_code = _coerce_status_code(event.get("status_code"))
    if status_code is not None:
        lines.append(f"final status: {status_code}")
    error_type = _safe_error_type(event.get("error_type"))
    if error_type is not None:
        lines.append(f"final error: {error_type}")
    attempts = event.get("attempts")
    if not isinstance(attempts, (list, tuple)):
        attempts = ()
    for index, attempt in enumerate(attempts, 1):
        attempt_mapping = _as_mapping(attempt)
        if attempt_mapping is None:
            continue
        parts = [f"attempt {attempt_mapping.get('attempt', index)}:"]
        order = attempt_mapping.get("order")
        if isinstance(order, int) and not isinstance(order, bool):
            parts.append(f"order={order}")
        deployment_id = _safe_label(attempt_mapping.get("deployment_id"))
        if deployment_id is not None:
            parts.append(f"deployment={deployment_id}")
        attempt_status = _coerce_status_code(attempt_mapping.get("status_code"))
        if attempt_status is not None:
            parts.append(f"status={attempt_status}")
        attempt_error = _safe_error_type(attempt_mapping.get("error_type"))
        if attempt_error is not None:
            parts.append(f"error={attempt_error}")
        lines.append(" ".join(parts))
    text = "\n".join(lines)
    if len(text) > 3500:
        text = text[:3497] + "..."
    return text


class AlertTransport:
    async def send(self, event: Mapping[str, object]) -> None:
        raise NotImplementedError


class DisabledTransport(AlertTransport):
    async def send(self, event: Mapping[str, object]) -> None:
        return None


class JsonWebhookTransport(AlertTransport):
    def __init__(
        self,
        url: str,
        *,
        sender: Callable[[str, Mapping[str, object]], Awaitable[None]] | None = None,
        timeout_seconds: float = 5.0,
    ):
        self._url = url
        self._sender = sender
        self._timeout_seconds = timeout_seconds

    async def send(self, event: Mapping[str, object]) -> None:
        if self._sender is not None:
            await self._sender(self._url, event)
            return
        import httpx

        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            response = await client.post(self._url, json=event)
            response.raise_for_status()


class TelegramBotTransport(AlertTransport):
    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        *,
        sender: Callable[[str, Mapping[str, object]], Awaitable[None]] | None = None,
        api_base: str = "https://api.telegram.org",
        timeout_seconds: float = 5.0,
    ):
        self._url = f"{api_base.rstrip('/')}/bot{bot_token}/sendMessage"
        self._chat_id = chat_id
        self._sender = sender
        self._timeout_seconds = timeout_seconds

    async def send(self, event: Mapping[str, object]) -> None:
        payload: dict[str, object] = {
            "chat_id": self._chat_id,
            "text": format_telegram_message(event),
            "disable_web_page_preview": True,
        }
        if self._sender is not None:
            await self._sender(self._url, payload)
            return
        import httpx

        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            response = await client.post(self._url, json=payload)
            response.raise_for_status()


@dataclass
class _AttemptRecord:
    deployment_id: str | None
    order: int | None
    status_code: int | None = None
    error_type: str | None = None


@dataclass
class _RequestState:
    request_token: str
    requested_model: str | None = None
    model_group: str | None = None
    attempts: list[_AttemptRecord] = field(default_factory=list)
    partial_output: bool = False
    updated_at: float = 0.0


class RouteExhaustionAlertCallback(CustomLogger):
    _TOKEN_ATTRIBUTE = "_route_exhaustion_request_token"

    def __init__(
        self,
        *,
        transport: AlertTransport | None = None,
        target_groups: Iterable[str] = ("base", "smart"),
        state_ttl_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
        go_usage_reader: GoUsageReader | None = None,
        go_subscription_by_deployment: Mapping[str, str] | None = None,
    ):
        super().__init__()
        self._transport = transport or DisabledTransport()
        self._target_groups = frozenset(str(group).strip() for group in target_groups if str(group).strip())
        self._state_ttl_seconds = state_ttl_seconds
        self._clock = clock
        self._go_usage_reader = go_usage_reader
        self._go_subscription_by_deployment = {
            str(deployment_id): str(subscription)
            for deployment_id, subscription in (go_subscription_by_deployment or {}).items()
        }
        self._go_dedupe_keys: dict[tuple[str, ...], None] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._states: dict[str, _RequestState] = {}
        self._request_token: ContextVar[str | None] = ContextVar(
            f"route_exhaustion_request_token_{id(self)}", default=None
        )

    def _now(self) -> float:
        return float(self._clock())

    def _token_from_logging_obj(self, logging_obj: object) -> str | None:
        token = getattr(logging_obj, self._TOKEN_ATTRIBUTE, None)
        if isinstance(token, str) and 0 < len(token) <= 64:
            return token
        return None

    def _bind_logging_obj(self, logging_obj: object, token: str) -> bool:
        try:
            setattr(logging_obj, self._TOKEN_ATTRIBUTE, token)
            return True
        except Exception:
            return False

    def _candidate_request_tokens(self, data: object = None) -> list[str]:
        tokens: list[str] = []
        context_token = self._request_token.get()
        if context_token is not None:
            tokens.append(context_token)
        if isinstance(data, Mapping):
            logging_token = self._token_from_logging_obj(data.get("litellm_logging_obj"))
            if logging_token is not None and logging_token not in tokens:
                tokens.append(logging_token)
        return tokens

    def _token_for_active_state(self, data: object = None) -> tuple[str | None, _RequestState | None]:
        tokens = self._candidate_request_tokens(data)
        for token in tokens:
            state = self._states.get(token)
            if state is not None:
                return token, state
        return (tokens[0] if tokens else None), None

    def _clear_request_token(self) -> None:
        self._request_token.set(None)

    def _drop_request(self, token: str) -> None:
        self._states.pop(token, None)

    def _prune(self, now: float, keep: str | None = None) -> None:
        expired_states = [
            token
            for token, state in tuple(self._states.items())
            if token != keep and now - state.updated_at > self._state_ttl_seconds
        ]
        for token in expired_states:
            self._states.pop(token, None)

    def _is_target_group(self, value: object) -> bool:
        return isinstance(value, str) and value.strip() in self._target_groups

    def _get_or_create_state(
        self,
        request_token: str,
        *,
        model_group: str | None = None,
        requested_model: str | None = None,
    ) -> _RequestState:
        state = self._states.get(request_token)
        if state is None:
            state = _RequestState(
                request_token=request_token,
                requested_model=_safe_label(requested_model),
                model_group=_safe_label(model_group),
                updated_at=self._now(),
            )
            self._states[request_token] = state
            return state
        if state.model_group is None and self._is_target_group(model_group):
            state.model_group = _safe_label(model_group)
        if state.requested_model is None and _safe_label(requested_model) is not None:
            state.requested_model = _safe_label(requested_model)
        state.updated_at = self._now()
        return state

    @staticmethod
    def _deployment_id(kwargs: Mapping[str, object], metadata: Mapping[str, object]) -> str | None:
        model_info = _as_mapping(kwargs.get("model_info"))
        if model_info is None:
            model_info = _as_mapping(metadata.get("model_info"))
        if model_info is None:
            return None
        return _safe_label(model_info.get("id"))

    @staticmethod
    def _apply_previous_models(state: _RequestState, metadata: Mapping[str, object]) -> None:
        previous = metadata.get("previous_models")
        if not isinstance(previous, (list, tuple)):
            return
        for item in previous:
            mapping = _as_mapping(item)
            if mapping is None:
                continue
            deployment_id = _safe_label(mapping.get("deployment_id"))
            error_type = _safe_error_type(mapping.get("exception_type"))
            if error_type == "MidStreamFallbackError":
                error_type = None
            if deployment_id is None:
                continue
            for attempt in reversed(state.attempts):
                if attempt.deployment_id != deployment_id:
                    continue
                if attempt.error_type is None and error_type is not None:
                    attempt.error_type = error_type
                break

    async def async_pre_call_hook(
        self,
        user_api_key_dict: object,
        cache: object,
        data: dict[str, object],
        call_type: object,
    ) -> object | None:
        if not _is_chat_call_type(call_type):
            self._clear_request_token()
            return None
        data_mapping = _as_mapping(data)
        if data_mapping is None:
            self._clear_request_token()
            return None
        token = uuid.uuid4().hex
        self._request_token.set(token)
        logging_obj = data_mapping.get("litellm_logging_obj")
        if logging_obj is not None:
            self._bind_logging_obj(logging_obj, token)
        self._prune(self._now(), keep=token)
        return None

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if not _is_chat_call_type(call_type):
            return None
        metadata = _extract_metadata(kwargs)
        resolved_group = _safe_label(metadata.get("deployment_model_name"))
        if resolved_group is None or not self._is_target_group(resolved_group):
            return None
        tokens = self._candidate_request_tokens(kwargs)
        matching_token = next((candidate for candidate in tokens if candidate in self._states), None)
        token = matching_token or self._request_token.get() or (tokens[0] if tokens else None)
        if token is None:
            return None
        now = self._now()
        self._prune(now, keep=token)
        existing = self._states.get(token)
        if existing is not None and existing.model_group is not None and existing.model_group != resolved_group:
            return None
        public_group = _safe_label(metadata.get("model_group")) or _safe_label(metadata.get("original_model_group"))
        if existing is not None and existing.requested_model is not None:
            requested_model = existing.requested_model
        elif public_group is not None and public_group != resolved_group:
            requested_model = public_group
        else:
            requested_model = None
        state = self._get_or_create_state(
            token,
            model_group=resolved_group,
            requested_model=requested_model,
        )
        self._apply_previous_models(state, metadata)
        deployment_id = self._deployment_id(kwargs, metadata)
        state.attempts.append(_AttemptRecord(deployment_id=deployment_id, order=len(state.attempts) + 1))
        state.updated_at = now
        return None

    def _record_attempt_outcome(
        self,
        request_token: str,
        *,
        deployment_id: object,
        status_code: object,
        error_type: object,
    ) -> None:
        state = self._states.get(request_token)
        if state is None:
            return
        safe_deployment = _safe_label(deployment_id)
        safe_status = _coerce_status_code(status_code)
        safe_error = _safe_error_type(error_type)
        target: _AttemptRecord | None = None
        fallback: _AttemptRecord | None = None
        if safe_deployment is not None:
            for attempt in reversed(state.attempts):
                if attempt.deployment_id != safe_deployment:
                    continue
                if fallback is None:
                    fallback = attempt
                if attempt.status_code is None and attempt.error_type is None:
                    target = attempt
                    break
            if target is None:
                target = fallback
        else:
            for attempt in reversed(state.attempts):
                if attempt.status_code is None or attempt.error_type is None:
                    target = attempt
                    break
        if target is None:
            return
        if safe_status is not None:
            target.status_code = safe_status
        if safe_error is not None:
            target.error_type = safe_error
        state.updated_at = self._now()

    def _attempt_for_deployment(self, state: _RequestState, deployment_id: str | None) -> _AttemptRecord | None:
        if deployment_id is not None:
            for attempt in reversed(state.attempts):
                if attempt.deployment_id == deployment_id:
                    return attempt
        return state.attempts[-1] if state.attempts else None

    @staticmethod
    def _is_go_deployment(request_data: Mapping[str, object], metadata: Mapping[str, object]) -> bool:
        for source in (request_data, metadata):
            provider = source.get("custom_llm_provider")
            if isinstance(provider, str) and provider.strip() == _GO_PROVIDER:
                return True
        for value in (
            request_data.get("model"),
            metadata.get("deployment"),
            metadata.get("deployment_model_name"),
        ):
            if isinstance(value, str) and value.strip().startswith(f"{_GO_PROVIDER}/"):
                return True
        return False

    def _go_subscription_for_deployment(
        self,
        deployment_id: str,
        request_data: Mapping[str, object],
        metadata: Mapping[str, object],
    ) -> str | None:
        if deployment_id in self._go_subscription_by_deployment:
            return _safe_label(self._go_subscription_by_deployment[deployment_id])
        if self._is_go_deployment(request_data, metadata):
            return _safe_label(deployment_id)
        return None

    def _claim_go_dedupe_keys(self, keys: Iterable[tuple[str, ...]]) -> list[tuple[str, ...]]:
        fresh: list[tuple[str, ...]] = []
        for key in keys:
            if key in self._go_dedupe_keys:
                continue
            self._go_dedupe_keys[key] = None
            fresh.append(key)
        while len(self._go_dedupe_keys) > _MAX_GO_DEDUPE_KEYS:
            self._go_dedupe_keys.pop(next(iter(self._go_dedupe_keys)))
        return fresh

    async def _send_subscription_event(self, event: Mapping[str, object]) -> None:
        try:
            await self._transport.send(event)
        except Exception as exc:
            verbose_proxy_logger.warning(
                "subscription alert transport failed: %s",
                type(exc).__name__,
            )

    async def _confirm_go_subscription(
        self,
        reader: GoUsageReader,
        subscription: str,
        context: Mapping[str, object],
    ) -> None:
        try:
            result = await reader(subscription)
        except Exception as exc:
            verbose_proxy_logger.warning("go usage reader failed: %s", type(exc).__name__)
            return
        status, body = _go_reader_result(result)
        if status == 200:
            windows = _parse_go_usage_windows(body)
            if not windows:
                return
            keys = [("window", subscription, str(window["name"]), str(window["reset_at"])) for window in windows]
            fresh_keys = set(self._claim_go_dedupe_keys(keys))
            fresh_windows = [
                window
                for window in windows
                if ("window", subscription, str(window["name"]), str(window["reset_at"])) in fresh_keys
            ]
            if not fresh_windows:
                return
            event: dict[str, object] = {
                **context,
                "event": _SUBSCRIPTION_EXHAUSTED_EVENT,
                "provider": _GO_PROVIDER,
                "windows": fresh_windows,
            }
            await self._send_subscription_event(event)
            return
        if status == 403 and _is_go_entitlement_body(body):
            if not self._claim_go_dedupe_keys([("entitlement", subscription)]):
                return
            event = {
                **context,
                "event": _SUBSCRIPTION_ACCESS_LOST_EVENT,
                "provider": _GO_PROVIDER,
                "usage_status": 403,
                "reason": "EntitlementError",
            }
            await self._send_subscription_event(event)

    def _schedule_go_usage_check(
        self,
        request_data: Mapping[str, object],
        metadata: Mapping[str, object],
        state: _RequestState,
        deployment_id: object,
        exception: BaseException,
    ) -> None:
        reader = self._go_usage_reader
        if reader is None or state.model_group is None or not self._is_target_group(state.model_group):
            return
        model_group = _safe_label(state.model_group)
        if model_group is None:
            return
        attempt = self._attempt_for_deployment(state, _safe_label(deployment_id))
        safe_deployment = _safe_label(deployment_id) or (attempt.deployment_id if attempt is not None else None)
        if safe_deployment is None:
            return
        subscription = self._go_subscription_for_deployment(safe_deployment, request_data, metadata)
        if subscription is None:
            return
        attempt_index = (
            next(
                (index for index, candidate in enumerate(state.attempts, 1) if candidate is attempt),
                len(state.attempts),
            )
            if attempt is not None
            else len(state.attempts)
        )
        order = attempt.order if attempt is not None and attempt.order is not None else attempt_index
        context: dict[str, object] = {
            "model_group": model_group,
            "subscription": subscription,
            "deployment_id": safe_deployment,
            "attempt": attempt_index,
            "order": order,
        }
        if state.requested_model is not None and state.requested_model != model_group:
            context["requested_model"] = state.requested_model
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._confirm_go_subscription(reader, subscription, context))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def wait_for_background_tasks(self) -> None:
        while self._background_tasks:
            await asyncio.gather(*tuple(self._background_tasks), return_exceptions=True)

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: CallTypes | None,
        fallback_depth: int | None = None,
    ) -> None:
        if not _is_chat_call_type(call_type):
            return
        token, state = self._token_for_active_state(request_data)
        if token is None or state is None:
            return
        metadata = _extract_metadata(request_data)
        resolved_group = _safe_label(metadata.get("deployment_model_name"))
        if resolved_group is not None and state.model_group is not None and state.model_group != resolved_group:
            return
        self._apply_previous_models(state, metadata)
        deployment_id = self._deployment_id(request_data, metadata)
        status_code, error_type = _exception_outcome(exception)
        self._record_attempt_outcome(
            token,
            deployment_id=deployment_id,
            status_code=status_code,
            error_type=error_type,
        )
        self._schedule_go_usage_check(
            request_data,
            metadata,
            state,
            deployment_id,
            exception,
        )

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: object,
        response: object,
    ) -> object | None:
        token, _ = self._token_for_active_state(data)
        self._clear_request_token()
        if token is not None:
            self._drop_request(token)
        return None

    def _build_event(
        self,
        state: _RequestState,
        final_status: int | None,
        final_error_type: str | None,
    ) -> dict[str, object] | None:
        model_group = _safe_label(state.model_group)
        if model_group is None:
            return None
        attempts: list[dict[str, object]] = []
        for index, attempt in enumerate(state.attempts, 1):
            attempt_entry: dict[str, object] = {
                "attempt": index,
                "deployment_id": attempt.deployment_id,
                "order": attempt.order if attempt.order is not None else index,
                "status_code": attempt.status_code,
            }
            if attempt.error_type is not None:
                attempt_entry["error_type"] = attempt.error_type
            attempts.append(attempt_entry)
        event: dict[str, object] = {
            "event": "litellm_route_exhausted",
            "model_group": model_group,
            "attempts": attempts,
        }
        if state.requested_model is not None and state.requested_model != model_group:
            event["requested_model"] = state.requested_model
        if final_status is not None:
            event["status_code"] = final_status
        if final_error_type is not None:
            event["error_type"] = final_error_type
        return event

    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: object,
        traceback_str: str | None = None,
    ) -> object | None:
        token, state = self._token_for_active_state(request_data)
        self._clear_request_token()
        if token is None:
            return None
        self._drop_request(token)
        self._prune(self._now(), keep=token)
        if state is None or not state.attempts:
            return None
        if state.model_group is None or not self._is_target_group(state.model_group):
            return None
        metadata = _extract_metadata(request_data)
        self._apply_previous_models(state, metadata)
        final_status, final_error_type = _exception_outcome(original_exception)
        if not state.partial_output:
            stream_types, stream_origin, stream_final_type = _stream_failure_types(original_exception)
            if stream_origin:
                final_status = None
                final_error_type = stream_final_type
            missing_attempts = [attempt for attempt in state.attempts if attempt.error_type is None]
            for attempt, stream_type in zip(reversed(missing_attempts), reversed(stream_types)):
                attempt.error_type = stream_type
        last_attempt = state.attempts[-1]
        if last_attempt.status_code is None and final_status is not None:
            last_attempt.status_code = final_status
        if last_attempt.error_type is None and final_error_type is not None:
            last_attempt.error_type = final_error_type
        event = self._build_event(state, final_status, final_error_type)
        if event is None:
            return None
        if not state.partial_output:
            try:
                await self._transport.send(event)
            except Exception as exc:
                verbose_proxy_logger.warning(
                    "route exhaustion alert transport failed: %s",
                    type(exc).__name__,
                )
        response_status = final_status if final_status is not None else 500
        from fastapi import HTTPException

        attempts = event.get("attempts")
        if not isinstance(attempts, list):
            attempts = []
        detail: dict[str, object] = {
            "error": _ALLOWED_ROUTE_ERROR,
            "model_group": event["model_group"],
            "attempts": attempts,
        }
        if final_error_type is not None:
            detail["error_type"] = final_error_type
        return HTTPException(
            status_code=response_status,
            detail=detail,
        )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterable[object],
        request_data: Mapping[str, object],
    ) -> AsyncGenerator[object, None]:
        token, state = self._token_for_active_state(request_data)
        if token is None or state is None:
            try:
                async for chunk in response:
                    yield chunk
            finally:
                self._clear_request_token()
            return
        saw_output = False
        completed = False
        try:
            async for chunk in response:
                if not saw_output and _chunk_has_output(chunk):
                    saw_output = True
                    state.partial_output = True
                    state.updated_at = self._now()
                yield chunk
            completed = True
        except Exception:
            if saw_output and self._states.get(token) is state:
                state.partial_output = True
                state.updated_at = self._now()
            raise
        finally:
            if completed:
                if self._states.get(token) is state:
                    self._drop_request(token)
                self._clear_request_token()
            elif saw_output and self._states.get(token) is state:
                state.partial_output = True


proxy_handler_instance = RouteExhaustionAlertCallback()
