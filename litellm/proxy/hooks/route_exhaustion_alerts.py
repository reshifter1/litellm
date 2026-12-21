import re
import time
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field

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

    if isinstance(exception, MidStreamFallbackError) and isinstance(exception.original_exception, BaseException):
        return exception.original_exception
    return exception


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


def _extract_request_id(data: object) -> str | None:
    source = _as_mapping(data)
    if source is None:
        logging_obj = getattr(data, "logging_obj", data)
        candidate = getattr(logging_obj, "litellm_call_id", None)
        if isinstance(candidate, str) and 0 < len(candidate) <= 256:
            return candidate
        return None
    candidate = source.get("litellm_call_id")
    if isinstance(candidate, str) and 0 < len(candidate) <= 256:
        return candidate
    for key in ("metadata", "litellm_metadata"):
        metadata = _as_mapping(source.get(key))
        if metadata is not None:
            candidate = metadata.get("litellm_call_id")
            if isinstance(candidate, str) and 0 < len(candidate) <= 256:
                return candidate
    logging_obj = source.get("litellm_logging_obj")
    candidate = getattr(logging_obj, "litellm_call_id", None)
    if isinstance(candidate, str) and 0 < len(candidate) <= 256:
        return candidate
    return None


def _extract_order(*sources: object) -> int | None:
    for source in sources:
        mapping = _as_mapping(source)
        if mapping is None:
            continue
        order = mapping.get("order")
        if isinstance(order, bool):
            continue
        if isinstance(order, int) and order >= 0:
            return order
        if isinstance(order, str) and order.strip().isdigit():
            return int(order.strip())
    return None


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
    request_id: str
    requested_model: str | None = None
    model_group: str | None = None
    attempts: list[_AttemptRecord] = field(default_factory=list)
    partial_output: bool = False
    updated_at: float = 0.0


class RouteExhaustionAlertCallback(CustomLogger):
    def __init__(
        self,
        *,
        transport: AlertTransport | None = None,
        target_groups: Iterable[str] = ("base", "smart"),
        state_ttl_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__()
        self._transport = transport or DisabledTransport()
        self._target_groups = frozenset(str(group).strip() for group in target_groups if str(group).strip())
        self._state_ttl_seconds = state_ttl_seconds
        self._clock = clock
        self._states: dict[str, _RequestState] = {}

    def _now(self) -> float:
        return float(self._clock())

    def _prune(self, now: float, keep: str | None = None) -> None:
        expired = [
            request_id
            for request_id, state in self._states.items()
            if request_id != keep and now - state.updated_at > self._state_ttl_seconds
        ]
        for request_id in expired:
            self._states.pop(request_id, None)

    def _is_target_group(self, value: object) -> bool:
        return isinstance(value, str) and value.strip() in self._target_groups

    def _get_or_create_state(
        self,
        request_id: str,
        *,
        model_group: str | None = None,
        requested_model: str | None = None,
    ) -> _RequestState:
        state = self._states.get(request_id)
        if state is None:
            state = _RequestState(
                request_id=request_id,
                requested_model=_safe_label(requested_model),
                model_group=_safe_label(model_group),
                updated_at=self._now(),
            )
            self._states[request_id] = state
            return state
        if state.model_group is None and self._is_target_group(model_group):
            state.model_group = _safe_label(model_group)
        if state.requested_model is None and _safe_label(requested_model) is not None:
            state.requested_model = _safe_label(requested_model)
        state.updated_at = self._now()
        return state

    @staticmethod
    def _deployment_info(kwargs: Mapping[str, object], metadata: Mapping[str, object]) -> tuple[str | None, object]:
        model_info = _as_mapping(kwargs.get("model_info"))
        if model_info is None:
            model_info = _as_mapping(metadata.get("model_info"))
        if model_info is None:
            return None, {}
        return _safe_label(model_info.get("id")), model_info

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        if not _is_chat_call_type(call_type):
            return None
        request_id = _extract_request_id(kwargs)
        if request_id is None:
            return None
        metadata = _extract_metadata(kwargs)
        resolved_group = _safe_label(metadata.get("deployment_model_name"))
        if resolved_group is None or not self._is_target_group(resolved_group):
            return None
        existing = self._states.get(request_id)
        if existing is not None and existing.model_group is not None and existing.model_group != resolved_group:
            return None
        now = self._now()
        self._prune(now, keep=request_id)
        public_group = _safe_label(metadata.get("model_group")) or _safe_label(metadata.get("original_model_group"))
        requested_model = (
            public_group
            if public_group is not None and public_group != resolved_group
            else existing.requested_model
            if existing is not None
            else None
        )
        state = self._get_or_create_state(
            request_id,
            model_group=resolved_group,
            requested_model=requested_model,
        )
        deployment_id, model_info = self._deployment_info(kwargs, metadata)
        order = _extract_order(kwargs, metadata, model_info, {"order": len(state.attempts) + 1})
        state.attempts.append(_AttemptRecord(deployment_id=deployment_id, order=order))
        return None

    def _record_attempt_outcome(
        self,
        request_id: str,
        *,
        deployment_id: object,
        order: int | None = None,
        status_code: object,
        error_type: object,
        model_group: object = None,
        append_if_missing: bool = True,
        overwrite: bool = True,
    ) -> None:
        state = self._states.get(request_id)
        if state is None:
            safe_group = _safe_label(model_group)
            if not append_if_missing or safe_group is None or not self._is_target_group(safe_group):
                return
            state = self._get_or_create_state(request_id, model_group=safe_group)
        if state.model_group is None:
            safe_group = _safe_label(model_group)
            if safe_group is None or not self._is_target_group(safe_group):
                return
            state.model_group = safe_group
        elif not self._is_target_group(state.model_group):
            return
        safe_deployment = _safe_label(deployment_id)
        safe_status = _coerce_status_code(status_code)
        safe_error = _safe_error_type(error_type)
        target: _AttemptRecord | None = None
        fallback_match: _AttemptRecord | None = None
        for attempt in reversed(state.attempts):
            matches_deployment = safe_deployment is not None and attempt.deployment_id == safe_deployment
            matches_order = (
                safe_deployment is None
                and order is not None
                and attempt.order == order
                and attempt.deployment_id is None
            )
            if not matches_deployment and not matches_order:
                continue
            if fallback_match is None:
                fallback_match = attempt
            if attempt.status_code is None and attempt.error_type is None:
                target = attempt
                break
        if target is None:
            target = fallback_match
        if target is None:
            if not append_if_missing:
                return
            target = _AttemptRecord(
                deployment_id=safe_deployment,
                order=order if order is not None else len(state.attempts) + 1,
            )
            state.attempts.append(target)
        if safe_status is not None and (overwrite or target.status_code is None):
            target.status_code = safe_status
        if safe_error is not None and (overwrite or target.error_type is None):
            target.error_type = safe_error
        state.updated_at = self._now()

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: CallTypes | None,
        fallback_depth: int | None = None,
    ) -> None:
        if not _is_chat_call_type(call_type):
            return
        request_id = _extract_request_id(request_data)
        if request_id is None or request_id not in self._states:
            return
        metadata = _extract_metadata(request_data)
        resolved_group = _safe_label(metadata.get("deployment_model_name"))
        state = self._states.get(request_id)
        if state is None:
            return
        if resolved_group is not None and state.model_group is not None and state.model_group != resolved_group:
            return
        deployment_id, model_info = self._deployment_info(request_data, metadata)
        order = _extract_order(request_data, metadata, model_info)
        status_code, error_type = _exception_outcome(exception)
        self._record_attempt_outcome(
            request_id,
            deployment_id=deployment_id,
            order=order,
            status_code=status_code,
            error_type=error_type,
            model_group=resolved_group or state.model_group,
        )

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        payload = _as_mapping(kwargs.get("standard_logging_object"))
        if payload is None:
            return
        request_id = payload.get("litellm_call_id") or _extract_request_id(kwargs)
        if not isinstance(request_id, str) or request_id not in self._states:
            return
        error_info = _as_mapping(payload.get("error_information"))
        if error_info is None:
            error_info = {}
        self._record_attempt_outcome(
            request_id,
            deployment_id=payload.get("model_id"),
            status_code=error_info.get("error_code"),
            error_type=error_info.get("error_class"),
            model_group=payload.get("model_group"),
            append_if_missing=False,
            overwrite=False,
        )

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        request_id = _extract_request_id(kwargs)
        if request_id is not None:
            self._states.pop(request_id, None)

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: object,
        response: object,
    ) -> object | None:
        request_id = _extract_request_id(data)
        if request_id is not None:
            self._states.pop(request_id, None)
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
        request_id = _extract_request_id(request_data)
        if request_id is None:
            return None
        state = self._states.pop(request_id, None)
        self._prune(self._now(), keep=request_id)
        if state is None or not state.attempts:
            return None
        if state.model_group is None or not self._is_target_group(state.model_group):
            return None
        final_status, final_error_type = _exception_outcome(original_exception)
        if state.attempts:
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
        if final_status is None:
            return None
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
            status_code=final_status,
            detail=detail,
        )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterable[object],
        request_data: Mapping[str, object],
    ) -> AsyncGenerator[object, None]:
        request_id = _extract_request_id(request_data)
        state = self._states.get(request_id) if request_id is not None else None
        if request_id is None or state is None:
            async for chunk in response:
                yield chunk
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
            if saw_output:
                state.partial_output = True
                state.updated_at = self._now()
            raise
        finally:
            if completed and self._states.get(request_id) is state:
                self._states.pop(request_id, None)
            elif saw_output and self._states.get(request_id) is state:
                state.partial_output = True


proxy_handler_instance = RouteExhaustionAlertCallback()
