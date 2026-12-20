import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, Iterable, List, Optional

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import CallTypesLiteral


_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_STATUS_IN_TEXT_RE = re.compile(r"(?<!\d)([1-5]\d\d)(?!\d)")


def _safe_label(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or not _SAFE_LABEL_RE.match(candidate):
        return None
    return candidate


def _safe_error_type(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or not _SAFE_TYPE_RE.match(candidate):
        return None
    return candidate


def _coerce_status_code(value: Any) -> Optional[int]:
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


def _extract_status_code(exception: Any) -> Optional[int]:
    for attribute in ("status_code", "code"):
        status = _coerce_status_code(getattr(exception, attribute, None))
        if status is not None:
            return status
    response = getattr(exception, "response", None)
    return _coerce_status_code(getattr(response, "status_code", None))


def _extract_request_id(data: Any) -> Optional[str]:
    if not isinstance(data, dict):
        return None
    candidate = data.get("litellm_call_id")
    if isinstance(candidate, str) and 0 < len(candidate) <= 256:
        return candidate
    metadata = data.get("metadata") or data.get("litellm_metadata")
    if isinstance(metadata, dict):
        candidate = metadata.get("litellm_call_id")
        if isinstance(candidate, str) and 0 < len(candidate) <= 256:
            return candidate
    logging_obj = data.get("litellm_logging_obj")
    candidate = getattr(logging_obj, "litellm_call_id", None)
    if isinstance(candidate, str) and 0 < len(candidate) <= 256:
        return candidate
    return None


def _extract_metadata(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    metadata = kwargs.get("metadata")
    if isinstance(metadata, dict):
        return metadata
    metadata = kwargs.get("litellm_metadata")
    if isinstance(metadata, dict):
        return metadata
    return {}


def _extract_order(*sources: Any) -> Optional[int]:
    for source in sources:
        if not isinstance(source, dict):
            continue
        order = source.get("order")
        if isinstance(order, bool):
            continue
        if isinstance(order, int) and order >= 0:
            return order
        if isinstance(order, str) and order.strip().isdigit():
            return int(order.strip())
    return None


def _chunk_has_output(chunk: Any) -> bool:
    if isinstance(chunk, dict):
        choices = chunk.get("choices")
    else:
        model_dump = getattr(chunk, "model_dump", None)
        if callable(model_dump):
            try:
                payload = model_dump(mode="json", exclude_none=True)
            except TypeError:
                payload = model_dump()
            choices = payload.get("choices") if isinstance(payload, dict) else None
        else:
            choices = getattr(chunk, "choices", None)
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        content = delta.get("content")
        if isinstance(content, str) and content:
            return True
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            return True
        if delta.get("tool_calls"):
            return True
        if delta.get("function_call"):
            return True
    return False


def format_telegram_message(event: Dict[str, Any]) -> str:
    model_group = _safe_label(event.get("model_group")) or "unknown"
    lines = [f"LiteLLM route exhausted: {model_group}"]
    status_code = _coerce_status_code(event.get("status_code"))
    if status_code is not None:
        lines.append(f"final status: {status_code}")
    error_type = _safe_error_type(event.get("error_type"))
    if error_type is not None:
        lines.append(f"final error: {error_type}")
    attempts = event.get("attempts")
    if not isinstance(attempts, list):
        attempts = []
    for index, attempt in enumerate(attempts, 1):
        if not isinstance(attempt, dict):
            continue
        parts = [f"attempt {attempt.get('attempt', index)}:"]
        order = attempt.get("order")
        if isinstance(order, int) and not isinstance(order, bool):
            parts.append(f"order={order}")
        deployment_id = _safe_label(attempt.get("deployment_id"))
        if deployment_id is not None:
            parts.append(f"deployment={deployment_id}")
        attempt_status = _coerce_status_code(attempt.get("status_code"))
        if attempt_status is not None:
            parts.append(f"status={attempt_status}")
        attempt_error = _safe_error_type(attempt.get("error_type"))
        if attempt_error is not None:
            parts.append(f"error={attempt_error}")
        lines.append(" ".join(parts))
    text = "\n".join(lines)
    if len(text) > 3500:
        text = text[:3497] + "..."
    return text


class AlertTransport:
    async def send(self, event: Dict[str, Any]) -> None:
        raise NotImplementedError


class DisabledTransport(AlertTransport):
    async def send(self, event: Dict[str, Any]) -> None:
        return None


class JsonWebhookTransport(AlertTransport):
    def __init__(
        self,
        url: str,
        *,
        sender: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
        timeout_seconds: float = 5.0,
    ):
        self._url = url
        self._sender = sender
        self._timeout_seconds = timeout_seconds

    async def send(self, event: Dict[str, Any]) -> None:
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
        sender: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
        api_base: str = "https://api.telegram.org",
        timeout_seconds: float = 5.0,
    ):
        self._url = f"{api_base.rstrip('/')}/bot{bot_token}/sendMessage"
        self._chat_id = chat_id
        self._sender = sender
        self._timeout_seconds = timeout_seconds

    async def send(self, event: Dict[str, Any]) -> None:
        payload = {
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
    deployment_id: Optional[str]
    order: Optional[int]
    status_code: Optional[int] = None
    error_type: Optional[str] = None


@dataclass
class _RequestState:
    request_id: str
    requested_model: Optional[str] = None
    model_group: Optional[str] = None
    attempts: List[_AttemptRecord] = field(default_factory=list)
    partial_output: bool = False
    updated_at: float = 0.0


class RouteExhaustionAlertCallback(CustomLogger):
    def __init__(
        self,
        *,
        transport: Optional[AlertTransport] = None,
        target_groups: Iterable[str] = ("base", "smart"),
        state_ttl_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__()
        self._transport = transport or DisabledTransport()
        self._target_groups = {str(group).strip() for group in target_groups if str(group).strip()}
        self._state_ttl_seconds = state_ttl_seconds
        self._clock = clock
        self._states: Dict[str, _RequestState] = {}

    def _now(self) -> float:
        return float(self._clock())

    def _prune(self, now: float, keep: Optional[str] = None) -> None:
        expired = [
            request_id
            for request_id, state in self._states.items()
            if request_id != keep and now - state.updated_at > self._state_ttl_seconds
        ]
        for request_id in expired:
            self._states.pop(request_id, None)

    def _is_target_group(self, value: Any) -> bool:
        return isinstance(value, str) and value.strip() in self._target_groups

    def _get_or_create_state(self, request_id: str, requested_model: Optional[str]) -> _RequestState:
        state = self._states.get(request_id)
        if state is None:
            state = _RequestState(
                request_id=request_id,
                requested_model=_safe_label(requested_model),
                updated_at=self._now(),
            )
            self._states[request_id] = state
        state.updated_at = self._now()
        return state

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: CallTypesLiteral,
    ) -> Optional[dict]:
        request_id = _extract_request_id(data)
        if request_id is None:
            return data
        now = self._now()
        self._prune(now, keep=request_id)
        requested_model = data.get("model") if isinstance(data, dict) else None
        state = self._get_or_create_state(request_id, requested_model)
        if self._is_target_group(requested_model):
            state.model_group = _safe_label(requested_model)
        return data

    async def async_pre_call_deployment_hook(
        self, kwargs: Dict[str, Any], call_type: Optional[CallTypesLiteral]
    ) -> Optional[dict]:
        request_id = _extract_request_id(kwargs)
        if request_id is None:
            return None
        metadata = _extract_metadata(kwargs)
        model_info = metadata.get("model_info")
        if not isinstance(model_info, dict):
            model_info = kwargs.get("model_info")
        if not isinstance(model_info, dict):
            model_info = {}
        resolved_group = (
            metadata.get("deployment_model_name")
            or metadata.get("model_group")
            or model_info.get("model_name")
            or kwargs.get("model_group")
        )
        resolved_label = _safe_label(resolved_group)
        existing = self._states.get(request_id)
        if not self._is_target_group(resolved_group) and not (
            existing is not None and existing.model_group is not None and self._is_target_group(existing.model_group)
        ):
            self._states.pop(request_id, None)
            return None
        now = self._now()
        self._prune(now, keep=request_id)
        requested_model = existing.requested_model if existing is not None else None
        state = self._get_or_create_state(request_id, requested_model)
        if resolved_label is not None and self._is_target_group(resolved_group):
            state.model_group = resolved_label
        deployment_id = _safe_label(model_info.get("id"))
        order = _extract_order(kwargs, metadata, model_info, {"order": len(state.attempts) + 1})
        state.attempts.append(_AttemptRecord(deployment_id=deployment_id, order=order))
        return None

    def _record_attempt_outcome(
        self,
        request_id: str,
        *,
        deployment_id: Optional[str],
        order: Optional[int] = None,
        status_code: Optional[int] = None,
        error_type: Optional[str] = None,
        model_group: Optional[str] = None,
        append_if_missing: bool = True,
        overwrite: bool = True,
    ) -> None:
        state = self._states.get(request_id)
        if state is None:
            if not append_if_missing:
                return
            if not self._is_target_group(model_group):
                return
            state = self._get_or_create_state(request_id, model_group)
            state.model_group = _safe_label(model_group)
        if state.model_group is None:
            if not self._is_target_group(model_group):
                return
            state.model_group = _safe_label(model_group)
        elif not self._is_target_group(state.model_group) and not state.attempts:
            return
        safe_deployment = _safe_label(deployment_id)
        safe_status = _coerce_status_code(status_code)
        safe_error = _safe_error_type(error_type)
        target = None
        fallback_match = None
        for attempt in reversed(state.attempts):
            matches_deployment = (
                safe_deployment is not None
                and attempt.deployment_id == safe_deployment
            )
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

    async def async_route_attempt_failed(
        self,
        *,
        request_id: str,
        deployment_id: Optional[str],
        order: Optional[int] = None,
        status_code: Optional[int] = None,
        error_type: Optional[str] = None,
        model_group: Optional[str] = None,
    ) -> None:
        if not isinstance(request_id, str) or not request_id:
            return
        self._record_attempt_outcome(
            request_id,
            deployment_id=deployment_id,
            order=order,
            status_code=status_code,
            error_type=error_type,
            model_group=model_group,
        )

    async def async_log_failure_event(
        self,
        kwargs: Dict[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        if not isinstance(kwargs, dict):
            return
        payload = kwargs.get("standard_logging_object")
        if not isinstance(payload, dict):
            return
        request_id = payload.get("litellm_call_id") or _extract_request_id(kwargs)
        if not isinstance(request_id, str) or not request_id:
            return
        deployment_id = payload.get("model_id")
        error_info = payload.get("error_information")
        if not isinstance(error_info, dict):
            error_info = {}
        self._record_attempt_outcome(
            request_id,
            deployment_id=deployment_id,
            status_code=error_info.get("error_code"),
            error_type=error_info.get("error_class"),
            model_group=payload.get("model_group"),
            append_if_missing=False,
            overwrite=False,
        )

    async def async_log_success_event(
        self,
        kwargs: Dict[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        request_id = _extract_request_id(kwargs)
        if request_id is not None:
            self._states.pop(request_id, None)

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
        request_id = _extract_request_id(data)
        if request_id is not None:
            self._states.pop(request_id, None)
        return None

    def _build_event(
        self,
        state: _RequestState,
        final_status: Optional[int],
        final_error_type: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        model_group = _safe_label(state.model_group)
        if model_group is None:
            return None
        attempts: List[Dict[str, Any]] = []
        for index, attempt in enumerate(state.attempts, 1):
            attempts.append(
                {
                    "attempt": index,
                    "deployment_id": attempt.deployment_id,
                    "order": attempt.order if attempt.order is not None else index,
                    "status_code": attempt.status_code,
                    **({"error_type": attempt.error_type} if attempt.error_type is not None else {}),
                }
            )
        event: Dict[str, Any] = {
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
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: Any,
        traceback_str: Optional[str] = None,
    ) -> Any:
        request_id = _extract_request_id(request_data)
        if request_id is None:
            return None
        state = self._states.pop(request_id, None)
        self._prune(self._now(), keep=request_id)
        if state is None or state.partial_output or not state.attempts:
            return None
        if state.model_group is None or not self._is_target_group(state.model_group):
            return None
        final_status = _extract_status_code(original_exception)
        final_error_type = _safe_error_type(type(original_exception).__name__)
        if state.attempts:
            last_attempt = state.attempts[-1]
            if last_attempt.status_code is None and final_status is not None:
                last_attempt.status_code = final_status
            if last_attempt.error_type is None and final_error_type is not None:
                last_attempt.error_type = final_error_type
        event = self._build_event(state, final_status, final_error_type)
        if event is None:
            return None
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

        return HTTPException(
            status_code=final_status,
            detail={
                "error": "All configured routes failed",
                "model_group": event["model_group"],
                "attempts": event["attempts"],
                **({"error_type": final_error_type} if final_error_type is not None else {}),
            },
        )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: Any,
        response: Any,
        request_data: dict,
    ) -> AsyncGenerator[Any, None]:
        request_id = _extract_request_id(request_data)
        saw_output = False
        completed = False
        try:
            async for chunk in response:
                if request_id is not None and not saw_output and _chunk_has_output(chunk):
                    saw_output = True
                    state = self._states.get(request_id)
                    if state is not None:
                        state.partial_output = True
                        state.updated_at = self._now()
                yield chunk
            completed = True
        except Exception:
            if request_id is not None and saw_output:
                state = self._states.get(request_id)
                if state is not None:
                    state.partial_output = True
            raise
        finally:
            if request_id is not None and completed:
                self._states.pop(request_id, None)
            elif request_id is not None and saw_output:
                state = self._states.get(request_id)
                if state is not None:
                    state.partial_output = True


proxy_handler_instance = RouteExhaustionAlertCallback()
