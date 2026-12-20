import time
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.proxy.hooks.route_exhaustion_alerts import (
    AlertTransport,
    RouteExhaustionAlertCallback,
)
from litellm.router import Router
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
from litellm.utils import ModelResponseListIterator


class RecordingTransport(AlertTransport):
    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []

    async def send(self, event: Dict[str, Any]) -> None:
        self.events.append(event)


class ProviderError(Exception):
    def __init__(self, message: str, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _make_chunk(
    *,
    content=None,
    role=None,
    tool_calls=None,
    finish_reason=None,
) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-core-integration",
        object="chat.completion.chunk",
        created=1,
        model="base",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content=content, role=role, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
    )


def _chunk_has_no_meaningful_output(chunks) -> bool:
    for chunk in chunks:
        for choice in getattr(chunk, "choices", []):
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            if getattr(delta, "content", None) or getattr(delta, "tool_calls", None):
                return False
    return True


def _make_logging_obj(request_id: str) -> Logging:
    return Logging(
        model="base",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id=request_id,
        function_id="fn",
    )


class _AsyncList:
    def __init__(self, items=()):
        self._items = list(items)
        self._index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._index]
        self._index += 1
        return item


class _ServiceThenErrorStream:
    def __init__(self, request_id: str, error: Exception):
        self.model = "base"
        self.custom_llm_provider = "openai"
        self.logging_obj = _make_logging_obj(request_id)
        self.chunks = []
        self._error = error
        self._sent_service_chunk = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._sent_service_chunk:
            self._sent_service_chunk = True
            return _make_chunk(content="", role="assistant")
        raise self._error


def _deployment(group: str, deployment_id: str, order: int) -> Dict[str, Any]:
    return {
        "model_name": group,
        "litellm_params": {
            "model": "openai/mock-shared",
            "api_base": "http://127.0.0.1:1/v1",
            "api_key": "not-a-real-key",
            "order": order,
            "num_retries": 0,
        },
        "model_info": {"id": deployment_id},
    }


async def _record_pending_attempt(
    callback: RouteExhaustionAlertCallback,
    request_id: str,
    group: str,
    deployment_id: str,
    order: int,
) -> None:
    await callback.async_pre_call_hook(
        None,
        None,
        {"litellm_call_id": request_id, "model": group, "stream": True},
        "acompletion",
    )
    await callback.async_pre_call_deployment_hook(
        {
            "litellm_call_id": request_id,
            "model": "openai/mock-shared",
            "order": order,
            "model_info": {"id": deployment_id},
            "metadata": {
                "deployment_model_name": group,
                "model_group": group,
                "model_info": {"id": deployment_id},
            },
        },
        None,
    )


@pytest.mark.asyncio
async def test_router_http_attempts_record_exact_deployment_and_ignore_misattributed_log():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request_id = "req-http-exact"
    await callback.async_pre_call_hook(
        None,
        None,
        {"litellm_call_id": request_id, "model": "base", "stream": False},
        "acompletion",
    )
    router = Router(
        model_list=[
            _deployment("base", "dep-base-order1", 1),
            _deployment("base", "dep-base-order2", 2),
        ],
        num_retries=0,
        disable_cooldowns=True,
    )

    async def fake_acompletion(**kwargs):
        await callback.async_pre_call_deployment_hook(kwargs, None)
        await callback.async_log_failure_event(
            {
                "litellm_call_id": request_id,
                "standard_logging_object": {
                    "litellm_call_id": request_id,
                    "model_id": "wrong-deployment-id",
                    "model_group": "base",
                    "error_information": {
                        "error_code": "500",
                        "error_class": "MisattributedError",
                    },
                },
            },
            None,
            None,
            None,
        )
        order = kwargs.get("order")
        raise ProviderError(
            "raw provider message",
            status_code=503 if order == 1 else 502,
        )

    litellm.callbacks.append(callback)
    try:
        with patch.object(litellm, "acompletion", side_effect=fake_acompletion):
            with pytest.raises(ProviderError) as excinfo:
                await router.acompletion(
                    model="base",
                    messages=[{"role": "user", "content": "hi"}],
                    litellm_call_id=request_id,
                    metadata={"litellm_call_id": request_id},
                    stream=False,
                )
        await callback.async_route_attempt_failed(
            request_id=request_id,
            deployment_id="dep-base-order1",
            order=1,
            status_code=503,
            error_type="ProviderError",
            model_group="base",
        )
        response = await callback.async_post_call_failure_hook(
            {"litellm_call_id": request_id, "model": "base", "stream": False},
            excinfo.value,
            None,
        )
    finally:
        litellm.callbacks.remove(callback)

    assert response.status_code == 502
    assert len(transport.events) == 1
    event = transport.events[0]
    assert event["status_code"] == 502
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
    assert response.detail["attempts"] == event["attempts"]


@pytest.mark.asyncio
async def test_router_sse_pre_output_failure_records_exact_attempt_and_allows_fallback():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request_id = "req-sse-pre-output"
    deployment = _deployment("base", "dep-base-order1", 1)
    await _record_pending_attempt(callback, request_id, "base", "dep-base-order1", 1)
    router = Router(model_list=[deployment], num_retries=0)
    error = MidStreamFallbackError(
        message="sse error before output",
        model="base",
        llm_provider="openai",
        original_exception=ProviderError("raw stream error", status_code=503),
        generated_content="",
        is_pre_first_chunk=True,
    )
    fallback_chunk = _make_chunk(content="fallback answer")
    fallback_calls = []

    async def fake_fallback(**kwargs):
        fallback_calls.append(kwargs)
        return _AsyncList([fallback_chunk])

    litellm.callbacks.append(callback)
    try:
        with patch.object(
            router,
            "async_function_with_fallbacks_common_utils",
            side_effect=fake_fallback,
        ):
            wrapped = await router._acompletion_streaming_iterator(
                model_response=_ServiceThenErrorStream(request_id, error),
                messages=[{"role": "user", "content": "hi"}],
                initial_kwargs={
                    "model": "base",
                    "stream": True,
                    "litellm_call_id": request_id,
                },
                deployment=deployment,
            )
            collected = [chunk async for chunk in wrapped]
    finally:
        litellm.callbacks.remove(callback)

    assert len(fallback_calls) == 1
    assert fallback_calls[0]["kwargs"]["messages"] == [
        {"role": "user", "content": "hi"}
    ]
    assert len(collected) == 2
    assert collected[1] is fallback_chunk
    state = callback._states[request_id]
    assert [
        (attempt.deployment_id, attempt.order, attempt.status_code, attempt.error_type)
        for attempt in state.attempts
    ] == [("dep-base-order1", 1, 503, "ProviderError")]


@pytest.mark.asyncio
async def test_router_streaming_abrupt_eof_before_output_records_attempt_and_falls_back():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request_id = "req-eof-pre-output"
    deployment = _deployment("base", "dep-base-order1", 1)
    await _record_pending_attempt(callback, request_id, "base", "dep-base-order1", 1)
    router = Router(model_list=[deployment], num_retries=0)
    stream = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            [_make_chunk(content="", role="assistant")]
        ),
        model="base",
        logging_obj=_make_logging_obj(request_id),
        custom_llm_provider="openai",
    )
    fallback_chunk = _make_chunk(content="fallback after eof")
    fallback_calls = []

    async def fake_fallback(**kwargs):
        fallback_calls.append(kwargs)
        return _AsyncList([fallback_chunk])

    litellm.callbacks.append(callback)
    try:
        with patch.object(
            router,
            "async_function_with_fallbacks_common_utils",
            side_effect=fake_fallback,
        ):
            wrapped = await router._acompletion_streaming_iterator(
                model_response=stream,
                messages=[{"role": "user", "content": "hi"}],
                initial_kwargs={
                    "model": "base",
                    "stream": True,
                    "litellm_call_id": request_id,
                },
                deployment=deployment,
            )
            collected = [chunk async for chunk in wrapped]
    finally:
        litellm.callbacks.remove(callback)

    assert len(fallback_calls) == 1
    assert collected[-1] is fallback_chunk
    assert _chunk_has_no_meaningful_output(collected[:-1])
    state = callback._states[request_id]
    assert [
        (attempt.deployment_id, attempt.order, attempt.status_code, attempt.error_type)
        for attempt in state.attempts
    ] == [("dep-base-order1", 1, 503, "MidStreamFallbackError")]


@pytest.mark.asyncio
async def test_router_streaming_abrupt_after_content_errors_without_pre_output_record():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request_id = "req-eof-after-content"
    deployment = _deployment("base", "dep-base-order1", 1)
    await _record_pending_attempt(callback, request_id, "base", "dep-base-order1", 1)
    router = Router(model_list=[deployment], num_retries=0)
    stream = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            [
                _make_chunk(content="", role="assistant"),
                _make_chunk(content="partial answer"),
            ]
        ),
        model="base",
        logging_obj=_make_logging_obj(request_id),
        custom_llm_provider="openai",
    )

    litellm.callbacks.append(callback)
    try:
        with patch.object(
            router,
            "async_function_with_fallbacks_common_utils",
        ) as fallback_mock:
            wrapped = await router._acompletion_streaming_iterator(
                model_response=stream,
                messages=[{"role": "user", "content": "hi"}],
                initial_kwargs={
                    "model": "base",
                    "stream": True,
                    "litellm_call_id": request_id,
                },
                deployment=deployment,
            )
            collected = []
            with pytest.raises(MidStreamFallbackError) as excinfo:
                async for chunk in wrapped:
                    collected.append(chunk)
    finally:
        litellm.callbacks.remove(callback)

    fallback_mock.assert_not_called()
    assert [chunk.choices[0].delta.content for chunk in collected] == [
        "",
        "partial answer",
    ]
    assert excinfo.value.has_meaningful_chunk is True
    state = callback._states[request_id]
    assert state.attempts[0].status_code is None
    assert state.attempts[0].error_type is None


@pytest.mark.asyncio
async def test_router_streaming_tool_chunk_blocks_pre_output_attempt_record():
    transport = RecordingTransport()
    callback = RouteExhaustionAlertCallback(transport=transport)
    request_id = "req-tool-output"
    deployment = _deployment("base", "dep-base-order1", 1)
    await _record_pending_attempt(callback, request_id, "base", "dep-base-order1", 1)
    router = Router(model_list=[deployment], num_retries=0)

    class _ToolThenErrorStream(_ServiceThenErrorStream):
        async def __anext__(self):
            if not self._sent_service_chunk:
                self._sent_service_chunk = True
                return _make_chunk(content="", role="assistant")
            if not getattr(self, "_sent_tool", False):
                self._sent_tool = True
                return _make_chunk(
                    tool_calls=[
                        {
                            "id": "call_first",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ]
                )
            raise self._error

    error = MidStreamFallbackError(
        message="sse error after tool call",
        model="base",
        llm_provider="openai",
        original_exception=ProviderError("raw tool stream error", status_code=502),
        generated_content="",
        is_pre_first_chunk=False,
    )

    litellm.callbacks.append(callback)
    try:
        with patch.object(
            router,
            "async_function_with_fallbacks_common_utils",
        ) as fallback_mock:
            wrapped = await router._acompletion_streaming_iterator(
                model_response=_ToolThenErrorStream(request_id, error),
                messages=[{"role": "user", "content": "hi"}],
                initial_kwargs={
                    "model": "base",
                    "stream": True,
                    "litellm_call_id": request_id,
                },
                deployment=deployment,
            )
            collected = []
            with pytest.raises(MidStreamFallbackError):
                async for chunk in wrapped:
                    collected.append(chunk)
    finally:
        litellm.callbacks.remove(callback)

    fallback_mock.assert_not_called()
    assert len(collected) == 2
    assert collected[1].choices[0].delta.tool_calls is not None
    state = callback._states[request_id]
    assert state.attempts[0].status_code is None
    assert state.attempts[0].error_type is None
