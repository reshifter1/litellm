import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.exceptions import MidStreamFallbackError
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.router import Router
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
from litellm.utils import ModelResponseListIterator


def _router(**kwargs) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "base",
                "litellm_params": {"model": "gpt-4", "api_key": "k1"},
            },
            {
                "model_name": "smart",
                "litellm_params": {"model": "gpt-4", "api_key": "k2"},
            },
            {
                "model_name": "legacy-old",
                "litellm_params": {"model": "gpt-4", "api_key": "k3"},
            },
        ],
        model_group_alias={
            "base-alias": "base",
            "smart-alias": "smart",
            "legacy-alias": "legacy-old",
        },
        **kwargs,
    )


def _make_chunk(content=None, role=None, tool_calls=None, finish_reason=None):
    return ModelResponseStream(
        id="chatcmpl-scope",
        object="chat.completion.chunk",
        created=1,
        model="gpt-4",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content=content, role=role, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
    )


def _make_logging_obj(request_id="scope-req"):
    return Logging(
        model="gpt-4",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id=request_id,
        function_id="fn",
    )


def _make_stream_wrapper(chunks, request_id="scope-req"):
    return CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(chunks),
        model="gpt-4",
        logging_obj=_make_logging_obj(request_id),
        custom_llm_provider="openai",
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


class _StreamWithError:
    def __init__(self, model, chunks, error):
        self.model = model
        self.custom_llm_provider = "openai"
        self.logging_obj = _make_logging_obj()
        self.chunks = []
        self._chunks = list(chunks)
        self._index = 0
        self._error = error

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index < len(self._chunks):
            item = self._chunks[self._index]
            self._index += 1
            return item
        raise self._error


class _SyncStreamWithError:
    def __init__(self, model, chunks, error):
        self.model = model
        self.custom_llm_provider = "openai"
        self.logging_obj = _make_logging_obj()
        self.chunks = []
        self._chunks = list(chunks)
        self._index = 0
        self._error = error

    def __iter__(self):
        return self

    def __next__(self):
        if self._index < len(self._chunks):
            item = self._chunks[self._index]
            self._index += 1
            return item
        raise self._error


def test_strict_stream_contract_gate_uses_original_model_and_alias():
    router = _router()
    assert router._should_enforce_strict_stream_contract("base") is True
    assert router._should_enforce_strict_stream_contract("smart") is True
    assert router._should_enforce_strict_stream_contract("base-alias") is True
    assert router._should_enforce_strict_stream_contract("smart-alias") is True
    assert router._should_enforce_strict_stream_contract("legacy-old") is False
    assert router._should_enforce_strict_stream_contract("legacy-alias") is False
    assert router._should_enforce_strict_stream_contract("other") is False

    other_alias_router = Router(
        model_list=[
            {
                "model_name": "legacy-old",
                "litellm_params": {"model": "gpt-4", "api_key": "k1"},
            }
        ],
        model_group_alias={"base": "legacy-old"},
    )
    assert other_alias_router._should_enforce_strict_stream_contract("base") is True


@pytest.mark.asyncio
async def test_router_entry_overwrites_client_metadata_and_internal_flag():
    router = _router()
    captured = {}

    async def fake_fallbacks(**kwargs):
        captured["flag"] = kwargs.get(Router._STRICT_STREAM_FLAG)
        return MagicMock()

    with patch.object(
        router, "async_function_with_fallbacks", side_effect=fake_fallbacks
    ):
        await router.acompletion(
            model="legacy-old",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"model_group": "base", "model_group_alias": "base"},
            **{Router._STRICT_STREAM_FLAG: True},
        )
        assert captured["flag"] is False

        await router.acompletion(
            model="base-alias",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"model_group": "legacy-old"},
            **{Router._STRICT_STREAM_FLAG: False},
        )
        assert captured["flag"] is True


@pytest.mark.asyncio
async def test_router_full_streaming_flow_scopes_alias_and_legacy():
    router = Router(
        model_list=[
            {
                "model_name": "base",
                "litellm_params": {
                    "model": "gpt-4",
                    "api_key": "k1",
                    "order": 1,
                    "num_retries": 0,
                },
                "model_info": {"id": "dep-base-order1"},
            },
            {
                "model_name": "legacy-old",
                "litellm_params": {
                    "model": "gpt-4",
                    "api_key": "k2",
                    "order": 1,
                    "num_retries": 0,
                },
                "model_info": {"id": "dep-legacy-order1"},
            },
        ],
        model_group_alias={"base-alias": "base"},
        num_retries=0,
        disable_cooldowns=True,
    )
    provider_kwargs = []

    async def fake_acompletion(**kwargs):
        provider_kwargs.append(kwargs)
        request_id = kwargs.get("litellm_call_id", "scope-req")
        return CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(
                [
                    _make_chunk(content="", role="assistant"),
                    _make_chunk(content="hello"),
                ]
            ),
            model="gpt-4",
            logging_obj=_make_logging_obj(request_id),
            custom_llm_provider="openai",
        )

    with patch("litellm.acompletion", side_effect=fake_acompletion):
        legacy_response = await router.acompletion(
            model="legacy-old",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            litellm_call_id="legacy-full",
            metadata={"model_group": "base", "litellm_call_id": "legacy-full"},
            **{Router._STRICT_STREAM_FLAG: True},
        )
        legacy_chunks = [chunk async for chunk in legacy_response]
        assert legacy_chunks[-1].choices[0].finish_reason == "stop"

        strict_response = await router.acompletion(
            model="base-alias",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            litellm_call_id="strict-full",
            metadata={"model_group": "legacy-old", "litellm_call_id": "strict-full"},
            **{Router._STRICT_STREAM_FLAG: False},
        )
        collected = []
        with pytest.raises(MidStreamFallbackError):
            async for chunk in strict_response:
                collected.append(chunk)
        assert collected[-1].choices[0].delta.content == "hello"

    assert len(provider_kwargs) == 2
    for kwargs in provider_kwargs:
        assert Router._STRICT_STREAM_FLAG not in kwargs


@pytest.mark.asyncio
async def test_parallel_strict_and_legacy_stream_errors_are_isolated():
    router = _router()
    strict_error = MidStreamFallbackError(
        message="strict stream failed",
        model="base",
        llm_provider="openai",
        generated_content="BASE_PARTIAL",
        is_pre_first_chunk=False,
    )
    legacy_error = MidStreamFallbackError(
        message="legacy stream failed",
        model="legacy-old",
        llm_provider="openai",
        generated_content="LEGACY_PARTIAL",
        is_pre_first_chunk=False,
    )
    fallback_calls = []

    async def fake_fallback(**kwargs):
        fallback_calls.append(kwargs["kwargs"])
        chunk = _make_chunk(content="LEGACY_FALLBACK", role="assistant")
        return _AsyncList([chunk])

    with patch.object(
        router,
        "async_function_with_fallbacks_common_utils",
        side_effect=fake_fallback,
    ):
        strict_wrapped = await router._acompletion_streaming_iterator(
            model_response=_StreamWithError(
                "base",
                [_make_chunk(content="BASE_PARTIAL", role="assistant")],
                strict_error,
            ),
            messages=[{"role": "user", "content": "strict"}],
            initial_kwargs={"model": "base", "stream": True},
        )
        legacy_wrapped = await router._acompletion_streaming_iterator(
            model_response=_StreamWithError(
                "legacy-old",
                [_make_chunk(content="LEGACY_PARTIAL", role="assistant")],
                legacy_error,
            ),
            messages=[{"role": "user", "content": "legacy"}],
            initial_kwargs={"model": "legacy-old", "stream": True},
        )

        async def consume_strict():
            return [chunk async for chunk in strict_wrapped]

        async def consume_legacy():
            return [chunk async for chunk in legacy_wrapped]

        results = await asyncio.gather(
            consume_strict(), consume_legacy(), return_exceptions=True
        )

    assert isinstance(results[0], MidStreamFallbackError)
    assert isinstance(results[1], list)
    assert [chunk.choices[0].delta.content for chunk in results[1]] == [
        "LEGACY_PARTIAL",
        "LEGACY_FALLBACK",
    ]
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["model"] == "legacy-old"
    messages = fallback_calls[0]["messages"]
    assert len(messages) == 3
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "LEGACY_PARTIAL"
    assert messages[2]["prefix"] is True


@pytest.mark.asyncio
async def test_parallel_tool_stream_errors_are_isolated():
    router = _router()
    tool_chunk = _make_chunk(
        tool_calls=[
            {
                "id": "call_first",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
        ]
    )
    strict_error = MidStreamFallbackError(
        message="strict tool failed",
        model="base",
        llm_provider="openai",
        generated_content="",
        is_pre_first_chunk=False,
        has_meaningful_chunk=False,
    )
    legacy_error = MidStreamFallbackError(
        message="legacy tool failed",
        model="legacy-old",
        llm_provider="openai",
        generated_content="",
        is_pre_first_chunk=False,
    )
    fallback_calls = []

    async def fake_fallback(**kwargs):
        fallback_calls.append(kwargs["kwargs"])
        return _AsyncList([_make_chunk(content="TOOL_FALLBACK")])

    with patch.object(
        router,
        "async_function_with_fallbacks_common_utils",
        side_effect=fake_fallback,
    ):
        strict_wrapped = await router._acompletion_streaming_iterator(
            model_response=_StreamWithError("base", [tool_chunk], strict_error),
            messages=[{"role": "user", "content": "strict"}],
            initial_kwargs={"model": "base", "stream": True},
        )
        legacy_wrapped = await router._acompletion_streaming_iterator(
            model_response=_StreamWithError("legacy-old", [tool_chunk], legacy_error),
            messages=[{"role": "user", "content": "legacy"}],
            initial_kwargs={"model": "legacy-old", "stream": True},
        )

        async def consume(wrapped):
            return [chunk async for chunk in wrapped]

        results = await asyncio.gather(
            consume(strict_wrapped), consume(legacy_wrapped), return_exceptions=True
        )

    assert isinstance(results[0], MidStreamFallbackError)
    assert isinstance(results[1], list)
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["model"] == "legacy-old"
    assert fallback_calls[0]["messages"] == [{"role": "user", "content": "legacy"}]
    assert results[1][-1].choices[0].delta.content == "TOOL_FALLBACK"


@pytest.mark.asyncio
async def test_metadata_with_target_group_does_not_enable_strict_mode_for_legacy():
    router = _router()
    error = MidStreamFallbackError(
        message="legacy failed",
        model="legacy-old",
        llm_provider="openai",
        generated_content="LEGACY_PARTIAL",
        is_pre_first_chunk=False,
    )
    fallback_calls = []

    async def fake_fallback(**kwargs):
        fallback_calls.append(kwargs["kwargs"])
        return _AsyncList([_make_chunk(content="LEGACY_CONTINUED")])

    with patch.object(
        router,
        "async_function_with_fallbacks_common_utils",
        side_effect=fake_fallback,
    ):
        wrapped = await router._acompletion_streaming_iterator(
            model_response=_StreamWithError(
                "legacy-old",
                [_make_chunk(content="LEGACY_PARTIAL", role="assistant")],
                error,
            ),
            messages=[{"role": "user", "content": "legacy"}],
            initial_kwargs={
                "model": "legacy-old",
                "stream": True,
                "metadata": {
                    "model_group": "base",
                    "model_group_alias": "base",
                },
                Router._STRICT_STREAM_FLAG: False,
            },
        )
        collected = [chunk async for chunk in wrapped]

    assert len(fallback_calls) == 1
    assert collected[-1].choices[0].delta.content == "LEGACY_CONTINUED"


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_abrupt_eof_scope_strict_vs_legacy(sync_mode: bool):
    router = _router()
    chunks = [
        _make_chunk(content="", role="assistant"),
        _make_chunk(content="partial answer"),
    ]

    if sync_mode:
        strict_stream = _make_stream_wrapper(chunks)
        strict_wrapped = router._completion_streaming_iterator(
            model_response=strict_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "base", "stream": True},
        )
        legacy_stream = _make_stream_wrapper(chunks)
        legacy_wrapped = router._completion_streaming_iterator(
            model_response=legacy_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "legacy-old", "stream": True},
        )
        with patch.object(router, "function_with_fallbacks") as strict_fallback_mock:
            collected_strict = []
            with pytest.raises(MidStreamFallbackError):
                for chunk in strict_wrapped:
                    collected_strict.append(chunk)
            strict_fallback_mock.assert_not_called()
        collected_legacy = list(legacy_wrapped)
    else:
        strict_stream = _make_stream_wrapper(chunks)
        strict_wrapped = await router._acompletion_streaming_iterator(
            model_response=strict_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "base", "stream": True},
        )
        legacy_stream = _make_stream_wrapper(chunks)
        legacy_wrapped = await router._acompletion_streaming_iterator(
            model_response=legacy_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "legacy-old", "stream": True},
        )
        with patch.object(
            router, "async_function_with_fallbacks_common_utils"
        ) as strict_fallback_mock:
            collected_strict = []
            with pytest.raises(MidStreamFallbackError):
                async for chunk in strict_wrapped:
                    collected_strict.append(chunk)
            strict_fallback_mock.assert_not_called()
        collected_legacy = [chunk async for chunk in legacy_wrapped]

    assert collected_strict[-1].choices[0].delta.content == "partial answer"
    assert collected_strict[-1].choices[0].finish_reason is None
    assert collected_legacy[-1].choices[0].finish_reason == "stop"
    assert (
        "".join(
            choice.delta.content or ""
            for chunk in collected_legacy
            for choice in chunk.choices
        )
        == "partial answer"
    )


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_abrupt_eof_before_output_strict_falls_back_and_legacy_finishes(
    sync_mode: bool,
):
    router = _router()
    chunks = [
        _make_chunk(content="", role="assistant"),
        _make_chunk(content=""),
    ]
    fallback_chunk = _make_chunk(content="fallback", role="assistant")

    if sync_mode:
        strict_stream = _make_stream_wrapper(chunks)
        strict_wrapped = router._completion_streaming_iterator(
            model_response=strict_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "base", "stream": True},
        )
        legacy_stream = _make_stream_wrapper(chunks)
        legacy_wrapped = router._completion_streaming_iterator(
            model_response=legacy_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "legacy-old", "stream": True},
        )
        with patch.object(
            router,
            "function_with_fallbacks",
            return_value=iter([fallback_chunk]),
        ) as fallback_mock:
            collected_strict = list(strict_wrapped)
            assert fallback_mock.called
            assert fallback_mock.call_args.kwargs["messages"] == [
                {"role": "user", "content": "hi"}
            ]
        collected_legacy = list(legacy_wrapped)
    else:
        strict_stream = _make_stream_wrapper(chunks)
        strict_wrapped = await router._acompletion_streaming_iterator(
            model_response=strict_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "base", "stream": True},
        )
        legacy_stream = _make_stream_wrapper(chunks)
        legacy_wrapped = await router._acompletion_streaming_iterator(
            model_response=legacy_stream,
            messages=[{"role": "user", "content": "hi"}],
            initial_kwargs={"model": "legacy-old", "stream": True},
        )
        with patch.object(
            router,
            "async_function_with_fallbacks_common_utils",
            new=AsyncMock(return_value=_AsyncList([fallback_chunk])),
        ) as fallback_mock:
            collected_strict = [chunk async for chunk in strict_wrapped]
            assert fallback_mock.await_count == 1
            assert fallback_mock.await_args.kwargs["kwargs"]["messages"] == [
                {"role": "user", "content": "hi"}
            ]
        collected_legacy = [chunk async for chunk in legacy_wrapped]

    assert collected_strict[-1].choices[0].delta.content == "fallback"
    assert collected_legacy[-1].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_sync_async_strict_error_with_tool_blocks_fallback():
    router = _router()
    tool_chunk = _make_chunk(
        tool_calls=[
            {
                "id": "call_first",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
        ]
    )
    error = MidStreamFallbackError(
        message="tool failed",
        model="base",
        llm_provider="openai",
        generated_content="",
        is_pre_first_chunk=False,
    )
    sync_wrapped = router._completion_streaming_iterator(
        model_response=_SyncStreamWithError("base", [tool_chunk], error),
        messages=[{"role": "user", "content": "hi"}],
        initial_kwargs={"model": "base", "stream": True},
    )
    with patch.object(router, "function_with_fallbacks") as fallback_mock:
        collected = []
        with pytest.raises(MidStreamFallbackError):
            for chunk in sync_wrapped:
                collected.append(chunk)
        fallback_mock.assert_not_called()
    assert collected == [tool_chunk]
