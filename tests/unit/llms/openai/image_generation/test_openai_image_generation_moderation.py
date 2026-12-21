import json
from typing import Final, get_args

import httpx
import pytest
from openai import OpenAI

import litellm
from litellm.llms.openai.image_generation.gpt_transformation import GPTImageGenerationConfig
from litellm.types.llms.openai import OpenAIImageGenerationOptionalParams


def test_moderation_generation_supported_params_and_mapping() -> None:
    assert "moderation" in get_args(OpenAIImageGenerationOptionalParams)
    config: Final = GPTImageGenerationConfig()
    supported: Final = config.get_supported_openai_params(model="gpt-image-2")
    assert "moderation" in supported

    for moderation in ("auto", "low"):
        mapped: Final = config.map_openai_params(
            non_default_params={"moderation": moderation, "n": 1},
            optional_params={},
            model="gpt-image-2",
            drop_params=False,
        )
        assert mapped == {"moderation": moderation, "n": 1}

    for blank in ("", "   ", None):
        mapped = config.map_openai_params(
            non_default_params={"moderation": blank, "n": 1},
            optional_params={},
            model="gpt-image-2",
            drop_params=False,
        )
        assert mapped == {"n": 1}


@pytest.mark.parametrize(
    ("moderation", "expected_presence"),
    (("low", True), ("auto", True), ("", False), ("   ", False), (None, False)),
)
def test_image_generation_outgoing_json_moderation(moderation: str | None, expected_presence: bool) -> None:
    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        captured.append(request)
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "Z2VuZXJhdGVk"}]})

    client: Final = OpenAI(
        api_key="synthetic-key",
        base_url="https://provider.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    try:
        litellm.image_generation(
            model="openai/gpt-image-2",
            prompt="synthetic prompt",
            moderation=moderation,
            api_key="synthetic-key",
            api_base="https://provider.test/v1",
            client=client,
        )
    finally:
        client.close()

    assert len(captured) == 1
    request: Final = captured[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/images/generations"
    assert request.headers["authorization"] == "Bearer synthetic-key"
    payload: Final = json.loads(request.content)
    assert payload == {
        "model": "gpt-image-2",
        "prompt": "synthetic prompt",
        **({"moderation": moderation} if expected_presence else {}),
    }


def test_image_generation_preserves_provider_error_status_without_logging_prompt() -> None:
    prompt_marker: Final = "PROMPT_SECRET_MARKER"
    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        captured.append(request)
        return httpx.Response(
            400,
            json={"error": {"message": "synthetic provider error", "type": "invalid_request_error"}},
        )

    client: Final = OpenAI(
        api_key="synthetic-key",
        base_url="https://provider.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    try:
        with pytest.raises(litellm.BadRequestError) as exc_info:
            litellm.image_generation(
                model="openai/gpt-image-2",
                prompt=prompt_marker,
                moderation="low",
                api_key="synthetic-key",
                api_base="https://provider.test/v1",
                client=client,
            )
    finally:
        client.close()

    error: Final = exc_info.value
    assert error.status_code == 400
    assert "synthetic provider error" in str(error)
    assert prompt_marker not in str(error)
    assert len(captured) == 1
