from datetime import datetime
from io import BufferedReader, BytesIO
from pathlib import Path
from typing import Dict, Final

import httpx
import pytest

import litellm
from litellm import image_edit
from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.azure.image_edit.transformation import AzureImageEditConfig
from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig
from litellm.types.router import GenericLiteLLMParams


@pytest.fixture
def image_edit_config() -> OpenAIImageEditConfig:
    return OpenAIImageEditConfig()


@pytest.mark.parametrize("config", [OpenAIImageEditConfig(), AzureImageEditConfig()])
def test_transform_image_edit_response_retains_svg_authoring_usage(config: OpenAIImageEditConfig) -> None:
    svg_usage: Final = {
        "model": "gpt-6.2-sol",
        "input_tokens": 10,
        "output_tokens": 20,
        "reasoning_tokens": 5,
        "total_tokens": 30,
    }
    logging_obj: Final = Logging(
        model="gpt-image-2.6-flare",
        messages=[],
        stream=False,
        call_type="image_edit",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="svg-edit",
        function_id="svg-edit",
    )
    result: Final = config.transform_image_edit_response(
        model="gpt-image-2.6-flare",
        raw_response=httpx.Response(200, json={"created": 1234567890, "data": [], "svg_usage": svg_usage}),
        logging_obj=logging_obj,
    )
    assert result.svg_usage is not None
    assert result.svg_usage.model_dump() == svg_usage


def test_transform_image_edit_request_basic(image_edit_config: OpenAIImageEditConfig):
    """Test basic image edit request transformation with image and prompt"""
    model = "dall-e-2"
    prompt = "Make the background blue"
    image = b"fake_image_data"
    image_edit_optional_request_params = {}
    litellm_params = GenericLiteLLMParams()
    headers = {}

    data, files = image_edit_config.transform_image_edit_request(
        model=model,
        prompt=prompt,
        image=image,
        image_edit_optional_request_params=image_edit_optional_request_params,
        litellm_params=litellm_params,
        headers=headers,
    )

    # Check that data contains model and prompt but not image
    assert data["model"] == model
    assert data["prompt"] == prompt
    assert "image" not in data
    assert "mask" not in data

    # Check that files contains the image
    assert len(files) == 1
    assert files[0][0] == "image[]"  # field name
    assert files[0][1][0] == "image.png"  # filename
    assert files[0][1][1] == image  # image data
    assert "image/png" in files[0][1][2]  # content type


def test_transform_image_edit_request_with_mask(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test transformation with mask parameter"""
    model = "dall-e-2"
    prompt = "Make the background blue"
    image = b"fake_image_data"
    mask = b"fake_mask_data"
    image_edit_optional_request_params = {"mask": mask, "size": "1024x1024"}
    litellm_params = GenericLiteLLMParams()
    headers = {}

    data, files = image_edit_config.transform_image_edit_request(
        model=model,
        prompt=prompt,
        image=image,
        image_edit_optional_request_params=image_edit_optional_request_params,
        litellm_params=litellm_params,
        headers=headers,
    )

    # Check that data contains model, prompt, and size but not image or mask
    assert data["model"] == model
    assert data["prompt"] == prompt
    assert data["size"] == "1024x1024"
    assert "image" not in data
    assert "mask" not in data

    # Check that files contains both image and mask
    assert len(files) == 2

    # Find image and mask in files
    image_file = next(f for f in files if f[0] == "image[]")
    mask_file = next(f for f in files if f[0] == "mask")

    assert image_file[1][0] == "image.png"
    assert image_file[1][1] == image
    assert "image/png" in image_file[1][2]

    assert mask_file[1][0] == "mask.png"
    assert mask_file[1][1] == mask
    assert "image/png" in mask_file[1][2]


def test_transform_image_edit_request_with_buffered_reader(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test transformation with BufferedReader as image input"""
    import os
    import tempfile

    model = "dall-e-2"
    prompt = "Make the background blue"

    # Create a real file to get a proper BufferedReader
    image_data = b"fake_image_data"
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
        temp_file.write(image_data)
        temp_file_path = temp_file.name

    try:
        # Open the file as BufferedReader
        with open(temp_file_path, "rb") as image_buffer:
            image_edit_optional_request_params = {}
            litellm_params = GenericLiteLLMParams()
            headers = {}

            data, files = image_edit_config.transform_image_edit_request(
                model=model,
                prompt=prompt,
                image=image_buffer,
                image_edit_optional_request_params=image_edit_optional_request_params,
                litellm_params=litellm_params,
                headers=headers,
            )

            # Check that data contains model and prompt but not image
            assert data["model"] == model
            assert data["prompt"] == prompt
            assert "image" not in data

            # Check that files contains the image with the original filename
            assert len(files) == 1
            assert files[0][0] == "image[]"
            assert files[0][1][0] == os.path.basename(temp_file_path)
            assert files[0][1][1] == image_buffer  # Should be the buffer object
            # Content type detection defaults to PNG for fake data without image headers
            assert files[0][1][2].startswith("image/")  # Should detect some image type
    finally:
        # Clean up the temp file
        os.unlink(temp_file_path)


def test_transform_image_edit_request_with_optional_params(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test transformation with optional parameters like size, quality, etc."""
    model = "dall-e-2"
    prompt = "Make the background blue"
    image = b"fake_image_data"
    image_edit_optional_request_params = {
        "size": "512x512",
        "response_format": "b64_json",
        "n": 2,
        "user": "test_user",
    }
    litellm_params = GenericLiteLLMParams()
    headers = {}

    data, files = image_edit_config.transform_image_edit_request(
        model=model,
        prompt=prompt,
        image=image,
        image_edit_optional_request_params=image_edit_optional_request_params,
        litellm_params=litellm_params,
        headers=headers,
    )

    # Check that data contains all the optional parameters
    assert data["model"] == model
    assert data["prompt"] == prompt
    assert data["size"] == "512x512"
    assert data["response_format"] == "b64_json"
    assert data["n"] == 2
    assert data["user"] == "test_user"
    assert "image" not in data
    assert "mask" not in data

    # Check that files contains only the image
    assert len(files) == 1
    assert files[0][0] == "image[]"
    assert files[0][1][1] == image


def test_transform_image_edit_request_with_multiple_images(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test transformation with multiple images and no mask"""
    model = "dall-e-2"
    prompt = "Make the background blue"
    image1 = b"fake_image_data_1"
    image2 = b"fake_image_data_2"
    image3 = b"fake_image_data_3"
    images = [image1, image2, image3]
    image_edit_optional_request_params = {"size": "1024x1024", "n": 1}
    litellm_params = GenericLiteLLMParams()
    headers = {}

    data, files = image_edit_config.transform_image_edit_request(
        model=model,
        prompt=prompt,
        image=images,
        image_edit_optional_request_params=image_edit_optional_request_params,
        litellm_params=litellm_params,
        headers=headers,
    )

    # Check that data contains model, prompt, and optional params but not image or mask
    assert data["model"] == model
    assert data["prompt"] == prompt
    assert data["size"] == "1024x1024"
    assert data["n"] == 1
    assert "image" not in data
    assert "mask" not in data

    # Check that files contains all three images and no mask
    assert len(files) == 3

    # All files should be image entries with image[] key
    image_files = [f for f in files if f[0] == "image[]"]
    assert len(image_files) == 3

    # Check that all image data is present
    image_data_in_files = [f[1][1] for f in image_files]
    assert image1 in image_data_in_files
    assert image2 in image_data_in_files
    assert image3 in image_data_in_files

    # Check that all files have proper content type
    for file_entry in image_files:
        assert file_entry[1][0] == "image.png"  # filename
        assert file_entry[1][2].startswith("image/")  # content type


def test_transform_image_edit_request_with_mask_list(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test transformation with mask as list (should take first element)"""
    model = "dall-e-2"
    prompt = "Make the background blue"
    image = b"fake_image_data"
    mask1 = b"fake_mask_data_1"
    mask2 = b"fake_mask_data_2"
    image_edit_optional_request_params = {"mask": [mask1, mask2]}
    litellm_params = GenericLiteLLMParams()
    headers = {}

    data, files = image_edit_config.transform_image_edit_request(
        model=model,
        prompt=prompt,
        image=image,
        image_edit_optional_request_params=image_edit_optional_request_params,
        litellm_params=litellm_params,
        headers=headers,
    )

    # Check that data contains model and prompt but not image or mask
    assert data["model"] == model
    assert data["prompt"] == prompt
    assert "image" not in data
    assert "mask" not in data

    # Check that files contains image and only the first mask
    assert len(files) == 2

    mask_file = next(f for f in files if f[0] == "mask")
    assert mask_file[1][1] == mask1  # Should be the first mask, not the second


def test_transform_image_edit_request_with_input_fidelity(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test that input_fidelity is included in the data dict when provided"""
    model = "gpt-image-1"
    prompt = "Make the background blue"
    image = b"fake_image_data"
    image_edit_optional_request_params = {"input_fidelity": "high"}
    litellm_params = GenericLiteLLMParams()
    headers = {}

    data, files = image_edit_config.transform_image_edit_request(
        model=model,
        prompt=prompt,
        image=image,
        image_edit_optional_request_params=image_edit_optional_request_params,
        litellm_params=litellm_params,
        headers=headers,
    )

    assert data["input_fidelity"] == "high"
    assert data["model"] == model
    assert data["prompt"] == prompt
    assert "image" not in data


def test_get_supported_openai_params_includes_input_fidelity(
    image_edit_config: OpenAIImageEditConfig,
):
    """Test that input_fidelity is in the supported params list"""
    supported = image_edit_config.get_supported_openai_params(model="gpt-image-1")
    assert "input_fidelity" in supported


def test_input_fidelity_passes_through_optional_param_filter():
    """Test that input_fidelity is not dropped by get_requested_image_edit_optional_param"""
    params = {
        "input_fidelity": "low",
        "quality": "high",
        "unknown_param": "should_be_dropped",
    }
    filtered = ImageEditRequestUtils.get_requested_image_edit_optional_param(params)
    assert filtered["input_fidelity"] == "low"
    assert filtered["quality"] == "high"
    assert "unknown_param" not in filtered


def test_transform_image_edit_request_with_markup(
    image_edit_config: OpenAIImageEditConfig,
) -> None:
    """Markup upload must be sent as a multipart file part, not a text form field."""
    import io

    png_bytes: Final = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    markup: Final = io.BytesIO(png_bytes)
    markup.name = "markup.png"
    image: Final = io.BytesIO(png_bytes)
    image.name = "square.png"

    assert "markup" in image_edit_config.get_supported_openai_params(model="gpt-image-2.5-flare")

    data, files = image_edit_config.transform_image_edit_request(
        model="gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[image],
        image_edit_optional_request_params={"markup": markup},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert "markup" not in data
    markup_part: Final = next((f for f in files if f[0] == "markup"), None)
    assert markup_part is not None
    assert markup_part[1] == ("markup.png", markup, "image/png")


@pytest.mark.parametrize(
    ("markup_input", "expected_part"),
    [
        (("overlay.png", b"\x89PNG\r\n\x1a\n"), ("overlay.png", b"\x89PNG\r\n\x1a\n", "image/png")),
        (
            ("overlay.png", b"\x89PNG\r\n\x1a\n", "image/webp"),
            ("overlay.png", b"\x89PNG\r\n\x1a\n", "image/webp"),
        ),
        (
            (None, b"\x89PNG\r\n\x1a\n", None),
            ("markup.png", b"\x89PNG\r\n\x1a\n", "image/png"),
        ),
        (
            ("overlay.png", b"\x89PNG\r\n\x1a\n", "image/png", {"X-Custom": "1"}),
            ("overlay.png", b"\x89PNG\r\n\x1a\n", "image/png", {"X-Custom": "1"}),
        ),
    ],
)
def test_transform_image_edit_request_unpacks_markup_tuples(
    image_edit_config: OpenAIImageEditConfig,
    markup_input: tuple[object, ...],
    expected_part: tuple[object, ...],
) -> None:
    """FileTypes tuples passed as markup are unpacked rather than double-wrapped."""
    data, files = image_edit_config.transform_image_edit_request(
        model="gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[b"\x89PNG\r\n\x1a\n"],
        image_edit_optional_request_params={"markup": markup_input},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert "markup" not in data
    markup_part: Final = next((f for f in files if f[0] == "markup"), None)
    assert markup_part is not None
    assert markup_part[1] == expected_part


def test_transform_image_edit_request_detects_content_type_of_a_two_part_tuple(
    image_edit_config: OpenAIImageEditConfig,
) -> None:
    jpeg_bytes: Final = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00"
    _, files = image_edit_config.transform_image_edit_request(
        model="gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[b"\x89PNG\r\n\x1a\n"],
        image_edit_optional_request_params={"markup": ("overlay.jpg", jpeg_bytes)},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    markup_parts: Final = [part for field_name, part in files if field_name == "markup"]
    assert markup_parts == [("overlay.jpg", jpeg_bytes, "image/jpeg")]


@pytest.mark.parametrize("wrap_in_tuple", [False, True], ids=["open_file", "unnamed_tuple"])
def test_transform_image_edit_request_names_an_open_file_markup_by_its_base_name(
    image_edit_config: OpenAIImageEditConfig, tmp_path: Path, wrap_in_tuple: bool
) -> None:
    overlay_path: Final = tmp_path / "overlay.png"
    overlay_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    with overlay_path.open("rb") as overlay:
        _, files = image_edit_config.transform_image_edit_request(
            model="gpt-image-2.5-flare",
            prompt="Apply the marked changes",
            image=[b"\x89PNG\r\n\x1a\n"],
            image_edit_optional_request_params={"markup": (None, overlay) if wrap_in_tuple else overlay},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        markup_parts: Final = [part for field_name, part in files if field_name == "markup"]
        assert markup_parts == [("overlay.png", overlay, "image/png")]


def test_transform_image_edit_request_unpacks_mask_tuple(
    image_edit_config: OpenAIImageEditConfig,
) -> None:
    """A FileTypes tuple passed as mask is sent as that file, not nested as the part's content."""
    _, files = image_edit_config.transform_image_edit_request(
        model="gpt-image-2.5-flare",
        prompt="Fill the masked area",
        image=[b"\x89PNG\r\n\x1a\n"],
        image_edit_optional_request_params={"mask": ("cutout", b"\x89PNG\r\n\x1a\n")},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    mask_part: Final = next((f for f in files if f[0] == "mask"), None)
    assert mask_part is not None
    assert mask_part[1] == ("cutout", b"\x89PNG\r\n\x1a\n", "image/png")


def test_transform_image_edit_request_sends_first_file_of_a_markup_list(
    image_edit_config: OpenAIImageEditConfig,
) -> None:
    """A markup list sends its first file as the single markup part, the way a mask list does."""
    _, files = image_edit_config.transform_image_edit_request(
        model="gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[b"\x89PNG\r\n\x1a\n"],
        image_edit_optional_request_params={
            "markup": [("overlay.png", b"\x89PNG\r\n\x1a\n"), ("ignored.png", b"\x89PNG\r\n\x1a\n")]
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    markup_parts: Final = [part for field_name, part in files if field_name == "markup"]
    assert markup_parts == [("overlay.png", b"\x89PNG\r\n\x1a\n", "image/png")]


@pytest.mark.parametrize("field_name", ["mask", "markup"])
@pytest.mark.parametrize(
    "reference",
    [
        {"image_url": "https://images.example/overlay.png"},
        [{"image_url": "https://images.example/overlay.png"}],
        "/tmp/overlay.png",
    ],
    ids=["single", "list", "string"],
)
def test_transform_image_edit_request_rejects_a_non_file_upload_as_bad_request(
    image_edit_config: OpenAIImageEditConfig, field_name: str, reference: object
) -> None:
    """A JSON image reference or a string cannot be a multipart file part, so the caller gets a 400 before any send."""
    with pytest.raises(litellm.BadRequestError, match=f"'{field_name}' must be an uploaded image file"):
        image_edit_config.transform_image_edit_request(
            model="gpt-image-2.5-flare",
            prompt="Apply the marked changes",
            image=[b"\x89PNG\r\n\x1a\n"],
            image_edit_optional_request_params={field_name: reference},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )


@pytest.mark.asyncio
async def test_aimage_edit_sends_markup_as_multipart_file_not_repr() -> None:
    """End-to-end SDK aimage_edit sends markup as a real file part, never str(BytesIO)."""
    import base64
    import io
    from queue import SimpleQueue

    import httpx

    import litellm
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    png: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg==",
    )
    reply: Final = {
        "created": 1,
        "data": [{"b64_json": base64.b64encode(png).decode()}],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"image_tokens": 1, "text_tokens": 0},
        },
    }
    sent: Final[SimpleQueue[httpx.Request]] = SimpleQueue()

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        sent.put(request)
        return httpx.Response(200, json=reply)

    img: Final = io.BytesIO(png)
    img.name = "square.png"
    markup: Final = io.BytesIO(png)
    markup.name = "markup.png"

    await litellm.aimage_edit(
        model="openai/gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[img],
        markup=markup,
        api_key="sk-test",
        api_base="https://openai.test/v1",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )

    assert sent.qsize() == 1
    req: Final = sent.get_nowait()
    assert req.headers["content-type"].startswith("multipart/form-data")
    assert b'name="markup"; filename="markup.png"' in req.content
    assert b"BytesIO" not in req.content


@pytest.mark.asyncio
async def test_aimage_edit_sends_markup_tuple_upload() -> None:
    """End-to-end SDK aimage_edit unpacks FileTypes tuple markup uploads for httpx."""
    import base64
    from queue import SimpleQueue

    import httpx

    import litellm
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    png: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg==",
    )
    reply: Final = {
        "created": 1,
        "data": [{"b64_json": base64.b64encode(png).decode()}],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"image_tokens": 1, "text_tokens": 0},
        },
    }
    sent: Final[SimpleQueue[httpx.Request]] = SimpleQueue()

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        sent.put(request)
        return httpx.Response(200, json=reply)

    await litellm.aimage_edit(
        model="openai/gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[("square.png", png, "image/png")],
        markup=("overlay.png", png, "image/png"),
        api_key="sk-test",
        api_base="https://openai.test/v1",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )

    assert sent.qsize() == 1
    req: Final = sent.get_nowait()
    assert req.headers["content-type"].startswith("multipart/form-data")
    assert b'name="markup"; filename="overlay.png"' in req.content
    assert b'name="image[]"; filename="square.png"' in req.content
    assert png in req.content


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap_in_tuple", [False, True], ids=["path", "named_tuple_with_path"])
async def test_aimage_edit_reads_path_uploads_into_multipart_files(tmp_path: Path, wrap_in_tuple: bool) -> None:
    """pathlib.Path image, mask and markup uploads are read from disk and sent under their base names."""
    import base64
    from queue import SimpleQueue

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    png: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg==",
    )
    reply: Final = {
        "created": 1,
        "data": [{"b64_json": base64.b64encode(png).decode()}],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"image_tokens": 1, "text_tokens": 0},
        },
    }
    sent: Final[SimpleQueue[httpx.Request]] = SimpleQueue()

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        sent.put(request)
        return httpx.Response(200, json=reply)

    image_path: Final = tmp_path / "square.png"
    mask_path: Final = tmp_path / "cutout.png"
    markup_path: Final = tmp_path / "overlay.png"
    for path in (image_path, mask_path, markup_path):
        path.write_bytes(png)

    await litellm.aimage_edit(
        model="openai/gpt-image-2.5-flare",
        prompt="Apply the marked changes",
        image=[image_path],
        mask=mask_path,
        markup=("sketch.png", markup_path) if wrap_in_tuple else markup_path,
        api_key="sk-test",
        api_base="https://openai.test/v1",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )

    assert sent.qsize() == 1
    body: Final = sent.get_nowait().content
    expected_markup_name: Final = b"sketch.png" if wrap_in_tuple else b"overlay.png"
    assert b'name="image[]"; filename="square.png"' in body
    assert b'name="mask"; filename="cutout.png"' in body
    assert b'name="markup"; filename="' + expected_markup_name + b'"' in body
    assert body.count(png) == 3
    assert str(tmp_path).encode() not in body


def _multipart_request_parts(
    request: httpx.Request,
) -> tuple[dict[str, str], list[tuple[str, str, str, bytes]]]:
    from email.parser import BytesParser
    from email.policy import HTTP

    envelope: Final = f"content-type: {request.headers['content-type']}\r\n\r\n".encode() + request.content
    message: Final = BytesParser(policy=HTTP).parsebytes(envelope)
    assert message.is_multipart()
    fields: dict[str, str] = {}
    files: list[tuple[str, str, str, bytes]] = []
    for part in message.iter_parts():
        name: Final = part.get_param("name", header="content-disposition")
        payload: Final = part.get_payload(decode=True)
        assert isinstance(name, str)
        assert isinstance(payload, bytes)
        if filename := part.get_filename():
            files.append((name, filename, part.get_content_type(), payload))
        else:
            fields[name] = payload.decode()
    return fields, files


def test_moderation_follows_edit_schema_supported_params_and_mapping() -> None:
    from typing import get_type_hints

    from litellm.types.images.main import ImageEditOptionalRequestParams

    hints: Final = get_type_hints(ImageEditOptionalRequestParams)
    assert "moderation" in hints
    assert "input_fidelity" in hints

    config: Final = OpenAIImageEditConfig()
    supported: Final = config.get_supported_openai_params(model="gpt-image-2")
    assert {
        "background",
        "moderation",
        "input_fidelity",
        "mask",
        "n",
        "quality",
        "response_format",
        "size",
        "user",
    } <= set(supported)

    for moderation in ("auto", "low"):
        requested: Final = {
            "background": "auto",
            "input_fidelity": "high",
            "moderation": moderation,
            "n": 1,
            "quality": "high",
            "response_format": "b64_json",
            "size": "1024x1280",
            "user": "synthetic-user",
        }
        filtered: Final = ImageEditRequestUtils.get_requested_image_edit_optional_param(requested)
        assert filtered == requested
        selected: Final = ImageEditRequestUtils.get_optional_params_image_edit(
            model="gpt-image-2",
            image_edit_provider_config=config,
            image_edit_optional_params=filtered,
            drop_params=False,
        )
        assert selected == requested
        assert config.map_openai_params(filtered, "gpt-image-2", False) == requested


@pytest.mark.parametrize(
    "params",
    (
        {"moderation": ""},
        {"moderation": "   "},
        {"moderation": None},
        {"input_fidelity": None},
        {"input_fidelity": ""},
        {},
    ),
)
def test_blank_moderation_and_missing_input_fidelity_are_not_added(params: Dict[str, object]) -> None:
    config: Final = OpenAIImageEditConfig()
    filtered: Final = ImageEditRequestUtils.get_requested_image_edit_optional_param(params)
    assert filtered == {}
    selected: Final = ImageEditRequestUtils.get_optional_params_image_edit(
        model="gpt-image-2",
        image_edit_provider_config=config,
        image_edit_optional_params=filtered,
        drop_params=False,
    )
    assert selected == {}
    assert config.map_openai_params(filtered, "gpt-image-2", False) == {}


@pytest.mark.parametrize("fidelity", ("high", "low"))
def test_explicit_input_fidelity_is_preserved(fidelity: str) -> None:
    requested: Final = ImageEditRequestUtils.get_requested_image_edit_optional_param(
        {"input_fidelity": fidelity, "moderation": "low"}
    )
    assert requested == {"input_fidelity": fidelity, "moderation": "low"}


def test_transform_image_edit_request_keeps_image_order_mask_and_fields(
    image_edit_config: OpenAIImageEditConfig, tmp_path: Path
) -> None:
    png_header: Final = b"\x89PNG\r\n\x1a\n"
    first: Final = png_header + b"first-reference"
    second: Final = png_header + b"second-reference"
    mask_bytes: Final = png_header + b"mask-reference"
    mask_path: Final = tmp_path / "uploaded-mask.png"
    mask_path.write_bytes(mask_bytes)
    optional: Final = {
        "background": "auto",
        "input_fidelity": "low",
        "mask": [None, b"", "ignored"],
        "moderation": "low",
        "n": 1,
        "quality": "high",
        "response_format": "b64_json",
        "size": "1024x1280",
        "user": "synthetic-user",
    }
    with mask_path.open("rb") as mask_reader:
        optional["mask"] = [None, b"", mask_reader]
        data, files = image_edit_config.transform_image_edit_request(
            model="gpt-image-2",
            prompt="synthetic prompt",
            image=[first, None, second],
            image_edit_optional_request_params=optional,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert mask_reader.tell() == 0
        mask_reader.seek(0)
        assert mask_reader.read() == mask_bytes

    assert data == {
        "background": "auto",
        "input_fidelity": "low",
        "moderation": "low",
        "model": "gpt-image-2",
        "n": 1,
        "prompt": "synthetic prompt",
        "quality": "high",
        "response_format": "b64_json",
        "size": "1024x1280",
        "user": "synthetic-user",
    }
    assert files[:2] == [
        ("image[]", ("image.png", first, "image/png")),
        ("image[]", ("image.png", second, "image/png")),
    ]
    assert [part for part in files if part[0] == "image[]"] == [
        ("image[]", ("image.png", first, "image/png")),
        ("image[]", ("image.png", second, "image/png")),
    ]
    mask_parts: Final = [part for part in files if part[0] == "mask"]
    assert len(mask_parts) == 1
    mask_part: Final = mask_parts[0][1]
    assert mask_part[0] == "uploaded-mask.png"
    assert mask_part[2] == "image/png"
    assert getattr(mask_part[1], "name", None) == str(mask_path)


@pytest.mark.parametrize("mask_value", (None, []))
def test_transform_image_edit_request_omits_absent_mask_and_optional_blanks(
    image_edit_config: OpenAIImageEditConfig, mask_value: object
) -> None:
    data, files = image_edit_config.transform_image_edit_request(
        model="gpt-image-2",
        prompt="synthetic prompt",
        image=b"\x89PNG\r\n\x1a\nonly-image",
        image_edit_optional_request_params={
            "mask": mask_value,
            "moderation": "",
            "input_fidelity": None,
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert data == {"model": "gpt-image-2", "prompt": "synthetic prompt"}
    assert files == [("image[]", ("image.png", b"\x89PNG\r\n\x1a\nonly-image", "image/png"))]


@pytest.mark.asyncio
async def test_image_edit_outgoing_multipart_and_response_contract() -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    png_header: Final = b"\x89PNG\r\n\x1a\n"
    first: Final = png_header + b"first-reference"
    second: Final = png_header + b"second-reference"
    mask: Final = png_header + b"mask-reference"
    captured: list[httpx.Request] = []
    reply: Final = {
        "created": 1,
        "data": [{"b64_json": "ZWRpdGVkLWltYWdl"}],
        "usage": {
            "input_tokens": 3,
            "output_tokens": 4,
            "total_tokens": 7,
            "input_tokens_details": {"image_tokens": 2, "text_tokens": 1},
        },
    }

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        captured.append(request)
        return httpx.Response(200, json=reply)

    result: Final = await litellm.aimage_edit(
        model="openai/gpt-image-2",
        prompt="synthetic prompt",
        image=[first, None, second],
        mask=[None, b"", mask],
        moderation="low",
        input_fidelity="high",
        n=1,
        size="1024x1280",
        quality="high",
        background="auto",
        response_format="b64_json",
        user="synthetic-user",
        api_key="synthetic-key",
        api_base="https://provider.test/v1/",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )

    assert len(captured) == 1
    request: Final = captured[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/images/edits"
    assert request.headers["authorization"] == "Bearer synthetic-key"
    assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
    fields, files = _multipart_request_parts(request)
    assert fields == {
        "background": "auto",
        "input_fidelity": "high",
        "model": "gpt-image-2",
        "moderation": "low",
        "n": "1",
        "prompt": "synthetic prompt",
        "quality": "high",
        "response_format": "b64_json",
        "size": "1024x1280",
        "user": "synthetic-user",
    }
    assert files == [
        ("image[]", "image.png", "image/png", first),
        ("image[]", "image.png", "image/png", second),
        ("mask", "mask.png", "image/png", mask),
    ]
    assert result.data is not None and len(result.data) == 1
    assert result.data[0].b64_json == "ZWRpdGVkLWltYWdl"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens) == (3, 4, 7)


@pytest.mark.asyncio
async def test_image_edit_outgoing_multipart_uses_buffered_reader_file_names(tmp_path: Path) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    png_header: Final = b"\x89PNG\r\n\x1a\n"
    image_bytes: Final = png_header + b"reader-image"
    mask_bytes: Final = png_header + b"reader-mask"
    image_path: Final = tmp_path / "source-image.png"
    mask_path: Final = tmp_path / "source-mask.png"
    image_path.write_bytes(image_bytes)
    mask_path.write_bytes(mask_bytes)
    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        captured.append(request)
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "aW1n"}]})

    with image_path.open("rb") as image_reader, mask_path.open("rb") as mask_reader:
        await litellm.aimage_edit(
            model="openai/gpt-image-2",
            prompt="synthetic prompt",
            image=[image_reader],
            mask=[None, mask_reader],
            api_key="synthetic-key",
            api_base="https://provider.test/v1",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
        )

    assert len(captured) == 1
    fields, files = _multipart_request_parts(captured[0])
    assert fields["model"] == "gpt-image-2"
    assert files == [
        ("image[]", "source-image.png", "image/png", image_bytes),
        ("mask", "source-mask.png", "image/png", mask_bytes),
    ]
    assert str(tmp_path).encode() not in captured[0].content


@pytest.mark.parametrize("blank_moderation", ("", "   ", None))
def test_image_edit_outgoing_omits_blank_moderation_and_missing_input_fidelity(blank_moderation: str | None) -> None:
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        captured.append(request)
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "aW1n"}]})

    litellm.image_edit(
        model="openai/gpt-image-2",
        prompt="synthetic prompt",
        image=b"\x89PNG\r\n\x1a\nonly-image",
        moderation=blank_moderation,
        input_fidelity=None,
        api_key="synthetic-key",
        api_base="https://provider.test/v1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    )

    fields, files = _multipart_request_parts(captured[0])
    assert "moderation" not in fields
    assert "input_fidelity" not in fields
    assert fields["model"] == "gpt-image-2"
    assert fields["prompt"] == "synthetic prompt"
    assert files == [("image[]", "image.png", "image/png", b"\x89PNG\r\n\x1a\nonly-image")]


def test_image_edit_preserves_provider_error_status_and_does_not_log_content(caplog: pytest.LogCaptureFixture) -> None:
    import logging
    from unittest.mock import MagicMock

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    prompt_marker: Final = "PROMPT_SECRET_MARKER"
    image_marker: Final = b"IMAGE_SECRET_MARKER"
    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        request.read()
        captured.append(request)
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "synthetic provider error",
                    "type": "image_generation_user_error",
                    "code": "moderation_blocked",
                }
            },
        )

    with caplog.at_level(logging.ERROR), pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.image_edit(
            model="openai/gpt-image-2",
            prompt=prompt_marker,
            image=b"\x89PNG\r\n\x1a\n" + image_marker,
            api_key="synthetic-key",
            api_base="https://provider.test/v1",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        )

    error: Final = exc_info.value
    assert error.status_code == 400
    assert "synthetic provider error" in str(error)
    assert prompt_marker not in str(error)
    assert image_marker.decode() not in str(error)
    assert prompt_marker not in caplog.text
    assert image_marker.decode() not in caplog.text
    assert len(captured) == 1

    from litellm.llms.openai.common_utils import OpenAIError

    config: Final = OpenAIImageEditConfig()
    with pytest.raises(OpenAIError, match="upstream bad gateway") as response_error:
        config.transform_image_edit_response(
            model="gpt-image-2",
            raw_response=httpx.Response(502, content=b"upstream bad gateway"),
            logging_obj=MagicMock(),
        )
    assert response_error.value.status_code == 502


def test_image_edit_key_and_base_url_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    config: Final = OpenAIImageEditConfig()
    monkeypatch.setattr(litellm, "api_key", "global-key")
    monkeypatch.setattr(litellm, "openai_key", "openai-key")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    assert config.validate_environment({}, "gpt-image-2", api_key="arg-key") == {"Authorization": "Bearer arg-key"}
    assert config.validate_environment({}, "gpt-image-2") == {"Authorization": "Bearer global-key"}
    monkeypatch.setattr(litellm, "api_key", None)
    assert config.validate_environment({}, "gpt-image-2") == {"Authorization": "Bearer openai-key"}
    monkeypatch.setattr(litellm, "openai_key", None)
    assert config.validate_environment({}, "gpt-image-2") == {"Authorization": "Bearer env-key"}

    monkeypatch.setattr(litellm, "api_base", "https://global.example/v1/")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env-base.example/v1/")
    monkeypatch.setenv("OPENAI_API_BASE", "https://env-api-base.example/v1/")
    assert config.get_complete_url("gpt-image-2", "https://arg.example/v1/", {}) == (
        "https://arg.example/v1/images/edits"
    )
    assert config.get_complete_url("gpt-image-2", None, {}) == "https://global.example/v1/images/edits"
    monkeypatch.setattr(litellm, "api_base", None)
    assert config.get_complete_url("gpt-image-2", None, {}) == "https://env-base.example/v1/images/edits"
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert config.get_complete_url("gpt-image-2", None, {}) == "https://env-api-base.example/v1/images/edits"
    monkeypatch.delenv("OPENAI_API_BASE")
    assert config.get_complete_url("gpt-image-2", None, {}) == "https://api.openai.com/v1/images/edits"
