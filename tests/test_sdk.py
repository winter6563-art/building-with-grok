from types import SimpleNamespace

import pytest

from grok_workbench.backends import ChatRequest, ImageRequest
from grok_workbench.errors import ModelError, redact
from grok_workbench.sdk import (
    SdkBackend,
    build_server_tools,
    extract_chat_result,
    image_bytes,
    optional_image_url,
)


def test_redact_strips_keys_and_image_payloads() -> None:
    payload = "A" * 80
    cleaned = redact(f"rejected super-secret-key data:image/png;base64,{payload}", "super-secret-key")
    assert "super-secret-key" not in cleaned
    assert payload not in cleaned
    assert "data:image;base64,[redacted]" in cleaned


def test_build_server_tools_uses_official_helpers() -> None:
    tools = build_server_tools(
        ("web_search", "code_execution", "x_search"),
        {
            "web_search": {
                "allowed_domains": ["richmondgrowsseeds.org"],
                "enable_image_understanding": True,
                "user_location_country": "US",
            },
            "x_search": {
                "allowed_handles": ["xai"],
                "from_date": "2026-01-01",
                "enable_video_understanding": True,
            },
        },
    )
    assert tools[0].HasField("web_search")
    assert tools[0].web_search.enable_image_understanding is True
    assert list(tools[0].web_search.allowed_domains) == ["richmondgrowsseeds.org"]
    assert tools[0].web_search.user_location.country == "US"
    assert tools[1].HasField("code_execution")
    assert tools[2].HasField("x_search")
    assert list(tools[2].x_search.allowed_x_handles) == ["xai"]
    assert tools[2].x_search.enable_video_understanding is True
    assert tools[2].x_search.HasField("from_date")
    with pytest.raises(ModelError):
        build_server_tools(("image_generation",), {})


def test_extract_chat_result_reads_citations_usage_and_traces() -> None:
    response = SimpleNamespace(
        content="Brief.",
        citations=["https://www.richmondgrowsseeds.org/"],
        server_side_tool_usage={"SERVER_SIDE_TOOL_WEB_SEARCH": 1},
        tool_calls=[],
        id="resp_123",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14, reasoning_tokens=0),
    )
    result = extract_chat_result(response)
    assert result.text == "Brief."
    assert result.citations == ["https://www.richmondgrowsseeds.org/"]
    assert result.server_side_tool_usage["SERVER_SIDE_TOOL_WEB_SEARCH"] == 1
    assert result.response_id == "resp_123"
    assert result.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
        "reasoning_tokens": 0,
    }


def test_image_bytes_accept_a_property_or_a_method() -> None:
    class WithProperty:
        image = b"\xff\xd8\xffabc"

        @property
        def url(self):
            raise ValueError("not a url response")

    class WithMethod:
        def image(self) -> bytes:
            return b"\x89PNG\r\n\x1a\n"

        url = "https://cdn.example.test/poster.jpg"

    assert image_bytes(WithProperty()) == b"\xff\xd8\xffabc"
    assert optional_image_url(WithProperty()) is None
    assert image_bytes(WithMethod()) == b"\x89PNG\r\n\x1a\n"
    assert optional_image_url(WithMethod()) == "https://cdn.example.test/poster.jpg"


class _ExplodingChat:
    def create(self, **_kwargs):
        raise RuntimeError("authorization failed for super-secret-key")


class _ImageApi:
    def __init__(self) -> None:
        self.kwargs = None
        self.mode = "moderation"

    def sample(self, **kwargs):
        self.kwargs = kwargs
        if self.mode == "moderation":
            return SimpleNamespace(respect_moderation=False)
        return SimpleNamespace(
            respect_moderation=True,
            model="grok-imagine-image-2.0",
            image=b"\xff\xd8\xffjpeg-bytes",
            url="",
        )


class _ExplodingClient:
    def __init__(self) -> None:
        self.chat = _ExplodingChat()
        self.image = _ImageApi()


def test_sdk_errors_redact_the_api_key_and_image_sample_uses_base64() -> None:
    backend = SdkBackend("super-secret-key", timeout_seconds=5)
    client = _ExplodingClient()
    backend._client = client
    request = ChatRequest(model="grok-4.7", system="sys", user="hi", purpose="role:planner:r1:draft", json_object=True)
    with pytest.raises(ModelError, match="redacted") as caught:
        backend.chat(request)
    assert "super-secret-key" not in str(caught.value)
    with pytest.raises(ModelError, match="moderation"):
        backend.generate_image(ImageRequest(prompt="A poster", model="grok-imagine-image-2.0", aspect_ratio="3:4"))
    assert client.image.kwargs["image_format"] == "base64"
    assert client.image.kwargs["aspect_ratio"] == "3:4"
    client.image.mode = "ok"
    result = backend.generate_image(ImageRequest(prompt="A poster", model="grok-imagine-image-2.0"))
    assert result.data.startswith(b"\xff\xd8\xff")
    assert result.mime_type == "image/jpeg"
    assert result.model == "grok-imagine-image-2.0"
