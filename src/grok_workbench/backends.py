"""Interfaces between the orchestrator and the xAI SDK.

Tests supply their own objects with these methods. The live implementation
is :class:`grok_workbench.sdk.SdkBackend`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ImageAttachment:
    image_url: str
    detail: str = "high"


@dataclass
class ChatRequest:
    model: str
    system: str
    user: str
    purpose: str
    server_tools: tuple[str, ...] = ()
    tool_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    images: tuple[ImageAttachment, ...] = ()
    temperature: float | None = None
    reasoning_effort: str | None = None
    json_object: bool = False
    max_turns: int | None = None


@dataclass
class ChatResult:
    text: str
    citations: list[str] = field(default_factory=list)
    server_side_tool_usage: dict[str, int] = field(default_factory=dict)
    tool_traces: list[dict[str, str]] = field(default_factory=list)
    response_id: str | None = None
    usage: dict[str, int] | None = None


@dataclass
class ImageRequest:
    prompt: str
    model: str
    aspect_ratio: str | None = None
    resolution: str | None = None
    quality: str | None = None
    source_image_url: str | None = None


@dataclass
class ImageResult:
    data: bytes
    mime_type: str
    url: str | None
    model: str


@dataclass
class CompletionRequest:
    model: str
    system: str
    user: str
    purpose: str
    role_id: str
    round_index: int
    temperature: float | None
    reasoning_effort: str | None


@dataclass
class ModelResponse:
    text: str
    response_id: str | None = None
    usage: dict[str, int] | None = None


class XaiBackend(Protocol):
    def chat(self, request: ChatRequest) -> ChatResult:
        """Run one chat completion, with optional official server-side tools."""

    def generate_image(self, request: ImageRequest) -> ImageResult:
        """Generate or edit one image with the Images API."""


class ModelClient(Protocol):
    def complete(self, request: CompletionRequest) -> ModelResponse:
        """Ask a role for its next structured turn."""


class BackendModelClient:
    """Role turns are ordinary chat completions with JSON output and no tools.

    Tool use is a separate step so the transcript shows which role asked for
    which official API, and so tests can observe the dispatch.
    """

    def __init__(self, backend: XaiBackend) -> None:
        self._backend = backend

    def complete(self, request: CompletionRequest) -> ModelResponse:
        result = self._backend.chat(
            ChatRequest(
                model=request.model,
                system=request.system,
                user=request.user,
                purpose=request.purpose,
                temperature=request.temperature,
                reasoning_effort=request.reasoning_effort,
                json_object=True,
            )
        )
        return ModelResponse(text=result.text, response_id=result.response_id, usage=result.usage)


def role_purpose(role_id: str, round_index: int, phase: str) -> str:
    return f"role:{role_id}:r{round_index}:{phase}"
