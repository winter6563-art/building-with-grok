"""In-memory model and tool backend for tests. No network."""

from __future__ import annotations

import json
from typing import Any

from grok_workbench.backends import ChatRequest, ChatResult, ImageRequest, ImageResult
from grok_workbench.errors import ModelError
from grok_workbench.progress import StreamEvent, notify, stream_label


def role_json(
    *,
    summary: str = "Done.",
    title: str = "Notes",
    body: str = "Body.",
    tool_calls: list[dict[str, Any]] | None = None,
    quality: dict[str, Any] | None = None,
) -> str:
    return json.dumps(
        {
            "summary": summary,
            "title": title,
            "body": body,
            "tool_calls": tool_calls or [],
            "quality": quality,
        }
    )


class MemoryBackend:
    """Records every chat and image request and returns scripted payloads."""

    def __init__(self) -> None:
        self.chats: list[ChatRequest] = []
        self.images: list[ImageRequest] = []
        self.role_scripts: dict[str, list[str]] = {}
        self.by_tool: dict[str, ChatResult] = {}
        self.fail_on_purpose: set[str] = set()
        self.interrupt_on_purpose: set[str] = set()
        self.role_events: list[StreamEvent] = []
        self.image_result = ImageResult(
            data=b"\x89PNG\r\n\x1a\nfake-png",
            mime_type="image/png",
            url="https://example.test/generated.png",
            model="grok-imagine-image-2.0",
        )
        self.fail_image = False

    def chat(self, request: ChatRequest) -> ChatResult:
        self.chats.append(request)
        notify(StreamEvent("start", stream_label(request.purpose, request.server_tools)))
        if request.purpose.startswith("role:"):
            for event in self.role_events:
                notify(event)
        elif request.server_tools:
            notify(StreamEvent("tool", request.server_tools[0]))
        if request.purpose in self.interrupt_on_purpose:
            raise KeyboardInterrupt
        if request.purpose in self.fail_on_purpose:
            raise ModelError("UNAUTHENTICATED: the API rejected the key")
        if request.images and not request.server_tools:
            return self._tool_result("image_understanding")
        if request.server_tools:
            return self._tool_result(request.server_tools[0])
        role_id = request.purpose.split(":")[1]
        queue = self.role_scripts.get(role_id, [])
        if not queue:
            raise RuntimeError(f"no scripted response left for {request.purpose}")
        text = queue.pop(0)
        self.role_scripts[role_id] = queue
        return ChatResult(text=text, response_id="mem")

    def generate_image(self, request: ImageRequest) -> ImageResult:
        notify(StreamEvent("status", "generating image"))
        self.images.append(request)
        if self.fail_image:
            raise RuntimeError("image backend failed")
        notify(StreamEvent("status", "image ready"))
        return self.image_result

    def _tool_result(self, name: str) -> ChatResult:
        if name not in self.by_tool:
            raise RuntimeError(f"no scripted tool result for {name}")
        return self.by_tool[name]

    def role_prompts(self, role_id: str) -> list[str]:
        return [chat.user for chat in self.chats if chat.purpose.startswith(f"role:{role_id}:")]
