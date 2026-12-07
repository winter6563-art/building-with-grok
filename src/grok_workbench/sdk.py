"""Live calls to the official xAI Python SDK.

Nothing in this module invents a tool result. Chat tools are the server-side
helpers in ``xai_sdk.tools``. Images come from ``Client.image.sample``.
Vision sends the picture through ``xai_sdk.chat.image``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from grok_workbench.backends import ChatRequest, ChatResult, ImageRequest, ImageResult
from grok_workbench.errors import ModelError, redact
from grok_workbench.progress import StreamEvent, notify, stream_label
from grok_workbench.workspace import sniff_mime

logger = logging.getLogger("grok_workbench")

_INCLUDE_FOR_TOOL = {
    "web_search": ("web_search_call_output", "inline_citations"),
    "x_search": ("x_search_call_output", "inline_citations"),
    "code_execution": ("code_execution_call_output",),
}


class SdkBackend:
    """One synchronous ``xai_sdk.Client`` reused for every call in a run."""

    def __init__(self, api_key: str, *, timeout_seconds: float) -> None:
        if not api_key.strip():
            raise ModelError("XAI_API_KEY is empty.")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._client: Any = None

    def client(self) -> Any:
        if self._client is None:
            try:
                from xai_sdk import Client
            except ImportError as exc:
                raise ModelError(
                    "The official xai-sdk package is not installed. "
                    "Install this project with its dependencies and retry."
                ) from exc
            self._client = Client(api_key=self._api_key, timeout=self._timeout)
        return self._client

    def chat(self, request: ChatRequest) -> ChatResult:
        logger.debug(
            "chat purpose=%s model=%s tools=%s images=%s user_chars=%s",
            request.purpose,
            request.model,
            ",".join(request.server_tools),
            len(request.images),
            len(request.user),
        )
        try:
            from xai_sdk.chat import image, system, user

            create_kwargs: dict[str, Any] = {
                "model": request.model,
                "messages": [system(request.system)],
                "store_messages": False,
            }
            if request.server_tools:
                create_kwargs["tools"] = build_server_tools(request.server_tools, request.tool_options)
                create_kwargs["max_turns"] = request.max_turns or 6
                create_kwargs["include"] = _include_options(request.server_tools)
            if request.temperature is not None:
                create_kwargs["temperature"] = request.temperature
            if request.reasoning_effort is not None:
                create_kwargs["reasoning_effort"] = request.reasoning_effort
            if request.json_object:
                create_kwargs["response_format"] = "json_object"
            chat = self.client().chat.create(**create_kwargs)
            parts: list[Any] = [request.user]
            for attachment in request.images:
                parts.append(image(image_url=attachment.image_url, detail=attachment.detail))
            chat.append(user(*parts))
            response = _consume_stream(chat, label=stream_label(request.purpose, request.server_tools))
            return extract_chat_result(response)
        except ModelError:
            raise
        except Exception as exc:
            # Drop the cause. gRPC errors can echo request metadata, including the key.
            raise ModelError(redact(f"{type(exc).__name__}: {exc}", self._api_key)) from None

    def generate_image(self, request: ImageRequest) -> ImageResult:
        logger.debug("image model=%s prompt_chars=%s", request.model, len(request.prompt))
        try:
            kwargs: dict[str, Any] = {
                "prompt": request.prompt,
                "model": request.model,
                "image_format": "base64",
            }
            if request.aspect_ratio:
                kwargs["aspect_ratio"] = request.aspect_ratio
            if request.resolution:
                kwargs["resolution"] = request.resolution
            if request.quality:
                kwargs["quality"] = request.quality
            if request.source_image_url:
                kwargs["image_url"] = request.source_image_url
            notify(StreamEvent("status", "generating image"))
            response = self.client().image.sample(**kwargs)
            if getattr(response, "respect_moderation", True) is False:
                raise ModelError("Image generation was blocked by moderation.")
            data = image_bytes(response)
            model = str(getattr(response, "model", "") or request.model)
            notify(StreamEvent("status", "image ready"))
            return ImageResult(data=data, mime_type=sniff_mime(data), url=optional_image_url(response), model=model)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(redact(f"{type(exc).__name__}: {exc}", self._api_key)) from None


def build_server_tools(names: tuple[str, ...] | list[str], options: dict[str, dict[str, Any]]) -> list[Any]:
    """Construct official server-side tool protos. This does not call the network."""
    try:
        from xai_sdk.tools import code_execution, web_search, x_search
    except ImportError as exc:
        raise ModelError("The official xai-sdk package is not installed.") from exc
    built: list[Any] = []
    for name in names:
        opts = options.get(name) or {}
        if name == "web_search":
            kwargs: dict[str, Any] = {
                "enable_image_understanding": bool(opts.get("enable_image_understanding", False)),
                "enable_image_search": bool(opts.get("enable_image_search", False)),
            }
            if opts.get("allowed_domains"):
                kwargs["allowed_domains"] = list(opts["allowed_domains"])
            if opts.get("excluded_domains"):
                kwargs["excluded_domains"] = list(opts["excluded_domains"])
            for key in (
                "user_location_country",
                "user_location_city",
                "user_location_region",
                "user_location_timezone",
            ):
                if opts.get(key):
                    kwargs[key] = opts[key]
            built.append(web_search(**kwargs))
        elif name == "x_search":
            kwargs = {
                "enable_image_understanding": bool(opts.get("enable_image_understanding", False)),
                "enable_video_understanding": bool(opts.get("enable_video_understanding", False)),
            }
            if opts.get("allowed_handles"):
                kwargs["allowed_x_handles"] = list(opts["allowed_handles"])
            if opts.get("excluded_handles"):
                kwargs["excluded_x_handles"] = list(opts["excluded_handles"])
            if opts.get("from_date"):
                kwargs["from_date"] = _utc_day(str(opts["from_date"]))
            if opts.get("to_date"):
                kwargs["to_date"] = _utc_day(str(opts["to_date"]))
            built.append(x_search(**kwargs))
        elif name == "code_execution":
            built.append(code_execution())
        else:
            raise ModelError(f"No official server-side tool is wired for {name!r}.")
    return built


def extract_chat_result(response: Any) -> ChatResult:
    text = str(getattr(response, "content", "") or "")
    raw_citations = getattr(response, "citations", []) or []
    citations = [str(item) for item in raw_citations]
    raw_usage = getattr(response, "server_side_tool_usage", {}) or {}
    try:
        usage = {str(key): int(value) for key, value in dict(raw_usage).items()}
    except (TypeError, ValueError):
        usage = {}
    response_id = getattr(response, "id", None)
    return ChatResult(
        text=text,
        citations=citations,
        server_side_tool_usage=usage,
        tool_traces=_tool_traces(response),
        response_id=None if response_id is None else str(response_id),
        usage=_token_usage(response),
    )


def image_bytes(response: Any) -> bytes:
    image = response.image
    if callable(image):
        image = image()
    if not isinstance(image, (bytes, bytearray)) or not image:
        raise ModelError("Image API returned no bytes.")
    return bytes(image)


def optional_image_url(response: Any) -> str | None:
    try:
        url = response.url
    except Exception:
        return None
    if isinstance(url, str) and url.startswith("https://"):
        return url
    return None


def _include_options(names: tuple[str, ...] | list[str]) -> list[str]:
    include: list[str] = []
    for name in names:
        for option in _INCLUDE_FOR_TOOL.get(name, ()):
            if option not in include:
                include.append(option)
    # Tool-call chunks are delivered while the stream is open when this is set.
    if "verbose_streaming" not in include:
        include.append("verbose_streaming")
    return include


def _consume_stream(chat: Any, *, label: str) -> Any:
    """Read ``chat.stream()`` and report chunks as they arrive.

    The returned object is the SDK's accumulated response, which is what
    citations and tool usage are read from. ``sample()`` is not used.
    """
    notify(StreamEvent("start", label))
    response = None
    for response, chunk in chat.stream():
        for event in _events_from_chunk(chunk):
            notify(event)
    if response is None:
        raise ModelError("The stream ended without a response.")
    return response


def _events_from_chunk(chunk: Any) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    reasoning = getattr(chunk, "reasoning_content", "") or ""
    if reasoning:
        events.append(StreamEvent("reasoning", reasoning))
    content = getattr(chunk, "content", "") or ""
    if content:
        events.append(StreamEvent("content", content))
    for call in getattr(chunk, "tool_calls", []) or []:
        name = _chunk_tool_name(call)
        if name:
            events.append(StreamEvent("tool", name))
    return events


def _chunk_tool_name(call: Any) -> str:
    function = getattr(call, "function", None)
    if function is not None and getattr(function, "name", ""):
        return str(function.name)
    try:
        from xai_sdk.tools import get_tool_call_type

        return get_tool_call_type(call)
    except Exception:
        return str(getattr(call, "type", "") or "")


def _tool_traces(response: Any) -> list[dict[str, str]]:
    calls = getattr(response, "tool_calls", None) or []
    traces: list[dict[str, str]] = []
    for call in calls:
        entry = {"type": "", "name": "", "arguments": ""}
        try:
            from xai_sdk.tools import get_tool_call_type

            entry["type"] = get_tool_call_type(call)
        except Exception:
            entry["type"] = str(getattr(call, "type", ""))
        function = getattr(call, "function", None)
        if function is not None:
            entry["name"] = str(getattr(function, "name", "") or entry["type"])
            entry["arguments"] = str(getattr(function, "arguments", "") or "")
        else:
            entry["name"] = entry["type"]
        traces.append(entry)
    return traces


def _token_usage(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    found: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        if hasattr(usage, key):
            found[key] = int(getattr(usage, key))
    return found or None


def _utc_day(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
