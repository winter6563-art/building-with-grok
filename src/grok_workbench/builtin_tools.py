"""Official xAI capabilities behind one tool interface.

Each tool builds a real SDK request. ``SdkBackend`` performs the call.
Tests pass a backend that records the request and returns canned bytes or text.

Server-side tools (web search, X search, code execution) are attached to a
chat completion so Grok invokes them. Image generation uses the Images API
(``client.image.sample``) because the role already wrote the prompt and the
workbench needs the bytes in the workspace. Image understanding is a chat
completion with ``xai_sdk.chat.image`` attached to the user message.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from typing import Any

from grok_workbench.backends import ChatRequest, ChatResult, ImageAttachment, ImageRequest, XaiBackend
from grok_workbench.errors import redact
from grok_workbench.constants import (
    ASPECT_RATIOS,
    IMAGE_DETAILS,
    MAX_DOMAINS,
    MAX_HANDLES,
    MAX_IMAGE_BYTES,
    MAX_PROMPT_CHARS,
    MAX_QUERY_CHARS,
    QUALITIES,
    RESOLUTIONS,
    USAGE_TOKENS,
)
from grok_workbench.records import ToolResult
from grok_workbench.registry import ToolRegistry
from grok_workbench.workspace import Workspace, sniff_mime


def official_registry(
    backend: XaiBackend,
    *,
    chat_model: str,
    image_model: str,
    image_resolution: str | None,
    temperature: float | None,
    reasoning_effort: str | None,
) -> ToolRegistry:
    shared = {
        "backend": backend,
        "model": chat_model,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    return ToolRegistry(
        [
            WebSearchTool(**shared),
            XSearchTool(**shared),
            CodeExecutionTool(**shared),
            ImageGenerationTool(
                backend,
                model=image_model,
                default_resolution=image_resolution,
            ),
            ImageUnderstandingTool(**shared),
        ]
    )


class WebSearchTool:
    name = "web_search"
    api = "xai_sdk.tools.web_search"
    description = (
        "Search the live web with the official xAI web_search tool. "
        "Returns a short sourced brief. Allowed and excluded domains are mutually exclusive, five each."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "allowed_domains": {"type": "array", "items": {"type": "string"}},
            "excluded_domains": {"type": "array", "items": {"type": "string"}},
            "enable_image_understanding": {"type": "boolean"},
            "enable_image_search": {"type": "boolean"},
            "user_location_country": {"type": "string", "description": "ISO 3166-1 alpha-2"},
            "user_location_city": {"type": "string"},
            "user_location_region": {"type": "string"},
            "user_location_timezone": {"type": "string", "description": "IANA time zone"},
        },
        "required": ["query"],
    }

    def __init__(
        self,
        backend: XaiBackend,
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None,
    ) -> None:
        self._backend = backend
        self._model = model
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort

    def spec(self) -> dict[str, Any]:
        return _spec(self)

    def execute(
        self,
        arguments: dict[str, Any],
        *,
        workspace: Workspace,
        role_id: str,
        round_index: int,
    ) -> ToolResult:
        query, error = _query(arguments)
        if error:
            return _fail(self, arguments, error)
        allowed, allowed_error = _string_list(arguments.get("allowed_domains"), "allowed_domains", MAX_DOMAINS)
        if allowed_error:
            return _fail(self, arguments, allowed_error)
        excluded, excluded_error = _string_list(
            arguments.get("excluded_domains"), "excluded_domains", MAX_DOMAINS
        )
        if excluded_error:
            return _fail(self, arguments, excluded_error)
        if allowed and excluded:
            return _fail(self, arguments, "allowed_domains and excluded_domains cannot be set together.")
        location, location_error = _location(arguments)
        if location_error:
            return _fail(self, arguments, location_error)
        options = {
            "allowed_domains": allowed,
            "excluded_domains": excluded,
            "enable_image_understanding": bool(arguments.get("enable_image_understanding", False)),
            "enable_image_search": bool(arguments.get("enable_image_search", False)),
            **location,
        }
        sent = {"query": query, **{key: value for key, value in options.items() if value not in (None, False, [])}}
        result, call_error = _chat(
            self._backend,
            ChatRequest(
                model=self._model,
                system=(
                    "Answer the research question using the web_search tool. "
                    "Return a short brief a teammate can reuse, then the source URLs you actually used. "
                    "If the search does not support a claim, say so. Do not invent sources."
                ),
                user=query,
                purpose=f"tool:web_search:{role_id}:r{round_index}",
                server_tools=("web_search",),
                tool_options={"web_search": options},
                temperature=self._temperature,
                reasoning_effort=self._reasoning_effort,
                max_turns=6,
            ),
        )
        if call_error or result is None:
            return _fail(self, sent, call_error or "Web search returned nothing.")
        return _save_note(
            self,
            workspace,
            role_id=role_id,
            round_index=round_index,
            title=f"Web search: {query[:80]}",
            arguments=sent,
            result=result,
            heading="Web search",
            preface=f"Query: {query}",
            usage_token=USAGE_TOKENS["web_search"],
            summary=f"{len(result.citations)} citation(s) for: {query[:90]}",
        )


class XSearchTool:
    name = "x_search"
    api = "xai_sdk.tools.x_search"
    description = (
        "Search public posts on X with the official xAI x_search tool. "
        "This does not post. Handles omit the @. allowed_x_handles and excluded_x_handles are mutually exclusive."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "allowed_handles": {"type": "array", "items": {"type": "string"}},
            "excluded_handles": {"type": "array", "items": {"type": "string"}},
            "from_date": {"type": "string", "description": "YYYY-MM-DD"},
            "to_date": {"type": "string", "description": "YYYY-MM-DD"},
            "enable_image_understanding": {"type": "boolean"},
            "enable_video_understanding": {"type": "boolean"},
        },
        "required": ["query"],
    }

    def __init__(
        self,
        backend: XaiBackend,
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None,
    ) -> None:
        self._backend = backend
        self._model = model
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort

    def spec(self) -> dict[str, Any]:
        return _spec(self)

    def execute(
        self,
        arguments: dict[str, Any],
        *,
        workspace: Workspace,
        role_id: str,
        round_index: int,
    ) -> ToolResult:
        query, error = _query(arguments)
        if error:
            return _fail(self, arguments, error)
        allowed, allowed_error = _handles(arguments.get("allowed_handles"), "allowed_handles")
        if allowed_error:
            return _fail(self, arguments, allowed_error)
        excluded, excluded_error = _handles(arguments.get("excluded_handles"), "excluded_handles")
        if excluded_error:
            return _fail(self, arguments, excluded_error)
        if allowed and excluded:
            return _fail(self, arguments, "allowed_handles and excluded_handles cannot be set together.")
        from_date, from_error = _day(arguments.get("from_date"), "from_date")
        if from_error:
            return _fail(self, arguments, from_error)
        to_date, to_error = _day(arguments.get("to_date"), "to_date")
        if to_error:
            return _fail(self, arguments, to_error)
        if from_date and to_date and from_date > to_date:
            return _fail(self, arguments, "from_date is after to_date.")
        options: dict[str, Any] = {
            "allowed_handles": allowed,
            "excluded_handles": excluded,
            "from_date": None if from_date is None else from_date.strftime("%Y-%m-%d"),
            "to_date": None if to_date is None else to_date.strftime("%Y-%m-%d"),
            "enable_image_understanding": bool(arguments.get("enable_image_understanding", False)),
            "enable_video_understanding": bool(arguments.get("enable_video_understanding", False)),
        }
        sent = {"query": query, **{key: value for key, value in options.items() if value not in (None, False, [])}}
        result, call_error = _chat(
            self._backend,
            ChatRequest(
                model=self._model,
                system=(
                    "Answer using the x_search tool. Summarize the relevant public posts and include "
                    "the URLs the tool returned. Do not invent posts and do not post anything."
                ),
                user=query,
                purpose=f"tool:x_search:{role_id}:r{round_index}",
                server_tools=("x_search",),
                tool_options={"x_search": options},
                temperature=self._temperature,
                reasoning_effort=self._reasoning_effort,
                max_turns=6,
            ),
        )
        if call_error or result is None:
            return _fail(self, sent, call_error or "X search returned nothing.")
        return _save_note(
            self,
            workspace,
            role_id=role_id,
            round_index=round_index,
            title=f"X search: {query[:80]}",
            arguments=sent,
            result=result,
            heading="X search",
            preface=f"Query: {query}",
            usage_token=USAGE_TOKENS["x_search"],
            summary=f"{len(result.citations)} citation(s) for X search: {query[:80]}",
        )


class CodeExecutionTool:
    name = "code_execution"
    api = "xai_sdk.tools.code_execution"
    description = (
        "Run Python in xAI's server-side code execution sandbox. "
        "The code does not run on this machine. Use it for arithmetic, checks, and small data tasks."
    )
    parameters = {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
    }

    def __init__(
        self,
        backend: XaiBackend,
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None,
    ) -> None:
        self._backend = backend
        self._model = model
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort

    def spec(self) -> dict[str, Any]:
        return _spec(self)

    def execute(
        self,
        arguments: dict[str, Any],
        *,
        workspace: Workspace,
        role_id: str,
        round_index: int,
    ) -> ToolResult:
        task = arguments.get("task")
        if not isinstance(task, str) or not task.strip():
            return _fail(self, arguments, "task must be a non-empty string.")
        task = task.strip()
        if len(task) > MAX_PROMPT_CHARS:
            return _fail(self, arguments, f"task is longer than {MAX_PROMPT_CHARS} characters.")
        sent = {"task": task}
        result, call_error = _chat(
            self._backend,
            ChatRequest(
                model=self._model,
                system=(
                    "Use the code_execution tool to compute the answer. "
                    "Show the final numbers or text plainly. Do not approximate a calculation the tool can do."
                ),
                user=task,
                purpose=f"tool:code_execution:{role_id}:r{round_index}",
                server_tools=("code_execution",),
                temperature=self._temperature,
                reasoning_effort=self._reasoning_effort,
                max_turns=6,
            ),
        )
        if call_error or result is None:
            return _fail(self, sent, call_error or "Code execution returned nothing.")
        return _save_note(
            self,
            workspace,
            role_id=role_id,
            round_index=round_index,
            title="Code execution",
            arguments=sent,
            result=result,
            heading="Code execution",
            preface="Task:\n" + task,
            usage_token=USAGE_TOKENS["code_execution"],
            summary="Server-side code execution finished.",
        )


class ImageGenerationTool:
    name = "image_generation"
    api = "xai_sdk.Client.image.sample"
    description = (
        "Generate or edit an image with the official Images API (grok-imagine). "
        "The file is saved in the shared workspace. Use source_artifact_id or source_image_url to edit. "
        "source_artifact_id may be 'latest'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "aspect_ratio": {"type": "string"},
            "resolution": {"type": "string", "enum": ["1k", "2k"]},
            "quality": {"type": "string", "enum": ["low", "medium"]},
            "source_artifact_id": {"type": "string"},
            "source_image_url": {"type": "string"},
        },
        "required": ["prompt"],
    }

    def __init__(self, backend: XaiBackend, *, model: str, default_resolution: str | None) -> None:
        self._backend = backend
        self._model = model
        self._default_resolution = default_resolution

    def spec(self) -> dict[str, Any]:
        return _spec(self)

    def execute(
        self,
        arguments: dict[str, Any],
        *,
        workspace: Workspace,
        role_id: str,
        round_index: int,
    ) -> ToolResult:
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _fail(self, arguments, "prompt must be a non-empty string.")
        prompt = prompt.strip()
        if len(prompt) > MAX_PROMPT_CHARS:
            return _fail(self, arguments, f"prompt is longer than {MAX_PROMPT_CHARS} characters.")
        aspect = arguments.get("aspect_ratio")
        if aspect is not None:
            if not isinstance(aspect, str) or aspect not in ASPECT_RATIOS:
                return _fail(self, arguments, f"aspect_ratio must be one of: {', '.join(sorted(ASPECT_RATIOS))}.")
        resolution = arguments.get("resolution", self._default_resolution)
        if resolution is not None:
            if not isinstance(resolution, str) or resolution not in RESOLUTIONS:
                return _fail(self, arguments, "resolution must be 1k or 2k.")
        quality = arguments.get("quality")
        if quality is not None:
            if not isinstance(quality, str) or quality not in QUALITIES:
                return _fail(self, arguments, "quality must be low or medium.")
        source_url, source_id, source_error = _image_source(arguments, workspace)
        if source_error:
            return _fail(self, arguments, source_error)
        sent = {
            "prompt": prompt,
            **{key: value for key, value in {
                "aspect_ratio": aspect,
                "resolution": resolution,
                "quality": quality,
                "source_artifact_id": source_id,
                "source_image_url": source_url if source_url and source_url.startswith("https://") else None,
            }.items() if value},
        }
        try:
            generated = self._backend.generate_image(
                ImageRequest(
                    prompt=prompt,
                    model=self._model,
                    aspect_ratio=aspect if isinstance(aspect, str) else None,
                    resolution=resolution if isinstance(resolution, str) else None,
                    quality=quality if isinstance(quality, str) else None,
                    source_image_url=source_url,
                )
            )
        except Exception as exc:
            return _fail(self, sent, f"{type(exc).__name__}: {exc}")
        mime = generated.mime_type or sniff_mime(generated.data)
        artifact = workspace.write_image(
            role_id=role_id,
            round_index=round_index,
            title=prompt[:80],
            data=generated.data,
            mime_type=mime,
            stem_parts=(f"r{round_index}", role_id, self.name),
            metadata={
                "prompt": prompt,
                "model": generated.model,
                "aspect_ratio": aspect or "",
                "resolution": resolution or "",
                "quality": quality or "",
                "source_artifact_id": source_id or "",
                "remote_url": generated.url or "",
                "api": self.api,
            },
        )
        run_path = f"workspace/{artifact.path}"
        content = (
            f"Saved {run_path} ({mime}, {len(generated.data)} bytes).\n"
            f"model: {generated.model}\n"
            f"prompt: {prompt}"
        )
        return ToolResult(
            name=self.name,
            api=self.api,
            arguments=sent,
            ok=True,
            summary=f"Saved {run_path}",
            content=content,
            artifact_ids=[artifact.id],
        )


class ImageUnderstandingTool:
    name = "image_understanding"
    api = "xai_sdk.chat.image"
    description = (
        "Look at an image with Grok. Pass artifact_id from the workspace (or 'latest') "
        "or an https image_url, plus a question. Local files are sent as data URLs. "
        "The Python SDK accepts PNG and JPG up to 10 MiB."
    )
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "artifact_id": {"type": "string"},
            "image_url": {"type": "string"},
            "detail": {"type": "string", "enum": ["auto", "low", "high"]},
        },
        "required": ["question"],
    }

    def __init__(
        self,
        backend: XaiBackend,
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None,
    ) -> None:
        self._backend = backend
        self._model = model
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort

    def spec(self) -> dict[str, Any]:
        return _spec(self)

    def execute(
        self,
        arguments: dict[str, Any],
        *,
        workspace: Workspace,
        role_id: str,
        round_index: int,
    ) -> ToolResult:
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            return _fail(self, arguments, "question must be a non-empty string.")
        question = question.strip()
        if len(question) > MAX_QUERY_CHARS:
            return _fail(self, arguments, f"question is longer than {MAX_QUERY_CHARS} characters.")
        detail = arguments.get("detail", "high")
        if not isinstance(detail, str) or detail not in IMAGE_DETAILS:
            return _fail(self, arguments, "detail must be auto, low, or high.")
        image_url, source_label, error = _understanding_image(arguments, workspace)
        if error or image_url is None:
            return _fail(self, arguments, error or "No image was provided.")
        sent = {"question": question, "detail": detail, "source": source_label}
        result, call_error = _chat(
            self._backend,
            ChatRequest(
                model=self._model,
                system=(
                    "You are looking at an image from a shared workspace. Answer the question. "
                    "Mention visible text, layout problems, and anything that would mislead a reader. "
                    "Do not claim you created the image."
                ),
                user=question,
                purpose=f"tool:image_understanding:{role_id}:r{round_index}",
                images=(ImageAttachment(image_url=image_url, detail=detail),),
                temperature=self._temperature,
                reasoning_effort=self._reasoning_effort,
            ),
        )
        if call_error or result is None:
            return _fail(self, sent, call_error or "Image understanding returned nothing.")
        if not result.text.strip():
            return _fail(self, sent, "Image understanding returned an empty reply.")
        return _save_note(
            self,
            workspace,
            role_id=role_id,
            round_index=round_index,
            title=f"Image check: {question[:80]}",
            arguments=sent,
            result=result,
            heading="Image understanding",
            preface=f"Source: {source_label}\nQuestion: {question}",
            usage_token=None,
            summary=result.text.strip().splitlines()[0][:140],
        )


def _spec(tool: Any) -> dict[str, Any]:
    return {
        "name": tool.name,
        "api": tool.api,
        "description": tool.description,
        "parameters": tool.parameters,
    }


def _fail(tool: Any, arguments: dict[str, Any], message: str) -> ToolResult:
    message = redact(message, None, limit=500)
    safe = {key: value for key, value in arguments.items() if key != "source_image_url" or _public_url(value)}
    return ToolResult(
        name=tool.name,
        api=tool.api,
        arguments=safe,
        ok=False,
        summary=message[:180],
        content="",
        error=message,
    )


def _chat(backend: XaiBackend, request: ChatRequest) -> tuple[ChatResult | None, str | None]:
    try:
        return backend.chat(request), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _save_note(
    tool: Any,
    workspace: Workspace,
    *,
    role_id: str,
    round_index: int,
    title: str,
    arguments: dict[str, Any],
    result: ChatResult,
    heading: str,
    preface: str,
    usage_token: str | None,
    summary: str,
) -> ToolResult:
    citations = list(result.citations)
    body_parts = [f"# {heading}", "", preface, "", result.text.strip() or "(empty reply)"]
    if citations:
        body_parts.extend(["", "## Citations", *[f"- {item}" for item in citations]])
    artifact = workspace.write_note(
        role_id=role_id,
        round_index=round_index,
        title=title,
        body="\n".join(body_parts) + "\n",
        stem_parts=(f"r{round_index}", role_id, tool.name),
        metadata={"api": tool.api, "arguments": arguments},
    )
    warnings: list[str] = []
    if usage_token and not _usage_reported(result.server_side_tool_usage, usage_token):
        warnings.append(
            f"Response did not report SERVER_SIDE_TOOL_{usage_token} in server_side_tool_usage."
        )
    return ToolResult(
        name=tool.name,
        api=tool.api,
        arguments=arguments,
        ok=True,
        summary=summary,
        content=result.text.strip(),
        citations=citations,
        artifact_ids=[artifact.id],
        usage=dict(result.server_side_tool_usage),
        traces=list(result.tool_traces),
        warnings=warnings,
    )


def _usage_reported(usage: dict[str, int], token: str) -> bool:
    expected = token.upper()
    for key, value in usage.items():
        if int(value) <= 0:
            continue
        name = str(key).upper().removeprefix("SERVER_SIDE_TOOL_")
        if name == expected:
            return True
    return False


def _query(arguments: dict[str, Any]) -> tuple[str | None, str | None]:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return None, "query must be a non-empty string."
    query = query.strip()
    if len(query) > MAX_QUERY_CHARS:
        return None, f"query is longer than {MAX_QUERY_CHARS} characters."
    return query, None


def _string_list(value: Any, label: str, limit: int) -> tuple[list[str] | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return None, f"{label} must be a list of strings."
    cleaned = []
    for item in value:
        domain = item.strip().lower()
        if not domain:
            continue
        if "://" in domain or "/" in domain or " " in domain:
            return None, f"{label} entries must be bare domains, without a scheme or path."
        cleaned.append(domain)
    if len(cleaned) > limit:
        return None, f"{label} allows at most {limit} entries."
    return cleaned or None, None


def _location(arguments: dict[str, Any]) -> tuple[dict[str, str | None], str | None]:
    fields = (
        "user_location_country",
        "user_location_city",
        "user_location_region",
        "user_location_timezone",
    )
    found: dict[str, str | None] = {}
    for name in fields:
        if name not in arguments or arguments[name] is None:
            found[name] = None
            continue
        value = arguments[name]
        if not isinstance(value, str) or not value.strip():
            return {}, f"{name} must be a string."
        if len(value.strip()) > 80:
            return {}, f"{name} is too long."
        found[name] = value.strip()
    country = found.get("user_location_country")
    if country is not None and (len(country) != 2 or not country.isalpha()):
        return {}, "user_location_country must be a two-letter code."
    if country is not None:
        found["user_location_country"] = country.upper()
    return found, None


def _handles(value: Any, label: str) -> tuple[list[str] | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return None, f"{label} must be a list of strings."
    cleaned = []
    for item in value:
        handle = item.strip().lstrip("@")
        if not handle:
            continue
        if any(char.isspace() for char in handle) or "/" in handle:
            return None, f"{label} entries must be X handles without spaces."
        cleaned.append(handle)
    if len(cleaned) > MAX_HANDLES:
        return None, f"{label} allows at most {MAX_HANDLES} handles in this workbench."
    return cleaned or None, None


def _day(value: Any, label: str) -> tuple[datetime | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"{label} must be YYYY-MM-DD."
    try:
        parsed = datetime.strptime(value.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None, f"{label} must be YYYY-MM-DD."
    return parsed, None


def _image_source(
    arguments: dict[str, Any], workspace: Workspace
) -> tuple[str | None, str | None, str | None]:
    artifact_id = arguments.get("source_artifact_id")
    image_url = arguments.get("source_image_url")
    if artifact_id not in (None, "") and image_url not in (None, ""):
        return None, None, "Pass source_artifact_id or source_image_url, not both."
    if artifact_id in (None, ""):
        if image_url in (None, ""):
            return None, None, None
        if not isinstance(image_url, str) or not image_url.startswith("https://"):
            return None, None, "source_image_url must be an https URL."
        return image_url, None, None
    if not isinstance(artifact_id, str):
        return None, None, "source_artifact_id must be a string."
    resolved, error = _resolve_image_artifact(artifact_id, workspace)
    if error or resolved is None:
        return None, None, error
    encoded, encode_error = _data_url(workspace, resolved)
    if encode_error or encoded is None:
        return None, None, encode_error
    return encoded, resolved, None


def _understanding_image(
    arguments: dict[str, Any], workspace: Workspace
) -> tuple[str | None, str, str | None]:
    artifact_id = arguments.get("artifact_id")
    image_url = arguments.get("image_url")
    if artifact_id not in (None, "") and image_url not in (None, ""):
        return None, "", "Pass artifact_id or image_url, not both."
    if artifact_id in (None, "") and image_url in (None, ""):
        return None, "", "Pass artifact_id (or 'latest') or an https image_url."
    if image_url not in (None, ""):
        if not isinstance(image_url, str) or not image_url.startswith("https://"):
            return None, "", "image_url must be an https URL."
        return image_url, image_url, None
    if not isinstance(artifact_id, str):
        return None, "", "artifact_id must be a string."
    resolved, error = _resolve_image_artifact(artifact_id, workspace)
    if error or resolved is None:
        return None, "", error
    encoded, encode_error = _data_url(workspace, resolved)
    if encode_error or encoded is None:
        return None, "", encode_error
    return encoded, resolved, None


def _resolve_image_artifact(artifact_id: str, workspace: Workspace) -> tuple[str | None, str | None]:
    if artifact_id == "latest":
        latest = workspace.latest("image")
        if latest is None:
            return None, "No image is in the workspace yet."
        return latest.id, None
    artifact = workspace.get(artifact_id)
    if artifact is None:
        return None, f"Unknown artifact {artifact_id!r}."
    if artifact.kind != "image":
        return None, f"Artifact {artifact_id} is not an image."
    return artifact.id, None


def _data_url(workspace: Workspace, artifact_id: str) -> tuple[str | None, str | None]:
    artifact = workspace.get(artifact_id)
    if artifact is None:
        return None, f"Unknown artifact {artifact_id!r}."
    if artifact.media_type not in {"image/png", "image/jpeg"}:
        return None, (
            f"Artifact {artifact_id} is {artifact.media_type}. "
            "The Python SDK image input used here accepts PNG and JPG."
        )
    data = workspace.read_bytes(artifact_id)
    if len(data) > MAX_IMAGE_BYTES:
        return None, f"Artifact {artifact_id} is larger than 10 MiB."
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{artifact.media_type};base64,{encoded}", None


def _public_url(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("https://")
