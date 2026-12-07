"""Parse the JSON turn a role is asked to return."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from grok_workbench.constants import MAX_TOOL_CALLS
from grok_workbench.records import QualityVerdict


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class RoleOutput:
    summary: str
    title: str
    body: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    quality: QualityVerdict | None = None
    warnings: list[str] = field(default_factory=list)
    parsed: bool = True


def parse_role_output(raw: str) -> RoleOutput:
    text = raw.strip().lstrip("\ufeff")
    payload, warning = _load_json_object(text)
    if payload is None:
        body = text or raw.strip()
        summary = body.splitlines()[0][:160] if body else "Empty response"
        return RoleOutput(
            summary=summary,
            title="Notes",
            body=body,
            warnings=[warning or "Response was not a JSON object."],
            parsed=False,
        )
    warnings: list[str] = []
    if warning:
        warnings.append(warning)
    body = payload.get("body", "")
    if not isinstance(body, str):
        body = ""
        warnings.append("body was not a string and was ignored.")
    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = body.splitlines()[0][:160] if body else "No summary"
    else:
        summary = summary.strip()
    title = payload.get("title")
    if not isinstance(title, str) or not title.strip():
        title = "Notes"
    else:
        title = title.strip()
    calls, call_warnings = _parse_tool_calls(payload.get("tool_calls"))
    warnings.extend(call_warnings)
    quality, quality_warning = _parse_quality(payload.get("quality", None))
    if quality_warning:
        warnings.append(quality_warning)
    return RoleOutput(
        summary=summary,
        title=title,
        body=body,
        tool_calls=calls,
        quality=quality,
        warnings=warnings,
        parsed=True,
    )


def _load_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    candidate = text
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    try:
        loaded = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            return None, "Response was not valid JSON."
        try:
            loaded = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None, "Response was not valid JSON."
    if not isinstance(loaded, dict):
        return None, "Response JSON was not an object."
    return loaded, None


def _parse_tool_calls(value: Any) -> tuple[list[ToolCall], list[str]]:
    warnings: list[str] = []
    if value is None:
        return [], warnings
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [], ["tool_calls was a string and was not valid JSON."]
    if not isinstance(value, list):
        return [], ["tool_calls was not a list and was ignored."]
    calls: list[ToolCall] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            warnings.append(f"tool call {index} was not an object and was ignored.")
            continue
        name = item.get("name")
        arguments = item.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            warnings.append(f"tool call {index} was missing a name and was ignored.")
            continue
        if not isinstance(arguments, dict):
            warnings.append(f"tool call {name!r} arguments were not an object and the call was ignored.")
            continue
        calls.append(ToolCall(name=name.strip(), arguments=dict(arguments)))
    if len(calls) > MAX_TOOL_CALLS:
        dropped = len(calls) - MAX_TOOL_CALLS
        calls = calls[:MAX_TOOL_CALLS]
        warnings.append(f"Ignored {dropped} tool calls beyond the limit of {MAX_TOOL_CALLS}.")
    return calls, warnings


def _parse_quality(value: Any) -> tuple[QualityVerdict | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, dict):
        return None, "quality was not an object and was ignored."
    met = value.get("met")
    if not isinstance(met, bool):
        return None, "quality.met was not a boolean and the verdict was ignored."
    gaps = value.get("blocking_gaps", [])
    notes = value.get("notes", [])
    if gaps is None:
        gaps = []
    if notes is None:
        notes = []
    if not isinstance(gaps, list) or any(not isinstance(item, str) for item in gaps):
        return None, "quality.blocking_gaps must be a list of strings."
    if not isinstance(notes, list) or any(not isinstance(item, str) for item in notes):
        return None, "quality.notes must be a list of strings."
    return QualityVerdict(met=met, blocking_gaps=list(gaps), notes=list(notes)), None
