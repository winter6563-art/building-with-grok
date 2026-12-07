"""Run records, artifacts, and JSON serialization.

The on-disk transcript uses the key ``round`` for the round number. Python
fields use ``round_index`` so they do not shadow the builtin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QualityVerdict:
    met: bool
    blocking_gaps: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "met": self.met,
            "blocking_gaps": list(self.blocking_gaps),
            "notes": list(self.notes),
        }


@dataclass
class Artifact:
    id: str
    role_id: str
    round_index: int
    kind: str
    title: str
    path: str
    media_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role_id": self.role_id,
            "round": self.round_index,
            "kind": self.kind,
            "title": self.title,
            "path": self.path,
            "media_type": self.media_type,
            "metadata": dict(self.metadata),
        }


@dataclass
class ToolResult:
    name: str
    api: str
    arguments: dict[str, Any]
    ok: bool
    summary: str
    content: str
    citations: list[str] = field(default_factory=list)
    artifact_ids: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    traces: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "api": self.api,
            "arguments": self.arguments,
            "ok": self.ok,
            "summary": self.summary,
            "content": self.content,
            "citations": list(self.citations),
            "artifact_ids": list(self.artifact_ids),
            "usage": dict(self.usage),
            "traces": list(self.traces),
            "error": self.error,
            "warnings": list(self.warnings),
        }


@dataclass
class Turn:
    round_index: int
    role_id: str
    role_title: str
    summary: str
    artifact_id: str | None
    quality: QualityVerdict | None
    tool_calls: list[ToolResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    parsed: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_index,
            "role_id": self.role_id,
            "role_title": self.role_title,
            "summary": self.summary,
            "artifact_id": self.artifact_id,
            "quality": None if self.quality is None else self.quality.to_dict(),
            "tool_calls": [item.to_dict() for item in self.tool_calls],
            "warnings": list(self.warnings),
            "parsed": self.parsed,
            "error": self.error,
        }


@dataclass
class RunRecord:
    source: str
    source_note: str
    team: str
    goal: str
    model: str
    image_model: str
    started_at: str
    finished_at: str
    stop_reason: str
    quality_bar_met: bool
    max_rounds: int
    deliverable_artifact_id: str | None
    rounds: list[list[Turn]]
    artifacts: list[Artifact]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_note": self.source_note,
            "team": self.team,
            "goal": self.goal,
            "model": self.model,
            "image_model": self.image_model,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stop_reason": self.stop_reason,
            "quality_bar_met": self.quality_bar_met,
            "max_rounds": self.max_rounds,
            "deliverable_artifact_id": self.deliverable_artifact_id,
            "rounds": [[turn.to_dict() for turn in round_turns] for round_turns in self.rounds],
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "warnings": list(self.warnings),
        }


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def quality_from_dict(data: Any) -> QualityVerdict | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("quality must be an object or null.")
    met = data.get("met")
    if not isinstance(met, bool):
        raise ValueError("quality.met must be true or false.")
    return QualityVerdict(
        met=met,
        blocking_gaps=_string_list(data.get("blocking_gaps")),
        notes=_string_list(data.get("notes")),
    )


def tool_result_from_dict(data: dict[str, Any]) -> ToolResult:
    usage_raw = data.get("usage") or {}
    usage = {str(key): int(value) for key, value in usage_raw.items()} if isinstance(usage_raw, dict) else {}
    traces_raw = data.get("traces") or []
    traces: list[dict[str, str]] = []
    if isinstance(traces_raw, list):
        for item in traces_raw:
            if isinstance(item, dict):
                traces.append({str(key): str(value) for key, value in item.items()})
    arguments = data.get("arguments")
    return ToolResult(
        name=str(data.get("name", "")),
        api=str(data.get("api", "")),
        arguments=dict(arguments) if isinstance(arguments, dict) else {},
        ok=bool(data.get("ok")),
        summary=str(data.get("summary", "")),
        content=str(data.get("content", "")),
        citations=_string_list(data.get("citations")),
        artifact_ids=_string_list(data.get("artifact_ids")),
        usage=usage,
        traces=traces,
        error=None if data.get("error") is None else str(data.get("error")),
        warnings=_string_list(data.get("warnings")),
    )


def artifact_from_dict(data: dict[str, Any]) -> Artifact:
    metadata = data.get("metadata")
    return Artifact(
        id=str(data["id"]),
        role_id=str(data.get("role_id", "")),
        round_index=int(data["round"]),
        kind=str(data.get("kind", "document")),
        title=str(data.get("title", "")),
        path=str(data.get("path", "")),
        media_type=str(data.get("media_type", "text/markdown")),
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def turn_from_dict(data: dict[str, Any]) -> Turn:
    calls_raw = data.get("tool_calls") or []
    calls = [tool_result_from_dict(item) for item in calls_raw if isinstance(item, dict)]
    artifact_id = data.get("artifact_id")
    return Turn(
        round_index=int(data["round"]),
        role_id=str(data.get("role_id", "")),
        role_title=str(data.get("role_title", "")),
        summary=str(data.get("summary", "")),
        artifact_id=None if artifact_id is None else str(artifact_id),
        quality=quality_from_dict(data.get("quality")),
        tool_calls=calls,
        warnings=_string_list(data.get("warnings")),
        parsed=bool(data.get("parsed", True)),
        error=None if data.get("error") is None else str(data.get("error")),
    )


def run_record_from_dict(data: dict[str, Any]) -> RunRecord:
    if not isinstance(data, dict):
        raise ValueError("Run record must be a JSON object.")
    rounds_raw = data.get("rounds")
    if not isinstance(rounds_raw, list):
        raise ValueError("Run record is missing rounds.")
    rounds: list[list[Turn]] = []
    for round_turns in rounds_raw:
        if not isinstance(round_turns, list):
            raise ValueError("Each round must be a list of turns.")
        rounds.append([turn_from_dict(item) for item in round_turns if isinstance(item, dict)])
    artifacts_raw = data.get("artifacts") or []
    artifacts = [artifact_from_dict(item) for item in artifacts_raw if isinstance(item, dict)]
    deliverable = data.get("deliverable_artifact_id")
    met = data.get("quality_bar_met")
    if not isinstance(met, bool):
        raise ValueError("quality_bar_met must be true or false.")
    return RunRecord(
        source=str(data.get("source", "unknown")),
        source_note=str(data.get("source_note", "")),
        team=str(data.get("team", "")),
        goal=str(data.get("goal", "")),
        model=str(data.get("model", "")),
        image_model=str(data.get("image_model", "")),
        started_at=str(data.get("started_at", "")),
        finished_at=str(data.get("finished_at", "")),
        stop_reason=str(data.get("stop_reason", "")),
        quality_bar_met=met,
        max_rounds=int(data.get("max_rounds", len(rounds))),
        deliverable_artifact_id=None if deliverable is None else str(deliverable),
        rounds=rounds,
        artifacts=artifacts,
        warnings=_string_list(data.get("warnings")),
    )
