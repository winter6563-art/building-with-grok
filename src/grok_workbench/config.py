"""Load a team YAML file into an immutable config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from grok_workbench.constants import KNOWN_TOOLS, REASONING_EFFORTS, RESOLUTIONS, ROLE_KINDS
from grok_workbench.errors import ConfigError

_TEAM_KEYS = {
    "name",
    "description",
    "model",
    "image_model",
    "temperature",
    "reasoning_effort",
    "max_rounds",
    "max_tool_batches",
    "request_timeout_seconds",
    "image_resolution",
    "quality_bar",
    "roles",
    "example_goal",
}
_ROLE_KEYS = {"id", "title", "kind", "system", "tools", "final", "summary"}
_BAR_KEYS = {"role", "require_met", "max_blocking_gaps"}


@dataclass(frozen=True)
class QualityBar:
    role: str
    require_met: bool = True
    max_blocking_gaps: int = 0


@dataclass(frozen=True)
class RoleConfig:
    id: str
    title: str
    kind: str
    system: str
    tools: tuple[str, ...]
    final: bool | None
    summary: str


@dataclass(frozen=True)
class TeamConfig:
    name: str
    description: str
    model: str
    image_model: str
    temperature: float | None
    reasoning_effort: str | None
    max_rounds: int
    max_tool_batches: int
    request_timeout_seconds: float
    image_resolution: str | None
    quality_bar: QualityBar | None
    roles: tuple[RoleConfig, ...]
    example_goal: str | None

    def role(self, role_id: str) -> RoleConfig | None:
        for item in self.roles:
            if item.id == role_id:
                return item
        return None


def is_final_role(role: RoleConfig) -> bool:
    if role.final is False:
        return False
    if role.final is True:
        return True
    return role.kind == "synthesizer"


def load_team(path: Path) -> TeamConfig:
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"Team file not found: {file_path}")
    try:
        loaded = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse {file_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"{file_path} must contain a YAML mapping.")
    try:
        return parse_team(loaded)
    except ConfigError as exc:
        raise ConfigError(f"{file_path}: {exc}") from exc


def parse_team(data: dict[str, Any]) -> TeamConfig:
    unknown = sorted(set(data) - _TEAM_KEYS)
    if unknown:
        raise ConfigError(f"Unknown team fields: {', '.join(unknown)}")
    name = _required_text(data, "name")
    roles_raw = data.get("roles")
    if not isinstance(roles_raw, list) or not roles_raw:
        raise ConfigError("roles must be a non-empty list.")
    roles = tuple(_parse_role(item, index) for index, item in enumerate(roles_raw, start=1))
    ids = [role.id for role in roles]
    if len(ids) != len(set(ids)):
        raise ConfigError("Role ids must be unique.")
    quality = _parse_quality_bar(data.get("quality_bar"), ids)
    resolution = data.get("image_resolution", None)
    if resolution is not None:
        resolution = _required_choice(resolution, "image_resolution", RESOLUTIONS)
    temperature = _optional_temperature(data)
    reasoning = _optional_reasoning(data)
    return TeamConfig(
        name=name,
        description=_optional_text(data.get("description")),
        model=_optional_text(data.get("model")) or "grok-4.7",
        image_model=_optional_text(data.get("image_model")) or "grok-imagine-image-2.0",
        temperature=temperature,
        reasoning_effort=reasoning,
        max_rounds=_bounded_int(data.get("max_rounds", 3), "max_rounds", 1, 20),
        max_tool_batches=_bounded_int(data.get("max_tool_batches", 1), "max_tool_batches", 1, 3),
        request_timeout_seconds=_positive_number(
            data.get("request_timeout_seconds", 240), "request_timeout_seconds"
        ),
        image_resolution=resolution,
        quality_bar=quality,
        roles=roles,
        example_goal=_optional_text(data.get("example_goal")) or None,
    )


def _parse_role(item: Any, index: int) -> RoleConfig:
    if not isinstance(item, dict):
        raise ConfigError(f"Role {index} must be a mapping.")
    unknown = sorted(set(item) - _ROLE_KEYS)
    if unknown:
        raise ConfigError(f"Role {index} has unknown fields: {', '.join(unknown)}")
    role_id = _required_text(item, "id")
    if not _valid_id(role_id):
        raise ConfigError(
            f"Role id {role_id!r} must start with a letter and use only lowercase letters, digits, '_' or '-'."
        )
    kind = _required_text(item, "kind") if "kind" in item else "custom"
    if kind not in ROLE_KINDS:
        raise ConfigError(f"Role {role_id} has unknown kind {kind!r}.")
    tools = _parse_tools(item.get("tools", []), role_id)
    final = item.get("final", None)
    if final is not None and not isinstance(final, bool):
        raise ConfigError(f"Role {role_id} final must be true or false.")
    title = _optional_text(item.get("title")) or role_id
    system = _optional_text(item.get("system"))
    if not system:
        raise ConfigError(f"Role {role_id} needs a system prompt.")
    return RoleConfig(
        id=role_id,
        title=title,
        kind=kind,
        system=system,
        tools=tools,
        final=final,
        summary=_optional_text(item.get("summary")),
    )


def _parse_tools(value: Any, role_id: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ConfigError(f"Role {role_id} tools must be a list of tool names.")
    unknown = [item for item in value if item not in KNOWN_TOOLS]
    if unknown:
        raise ConfigError(
            f"Role {role_id} uses unknown tools: {', '.join(unknown)}. "
            f"Known tools: {', '.join(KNOWN_TOOLS)}."
        )
    if len(value) != len(set(value)):
        raise ConfigError(f"Role {role_id} lists a tool more than once.")
    return tuple(value)


def _parse_quality_bar(value: Any, role_ids: list[str]) -> QualityBar | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigError("quality_bar must be a mapping.")
    unknown = sorted(set(value) - _BAR_KEYS)
    if unknown:
        raise ConfigError(f"Unknown quality_bar fields: {', '.join(unknown)}")
    role = _required_text(value, "role")
    if role not in role_ids:
        raise ConfigError(f"quality_bar.role {role!r} is not a role id.")
    require_met = value.get("require_met", True)
    if not isinstance(require_met, bool):
        raise ConfigError("quality_bar.require_met must be true or false.")
    gaps = _bounded_int(value.get("max_blocking_gaps", 0), "quality_bar.max_blocking_gaps", 0, 20)
    return QualityBar(role=role, require_met=require_met, max_blocking_gaps=gaps)


def _valid_id(value: str) -> bool:
    if not value or len(value) > 32 or not value[0].isalpha() or not value.islower():
        return False
    return all(char.isalnum() or char in {"_", "-"} for char in value)


def _required_text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a non-empty string.")
    return value.strip()


def _optional_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ConfigError("Expected a string.")
    return value.strip()


def _optional_temperature(data: dict[str, Any]) -> float | None:
    if "temperature" not in data or data["temperature"] is None:
        return 0.2 if "temperature" not in data else None
    value = data["temperature"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("temperature must be a number from 0 to 2, or null to omit it.")
    if not 0 <= float(value) <= 2:
        raise ConfigError("temperature must be between 0 and 2.")
    return float(value)


def _optional_reasoning(data: dict[str, Any]) -> str | None:
    if "reasoning_effort" not in data:
        return "low"
    value = data["reasoning_effort"]
    if value is None:
        return None
    if not isinstance(value, str) or value not in REASONING_EFFORTS:
        raise ConfigError(
            "reasoning_effort must be one of none, low, medium, high, xhigh, or null to omit it."
        )
    return value


def _bounded_int(value: Any, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer.")
    if not low <= value <= high:
        raise ConfigError(f"{label} must be between {low} and {high}.")
    return value


def _positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be a positive number.")
    if float(value) <= 0:
        raise ConfigError(f"{label} must be a positive number.")
    return float(value)


def _required_choice(value: Any, label: str, choices: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(f"{label} must be one of: {', '.join(sorted(choices))}.")
    return value
