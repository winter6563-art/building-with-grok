from pathlib import Path

import pytest

from grok_workbench.config import load_team, parse_team
from grok_workbench.errors import ConfigError


def _roles() -> list[dict]:
    return [
        {"id": "planner", "kind": "planner", "system": "Plan.", "tools": []},
        {"id": "critic", "kind": "critic", "system": "Critique.", "tools": ["web_search"]},
    ]


def test_example_teams_load_and_differ(repo_root) -> None:
    studio = load_team(repo_root / "examples" / "teams" / "studio-brief.yaml")
    desk = load_team(repo_root / "examples" / "teams" / "writing-desk.yaml")
    assert [role.id for role in studio.roles] == ["planner", "researcher", "critic", "synthesizer"]
    assert "image_generation" in studio.role("researcher").tools
    assert "web_search" in studio.role("researcher").tools
    assert desk.role("drafter").tools == ()
    assert desk.role("drafter").kind == "custom"
    assert "image_generation" not in {tool for role in desk.roles for tool in role.tools}
    assert studio.example_goal != desk.example_goal
    assert studio.quality_bar is not None and studio.quality_bar.role == "critic"
    assert studio.image_model == "grok-imagine-image-2.0"
    assert studio.model == "grok-4.7"


def test_rejects_unknown_tool_duplicate_id_and_bad_rounds() -> None:
    with pytest.raises(ConfigError, match="unknown tools"):
        parse_team(
            {
                "name": "bad",
                "roles": [{"id": "planner", "kind": "planner", "system": "Plan.", "tools": ["post_to_x"]}],
            }
        )
    with pytest.raises(ConfigError, match="unique"):
        parse_team(
            {
                "name": "bad",
                "roles": [
                    {"id": "planner", "kind": "planner", "system": "Plan."},
                    {"id": "planner", "kind": "critic", "system": "Critique."},
                ],
            }
        )
    with pytest.raises(ConfigError, match="max_rounds"):
        parse_team({"name": "bad", "max_rounds": 0, "roles": _roles()})
    with pytest.raises(ConfigError, match="max_rounds"):
        parse_team({"name": "bad", "max_rounds": True, "roles": _roles()})


def test_rejects_unknown_fields_missing_quality_role_and_bad_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown team fields"):
        parse_team({"name": "bad", "roles": _roles(), "post_to_x": True})
    with pytest.raises(ConfigError, match="quality_bar.role"):
        parse_team({"name": "bad", "roles": _roles(), "quality_bar": {"role": "missing"}})
    missing = tmp_path / "nope.yaml"
    with pytest.raises(ConfigError, match="not found"):
        load_team(missing)
    broken = tmp_path / "broken.yaml"
    broken.write_text("roles: [\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Could not parse"):
        load_team(broken)


def test_null_reasoning_effort_is_omitted_and_invalid_is_rejected() -> None:
    team = parse_team({"name": "ok", "roles": _roles(), "reasoning_effort": None, "temperature": None})
    assert team.reasoning_effort is None
    assert team.temperature is None
    with pytest.raises(ConfigError, match="reasoning_effort"):
        parse_team({"name": "bad", "roles": _roles(), "reasoning_effort": "turbo"})


def test_tools_must_be_a_list() -> None:
    with pytest.raises(ConfigError, match="list"):
        parse_team(
            {
                "name": "bad",
                "roles": [{"id": "planner", "kind": "planner", "system": "Plan.", "tools": "web_search"}],
            }
        )
