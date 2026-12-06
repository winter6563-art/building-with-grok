import json
from pathlib import Path

from grok_workbench.backends import BackendModelClient, ChatResult
from grok_workbench.builtin_tools import official_registry
from grok_workbench.cli import main
from grok_workbench.config import parse_team
from grok_workbench.errors import ConfigError, RunAlreadyComplete
from grok_workbench.orchestrator import run_team
from grok_workbench.resume import plan_resume
from grok_workbench.workspace import Workspace

from tests.fakes import MemoryBackend, role_json


def _registry(backend: MemoryBackend):
    return official_registry(
        backend,
        chat_model="grok-4.7",
        image_model="grok-imagine-image-2.0",
        image_resolution=None,
        temperature=0.2,
        reasoning_effort="low",
    )


def _team():
    return parse_team(
        {
            "name": "kit",
            "max_rounds": 1,
            "model": "grok-4.7",
            "image_model": "grok-imagine-image-2.0",
            "roles": [
                {"id": "planner", "kind": "planner", "system": "Plan.", "tools": []},
                {
                    "id": "researcher",
                    "kind": "researcher",
                    "system": "Research.",
                    "tools": ["web_search"],
                },
                {"id": "synthesizer", "kind": "synthesizer", "final": True, "system": "Write.", "tools": []},
            ],
        }
    )


def _search() -> ChatResult:
    return ChatResult(
        text="Label packets with the common name.",
        citations=["https://example.test/labels"],
        server_side_tool_usage={"SERVER_SIDE_TOOL_WEB_SEARCH": 1},
    )


def test_resume_keeps_finished_turns_and_tool_notes(tmp_path: Path) -> None:
    team = _team()
    goal = "Write the kit."
    first = MemoryBackend()
    first.by_tool["web_search"] = _search()
    first.fail_on_purpose.add("role:researcher:r1:revise")
    first.role_scripts = {
        "planner": [role_json(summary="Planned.", title="Tasks", body="PLAN-MARKER")],
        "researcher": [
            role_json(
                summary="Search.",
                tool_calls=[{"name": "web_search", "arguments": {"query": "seed labels"}}],
            )
        ],
    }
    workspace = Workspace(tmp_path / "workspace")
    partial = run_team(
        team,
        goal,
        model=BackendModelClient(first),
        registry=_registry(first),
        workspace=workspace,
    )
    assert partial.stop_reason == "model_error"
    assert [turn.role_id for turn in partial.rounds[0]] == ["planner", "researcher"]

    plan = plan_resume(team, partial, goal)
    assert plan.round_index == 1
    assert [turn.role_id for turn in plan.partial] == ["planner"]
    assert any(artifact.id == "r1-researcher-web-search" for artifact in plan.artifacts)
    assert all(artifact.id != "r1-researcher" for artifact in plan.artifacts)

    second = MemoryBackend()
    second.role_scripts = {
        "researcher": [role_json(summary="Used the saved note.", title="Brief", body="Brief from the note.")],
        "synthesizer": [role_json(summary="Final.", title="Kit", body="FINAL-KIT")],
    }
    resumed = run_team(
        team,
        goal,
        model=BackendModelClient(second),
        registry=_registry(second),
        workspace=Workspace(tmp_path / "workspace"),
        resume=plan,
    )
    assert resumed.stop_reason == "max_rounds"
    assert resumed.deliverable_artifact_id == "r1-synthesizer"
    assert resumed.rounds[0][0].summary == "Planned."
    assert resumed.started_at == partial.started_at
    researcher_prompt = second.role_prompts("researcher")[0]
    assert "https://example.test/labels" in researcher_prompt
    assert "PLAN-MARKER" in researcher_prompt
    assert "Model call failed" not in researcher_prompt
    assert second.by_tool == {}
    assert "FINAL-KIT" in (tmp_path / "workspace" / "docs" / "r1-synthesizer.md").read_text(encoding="utf-8")
    assert any(warning.startswith("Resumed after") for warning in resumed.warnings)


def test_interrupt_can_be_resumed(tmp_path: Path) -> None:
    team = _team()
    goal = "Write the kit."
    first = MemoryBackend()
    first.interrupt_on_purpose.add("role:researcher:r1:draft")
    first.role_scripts = {
        "planner": [role_json(summary="Planned.", body="PLAN-MARKER")],
        "researcher": [role_json(summary="Should be kept for the resume.", body="AFTER-INTERRUPT")],
    }
    partial = run_team(
        team,
        goal,
        model=BackendModelClient(first),
        registry=_registry(first),
        workspace=Workspace(tmp_path / "workspace"),
    )
    assert partial.stop_reason == "interrupted"
    plan = plan_resume(team, partial, goal)
    second = MemoryBackend()
    second.role_scripts = {
        "researcher": [role_json(summary="Continued.", body="AFTER-INTERRUPT")],
        "synthesizer": [role_json(summary="Final.", body="DONE")],
    }
    resumed = run_team(
        team,
        goal,
        model=BackendModelClient(second),
        registry=_registry(second),
        workspace=Workspace(tmp_path / "workspace"),
        resume=plan,
    )
    assert resumed.stop_reason == "max_rounds"
    assert resumed.rounds[0][1].summary == "Continued."
    assert "PLAN-MARKER" in second.role_prompts("researcher")[0]


def test_finished_run_and_team_mismatch_are_refused(tmp_path: Path) -> None:
    team = _team()
    goal = "Write the kit."
    backend = _quiet_backend()
    finished = run_team(
        team,
        goal,
        model=BackendModelClient(backend),
        registry=_registry(backend),
        workspace=Workspace(tmp_path / "workspace"),
    )
    try:
        plan_resume(team, finished, goal)
        raise AssertionError("expected RunAlreadyComplete")
    except RunAlreadyComplete as exc:
        assert exc.stop_reason == "max_rounds"
    other = parse_team(
        {
            "name": "other",
            "roles": [{"id": "planner", "kind": "planner", "system": "Plan.", "tools": []}],
        }
    )
    try:
        plan_resume(other, finished, goal)
        raise AssertionError("expected ConfigError")
    except ConfigError as exc:
        assert "other" in str(exc)


def _quiet_backend() -> MemoryBackend:
    backend = MemoryBackend()
    backend.role_scripts = {
        "planner": [role_json(body="p")],
        "researcher": [role_json(body="r")],
        "synthesizer": [role_json(body="s")],
    }
    return backend


def test_resume_commands(repo_root: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    code = main(
        [
            "run",
            "--resume",
            "--force",
            "--team",
            str(repo_root / "examples" / "teams" / "writing-desk.yaml"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "not both" in capsys.readouterr().err

    out = tmp_path / "done"
    out.mkdir()
    record = {
        "source": "live",
        "source_note": "",
        "team": "writing-desk",
        "goal": "Saved goal.",
        "model": "grok-4.7",
        "image_model": "grok-imagine-image-2.0",
        "started_at": "2026-12-06T00:00:00Z",
        "finished_at": "2026-12-06T00:01:00Z",
        "stop_reason": "quality_bar",
        "quality_bar_met": True,
        "max_rounds": 2,
        "deliverable_artifact_id": None,
        "rounds": [],
        "artifacts": [],
        "warnings": [],
    }
    (out / "run.json").write_text(json.dumps(record), encoding="utf-8")
    code = main(
        [
            "run",
            "--resume",
            "--team",
            str(repo_root / "examples" / "teams" / "writing-desk.yaml"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "already finished" in capsys.readouterr().out
