from datetime import datetime, timezone

from grok_workbench.backends import BackendModelClient
from grok_workbench.builtin_tools import official_registry
from grok_workbench.config import parse_team
from grok_workbench.orchestrator import bar_satisfied, run_team
from grok_workbench.records import QualityVerdict, Turn
from grok_workbench.workspace import Workspace

from tests.fakes import MemoryBackend, role_json


def _team(**overrides):
    payload = {
        "name": "loop",
        "max_rounds": 2,
        "quality_bar": {"role": "critic", "require_met": True, "max_blocking_gaps": 0},
        "roles": [
            {"id": "planner", "kind": "planner", "system": "Plan.", "tools": []},
            {"id": "critic", "kind": "critic", "system": "Critique.", "tools": []},
            {"id": "synthesizer", "kind": "synthesizer", "final": True, "system": "Write.", "tools": []},
        ],
    }
    payload.update(overrides)
    return parse_team(payload)


def _registry(backend: MemoryBackend):
    return official_registry(
        backend,
        chat_model="grok-4.7",
        image_model="grok-imagine-image-2.0",
        image_resolution=None,
        temperature=0.2,
        reasoning_effort="low",
    )


def _run(team, scripts, tmp_path):
    backend = MemoryBackend()
    backend.role_scripts = scripts
    record = run_team(
        team,
        "Write the kit.",
        model=BackendModelClient(backend),
        registry=_registry(backend),
        workspace=Workspace(tmp_path),
        clock=lambda: datetime(2026, 12, 6, 16, 40, tzinfo=timezone.utc),
    )
    return backend, record


def test_stops_when_the_quality_role_accepts_after_the_synthesizer_runs(tmp_path) -> None:
    scripts = {
        "planner": [
            role_json(summary="Round 1 plan.", body="PLAN-1"),
            role_json(summary="Round 2 plan.", body="PLAN-2"),
        ],
        "critic": [
            role_json(
                summary="Not yet.",
                body="Missing the safety note.",
                quality={"met": False, "blocking_gaps": ["safety note"], "notes": []},
            ),
            role_json(
                summary="Ready.",
                body="CRITIC-ACCEPTED-MARKER",
                quality={"met": True, "blocking_gaps": [], "notes": ["Do not stretch the event."]},
            ),
        ],
        "synthesizer": [
            role_json(summary="Provisional.", body="Open items: safety note."),
            role_json(summary="Final kit.", body="FINAL-KIT"),
        ],
    }
    backend, record = _run(_team(), scripts, tmp_path)
    assert record.stop_reason == "quality_bar"
    assert record.quality_bar_met is True
    assert len(record.rounds) == 2
    assert record.deliverable_artifact_id == "r2-synthesizer"
    assert "CRITIC-ACCEPTED-MARKER" in backend.role_prompts("synthesizer")[1]
    assert "FINAL-KIT" in (tmp_path / "docs" / "r2-synthesizer.md").read_text(encoding="utf-8")
    assert record.started_at == "2026-12-06T16:40:00Z"


def test_max_rounds_when_the_bar_never_clears(tmp_path) -> None:
    scripts = {
        "planner": [role_json(body="P1"), role_json(body="P2")],
        "critic": [
            role_json(body="No.", quality={"met": False, "blocking_gaps": ["gap"], "notes": []}),
            role_json(body="Still no.", quality={"met": False, "blocking_gaps": ["gap"], "notes": []}),
        ],
        "synthesizer": [role_json(body="S1"), role_json(body="S2")],
    }
    _, record = _run(_team(), scripts, tmp_path)
    assert record.stop_reason == "max_rounds"
    assert record.quality_bar_met is False
    assert len(record.rounds) == 2


def test_met_true_with_a_blocking_gap_does_not_stop(tmp_path) -> None:
    scripts = {
        "planner": [role_json(body="P1"), role_json(body="P2")],
        "critic": [
            role_json(body="Almost.", quality={"met": True, "blocking_gaps": ["still one"], "notes": []}),
            role_json(body="Still.", quality={"met": True, "blocking_gaps": ["still one"], "notes": []}),
        ],
        "synthesizer": [role_json(body="S1"), role_json(body="S2")],
    }
    _, record = _run(_team(), scripts, tmp_path)
    assert record.stop_reason == "max_rounds"
    assert record.quality_bar_met is False


def test_another_role_cannot_satisfy_the_bar(tmp_path) -> None:
    scripts = {
        "planner": [
            role_json(body="I say yes.", quality={"met": True, "blocking_gaps": [], "notes": []}),
            role_json(body="I say yes again.", quality={"met": True, "blocking_gaps": [], "notes": []}),
        ],
        "critic": [
            role_json(body="No.", quality={"met": False, "blocking_gaps": ["gap"], "notes": []}),
            role_json(body="No.", quality={"met": False, "blocking_gaps": ["gap"], "notes": []}),
        ],
        "synthesizer": [role_json(body="S1"), role_json(body="S2")],
    }
    _, record = _run(_team(), scripts, tmp_path)
    assert record.stop_reason == "max_rounds"


def test_gap_count_alone_can_stop_when_require_met_is_false(tmp_path) -> None:
    team = _team(quality_bar={"role": "critic", "require_met": False, "max_blocking_gaps": 1})
    scripts = {
        "planner": [role_json(body="P")],
        "critic": [role_json(body="Close.", quality={"met": False, "blocking_gaps": ["one note"], "notes": []})],
        "synthesizer": [role_json(body="S")],
    }
    _, record = _run(team, scripts, tmp_path)
    assert record.stop_reason == "quality_bar"
    assert len(record.rounds) == 1


def test_bar_helper_ignores_a_missing_verdict() -> None:
    team = _team()
    turns = [
        Turn(1, "critic", "Critic", "No verdict", "r1-critic", None),
    ]
    assert bar_satisfied(team, turns) is False
    turns[0].quality = QualityVerdict(met=True, blocking_gaps=[])
    assert bar_satisfied(team, turns) is True
