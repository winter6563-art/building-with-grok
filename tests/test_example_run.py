import json
from pathlib import Path

from grok_workbench.backends import BackendModelClient
from grok_workbench.builtin_tools import official_registry
from grok_workbench.cli import main
from grok_workbench.config import parse_team
from grok_workbench.orchestrator import run_team
from grok_workbench.records import run_record_from_dict
from grok_workbench.workspace import Workspace

from tests.fakes import MemoryBackend, role_json


def test_example_run_is_a_complete_readable_record(repo_root: Path, capsys) -> None:
    run_dir = repo_root / "examples" / "runs" / "studio-brief"
    payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    record = run_record_from_dict(payload)
    assert record.source == "illustrative-fixture"
    assert record.stop_reason == "quality_bar"
    assert record.quality_bar_met is True
    assert len(record.rounds) == 2
    assert record.rounds[0][2].quality is not None and record.rounds[0][2].quality.met is False
    assert record.rounds[1][2].quality is not None and record.rounds[1][2].quality.met is True
    assert record.deliverable_artifact_id == "r2-synthesizer"

    tool_names = [call.name for turn in record.rounds[0] for call in turn.tool_calls]
    tool_names += [call.name for turn in record.rounds[1] for call in turn.tool_calls]
    assert tool_names == [
        "web_search",
        "code_execution",
        "image_generation",
        "image_understanding",
        "web_search",
    ]
    assert "xai_sdk.tools.web_search" in {call.api for turn in record.rounds[0] for call in turn.tool_calls}
    assert "xai_sdk.Client.image.sample" in {call.api for turn in record.rounds[0] for call in turn.tool_calls}
    assert "xai_sdk.chat.image" in {call.api for turn in record.rounds[1] for call in turn.tool_calls}

    for artifact in record.artifacts:
        file_path = run_dir / "workspace" / artifact.path
        assert file_path.is_file(), artifact.path
    poster = run_dir / "workspace" / "images" / "r1-researcher-image-generation.png"
    assert poster.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    image_meta = next(item for item in record.artifacts if item.kind == "image")
    assert image_meta.metadata.get("fixture_art") is True

    deliverable = (run_dir / "deliverable.md").read_text(encoding="utf-8")
    final_doc = (run_dir / "workspace" / "docs" / "r2-synthesizer.md").read_text(encoding="utf-8")
    assert deliverable == final_doc
    assert "workspace/images/r1-researcher-image-generation.png" in deliverable
    assert "not for eating" in deliverable
    assert "https://www.richmondgrowsseeds.org/" in deliverable
    assert "Open items" not in deliverable

    poster_size = poster.stat().st_size
    image_call = next(
        call
        for round_turns in record.rounds
        for turn in round_turns
        for call in turn.tool_calls
        if call.name == "image_generation"
    )
    assert f"{poster_size} bytes" in image_call.content
    assert not image_call.content.startswith("#")
    for turn in record.rounds[0] + record.rounds[1]:
        assert turn.error is None
        for call in turn.tool_calls:
            assert not call.content.lstrip().startswith("#")
    for artifact in record.artifacts:
        if artifact.kind == "document":
            assert artifact.metadata.get("parsed") is True
        if artifact.kind == "note":
            assert "api" in artifact.metadata
            assert "arguments" in artifact.metadata
    image_meta = next(item for item in record.artifacts if item.kind == "image").metadata
    for key in ("prompt", "model", "aspect_ratio", "resolution", "quality", "source_artifact_id", "remote_url", "api"):
        assert key in image_meta

    assert main(["show", str(run_dir / "run.json")]) == 0
    shown = capsys.readouterr().out
    assert "quality met=false" in shown
    assert "quality met=true" in shown
    assert "stop: quality_bar" in shown
    assert "image_generation" in shown


def test_fixture_keys_match_a_real_run_record(repo_root: Path, tmp_path: Path) -> None:
    """The checked-in transcript uses the same JSON keys the orchestrator writes."""
    from grok_workbench.backends import ChatResult

    backend = MemoryBackend()
    backend.by_tool["web_search"] = ChatResult(
        text="A short sourced brief.",
        citations=["https://www.richmondgrowsseeds.org/"],
        server_side_tool_usage={"SERVER_SIDE_TOOL_WEB_SEARCH": 1},
    )
    backend.role_scripts = {
        "researcher": [
            role_json(
                summary="Searched and drew.",
                tool_calls=[
                    {"name": "web_search", "arguments": {"query": "seed labels"}},
                    {"name": "image_generation", "arguments": {"prompt": "Poster", "aspect_ratio": "3:4"}},
                ],
            ),
            role_json(summary="Drafted.", body="Draft body."),
        ]
    }
    team = parse_team(
        {
            "name": "shape",
            "model": "grok-4.7",
            "image_model": "grok-imagine-image-2.0",
            "image_resolution": "1k",
            "max_rounds": 1,
            "roles": [
                {
                    "id": "researcher",
                    "kind": "researcher",
                    "system": "Research.",
                    "tools": ["web_search", "image_generation"],
                    "final": True,
                }
            ],
        }
    )
    live = run_team(
        team,
        "Compare shapes.",
        model=BackendModelClient(backend),
        registry=official_registry(
            backend,
            chat_model=team.model,
            image_model=team.image_model,
            image_resolution=team.image_resolution,
            temperature=0.2,
            reasoning_effort="low",
        ),
        workspace=Workspace(tmp_path),
    ).to_dict()
    fixture = json.loads((repo_root / "examples" / "runs" / "studio-brief" / "run.json").read_text(encoding="utf-8"))
    assert set(live) == set(fixture)
    assert set(live["rounds"][0][0]) == set(fixture["rounds"][0][0])
    live_search = next(call for call in live["rounds"][0][0]["tool_calls"] if call["name"] == "web_search")
    fixture_search = next(
        call
        for round_turns in fixture["rounds"]
        for turn in round_turns
        for call in turn["tool_calls"]
        if call["name"] == "web_search"
    )
    assert set(live_search) == set(fixture_search)
    assert not live_search["content"].startswith("#")
    assert fixture_search["content"] in (
        repo_root / "examples" / "runs" / "studio-brief" / "workspace" / "notes" / "r1-researcher-web-search.md"
    ).read_text(encoding="utf-8")
    live_image = next(item for item in live["artifacts"] if item["kind"] == "image")
    fixture_image = next(item for item in fixture["artifacts"] if item["kind"] == "image")
    assert set(live_image) == set(fixture_image)
    assert set(live_image["metadata"]) <= set(fixture_image["metadata"])
    assert set(fixture_image["metadata"]) - set(live_image["metadata"]) == {"fixture_art"}
    live_note = next(item for item in live["artifacts"] if item["kind"] == "note")
    for artifact in fixture["artifacts"]:
        if artifact["kind"] == "note":
            assert set(artifact["metadata"]) == set(live_note["metadata"])
        if artifact["kind"] == "document":
            assert artifact["metadata"] == {"parsed": True}
