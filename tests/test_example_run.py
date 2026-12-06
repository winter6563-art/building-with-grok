import json
from pathlib import Path

from grok_workbench.cli import main
from grok_workbench.records import run_record_from_dict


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

    assert main(["show", str(run_dir / "run.json")]) == 0
    shown = capsys.readouterr().out
    assert "quality met=false" in shown
    assert "quality met=true" in shown
    assert "stop: quality_bar" in shown
    assert "image_generation" in shown
