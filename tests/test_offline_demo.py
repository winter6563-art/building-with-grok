"""The checked-in offline transcript is the stdout of the no-key commands."""

from __future__ import annotations

from pathlib import Path

from grok_workbench.cli import main

# Display lines in examples/offline/demo.txt, and the argv those commands run.
DEMO = (
    (
        "python -m grok_workbench validate --team examples/teams/studio-brief.yaml",
        ["validate", "--team", "examples/teams/studio-brief.yaml"],
    ),
    (
        "python -m grok_workbench dry-run --team examples/teams/writing-desk.yaml",
        ["dry-run", "--team", "examples/teams/writing-desk.yaml"],
    ),
    (
        "python -m grok_workbench show examples/runs/studio-brief/run.json",
        ["show", "examples/runs/studio-brief/run.json"],
    ),
)


def _argv(parts: list[str], repo_root: Path) -> list[str]:
    return [str(repo_root / part) if part.startswith("examples/") else part for part in parts]


def test_saved_offline_demo_matches_a_fresh_run(repo_root: Path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    blocks: list[str] = []
    for command, parts in DEMO:
        assert main(_argv(parts, repo_root)) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        assert captured.out.endswith("\n")
        blocks.append(f"$ {command}\n{captured.out}")
    expected = "\n".join(blocks)
    saved = (repo_root / "examples" / "offline" / "demo.txt").read_text(encoding="utf-8")
    assert saved == expected
