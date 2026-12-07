import json
import sys
from pathlib import Path

from grok_workbench.cli import main
from grok_workbench.envfile import load_env_file
from grok_workbench.records import RunRecord


def test_validate_and_dry_run(repo_root: Path, capsys) -> None:
    assert main(["validate", "--team", str(repo_root / "examples" / "teams" / "studio-brief.yaml")]) == 0
    assert "ok: studio-brief" in capsys.readouterr().out
    assert main(["dry-run", "--team", str(repo_root / "examples" / "teams" / "writing-desk.yaml")]) == 0
    output = capsys.readouterr().out
    assert "drafter" in output
    assert "tools: (none)" in output
    assert "api: not called" in output
    assert "image_generation" not in output


def test_run_requires_a_key_and_refuses_to_overwrite(repo_root: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    code = main(
        [
            "run",
            "--team",
            str(repo_root / "examples" / "teams" / "writing-desk.yaml"),
            "--goal",
            "Write a page.",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "XAI_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    out = tmp_path / "existing"
    out.mkdir()
    (out / "run.json").write_text("{}", encoding="utf-8")
    code = main(
        [
            "run",
            "--team",
            str(repo_root / "examples" / "teams" / "writing-desk.yaml"),
            "--goal",
            "Write a page.",
            "--out",
            str(out),
        ]
    )
    assert code == 2
    assert "already exists" in capsys.readouterr().err


def test_token_stream_is_only_used_on_a_terminal(monkeypatch) -> None:
    from grok_workbench.cli import _live_stream, _stream_write

    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert _live_stream() is None
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert _live_stream() is _stream_write


def test_blank_key_and_bad_env_file_exit_before_the_api(repo_root: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("XAI_API_KEY", "   ")
    code = main(
        [
            "run",
            "--team",
            str(repo_root / "examples" / "teams" / "writing-desk.yaml"),
            "--goal",
            "Write a page.",
            "--out",
            str(tmp_path / "blank"),
        ]
    )
    assert code == 2
    assert "XAI_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "blank").exists()

    monkeypatch.delenv("XAI_API_KEY", raising=False)
    env_file = tmp_path / "broken.env"
    env_file.write_text("this is not an assignment\n", encoding="utf-8")
    code = main(
        [
            "run",
            "--env-file",
            str(env_file),
            "--team",
            str(repo_root / "examples" / "teams" / "writing-desk.yaml"),
            "--goal",
            "Write a page.",
            "--out",
            str(tmp_path / "bad-env"),
        ]
    )
    assert code == 2
    assert "KEY=VALUE" in capsys.readouterr().err


def test_env_file_does_not_override_or_echo(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nexport XAI_API_KEY="from-file"\nOTHER=value\n',
        encoding="utf-8",
    )
    environ = {"OTHER": "already"}
    set_keys = load_env_file(env_file, environ)
    assert set_keys == ["XAI_API_KEY"]
    assert environ["XAI_API_KEY"] == "from-file"
    assert environ["OTHER"] == "already"


def test_show_missing_record(tmp_path: Path, capsys) -> None:
    assert main(["show", str(tmp_path / "missing.json")]) == 2


def test_secrets_stay_out_of_the_repo(repo_root: Path) -> None:
    gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
    assert "\n.env\n" in f"\n{gitignore}\n"
    assert "!.env.example" in gitignore
    example = (repo_root / ".env.example").read_text(encoding="utf-8")
    assert "XAI_API_KEY=" in example
    assert "xai-" not in example.lower()
    assert not (repo_root / ".env").exists()


def test_round_trip_record_json() -> None:
    record = RunRecord(
        source="live",
        source_note="note",
        team="kit",
        goal="Goal",
        model="grok-4.7",
        image_model="grok-imagine-image-2.0",
        started_at="2026-12-06T00:00:00Z",
        finished_at="2026-12-06T00:01:00Z",
        stop_reason="max_rounds",
        quality_bar_met=False,
        max_rounds=1,
        deliverable_artifact_id=None,
        rounds=[],
        artifacts=[],
    )
    from grok_workbench.records import run_record_from_dict

    assert run_record_from_dict(json.loads(json.dumps(record.to_dict()))).team == "kit"
