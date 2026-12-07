"""Command line for validating a team, showing a run, or calling Grok."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from grok_workbench import __version__
from grok_workbench.backends import BackendModelClient
from grok_workbench.builtin_tools import official_registry
from grok_workbench.config import load_team
from grok_workbench.envfile import load_env_file
from grok_workbench.errors import ConfigError, GrokWorkbenchError, RunAlreadyComplete
from grok_workbench.orchestrator import run_team
from grok_workbench.records import run_record_from_dict
from grok_workbench.render import format_run
from grok_workbench.resume import plan_resume
from grok_workbench.sdk import SdkBackend
from grok_workbench.workspace import Workspace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grok-workbench",
        description="Run a configurable team of Grok roles against a shared workspace.",
    )
    parser.add_argument("--version", action="version", version=f"grok-workbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Check a team file without calling the API.")
    validate.add_argument("--team", required=True, type=Path)

    dry = sub.add_parser("dry-run", help="Print the team, tools, and goal without calling the API.")
    dry.add_argument("--team", required=True, type=Path)
    dry.add_argument("--goal", default=None)

    show = sub.add_parser("show", help="Print a saved run record.")
    show.add_argument("record", type=Path)

    run = sub.add_parser("run", help="Run a team with the official xAI API. Requires XAI_API_KEY.")
    run.add_argument("--team", required=True, type=Path)
    run.add_argument("--goal", default=None)
    run.add_argument("--out", type=Path, default=None)
    run.add_argument("--env-file", type=Path, default=None)
    run.add_argument(
        "--resume",
        action="store_true",
        help="Continue a partial run in --out. Finished turns are kept.",
    )
    run.add_argument("--force", action="store_true", help="Start over when the output directory already has a run.")
    run.add_argument("--verbose", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            return _validate(args.team)
        if args.command == "dry-run":
            return _dry_run(args.team, args.goal)
        if args.command == "show":
            return _show(args.record)
        if args.command == "run":
            return _run(args)
    except RunAlreadyComplete as exc:
        print(str(exc))
        return 0
    except GrokWorkbenchError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 2


def _validate(path: Path) -> int:
    team = load_team(path)
    print(f"ok: {team.name} ({len(team.roles)} roles)")
    return 0


def _dry_run(path: Path, goal: str | None) -> int:
    team = load_team(path)
    chosen = (goal or team.example_goal or "").strip()
    print(f"team: {team.name}")
    if team.description:
        print(f"description: {team.description}")
    print(f"model: {team.model}")
    print(f"image_model: {team.image_model}")
    print(f"max_rounds: {team.max_rounds}")
    print(f"max_tool_batches: {team.max_tool_batches}")
    if team.quality_bar is None:
        print("quality_bar: (none; stops at max_rounds)")
    else:
        bar = team.quality_bar
        print(
            f"quality_bar: {bar.role} "
            f"(require_met={str(bar.require_met).lower()}, max_blocking_gaps={bar.max_blocking_gaps})"
        )
    print("roles:")
    for index, role in enumerate(team.roles, start=1):
        tools = ", ".join(role.tools) if role.tools else "(none)"
        print(f"  {index}. {role.id} — {role.title} [{role.kind}] tools: {tools}")
    print(f"goal: {chosen or '(pass --goal)'}")
    print("api: not called")
    return 0


def _show(path: Path) -> int:
    if not path.is_file():
        print(f"Run record not found: {path}", file=sys.stderr)
        return 2
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        record = run_record_from_dict(payload)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"Could not read run record: {exc}", file=sys.stderr)
        return 2
    print(format_run(record))
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.verbose:
        logging_setup()
    if args.env_file is not None:
        load_env_file(args.env_file, os.environ)
    if args.resume and args.force:
        print("Pass either --resume or --force, not both.", file=sys.stderr)
        return 2
    team = load_team(args.team)
    out = args.out or _default_out()
    record_path = out / "run.json"
    resume_plan = None
    if args.resume:
        if not record_path.is_file():
            print(f"No saved run at {record_path}.", file=sys.stderr)
            return 2
        saved = _load_record(record_path)
        goal = saved.goal if not args.goal else args.goal.strip()
        resume_plan = plan_resume(team, saved, goal)
    else:
        goal = (args.goal or team.example_goal or "").strip()
        if record_path.exists() and not args.force:
            print(
                f"{record_path} already exists. Pass --resume to continue a partial run, "
                "or --force to start over.",
                file=sys.stderr,
            )
            return 2
    if not goal:
        print("Pass --goal or set example_goal in the team file.", file=sys.stderr)
        return 2
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        print(
            "XAI_API_KEY is not set. Export it, or pass --env-file pointing at a local file. See .env.example.",
            file=sys.stderr,
        )
        return 2
    out.mkdir(parents=True, exist_ok=True)
    backend = SdkBackend(key, timeout_seconds=team.request_timeout_seconds)
    registry = official_registry(
        backend,
        chat_model=team.model,
        image_model=team.image_model,
        image_resolution=team.image_resolution,
        temperature=team.temperature,
        reasoning_effort=team.reasoning_effort,
    )
    workspace = Workspace(out / "workspace")
    record = run_team(
        team,
        goal,
        model=BackendModelClient(backend),
        registry=registry,
        workspace=workspace,
        sink=print,
        stream=_live_stream(),
        resume=resume_plan,
    )
    record_path.write_text(
        json.dumps(record.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    deliverable = _write_deliverable(out, workspace, record.deliverable_artifact_id)
    print(f"wrote {record_path}")
    if deliverable is not None:
        print(f"wrote {deliverable}")
    if record.stop_reason in {"model_error", "interrupted"}:
        detail = record.warnings[-1] if record.warnings else "The model call failed."
        print(detail, file=sys.stderr)
        print(
            f"Stopped early. The partial record is in {record_path}.\n"
            f"Continue with: python -m grok_workbench run --resume --team {args.team} --out {out}",
            file=sys.stderr,
        )
        return 1
    return 0


def _load_record(path: Path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return run_record_from_dict(payload)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"Could not read run record: {exc}") from exc


def _write_deliverable(out: Path, workspace: Workspace, artifact_id: str | None) -> Path | None:
    if not artifact_id:
        return None
    artifact = workspace.get(artifact_id)
    if artifact is None:
        return None
    text = (workspace.root / artifact.path).read_text(encoding="utf-8")
    dest = out / "deliverable.md"
    dest.write_text(text, encoding="utf-8")
    return dest


def _default_out() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / stamp


def _live_stream():
    """Stream tokens on a terminal. A pipe or log gets one ``writing…`` line instead."""
    if not sys.stdout.isatty():
        return None
    return _stream_write


def _stream_write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def logging_setup() -> None:
    import logging

    logging.basicConfig(level=logging.DEBUG, format="%(name)s %(levelname)s %(message)s")
