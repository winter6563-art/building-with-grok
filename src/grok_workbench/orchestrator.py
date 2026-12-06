"""Run a configured team until the quality bar is met or the round limit hits."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from grok_workbench.backends import CompletionRequest, ModelClient, role_purpose
from grok_workbench.config import RoleConfig, TeamConfig, is_final_role
from grok_workbench.errors import ConfigError, ModelError
from grok_workbench.prompts import role_system, role_user
from grok_workbench.progress import TurnProgress, install_progress, reset_progress
from grok_workbench.protocol import parse_role_output
from grok_workbench.records import RunRecord, ToolResult, Turn
from grok_workbench.registry import ToolRegistry
from grok_workbench.render import format_summary, format_turn
from grok_workbench.resume import INTERRUPTED, ResumePlan, reuse_saved_call
from grok_workbench.workspace import Workspace


def run_team(
    team: TeamConfig,
    goal: str,
    *,
    model: ModelClient,
    registry: ToolRegistry,
    workspace: Workspace,
    clock: Callable[[], datetime] | None = None,
    sink: Callable[[str], None] | None = None,
    stream: Callable[[str], None] | None = None,
    resume: ResumePlan | None = None,
) -> RunRecord:
    """Execute roles in config order, once per round.

    Tool calls inside a turn run in order, so a later call can read an
    artifact an earlier call just wrote. After the allowed batches, the role
    revises its document with the tool results in front of it. The quality
    bar is checked only after every role in the round has finished, which
    lets a synthesizer answer the critique from the same round.
    """
    if not goal.strip():
        raise ValueError("goal must not be empty.")
    started = resume.started_at if resume is not None else _stamp(clock)
    emit = sink or (lambda _line: None)
    emit(f"team: {team.name}")
    emit(f"goal: {goal.strip()}")
    if resume is not None:
        missing = workspace.adopt(list(resume.artifacts))
        if missing:
            raise ConfigError("Resume is missing workspace files: " + ", ".join(missing))
        emit(
            f"resume: round {resume.round_index} after {resume.prior_stop}, "
            f"keeping {sum(len(item) for item in resume.prior_rounds) + len(resume.partial)} turn(s)"
        )
    rounds: list[list[Turn]] = [list(item) for item in resume.prior_rounds] if resume is not None else []
    start_round = resume.round_index if resume is not None else 1
    stop_reason = "max_rounds"
    met = False
    run_warnings: list[str] = [f"Resumed after {resume.prior_stop}."] if resume is not None else []
    for round_index in range(start_round, team.max_rounds + 1):
        emit("")
        emit(f"== round {round_index} ==")
        kept = list(resume.partial) if resume is not None and round_index == resume.round_index else []
        if kept:
            emit("  keeping " + ", ".join(turn.role_id for turn in kept))
        round_turns: list[Turn] = kept
        failed = False
        failure_kind = "model_error"
        pending = team.roles[len(kept) :]
        for index, role in enumerate(pending):
            saved_calls = (
                resume.reused_calls
                if resume is not None and round_index == resume.round_index and index == 0
                else ()
            )
            turn = _run_role(
                team,
                role,
                goal=goal.strip(),
                round_index=round_index,
                model=model,
                registry=registry,
                workspace=workspace,
                sink=emit,
                stream=stream,
                saved_calls=saved_calls,
            )
            round_turns.append(turn)
            emit(format_turn(turn))
            if turn.error:
                failed = True
                failure_kind = "interrupted" if turn.error == INTERRUPTED else "model_error"
                run_warnings.append(turn.error)
                break
        rounds.append(round_turns)
        if failed:
            stop_reason = failure_kind
            emit(f"[round {round_index} done] {stop_reason}; later roles were not called")
            break
        met = bar_satisfied(team, round_turns)
        if met:
            stop_reason = "quality_bar"
            emit(f"[round {round_index} done] quality bar met")
            break
        emit(f"[round {round_index} done] quality bar not met")
    finished = _stamp(clock)
    flat = [turn for round_turns in rounds for turn in round_turns]
    deliverable = _deliverable_id(
        team, flat, allow_fallback=stop_reason not in {"model_error", "interrupted"}
    )
    record = RunRecord(
        source="live",
        source_note=_source_note(resume),
        team=team.name,
        goal=goal.strip(),
        model=team.model,
        image_model=team.image_model,
        started_at=started,
        finished_at=finished,
        stop_reason=stop_reason,
        quality_bar_met=met,
        max_rounds=team.max_rounds,
        deliverable_artifact_id=deliverable,
        rounds=rounds,
        artifacts=list(workspace.artifacts),
        warnings=run_warnings,
    )
    emit("")
    for line in format_summary(record).splitlines():
        emit(line)
    return record


def bar_satisfied(team: TeamConfig, turns: list[Turn]) -> bool:
    """Return whether this round's quality role cleared the configured bar."""
    bar = team.quality_bar
    if bar is None:
        return False
    verdicts = [turn.quality for turn in turns if turn.role_id == bar.role and turn.quality is not None]
    if not verdicts:
        return False
    verdict = verdicts[-1]
    if bar.require_met and not verdict.met:
        return False
    return len(verdict.blocking_gaps) <= bar.max_blocking_gaps


def _run_role(
    team: TeamConfig,
    role: RoleConfig,
    *,
    goal: str,
    round_index: int,
    model: ModelClient,
    registry: ToolRegistry,
    workspace: Workspace,
    sink: Callable[[str], None],
    stream: Callable[[str], None] | None,
    saved_calls: tuple[ToolResult, ...] = (),
) -> Turn:
    progress = TurnProgress(sink, stream)
    token = install_progress(progress)
    try:
        return _execute_role(
            team,
            role,
            goal=goal,
            round_index=round_index,
            model=model,
            registry=registry,
            workspace=workspace,
            saved_calls=saved_calls,
        )
    finally:
        progress.finish()
        reset_progress(token)


def _execute_role(
    team: TeamConfig,
    role: RoleConfig,
    *,
    goal: str,
    round_index: int,
    model: ModelClient,
    registry: ToolRegistry,
    workspace: Workspace,
    saved_calls: tuple[ToolResult, ...] = (),
) -> Turn:
    specs = registry.specs_for(role.tools)
    system = role_system(role, team, specs)
    parsed = None
    warnings: list[str] = []
    tool_results: list[ToolResult] = []
    model_error: str | None = None
    try:
        draft = model.complete(
            _completion(
                team,
                role,
                goal=goal,
                round_index=round_index,
                system=system,
                workspace=workspace,
                phase="draft",
            )
        )
        parsed = parse_role_output(draft.text)
        warnings.extend(parsed.warnings)
        batches = 0
        while parsed.tool_calls and batches < team.max_tool_batches:
            batches += 1
            for call in parsed.tool_calls:
                saved = reuse_saved_call(call.name, call.arguments, saved_calls, workspace)
                if saved is not None:
                    tool_results.append(saved)
                    continue
                tool_results.append(
                    registry.dispatch(call, role=role, workspace=workspace, round_index=round_index)
                )
            revision = model.complete(
                _completion(
                    team,
                    role,
                    goal=goal,
                    round_index=round_index,
                    system=system,
                    workspace=workspace,
                    phase="revise",
                    prior_tools=tool_results,
                    allow_more_tools=batches < team.max_tool_batches,
                )
            )
            parsed = parse_role_output(revision.text)
            warnings.extend(parsed.warnings)
        if parsed.tool_calls:
            names = ", ".join(call.name for call in parsed.tool_calls)
            warnings.append(f"Ignored tool calls after the batch limit: {names}")
    except KeyboardInterrupt:
        model_error = INTERRUPTED
        if parsed is None:
            parsed = parse_role_output("")
            parsed.summary = "Interrupted."
            parsed.title = "Interrupted"
            parsed.body = "The run was interrupted before this role could write.\n"
            parsed.parsed = False
        else:
            parsed.summary = "Interrupted after tools ran."
            if not parsed.body.strip():
                parsed.body = INTERRUPTED
    except ModelError as exc:
        model_error = str(exc)
        if parsed is None:
            parsed = parse_role_output("")
            parsed.summary = f"Model call failed: {model_error}"[:180]
            parsed.title = "Model error"
            parsed.body = f"The model call failed before this role could write.\n\n{model_error}"
            parsed.parsed = False
        else:
            parsed.summary = f"Model call failed after tools ran: {model_error}"[:180]
            if not parsed.body.strip():
                parsed.body = model_error
    if parsed is None:
        raise RuntimeError(f"Role {role.id} produced no output.")
    body = parsed.body.strip() or parsed.summary
    artifact = workspace.write_document(
        role_id=role.id,
        round_index=round_index,
        title=parsed.title,
        body=body,
        stem_parts=(f"r{round_index}", role.id),
        metadata={"parsed": parsed.parsed},
    )
    return Turn(
        round_index=round_index,
        role_id=role.id,
        role_title=role.title,
        summary=parsed.summary,
        artifact_id=artifact.id,
        quality=parsed.quality,
        tool_calls=tool_results,
        warnings=warnings,
        parsed=parsed.parsed,
        error=model_error,
    )


def _completion(
    team: TeamConfig,
    role: RoleConfig,
    *,
    goal: str,
    round_index: int,
    system: str,
    workspace: Workspace,
    phase: str,
    prior_tools: list[ToolResult] | None = None,
    allow_more_tools: bool = False,
) -> CompletionRequest:
    return CompletionRequest(
        model=team.model,
        system=system,
        user=role_user(
            goal=goal,
            team=team,
            role=role,
            round_index=round_index,
            context=workspace.render_for_prompt(),
            prior_tools=prior_tools,
            allow_more_tools=allow_more_tools,
        ),
        purpose=role_purpose(role.id, round_index, phase),
        role_id=role.id,
        round_index=round_index,
        temperature=team.temperature,
        reasoning_effort=team.reasoning_effort,
    )


def _deliverable_id(team: TeamConfig, turns: list[Turn], *, allow_fallback: bool) -> str | None:
    finals = []
    for turn in turns:
        role = team.role(turn.role_id)
        if role is not None and is_final_role(role) and turn.artifact_id and not turn.error:
            finals.append(turn)
    if finals:
        return finals[-1].artifact_id
    if not allow_fallback:
        return None
    for turn in reversed(turns):
        if turn.artifact_id and not turn.error:
            return turn.artifact_id
    return None


def _source_note(resume: ResumePlan | None) -> str:
    note = "Produced by grok-workbench with the official xAI SDK."
    if resume is not None:
        note += f" Resumed after {resume.prior_stop}."
    return note


def _stamp(clock: Callable[[], datetime] | None) -> str:
    moment = clock() if clock else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
