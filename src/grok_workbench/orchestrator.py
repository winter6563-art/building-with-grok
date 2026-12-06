"""Run a configured team until the quality bar is met or the round limit hits."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from grok_workbench.backends import CompletionRequest, ModelClient, role_purpose
from grok_workbench.config import RoleConfig, TeamConfig, is_final_role
from grok_workbench.prompts import role_system, role_user
from grok_workbench.protocol import parse_role_output
from grok_workbench.records import RunRecord, ToolResult, Turn
from grok_workbench.registry import ToolRegistry
from grok_workbench.render import format_turn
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
    started = _stamp(clock)
    emit = sink or (lambda _line: None)
    emit(f"team: {team.name}")
    emit(f"goal: {goal.strip()}")
    rounds: list[list[Turn]] = []
    stop_reason = "max_rounds"
    met = False
    for round_index in range(1, team.max_rounds + 1):
        emit("")
        emit(f"== round {round_index} ==")
        round_turns: list[Turn] = []
        for role in team.roles:
            turn = _run_role(
                team,
                role,
                goal=goal.strip(),
                round_index=round_index,
                model=model,
                registry=registry,
                workspace=workspace,
            )
            round_turns.append(turn)
            emit(format_turn(turn))
        rounds.append(round_turns)
        met = bar_satisfied(team, round_turns)
        if met:
            stop_reason = "quality_bar"
            emit(f"[round {round_index} done] quality bar met")
            break
        emit(f"[round {round_index} done] quality bar not met")
    finished = _stamp(clock)
    flat = [turn for round_turns in rounds for turn in round_turns]
    deliverable = _deliverable_id(team, flat)
    record = RunRecord(
        source="live",
        source_note="Produced by grok-workbench with the official xAI SDK.",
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
    )
    emit("")
    emit(f"stop: {record.stop_reason}")
    emit(f"quality_bar_met: {str(record.quality_bar_met).lower()}")
    if deliverable:
        emit(f"deliverable: {deliverable}")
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
) -> Turn:
    specs = registry.specs_for(role.tools)
    system = role_system(role, team, specs)
    draft = model.complete(
        CompletionRequest(
            model=team.model,
            system=system,
            user=role_user(
                goal=goal,
                team=team,
                role=role,
                round_index=round_index,
                context=workspace.render_for_prompt(),
            ),
            purpose=role_purpose(role.id, round_index, "draft"),
            role_id=role.id,
            round_index=round_index,
            temperature=team.temperature,
            reasoning_effort=team.reasoning_effort,
        )
    )
    parsed = parse_role_output(draft.text)
    warnings = list(parsed.warnings)
    tool_results: list[ToolResult] = []
    batches = 0
    while parsed.tool_calls and batches < team.max_tool_batches:
        batches += 1
        for call in parsed.tool_calls:
            tool_results.append(
                registry.dispatch(call, role=role, workspace=workspace, round_index=round_index)
            )
        revision = model.complete(
            CompletionRequest(
                model=team.model,
                system=system,
                user=role_user(
                    goal=goal,
                    team=team,
                    role=role,
                    round_index=round_index,
                    context=workspace.render_for_prompt(),
                    prior_tools=tool_results,
                    allow_more_tools=batches < team.max_tool_batches,
                ),
                purpose=role_purpose(role.id, round_index, "revise"),
                role_id=role.id,
                round_index=round_index,
                temperature=team.temperature,
                reasoning_effort=team.reasoning_effort,
            )
        )
        parsed = parse_role_output(revision.text)
        warnings.extend(parsed.warnings)
    if parsed.tool_calls:
        names = ", ".join(call.name for call in parsed.tool_calls)
        warnings.append(f"Ignored tool calls after the batch limit: {names}")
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
    )


def _deliverable_id(team: TeamConfig, turns: list[Turn]) -> str | None:
    finals = []
    for turn in turns:
        role = team.role(turn.role_id)
        if role is not None and is_final_role(role) and turn.artifact_id:
            finals.append(turn)
    if finals:
        return finals[-1].artifact_id
    for turn in reversed(turns):
        if turn.artifact_id:
            return turn.artifact_id
    return None


def _stamp(clock: Callable[[], datetime] | None) -> str:
    moment = clock() if clock else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
