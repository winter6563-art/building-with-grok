"""Decide how to continue a run that stopped early.

Finished turns stay in the record. The failed role is run again. Tool notes
from that failed turn stay in the workspace so a search or image is not
thrown away. The failed role's own document is not kept, because it is only
the error stub.
"""

from __future__ import annotations

from dataclasses import dataclass

from grok_workbench.config import TeamConfig
from grok_workbench.errors import ConfigError, RunAlreadyComplete
from grok_workbench.records import Artifact, RunRecord, ToolResult, Turn
from grok_workbench.workspace import Workspace

INTERRUPTED = "Interrupted."
CONTINUABLE = frozenset({"model_error", "interrupted"})


@dataclass(frozen=True)
class ResumePlan:
    prior_rounds: tuple[tuple[Turn, ...], ...]
    partial: tuple[Turn, ...]
    round_index: int
    artifacts: tuple[Artifact, ...]
    reused_calls: tuple[ToolResult, ...]
    started_at: str
    prior_stop: str


def plan_resume(team: TeamConfig, record: RunRecord, goal: str) -> ResumePlan:
    """Return where a partial run should continue, or raise if it should not."""
    if record.team != team.name:
        raise ConfigError(
            f"Saved run is for team {record.team!r}, not {team.name!r}. "
            "Pass --force to start over."
        )
    if goal.strip() != record.goal.strip():
        raise ConfigError(
            "This directory was a run for a different goal. Pass --force to start over."
        )
    if record.stop_reason not in CONTINUABLE:
        raise RunAlreadyComplete(record.stop_reason)

    prior: list[list[Turn]] = []
    partial: list[Turn] = []
    failed: Turn | None = None
    for round_turns in record.rounds:
        good: list[Turn] = []
        for turn in round_turns:
            if turn.error:
                failed = turn
                break
            good.append(turn)
        if failed is not None:
            partial = good
            break
        prior.append(good)

    if failed is None:
        if record.rounds and len(record.rounds[-1]) < len(team.roles):
            partial = list(record.rounds[-1])
            prior = [list(item) for item in record.rounds[:-1]]
        else:
            raise RunAlreadyComplete(record.stop_reason)

    for round_turns in prior:
        _require_round(team, round_turns, full=True)
    _require_round(team, partial, full=False)

    round_index = len(prior) + 1
    if round_index > team.max_rounds:
        raise ConfigError(
            f"This run already reached round {round_index}, above max_rounds {team.max_rounds}. "
            "Pass --force to start over."
        )
    artifacts = tuple(_artifacts_to_keep(record, prior, partial, failed))
    kept_ids = {artifact.id for artifact in artifacts}
    return ResumePlan(
        prior_rounds=tuple(tuple(item) for item in prior),
        partial=tuple(partial),
        round_index=round_index,
        artifacts=artifacts,
        reused_calls=_reused_calls(failed, kept_ids),
        started_at=record.started_at,
        prior_stop=record.stop_reason,
    )


def _require_round(team: TeamConfig, turns: list[Turn], *, full: bool) -> None:
    if full and len(turns) != len(team.roles):
        raise ConfigError(
            "The saved round does not match the current team. The role list changed. "
            "Pass --force to start over."
        )
    if len(turns) > len(team.roles):
        raise ConfigError(
            "The saved round has more roles than the team file. Pass --force to start over."
        )
    for index, turn in enumerate(turns):
        expected = team.roles[index].id
        if turn.role_id != expected:
            raise ConfigError(
                f"Saved role {turn.role_id!r} does not match {expected!r} in the team file. "
                "Pass --force to start over."
            )


def _artifacts_to_keep(
    record: RunRecord,
    prior: list[list[Turn]],
    partial: list[Turn],
    failed: Turn | None,
) -> list[Artifact]:
    keep: set[str] = set()
    for round_turns in prior:
        for turn in round_turns:
            _keep_turn(keep, turn, include_document=True)
    for turn in partial:
        _keep_turn(keep, turn, include_document=True)
    if failed is not None:
        _keep_turn(keep, failed, include_document=False)
    return [artifact for artifact in record.artifacts if artifact.id in keep]


def _reused_calls(failed: Turn | None, kept_ids: set[str]) -> tuple[ToolResult, ...]:
    """Successful tool calls from the failed turn whose files are still kept."""
    if failed is None:
        return ()
    return tuple(
        call
        for call in failed.tool_calls
        if call.ok and call.artifact_ids and all(artifact_id in kept_ids for artifact_id in call.artifact_ids)
    )


def reuse_saved_call(
    name: str,
    arguments: dict,
    saved: tuple[ToolResult, ...],
    workspace: Workspace,
) -> ToolResult | None:
    """Return a copy of a saved call when this request is already on disk.

    Empty values are ignored, and extra keys that were filled in when the
    tool ran (such as a default resolution) still count as the same call.
    A request that adds or changes a real argument is run again.
    """
    for previous in saved:
        if previous.name != name or not previous.ok or not previous.artifact_ids:
            continue
        if any(workspace.get(artifact_id) is None for artifact_id in previous.artifact_ids):
            continue
        if not _request_covered(previous.arguments, arguments):
            continue
        return ToolResult(
            name=previous.name,
            api=previous.api,
            arguments=dict(previous.arguments),
            ok=True,
            summary=previous.summary,
            content=previous.content,
            citations=list(previous.citations),
            artifact_ids=list(previous.artifact_ids),
            usage=dict(previous.usage),
            traces=list(previous.traces),
            warnings=[
                *previous.warnings,
                "Reused the workspace artifact; the tool was not called again.",
            ],
        )
    return None


def _request_covered(stored: dict, requested: dict) -> bool:
    left = _meaningful(stored)
    right = _meaningful(requested)
    if not right:
        return False
    return all(left.get(key) == value for key, value in right.items())


def _meaningful(arguments: dict) -> dict:
    cleaned: dict = {}
    for key, value in arguments.items():
        if value is None or value is False or value == "" or value == []:
            continue
        if isinstance(value, dict):
            nested = _meaningful(value)
            if nested:
                cleaned[key] = nested
            continue
        cleaned[key] = value
    return cleaned


def _keep_turn(keep: set[str], turn: Turn, *, include_document: bool) -> None:
    if include_document and turn.artifact_id:
        keep.add(turn.artifact_id)
    for call in turn.tool_calls:
        keep.update(call.artifact_ids)
