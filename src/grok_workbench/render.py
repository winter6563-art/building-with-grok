"""Plain-text view of a run, shared by the live log and `show`."""

from __future__ import annotations

from grok_workbench.records import RunRecord, Turn


def format_turn(turn: Turn) -> str:
    lines = [f"[{turn.role_id}] {turn.role_title}"]
    for tool in turn.tool_calls:
        state = "ok" if tool.ok else "error"
        api = f" {tool.api}" if tool.api else ""
        lines.append(f"  tool {tool.name}{api} [{state}] {tool.summary}")
        for warning in tool.warnings:
            lines.append(f"  tool warning: {warning}")
    lines.append(f"  {turn.summary}")
    if turn.artifact_id:
        lines.append(f"  artifact {turn.artifact_id}")
    if turn.error:
        lines.append(f"  error: {turn.error}")
    if turn.quality is not None:
        lines.append(
            f"  quality met={str(turn.quality.met).lower()} "
            f"blocking_gaps={len(turn.quality.blocking_gaps)}"
        )
    for warning in turn.warnings:
        lines.append(f"  warning: {warning}")
    return "\n".join(lines)


def format_run(record: RunRecord) -> str:
    lines = [
        f"team: {record.team}",
        f"goal: {record.goal}",
        f"model: {record.model}",
        f"image_model: {record.image_model}",
        f"source: {record.source}",
    ]
    if record.source_note:
        lines.append(f"note: {record.source_note}")
    for round_turns in record.rounds:
        if not round_turns:
            continue
        lines.append("")
        lines.append(f"== round {round_turns[0].round_index} ==")
        for turn in round_turns:
            lines.append(format_turn(turn))
    lines.append("")
    lines.append(format_summary(record))
    return "\n".join(lines)


def format_summary(record: RunRecord) -> str:
    """The block printed when a run stops, including whether it can be continued."""
    lines = [
        f"stop: {record.stop_reason}",
        f"quality_bar_met: {str(record.quality_bar_met).lower()}",
        f"rounds: {len(record.rounds)}/{record.max_rounds}",
    ]
    if record.deliverable_artifact_id:
        lines.append(f"deliverable: {record.deliverable_artifact_id}")
    else:
        lines.append("deliverable: (none)")
    if record.stop_reason in {"model_error", "interrupted"}:
        lines.append("continue: python -m grok_workbench run --resume --out <directory> --team <team file>")
    for warning in record.warnings:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
