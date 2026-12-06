"""Prompts shared by every team. Role files add the job-specific instructions."""

from __future__ import annotations

import json

from grok_workbench.config import RoleConfig, TeamConfig
from grok_workbench.records import ToolResult

_KIND_GUIDANCE = {
    "planner": (
        "Turn the goal into an ordered task list the other roles can finish. "
        "Do not write the final deliverable."
    ),
    "researcher": (
        "Draft from the workspace and from tool results. "
        "Keep sourced claims separate from decisions the team is making."
    ),
    "critic": (
        "Find gaps, contradictions, and parts of the goal that are still missing. "
        "Do not rewrite the deliverable."
    ),
    "synthesizer": (
        "Write the deliverable from the workspace. "
        "Reference artifact paths. Do not add sources that are not already in the workspace."
    ),
}

_OUTPUT_CONTRACT = """\
Respond with one JSON object and no markdown fence. Use these keys:
{"summary": "one sentence for the log", "title": "short artifact title", "body": "markdown the team will read", "tool_calls": [{"name": "tool_name", "arguments": {}}], "quality": null}
body is a markdown string. Mention files as workspace/<path> using the path from the workspace listing.
If you do not need a tool, set tool_calls to an empty list.
Only request tools from the catalog below. Calls outside that list are rejected.
"""

_QUALITY_CONTRACT = """\
You set the quality bar. quality must be an object:
{"met": false, "blocking_gaps": ["what still blocks a finished deliverable"], "notes": ["optional non-blocking comments"]}
Set met to true only when blocking_gaps is empty and the goal's required parts are present in the workspace.
"""


def role_system(role: RoleConfig, team: TeamConfig, specs: list[dict]) -> str:
    parts = [role.system.strip()]
    guidance = _KIND_GUIDANCE.get(role.kind, "")
    if guidance:
        parts.append(guidance)
    parts.append(_OUTPUT_CONTRACT.strip())
    if team.quality_bar is not None and team.quality_bar.role == role.id:
        parts.append(_QUALITY_CONTRACT.strip())
    else:
        parts.append("Set quality to null. Another role decides the quality bar.")
    if specs:
        rendered = [json.dumps(spec, ensure_ascii=False, separators=(",", ":")) for spec in specs]
        parts.append("Tool catalog:\n" + "\n".join(rendered))
    else:
        parts.append("You have no tools on this turn. Set tool_calls to [].")
    return "\n\n".join(part for part in parts if part)


def role_user(
    *,
    goal: str,
    team: TeamConfig,
    role: RoleConfig,
    round_index: int,
    context: str,
    prior_tools: list[ToolResult] | None = None,
    allow_more_tools: bool = False,
) -> str:
    lines = [
        f"Goal:\n{goal.strip()}",
        f"Round {round_index} of {team.max_rounds}.",
        f"Your role id is {role.id} ({role.title}).",
        "",
        "Shared workspace:",
        context or "(empty)",
    ]
    if prior_tools is None:
        lines.append(
            "\nWrite your turn. Request a tool only when the workspace does not already answer the question."
        )
        return "\n".join(lines)
    lines.append("\nTool results from this turn:")
    if not prior_tools:
        lines.append("(none)")
    for result in prior_tools:
        lines.append(_format_tool(result))
    if allow_more_tools:
        lines.append(
            "\nYou may request one more tool batch if a result is unusable. "
            "Otherwise set tool_calls to [] and fold the results into body."
        )
    else:
        lines.append("\nThis is the revision. Set tool_calls to []. Fold the results into body.")
    return "\n".join(lines)


def _format_tool(result: ToolResult) -> str:
    state = "ok" if result.ok else "error"
    lines = [
        f"--- tool {result.name} [{state}] ---",
        f"summary: {result.summary}",
    ]
    if result.artifact_ids:
        lines.append("artifact_ids: " + ", ".join(result.artifact_ids))
    if result.citations:
        lines.append("citations: " + ", ".join(result.citations))
    if result.error:
        lines.append(f"error: {result.error}")
    content = result.content.strip()
    if len(content) > 6000:
        content = content[:6000].rstrip() + "\n[truncated]"
    if content:
        lines.append(content)
    return "\n".join(lines)
