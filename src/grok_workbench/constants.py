"""Shared limits that match the official xAI SDK."""

from __future__ import annotations

KNOWN_TOOLS: tuple[str, ...] = (
    "web_search",
    "x_search",
    "code_execution",
    "image_generation",
    "image_understanding",
)

ROLE_KINDS: frozenset[str] = frozenset(
    {"planner", "researcher", "critic", "synthesizer", "custom"}
)

REASONING_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high", "xhigh"})

ASPECT_RATIOS: frozenset[str] = frozenset(
    {
        "1:1",
        "3:4",
        "4:3",
        "9:16",
        "16:9",
        "2:3",
        "3:2",
        "9:19.5",
        "19.5:9",
        "9:20",
        "20:9",
        "1:2",
        "2:1",
    }
)

RESOLUTIONS: frozenset[str] = frozenset({"1k", "2k"})
QUALITIES: frozenset[str] = frozenset({"low", "medium"})
IMAGE_DETAILS: frozenset[str] = frozenset({"auto", "low", "high"})

# usage.ServerSideTool names, with or without the SERVER_SIDE_TOOL_ prefix.
USAGE_TOKENS: dict[str, str] = {
    "web_search": "WEB_SEARCH",
    "x_search": "X_SEARCH",
    "code_execution": "CODE_EXECUTION",
}

MAX_TOOL_CALLS = 6
MAX_DOMAINS = 5
MAX_HANDLES = 10
MAX_QUERY_CHARS = 2000
MAX_PROMPT_CHARS = 4000
MAX_IMAGE_BYTES = 10 * 1024 * 1024
