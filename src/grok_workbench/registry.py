"""Dispatch a role's tool call to an official implementation."""

from __future__ import annotations

from typing import Any, Protocol

from grok_workbench.config import RoleConfig
from grok_workbench.errors import redact
from grok_workbench.protocol import ToolCall
from grok_workbench.records import ToolResult
from grok_workbench.workspace import Workspace


class Tool(Protocol):
    name: str
    api: str
    description: str
    parameters: dict[str, Any]

    def spec(self) -> dict[str, Any]:
        """JSON catalog entry shown to the role."""

    def execute(
        self,
        arguments: dict[str, Any],
        *,
        workspace: Workspace,
        role_id: str,
        round_index: int,
    ) -> ToolResult:
        """Run the tool and write any files into the workspace."""


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def specs_for(self, names: tuple[str, ...]) -> list[dict[str, Any]]:
        return [self._tools[name].spec() for name in names if name in self._tools]

    def dispatch(
        self,
        call: ToolCall,
        *,
        role: RoleConfig,
        workspace: Workspace,
        round_index: int,
    ) -> ToolResult:
        arguments = dict(call.arguments)
        tool = self._tools.get(call.name)
        if tool is None:
            return _rejected(
                call.name,
                "",
                arguments,
                f"Unknown tool {call.name!r}.",
            )
        if call.name not in role.tools:
            return _rejected(
                call.name,
                tool.api,
                arguments,
                f"Role {role.id} is not allowed to call {call.name}.",
            )
        try:
            return tool.execute(
                arguments,
                workspace=workspace,
                role_id=role.id,
                round_index=round_index,
            )
        except Exception as exc:
            return _rejected(
                call.name,
                tool.api,
                arguments,
                redact(f"Tool failed: {type(exc).__name__}: {exc}", None, limit=500),
            )


def _rejected(name: str, api: str, arguments: dict[str, Any], message: str) -> ToolResult:
    return ToolResult(
        name=name,
        api=api,
        arguments=arguments,
        ok=False,
        summary=message[:180],
        content="",
        error=message,
    )
