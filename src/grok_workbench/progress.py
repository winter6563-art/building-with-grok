"""Live progress for a role turn.

The saved record is still the finished response. These events only keep the
terminal from sitting still while ``chat.stream()`` is in flight.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass

_HANDLER: ContextVar[Callable[["StreamEvent"], None] | None] = ContextVar(
    "grok_workbench_progress",
    default=None,
)


@dataclass(frozen=True)
class StreamEvent:
    """One piece of progress from a streaming call.

    kind is ``start`` (a call began), ``reasoning``, ``content``, ``tool``,
    or ``status`` (a unary step such as image generation).
    """

    kind: str
    text: str


def install_progress(handler: Callable[[StreamEvent], None]) -> Token:
    return _HANDLER.set(handler)


def reset_progress(token: Token) -> None:
    _HANDLER.reset(token)


def current_progress() -> Callable[[StreamEvent], None] | None:
    return _HANDLER.get()


def notify(event: StreamEvent) -> None:
    handler = _HANDLER.get()
    if handler is not None:
        handler(event)


def stream_label(purpose: str, server_tools: tuple[str, ...]) -> str:
    """Short label for the line printed when a call starts."""
    if server_tools:
        return server_tools[0].replace("_", " ")
    parts = purpose.split(":")
    if len(parts) >= 4 and parts[0] == "role":
        return f"{parts[1]} {parts[-1]}"
    return purpose or "model"


class TurnProgress:
    """Render stream events as lines plus optional raw text."""

    def __init__(self, sink: Callable[[str], None], stream: Callable[[str], None] | None = None) -> None:
        self._sink = sink
        self._stream = stream
        self._line_open = False
        self._saw_reasoning = False
        self._noted_content = False
        self._tools: set[str] = set()

    def __call__(self, event: StreamEvent) -> None:
        if event.kind == "start":
            self._break()
            self._saw_reasoning = False
            self._noted_content = False
            self._tools.clear()
            self._sink(f"  {event.text}…")
        elif event.kind == "reasoning":
            if event.text and not self._saw_reasoning:
                self._break()
                self._sink("  thinking…")
                self._saw_reasoning = True
        elif event.kind == "tool":
            name = event.text.strip()
            if name and name not in self._tools:
                self._tools.add(name)
                self._break()
                self._sink(f"  server tool {name}")
        elif event.kind == "status":
            if event.text:
                self._break()
                self._sink(f"  {event.text}")
        elif event.kind == "content" and event.text:
            if self._stream is not None:
                self._stream(event.text)
                self._line_open = True
            elif not self._noted_content:
                self._break()
                self._sink("  writing…")
                self._noted_content = True

    def finish(self) -> None:
        self._break()

    def _break(self) -> None:
        if self._line_open and self._stream is not None:
            self._stream("\n")
            self._line_open = False
