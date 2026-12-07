"""Errors that are safe to show on the command line."""

from __future__ import annotations

import re

_DATA_URL = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+")


class GrokWorkbenchError(Exception):
    """Base error for expected failures."""


class ConfigError(GrokWorkbenchError):
    """A team file is missing or invalid."""


class ModelError(GrokWorkbenchError):
    """The xAI API, or a stand-in backend, failed a call."""


class RunAlreadyComplete(GrokWorkbenchError):
    """A resume was asked for a run that already finished."""

    def __init__(self, stop_reason: str) -> None:
        self.stop_reason = stop_reason
        super().__init__(
            f"This run already finished ({stop_reason}). Pass --force to start over in this directory."
        )


def redact(text: str, secret: str | None, *, limit: int = 1200) -> str:
    """Remove an API key and image payloads from text that might be printed or saved."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[redacted]")
    cleaned = _DATA_URL.sub("data:image;base64,[redacted]", cleaned)
    return cleaned[:limit]
