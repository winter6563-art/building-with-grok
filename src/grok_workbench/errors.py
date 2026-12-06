"""Errors that are safe to show on the command line."""

from __future__ import annotations


class GrokWorkbenchError(Exception):
    """Base error for expected failures."""


class ConfigError(GrokWorkbenchError):
    """A team file is missing or invalid."""


class ModelError(GrokWorkbenchError):
    """The xAI API, or a stand-in backend, failed a call."""


def redact(text: str, secret: str | None) -> str:
    """Remove an API key from text that might be printed."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned[:1200]
