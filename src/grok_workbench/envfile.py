"""Load KEY=VALUE lines into a mapping without printing values."""

from __future__ import annotations

import re
from pathlib import Path

from grok_workbench.errors import ConfigError

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_BYTES = 64 * 1024


def load_env_file(path: Path, environ: dict[str, str]) -> list[str]:
    """Set variables that are not already in ``environ``.

    Returns the keys that were set. Existing variables win, so a shell export
    is not overwritten by a file. Values are never logged.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"Env file not found: {file_path}")
    raw = file_path.read_bytes()
    if len(raw) > _MAX_BYTES:
        raise ConfigError(f"Env file is larger than {_MAX_BYTES} bytes: {file_path}")
    if b"\x00" in raw:
        raise ConfigError(f"Env file is not a text file: {file_path}")
    set_keys: list[str] = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].strip()
        if "=" not in stripped:
            raise ConfigError(f"{file_path}:{line_number}: expected KEY=VALUE.")
        key, value = stripped.split("=", 1)
        key = key.strip()
        if not _KEY.fullmatch(key):
            raise ConfigError(f"{file_path}:{line_number}: invalid variable name.")
        value = _unquote(value.strip())
        if key not in environ:
            environ[key] = value
            set_keys.append(key)
    return set_keys


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value
