"""Shared files the roles read and write during a run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from grok_workbench.records import Artifact

_PER_ARTIFACT_CHARS = 8000
_TOTAL_CONTEXT_CHARS = 36000
_MIME_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}


def sniff_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "item"


class Workspace:
    """A directory of documents, notes, and images plus an in-memory index."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts: list[Artifact] = []
        self._by_id: dict[str, Artifact] = {}
        self._used_ids: set[str] = set()

    def adopt(self, artifacts: list[Artifact]) -> list[str]:
        """Index artifacts that are already on disk. Returns paths that are missing."""
        missing: list[str] = []
        for artifact in artifacts:
            path = self.root / artifact.path
            if not path.is_file():
                missing.append(artifact.path)
                continue
            if artifact.id in self._by_id:
                continue
            self._used_ids.add(artifact.id)
            self._remember(artifact)
        return missing

    def unique_id(self, *parts: str) -> str:
        stem = "-".join(slugify(part) for part in parts if part)
        candidate = stem or "artifact"
        number = 2
        while candidate in self._used_ids:
            candidate = f"{stem}-{number}"
            number += 1
        self._used_ids.add(candidate)
        return candidate

    def get(self, artifact_id: str) -> Artifact | None:
        return self._by_id.get(artifact_id)

    def latest(self, kind: str) -> Artifact | None:
        found = [artifact for artifact in self.artifacts if artifact.kind == kind]
        return found[-1] if found else None

    def read_bytes(self, artifact_id: str) -> bytes:
        artifact = self._require(artifact_id)
        return (self.root / artifact.path).read_bytes()

    def read_text(self, artifact_id: str) -> str:
        artifact = self._require(artifact_id)
        return (self.root / artifact.path).read_text(encoding="utf-8")

    def write_document(
        self,
        *,
        role_id: str,
        round_index: int,
        title: str,
        body: str,
        stem_parts: tuple[str, ...],
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        return self._write_markdown(
            kind="document",
            folder="docs",
            role_id=role_id,
            round_index=round_index,
            title=title,
            body=body,
            stem_parts=stem_parts,
            metadata=metadata,
        )

    def write_note(
        self,
        *,
        role_id: str,
        round_index: int,
        title: str,
        body: str,
        stem_parts: tuple[str, ...],
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        return self._write_markdown(
            kind="note",
            folder="notes",
            role_id=role_id,
            round_index=round_index,
            title=title,
            body=body,
            stem_parts=stem_parts,
            metadata=metadata,
        )

    def write_image(
        self,
        *,
        role_id: str,
        round_index: int,
        title: str,
        data: bytes,
        mime_type: str,
        stem_parts: tuple[str, ...],
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        artifact_id = self.unique_id(*stem_parts)
        extension = _MIME_EXTENSIONS.get(mime_type, "bin")
        relative = f"images/{artifact_id}.{extension}"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return self._remember(
            Artifact(
                id=artifact_id,
                role_id=role_id,
                round_index=round_index,
                kind="image",
                title=title,
                path=relative,
                media_type=mime_type,
                metadata=dict(metadata or {}),
            )
        )

    def render_for_prompt(self) -> str:
        if not self.artifacts:
            return "(empty)"
        blocks: list[str] = []
        used = 0
        for artifact in self.artifacts:
            block = self._render_artifact(artifact)
            if used + len(block) > _TOTAL_CONTEXT_CHARS:
                blocks.append("[later artifacts omitted from the prompt; they remain on disk]")
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    def _render_artifact(self, artifact: Artifact) -> str:
        run_path = f"workspace/{artifact.path}"
        header = (
            f"### {artifact.id} — {artifact.title}\n"
            f"kind: {artifact.kind} | role: {artifact.role_id} | round: {artifact.round_index}\n"
            f"path: {run_path}"
        )
        if artifact.kind == "image":
            prompt = str(artifact.metadata.get("prompt", ""))
            prompt_line = f"\nprompt: {prompt}" if prompt else ""
            return f"{header}\nmedia_type: {artifact.media_type}{prompt_line}"
        text = self.read_text(artifact.id).strip()
        if len(text) > _PER_ARTIFACT_CHARS:
            text = text[:_PER_ARTIFACT_CHARS].rstrip() + "\n[truncated]"
        return f"{header}\n\n{text}"

    def _write_markdown(
        self,
        *,
        kind: str,
        folder: str,
        role_id: str,
        round_index: int,
        title: str,
        body: str,
        stem_parts: tuple[str, ...],
        metadata: dict[str, Any] | None,
    ) -> Artifact:
        artifact_id = self.unique_id(*stem_parts)
        relative = f"{folder}/{artifact_id}.md"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        text = body if body.endswith("\n") else body + "\n"
        path.write_text(text, encoding="utf-8")
        return self._remember(
            Artifact(
                id=artifact_id,
                role_id=role_id,
                round_index=round_index,
                kind=kind,
                title=title,
                path=relative,
                media_type="text/markdown",
                metadata=dict(metadata or {}),
            )
        )

    def _remember(self, artifact: Artifact) -> Artifact:
        self.artifacts.append(artifact)
        self._by_id[artifact.id] = artifact
        return artifact

    def _require(self, artifact_id: str) -> Artifact:
        artifact = self.get(artifact_id)
        if artifact is None:
            raise KeyError(artifact_id)
        return artifact
