"""Helpers shared across test modules."""

from __future__ import annotations

from pathlib import Path


def norm_ws(text: str) -> str:
    return " ".join(text.split())


def write_corpus(root: Path, docs: dict[str, str | bytes]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, body in docs.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(body, bytes):
            path.write_bytes(body)
        else:
            path.write_text(body, encoding="utf-8")
    return root
