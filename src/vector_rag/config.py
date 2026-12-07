"""Where the stores live and how they are namespaced.

One SQLite file per namespace. A harness can keep `project-a` and `project-b`
apart, or put everything in `default`; nothing is shared across files, so a
namespace can be deleted or copied without touching the others.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_DEFAULT_HOME = Path.home() / ".vector-rag"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def home() -> Path:
    """Root data directory. Override with VECTOR_RAG_HOME."""
    root = Path(os.environ.get("VECTOR_RAG_HOME") or _DEFAULT_HOME).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_name(name: str, *, fallback: str = "default") -> str:
    """A namespace that cannot escape the data directory."""
    cleaned = _SAFE.sub("-", str(name or "").strip()).strip("-._")
    return cleaned[:64] or fallback


def namespace_path(namespace: str) -> Path:
    directory = home() / "namespaces"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{safe_name(namespace)}.db"


def list_namespaces() -> list[str]:
    directory = home() / "namespaces"
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.db"))
