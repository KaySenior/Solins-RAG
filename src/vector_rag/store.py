"""SQLite schema and the small set of operations the rest of the package needs.

Documents are chunks. A long file becomes many rows sharing a `source`, which
keeps retrieval precise without a second join table. Keyword search is FTS5 and
is written in the same transaction as the document, so the two never drift.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from .config import namespace_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY,
  collection TEXT NOT NULL DEFAULT 'default',
  source TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  text TEXT NOT NULL,
  meta TEXT NOT NULL DEFAULT '{}',
  sha256 TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_collection ON documents(collection);
CREATE INDEX IF NOT EXISTS documents_source ON documents(source);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(title, text);
CREATE TABLE IF NOT EXISTS embeddings(
  document_id TEXT NOT NULL,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vector BLOB NOT NULL,
  PRIMARY KEY(document_id, model)
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def connect(namespace: str) -> sqlite3.Connection:
    """Open (and migrate) one namespace.

    WAL plus a busy timeout: a harness may index while another process searches.
    """
    path: Path = namespace_path(namespace)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=15.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    with contextlib.suppress(sqlite3.DatabaseError):
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA busy_timeout=15000")
    return con


def document_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}\x00{index}\x00{text}".encode()).hexdigest()
    return digest[:24]


def add_document(
    con: sqlite3.Connection,
    *,
    doc_id: str,
    source: str,
    text: str,
    title: str = "",
    collection: str = "default",
    meta: dict[str, Any] | None = None,
) -> bool:
    """Insert one chunk. Returns False when the id already exists."""
    if con.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
        return False
    sha = hashlib.sha256(text.encode()).hexdigest()
    con.execute(
        "INSERT INTO documents(id, collection, source, title, text, meta, sha256, created_at)"
        " VALUES(?,?,?,?,?,?,?,?)",
        (doc_id, collection, source, title, text, json.dumps(meta or {}), sha, _now()),
    )
    rowid = con.execute("SELECT rowid FROM documents WHERE id=?", (doc_id,)).fetchone()[0]
    con.execute("INSERT INTO fts(rowid, title, text) VALUES(?,?,?)", (rowid, title, text))
    return True


def delete_source(con: sqlite3.Connection, source: str) -> int:
    rows = con.execute("SELECT id, rowid FROM documents WHERE source=?", (source,)).fetchall()
    for row in rows:
        con.execute("DELETE FROM fts WHERE rowid=?", (row["rowid"],))
        con.execute("DELETE FROM embeddings WHERE document_id=?", (row["id"],))
        con.execute("DELETE FROM documents WHERE id=?", (row["id"],))
    return len(rows)


def put_embedding(
    con: sqlite3.Connection, doc_id: str, model: str, vector: Iterable[float]
) -> None:
    values = [float(v) for v in vector]
    import array

    blob = array.array("f", values).tobytes()
    con.execute(
        "INSERT OR REPLACE INTO embeddings(document_id, model, dim, vector) VALUES(?,?,?,?)",
        (doc_id, model, len(values), blob),
    )


def missing_embeddings(con: sqlite3.Connection, model: str, limit: int = 256) -> list[sqlite3.Row]:
    return con.execute(
        "SELECT d.id, d.title, d.text FROM documents d"
        " LEFT JOIN embeddings e ON e.document_id=d.id AND e.model=?"
        " WHERE e.document_id IS NULL LIMIT ?",
        (model, limit),
    ).fetchall()


def stats(con: sqlite3.Connection) -> dict[str, Any]:
    documents = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    sources = con.execute("SELECT COUNT(DISTINCT source) FROM documents").fetchone()[0]
    collections = {
        str(row["collection"]): row["n"]
        for row in con.execute(
            "SELECT collection, COUNT(*) AS n FROM documents GROUP BY collection"
        ).fetchall()
    }
    models = {
        str(row["model"]): row["n"]
        for row in con.execute(
            "SELECT model, COUNT(*) AS n FROM embeddings GROUP BY model"
        ).fetchall()
    }
    return {
        "documents": documents,
        "sources": sources,
        "collections": collections,
        "embeddings": models,
    }
