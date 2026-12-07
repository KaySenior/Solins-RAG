"""Turn files into chunks and index them.

Chunking is fixed-window with overlap. It is intentionally simple: a harness
bolting this on wants predictable behaviour and no model-specific chunker, and
overlap is enough to stop an answer being cut in half at a boundary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import sqlite3

from .store import add_document, connect, delete_source, document_id

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".log", ".csv"}


def chunk_text(text: str, *, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping windows on whitespace boundaries."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            # Do not end mid-word: back up to the last space in the window.
            space = cleaned.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def _record_text(row: dict[str, Any], text_field: str) -> str:
    """The body of a JSON record, honouring a caller-supplied field name."""
    if text_field:
        return str(row.get(text_field) or "")
    for key in ("text", "body", "content", "vulnerability_information", "description"):
        value = row.get(key)
        if value:
            return str(value)
    return ""


def _records_from_file(
    path: Path, *, text_field: str = "", title_field: str = ""
) -> Iterable[dict[str, Any]]:
    """Yield {text, title, source} records from one file."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    text = _record_text(row, text_field)
                    if text:
                        yield {
                            "text": text,
                            "title": str(row.get(title_field or "title") or ""),
                            "source": f"{path}#{row.get('id') or ''}".rstrip("#"),
                        }
                elif isinstance(row, str):
                    yield {"text": row, "title": "", "source": str(path)}
        return
    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return
        rows = payload if isinstance(payload, list) else payload.get("items") if isinstance(payload, dict) else []
        for index, row in enumerate(rows or []):
            if isinstance(row, dict):
                text = _record_text(row, text_field)
                if text:
                    yield {
                        "text": text,
                        "title": str(row.get(title_field or "title") or ""),
                        "source": f"{path}#{index}",
                    }
        return
    if suffix in TEXT_SUFFIXES or suffix == "":
        try:
            yield {"text": path.read_text(encoding="utf-8", errors="replace"), "title": path.stem, "source": str(path)}
        except OSError:
            return


def ingest_path(
    path: str | Path,
    *,
    namespace: str = "default",
    collection: str = "default",
    replace: bool = True,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    text_field: str = "",
    title_field: str = "",
) -> dict[str, Any]:
    """Index a file or directory tree. Returns counts."""
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(str(root))
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    con: sqlite3.Connection = connect(namespace)
    added = 0
    skipped = 0
    sources = 0
    try:
        for file in files:
            if file.suffix.lower() in {".pyc", ".so", ".dylib", ".png", ".jpg", ".zip", ".parquet"}:
                continue
            for record in _records_from_file(
                file, text_field=text_field, title_field=title_field
            ):
                if replace:
                    delete_source(con, str(record["source"]))
                chunks = chunk_text(record["text"], size=chunk_size, overlap=chunk_overlap)
                for index, chunk in enumerate(chunks):
                    ok = add_document(
                        con,
                        doc_id=document_id(str(record["source"]), index, chunk),
                        source=str(record["source"]),
                        text=chunk,
                        title=str(record.get("title") or ""),
                        collection=collection,
                    )
                    if ok:
                        added += 1
                    else:
                        skipped += 1
                sources += 1
        con.commit()
    finally:
        con.close()
    return {"files": len(files), "sources": sources, "chunks_added": added, "duplicates": skipped}


def add_text(
    text: str,
    *,
    namespace: str = "default",
    collection: str = "default",
    source: str = "manual",
    title: str = "",
) -> dict[str, Any]:
    """Index a single string (one harness event, one note, one document)."""
    con = connect(namespace)
    added = 0
    try:
        delete_source(con, source)
        for index, chunk in enumerate(chunk_text(text)):
            if add_document(
                con,
                doc_id=document_id(source, index, chunk),
                source=source,
                text=chunk,
                title=title,
                collection=collection,
            ):
                added += 1
        con.commit()
    finally:
        con.close()
    return {"source": source, "chunks_added": added}


def embed_pending(namespace: str, embedder, *, batch: int = 128) -> int:
    """Embed documents that have no vector for this embedder's model."""
    from .store import missing_embeddings, put_embedding

    total = 0
    con = connect(namespace)
    try:
        while True:
            rows = missing_embeddings(con, embedder.name, limit=batch)
            if not rows:
                break
            texts = [f"{row['title']}\n{row['text']}" if row["title"] else row["text"] for row in rows]
            vectors = embedder.embed(texts)
            for row, vector in zip(rows, vectors):
                put_embedding(con, row["id"], embedder.name, vector)
                total += 1
            con.commit()
    finally:
        con.close()
    return total
