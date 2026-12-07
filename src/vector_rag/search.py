"""Hybrid retrieval: FTS5 keyword search and vector cosine, fused with RRF.

Reciprocal Rank Fusion is used instead of score normalisation because the two
signals are not comparable — BM25 is unbounded and cosine is bounded, and naively
summing them lets whichever has the larger range dominate. RRF only uses rank.

The vector pass is optional: with no embeddings, or with a provider that cannot
answer, search degrades to keyword-only rather than failing.
"""

from __future__ import annotations

import math
import re
import sqlite3
from typing import Any

from .config import namespace_path
from .embed import Embedder, from_blob
from .store import connect

_TOKEN = re.compile(r"[a-z0-9]{2,}")


def _terms(query: str, limit: int = 12) -> list[str]:
    return _TOKEN.findall(str(query).lower())[:limit]


def _fts(
    con: sqlite3.Connection, query: str, *, limit: int, collection: str | None
) -> list[sqlite3.Row]:
    terms = _terms(query)
    if not terms:
        return []
    match = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
    sql = (
        "SELECT d.id, d.source, d.title, d.text, d.collection, fts.rank "
        "FROM fts JOIN documents d ON d.rowid = fts.rowid WHERE fts MATCH ?"
    )
    params: list[Any] = [match]
    if collection:
        sql += " AND d.collection = ?"
        params.append(collection)
    sql += " ORDER BY fts.rank LIMIT ?"
    params.append(limit * 6)
    return con.execute(sql, params).fetchall()


def _vector(
    con: sqlite3.Connection,
    query_vector: list[float],
    *,
    model: str,
    limit: int,
    collection: str | None,
) -> list[sqlite3.Row]:
    sql = (
        "SELECT d.id, d.source, d.title, d.text, d.collection, e.dim, e.vector "
        "FROM embeddings e JOIN documents d ON d.id = e.document_id WHERE e.model = ?"
    )
    params: list[Any] = [model]
    if collection:
        sql += " AND d.collection = ?"
        params.append(collection)
    rows = con.execute(sql, params).fetchall()

    query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1e-9
    scored: list[tuple[float, sqlite3.Row]] = []
    for row in rows:
        if int(row["dim"]) != len(query_vector):
            continue
        vector = from_blob(row["vector"])
        dot = 0.0
        norm = 0.0
        for a, b in zip(query_vector, vector):
            dot += a * b
            norm += b * b
        score = dot / (query_norm * (math.sqrt(norm) or 1e-9))
        scored.append((score, row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in scored[:limit]]


def search(
    namespace: str,
    query: str,
    *,
    embedder: Embedder | None = None,
    limit: int = 5,
    collection: str | None = None,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Return the best chunks for `query`, fusing keyword and vector ranks."""
    con = connect(namespace)
    try:
        keyword = _fts(con, query, limit=limit, collection=collection)
        vector: list[sqlite3.Row] = []
        if embedder is not None:
            try:
                query_vector = embedder.embed([query])[0]
                vector = _vector(
                    con,
                    query_vector,
                    model=embedder.name,
                    limit=limit,
                    collection=collection,
                )
            except Exception:  # noqa: BLE001 - vector path is optional at query time
                vector = []

        fused: dict[str, dict[str, Any]] = {}
        for rank, row in enumerate(keyword):
            item = fused.setdefault(
                row["id"],
                {
                    "id": row["id"],
                    "source": row["source"],
                    "title": row["title"],
                    "text": row["text"],
                    "collection": row["collection"],
                    "keyword_rank": rank + 1,
                    "vector_rank": None,
                    "score": 0.0,
                },
            )
            item["score"] += 1.0 / (rrf_k + rank)
        for rank, row in enumerate(vector):
            item = fused.setdefault(
                row["id"],
                {
                    "id": row["id"],
                    "source": row["source"],
                    "title": row["title"],
                    "text": row["text"],
                    "collection": row["collection"],
                    "keyword_rank": None,
                    "vector_rank": rank + 1,
                    "score": 0.0,
                },
            )
            item["score"] += 1.0 / (rrf_k + rank)
            item["vector_rank"] = rank + 1

        ranked = sorted(fused.values(), key=lambda row: row["score"], reverse=True)
        for item in ranked[:limit]:
            text = str(item["text"] or "")
            item["snippet"] = " ".join(text.split())[:320]
        return ranked[:limit]
    finally:
        con.close()


def stats(namespace: str) -> dict[str, Any]:
    con = connect(namespace)
    try:
        from .store import stats as _stats

        return {**_stats(con), "namespace": namespace, "path": str(namespace_path(namespace))}
    finally:
        con.close()
