"""Minimal MCP server over stdio.

Both OpenCode and omp speak MCP, so this is the least-friction way to bolt the
retrieval onto a harness without it importing Python. Transport is
newline-delimited JSON-RPC 2.0, the stdio convention MCP uses.

The handler is a pure function so it can be unit-tested without a subprocess.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from .config import list_namespaces
from .embed import get_embedder
from .ingest import add_text, embed_pending
from .search import search, stats

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "vector-rag", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "rag_search",
        "description": (
            "Search the local vector + keyword index. Returns ranked chunks with "
            "source, snippet and both ranks. Safe to call on every task."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "namespace": {"type": "string", "default": "default"},
                "collection": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
                "keyword_only": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "rag_add",
        "description": (
            "Index a piece of text (a note, a decision, a document) so later tasks "
            "can retrieve it. Re-adding the same source replaces it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "source": {"type": "string", "default": "manual"},
                "namespace": {"type": "string", "default": "default"},
                "collection": {"type": "string", "default": "default"},
                "title": {"type": "string"},
                "embed": {"type": "boolean", "default": True},
            },
            "required": ["text"],
        },
    },
    {
        "name": "rag_stats",
        "description": "Counts for one namespace: documents, sources, collections, embeddings.",
        "inputSchema": {
            "type": "object",
            "properties": {"namespace": {"type": "string", "default": "default"}},
        },
    },
    {
        "name": "rag_namespaces",
        "description": "List the namespaces that exist on this machine.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    namespace = str(arguments.get("namespace") or "default")
    if name == "rag_search":
        keyword_only = bool(arguments.get("keyword_only"))
        embedder = None if keyword_only else get_embedder(arguments.get("embedder") or None)
        hits = search(
            namespace,
            str(arguments.get("query") or ""),
            embedder=embedder,
            limit=int(arguments.get("limit") or 5),
            collection=arguments.get("collection") or None,
        )
        return {"results": hits, "namespace": namespace}
    if name == "rag_add":
        result = add_text(
            str(arguments.get("text") or ""),
            namespace=namespace,
            collection=str(arguments.get("collection") or "default"),
            source=str(arguments.get("source") or "manual"),
            title=str(arguments.get("title") or ""),
        )
        if arguments.get("embed", True):
            result["embedded"] = embed_pending(namespace, get_embedder())
        return result
    if name == "rag_stats":
        return stats(namespace)
    if name == "rag_namespaces":
        return {"namespaces": list_namespaces()}
    raise ValueError(f"unknown tool: {name}")


def handle(request: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC request in, one response out (or None for notifications)."""
    method = str(request.get("method") or "")
    request_id = request.get("id")
    is_notification = "id" not in request

    def ok(result: Any) -> dict[str, Any] | None:
        return None if is_notification else {"jsonrpc": "2.0", "id": request_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any] | None:
        return None if is_notification else {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    try:
        if method == "initialize":
            return ok(
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                }
            )
        if method in {"notifications/initialized", "initialized"}:
            return None
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        if method == "tools/call":
            params = request.get("params") or {}
            name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return err(-32602, "arguments must be an object")
            result = _call_tool(name, arguments)
            return ok(
                {
                    "content": [
                        {"type": "text", "text": json.dumps(result, indent=2, default=str)}
                    ],
                    "isError": False,
                }
            )
        return err(-32601, f"method not found: {method}")
    except Exception as exc:  # noqa: BLE001 - a tool error must not kill the server
        return err(-32000, f"{type(exc).__name__}: {exc}")


def serve(stdin=None, stdout=None) -> None:
    """Read newline-delimited JSON-RPC from stdin until EOF."""
    source = stdin or sys.stdin
    sink = stdout or sys.stdout
    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            sink.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}) + "\n")
            sink.flush()
            continue
        response = handle(request if isinstance(request, dict) else {})
        if response is not None:
            sink.write(json.dumps(response, default=str) + "\n")
            sink.flush()


if __name__ == "__main__":
    serve()
