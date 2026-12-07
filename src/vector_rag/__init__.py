"""Public API.

    from vector_rag import ingest_path, search, get_embedder

    ingest_path("./notes", namespace="project-a")
    hits = search("project-a", "why does the retry loop spin", embedder=get_embedder())

Nothing here imports a harness. The same functions back the CLI and the MCP
server, so behaviour is identical whichever way a harness reaches it.
"""

from __future__ import annotations

from .config import home, list_namespaces, namespace_path
from .embed import CloudflareEmbedder, HashEmbedder, OpenAIEmbedder, get_embedder
from .ingest import add_text, chunk_text, embed_pending, ingest_path
from .sanitize import redact, validate_abstract
from .search import search, stats
from .store import connect

__all__ = [
    "CloudflareEmbedder",
    "HashEmbedder",
    "OpenAIEmbedder",
    "add_text",
    "chunk_text",
    "connect",
    "embed_pending",
    "get_embedder",
    "home",
    "ingest_path",
    "list_namespaces",
    "namespace_path",
    "redact",
    "search",
    "stats",
    "validate_abstract",
]

__version__ = "0.1.0"
