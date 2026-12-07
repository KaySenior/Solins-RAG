"""Command line interface: ingest, search, stats, embed, and the MCP server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .config import home, list_namespaces
from .embed import get_embedder
from .ingest import add_text, embed_pending, ingest_path
from .search import search, stats


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vector-rag",
        description="Standalone local vector + keyword retrieval.",
    )
    parser.add_argument("--home", help="override the data directory (default ~/.vector-rag)")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="index files or a directory")
    ingest.add_argument("path")
    ingest.add_argument("--namespace", default="default")
    ingest.add_argument("--collection", default="default")
    ingest.add_argument("--no-replace", action="store_true", help="skip re-indexing sources already stored")
    ingest.add_argument("--embed", action="store_true", help="embed after ingesting")
    ingest.add_argument("--embedder", default="")
    ingest.add_argument("--chunk-size", type=int, default=0)
    ingest.add_argument("--text-field", default="", help="JSON/JSONL field holding the body")
    ingest.add_argument("--title-field", default="", help="JSON/JSONL field holding the title")

    note = sub.add_parser("add", help="index one string (a note, an event, a document)")
    note.add_argument("text")
    note.add_argument("--namespace", default="default")
    note.add_argument("--collection", default="default")
    note.add_argument("--source", default="manual")
    note.add_argument("--title", default="")
    note.add_argument("--embed", action="store_true")
    note.add_argument("--embedder", default="")

    query = sub.add_parser("search", help="hybrid search")
    query.add_argument("query")
    query.add_argument("--namespace", default="default")
    query.add_argument("--collection", default=None)
    query.add_argument("--limit", type=int, default=5)
    query.add_argument("--embedder", default="", help="hash|cloudflare|openai (default: auto)")
    query.add_argument("--keyword-only", action="store_true")
    query.add_argument("--snippets", action="store_true", help="print snippets instead of JSON")

    stat = sub.add_parser("stats", help="counts for a namespace")
    stat.add_argument("--namespace", default="default")

    embed = sub.add_parser("embed", help="compute missing vectors")
    embed.add_argument("--namespace", default="default")
    embed.add_argument("--embedder", default="")

    names = sub.add_parser("namespaces", help="list namespaces")

    sub.add_parser("home", help="print the data directory")
    sub.add_parser("serve", help="run the MCP server on stdio")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "home", None):
        import os

        os.environ["VECTOR_RAG_HOME"] = args.home

    if args.command == "home":
        print(home())
        return 0
    if args.command == "namespaces":
        _print({"namespaces": list_namespaces(), "home": str(home())})
        return 0
    if args.command == "stats":
        _print(stats(args.namespace))
        return 0
    if args.command == "ingest":
        kwargs: dict[str, Any] = {
            "namespace": args.namespace,
            "collection": args.collection,
            "replace": not args.no_replace,
        }
        if args.chunk_size:
            kwargs["chunk_size"] = args.chunk_size
        if args.text_field:
            kwargs["text_field"] = args.text_field
        if args.title_field:
            kwargs["title_field"] = args.title_field
        result = ingest_path(args.path, **kwargs)
        if args.embed:
            result["embedded"] = embed_pending(
                args.namespace, get_embedder(args.embedder or None)
            )
        _print(result)
        return 0
    if args.command == "add":
        result = add_text(
            args.text,
            namespace=args.namespace,
            collection=args.collection,
            source=args.source,
            title=args.title,
        )
        if args.embed:
            result["embedded"] = embed_pending(
                args.namespace, get_embedder(args.embedder or None)
            )
        _print(result)
        return 0
    if args.command == "embed":
        embedder = get_embedder(args.embedder or None)
        _print(
            {
                "embedder": embedder.name,
                "embedded": embed_pending(args.namespace, embedder),
            }
        )
        return 0
    if args.command == "search":
        embedder = None if args.keyword_only else get_embedder(args.embedder or None)
        hits = search(
            args.namespace,
            args.query,
            embedder=embedder,
            limit=args.limit,
            collection=args.collection,
        )
        if args.snippets:
            for hit in hits:
                print(f"{hit['score']:.4f}  {hit['source']}")
                print(f"        {hit['snippet'][:160]}")
            return 0
        _print({"query": args.query, "results": hits})
        return 0
    if args.command == "serve":
        from .mcp_server import serve

        serve()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
