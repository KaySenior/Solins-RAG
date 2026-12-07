"""The package must work with no harness, no network and no credentials."""

from __future__ import annotations

import json

import pytest

from vector_rag import (
    HashEmbedder,
    add_text,
    chunk_text,
    embed_pending,
    ingest_path,
    list_namespaces,
    search,
    stats,
    validate_abstract,
)
from vector_rag.mcp_server import handle


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_RAG_HOME", str(tmp_path))
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return tmp_path


def test_add_then_search_by_keyword() -> None:
    add_text(
        "the retry loop spins because the backoff is zero",
        source="note-1",
        title="retry",
    )
    hits = search("default", "retry loop backoff", embedder=HashEmbedder())
    assert hits, "keyword search found nothing"
    assert hits[0]["source"] == "note-1"
    assert hits[0]["keyword_rank"] == 1
    assert hits[0]["snippet"]


def test_reindexing_a_source_does_not_duplicate_it() -> None:
    add_text("alpha beta gamma", source="same")
    add_text("alpha beta gamma", source="same")
    assert stats("default")["documents"] == 1
    assert stats("default")["sources"] == 1


def test_namespaces_are_isolated() -> None:
    add_text("only in project a", namespace="project-a")
    add_text("only in project b", namespace="project-b")
    assert search("project-a", "project", embedder=HashEmbedder())[0]["source"]
    markers = [hit["snippet"] for hit in search("project-a", "project", embedder=HashEmbedder())]
    assert all("project b" not in marker for marker in markers)
    assert set(list_namespaces()) == {"project-a", "project-b"}


def test_ingest_chunks_a_long_file(tmp_path) -> None:
    doc = tmp_path / "long.md"
    doc.write_text(("word " * 900).strip())
    result = ingest_path(doc, namespace="docs")
    assert result["chunks_added"] > 1
    assert stats("docs")["documents"] == result["chunks_added"]


def test_chunk_overlap_keeps_context() -> None:
    text = " ".join(f"w{i}" for i in range(600))
    chunks = chunk_text(text, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    # Consecutive chunks must share words rather than cut with no overlap.
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_hash_embedder_is_deterministic_and_normalised() -> None:
    a = HashEmbedder().embed(["same text here"])[0]
    b = HashEmbedder().embed(["same text here"])[0]
    assert a == b
    assert abs(sum(value * value for value in a) - 1.0) < 1e-6
    assert HashEmbedder().embed(["different"])[0] != a


def test_embedding_then_vector_search_ranks_the_document() -> None:
    add_text("kubernetes ingress controller certificate rotation", source="k8s")
    add_text("sourdough starter feeding schedule", source="bread")
    embedder = HashEmbedder()
    assert embed_pending("default", embedder) == 2
    hits = search("default", "ingress certificate rotation", embedder=embedder)
    assert hits[0]["source"] == "k8s"
    assert hits[0]["vector_rank"] == 1
    assert stats("default")["embeddings"].get(embedder.name) == 2


def test_keyword_only_never_touches_an_embedder() -> None:
    add_text("plain keyword content", source="doc")
    hits = search("default", "keyword content", embedder=None)
    assert hits and hits[0]["vector_rank"] is None


def test_search_on_an_empty_namespace_returns_nothing() -> None:
    assert search("never-used", "anything", embedder=HashEmbedder()) == []


def test_sanitizer_blocks_hosts_and_denylisted_terms() -> None:
    ok, _ = validate_abstract("idor on uploaded documents", {"acme"})
    assert ok
    bad, reason = validate_abstract("idor on acme internal host", {"acme"})
    assert not bad and "target term" in reason
    assert not validate_abstract("https://acme.test/x", set())[0]


def test_mcp_initialise_and_tools_list() -> None:
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["protocolVersion"]
    assert init["result"]["serverInfo"]["name"] == "vector-rag"

    listed = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert names == {"rag_search", "rag_add", "rag_stats", "rag_namespaces"}


def test_mcp_tool_call_round_trip() -> None:
    added = handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "rag_add",
                "arguments": {"text": "websocket auth is per message", "source": "note"},
            },
        }
    )
    assert added["result"]["isError"] is False

    found = handle(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "rag_search", "arguments": {"query": "websocket auth", "limit": 3}},
        }
    )
    payload = json.loads(found["result"]["content"][0]["text"])
    assert payload["results"][0]["source"] == "note"


def test_mcp_unknown_tool_is_an_error_not_a_crash() -> None:
    response = handle(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    )
    assert response["error"]["code"] == -32000


def test_mcp_notification_gets_no_response() -> None:
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_custom_json_fields_are_mapped(tmp_path) -> None:
    """The H1 corpus calls its body vulnerability_information; map it without
    hardcoding that name in the package."""
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"id": "9", "title": "Open redirect", "vulnerability_information": "redirect to attacker host"}\n'
    )
    result = ingest_path(
        corpus,
        namespace="corpus",
        text_field="vulnerability_information",
        title_field="title",
    )
    assert result["chunks_added"] == 1
    hit = search("corpus", "attacker host", embedder=HashEmbedder())[0]
    assert hit["title"] == "Open redirect"
    assert "attacker host" in hit["snippet"]
