# Vector-RAG

A vector based retrieval augmented pipeline designed to be added to various
harnesses such as OpenCode, the DeepSeek harness, omp (oh my pi) and others.

Standalone local retrieval that bolts onto a harness. One SQLite file per
namespace, FTS5 keyword search, vector search, and Reciprocal Rank Fusion to
combine them. No server, no mandatory dependencies, no network unless you
configure an embedding provider.


Originally  used in harnesses i created for security research

## Why hybrid

Keyword search and embeddings fail differently. BM25 misses paraphrases; vectors
miss exact identifiers (`CVE-2024-34102`, `updatepassword`, a hostname). Running
both and fusing by rank means either one can surface a hit, and their scores are
never compared because they are not comparable.

Fusion is RRF (`1/(60+rank)`) rather than a weighted score sum: BM25 is unbounded
while cosine is bounded, so summing lets whichever has the larger range dominate.

## Install

```bash
cd vector-rag
pip install -e .            # console script: vector-rag
# or, with no install at all:
PYTHONPATH=src python3 -m vector_rag.cli --help
```

Python 3.10+. `numpy` is optional and not used; the cosine pass is plain Python
so the package works in a minimal sandbox.

## Use from a harness

### MCP (OpenCode, omp, anything speaking MCP)

`vector-rag serve` speaks newline-delimited JSON-RPC 2.0 over stdio.

```json
{
  "mcp": {
    "vector-rag": {
      "type": "local",
      "command": ["vector-rag", "serve"],
      "enabled": true
    }
  }
}
```

Tools exposed: `rag_search`, `rag_add`, `rag_stats`, `rag_namespaces`.
`rag_search` returns `{id, source, title, snippet, score, keyword_rank, vector_rank}`
per hit, so an agent can tell *why* something matched.

### CLI

```bash
vector-rag ingest ./docs --namespace project-a --embed
vector-rag search "why does the retry loop spin" --namespace project-a --snippets
vector-rag add "decision: we do not retry 5xx" --namespace project-a --title decisions --embed
vector-rag stats --namespace project-a
vector-rag namespaces
```

JSON and JSONL bodies are read from `text`, `body`, `content`,
`vulnerability_information` or `description`, in that order. Any other shape works
too without hardcoding a corpus-specific name:

```bash
vector-rag ingest corpus.jsonl --namespace corpus \
  --text-field vulnerability_information --title-field title --embed
```

### Python

```python
from vector_rag import get_embedder, ingest_path, search, add_text, embed_pending

ingest_path("./docs", namespace="project-a", collection="docs")
embed_pending("project-a", get_embedder())

add_text("decision: we do not retry 5xx", namespace="project-a", source="adr-14")
hits = search("project-a", "retry policy", embedder=get_embedder(), limit=5)
for hit in hits:
    print(hit["score"], hit["source"], hit["snippet"][:80])
```

## Embedding providers

| Provider | Cost | Network | Notes |
|---|---|---|---|
| `hash` | free | none | Deterministic hashed bag-of-words. Lexical, not semantic. **Default when nothing is configured**, so retrieval works in a sandbox. |
| `cloudflare` | cheap | yes | Workers AI `@cf/baai/bge-m3`. Real semantic embeddings. |
| `openai` | varies | yes | Any OpenAI-compatible `/embeddings` endpoint. |

Selection order: explicit `--embedder`, then `VECTOR_RAG_EMBEDDER`, then whichever
has credentials, then `hash`.

```bash
export VECTOR_RAG_EMBEDDER=cloudflare
export CLOUDFLARE_ACCOUNT_ID=...
export CLOUDFLARE_API_TOKEN=...
# or keep them in ~/.vector-rag/cloudflare.env
```

Vectors are keyed by provider name, so switching providers does not corrupt the
index — old vectors are ignored until re-embedded with `vector-rag embed`.

## Privacy

* `hash` never leaves the machine.
* `cloudflare` / `openai` send the text you index, and every query you search, to
  that provider. For public corpora that is intended.
* If queries may contain target data, use `vector_rag.sanitize`:

```python
from vector_rag import redact, validate_abstract

safe = redact("404 on https://internal.acme.test/api?id=7")   # -> "internal api id"
ok, reason = validate_abstract(safe, denylist={"acme"})
```

`sanitize` is opt-in. A codebase harness does not need it; a bug-bounty harness
does.

## Layout

```
~/.vector-rag/namespaces/<namespace>.db     documents + fts5 + embeddings
```

Override with `VECTOR_RAG_HOME`. Namespaces are separate files: deleting one
cannot affect another, and a namespace can be copied to another machine.

Documents are chunks (1200 chars, 200 overlap). Re-ingesting the same source
replaces its chunks rather than duplicating them.

## Tests

```bash
PYTHONPATH=src python3 -m pytest tests -q
```

14 tests cover indexing, dedupe, namespace isolation, chunk overlap, the hash
embedder's determinism and normalisation, hybrid ranking with vector rank
populated, keyword-only mode, empty namespaces, the sanitizer, and the MCP
handler (initialise, tools/list, tools/call round trip, unknown tool, notification).
# Solins-RAG
