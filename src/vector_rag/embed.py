"""Embedding providers.

The store is provider-agnostic: vectors are keyed by `model`, so switching
providers does not corrupt anything — old vectors are simply ignored until they
are re-embedded under the new model name.

Three providers ship here:

* ``hash``      — deterministic, offline, zero dependencies. Lexical, not
                  semantic: good enough to make hybrid retrieval work anywhere,
                  including a sandbox with no network. This is the default when
                  no credentials are present.
* ``cloudflare``— Workers AI ``@cf/baai/bge-m3``. Real semantic embeddings.
* ``openai``    — any OpenAI-compatible ``/embeddings`` endpoint.

Nothing here sends text anywhere unless the user explicitly configured a remote
provider. ``hash`` is the only provider that is always safe to run.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

CLOUDFLARE_MODEL = "@cf/baai/bge-m3"


class Embedder(Protocol):
    """What the rest of the package needs from a provider."""

    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic offline embedder: hashed bag of words, L2 normalised.

    Deliberately not semantic. It exists so hybrid retrieval and the vector path
    can be exercised with no credentials, no network and no model download, and
    so a sandboxed harness still gets *some* similarity signal.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in str(text).lower().split():
            token = "".join(ch for ch in token if ch.isalnum())
            if len(token) < 2:
                continue
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 else -1.0
            vector[bucket] += sign * (1.0 + math.log(1 + len(token)) / 4)
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]


class CloudflareEmbedder:
    """Workers AI bge-m3. Sends the text to Cloudflare — use only for public data."""

    name = CLOUDFLARE_MODEL

    def __init__(self, account_id: str = "", api_token: str = "", *, env_file: Path | None = None) -> None:
        self.account_id = account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        self.api_token = api_token or os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        if (not self.account_id or not self.api_token) and env_file and env_file.is_file():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                if key.strip() == "CLOUDFLARE_ACCOUNT_ID" and not self.account_id:
                    self.account_id = value.strip().strip("\"'")
                elif key.strip() == "CLOUDFLARE_API_TOKEN" and not self.api_token:
                    self.api_token = value.strip().strip("\"'")
        if not self.account_id or not self.api_token:
            raise RuntimeError(
                "Cloudflare credentials missing: set CLOUDFLARE_ACCOUNT_ID and "
                "CLOUDFLARE_API_TOKEN, or write them to ~/.vector-rag/cloudflare.env"
            )

    def _post(self, texts: list[str], retries: int = 3) -> list[list[float]]:
        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.account_id}/ai/run/{CLOUDFLARE_MODEL}"
        )
        body = json.dumps({"text": texts}).encode()
        for attempt in range(retries):
            request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = json.loads(response.read().decode("utf-8", "replace"))
                data = (payload.get("result") or {}).get("data")
                if not isinstance(data, list):
                    raise RuntimeError("unexpected embedding response")
                return [[float(value) for value in vector] for vector in data]
            except urllib.error.HTTPError as exc:
                if exc.code in {429, 500, 502, 503, 504} and attempt < retries - 1:
                    time.sleep(2**attempt)
                    continue
                detail = exc.read().decode("utf-8", "replace")[:200]
                raise RuntimeError(f"embedding HTTP {exc.code}: {detail}") from exc
        raise RuntimeError("embedding failed after retries")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), 32):
            out.extend(self._post(texts[start : start + 32]))
        return out


class OpenAIEmbedder:
    """Any OpenAI-compatible /embeddings endpoint."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("VECTOR_RAG_EMBED_MODEL", "text-embedding-3-small")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.name = f"openai:{self.model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise RuntimeError(f"embedding HTTP {exc.code}: {detail}") from exc
        data = sorted(payload.get("data") or [], key=lambda row: row.get("index", 0))
        return [[float(value) for value in row["embedding"]] for row in data]


def get_embedder(prefer: str | None = None) -> Embedder:
    """Pick a provider: explicit choice, then env, then whichever has credentials.

    Falls back to the offline hash embedder rather than failing, so a harness on
    a network-less box still gets working hybrid retrieval.
    """
    choice = (prefer or os.environ.get("VECTOR_RAG_EMBEDDER", "")).strip().lower()
    if choice == "hash":
        return HashEmbedder()
    if choice == "cloudflare":
        return CloudflareEmbedder(env_file=Path.home() / ".vector-rag" / "cloudflare.env")
    if choice == "openai":
        return OpenAIEmbedder()
    if os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"):
        return CloudflareEmbedder()
    if (Path.home() / ".vector-rag" / "cloudflare.env").is_file():
        return CloudflareEmbedder(env_file=Path.home() / ".vector-rag" / "cloudflare.env")
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIEmbedder()
    return HashEmbedder()


def to_blob(vector: list[float]) -> bytes:
    return array.array("f", [float(v) for v in vector]).tobytes()


def from_blob(blob: bytes) -> array.array:
    values = array.array("f")
    values.frombytes(blob)
    return values
