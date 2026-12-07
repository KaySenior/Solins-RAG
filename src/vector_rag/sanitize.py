"""Optional query policy for harnesses that must not leak target terms.

A bug-bounty harness may want retrieval to receive only a sanitised abstract —
lowercase words, no hostnames, no identifiers — so a query string can never
carry target data to a remote embedder. This module is that policy. It is
opt-in: a normal codebase harness should not need it.
"""

from __future__ import annotations

import re

MAX_WORDS = 40
_ALLOWED = re.compile(r"^[a-z][a-z \-]*$")


def validate_abstract(text: str, denylist: set[str] | None = None) -> tuple[bool, str]:
    """Return (ok, reason). Only a sanitised abstract may pass."""
    if not text or not _ALLOWED.match(text):
        return False, "abstract contains disallowed characters"
    words = text.split()
    if len(words) > MAX_WORDS:
        return False, "abstract too long"
    lowered = " ".join(words)
    for term in denylist or set():
        term = term.strip().lower()
        if len(term) >= 4 and term in lowered:
            return False, "abstract contains a target term"
    return True, ""


def redact(text: str, denylist: set[str] | None = None) -> str:
    """Strip anything that looks like a host, path, IP or identifier."""
    out = str(text).lower()
    out = re.sub(r"https?://\S+", " ", out)
    out = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", " ", out)
    out = re.sub(r"\b[a-z0-9-]+\.[a-z]{2,}\b", " ", out)
    out = re.sub(r"[^a-z ]+", " ", out)
    for term in denylist or set():
        term = term.strip().lower()
        if term:
            out = out.replace(term, " ")
    return " ".join(out.split())[:400]
