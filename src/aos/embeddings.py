"""Embeddings for semantic search (Phase 1, Task 9).

Two embedders share one tiny interface (``embed(texts) -> list[list[float]]``
plus a ``dimension``):

* :class:`HashingEmbedder` -- deterministic, dependency-free, offline. It hashes
  tokens into a fixed-dimension bag-of-words vector. Crude but real: notes that
  share vocabulary land near each other under cosine similarity, which is enough
  to index, search, and test without any model or network.
* :class:`OllamaEmbedder` -- calls a local Ollama embedding model (default
  ``nomic-embed-text``) over HTTP for high-quality vectors.

:func:`resolve_embedder` picks one from config: ``hash`` always works, ``ollama``
uses the model backend, and ``auto`` tries Ollama and silently falls back to
hashing if it is unreachable.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Optional

from .sources.base import http_json

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors (0 if either is zero)."""
    if len(a) != len(b):
        raise ValueError(f"vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class HashingEmbedder:
    """Deterministic hashing bag-of-words embedder (no deps, no network)."""

    kind = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @property
    def dimension(self) -> int:
        return self.dim

    @property
    def model_id(self) -> str:
        return f"hash-{self.dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokenize(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OllamaEmbedder:
    """Embed text via an Ollama embedding model over HTTP."""

    kind = "ollama"

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        *,
        http: Any = http_json,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.http = http
        self._dim: Optional[int] = None

    @property
    def model_id(self) -> str:
        return self.model

    @property
    def dimension(self) -> Optional[int]:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        resp = self.http(
            f"{self.base_url}/api/embeddings",
            method="POST",
            json_body={"model": self.model, "prompt": text},
        )
        vec = resp.get("embedding") if isinstance(resp, dict) else None
        if not vec:
            raise RuntimeError(f"no embedding returned for model {self.model!r}")
        self._dim = len(vec)
        return [float(x) for x in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


def resolve_embedder(
    config: Any = None,
    kind: str = "auto",
    *,
    http: Any = http_json,
    dim: int = 256,
) -> Any:
    """Resolve an embedder by ``kind`` ('auto' | 'hash' | 'ollama').

    ``auto`` probes Ollama with a tiny request and falls back to hashing when it
    is unreachable, so it never blocks an offline workflow.
    """
    if kind == "hash":
        return HashingEmbedder(dim=dim)

    model, base_url = _ollama_settings(config)

    if kind == "ollama":
        return OllamaEmbedder(model, base_url, http=http)

    # auto: try ollama, fall back to hashing.
    candidate = OllamaEmbedder(model, base_url, http=http)
    try:
        candidate.embed(["ping"])
        return candidate
    except Exception:
        return HashingEmbedder(dim=dim)


def _ollama_settings(config: Any) -> tuple[str, str]:
    """Extract (model, base_url) for the embedding model from config."""
    model = "nomic-embed-text"
    base_url = "http://localhost:11434"
    if config is None:
        return model, base_url
    try:
        from .models.registry import ModelRegistry

        registry = ModelRegistry.from_config(config.models_section)
        spec = registry.embedding_model()
        model = spec.model
        provider = registry.provider_for(spec.id)
        if provider.base_url:
            base_url = provider.base_url
    except Exception:
        pass
    return model, base_url
