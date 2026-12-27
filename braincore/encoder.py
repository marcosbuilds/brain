"""Local encoder-only adapter; it does not store or retrieve memory text."""
from __future__ import annotations

from typing import Protocol, Sequence


class TextEncoder(Protocol):
    def encode_query(self, text: str) -> Sequence[float]: ...

    def encode_passages(self, texts: Sequence[str]) -> list[Sequence[float]]: ...


class FastEmbedEncoder:
    """Lazy local embedding adapter shared by graph perception experiments."""

    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 cache_dir=None, threads=None, query_prefix="", passage_prefix=""):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional model environment
            raise RuntimeError("fastembed is required for the local encoder") from exc
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=threads)

    def encode_query(self, text: str) -> Sequence[float]:
        return next(iter(self.model.embed([f"{self.query_prefix}{text}"], batch_size=1)))

    def encode_queries(self, texts: Sequence[str]) -> list[Sequence[float]]:
        return list(self.model.embed([f"{self.query_prefix}{text}" for text in texts], batch_size=32))

    def encode_passages(self, texts: Sequence[str]) -> list[Sequence[float]]:
        return list(self.model.embed([f"{self.passage_prefix}{text}" for text in texts], batch_size=32))
