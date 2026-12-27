"""Local, lazy multilingual vector ranking for experimental Brain context."""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .semantic_artifacts import (
    MODEL_DIMENSION,
    MODEL_NAME,
    MODEL_REVISION,
    cache_root,
    snapshot_dir,
    verify_artifacts,
    workspace_root,
)


_CACHE_ENTRIES = 128


class SemanticContext:
    """Rank arbitrary text candidates by cosine similarity from a local ONNX encoder.

    Model loading occurs on the first non-empty ranking request. The bounded
    cache stores only SHA-256 keys and vectors in this process; it never writes
    query or candidate text to disk.
    """

    def __init__(self, cache_entries: int = _CACHE_ENTRIES) -> None:
        if (not isinstance(cache_entries, int) or isinstance(cache_entries, bool)
                or not 1 <= cache_entries <= 4096):
            raise ValueError("cache_entries must be an integer from 1 to 4096")
        self._root = workspace_root()
        self._cache_entries = cache_entries
        self._encoder: Any | None = None
        self._unavailable_reason: str | None = None
        self._vectors: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._lock = threading.RLock()

    @property
    def model(self) -> str:
        return f"{MODEL_NAME}@{MODEL_REVISION}"

    def _make_encoder(self) -> Any:
        verify_artifacts(self._root)
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError("runtime_dependency_missing") from exc
        return TextEmbedding(
            model_name=MODEL_NAME,
            cache_dir=str(cache_root(self._root)),
            specific_model_path=str(snapshot_dir(self._root)),
            local_files_only=True,
            providers=["CPUExecutionProvider"],
            threads=1,
        )

    def _get_encoder(self) -> Any | None:
        with self._lock:
            if self._encoder is not None:
                return self._encoder
            if self._unavailable_reason is not None:
                return None
            try:
                self._encoder = self._make_encoder()
            except FileNotFoundError:
                self._unavailable_reason = "model_artifact_missing"
            except ValueError:
                self._unavailable_reason = "model_artifact_integrity_failed"
            except RuntimeError as exc:
                self._unavailable_reason = str(exc)
            except Exception:
                self._unavailable_reason = "local_encoder_unavailable"
            return self._encoder

    @staticmethod
    def _normalise_text(text: str) -> str:
        return " ".join(text.split())

    @staticmethod
    def _key(text: str) -> bytes:
        return hashlib.sha256(text.encode("utf-8")).digest()

    @staticmethod
    def _normalise_vector(vector: object) -> np.ndarray:
        values = np.asarray(vector, dtype=np.float32)
        if values.shape != (MODEL_DIMENSION,) or not np.isfinite(values).all():
            raise ValueError("encoder returned an invalid embedding")
        norm = float(np.linalg.norm(values))
        if norm <= 1e-12:
            raise ValueError("encoder returned a zero-length embedding")
        return values / norm

    def _encode(self, texts: list[str], encoder: Any) -> list[np.ndarray]:
        vectors: list[np.ndarray | None] = [None] * len(texts)
        keys = [self._key(text) for text in texts]
        missing: OrderedDict[bytes, str] = OrderedDict()
        for index, key in enumerate(keys):
            cached = self._vectors.get(key)
            if cached is not None:
                self._vectors.move_to_end(key)
                vectors[index] = cached
            else:
                missing.setdefault(key, texts[index])

        encoded_for_request: dict[bytes, np.ndarray] = {}
        if missing:
            encoded = list(encoder.embed(list(missing.values()), batch_size=32))
            if len(encoded) != len(missing):
                raise ValueError("encoder returned an unexpected number of embeddings")
            for key, vector in zip(missing, encoded, strict=True):
                normalised = self._normalise_vector(vector)
                encoded_for_request[key] = normalised
                self._vectors[key] = normalised
                self._vectors.move_to_end(key)
                while len(self._vectors) > self._cache_entries:
                    self._vectors.popitem(last=False)
        for index, key in enumerate(keys):
            if vectors[index] is None:
                vectors[index] = (
                    encoded_for_request[key]
                    if key in encoded_for_request
                    else self._vectors[key]
                )
        return [vector for vector in vectors if vector is not None]

    def rank(
        self,
        query: str,
        candidates: dict[str, str],
        limit: int = 5,
    ) -> dict[str, object]:
        """Return JSON-serializable candidate IDs ordered by embedding cosine."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(candidates, dict):
            raise TypeError("candidates must be a dict[str, str]")
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in candidates.items()):
            raise TypeError("candidate IDs and texts must be strings")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer")

        clean_query = self._normalise_text(query)
        eligible = [
            (key, self._normalise_text(value))
            for key, value in candidates.items()
            if self._normalise_text(value)
        ]
        if not clean_query or not eligible or limit == 0:
            return {
                "status": "ok",
                "model": self.model,
                "dimension": MODEL_DIMENSION,
                "metric": "cosine_similarity",
                "hits": [],
            }

        with self._lock:
            encoder = self._get_encoder()
            if encoder is None:
                return {
                    "status": "unavailable",
                    "model": self.model,
                    "hits": [],
                    "reason": self._unavailable_reason or "local_encoder_unavailable",
                }
            try:
                vectors = self._encode([clean_query, *(text for _, text in eligible)], encoder)
            except Exception:
                return {
                    "status": "unavailable",
                    "model": self.model,
                    "hits": [],
                    "reason": "local_encoder_inference_failed",
                }

        query_vector = vectors[0]
        hits = [
            {"id": candidate_id, "score": float(np.clip(np.dot(query_vector, vector), -1.0, 1.0))}
            for (candidate_id, _), vector in zip(eligible, vectors[1:], strict=True)
        ]
        hits.sort(key=lambda item: (-item["score"], item["id"]))
        return {
            "status": "ok",
            "model": self.model,
            "dimension": MODEL_DIMENSION,
            "metric": "cosine_similarity",
            "hits": hits[:limit],
        }
