"""Integrity-checked CPU execution of the deterministic ranking ONNX graph."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .paths import BRAIN_ROOT


GRAPH_FILENAME = "candidate-selection.onnx"
GRAPH_SHA256 = "80849cdf1d4fb38784ae86997267d50d8cc4207dcb4aa7fff652b82656c14a79"
GRAPH_MODEL = "braincore-candidate-selection-graph-v1"


def graph_path(root: Path | None = None) -> Path:
    workspace = root or BRAIN_ROOT
    return workspace / "local" / "models" / "candidate-ranking" / GRAPH_FILENAME


def verify_graph(root: Path | None = None) -> dict[str, object]:
    path = graph_path(root)
    if not path.is_file():
        raise FileNotFoundError(GRAPH_FILENAME)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != GRAPH_SHA256:
        raise ValueError("candidate selection graph checksum mismatch")
    return {"model": GRAPH_MODEL, "path": str(path), "bytes": path.stat().st_size, "sha256": digest}


class CandidateDecisionGraph:
    """Apply view masking, max-per-candidate and stable score ordering in ONNX."""

    def __init__(self, root: Path | None = None) -> None:
        from onnxruntime import InferenceSession, SessionOptions

        verified = verify_graph(root)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = InferenceSession(
            verified["path"], sess_options=options, providers=["CPUExecutionProvider"],
        )
        if self._session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("candidate graph did not select CPUExecutionProvider")
        self._model_id = f"{GRAPH_MODEL}@{verified['sha256']}"

    @property
    def model(self) -> str:
        return self._model_id

    def decide(
        self, view_scores: np.ndarray, view_mask: np.ndarray, limit: int,
    ) -> dict[str, Any]:
        scores = np.asarray(view_scores, dtype=np.float32)
        mask = np.asarray(view_mask, dtype=np.bool_)
        if scores.ndim != 2 or mask.shape != scores.shape or scores.shape[0] < 1 or scores.shape[1] < 1:
            raise ValueError("view scores and mask must be non-empty [N,V] arrays")
        if not np.isfinite(scores[mask]).all():
            raise ValueError("valid view scores must be finite")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")

        original_count = scores.shape[0]
        if original_count == 1:
            scores = np.concatenate([scores, np.zeros((1, scores.shape[1]), dtype=np.float32)], axis=0)
            mask = np.concatenate([mask, np.zeros((1, mask.shape[1]), dtype=np.bool_)], axis=0)
        ranked_values, ranked_indices, candidate_scores, best_views, margin, top_score = self._session.run(
            ["ranked_scores", "ranked_indices", "candidate_scores", "best_view_indices", "top1_margin", "top_score"],
            {
                "view_scores": scores,
                "view_mask": mask,
                "limit": np.asarray([min(limit, original_count)], dtype=np.int64),
            },
        )
        return {
            "ranked_scores": ranked_values[:limit],
            "ranked_indices": ranked_indices[:limit],
            "candidate_scores": candidate_scores[:original_count],
            "best_view_indices": best_views[:original_count],
            "top1_margin": float(margin),
            "top_score": float(top_score),
        }
