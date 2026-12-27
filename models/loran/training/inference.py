"""Reference and ONNX Runtime inference for a structured action scorer."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import onnxruntime as ort

from .features import FEATURE_NAMES, FEATURE_SCHEMA_ID, encode_state_action


class Scorer(Protocol):
    def score_features(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class NumpyScorer:
    """Small MLP reference implementation used for training and parity checks."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __post_init__(self) -> None:
        w1 = np.asarray(self.w1, dtype=np.float32)
        b1 = np.asarray(self.b1, dtype=np.float32)
        w2 = np.asarray(self.w2, dtype=np.float32)
        b2 = np.asarray(self.b2, dtype=np.float32)
        if w1.ndim != 2 or w1.shape[0] != len(FEATURE_NAMES) or w1.shape[1] < 1:
            raise ValueError("w1 has an incompatible shape")
        if b1.shape != (w1.shape[1],) or w2.shape != (w1.shape[1], 1) or b2.shape != (1,):
            raise ValueError("MLP bias or output weights have incompatible shapes")
        if not all(np.isfinite(array).all() for array in (w1, b1, w2, b2)):
            raise ValueError("MLP weights must be finite")
        object.__setattr__(self, "w1", w1)
        object.__setattr__(self, "b1", b1)
        object.__setattr__(self, "w2", w2)
        object.__setattr__(self, "b2", b2)

    @property
    def input_dim(self) -> int:
        return int(self.w1.shape[0])

    @property
    def hidden_dim(self) -> int:
        return int(self.w1.shape[1])

    def score_features(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.input_dim or not np.isfinite(matrix).all():
            raise ValueError("features must be a finite matrix with the model input dimension")
        hidden = np.maximum(matrix @ self.w1 + self.b1, 0.0)
        return (hidden @ self.w2 + self.b2).reshape(-1)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name, value in (("w1", self.w1), ("b1", self.b1), ("w2", self.w2), ("b2", self.b2)):
            digest.update(name.encode("ascii") + b"\0")
            digest.update(np.asarray(value, dtype="<f4", order="C").tobytes())
        return digest.hexdigest()


class OnnxScorer:
    """Execute an exported Loran scorer while checking artifact identity."""

    def __init__(self, model_path: str | Path, expected_sha256: str | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError("ONNX model file does not exist")
        self.sha256 = sha256_file(self.model_path)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError("ONNX artifact checksum does not match the expected checksum")
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "features" or len(outputs) != 1 or outputs[0].name != "scores":
            raise ValueError("ONNX artifact has an unsupported input/output contract")
        expected_input_dim = inputs[0].shape[1]
        if expected_input_dim != len(FEATURE_NAMES):
            raise ValueError("ONNX artifact uses a different feature schema dimension")
        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        if metadata.get("feature_schema_id") != FEATURE_SCHEMA_ID:
            raise ValueError("ONNX artifact uses a different feature schema ID")
        if metadata.get("feature_dim") != str(len(FEATURE_NAMES)):
            raise ValueError("ONNX artifact metadata has a different feature dimension")

    def score_features(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES) or not np.isfinite(matrix).all():
            raise ValueError("features must be a finite matrix with the current feature schema")
        scores = self.session.run(["scores"], {"features": matrix})[0]
        result = np.asarray(scores, dtype=np.float32).reshape(-1)
        if result.shape != (matrix.shape[0],) or not np.isfinite(result).all():
            raise ValueError("ONNX model returned invalid scores")
        return result


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_candidates(
    scorer: Scorer,
    observation: dict[str, Any],
    environment: dict[str, Any],
    budget: dict[str, Any],
    agent_catalog: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> np.ndarray:
    """Score exactly the supplied candidate actions."""
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("at least one available action candidate is required")
    action_ids = [candidate.get("action_id") if isinstance(candidate, dict) else None for candidate in candidates]
    if any(not isinstance(action_id, str) or not action_id for action_id in action_ids):
        raise ValueError("each candidate must carry a non-empty action_id")
    if len(set(action_ids)) != len(action_ids):
        raise ValueError("candidate action IDs must be unique")
    matrix = np.stack([
        encode_state_action(observation, environment, budget, agent_catalog, candidate)
        for candidate in candidates
    ])
    scores = scorer.score_features(matrix)
    if scores.shape != (len(candidates),):
        raise ValueError("scorer returned an invalid number of scores")
    return scores


def select_candidate(
    scorer: Scorer,
    observation: dict[str, Any],
    environment: dict[str, Any],
    budget: dict[str, Any],
    agent_catalog: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    host_allowed_action_ids: set[str] | frozenset[str],
) -> str:
    """Return one candidate ID present in the host-authored allowlist.

    The allowlist must come from the host's authorization/contract checks; it
    must not be assembled from the candidate data supplied to this function.
    This function does not grant permission or replace host-side revalidation.
    """
    if not isinstance(host_allowed_action_ids, (set, frozenset)) or not host_allowed_action_ids:
        raise ValueError("a non-empty host-authored action-ID allowlist is required")
    if any(not isinstance(action_id, str) or not action_id for action_id in host_allowed_action_ids):
        raise ValueError("host allowlist action IDs must be non-empty strings")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("at least one available action candidate is required")
    candidate_ids = {
        candidate.get("action_id") if isinstance(candidate, dict) else None
        for candidate in candidates
    }
    if not candidate_ids <= host_allowed_action_ids:
        raise ValueError("candidate set contains an action outside the host allowlist")
    scores = score_candidates(scorer, observation, environment, budget, agent_catalog, candidates)
    index = int(np.argmax(scores))
    return candidates[index]["action_id"]
