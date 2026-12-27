"""Leakage-reduced, pre-action features for Loran's candidate-outcome v2.

Version 2 deliberately removes the direct capability-match bit that exposed
the v1 label, plus historical success/latency aggregates that can leak labels
across task families. It remains a structured action policy feature vector,
not a language model input.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_NAMES, encode_state_action


FEATURE_SCHEMA_ID_V2 = "loran-state-action-features-v2"
STRATEGY_CLASSES_V2 = (
    "minimal_patch",
    "test_first",
    "defensive_validation",
    "parallel_review",
)
EXCLUDED_FEATURES_V2 = frozenset({
    "candidate.capability_matches_required",
    "candidate.capability_matches_agent_profile",
    "candidate.effect_is_allowed",
    *(name for name in FEATURE_NAMES if name.startswith((
        "required_capability_hash.",
        "environment.allowed_effect_hash.",
        "candidate.capability_hash.",
        "candidate.effect_hash.",
        "candidate.agent_capability_hash.",
    ))),
    "agents.mean_success_rate",
    "agents.mean_log_observation_count",
    "agents.mean_log_latency_ms",
    "agents.mean_log_cost_per_1k",
    "candidate.agent_observed_success_rate",
    "candidate.agent_log_observation_count",
    "candidate.agent_log_latency_ms",
    "candidate.agent_log_cost_per_1k",
})
BASE_FEATURE_NAMES_V2 = tuple(name for name in FEATURE_NAMES if name not in EXCLUDED_FEATURES_V2)
FEATURE_NAMES_V2 = BASE_FEATURE_NAMES_V2 + tuple(
    f"candidate.strategy.{strategy}" for strategy in STRATEGY_CLASSES_V2
)
_FEATURE_KEEP_INDICES = np.asarray(
    [index for index, name in enumerate(FEATURE_NAMES) if name not in EXCLUDED_FEATURES_V2],
    dtype=np.int64,
)
FEATURE_SCHEMA_SHA256_V2 = hashlib.sha256(
    json.dumps(FEATURE_NAMES_V2, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
).hexdigest()


def _encoder_implementation_sha256() -> str:
    digest = hashlib.sha256()
    for source_name in ("features.py", "features_v2.py"):
        digest.update(source_name.encode("ascii") + b"\0")
        digest.update(Path(__file__).with_name(source_name).read_bytes())
    return digest.hexdigest()


FEATURE_ENCODER_SHA256_V2 = _encoder_implementation_sha256()

if len(BASE_FEATURE_NAMES_V2) != len(FEATURE_NAMES) - len(EXCLUDED_FEATURES_V2):
    raise RuntimeError("v2 feature schema exclusions are inconsistent")


def project_v1_features_to_v2(features: np.ndarray) -> np.ndarray:
    """Remove explicitly excluded v1 features from one encoded candidate."""
    vector = np.asarray(features, dtype=np.float32)
    if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all():
        raise ValueError("v1 feature row must be finite and match the v1 feature schema")
    projected = vector[_FEATURE_KEEP_INDICES].copy()
    if projected.shape != (len(BASE_FEATURE_NAMES_V2),):
        raise RuntimeError("v2 feature projection produced an invalid dimension")
    return projected


def encode_state_action_v2(
    observation: dict[str, Any],
    environment: dict[str, Any],
    budget: dict[str, Any],
    agent_catalog: list[dict[str, Any]],
    candidate: dict[str, Any],
) -> np.ndarray:
    """Encode pre-action structure plus a closed strategy class, never outcomes."""
    if not isinstance(candidate, dict):
        raise ValueError("v2 candidate must be an object")
    strategy_class = candidate.get("strategy_class")
    if not isinstance(strategy_class, str) or strategy_class not in STRATEGY_CLASSES_V2:
        raise ValueError("v2 candidate strategy_class is outside the closed set")
    base_candidate = {key: value for key, value in candidate.items() if key != "strategy_class"}
    base = project_v1_features_to_v2(
        encode_state_action(observation, environment, budget, agent_catalog, base_candidate)
    )
    strategy = np.asarray(
        [1.0 if strategy_class == item else 0.0 for item in STRATEGY_CLASSES_V2],
        dtype=np.float32,
    )
    result = np.concatenate((base, strategy))
    if result.shape != (len(FEATURE_NAMES_V2),):
        raise RuntimeError("v2 encoder produced an invalid feature dimension")
    return result
