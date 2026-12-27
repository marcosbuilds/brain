from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from models.loran.training.audit_model_signal import audit_dataset
from models.loran.training.features import FEATURE_NAMES
from models.loran.training.train import DecisionGroup, Pair


class FakeScorer:
    sha256 = "test-model-hash"

    def score_features(self, features: np.ndarray) -> np.ndarray:
        return features[:, FEATURE_NAMES.index("candidate.capability_matches_required")]


def _group(split: str, family: str, labels: tuple[int, ...]) -> DecisionGroup:
    index = FEATURE_NAMES.index("candidate.capability_matches_required")
    pairs = []
    for i, label in enumerate(labels):
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        features[index] = label
        pairs.append(Pair(f"action-{i}", features, label, "independent_tool", f"receipt-{i}"))
    return DecisionGroup(split, family, "scenario-1", "episode-1", "decision-1", tuple(pairs))


def test_audit_reports_exact_shortcut_and_model_parity() -> None:
    groups = {
        "train": (_group("train", "family-a", (1, 0, 0)),),
        "validation": (_group("validation", "family-b", (0, 1, 0)),),
        "test": (_group("test", "family-c", (0, 0, 1)),),
    }
    dataset = SimpleNamespace(
        kind="verified_action_traces",
        sha256="dataset-hash",
        data_origin="controlled_synthetic_scenarios",
        production_traffic=False,
        groups=groups,
        families={"train": ("family-a",), "validation": ("family-b",), "test": ("family-c",)},
    )
    rows = [{"candidate": {"kind": "invoke_agent"}} for _ in range(9)]

    result = audit_dataset(dataset, FakeScorer(), rows)

    assert result["dataset"]["candidate_rows"] == 9
    assert result["dataset"]["all_candidates_are_invoke_agent"] is True
    assert result["leak_probe"]["feature_index_zero_based"] == 212
    assert result["leak_probe"]["exact_match_rate"] == 1.0
    assert result["top1"]["fixed_capability_rule_accuracy"] == 1.0
    assert result["top1"]["onnx_accuracy"] == 1.0


def test_audit_does_not_claim_rule_when_feature_and_label_differ() -> None:
    groups = {
        "train": (_group("train", "family-a", (1, 0, 0)),),
        "validation": (_group("validation", "family-b", (1, 0, 0)),),
        "test": (_group("test", "family-c", (1, 0, 0)),),
    }
    # The labels are positive only for candidate 0, while the feature below
    # is set to candidate 1 by the helper's per-candidate feature values.
    for group in groups["test"]:
        group.pairs[0].features[FEATURE_NAMES.index("candidate.capability_matches_required")] = 0.0
        group.pairs[1].features[FEATURE_NAMES.index("candidate.capability_matches_required")] = 1.0
    dataset = SimpleNamespace(
        kind="verified_action_traces",
        sha256="dataset-hash",
        data_origin="controlled_synthetic_scenarios",
        production_traffic=False,
        groups=groups,
        families={"train": ("family-a",), "validation": ("family-b",), "test": ("family-c",)},
    )
    rows = [{"candidate": {"kind": "invoke_agent"}} for _ in range(9)]

    result = audit_dataset(dataset, FakeScorer(), rows)

    assert result["leak_probe"]["exact_match_rate"] == 2 / 3
    assert result["top1"]["fixed_capability_rule_accuracy"] == 2 / 3
    assert result["top1"]["onnx_accuracy"] == 2 / 3
