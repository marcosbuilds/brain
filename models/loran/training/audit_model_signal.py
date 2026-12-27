"""Reproduce signal-leak and holdout checks for a local Loran ONNX model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from braincore.paths import BRAIN_ROOT, LOCAL_ROOT

from .features import FEATURE_NAMES, FEATURE_SCHEMA_ID
from .inference import OnnxScorer
from .train import Dataset, load_dataset


LEAK_FEATURE = "candidate.capability_matches_required"
WORKSPACE_ROOT = BRAIN_ROOT
DEFAULT_DATA = LOCAL_ROOT / "runtime/brain-loran/training/loran-supervised-pairs-v1.jsonl"
DEFAULT_MANIFEST = LOCAL_ROOT / "runtime/brain-loran/training/loran-supervised-pairs-v1.manifest.json"
DEFAULT_MODEL = LOCAL_ROOT / "runtime/brain-loran/models/loran-action-seed-20261226.onnx"
DEFAULT_REPORT = LOCAL_ROOT / "data/brain-lab/loran-v1-signal-audit.json"


def audit_dataset(dataset: Dataset, scorer: OnnxScorer, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare a direct capability rule and the ONNX scorer on each split."""
    feature_index = FEATURE_NAMES.index(LEAK_FEATURE)
    split_results: dict[str, Any] = {}
    total_candidates = 0
    exact_feature_label_matches = 0
    fixed_correct = 0
    model_correct = 0
    total_decisions = 0

    for split, groups in dataset.groups.items():
        split_fixed = 0
        split_model = 0
        split_candidates = 0
        split_exact = 0
        positives = 0
        for group in groups:
            features = np.stack([pair.features for pair in group.pairs]).astype(np.float32, copy=False)
            labels = np.asarray([pair.label for pair in group.pairs], dtype=np.int64)
            capability_match = features[:, feature_index]
            model_scores = scorer.score_features(features)
            fixed_pick = int(np.argmax(capability_match))
            model_pick = int(np.argmax(model_scores))
            split_fixed += int(labels[fixed_pick] == 1)
            split_model += int(labels[model_pick] == 1)
            split_exact += int(np.array_equal(capability_match.astype(np.int64), labels))
            split_candidates += len(group.pairs)
            positives += int(labels.sum())

        decisions = len(groups)
        split_results[split] = {
            "families": len(dataset.families[split]),
            "decisions": decisions,
            "candidate_rows": split_candidates,
            "positive_rows": positives,
            "feature_equals_label_decisions": split_exact,
            "fixed_capability_rule_top1": split_fixed,
            "onnx_top1": split_model,
        }
        total_candidates += split_candidates
        exact_feature_label_matches += split_exact
        fixed_correct += split_fixed
        model_correct += split_model
        total_decisions += decisions

    all_invoke_agent = all(
        isinstance(row.get("candidate"), dict) and row["candidate"].get("kind") == "invoke_agent"
        for row in rows
    )
    return {
        "schema": "loran-model-signal-audit-v1",
        "dataset": {
            "kind": dataset.kind,
            "sha256": dataset.sha256,
            "data_origin": dataset.data_origin,
            "production_traffic": dataset.production_traffic,
            "candidate_rows": total_candidates,
            "decisions": total_decisions,
            "positive_rows": sum(result["positive_rows"] for result in split_results.values()),
            "all_candidates_are_invoke_agent": all_invoke_agent,
        },
        "model": {
            "sha256": scorer.sha256,
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_dim": len(FEATURE_NAMES),
        },
        "leak_probe": {
            "feature": LEAK_FEATURE,
            "feature_index_zero_based": feature_index,
            "candidate_label_equal_rows_by_decision": exact_feature_label_matches,
            "decisions": total_decisions,
            "exact_match_rate": exact_feature_label_matches / total_decisions if total_decisions else None,
        },
        "top1": {
            "fixed_capability_rule_correct": fixed_correct,
            "onnx_correct": model_correct,
            "decisions": total_decisions,
            "fixed_capability_rule_accuracy": fixed_correct / total_decisions if total_decisions else None,
            "onnx_accuracy": model_correct / total_decisions if total_decisions else None,
        },
        "splits": split_results,
        "interpretation": (
            "Controlled synthetic evidence only. Exact agreement with a directly observable feature means this dataset "
            "does not demonstrate that learned weights add value over the fixed capability rule."
        ),
    }


def run_audit(data_path: Path, manifest_path: Path, model_path: Path) -> dict[str, Any]:
    dataset = load_dataset(data_path, manifest_path=manifest_path)
    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scorer = OnnxScorer(model_path)
    report = audit_dataset(dataset, scorer, rows)
    report["dataset"]["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = run_audit(args.data, args.manifest, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "leak_feature": report["leak_probe"]["feature"],
        "exact_match_rate": report["leak_probe"]["exact_match_rate"],
        "fixed_top1": report["top1"]["fixed_capability_rule_accuracy"],
        "onnx_top1": report["top1"]["onnx_accuracy"],
        "decisions": report["dataset"]["decisions"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
