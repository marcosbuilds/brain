"""Contract tests for v2; generated rows are software fixtures, not evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import pytest

from models.loran.training.features import FEATURE_NAMES
from models.loran.training.features_v2 import (
    BASE_FEATURE_NAMES_V2,
    EXCLUDED_FEATURES_V2,
    FEATURE_ENCODER_SHA256_V2,
    FEATURE_NAMES_V2,
    FEATURE_SCHEMA_ID_V2,
    FEATURE_SCHEMA_SHA256_V2,
    STRATEGY_CLASSES_V2,
    encode_state_action_v2,
    project_v1_features_to_v2,
)
from models.loran.training.train_v2 import (
    DATASET_KIND_V2,
    DATASET_SCHEMA_V2,
    MANIFEST_SCHEMA_V2,
    NumpyScorerV2,
    OnnxScorerV2,
    RECEIPT_SCHEMA_V2,
    _canonical,
    evaluate,
    load_dataset,
    select_candidate_v2,
    train_artifact,
)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _fixture_rows() -> tuple[list[dict], dict]:
    assignments = {split: [f"{split}.family"] for split in ("train", "validation", "test")}
    rows: list[dict] = []
    observation = {
        "phase": "in_progress",
        "task_kind_id": "task.repo.change",
        "required_capability_ids": ["cap.repo.change"],
        "effort_level": "medium",
        "intake": {
            "confidence": 0.8, "ambiguity": "low", "missing_critical_fields": 0,
            "risk_class": "moderate", "external_effect_required": False,
        },
        "goal_criteria": [{
            "criterion_id": "goal.repo.change", "status": "unmet",
            "evidence_count": 0, "source_ref_count": 0,
        }],
        "memory": {"retrieved_candidate_count": 0, "conflict_count": 0, "allowed_scope_ids": [], "retrieved_refs": []},
        "pending_user_question": False,
        "recent_events": [],
    }
    environment = {
        "privacy_mode": "approved_remote", "progress_mode": "milestones_only",
        "max_parallel_actions": 2, "allowed_effect_classes": ["effect.repo.write"],
    }
    budget = {
        "remaining_agent_calls": 8, "remaining_output_tokens": 4096,
        "remaining_latency_ms": 30000, "remaining_cost": 1.0, "remaining_parallel_slots": 2,
    }
    agents = [{
        "agent_id": "agent.repo_change", "capability_ids": ["cap.repo.change"],
        "availability": "available", "privacy_tier": "approved_remote",
        "observed_success_rate": 0.5, "observation_count": 0,
        "latency_p50_ms": 0, "cost_per_1k_output_tokens": 0.0,
    }]
    for split in assignments:
        for decision_index in range(12):
            decision_id = f"{split}.decision.{decision_index}"
            # The fixture deliberately includes zero-, single-, and
            # multi-positive groups. These labels only exercise the schema.
            positive_count = (0, 1, 2)[decision_index % 3]
            for candidate_index in range(2):
                candidate_id = f"candidate.{candidate_index}"
                strategy = STRATEGY_CLASSES_V2[candidate_index]
                candidate = {
                    "action_id": candidate_id, "kind": "invoke_agent",
                    "agent_id": "agent.repo_change", "capability_id": "cap.repo.change",
                    "input_ref_id": "input.repo.change", "output_contract_id": "output.repo.change",
                    "effect_class": "effect.repo.write", "estimated_latency_ms": 10 + candidate_index * 10,
                    "estimated_output_tokens": 128, "estimated_cost": 0.001,
                    "requires_remote_processing": True, "requires_host_approval": False,
                    "strategy_class": strategy,
                }
                feature_input = {
                    "observation": observation, "environment": environment,
                    "budget": budget, "agent_catalog": agents, "candidate": candidate,
                }
                # The loader must replay these features from the raw pre-action
                # payload; the fixture does not get to inject a feature vector.
                replayed = encode_state_action_v2(
                    observation, environment, budget, agents, candidate,
                )
                outcome = "passed" if candidate_index < positive_count else "failed"
                row = {
                    "schema": DATASET_SCHEMA_V2,
                    "dataset_kind": DATASET_KIND_V2,
                    "split": split,
                    "family": assignments[split][0],
                    "task_id": f"task.{split}",
                    "decision_id": decision_id,
                    "candidate_id": candidate_id,
                    "feature_context_sha256": _sha(_canonical({
                        "observation": observation, "environment": environment,
                        "budget": budget, "agent_catalog": agents,
                    })),
                    "workspace_snapshot_sha256": _sha(f"workspace:{split}".encode()),
                    "task_spec_sha256": _sha(f"task:{decision_id}".encode()),
                    "permissions_sha256": _sha(_canonical({"environment": environment, "agent_catalog": agents})),
                    "budget_sha256": _sha(_canonical(budget)),
                    "grader_sha256": _sha(f"grader:{decision_id}".encode()),
                    "candidate_config_sha256": _sha(_canonical(candidate)),
                    "resulting_snapshot_sha256": _sha(f"result:{decision_id}:{candidate_index}".encode()),
                    "execution_trace_sha256": _sha(f"trace:{decision_id}:{candidate_index}".encode()),
                    "feature_schema_id": FEATURE_SCHEMA_ID_V2,
                    "feature_input": feature_input,
                    "outcome": outcome,
                }
                receipt_payload = {
                    "schema": RECEIPT_SCHEMA_V2,
                    "verifier": "independent_tool",
                    "run_id": f"run.{decision_id}.{candidate_index}",
                    "task_id": row["task_id"], "decision_id": decision_id,
                    "candidate_id": candidate_id,
                    "feature_context_sha256": row["feature_context_sha256"],
                    "workspace_snapshot_sha256": row["workspace_snapshot_sha256"],
                    "task_spec_sha256": row["task_spec_sha256"],
                    "permissions_sha256": row["permissions_sha256"],
                    "budget_sha256": row["budget_sha256"],
                    "grader_sha256": row["grader_sha256"],
                    "candidate_config_sha256": row["candidate_config_sha256"],
                    "resulting_snapshot_sha256": row["resulting_snapshot_sha256"],
                    "execution_trace_sha256": row["execution_trace_sha256"],
                    "execution_status": "completed", "outcome": outcome,
                    "checks_passed": 1 if outcome == "passed" else 0, "checks_total": 1,
                }
                row["receipt"] = receipt_payload
                row["receipt_sha256"] = _sha(_canonical(receipt_payload))
                # Keep the local variable exercised so fixture construction
                # fails immediately if the encoder shape changes.
                assert replayed.shape == (len(FEATURE_NAMES_V2),)
                rows.append(row)
    evidence_records = [
        {"decision_id": row["decision_id"], "candidate_id": row["candidate_id"], "receipt_sha256": row["receipt_sha256"]}
        for row in rows
    ]
    return rows, {"assignments": assignments, "evidence_records": evidence_records}


def _write_dataset(tmp_path: Path) -> tuple[Path, Path]:
    rows, fixture = _fixture_rows()
    data_path = tmp_path / "outcomes.jsonl"
    data_bytes = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode()
    data_path.write_bytes(data_bytes)
    replay = {
        "schema": "loran-candidate-replay-protocol-v2",
        "candidate_isolation": True,
        "same_snapshot": True,
        "same_task_budget": True,
        "same_continuation": True,
        "independent_grader": True,
        "host_authorized_candidates": True,
        "executor_sha256": _sha(b"executor-fixture"),
        "verifier_engine_sha256": _sha(b"verifier-fixture"),
    }
    manifest = {
        "schema": MANIFEST_SCHEMA_V2,
        "dataset_schema": DATASET_SCHEMA_V2,
        "dataset_kind": DATASET_KIND_V2,
        "data_origin": "controlled_synthetic_scenarios",
        "production_traffic": False,
        "verifier": "independent_tool",
        "jsonl_sha256": _sha(data_bytes),
        "feature_schema_id": FEATURE_SCHEMA_ID_V2,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256_V2,
        "feature_encoder_sha256": FEATURE_ENCODER_SHA256_V2,
        "family_assignment": fixture["assignments"],
        "evidence_records": fixture["evidence_records"],
        "candidate_generation_sha256": _sha(b"candidate-generator-fixture"),
        "executor_sha256": _sha(b"executor-fixture"),
        "verifier_engine_sha256": _sha(b"verifier-fixture"),
        "replay_protocol": replay,
        "replay_protocol_sha256": _sha(_canonical(replay)),
    }
    manifest_path = tmp_path / "outcomes.manifest.json"
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    return data_path, manifest_path


def _rewrite_rows(data_path: Path, manifest_path: Path, mutate) -> None:
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    mutate(rows)
    raw = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode()
    data_path.write_bytes(raw)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["jsonl_sha256"] = _sha(raw)
    manifest["evidence_records"] = [
        {"decision_id": row["decision_id"], "candidate_id": row["candidate_id"], "receipt_sha256": row["receipt_sha256"]}
        for row in rows
    ]
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")


def test_v2_projection_excludes_known_v1_leakage() -> None:
    vector = np.arange(len(FEATURE_NAMES), dtype=np.float32)
    projected = project_v1_features_to_v2(vector)
    assert projected.shape == (len(BASE_FEATURE_NAMES_V2),)
    assert len(EXCLUDED_FEATURES_V2) == len(FEATURE_NAMES) - len(BASE_FEATURE_NAMES_V2)
    assert "candidate.capability_matches_required" not in FEATURE_NAMES_V2
    assert not any(name.startswith("candidate.agent_observed_") for name in FEATURE_NAMES_V2)
    assert not any("capability_hash." in name for name in FEATURE_NAMES_V2)
    assert "candidate.effect_is_allowed" not in FEATURE_NAMES_V2


def test_v2_encoder_hash_covers_base_and_v2_encoder_sources() -> None:
    digest = hashlib.sha256()
    source_dir = Path(__file__).with_name("features.py").parent
    for source_name in ("features.py", "features_v2.py"):
        digest.update(source_name.encode("ascii") + b"\0")
        digest.update((source_dir / source_name).read_bytes())
    assert digest.hexdigest() == FEATURE_ENCODER_SHA256_V2


def test_v2_loader_accepts_zero_and_multiple_positive_candidate_groups(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)
    dataset = load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)
    train_groups = dataset.groups["train"]
    assert {sum(candidate.label for candidate in group.candidates) for group in train_groups} == {0, 1, 2}
    assert dataset.data_origin == "controlled_synthetic_scenarios"


def test_v2_train_export_and_onnx_parity_are_reproducible(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)
    artifact = tmp_path / "loran-v2.onnx"
    report = train_artifact(
        data_path,
        manifest_path,
        artifact,
        seed=17,
        hidden_dim=8,
        epochs=20,
        patience=5,
        min_families_per_split=1,
        min_decisions_per_split=1,
    )
    assert artifact.is_file()
    assert report["data_origin"] == "controlled_synthetic_scenarios"
    assert report["training"]["initial_weights_sha256"] != report["training"]["trained_weights_sha256"]
    assert report["numpy_onnx_max_abs_error"] <= 1e-5
    assert report["test_metrics"]["zero_positive_decision_count"] == 4
    assert report["test_metrics"]["multi_positive_decision_count"] == 4


def test_v2_onnx_rejects_a_different_encoder_implementation_hash(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)
    artifact = tmp_path / "loran-v2.onnx"
    train_artifact(
        data_path, manifest_path, artifact, seed=19, hidden_dim=4, epochs=5, patience=2,
        min_families_per_split=1, min_decisions_per_split=1,
    )
    model = onnx.load(str(artifact))
    for prop in model.metadata_props:
        if prop.key == "feature_encoder_sha256":
            prop.value = "0" * 64
    wrong_artifact = tmp_path / "loran-v2-wrong-encoder.onnx"
    onnx.save(model, str(wrong_artifact))
    with pytest.raises(ValueError, match="encoder implementation checksum"):
        OnnxScorerV2(wrong_artifact, expected_sha256=_sha(wrong_artifact.read_bytes()))


def test_v2_selection_only_returns_host_allowed_ids_or_abstains() -> None:
    strategy_index = FEATURE_NAMES_V2.index("candidate.strategy.minimal_patch")
    w1 = np.zeros((len(FEATURE_NAMES_V2), 2), dtype=np.float32)
    w1[strategy_index, 0] = 1.0
    w2 = np.zeros((2, 1), dtype=np.float32)
    w2[0, 0] = 4.0
    scorer = NumpyScorerV2(w1, np.zeros(2, dtype=np.float32), w2, np.zeros(1, dtype=np.float32))
    matrix = np.zeros((2, len(FEATURE_NAMES_V2)), dtype=np.float32)
    matrix[0, strategy_index] = 1.0
    assert select_candidate_v2(
        scorer, matrix, ["safe", "other"], host_allowed_candidate_ids={"safe", "other"}, threshold=0.8,
    ) == "safe"
    assert select_candidate_v2(
        scorer, matrix, ["safe", "other"], host_allowed_candidate_ids={"safe", "other"}, threshold=1.0,
    ) is None
    with pytest.raises(ValueError, match="outside the host allowlist"):
        select_candidate_v2(
            scorer, matrix, ["unsafe", "other"], host_allowed_candidate_ids={"safe", "other"}, threshold=0.5,
        )
    with pytest.raises(ValueError, match="between zero and one"):
        select_candidate_v2(
            scorer, matrix, ["safe", "other"], host_allowed_candidate_ids={"safe", "other"}, threshold=1.1,
        )


def test_v2_score_ties_abstain_independent_of_candidate_order() -> None:
    scorer = NumpyScorerV2(
        np.zeros((len(FEATURE_NAMES_V2), 1), dtype=np.float32),
        np.zeros(1, dtype=np.float32), np.zeros((1, 1), dtype=np.float32),
        np.zeros(1, dtype=np.float32),
    )
    matrix = np.zeros((2, len(FEATURE_NAMES_V2)), dtype=np.float32)
    for ids in (["first", "second"], ["second", "first"]):
        assert select_candidate_v2(
            scorer, matrix, ids, host_allowed_candidate_ids={"first", "second"}, threshold=0.5,
        ) is None


def test_v2_threshold_calibration_uses_supported_all_abstain_sentinel() -> None:
    from models.loran.training.train_v2 import CandidateOutcome, DecisionGroup, calibrate_threshold

    scorer = NumpyScorerV2(
        np.zeros((len(FEATURE_NAMES_V2), 1), dtype=np.float32),
        np.zeros(1, dtype=np.float32), np.zeros((1, 1), dtype=np.float32),
        np.asarray([60.0], dtype=np.float32),
    )
    group = DecisionGroup("validation", "family.validation", "task.validation", "decision.validation", tuple(
        CandidateOutcome(f"candidate.{index}", np.zeros(len(FEATURE_NAMES_V2), dtype=np.float32), 0, _sha(str(index).encode()))
        for index in range(2)
    ))
    calibration = calibrate_threshold(scorer, (group,))
    assert calibration["threshold"] is None
    assert select_candidate_v2(
        scorer, np.zeros((2, len(FEATURE_NAMES_V2)), dtype=np.float32), ["a", "b"],
        host_allowed_candidate_ids={"a", "b"}, threshold=calibration["threshold"],
    ) is None


def test_v2_loader_rejects_overlapping_family_assignments(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["family_assignment"]["validation"] = manifest["family_assignment"]["train"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="disjoint"):
        load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)


def test_v2_loader_rejects_candidate_payload_changed_after_hashing(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)
    _rewrite_rows(data_path, manifest_path, lambda rows: rows[0]["feature_input"]["candidate"].update({
        "strategy_class": "defensive_validation",
    }))
    with pytest.raises(ValueError, match="candidate-config hashes"):
        load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)


def test_v2_loader_rejects_unavailable_candidate_agent(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)

    def change_agent(rows: list[dict]) -> None:
        row = rows[0]
        row["feature_input"]["candidate"]["agent_id"] = "agent.not-in-catalog"
        row["candidate_config_sha256"] = _sha(_canonical(row["feature_input"]["candidate"]))
        row["receipt"]["candidate_config_sha256"] = row["candidate_config_sha256"]
        row["receipt_sha256"] = _sha(_canonical(row["receipt"]))

    _rewrite_rows(data_path, manifest_path, change_agent)
    with pytest.raises(ValueError, match="exactly one host catalog profile"):
        load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)


def test_v2_loader_rejects_task_lineage_crossing_split(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)

    def move_lineage(rows: list[dict]) -> None:
        train_source = next(row for row in rows if row["split"] == "train" and row["decision_id"].endswith(".0"))
        target_decision = next(row["decision_id"] for row in rows if row["split"] == "test" and row["decision_id"].endswith(".0"))
        for row in rows:
            if row["decision_id"] == target_decision:
                row["task_id"] = train_source["task_id"]
                row["task_spec_sha256"] = train_source["task_spec_sha256"]
                row["workspace_snapshot_sha256"] = train_source["workspace_snapshot_sha256"]
                for key in ("task_id", "task_spec_sha256", "workspace_snapshot_sha256"):
                    row["receipt"][key] = row[key]
                row["receipt_sha256"] = _sha(_canonical(row["receipt"]))

    _rewrite_rows(data_path, manifest_path, move_lineage)
    with pytest.raises(ValueError, match="lineage cannot cross"):
        load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)


def test_v2_loader_rejects_protocol_without_isolation_guarantee(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["replay_protocol"]["candidate_isolation"] = False
    manifest["replay_protocol_sha256"] = _sha(_canonical(manifest["replay_protocol"]))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="must declare isolation"):
        load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)


def test_v2_loader_checks_receipt_content_against_recorded_outcome(tmp_path: Path) -> None:
    data_path, manifest_path = _write_dataset(tmp_path)

    def change_receipt(rows: list[dict]) -> None:
        row = next(row for row in rows if row["outcome"] == "failed")
        row["receipt"]["outcome"] = "passed"
        row["receipt"]["checks_passed"] = row["receipt"]["checks_total"]
        row["receipt_sha256"] = _sha(_canonical(row["receipt"]))

    _rewrite_rows(data_path, manifest_path, change_receipt)
    with pytest.raises(ValueError, match="bind a completed run to the recorded outcome"):
        load_dataset(data_path, manifest_path, min_families_per_split=1, min_decisions_per_split=1)


def test_evaluate_reports_all_zero_positive_decisions_as_correct_abstentions() -> None:
    from models.loran.training.train_v2 import CandidateOutcome, DecisionGroup

    scorer = NumpyScorerV2(
        np.zeros((len(FEATURE_NAMES_V2), 1), dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
        np.asarray([-10.0], dtype=np.float32),
    )
    group = DecisionGroup("test", "family.test", "task.test", "decision.test", tuple(
        CandidateOutcome(f"candidate.{index}", np.zeros(len(FEATURE_NAMES_V2), dtype=np.float32), 0, _sha(str(index).encode()))
        for index in range(2)
    ))
    result = evaluate(scorer, (group,), threshold=0.5)
    assert result["decision_accuracy"] == 1.0
    assert result["correct_abstentions"] == 1
    assert result["false_selection_count"] == 0
