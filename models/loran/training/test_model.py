"""Unit tests for the Loran policy trainer using explicitly synthetic fixtures.

These tests exercise training math and artifact compatibility only. They do not
train Loran, consume any practical traces, or persist a model outside tmp_path.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

from models.loran.training.features import FEATURE_NAMES, encode_state_action
from models.loran.training.inference import OnnxScorer, select_candidate
from models.loran.training.train import (
    DATASET_SCHEMA,
    MANIFEST_SCHEMA,
    evaluate,
    export_onnx,
    fit,
    load_dataset,
    _canonical,
)


def state_for_fixture(unmet: bool) -> tuple[dict, dict, dict, list[dict]]:
    observation = {
        "phase": "in_progress",
        "task_kind_id": "task.fixture",
        "effort_level": "medium",
        "required_capability_ids": ["cap.inspect"],
        "intake": {
            "confidence": 0.8,
            "ambiguity": "low",
            "missing_critical_fields": 0,
            "risk_class": "moderate" if unmet else "low",
            "external_effect_required": False,
        },
        "goal_criteria": [{
            "criterion_id": "goal.fixture",
            "status": "unmet" if unmet else "met",
            "evidence_count": 1 if not unmet else 0,
            "source_ref_count": 1 if not unmet else 0,
        }],
        "memory": {
            "retrieved_candidate_count": 1,
            "conflict_count": 0,
            "allowed_scope_ids": ["scope.fixture"],
            "retrieved_refs": [{
                "memory_ref_id": "memory.fixture",
                "scope_id": "scope.fixture",
                "relevance_bucket": "high",
                "importance_bucket": "medium",
                "conflicted": False,
            }],
        },
        "pending_user_question": False,
        "recent_events": [],
    }
    environment = {
        "privacy_mode": "approved_remote",
        "progress_mode": "milestones_only",
        "max_parallel_actions": 2,
        "allowed_effect_classes": ["effect.read"],
    }
    agents = [{
        "agent_id": "agent.fixture",
        "capability_ids": ["cap.inspect"],
        "availability": "available",
        "privacy_tier": "approved_remote",
        "observed_success_rate": 0.75,
        "observation_count": 8,
        "latency_p50_ms": 250,
        "cost_per_1k_output_tokens": 0.1,
    }]
    budget = {
        "remaining_agent_calls": 8,
        "remaining_output_tokens": 4096,
        "remaining_latency_ms": 30000,
        "remaining_cost": 1.0,
        "remaining_parallel_slots": 2,
    }
    return observation, environment, budget, agents


def candidates_for_fixture(index: int) -> tuple[dict, dict]:
    verify = {
        "action_id": f"verify.{index}",
        "kind": "verify",
        "evidence_ref_ids": ["evidence.fixture"],
        "verification_contract_id": "contract.fixture",
        "estimated_latency_ms": 120,
        "estimated_output_tokens": 32,
        "estimated_cost": 0.001,
        "requires_remote_processing": False,
        "requires_host_approval": False,
    }
    finish = {
        "action_id": f"finish.{index}",
        "kind": "finish",
        "response_ref_id": "response.fixture",
        "estimated_latency_ms": 10,
        "estimated_output_tokens": 16,
        "estimated_cost": 0.0001,
        "requires_remote_processing": False,
        "requires_host_approval": False,
    }
    return verify, finish


def invoke_candidate_for_fixture(index: int, capability_id: str, effect_class: str) -> dict:
    return {
        "action_id": f"invoke.{index}",
        "kind": "invoke_agent",
        "agent_id": "agent.fixture",
        "capability_id": capability_id,
        "input_ref_id": "input.fixture",
        "output_contract_id": "output.fixture",
        "effect_class": effect_class,
        "estimated_latency_ms": 100,
        "estimated_output_tokens": 64,
        "estimated_cost": 0.01,
        "requires_remote_processing": True,
        "requires_host_approval": False,
    }


def write_synthetic_fixture(path: Path) -> list[dict]:
    rows: list[dict] = []
    split_families = {
        split: tuple(f"{split}_family_{index}" for index in range(5))
        for split in ("train", "validation", "test")
    }
    split_index = {"train": 0, "validation": 1, "test": 2}
    for split, families in split_families.items():
        for family_index, family in enumerate(families):
            for scenario_index in range(20):
                unmet = bool((scenario_index + family_index) % 2)
                observation, environment, budget, agents = state_for_fixture(unmet)
                # Vary a real feature so the fixture does not leak identical
                # encoded decisions across its synthetic splits.
                budget["remaining_output_tokens"] += (
                    split_index[split] * 100_000 + family_index * 1_000 + scenario_index
                )
                verify, finish = candidates_for_fixture(scenario_index)
                preferred = verify["action_id"] if unmet else finish["action_id"]
                scenario_id = f"{split}.{family}.scenario.{scenario_index}"
                episode_id = f"{scenario_id}.episode"
                decision_id = f"{scenario_id}.decision"
                for candidate in (verify, finish):
                    rows.append({
                        "schema": DATASET_SCHEMA,
                        "dataset_kind": "synthetic_fixture",
                        "split": split,
                        "family": family,
                        "scenario_id": scenario_id,
                        "episode_id": episode_id,
                        "decision_id": decision_id,
                        "observation": observation,
                        "environment": environment,
                        "budget": budget,
                        "agent_catalog": agents,
                        "candidate": candidate,
                        "label": int(candidate["action_id"] == preferred),
                        "verified": True,
                        "verifier": "deterministic_gold",
                        "evidence_id": f"fixture-evidence.{decision_id}",
                    })
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    return rows


def write_manifested_fixture(data_path: Path, manifest_path: Path) -> list[dict]:
    rows = write_synthetic_fixture(data_path)
    records = []
    for row in rows:
        row["dataset_kind"] = "verified_action_traces"
        row["verifier"] = "independent_tool"
        candidate = row["candidate"]
        row_input = {
            key: row[key]
            for key in ("observation", "environment", "budget", "agent_catalog")
        }
        row_input["candidate"] = candidate
        input_sha256 = hashlib.sha256(_canonical(row_input).encode("utf-8")).hexdigest()
        label = row["label"]
        receipt = {
            "passed": bool(label),
            "checks": [{
                "index": 0,
                "type": "file_equals",
                "passed": bool(label),
                "path": "workspace/result.txt",
            }],
        }
        receipt_sha256 = hashlib.sha256(_canonical(receipt).encode("utf-8")).hexdigest()
        initial_sha256 = hashlib.sha256(f"initial:{row['decision_id']}".encode()).hexdigest()
        resulting_sha256 = hashlib.sha256(f"result:{row['decision_id']}:{label}".encode()).hexdigest()
        envelope = {
            "schema": "loran-evidence-envelope-v1",
            "decision_id": row["decision_id"],
            "action_id": candidate["action_id"],
            "input_sha256": input_sha256,
            "initial_state_sha256": initial_sha256,
            "resulting_state_sha256": resulting_sha256,
            "verification_sha256": receipt_sha256,
        }
        evidence_id = hashlib.sha256(_canonical(envelope).encode("utf-8")).hexdigest()
        row["evidence_id"] = evidence_id
        records.append({
            "evidence_id": evidence_id,
            "verification_sha256": receipt_sha256,
            "decision_id": row["decision_id"],
            "action_id": candidate["action_id"],
            "label": label,
            "input_sha256": input_sha256,
            "initial_state_sha256": initial_sha256,
            "initial_state_identity": f"snapshot.{initial_sha256}",
            "resulting_state_sha256": resulting_sha256,
            "verification_passed": True,
            "host_check_passed": bool(label),
            "operation": "file",
            "receipt": receipt,
        })
    data_bytes = "".join(_canonical(row) + "\n" for row in rows).encode("utf-8")
    data_path.write_bytes(data_bytes)
    grouped_rows: dict[str, list[dict]] = {}
    for row in rows:
        grouped_rows.setdefault(row["decision_id"], []).append(row)
    scenarios = []
    for decision_id, decision_rows in grouped_rows.items():
        first = decision_rows[0]
        initial_sha256 = hashlib.sha256(f"initial:{decision_id}".encode()).hexdigest()
        scenarios.append({
            "scenario_id": first["scenario_id"],
            "decision_id": decision_id,
            "split": first["split"],
            "family": first["family"],
            "initial_state_sha256": initial_sha256,
            "initial_state_identity": f"snapshot.{initial_sha256}",
            "observation": first["observation"],
            "environment": first["environment"],
            "budget": first["budget"],
            "agent_catalog": first["agent_catalog"],
            "candidates": [
                {"action": row["candidate"], "operation": "file"}
                for row in decision_rows
            ],
        })
    replay = {
        "schema": "loran-local-replay-protocol-v1",
        "scenario_seed": 17,
        "scenarios": scenarios,
        "dataset_summary": {
            "decision_count_by_split": {
                split: sum(row["split"] == split for row in rows)
                // 2
                for split in ("train", "validation", "test")
            },
            "families_by_split": {
                split: sorted({row["family"] for row in rows if row["split"] == split})
                for split in ("train", "validation", "test")
            },
            "decision_count": len(grouped_rows),
            "candidate_count": len(rows),
            "evidence_record_count": len(records),
        },
    }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "dataset_schema": DATASET_SCHEMA,
        "dataset_kind": "verified_action_traces",
        "data_origin": "controlled_synthetic_scenarios",
        "production_traffic": False,
        "verifier": "independent_tool",
        "jsonl_sha256": hashlib.sha256(data_bytes).hexdigest(),
        "evidence_records": records,
        "replay_protocol": replay,
        "replay_protocol_sha256": hashlib.sha256(_canonical(replay).encode("utf-8")).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows


def test_encoder_rejects_free_text_fields_and_omits_family_ids() -> None:
    observation, environment, budget, agents = state_for_fixture(unmet=True)
    verify, _finish = candidates_for_fixture(0)
    original = encode_state_action(observation, environment, budget, agents, verify)
    observation_with_unread_text = copy.deepcopy(observation)
    observation_with_unread_text["private_text"] = "unique secret must not be encoded"
    assert original.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(original).all()
    with pytest.raises(ValueError, match="unsupported fields"):
        encode_state_action(observation_with_unread_text, environment, budget, agents, verify)


def test_typed_capability_and_effect_ids_use_fixed_safe_hash_buckets() -> None:
    observation, environment, budget, agents = state_for_fixture(unmet=True)
    first = invoke_candidate_for_fixture(1, "cap.inspect", "effect.read")
    second = invoke_candidate_for_fixture(2, "cap.unseen", "effect.write")
    first_vector = encode_state_action(observation, environment, budget, agents, first)
    second_vector = encode_state_action(observation, environment, budget, agents, second)
    capability_indices = [i for i, name in enumerate(FEATURE_NAMES) if name.startswith("candidate.capability_hash.")]
    effect_indices = [i for i, name in enumerate(FEATURE_NAMES) if name.startswith("candidate.effect_hash.")]
    required_indices = [i for i, name in enumerate(FEATURE_NAMES) if name.startswith("required_capability_hash.")]
    allowed_effect_indices = [
        i for i, name in enumerate(FEATURE_NAMES)
        if name.startswith("environment.allowed_effect_hash.")
    ]
    assert capability_indices and effect_indices
    assert required_indices and allowed_effect_indices
    assert not np.array_equal(first_vector[capability_indices], second_vector[capability_indices])
    assert not np.array_equal(first_vector[effect_indices], second_vector[effect_indices])
    assert first_vector[FEATURE_NAMES.index("candidate.capability_matches_required")] == 1.0
    assert second_vector[FEATURE_NAMES.index("candidate.capability_matches_required")] == 0.0
    assert first_vector[FEATURE_NAMES.index("candidate.effect_is_allowed")] == 1.0
    assert second_vector[FEATURE_NAMES.index("candidate.effect_is_allowed")] == 0.0
    assert first_vector[FEATURE_NAMES.index("candidate.capability_matches_agent_profile")] == 1.0
    assert second_vector[FEATURE_NAMES.index("candidate.capability_matches_agent_profile")] == 0.0
    assert first_vector.shape == second_vector.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(second_vector).all()
    assert all("cap.unseen" not in name and "effect.write" not in name for name in FEATURE_NAMES)
    assert np.count_nonzero(second_vector[capability_indices]) > 0

    changed_requirements = copy.deepcopy(observation)
    changed_requirements["required_capability_ids"] = ["cap.another"]
    required_vector = encode_state_action(changed_requirements, environment, budget, agents, first)
    assert not np.array_equal(first_vector[required_indices], required_vector[required_indices])
    changed_effects = copy.deepcopy(environment)
    changed_effects["allowed_effect_classes"] = ["effect.another"]
    allowed_effect_vector = encode_state_action(observation, changed_effects, budget, agents, first)
    assert not np.array_equal(first_vector[allowed_effect_indices], allowed_effect_vector[allowed_effect_indices])

    changed_agent = copy.deepcopy(agents)
    changed_agent[0]["capability_ids"] = ["cap.unseen"]
    third_vector = encode_state_action(observation, environment, budget, changed_agent, first)
    profile_indices = [
        i for i, name in enumerate(FEATURE_NAMES)
        if name.startswith("candidate.agent_capability_hash.")
    ]
    assert not np.array_equal(first_vector[profile_indices], third_vector[profile_indices])


def test_dataset_rejects_synthetic_fixture_in_normal_training_mode(tmp_path: Path) -> None:
    path = tmp_path / "synthetic-fixture.jsonl"
    write_synthetic_fixture(path)
    with pytest.raises(ValueError, match="synthetic fixture"):
        load_dataset(path)
    dataset = load_dataset(path, allow_fixture=True)
    assert dataset.kind == "synthetic_fixture"
    assert len(dataset.families["train"]) == 5
    assert len(dataset.families["validation"]) == 5
    assert len(dataset.families["test"]) == 5
    assert all(len(dataset.groups[split]) == 100 for split in ("train", "validation", "test"))


def test_dataset_rejects_family_leakage_and_unverified_labels(tmp_path: Path) -> None:
    path = tmp_path / "fixture.jsonl"
    rows = write_synthetic_fixture(path)
    rows[0]["family"] = rows[-1]["family"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one split|multiple families"):
        load_dataset(path, allow_fixture=True)

    rows = write_synthetic_fixture(path)
    rows[0]["verified"] = False
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="marked verified"):
        load_dataset(path, allow_fixture=True)


def test_dataset_rejects_reidentified_content_leakage(tmp_path: Path) -> None:
    path = tmp_path / "fixture.jsonl"
    rows = write_synthetic_fixture(path)
    source_decision_id = rows[0]["decision_id"]
    duplicates = []
    for source_row in rows:
        if source_row["decision_id"] != source_decision_id:
            continue
        clone = copy.deepcopy(source_row)
        clone["split"] = "test"
        clone["family"] = "test_family_reidentified"
        clone["scenario_id"] = "test.reidentified.scenario"
        clone["episode_id"] = "test.reidentified.episode"
        clone["decision_id"] = "test.reidentified.decision"
        clone["evidence_id"] = f"fixture-evidence.{clone['decision_id']}.{clone['candidate']['action_id']}"
        duplicates.append(clone)
    rows.extend(duplicates)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="identical decision content"):
        load_dataset(path, allow_fixture=True)


def test_verified_rows_require_manifest_and_check_receipt_replay_and_input_hashes(tmp_path: Path) -> None:
    data_path = tmp_path / "verified.jsonl"
    manifest_path = tmp_path / "verified.manifest.json"
    write_manifested_fixture(data_path, manifest_path)
    with pytest.raises(ValueError, match="require their collector manifest"):
        load_dataset(data_path)
    dataset = load_dataset(data_path, manifest_path=manifest_path)
    assert dataset.kind == "verified_action_traces"
    assert dataset.data_origin == "controlled_synthetic_scenarios"
    assert dataset.production_traffic is False
    assert dataset.manifest_sha256 is not None
    assert all(len(dataset.groups[split]) == 100 for split in ("train", "validation", "test"))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["evidence_records"][0]["receipt"]["passed"] = not manifest["evidence_records"][0]["receipt"]["passed"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the HostVerifier receipt contract"):
        load_dataset(data_path, manifest_path=manifest_path)


def test_fit_rejects_shared_family_episode_and_small_sample(tmp_path: Path) -> None:
    data_path = tmp_path / "fixture.jsonl"
    write_synthetic_fixture(data_path)
    dataset = load_dataset(data_path, allow_fixture=True)
    train_groups = dataset.groups["train"]
    validation_groups = dataset.groups["validation"]

    with pytest.raises(ValueError, match="families must be disjoint"):
        fit(train_groups, (replace(validation_groups[0], family=train_groups[0].family), *validation_groups[1:]))
    with pytest.raises(ValueError, match="episodes must be disjoint"):
        fit(train_groups, (replace(validation_groups[0], episode_id=train_groups[0].episode_id), *validation_groups[1:]))
    with pytest.raises(ValueError, match="at least 100 decisions"):
        fit(train_groups[:99], validation_groups[:99])


def test_fixture_fit_changes_weights_exports_and_selects_only_allowed_candidate(tmp_path: Path) -> None:
    data_path = tmp_path / "fixture.jsonl"
    write_synthetic_fixture(data_path)
    dataset = load_dataset(data_path, allow_fixture=True)
    scorer, details = fit(
        dataset.groups["train"],
        dataset.groups["validation"],
        seed=17,
        hidden_dim=12,
        epochs=40,
        learning_rate=0.02,
        patience=10,
    )
    assert details["initial_weights_sha256"] != details["trained_weights_sha256"]
    assert details["validation_metrics"]["decision_count"] == 100.0
    assert evaluate(scorer, dataset.groups["test"])["decision_count"] == 100.0

    model_path = tmp_path / "synthetic-fixture-scorer.onnx"
    artifact_hash, parity_error, parity_decisions = export_onnx(
        scorer, model_path, dataset.groups["validation"],
    )
    assert model_path.is_file()
    assert len(artifact_hash) == 64
    assert parity_error <= 1e-5
    assert parity_decisions == 100
    runtime = OnnxScorer(model_path, expected_sha256=artifact_hash)
    observation, environment, budget, agents = state_for_fixture(unmet=True)
    verify, finish = candidates_for_fixture(99)
    selected = select_candidate(
        runtime, observation, environment, budget, agents, [verify, finish],
        host_allowed_action_ids={verify["action_id"], finish["action_id"]},
    )
    assert selected in {verify["action_id"], finish["action_id"]}
    with pytest.raises(ValueError, match="not match"):
        OnnxScorer(model_path, expected_sha256="0" * 64)


def test_selector_rejects_candidate_outside_host_allowlist() -> None:
    observation, environment, budget, agents = state_for_fixture(unmet=True)
    unsafe = invoke_candidate_for_fixture(1, "cap.inspect", "effect.write")
    with pytest.raises(ValueError, match="outside the host allowlist"):
        select_candidate(
            object(), observation, environment, budget, agents, [unsafe],
            host_allowed_action_ids={"some.other.action"},
        )


def test_onnx_loader_rejects_a_different_feature_schema_id(tmp_path: Path) -> None:
    import onnx

    data_path = tmp_path / "fixture.jsonl"
    write_synthetic_fixture(data_path)
    dataset = load_dataset(data_path, allow_fixture=True)
    scorer, _ = fit(dataset.groups["train"], dataset.groups["validation"], epochs=2, patience=1)
    model_path = tmp_path / "model.onnx"
    export_onnx(scorer, model_path, dataset.groups["validation"])
    model = onnx.load(model_path)
    for prop in model.metadata_props:
        if prop.key == "feature_schema_id":
            prop.value = "different-feature-schema"
    onnx.save_model(model, model_path)
    with pytest.raises(ValueError, match="feature schema ID"):
        OnnxScorer(model_path)
