"""End-to-end checks for controlled, independently verified collection."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from models.loran.training.collect_data import (
    FAMILY_PROFILES,
    OPERATIONS,
    SPLIT_FAMILIES,
    _agent_catalog,
    _budget,
    _candidates,
    _cli_summary,
    _environment,
    _observation,
    build_dataset,
    write_dataset,
)
from models.loran.training.features import encode_state_action
from models.loran.training.train import load_dataset


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def test_collector_emits_sufficient_balanced_host_verified_replayable_data(tmp_path: Path) -> None:
    rows, manifest = build_dataset()
    protocol = manifest["replay_protocol"]
    summary = protocol["dataset_summary"]

    assert len(rows) == 900
    assert manifest["dataset_kind"] == "verified_action_traces"
    assert manifest["data_origin"] == "controlled_synthetic_scenarios"
    assert manifest["production_traffic"] is False
    assert summary["user_text_present"] is False
    assert summary["gemini_used"] is False
    assert summary["decision_count"] == 300
    assert summary["decision_count_by_split"] == {"train": 100, "validation": 100, "test": 100}
    assert all(len(families) >= 5 for families in manifest["replay_protocol"]["dataset_summary"]["families_by_split"].values())
    assert len(FAMILY_PROFILES) == 15
    profile_signatures = {
        tuple(profile[key] for key in (
            "effort", "ambiguity", "risk", "confidence", "scopes", "retrieved", "conflicts",
            "agent_success", "agent_observations", "agent_latency_ms",
        ))
        for profile in FAMILY_PROFILES.values()
    }
    assert len(profile_signatures) == 15

    split_families: dict[str, set[str]] = defaultdict(set)
    candidates_per_decision: dict[str, list[dict]] = defaultdict(list)
    positive_operation_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        split_families[row["split"]].add(row["family"])
        candidates_per_decision[row["decision_id"]].append(row)
        assert row["verified"] is True
        assert row["verifier"] == "independent_tool"
        assert row["dataset_kind"] == "verified_action_traces"
        assert row["budget"]
        assert set(row["environment"]["allowed_effect_classes"]) == {
            "effect.workspace.write", "effect.memory.write", "effect.draft.create",
        }
        if row["label"] == 1:
            positive_operation_counts[row["split"]][row["candidate"]["capability_id"]] += 1

    split_names = tuple(SPLIT_FAMILIES)
    for left_index, left in enumerate(split_names):
        assert len(split_families[left]) >= 5
        for right in split_names[left_index + 1:]:
            assert split_families[left].isdisjoint(split_families[right])
    assert len(candidates_per_decision) == 300
    for decision_rows in candidates_per_decision.values():
        assert len(decision_rows) == 3
        assert sum(row["label"] for row in decision_rows) == 1
        # Candidate capability is coherent with the state. Only the one required
        # capability matches; all three effect classes remain allowed.
        required = decision_rows[0]["observation"]["required_capability_ids"]
        assert sum(row["candidate"]["capability_id"] in required for row in decision_rows) == 1

    evidence_records = manifest["evidence_records"]
    assert len(evidence_records) == 900
    records_by_decision: dict[str, list[dict]] = defaultdict(list)
    operations = Counter()
    for record in evidence_records:
        records_by_decision[record["decision_id"]].append(record)
        operations[record["operation"]] += 1
        assert record["verification_passed"] is True
        assert record["host_check_passed"] is (record["label"] == 1)
        assert record["initial_state_identity"] == f"snapshot.{record['initial_state_sha256']}"
        assert record["verification_sha256"] == hashlib.sha256(_canonical(record["receipt"])).hexdigest()
        envelope = {
            "schema": "loran-evidence-envelope-v1",
            "decision_id": record["decision_id"],
            "action_id": record["action_id"],
            "input_sha256": record["input_sha256"],
            "initial_state_sha256": record["initial_state_sha256"],
            "resulting_state_sha256": record["resulting_state_sha256"],
            "verification_sha256": record["verification_sha256"],
        }
        assert record["evidence_id"] == hashlib.sha256(_canonical(envelope)).hexdigest()
        assert record["receipt"]["passed"] is record["host_check_passed"]
        assert len(record["receipt"]["checks"]) == 1
    assert operations == Counter({"file": 300, "fact": 300, "draft": 300})
    assert all(len({record["initial_state_sha256"] for record in group}) == 1 for group in records_by_decision.values())
    assert all(len(group) == 3 for group in records_by_decision.values())
    for split, positives in positive_operation_counts.items():
        assert len(positives) == len(OPERATIONS)
        assert max(positives.values()) - min(positives.values()) <= 1

    replay_scenarios = protocol["scenarios"]
    assert len(replay_scenarios) == 300
    assert all(len(scenario["candidates"]) == 3 for scenario in replay_scenarios)
    assert all(scenario["initial_state"]["drafts"] == [] for scenario in replay_scenarios)
    replay_keys = {
        (scenario["decision_id"], candidate["action_id"])
        for scenario in replay_scenarios
        for candidate in scenario["candidates"]
    }
    row_keys = {(row["decision_id"], row["candidate"]["action_id"]) for row in rows}
    assert replay_keys == row_keys
    assert protocol["sandbox"]["external_send"] is False
    assert protocol["sandbox"]["reset_before_each_candidate"] is True
    assert hashlib.sha256(_canonical(protocol)).hexdigest() == manifest["replay_protocol_sha256"]

    data_path = tmp_path / "loran-supervised-pairs-v1.jsonl"
    manifest_path = write_dataset(data_path, rows, manifest)
    dataset = load_dataset(data_path, manifest_path=manifest_path)
    assert len(dataset.groups["train"]) == 100
    assert len(dataset.groups["validation"]) == 100
    assert len(dataset.groups["test"]) == 100
    assert len(dataset.families["train"]) == len(dataset.families["validation"]) == len(dataset.families["test"]) == 5
    with pytest.raises(FileExistsError):
        write_dataset(data_path, rows, manifest)


def test_collector_refuses_to_build_below_training_sample_floor() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        build_dataset(scenarios_per_family=19)


def test_family_profiles_are_observable_to_the_encoder() -> None:
    encoded = []
    for family in FAMILY_PROFILES:
        encoded.append(encode_state_action(
            _observation("file", 0, family),
            _environment("file"),
            _budget(0),
            _agent_catalog(family),
            _candidates(0)[0],
        ).tobytes())
    assert len(set(encoded)) == len(FAMILY_PROFILES)


def test_cli_summary_reads_the_nested_manifest_summary() -> None:
    manifest = {
        "data_origin": "controlled_synthetic_scenarios",
        "jsonl_sha256": "a" * 64,
        "replay_protocol": {
            "dataset_summary": {
                "decision_count": 300,
                "candidate_count": 900,
                "candidate_operations_executed": {
                    "filesystem_write": 300,
                    "sqlite_fact_write": 300,
                    "http_loopback_draft": 300,
                },
            },
        },
    }
    summary = _cli_summary(Path("dataset.jsonl"), Path("dataset.manifest.json"), manifest)
    assert summary["decisions"] == 300
    assert summary["candidate_rows"] == 900
    assert summary["host_verified_operations"]["http_loopback_draft"] == 300
    assert summary["synthetic_controlled_data"] is True
