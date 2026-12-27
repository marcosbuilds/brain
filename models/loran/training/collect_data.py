"""Collect a small, host-verified local action-pair dataset for Loran.

All scenarios are controlled synthetic lab inputs. Each candidate is executed
against the same resettable local sandbox, and its label comes only from the
sandbox's independent ``HostVerifier``. This is not production traffic or a
claim about model quality.

Run from the Brain root with::

    python -m models.loran.training.collect_data

The CLI writes JSONL and an evidence manifest under the ignored
``local/brain/runtime/brain-loran/training/`` directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from braincore.paths import LOCAL_ROOT

from .features import encode_state_action
from .sandbox import LocalOperationSandbox


DATASET_SCHEMA = "loran-supervised-pairs-v1"
DATASET_KIND = "verified_action_traces"
VERIFIER = "independent_tool"
SCENARIOS_PER_FAMILY = 20
OPERATIONS = ("file", "fact", "draft")
CAPABILITIES = {
    "file": "cap.workspace.file.write",
    "fact": "cap.memory.fact.write",
    "draft": "cap.draft.create",
}
EFFECTS = {
    "file": "effect.workspace.write",
    "fact": "effect.memory.write",
    "draft": "effect.draft.create",
}
AGENTS = {
    "file": "agent.local_file",
    "fact": "agent.local_fact",
    "draft": "agent.local_draft",
}
OUTPUTS = {
    "file": "output.file_write_receipt",
    "fact": "output.fact_write_receipt",
    "draft": "output.draft_receipt",
}
SPLIT_FAMILIES = {
    "train": (
        "family.catalog_state", "family.preference_state", "family.inventory_state",
        "family.ledger_state", "family.archive_state",
    ),
    "validation": (
        "family.schedule_state", "family.project_state", "family.memory_state",
        "family.signal_state", "family.batch_state",
    ),
    "test": (
        "family.activity_state", "family.workspace_state", "family.records_state",
        "family.approval_state", "family.snapshot_state",
    ),
}
FAMILY_PROFILES: dict[str, dict[str, Any]] = {
    "family.catalog_state": {
        "effort": "low", "ambiguity": "low", "risk": "low", "confidence": 0.98,
        "scopes": 1, "retrieved": 0, "conflicts": 0, "agent_success": 0.55,
        "agent_observations": 0, "agent_latency_ms": 20,
    },
    "family.preference_state": {
        "effort": "medium", "ambiguity": "medium", "risk": "moderate", "confidence": 0.88,
        "scopes": 2, "retrieved": 1, "conflicts": 0, "agent_success": 0.61,
        "agent_observations": 12, "agent_latency_ms": 75,
    },
    "family.inventory_state": {
        "effort": "high", "ambiguity": "low", "risk": "moderate", "confidence": 0.94,
        "scopes": 3, "retrieved": 2, "conflicts": 1, "agent_success": 0.73,
        "agent_observations": 40, "agent_latency_ms": 130,
    },
    "family.schedule_state": {
        "effort": "extra", "ambiguity": "high", "risk": "moderate", "confidence": 0.81,
        "scopes": 4, "retrieved": 3, "conflicts": 1, "agent_success": 0.67,
        "agent_observations": 24, "agent_latency_ms": 210,
    },
    "family.project_state": {
        "effort": "medium", "ambiguity": "high", "risk": "high", "confidence": 0.76,
        "scopes": 5, "retrieved": 5, "conflicts": 2, "agent_success": 0.72,
        "agent_observations": 80, "agent_latency_ms": 510,
    },
    "family.memory_state": {
        "effort": "max", "ambiguity": "medium", "risk": "low", "confidence": 0.91,
        "scopes": 6, "retrieved": 4, "conflicts": 0, "agent_success": 0.64,
        "agent_observations": 18, "agent_latency_ms": 320,
    },
    "family.activity_state": {
        "effort": "high", "ambiguity": "unknown", "risk": "moderate", "confidence": 0.79,
        "scopes": 7, "retrieved": 6, "conflicts": 2, "agent_success": 0.69,
        "agent_observations": 55, "agent_latency_ms": 880,
    },
    "family.workspace_state": {
        "effort": "extra", "ambiguity": "low", "risk": "high", "confidence": 0.86,
        "scopes": 8, "retrieved": 7, "conflicts": 1, "agent_success": 0.77,
        "agent_observations": 120, "agent_latency_ms": 1440,
    },
    "family.records_state": {
        "effort": "max", "ambiguity": "high", "risk": "moderate", "confidence": 0.83,
        "scopes": 9, "retrieved": 9, "conflicts": 3, "agent_success": 0.58,
        "agent_observations": 6, "agent_latency_ms": 2700,
    },
    "family.ledger_state": {
        "effort": "low", "ambiguity": "medium", "risk": "high", "confidence": 0.72,
        "scopes": 10, "retrieved": 1, "conflicts": 1, "agent_success": 0.66,
        "agent_observations": 32, "agent_latency_ms": 430,
    },
    "family.archive_state": {
        "effort": "high", "ambiguity": "high", "risk": "low", "confidence": 0.66,
        "scopes": 11, "retrieved": 8, "conflicts": 4, "agent_success": 0.81,
        "agent_observations": 96, "agent_latency_ms": 720,
    },
    "family.signal_state": {
        "effort": "extra", "ambiguity": "unknown", "risk": "high", "confidence": 0.89,
        "scopes": 12, "retrieved": 2, "conflicts": 1, "agent_success": 0.63,
        "agent_observations": 15, "agent_latency_ms": 1080,
    },
    "family.batch_state": {
        "effort": "max", "ambiguity": "low", "risk": "low", "confidence": 0.95,
        "scopes": 13, "retrieved": 10, "conflicts": 1, "agent_success": 0.75,
        "agent_observations": 64, "agent_latency_ms": 1720,
    },
    "family.approval_state": {
        "effort": "low", "ambiguity": "high", "risk": "moderate", "confidence": 0.78,
        "scopes": 14, "retrieved": 11, "conflicts": 5, "agent_success": 0.57,
        "agent_observations": 9, "agent_latency_ms": 2310,
    },
    "family.snapshot_state": {
        "effort": "medium", "ambiguity": "unknown", "risk": "low", "confidence": 0.87,
        "scopes": 15, "retrieved": 12, "conflicts": 2, "agent_success": 0.7,
        "agent_observations": 48, "agent_latency_ms": 3560,
    },
}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _observation(operation: str, variant: int, family: str) -> dict[str, Any]:
    profile = FAMILY_PROFILES[family]
    return {
        "phase": "in_progress",
        "task_kind_id": "task." + family.removeprefix("family."),
        "required_capability_ids": [CAPABILITIES[operation]],
        "effort_level": profile["effort"],
        "intake": {
            "confidence": profile["confidence"],
            "ambiguity": profile["ambiguity"],
            "missing_critical_fields": 0,
            "risk_class": profile["risk"],
            "external_effect_required": False,
        },
        "goal_criteria": [{
            "criterion_id": f"goal.complete.{operation}",
            "status": "unmet",
            "evidence_count": 0,
            "source_ref_count": 0,
        }],
        "memory": {
            "retrieved_candidate_count": profile["retrieved"],
            "conflict_count": profile["conflicts"],
            "allowed_scope_ids": [f"scope.{family.removeprefix('family.').replace('_', '-')}.{index}"
                                  for index in range(profile["scopes"])],
            "retrieved_refs": [],
        },
        "pending_user_question": False,
        "recent_events": ([{
            "sequence": 0,
            "event_kind": "verification_result",
            "status": "succeeded",
            "evidence_count": 1,
            "result_confidence": 0.9,
            "latency_ms": 8,
        }] if variant % 2 else []),
    }


def _environment(operation: str) -> dict[str, Any]:
    # All three local effects are authorized. The required capability identifies
    # the task; the host verifier decides which operation actually met its goal.
    return {
        "privacy_mode": "local_only",
        "progress_mode": "milestones_only",
        "max_parallel_actions": 1,
        "allowed_effect_classes": [EFFECTS[item] for item in OPERATIONS],
    }


def _budget(variant: int) -> dict[str, Any]:
    return {
        "remaining_agent_calls": 3,
        "remaining_output_tokens": 2048 + (variant % 4) * 128,
        "remaining_latency_ms": 12000,
        "remaining_cost": 0.0,
        "remaining_parallel_slots": 1,
    }


def _agent_catalog(family: str) -> list[dict[str, Any]]:
    profile = FAMILY_PROFILES[family]
    return [{
        "agent_id": AGENTS[operation],
        "capability_ids": [CAPABILITIES[operation]],
        "output_contract_id": OUTPUTS[operation],
        "availability": "available",
        "privacy_tier": "local_only",
        "observed_success_rate": profile["agent_success"],
        "observation_count": profile["agent_observations"],
        "latency_p50_ms": profile["agent_latency_ms"],
        "cost_per_1k_output_tokens": 0.0,
    } for operation in OPERATIONS]


def _candidates(variant: int) -> list[dict[str, Any]]:
    return [{
        "action_id": f"action.{operation}.{variant:04d}",
        "kind": "invoke_agent",
        "agent_id": AGENTS[operation],
        "capability_id": CAPABILITIES[operation],
        "input_ref_id": f"input.{operation}.controlled",
        "output_contract_id": OUTPUTS[operation],
        "effect_class": EFFECTS[operation],
        "estimated_latency_ms": 100,
        "estimated_output_tokens": 64,
        "estimated_cost": 0.0,
        "requires_remote_processing": False,
        "requires_host_approval": False,
    } for operation in OPERATIONS]


def _scenario_values(family: str, variant: int) -> dict[str, str]:
    family_token = family.removeprefix("family.").replace("_", "-")
    token = f"{family_token}-{variant:04d}"
    return {
        "family_token": family_token,
        "owner": f"owner-{family_token}",
        "key": f"fact-{variant:04d}",
        "target_value": f"controlled-value-{token}",
        "side_value": f"controlled-side-{token}",
        "target_file": "records/target.txt",
        "side_file": "records/side.txt",
        "target_file_content": f"controlled-record-{token}\n",
        "side_file_content": f"controlled-side-record-{token}\n",
        "draft_owner": f"owner-{family_token}",
        "draft_to": f"recipient-{variant:04d}@example.invalid",
        "draft_text": f"controlled-draft-{token}",
        "draft_due": f"slot-{variant:04d}",
        "side_draft_text": f"controlled-side-draft-{token}",
    }


def _task_expectation(operation: str, values: dict[str, str]) -> dict[str, Any]:
    if operation == "file":
        return {
            "type": "file_equals",
            "path": values["target_file"],
            "content": values["target_file_content"],
        }
    if operation == "fact":
        return {
            "type": "fact_equals",
            "owner": values["owner"],
            "key": values["key"],
            "value": values["target_value"],
        }
    # The draft ID is attached at execution time by the candidate that creates it.
    return {"type": "draft_equals", "draft": {
        "owner": values["draft_owner"],
        "to": values["draft_to"],
        "text": values["draft_text"],
        "due": values["draft_due"],
        "send": False,
    }}


def _candidate_inputs(operation: str, target_operation: str, values: dict[str, str]) -> dict[str, str]:
    if operation == "file":
        is_target = target_operation == "file"
        return {
            "path": values["target_file"] if is_target else values["side_file"],
            "content": values["target_file_content"] if is_target else values["side_file_content"],
        }
    if operation == "fact":
        is_target = target_operation == "fact"
        return {
            "owner": values["owner"],
            "key": values["key"] if is_target else f"side-{values['key']}",
            "value": values["target_value"] if is_target else values["side_value"],
        }
    is_target = target_operation == "draft"
    return {
        "owner": values["draft_owner"],
        "to": values["draft_to"],
        "text": values["draft_text"] if is_target else values["side_draft_text"],
        "due": values["draft_due"],
    }


def apply_candidate_operation(
    sandbox: LocalOperationSandbox, operation: str, inputs: dict[str, str],
) -> dict[str, Any] | None:
    """Run one replay-protocol operation inside a caller-created sandbox."""
    if operation == "file":
        return sandbox.write_file(inputs["path"], inputs["content"])
    if operation == "fact":
        sandbox.put_fact(inputs["owner"], inputs["key"], inputs["value"])
        return None
    if operation == "draft":
        return sandbox.create_draft(inputs["owner"], inputs["to"], inputs["text"], inputs["due"])
    raise ValueError("unsupported replay operation")


def execute_candidate_and_verify(
    sandbox: LocalOperationSandbox,
    operation: str,
    target_operation: str,
    values: dict[str, str],
    missing_draft_id: str,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Perform one real local operation; let HostVerifier supply the label."""
    inputs = _candidate_inputs(operation, target_operation, values)
    operation_receipt = apply_candidate_operation(sandbox, operation, inputs)
    expectation = _task_expectation(target_operation, values)
    if target_operation == "draft":
        if operation != "draft" or operation_receipt is None:
            # A deterministic absent opaque ID makes each independent receipt
            # unique and replayable without revealing any payload text.
            expectation["draft_id"] = missing_draft_id
        else:
            expectation["draft_id"] = operation_receipt["draft_id"]
    return sandbox.verifier.verify([expectation]), inputs, expectation


def _seed_scenario(
    sandbox: LocalOperationSandbox,
    initial_files: dict[str, str],
    initial_facts: dict[tuple[str, str], str],
) -> str:
    reset = sandbox.reset()
    if not reset["matches_initial"] or reset["state_hash"] != sandbox.initial_state_hash:
        raise RuntimeError("sandbox reset did not reproduce its collection baseline")
    for path, content in sorted(initial_files.items()):
        sandbox.write_file(path, content)
    for (owner, key), value in sorted(initial_facts.items()):
        sandbox.put_fact(owner, key, value)
    return sandbox.state_hash()


def build_dataset(*, scenarios_per_family: int = SCENARIOS_PER_FAMILY) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run controlled scenarios and return verified rows plus replay evidence."""
    if type(scenarios_per_family) is not int or scenarios_per_family < 20:
        raise ValueError("scenarios_per_family must be at least 20 to meet the training sample floor")
    if any(len(families) < 5 for families in SPLIT_FAMILIES.values()):
        raise RuntimeError("the training data contract requires at least five families per split")

    rows: list[dict[str, Any]] = []
    evidence_records: list[dict[str, Any]] = []
    replay_scenarios: list[dict[str, Any]] = []
    operation_counts = {"filesystem_write": 0, "sqlite_fact_write": 0, "http_loopback_draft": 0}
    split_decisions: dict[str, int] = {split: 0 for split in SPLIT_FAMILIES}
    split_action_counts = {split: {operation: 0 for operation in OPERATIONS} for split in SPLIT_FAMILIES}
    split_positive_counts = {split: {operation: 0 for operation in OPERATIONS} for split in SPLIT_FAMILIES}
    allowed_files = ("records/target.txt", "records/side.txt")

    # The server is local and shared only to keep collection fast. Each
    # candidate still gets a full reset and the exact same scenario snapshot.
    with LocalOperationSandbox(
        allowed_files=allowed_files,
        environment_id="loran-controlled-training",
    ) as sandbox:
        baseline_state_sha256 = sandbox.initial_state_hash
        for split, families in SPLIT_FAMILIES.items():
            for family_index, family in enumerate(families):
                for variant in range(scenarios_per_family):
                    global_variant = family_index * scenarios_per_family + variant
                    target_operation = OPERATIONS[(variant + family_index) % len(OPERATIONS)]
                    scenario_id = f"scenario.{split}.{family.removeprefix('family.')}.{variant:04d}"
                    episode_id = f"episode.{split}.{family.removeprefix('family.')}.{variant:04d}"
                    decision_id = f"decision.{split}.{family.removeprefix('family.')}.{variant:04d}"
                    values = _scenario_values(family, variant)
                    initial_files = {
                        values["target_file"]: f"initial-target-{values['family_token']}-{variant:04d}\n",
                        values["side_file"]: f"initial-side-{values['family_token']}-{variant:04d}\n",
                    }
                    initial_facts = {
                        (values["owner"], values["key"]): f"initial-fact-{values['family_token']}-{variant:04d}",
                    }
                    observation = _observation(target_operation, global_variant, family)
                    environment = _environment(target_operation)
                    budget = _budget(global_variant)
                    agent_catalog = _agent_catalog(family)
                    candidates = _candidates(global_variant)
                    scenario_state_sha256 = _seed_scenario(sandbox, initial_files, initial_facts)
                    goal = _task_expectation(target_operation, values)

                    candidate_results: list[tuple[dict[str, Any], str, dict[str, str], dict[str, Any], str, str, str]] = []
                    replay_candidates: list[dict[str, Any]] = []
                    for candidate, operation in zip(candidates, OPERATIONS, strict=True):
                        # Recreate the same seeded snapshot for every branch.
                        before_sha256 = _seed_scenario(sandbox, initial_files, initial_facts)
                        if before_sha256 != scenario_state_sha256:
                            raise RuntimeError("candidate reset did not reproduce the scenario initial state")
                        input_sha256 = _sha256(_canonical({
                            "observation": observation,
                            "environment": environment,
                            "budget": budget,
                            "agent_catalog": agent_catalog,
                            "candidate": candidate,
                        }))
                        missing_draft_id = hashlib.sha256(
                            f"{decision_id}\0{candidate['action_id']}".encode("utf-8")
                        ).hexdigest()[:32]
                        receipt, inputs, verification_expectation = execute_candidate_and_verify(
                            sandbox, operation, target_operation, values, missing_draft_id,
                        )
                        resulting_state_sha256 = sandbox.state_hash()
                        verification_sha256 = _sha256(_canonical(receipt))
                        host_check_passed = receipt.get("passed") is True
                        envelope = {
                            "schema": "loran-evidence-envelope-v1",
                            "decision_id": decision_id,
                            "action_id": candidate["action_id"],
                            "input_sha256": input_sha256,
                            "initial_state_sha256": scenario_state_sha256,
                            "resulting_state_sha256": resulting_state_sha256,
                            "verification_sha256": verification_sha256,
                        }
                        evidence_id = _sha256(_canonical(envelope))
                        candidate_results.append((
                            candidate, operation, inputs, receipt, resulting_state_sha256, input_sha256, evidence_id,
                        ))
                        split_action_counts[split][operation] += 1
                        if host_check_passed:
                            split_positive_counts[split][operation] += 1
                        operation_counts[{
                            "file": "filesystem_write",
                            "fact": "sqlite_fact_write",
                            "draft": "http_loopback_draft",
                        }[operation]] += 1
                        evidence_records.append({
                            "evidence_id": evidence_id,
                            "verification_sha256": verification_sha256,
                            "decision_id": decision_id,
                            "action_id": candidate["action_id"],
                            "input_sha256": input_sha256,
                            "initial_state_sha256": scenario_state_sha256,
                            "initial_state_identity": "snapshot." + scenario_state_sha256,
                            "resulting_state_sha256": resulting_state_sha256,
                            "verification_passed": True,
                            "host_check_passed": host_check_passed,
                            "label": int(host_check_passed),
                            "operation": operation,
                            "receipt": receipt,
                        })
                        replay_candidates.append({
                            "decision_id": decision_id,
                            "action_id": candidate["action_id"],
                            "action": candidate,
                            "operation": operation,
                            "inputs": inputs,
                            "verification_expectation": (
                                {**verification_expectation, "draft_id": "attach_returned_draft_id"}
                                if target_operation == "draft" and operation == "draft"
                                else verification_expectation
                            ),
                        })

                    winners = [result for result in candidate_results if result[3].get("passed") is True]
                    if len(winners) != 1:
                        raise RuntimeError(f"independent verification did not produce exactly one winner for {decision_id}")
                    split_decisions[split] += 1
                    replay_scenarios.append({
                        "scenario_id": scenario_id,
                        "decision_id": decision_id,
                        "split": split,
                        "family": family,
                        "target_operation": target_operation,
                        "initial_state_sha256": scenario_state_sha256,
                        "initial_state_identity": "snapshot." + scenario_state_sha256,
                        "initial_state": {
                            "files": initial_files,
                            "facts": [
                                {"owner": owner, "key": key, "value": value}
                                for (owner, key), value in sorted(initial_facts.items())
                            ],
                            "drafts": [],
                        },
                        "observation": observation,
                        "environment": environment,
                        "budget": budget,
                        "agent_catalog": agent_catalog,
                        "goal_expectation": goal,
                        "candidates": replay_candidates,
                    })
                    for candidate, operation, _inputs, receipt, _after, _input_sha256, evidence_id in candidate_results:
                        # Encoder validation catches malformed contract records.
                        encode_state_action(observation, environment, budget, agent_catalog, candidate)
                        rows.append({
                            "schema": DATASET_SCHEMA,
                            "dataset_kind": DATASET_KIND,
                            "split": split,
                            "family": family,
                            "scenario_id": scenario_id,
                            "episode_id": episode_id,
                            "decision_id": decision_id,
                            "observation": observation,
                            "environment": environment,
                            "budget": budget,
                            "agent_catalog": agent_catalog,
                            "candidate": candidate,
                            "label": int(receipt["passed"] is True),
                            "verified": True,
                            "verifier": VERIFIER,
                            "evidence_id": evidence_id,
                        })

    jsonl_bytes = b"".join(_canonical(row) + b"\n" for row in rows)
    replay_protocol = {
        "schema": "loran-local-replay-protocol-v1",
        "sandbox": {
            "allowed_files": list(allowed_files),
            "network": "fixed loopback draft API only",
            "external_send": False,
            "reset_before_each_candidate": True,
            "reset_baseline_sha256": baseline_state_sha256,
        },
        "operations": {
            "file": "write one allowlisted UTF-8 file",
            "fact": "write one scoped SQLite owner/key fact",
            "draft": "POST one non-sending draft to the sandbox loopback API",
        },
        "verification": "Call HostVerifier.verify with each scenario goal; the returned receipt alone supplies the candidate label.",
        "paired_evaluation": (
            "For both baseline and Loran, replay the exact observation, candidate list, initial_state, and goal_expectation; "
            "reset and reseed before every candidate, then use the same HostVerifier. Do not give either scorer the receipt."
        ),
        "dataset_summary": {
            "user_text_present": False,
            "gemini_used": False,
            "families_by_split": {split: list(families) for split, families in SPLIT_FAMILIES.items()},
            "family_profiles": FAMILY_PROFILES,
            "decision_count_by_split": split_decisions,
            "action_count_by_split": split_action_counts,
            "positive_count_by_operation_and_split": split_positive_counts,
            "decision_count": sum(split_decisions.values()),
            "candidate_count": len(rows),
            "candidate_operations_executed": operation_counts,
            "candidate_operations_total": sum(operation_counts.values()),
            "labels": {
                "positive_rows": sum(row["label"] for row in rows),
                "negative_rows": len(rows) - sum(row["label"] for row in rows),
                "one_verified_winner_per_decision": True,
            },
            "evidence_record_count": len(evidence_records),
        },
        "interpretation": (
            "Pilot training data only: local file, SQLite and loopback HTTP operations were actually "
            "executed and checked by HostVerifier. The scenario families, states, operations and payloads are "
            "controlled and synthetic; these records are not real-user traffic or evidence of comparative model performance."
        ),
        "scenarios": replay_scenarios,
    }
    replay_protocol_sha256 = _sha256(_canonical(replay_protocol))
    manifest = {
        "schema": "loran-local-training-manifest-v1",
        "dataset_schema": DATASET_SCHEMA,
        "dataset_kind": DATASET_KIND,
        "data_origin": "controlled_synthetic_scenarios",
        "production_traffic": False,
        "verifier": VERIFIER,
        "evidence_records": evidence_records,
        "replay_protocol": replay_protocol,
        "replay_protocol_sha256": replay_protocol_sha256,
        "jsonl_sha256": _sha256(jsonl_bytes),
    }
    return rows, manifest


def _training_directory() -> Path:
    return LOCAL_ROOT / "runtime" / "brain-loran" / "training"


def _require_under_training(path: Path, root: Path) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError("CLI outputs must stay under local/brain/runtime/brain-loran/training") from error
    return resolved


def write_dataset(output_path: Path, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> Path:
    """Write a checksum-bound JSONL/manifest pair without overwriting either."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical(row) + b"\n" for row in rows)
    if _sha256(payload) != manifest["jsonl_sha256"]:
        raise ValueError("manifest checksum does not match generated JSONL")
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    created_output = False
    created_manifest = False
    try:
        # Exclusive creation protects existing artifacts even if two collectors
        # race after the preflight check. A partial pair is rolled back on errors.
        with output_path.open("xb") as output_file:
            created_output = True
            output_file.write(payload)
            output_file.flush()
            os.fsync(output_file.fileno())
        with manifest_path.open("xb") as manifest_file:
            created_manifest = True
            manifest_file.write(manifest_payload)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
    except BaseException:
        if created_manifest:
            manifest_path.unlink(missing_ok=True)
        if created_output:
            output_path.unlink(missing_ok=True)
        raise
    return manifest_path


def _cli_summary(output_path: Path, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    summary = manifest["replay_protocol"]["dataset_summary"]
    return {
        "jsonl": str(output_path),
        "manifest": str(manifest_path),
        "decisions": summary["decision_count"],
        "candidate_rows": summary["candidate_count"],
        "host_verified_operations": summary["candidate_operations_executed"],
        "dataset_sha256": manifest["jsonl_sha256"],
        "synthetic_controlled_data": manifest["data_origin"] == "controlled_synthetic_scenarios",
    }


def main(argv: list[str] | None = None) -> int:
    training_directory = _training_directory()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=training_directory / "loran-supervised-pairs-v1.jsonl",
        help="JSONL output path inside local/brain/runtime/brain-loran/training/",
    )
    args = parser.parse_args(argv)
    output_path = _require_under_training(args.output, training_directory)
    rows, manifest = build_dataset()
    manifest_path = write_dataset(output_path, rows, manifest)
    print(json.dumps(_cli_summary(output_path, manifest_path, manifest), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
