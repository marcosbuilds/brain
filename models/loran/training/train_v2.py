"""Train a leakage-reduced Loran policy from receipt-consistent outcomes.

This version trains independent binary outcomes per candidate, so a decision
may have zero, one, or several successful candidates. It never trains from the
v1 single-winner dataset. Dataset rows preserve typed pre-action inputs so
features can be recomputed, plus content-bound verification receipts. Candidate
IDs are bookkeeping only and never model inputs. Receipt hashes bind contents
but do not authenticate who produced them or re-execute a workspace. Real-data
provenance needs an independent runner/replay attestation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Protocol

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from .features_v2 import (
    FEATURE_ENCODER_SHA256_V2,
    FEATURE_NAMES_V2,
    FEATURE_SCHEMA_ID_V2,
    FEATURE_SCHEMA_SHA256_V2,
    STRATEGY_CLASSES_V2,
    encode_state_action_v2,
)


DATASET_SCHEMA_V2 = "loran-supervised-candidate-outcomes-v2"
DATASET_KIND_V2 = "verified_candidate_outcomes"
MANIFEST_SCHEMA_V2 = "loran-candidate-outcomes-manifest-v2"
SPLITS = ("train", "validation", "test")
VERIFIERS = {"deterministic_gold", "human_review", "independent_tool"}
OUTCOMES = {"passed", "failed"}
MIN_FAMILIES_PER_SPLIT = 5
MIN_DECISIONS_PER_SPLIT = 100
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ROW_FIELDS = {
    "schema", "dataset_kind", "split", "family", "task_id", "decision_id",
    "candidate_id", "feature_context_sha256", "workspace_snapshot_sha256", "task_spec_sha256",
    "permissions_sha256", "budget_sha256", "grader_sha256", "candidate_config_sha256",
    "resulting_snapshot_sha256", "execution_trace_sha256", "feature_schema_id",
    "feature_input", "outcome", "receipt", "receipt_sha256",
}
RECEIPT_SCHEMA_V2 = "loran-candidate-verification-receipt-v2"
RECEIPT_FIELDS_V2 = {
    "schema", "verifier", "run_id", "task_id", "decision_id", "candidate_id",
    "feature_context_sha256", "workspace_snapshot_sha256", "task_spec_sha256",
    "permissions_sha256", "budget_sha256", "grader_sha256", "candidate_config_sha256",
    "resulting_snapshot_sha256", "execution_trace_sha256", "execution_status", "outcome",
    "checks_passed", "checks_total",
}
REPLAY_PROTOCOL_FIELDS_V2 = {
    "schema", "candidate_isolation", "same_snapshot", "same_task_budget",
    "same_continuation", "independent_grader", "host_authorized_candidates",
    "executor_sha256", "verifier_engine_sha256",
}
MANIFEST_FIELDS = {
    "schema", "dataset_schema", "dataset_kind", "data_origin", "production_traffic",
    "verifier", "jsonl_sha256", "feature_schema_id", "feature_schema_sha256",
    "feature_encoder_sha256", "family_assignment", "evidence_records", "candidate_generation_sha256",
    "executor_sha256", "verifier_engine_sha256", "replay_protocol", "replay_protocol_sha256",
}


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


@dataclass(frozen=True)
class CandidateOutcome:
    candidate_id: str
    features: np.ndarray
    label: int
    receipt_sha256: str


@dataclass(frozen=True)
class DecisionGroup:
    split: str
    family: str
    task_id: str
    decision_id: str
    candidates: tuple[CandidateOutcome, ...]


@dataclass(frozen=True)
class Dataset:
    sha256: str
    groups: dict[str, tuple[DecisionGroup, ...]]
    families: dict[str, tuple[str, ...]]
    data_origin: str
    production_traffic: bool
    manifest_sha256: str


class Scorer(Protocol):
    def score_features(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class NumpyScorerV2:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __post_init__(self) -> None:
        w1 = np.asarray(self.w1, dtype=np.float32)
        b1 = np.asarray(self.b1, dtype=np.float32)
        w2 = np.asarray(self.w2, dtype=np.float32)
        b2 = np.asarray(self.b2, dtype=np.float32)
        if w1.ndim != 2 or w1.shape[0] != len(FEATURE_NAMES_V2) or w1.shape[1] < 1:
            raise ValueError("v2 first-layer weights have an incompatible shape")
        if b1.shape != (w1.shape[1],) or w2.shape != (w1.shape[1], 1) or b2.shape != (1,):
            raise ValueError("v2 MLP bias or output weights have incompatible shapes")
        if not all(np.isfinite(array).all() for array in (w1, b1, w2, b2)):
            raise ValueError("v2 MLP weights must be finite")
        object.__setattr__(self, "w1", w1)
        object.__setattr__(self, "b1", b1)
        object.__setattr__(self, "w2", w2)
        object.__setattr__(self, "b2", b2)

    @property
    def input_dim(self) -> int:
        return int(self.w1.shape[0])

    def score_features(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.input_dim or not np.isfinite(matrix).all():
            raise ValueError("v2 features must be a finite matrix with the v2 schema dimension")
        hidden = np.maximum(matrix @ self.w1 + self.b1, 0.0)
        return (hidden @ self.w2 + self.b2).reshape(-1)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name, value in (("w1", self.w1), ("b1", self.b1), ("w2", self.w2), ("b2", self.b2)):
            digest.update(name.encode("ascii") + b"\0")
            digest.update(np.asarray(value, dtype="<f4", order="C").tobytes())
        return digest.hexdigest()


class OnnxScorerV2:
    """CPU ONNX scorer that pins the v2 feature schema and model checksum."""

    def __init__(self, path: str | Path, *, expected_sha256: str) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError("v2 ONNX model file does not exist")
        self.sha256 = _sha256(self.path.read_bytes())
        if self.sha256 != expected_sha256:
            raise ValueError("v2 ONNX artifact checksum does not match")
        self.session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "features" or len(outputs) != 1 or outputs[0].name != "logits":
            raise ValueError("v2 ONNX artifact has an unsupported input/output contract")
        if inputs[0].shape[1] != len(FEATURE_NAMES_V2):
            raise ValueError("v2 ONNX artifact has a different feature dimension")
        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        if metadata.get("feature_schema_id") != FEATURE_SCHEMA_ID_V2:
            raise ValueError("v2 ONNX artifact has a different feature schema ID")
        if metadata.get("feature_schema_sha256") != FEATURE_SCHEMA_SHA256_V2:
            raise ValueError("v2 ONNX artifact has a different feature schema checksum")
        if metadata.get("feature_encoder_sha256") != FEATURE_ENCODER_SHA256_V2:
            raise ValueError("v2 ONNX artifact has a different feature encoder implementation checksum")

    def score_features(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES_V2) or not np.isfinite(matrix).all():
            raise ValueError("v2 features must be a finite matrix with the v2 schema dimension")
        logits = self.session.run(["logits"], {"features": matrix})[0]
        result = np.asarray(logits, dtype=np.float32).reshape(-1)
        if result.shape != (matrix.shape[0],) or not np.isfinite(result).all():
            raise ValueError("v2 ONNX model returned invalid logits")
        return result


def load_dataset(
    data_path: str | Path,
    manifest_path: str | Path,
    *,
    min_families_per_split: int = MIN_FAMILIES_PER_SPLIT,
    min_decisions_per_split: int = MIN_DECISIONS_PER_SPLIT,
) -> Dataset:
    """Load receipt-consistent outcomes with replayable feature inputs and shared group context.

    This validates internal bindings; it cannot authenticate the receipt producer
    or re-run workspace operations.
    """
    try:
        raw = Path(data_path).read_bytes()
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("could not read v2 dataset and manifest") from error
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        raise ValueError("v2 training manifest has an unsupported metadata shape")
    if manifest["schema"] != MANIFEST_SCHEMA_V2 or manifest["dataset_schema"] != DATASET_SCHEMA_V2:
        raise ValueError("v2 training manifest schema does not match")
    if manifest["dataset_kind"] != DATASET_KIND_V2:
        raise ValueError("manifest must identify candidate outcomes with verification receipts")
    if not isinstance(manifest["data_origin"], str) or manifest["data_origin"] not in {"controlled_synthetic_scenarios", "approved_real_operations"}:
        raise ValueError("v2 manifest has an unsupported data origin")
    if type(manifest["production_traffic"]) is not bool:
        raise ValueError("v2 production_traffic must be boolean")
    if manifest["data_origin"] == "controlled_synthetic_scenarios" and manifest["production_traffic"]:
        raise ValueError("controlled synthetic scenarios cannot be marked as production traffic")
    if not isinstance(manifest["verifier"], str) or manifest["verifier"] not in VERIFIERS:
        raise ValueError("v2 manifest has an unsupported independent verifier")
    if manifest["feature_schema_id"] != FEATURE_SCHEMA_ID_V2:
        raise ValueError("v2 manifest feature schema ID does not match")
    if manifest["feature_schema_sha256"] != FEATURE_SCHEMA_SHA256_V2:
        raise ValueError("v2 manifest feature schema checksum does not match")
    if manifest["feature_encoder_sha256"] != FEATURE_ENCODER_SHA256_V2:
        raise ValueError("v2 feature encoder implementation checksum does not match")
    if not _is_sha256(manifest["jsonl_sha256"]) or _sha256(raw) != manifest["jsonl_sha256"]:
        raise ValueError("v2 dataset checksum does not match its manifest")
    for key in ("candidate_generation_sha256", "executor_sha256", "verifier_engine_sha256", "replay_protocol_sha256"):
        if not _is_sha256(manifest[key]):
            raise ValueError(f"v2 manifest {key} must be a lowercase SHA-256")
    replay = manifest["replay_protocol"]
    if not isinstance(replay, dict) or _sha256(_canonical(replay)) != manifest["replay_protocol_sha256"]:
        raise ValueError("v2 replay protocol checksum does not match")
    if set(replay) != REPLAY_PROTOCOL_FIELDS_V2 or replay.get("schema") != "loran-candidate-replay-protocol-v2":
        raise ValueError("v2 manifest has an unsupported candidate replay protocol shape")
    required_protocol_flags = (
        "candidate_isolation", "same_snapshot", "same_task_budget", "same_continuation",
        "independent_grader", "host_authorized_candidates",
    )
    if any(type(replay[key]) is not bool or replay[key] is not True for key in required_protocol_flags):
        raise ValueError("v2 replay protocol must declare isolation, shared context, independent grading and host authorization")
    if replay["executor_sha256"] != manifest["executor_sha256"] or replay["verifier_engine_sha256"] != manifest["verifier_engine_sha256"]:
        raise ValueError("v2 replay protocol executor/verifier hashes do not match the manifest")
    assignments = manifest["family_assignment"]
    if not isinstance(assignments, dict) or set(assignments) != set(SPLITS):
        raise ValueError("v2 manifest family assignment must define train, validation and test")
    for split, families in assignments.items():
        if (
            not isinstance(families, list)
            or not families
            or any(not isinstance(family, str) or not family for family in families)
            or len(set(families)) != len(families)
        ):
            raise ValueError(f"v2 {split} family assignment must contain unique non-empty strings")
    if any(
        set(assignments[left]) & set(assignments[right])
        for index, left in enumerate(SPLITS)
        for right in SPLITS[index + 1:]
    ):
        raise ValueError("v2 manifest task families must be disjoint across splits")

    try:
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("v2 dataset must be UTF-8 JSONL") from error
    if not rows:
        raise ValueError("v2 dataset cannot be empty")

    grouped_rows: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    evidence_rows: dict[tuple[str, str], str] = {}
    encoded_features: dict[tuple[str, str], np.ndarray] = {}
    decision_anchors: dict[str, tuple[str, str, str]] = {}
    lineage_assignments: dict[tuple[str, str], tuple[str, str]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != ROW_FIELDS:
            raise ValueError(f"v2 row {index} has an unsupported metadata shape")
        if row["schema"] != DATASET_SCHEMA_V2 or row["dataset_kind"] != DATASET_KIND_V2:
            raise ValueError(f"v2 row {index} schema does not match")
        if not isinstance(row["split"], str) or row["split"] not in SPLITS or not isinstance(row["family"], str) or not row["family"]:
            raise ValueError(f"v2 row {index} has an invalid split or family")
        if row["family"] not in manifest["family_assignment"][row["split"]]:
            raise ValueError(f"v2 row {index} family does not match the manifest split assignment")
        for key in ("task_id", "decision_id", "candidate_id"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"v2 row {index} {key} must be a non-empty string")
        for key in (
            "feature_context_sha256", "workspace_snapshot_sha256", "task_spec_sha256",
            "permissions_sha256", "budget_sha256", "grader_sha256", "candidate_config_sha256",
            "resulting_snapshot_sha256", "execution_trace_sha256", "receipt_sha256",
        ):
            if not _is_sha256(row[key]):
                raise ValueError(f"v2 row {index} {key} must be a lowercase SHA-256")
        if row["feature_schema_id"] != FEATURE_SCHEMA_ID_V2:
            raise ValueError(f"v2 row {index} feature schema ID does not match")
        feature_input = row["feature_input"]
        if not isinstance(feature_input, dict) or set(feature_input) != {
            "observation", "environment", "budget", "agent_catalog", "candidate",
        }:
            raise ValueError(f"v2 row {index} must preserve the exact pre-action feature input")
        if not isinstance(feature_input["candidate"], dict) or feature_input["candidate"].get("action_id") != row["candidate_id"]:
            raise ValueError(f"v2 row {index} candidate ID does not match the pre-action candidate payload")
        expected_context_sha = _sha256(_canonical({
            key: feature_input[key] for key in ("observation", "environment", "budget", "agent_catalog")
        }))
        expected_permissions_sha = _sha256(_canonical({
            "environment": feature_input["environment"], "agent_catalog": feature_input["agent_catalog"],
        }))
        expected_budget_sha = _sha256(_canonical(feature_input["budget"]))
        expected_candidate_config_sha = _sha256(_canonical(feature_input["candidate"]))
        if (
            row["feature_context_sha256"] != expected_context_sha
            or row["permissions_sha256"] != expected_permissions_sha
            or row["budget_sha256"] != expected_budget_sha
            or row["candidate_config_sha256"] != expected_candidate_config_sha
        ):
            raise ValueError(f"v2 row {index} feature input does not match its context, permission, budget or candidate-config hashes")
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                features = encode_state_action_v2(
                    feature_input["observation"], feature_input["environment"],
                    feature_input["budget"], feature_input["agent_catalog"], feature_input["candidate"],
                )
        except (TypeError, ValueError) as error:
            raise ValueError(f"v2 row {index} pre-action feature input failed schema replay") from error
        if not np.isfinite(features).all():
            raise ValueError(f"v2 row {index} replayed features must be finite float32 values")
        if not isinstance(row["outcome"], str) or row["outcome"] not in OUTCOMES:
            raise ValueError(f"v2 row {index} has an invalid candidate outcome")
        receipt = row["receipt"]
        if not isinstance(receipt, dict) or set(receipt) != RECEIPT_FIELDS_V2:
            raise ValueError(f"v2 row {index} must include a complete candidate verification receipt")
        if receipt["schema"] != RECEIPT_SCHEMA_V2 or receipt["verifier"] != manifest["verifier"]:
            raise ValueError(f"v2 row {index} receipt schema/verifier does not match the manifest")
        if receipt["execution_status"] != "completed" or receipt["outcome"] != row["outcome"]:
            raise ValueError(f"v2 row {index} receipt must bind a completed run to the recorded outcome")
        if not isinstance(receipt["run_id"], str) or not receipt["run_id"]:
            raise ValueError(f"v2 row {index} receipt run_id must be a non-empty string")
        if any(
            receipt[key] != row[key]
            for key in (
                "task_id", "decision_id", "candidate_id", "feature_context_sha256", "workspace_snapshot_sha256",
                "task_spec_sha256", "permissions_sha256", "budget_sha256", "grader_sha256",
                "candidate_config_sha256", "resulting_snapshot_sha256", "execution_trace_sha256",
            )
        ):
            raise ValueError(f"v2 row {index} receipt does not bind to the same task, candidate and snapshot")
        checks_passed, checks_total = receipt["checks_passed"], receipt["checks_total"]
        if (
            type(checks_passed) is not int or type(checks_total) is not int
            or checks_total < 1 or checks_passed < 0 or checks_passed > checks_total
        ):
            raise ValueError(f"v2 row {index} receipt has invalid verified check counts")
        if (row["outcome"] == "passed") != (checks_passed == checks_total):
            raise ValueError(f"v2 row {index} outcome disagrees with the verifier check counts")
        if not _is_sha256(row["receipt_sha256"]) or _sha256(_canonical(receipt)) != row["receipt_sha256"]:
            raise ValueError(f"v2 row {index} verification receipt checksum does not match its contents")
        decision_anchor = (row["split"], row["family"], row["task_id"])
        if row["decision_id"] in decision_anchors and decision_anchors[row["decision_id"]] != decision_anchor:
            raise ValueError("v2 decision IDs cannot refer to multiple splits, families or tasks")
        decision_anchors[row["decision_id"]] = decision_anchor
        for lineage_key in ("task_id", "task_spec_sha256", "workspace_snapshot_sha256"):
            assignment = lineage_assignments.setdefault(
                (lineage_key, row[lineage_key]), (row["split"], row["family"]),
            )
            if assignment != (row["split"], row["family"]):
                raise ValueError("v2 task/spec/workspace lineage cannot cross family or dataset split boundaries")
        group_key = (row["split"], row["family"], row["task_id"], row["decision_id"])
        grouped_rows.setdefault(group_key, []).append(row)
        evidence_key = (row["decision_id"], row["candidate_id"])
        if evidence_key in evidence_rows:
            raise ValueError("v2 candidate IDs must be unique within a decision")
        evidence_rows[evidence_key] = row["receipt_sha256"]
        encoded_features[evidence_key] = features

    evidence = manifest["evidence_records"]
    if not isinstance(evidence, list):
        raise ValueError("v2 manifest evidence_records must be an array")
    manifest_evidence: dict[tuple[str, str], str] = {}
    for record in evidence:
        if (
            not isinstance(record, dict)
            or set(record) != {"decision_id", "candidate_id", "receipt_sha256"}
            or not isinstance(record["decision_id"], str)
            or not isinstance(record["candidate_id"], str)
            or not _is_sha256(record["receipt_sha256"])
        ):
            raise ValueError("v2 evidence record has an unsupported shape")
        key = (record["decision_id"], record["candidate_id"])
        if key in manifest_evidence:
            raise ValueError("v2 evidence records must be unique per candidate")
        manifest_evidence[key] = record["receipt_sha256"]
    if manifest_evidence != evidence_rows:
        raise ValueError("v2 manifest receipts do not exactly cover dataset candidate outcomes")

    groups_by_split: dict[str, list[DecisionGroup]] = {split: [] for split in SPLITS}
    for rows_in_group in grouped_rows.values():
        first = rows_in_group[0]
        anchor_fields = (
            "split", "family", "task_id", "decision_id", "feature_context_sha256",
            "workspace_snapshot_sha256", "task_spec_sha256", "permissions_sha256",
            "budget_sha256", "grader_sha256",
        )
        if any(any(row[key] != first[key] for key in anchor_fields) for row in rows_in_group[1:]):
            raise ValueError("v2 candidates in a decision must share snapshot, task, grants, budget and grader")
        shared_context_keys = ("observation", "environment", "budget", "agent_catalog")
        context = _canonical({key: first["feature_input"][key] for key in shared_context_keys})
        if any(
            _canonical({key: row["feature_input"][key] for key in shared_context_keys}) != context
            for row in rows_in_group[1:]
        ):
            raise ValueError("v2 candidate alternatives must replay from the same pre-action state and budget")
        if len(rows_in_group) < 2:
            raise ValueError("each v2 decision must contain at least two executed candidates")
        if len({row["candidate_config_sha256"] for row in rows_in_group}) != len(rows_in_group):
            raise ValueError("v2 candidate config hashes must be unique within a decision")
        strategies = []
        capabilities = []
        effects = []
        for row in rows_in_group:
            observation = row["feature_input"]["observation"]
            environment = row["feature_input"]["environment"]
            candidate = row["feature_input"]["candidate"]
            if candidate.get("kind") != "invoke_agent":
                raise ValueError("v2 candidate-outcome groups must contain executable invoke_agent candidates")
            capability, effect = candidate.get("capability_id"), candidate.get("effect_class")
            required = observation.get("required_capability_ids") if isinstance(observation, dict) else None
            allowed = environment.get("allowed_effect_classes") if isinstance(environment, dict) else None
            if not isinstance(capability, str) or not isinstance(effect, str):
                raise ValueError("v2 candidates need explicit capability and effect classes")
            if not isinstance(required, list) or capability not in required or not isinstance(allowed, list) or effect not in allowed:
                raise ValueError("v2 candidate capability/effect must be allowed by the shared pre-action state")
            catalog = row["feature_input"]["agent_catalog"]
            profiles = [item for item in catalog if isinstance(item, dict) and item.get("agent_id") == candidate.get("agent_id")]
            if len(profiles) != 1:
                raise ValueError("v2 candidate agent must have exactly one host catalog profile")
            profile = profiles[0]
            profile_capabilities = profile.get("capability_ids")
            if (
                not isinstance(profile_capabilities, list)
                or capability not in profile_capabilities
                or profile.get("availability") != "available"
            ):
                raise ValueError("v2 candidate agent must be available and expose the required capability")
            privacy_mode = environment.get("privacy_mode")
            privacy_tier = profile.get("privacy_tier")
            requires_remote = candidate.get("requires_remote_processing")
            requires_approval = candidate.get("requires_host_approval")
            if privacy_tier == "restricted" or (requires_remote and privacy_mode != "approved_remote"):
                raise ValueError("v2 candidate agent is not eligible under the shared privacy policy")
            if privacy_mode == "local_only" and privacy_tier != "local_only":
                raise ValueError("v2 local-only state requires a local-only candidate agent")
            if requires_approval is not False:
                raise ValueError("v2 candidate operations requiring a new host approval are not trainable here")
            strategies.append(candidate.get("strategy_class"))
            capabilities.append(capability)
            effects.append(effect)
        if len(set(strategies)) < 2:
            raise ValueError("v2 decision alternatives must use at least two distinct strategy classes")
        if len(set(capabilities)) != 1 or len(set(effects)) != 1:
            raise ValueError("v2 candidate outcomes must hold broad capability and effect constant")
        candidates_list = []
        for row in rows_in_group:
            candidates_list.append(CandidateOutcome(
                candidate_id=row["candidate_id"],
                features=encoded_features[(row["decision_id"], row["candidate_id"])],
                label=int(row["outcome"] == "passed"),
                receipt_sha256=row["receipt_sha256"],
            ))
        candidates = tuple(candidates_list)
        groups_by_split[first["split"]].append(DecisionGroup(
            split=first["split"], family=first["family"], task_id=first["task_id"],
            decision_id=first["decision_id"], candidates=candidates,
        ))

    family_sets = {split: {group.family for group in groups_by_split[split]} for split in SPLITS}
    if any(family_sets[split] != set(assignments[split]) for split in SPLITS):
        raise ValueError("v2 manifest family assignment must exactly cover observed families in each split")
    if any(family_sets[left] & family_sets[right] for index, left in enumerate(SPLITS) for right in SPLITS[index + 1:]):
        raise ValueError("v2 task families must be disjoint across train, validation and test")
    for split in SPLITS:
        if len(family_sets[split]) < min_families_per_split:
            raise ValueError(f"v2 {split} split needs at least {min_families_per_split} independent families")
        if len(groups_by_split[split]) < min_decisions_per_split:
            raise ValueError(f"v2 {split} split needs at least {min_decisions_per_split} decisions")
    return Dataset(
        sha256=manifest["jsonl_sha256"],
        groups={split: tuple(groups_by_split[split]) for split in SPLITS},
        families={split: tuple(sorted(family_sets[split])) for split in SPLITS},
        data_origin=manifest["data_origin"],
        production_traffic=manifest["production_traffic"],
        manifest_sha256=_sha256(_canonical(manifest)),
    )


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _validate_threshold(threshold: float | None) -> None:
    if threshold is None:
        return
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("v2 abstention threshold must be finite and between zero and one")


def _initial_scorer(seed: int, hidden_dim: int) -> NumpyScorerV2:
    rng = np.random.default_rng(seed)
    input_dim = len(FEATURE_NAMES_V2)
    w1 = rng.normal(0, math.sqrt(2.0 / input_dim), (input_dim, hidden_dim)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = rng.normal(0, math.sqrt(1.0 / hidden_dim), (hidden_dim, 1)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    return NumpyScorerV2(w1, b1, w2, b2)


def candidate_probabilities(scorer: Scorer, group: DecisionGroup) -> np.ndarray:
    features = np.stack([candidate.features for candidate in group.candidates])
    logits = np.asarray(scorer.score_features(features), dtype=np.float64)
    if logits.shape != (len(group.candidates),) or not np.isfinite(logits).all():
        raise ValueError("v2 scorer must return one finite logit per candidate")
    return _sigmoid(logits).astype(np.float64)


def calibrate_threshold(scorer: Scorer, validation_groups: tuple[DecisionGroup, ...]) -> dict[str, Any]:
    """Choose selection/abstention threshold on validation only; ties abstain more."""
    if not validation_groups:
        raise ValueError("threshold calibration requires validation decisions")
    group_evidence = []
    for group in validation_groups:
        probabilities = candidate_probabilities(scorer, group)
        labels = np.asarray([candidate.label for candidate in group.candidates], dtype=np.int8)
        maximum = float(np.max(probabilities))
        top = np.flatnonzero(probabilities == maximum)
        group_evidence.append((maximum, bool(len(top) == 1 and labels[int(top[0])]), bool(np.any(labels)), len(top) > 1))
    thresholds = sorted({item[0] for item in group_evidence})
    thresholds.append(None)
    evaluations = []
    for threshold in thresholds:
        correct = sum(
            int(best_label_passes)
            if threshold is not None and max_probability >= threshold and not tied
            else int(not has_positive)
            for max_probability, best_label_passes, has_positive, tied in group_evidence
        )
        total = len(group_evidence)
        evaluations.append((correct / total, threshold, correct, total))
    best_accuracy = max(item[0] for item in evaluations)
    best = max(
        (item for item in evaluations if item[0] == best_accuracy),
        key=lambda item: (item[1] is None, item[1] if item[1] is not None else 0.0),
    )
    return {
        "threshold": best[1],
        "validation_decision_accuracy": best[0],
        "correct_decisions": best[2],
        "decision_count": best[3],
        "threshold_candidates_tested": len(evaluations),
        "tie_break": "abstain on score ties; among equal accuracies prefer full abstention, then the highest threshold",
    }


def select_candidate_v2(
    scorer: Scorer,
    features: np.ndarray,
    candidate_ids: list[str],
    *,
    host_allowed_candidate_ids: set[str] | frozenset[str],
    threshold: float | None,
) -> str | None:
    """Return an allowed candidate ID or abstain; never authorize an effect."""
    if not isinstance(host_allowed_candidate_ids, (set, frozenset)) or not host_allowed_candidate_ids:
        raise ValueError("v2 selection requires a non-empty host-authored candidate allowlist")
    if not isinstance(candidate_ids, list) or not candidate_ids:
        raise ValueError("v2 selection requires at least one candidate ID")
    if any(not isinstance(item, str) or not item for item in candidate_ids) or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("v2 candidate IDs must be unique non-empty strings")
    if any(not isinstance(item, str) or not item for item in host_allowed_candidate_ids):
        raise ValueError("v2 host allowlist IDs must be non-empty strings")
    if not set(candidate_ids) <= host_allowed_candidate_ids:
        raise ValueError("v2 candidate set contains an ID outside the host allowlist")
    _validate_threshold(threshold)
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.shape != (len(candidate_ids), len(FEATURE_NAMES_V2)) or not np.isfinite(matrix).all():
        raise ValueError("v2 candidate features do not match the candidate IDs or feature schema")
    logits = np.asarray(scorer.score_features(matrix), dtype=np.float64)
    if logits.shape != (len(candidate_ids),) or not np.isfinite(logits).all():
        raise ValueError("v2 scorer must return one finite logit per candidate")
    if threshold is None:
        return None
    probabilities = _sigmoid(logits)
    maximum = np.max(probabilities)
    top = np.flatnonzero(probabilities == maximum)
    if len(top) != 1 or maximum < threshold:
        return None
    return candidate_ids[int(top[0])]


def evaluate(scorer: Scorer, groups: tuple[DecisionGroup, ...], *, threshold: float | None) -> dict[str, Any]:
    _validate_threshold(threshold)
    if not groups:
        raise ValueError("v2 evaluation split cannot be empty")
    group_losses: list[float] = []
    group_brier_scores: list[float] = []
    selected = 0
    selected_passes = 0
    false_selections = 0
    missed_positive_decisions = 0
    correct_abstentions = 0
    correct_decisions = 0
    candidate_count = 0
    zero_positive_decisions = 0
    multi_positive_decisions = 0
    tied_top_score_decisions = 0
    for group in groups:
        matrix = np.stack([item.features for item in group.candidates])
        logits = scorer.score_features(matrix)
        probabilities = _sigmoid(logits)
        labels = np.asarray([candidate.label for candidate in group.candidates], dtype=np.float64)
        group_losses.append(float(np.mean(np.logaddexp(0.0, logits) - labels * logits)))
        group_brier_scores.append(float(np.mean((probabilities - labels) ** 2)))
        candidate_count += len(group.candidates)
        maximum = float(np.max(probabilities))
        top = np.flatnonzero(probabilities == maximum)
        tied = len(top) > 1
        tied_top_score_decisions += int(tied)
        has_positive = bool(np.any(labels == 1))
        positive_count = int(np.sum(labels == 1))
        zero_positive_decisions += int(positive_count == 0)
        multi_positive_decisions += int(positive_count > 1)
        if threshold is not None and maximum >= threshold and not tied:
            best = int(top[0])
            selected += 1
            selected_passes += int(labels[best] == 1)
            false_selections += int(labels[best] == 0)
            correct_decisions += int(labels[best] == 1)
            missed_positive_decisions += int(has_positive and labels[best] == 0)
        else:
            correct_abstentions += int(not has_positive)
            missed_positive_decisions += int(has_positive)
            correct_decisions += int(not has_positive)
    return {
        "decision_count": len(groups),
        "candidate_count": candidate_count,
        "mean_candidate_bce": float(np.mean(group_losses)),
        "candidate_brier_score": float(np.mean(group_brier_scores)),
        "zero_positive_decision_count": zero_positive_decisions,
        "multi_positive_decision_count": multi_positive_decisions,
        "tied_top_score_decision_count": tied_top_score_decisions,
        "decision_accuracy": correct_decisions / len(groups),
        "selection_coverage": selected / len(groups),
        "selected_candidate_precision": selected_passes / selected if selected else None,
        "false_selection_count": false_selections,
        "missed_positive_decision_count": missed_positive_decisions,
        "correct_abstentions": correct_abstentions,
        "threshold": threshold,
    }


def evaluate_by_family(
    scorer: Scorer, groups: tuple[DecisionGroup, ...], *, threshold: float | None,
) -> dict[str, dict[str, Any]]:
    """Keep holdout heterogeneity visible instead of reporting only a pooled score."""
    families = sorted({group.family for group in groups})
    if not families:
        raise ValueError("v2 per-family evaluation requires at least one decision")
    return {
        family: evaluate(scorer, tuple(group for group in groups if group.family == family), threshold=threshold)
        for family in families
    }


def _validate_groups(train: tuple[DecisionGroup, ...], validation: tuple[DecisionGroup, ...]) -> None:
    if not train or not validation:
        raise ValueError("v2 training and validation groups must both be non-empty")
    if any(group.split != "train" for group in train) or any(group.split != "validation" for group in validation):
        raise ValueError("v2 fit groups have incorrect split labels")
    if {group.family for group in train} & {group.family for group in validation}:
        raise ValueError("v2 train and validation task families must be disjoint")
    train_decisions = {group.decision_id for group in train}
    validation_decisions = {group.decision_id for group in validation}
    if train_decisions & validation_decisions:
        raise ValueError("v2 train and validation decision IDs must be disjoint")
    labels = {candidate.label for group in train for candidate in group.candidates}
    if labels != {0, 1}:
        raise ValueError("v2 training split must contain both verified pass and fail candidate outcomes")
    for group in (*train, *validation):
        if len(group.candidates) < 2:
            raise ValueError("each v2 decision needs at least two candidate outcomes")
        if any(not isinstance(value, str) or not value for value in (group.family, group.task_id, group.decision_id)):
            raise ValueError("v2 decision family/task/decision IDs must be non-empty strings")
        if len({candidate.candidate_id for candidate in group.candidates}) != len(group.candidates):
            raise ValueError("v2 candidate IDs must be unique within a decision")
        for candidate in group.candidates:
            try:
                features = np.asarray(candidate.features, dtype=np.float32)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("v2 candidate features must be finite float32 values") from error
            if (
                features.shape != (len(FEATURE_NAMES_V2),)
                or not np.isfinite(features).all()
                or type(candidate.label) is not int
                or candidate.label not in (0, 1)
                or not isinstance(candidate.candidate_id, str)
                or not candidate.candidate_id
                or not _is_sha256(candidate.receipt_sha256)
            ):
                raise ValueError("v2 candidate labels, IDs or features do not match the finite feature schema")


def fit(
    train_groups: tuple[DecisionGroup, ...],
    validation_groups: tuple[DecisionGroup, ...],
    *,
    seed: int = 20261226,
    hidden_dim: int = 32,
    epochs: int = 100,
    learning_rate: float = 0.01,
    l2: float = 0.0001,
    patience: int = 15,
) -> tuple[NumpyScorerV2, dict[str, Any], dict[str, Any]]:
    """Fit independent candidate BCE, stop on validation BCE, calibrate on validation."""
    _validate_groups(train_groups, validation_groups)
    if hidden_dim < 1 or epochs < 1 or patience < 1:
        raise ValueError("v2 hidden_dim, epochs and patience must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not math.isfinite(l2) or l2 < 0:
        raise ValueError("v2 learning_rate must be positive and l2 non-negative, both finite")
    model = _initial_scorer(seed, hidden_dim)
    initial_hash = model.fingerprint()
    params = [model.w1.copy(), model.b1.copy(), model.w2.copy(), model.b2.copy()]
    first = [np.zeros_like(value) for value in params]
    second = [np.zeros_like(value) for value in params]
    rng = np.random.default_rng(seed + 1)
    best_params = [value.copy() for value in params]
    best_validation_bce = math.inf
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    step = 0
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    for epoch in range(1, epochs + 1):
        for index in rng.permutation(len(train_groups)):
            group = train_groups[int(index)]
            x = np.stack([candidate.features for candidate in group.candidates]).astype(np.float32, copy=False)
            y = np.asarray([candidate.label for candidate in group.candidates], dtype=np.float32)
            w1, b1, w2, b2 = params
            pre = x @ w1 + b1
            hidden = np.maximum(pre, 0.0)
            logits = (hidden @ w2 + b2).reshape(-1)
            probability = _sigmoid(logits).astype(np.float32)
            grad_logits = (probability - y) / len(y)
            grad_w2 = hidden.T @ grad_logits.reshape(-1, 1) + l2 * w2
            grad_b2 = np.asarray([grad_logits.sum()], dtype=np.float32)
            grad_pre = (grad_logits.reshape(-1, 1) @ w2.T) * (pre > 0.0)
            grad_w1 = x.T @ grad_pre + l2 * w1
            grad_b1 = grad_pre.sum(axis=0)
            for parameter_index, gradient in enumerate((grad_w1, grad_b1, grad_w2, grad_b2)):
                first[parameter_index] = beta1 * first[parameter_index] + (1 - beta1) * gradient
                second[parameter_index] = beta2 * second[parameter_index] + (1 - beta2) * gradient * gradient
                corrected_first = first[parameter_index] / (1 - beta1 ** (step + 1))
                corrected_second = second[parameter_index] / (1 - beta2 ** (step + 1))
                params[parameter_index] -= learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
            step += 1
            params = [np.asarray(value, dtype=np.float32) for value in params]
        model = NumpyScorerV2(*params)
        train_metrics = evaluate(model, train_groups, threshold=0.5)
        validation_metrics = evaluate(model, validation_groups, threshold=0.5)
        history.append({
            "epoch": float(epoch),
            "train_candidate_bce": train_metrics["mean_candidate_bce"],
            "validation_candidate_bce": validation_metrics["mean_candidate_bce"],
            "train_decision_accuracy_at_0_5": train_metrics["decision_accuracy"],
            "validation_decision_accuracy_at_0_5": validation_metrics["decision_accuracy"],
        })
        if validation_metrics["mean_candidate_bce"] < best_validation_bce - 1e-9:
            best_validation_bce = validation_metrics["mean_candidate_bce"]
            best_epoch = epoch
            best_params = [value.copy() for value in params]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    trained = NumpyScorerV2(*best_params)
    if trained.fingerprint() == initial_hash:
        raise RuntimeError("v2 training did not change initialized weights")
    calibration = calibrate_threshold(trained, validation_groups)
    result = {
        "seed": seed,
        "hidden_dim": hidden_dim,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "learning_rate": learning_rate,
        "l2": l2,
        "loss": "mean independent sigmoid binary cross-entropy per candidate within decision",
        "initial_weights_sha256": initial_hash,
        "trained_weights_sha256": trained.fingerprint(),
        "train_metrics": evaluate(trained, train_groups, threshold=calibration["threshold"]),
        "validation_metrics": evaluate(trained, validation_groups, threshold=calibration["threshold"]),
        "history": history,
    }
    return trained, result, calibration


def export_onnx(
    scorer: NumpyScorerV2,
    output_path: str | Path,
    validation_groups: tuple[DecisionGroup, ...],
) -> tuple[str, float]:
    if not validation_groups:
        raise ValueError("v2 ONNX parity requires validation groups")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError("refusing to overwrite an existing v2 ONNX artifact")
    output.parent.mkdir(parents=True, exist_ok=True)
    input_info = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, scorer.input_dim])
    output_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 1])
    initializers = [
        numpy_helper.from_array(scorer.w1, "w1"),
        numpy_helper.from_array(scorer.b1, "b1"),
        numpy_helper.from_array(scorer.w2, "w2"),
        numpy_helper.from_array(scorer.b2, "b2"),
    ]
    nodes = [
        helper.make_node("Gemm", ["features", "w1", "b1"], ["preactivation"]),
        helper.make_node("Relu", ["preactivation"], ["hidden"]),
        helper.make_node("Gemm", ["hidden", "w2", "b2"], ["logits"]),
    ]
    graph = helper.make_graph(nodes, "loran_candidate_outcome_v2", [input_info], [output_info], initializers)
    model = helper.make_model(graph, producer_name="brain-loran-lab-v2", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 8)
    model.metadata_props.add(key="feature_schema_id", value=FEATURE_SCHEMA_ID_V2)
    model.metadata_props.add(key="feature_schema_sha256", value=FEATURE_SCHEMA_SHA256_V2)
    model.metadata_props.add(key="feature_encoder_sha256", value=FEATURE_ENCODER_SHA256_V2)
    model.metadata_props.add(key="feature_dim", value=str(scorer.input_dim))
    onnx.checker.check_model(model)
    onnx.save_model(model, output)
    artifact_sha = _sha256(output.read_bytes())
    runtime = OnnxScorerV2(output, expected_sha256=artifact_sha)
    probe_rows = np.vstack([
        np.stack([candidate.features for candidate in group.candidates]) for group in validation_groups
    ]).astype(np.float32, copy=False)
    expected = scorer.score_features(probe_rows)
    observed = runtime.score_features(probe_rows)
    max_abs_error = float(np.max(np.abs(expected - observed)))
    if not np.allclose(expected, observed, rtol=1e-5, atol=1e-5):
        output.unlink(missing_ok=True)
        raise RuntimeError("v2 NumPy and ONNX inference differ beyond tolerance")
    return artifact_sha, max_abs_error


def train_artifact(
    data_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    seed: int = 20261226,
    hidden_dim: int = 32,
    epochs: int = 100,
    learning_rate: float = 0.01,
    l2: float = 0.0001,
    patience: int = 15,
    min_families_per_split: int = MIN_FAMILIES_PER_SPLIT,
    min_decisions_per_split: int = MIN_DECISIONS_PER_SPLIT,
) -> dict[str, Any]:
    dataset = load_dataset(
        data_path, manifest_path,
        min_families_per_split=min_families_per_split,
        min_decisions_per_split=min_decisions_per_split,
    )
    scorer, training, calibration = fit(
        dataset.groups["train"], dataset.groups["validation"], seed=seed,
        hidden_dim=hidden_dim, epochs=epochs, learning_rate=learning_rate,
        l2=l2, patience=patience,
    )
    test_metrics = evaluate(scorer, dataset.groups["test"], threshold=calibration["threshold"])
    test_metrics_by_family = evaluate_by_family(
        scorer, dataset.groups["test"], threshold=calibration["threshold"],
    )
    output = Path(output_path)
    manifest_output = output.with_suffix(output.suffix + ".manifest.json")
    if manifest_output.exists():
        raise FileExistsError("refusing to overwrite an existing v2 model manifest")
    artifact_sha, parity_error = export_onnx(scorer, output, dataset.groups["validation"])
    artifact_manifest = {
        "schema": "loran-neural-controller-artifact-v2",
        "artifact_kind": "trained_candidate_outcome_policy",
        "dataset_schema": DATASET_SCHEMA_V2,
        "dataset_sha256": dataset.sha256,
        "training_manifest_sha256": dataset.manifest_sha256,
        "data_origin": dataset.data_origin,
        "production_traffic": dataset.production_traffic,
        "family_assignment": {key: list(value) for key, value in dataset.families.items()},
        "feature_schema_id": FEATURE_SCHEMA_ID_V2,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256_V2,
        "feature_encoder_sha256": FEATURE_ENCODER_SHA256_V2,
        "feature_names": list(FEATURE_NAMES_V2),
        "architecture": "candidate MLP: input -> ReLU(hidden) -> independent logit",
        "training_algorithm": "independent sigmoid binary cross-entropy per candidate; validation early stopping",
        "training": training,
        "threshold_calibration": calibration,
        "test_metrics": test_metrics,
        "test_metrics_by_family": test_metrics_by_family,
        "onnx_sha256": artifact_sha,
        "numpy_onnx_max_abs_error": parity_error,
        "claim_boundary": (
            "A trained structured candidate-outcome policy is not a language model. "
            "General quality claims require the locked practical holdout and operational replication gates."
        ),
        "provenance_limit": (
            "Checksums and receipt contents bind outcomes to candidate/snapshot metadata and detect mismatches, "
            "but do not cryptographically authenticate the producer or source."
        ),
    }
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(artifact_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return artifact_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--l2", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args(argv)
    try:
        manifest = train_artifact(
            args.data, args.manifest, args.output, seed=args.seed,
            hidden_dim=args.hidden_dim, epochs=args.epochs,
            learning_rate=args.learning_rate, l2=args.l2, patience=args.patience,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps({
        "artifact": str(args.output),
        "sha256": manifest["onnx_sha256"],
        "feature_schema_id": manifest["feature_schema_id"],
        "calibrated_threshold": manifest["threshold_calibration"]["threshold"],
        "train_metrics": manifest["training"]["train_metrics"],
        "validation_metrics": manifest["training"]["validation_metrics"],
        "test_metrics": manifest["test_metrics"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
