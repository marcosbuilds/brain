"""Train and export a compact neural scorer from verified action decisions.

The default CLI accepts only verified_action_traces. Synthetic fixture rows
exist solely for tests and are rejected by the CLI.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .features import FEATURE_NAMES, FEATURE_SCHEMA_ID, encode_state_action
from .inference import NumpyScorer, OnnxScorer, sha256_file


DATASET_SCHEMA = "loran-supervised-pairs-v1"
DATASET_KINDS = {"verified_action_traces", "synthetic_fixture"}
SPLITS = ("train", "validation", "test")
VERIFIERS = {"deterministic_gold", "human_review", "independent_tool"}
MANIFEST_SCHEMA = "loran-local-training-manifest-v1"
EVIDENCE_ENVELOPE_SCHEMA = "loran-evidence-envelope-v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# These are artifact-admission floors, not statistical evidence of quality.
ARTIFACT_MIN_FAMILIES_PER_SPLIT = 5
ARTIFACT_MIN_DECISIONS_PER_SPLIT = 100
ROW_FIELDS = {
    "schema", "dataset_kind", "split", "family", "scenario_id", "episode_id",
    "decision_id", "observation", "environment", "budget", "agent_catalog", "candidate",
    "label", "verified", "verifier", "evidence_id",
}


@dataclass(frozen=True)
class Pair:
    action_id: str
    features: np.ndarray
    label: int
    verifier: str
    evidence_id: str


@dataclass(frozen=True)
class DecisionGroup:
    split: str
    family: str
    scenario_id: str
    episode_id: str
    decision_id: str
    pairs: tuple[Pair, ...]


@dataclass(frozen=True)
class Dataset:
    kind: str
    sha256: str
    groups: dict[str, tuple[DecisionGroup, ...]]
    families: dict[str, tuple[str, ...]]
    data_origin: str
    production_traffic: bool
    manifest_sha256: str | None


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _validate_manifest(
    manifest_path: str | Path,
    *,
    dataset_bytes: bytes,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check manifest/JSONL integrity and row receipts, not source authenticity.

    A plain JSON manifest and hashes can detect accidental mismatch and bind a
    replay record to this JSONL. They are not a signature and cannot prove who
    produced or approved the source. Trusted ingestion must authenticate the
    manifest out of band.
    """
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("could not read training manifest") from error
    if not isinstance(manifest, dict):
        raise ValueError("training manifest must be an object")
    required = {
        "schema", "dataset_schema", "dataset_kind", "data_origin", "production_traffic",
        "verifier", "jsonl_sha256", "evidence_records", "replay_protocol",
        "replay_protocol_sha256",
    }
    if set(manifest) != required:
        raise ValueError("training manifest has an unsupported metadata shape")
    if manifest["schema"] != MANIFEST_SCHEMA or manifest["dataset_schema"] != DATASET_SCHEMA:
        raise ValueError("training manifest schema does not match this trainer")
    if manifest["dataset_kind"] != "verified_action_traces":
        raise ValueError("training manifest must identify verified action traces")
    if not isinstance(manifest["data_origin"], str) or manifest["data_origin"] not in {
        "controlled_synthetic_scenarios", "approved_real_operations",
    }:
        raise ValueError("training manifest has an unsupported data origin")
    if type(manifest["production_traffic"]) is not bool:
        raise ValueError("training manifest production_traffic must be a boolean")
    if manifest["data_origin"] == "controlled_synthetic_scenarios" and manifest["production_traffic"]:
        raise ValueError("controlled synthetic scenarios cannot be marked as production traffic")
    if not isinstance(manifest["verifier"], str) or manifest["verifier"] not in VERIFIERS:
        raise ValueError("training manifest has an unsupported verifier")
    if not _is_sha256(manifest["jsonl_sha256"]):
        raise ValueError("training manifest JSONL checksum must be a lowercase SHA-256")
    if hashlib.sha256(dataset_bytes).hexdigest() != manifest["jsonl_sha256"]:
        raise ValueError("training manifest JSONL checksum does not match the dataset")
    replay = manifest["replay_protocol"]
    if (
        not isinstance(replay, dict)
        or replay.get("schema") != "loran-local-replay-protocol-v1"
        or not replay
    ):
        raise ValueError("training manifest must include a replay protocol object")
    if not _is_sha256(manifest["replay_protocol_sha256"]):
        raise ValueError("replay protocol checksum must be a lowercase SHA-256")
    replay_hash = hashlib.sha256(_canonical(replay).encode("utf-8")).hexdigest()
    if replay_hash != manifest["replay_protocol_sha256"]:
        raise ValueError("training manifest replay protocol checksum does not match")
    replay_scenarios = replay.get("scenarios")
    if not isinstance(replay_scenarios, list):
        raise ValueError("replay protocol must include replayable scenarios")
    rows_by_decision: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_decision.setdefault(row["decision_id"], []).append(row)
    scenarios_by_decision: dict[str, dict[str, Any]] = {}
    for scenario in replay_scenarios:
        if not isinstance(scenario, dict):
            raise ValueError("replay scenarios must be objects")
        required_scenario_fields = {
            "scenario_id", "decision_id", "split", "family", "initial_state_sha256",
            "initial_state_identity", "observation", "environment", "budget", "agent_catalog",
            "candidates",
        }
        if not required_scenario_fields <= set(scenario):
            raise ValueError("replay scenario is missing required state or candidate fields")
        decision_id = scenario["decision_id"]
        if not isinstance(decision_id, str) or decision_id in scenarios_by_decision:
            raise ValueError("replay scenario decision IDs must be unique strings")
        if not _is_sha256(scenario["initial_state_sha256"]):
            raise ValueError("replay scenario initial-state checksum must be a lowercase SHA-256")
        if scenario["initial_state_identity"] != f"snapshot.{scenario['initial_state_sha256']}":
            raise ValueError("replay scenario initial-state identity does not match its checksum")
        scenarios_by_decision[decision_id] = scenario
    if set(scenarios_by_decision) != set(rows_by_decision):
        raise ValueError("replay scenarios must exactly cover dataset decisions")
    for decision_id, decision_rows in rows_by_decision.items():
        scenario = scenarios_by_decision[decision_id]
        first = decision_rows[0]
        for key in ("scenario_id", "split", "family", "observation", "environment", "budget", "agent_catalog"):
            if _canonical(scenario[key]) != _canonical(first[key]):
                raise ValueError(f"replay scenario {key} does not match decision {decision_id!r}")
        replay_actions = scenario["candidates"]
        if not isinstance(replay_actions, list):
            raise ValueError("replay scenario candidates must be an array")
        action_payloads = [
            item.get("action") for item in replay_actions if isinstance(item, dict)
        ]
        for row in decision_rows:
            candidate = row.get("candidate")
            if not isinstance(candidate, dict) or not any(
                _canonical(candidate) == _canonical(action) for action in action_payloads
            ):
                raise ValueError("replay protocol candidate does not match its dataset row")

    summary = replay.get("dataset_summary")
    if not isinstance(summary, dict):
        raise ValueError("replay protocol must include a dataset summary")
    actual_decisions_by_split = {
        split: len({row["decision_id"] for row in rows if row["split"] == split})
        for split in SPLITS
    }
    actual_families_by_split = {
        split: sorted({row["family"] for row in rows if row["split"] == split})
        for split in SPLITS
    }
    reported_families = summary.get("families_by_split")
    if not isinstance(reported_families, dict) or set(reported_families) != set(SPLITS):
        raise ValueError("replay protocol family summary has an unsupported shape")
    normalized_reported_families: dict[str, list[str]] = {}
    for split, values in reported_families.items():
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError("replay protocol family summary values must be string arrays")
        normalized_reported_families[split] = sorted(values)
    if (
        type(summary.get("decision_count")) is not int
        or type(summary.get("candidate_count")) is not int
        or type(summary.get("evidence_record_count")) is not int
        or summary.get("decision_count") != len(rows_by_decision)
        or summary.get("candidate_count") != len(rows)
        or summary.get("evidence_record_count") != len(rows)
        or summary.get("decision_count_by_split") != actual_decisions_by_split
        or normalized_reported_families != actual_families_by_split
    ):
        raise ValueError("replay protocol dataset summary does not match JSONL rows")
    evidence_records = manifest["evidence_records"]
    if not isinstance(evidence_records, list) or len(evidence_records) != len(rows):
        raise ValueError("manifest evidence records must exactly cover dataset rows")

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in evidence_records:
        if not isinstance(record, dict):
            raise ValueError("manifest evidence records must be objects")
        required_record = {
            "evidence_id", "verification_sha256", "decision_id", "action_id", "label",
            "input_sha256", "initial_state_sha256", "initial_state_identity",
            "resulting_state_sha256", "verification_passed", "host_check_passed",
            "operation", "receipt",
        }
        if set(record) != required_record:
            raise ValueError("manifest evidence record has an unsupported metadata shape")
        for key in ("evidence_id", "verification_sha256", "input_sha256", "initial_state_sha256", "resulting_state_sha256"):
            if not _is_sha256(record[key]):
                raise ValueError(f"manifest {key} must be a lowercase SHA-256")
        if record["initial_state_identity"] != f"snapshot.{record['initial_state_sha256']}":
            raise ValueError("manifest initial-state identity does not match its checksum")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError("manifest evidence label must be integer 0 or 1")
        if record["verification_passed"] is not True:
            raise ValueError("manifest contains a receipt that did not pass verification")
        if type(record["host_check_passed"]) is not bool:
            raise ValueError("manifest host_check_passed must be a boolean")
        if record["label"] != int(record["host_check_passed"]):
            raise ValueError("manifest label must match the verified host-check result")
        if not isinstance(record["operation"], str) or record["operation"] not in {"file", "fact", "draft"}:
            raise ValueError("manifest evidence operation is unsupported")
        _required_string(record["decision_id"], "manifest decision_id")
        _required_string(record["action_id"], "manifest action_id")
        scenario = scenarios_by_decision.get(record["decision_id"])
        if scenario is None or record["initial_state_sha256"] != scenario["initial_state_sha256"]:
            raise ValueError("manifest evidence initial state does not match its replay scenario")
        receipt = record["receipt"]
        if not isinstance(receipt, dict) or not receipt:
            raise ValueError("manifest evidence record must include its deterministic receipt")
        checks = receipt.get("checks")
        if (
            set(receipt) != {"passed", "checks"}
            or type(receipt.get("passed")) is not bool
            or not isinstance(checks, list)
            or not checks
            or any(not isinstance(check, dict) or type(check.get("passed")) is not bool for check in checks)
            or receipt["passed"] != all(check["passed"] for check in checks)
            or record["host_check_passed"] != receipt["passed"]
        ):
            raise ValueError("manifest receipt does not match the HostVerifier receipt contract")
        receipt_hash = hashlib.sha256(_canonical(receipt).encode("utf-8")).hexdigest()
        if record["verification_sha256"] != receipt_hash:
            raise ValueError("verification checksum does not match the canonical HostVerifier receipt")
        envelope = {
            "schema": EVIDENCE_ENVELOPE_SCHEMA,
            "decision_id": record["decision_id"],
            "action_id": record["action_id"],
            "input_sha256": record["input_sha256"],
            "initial_state_sha256": record["initial_state_sha256"],
            "resulting_state_sha256": record["resulting_state_sha256"],
            "verification_sha256": record["verification_sha256"],
        }
        evidence_hash = hashlib.sha256(_canonical(envelope).encode("utf-8")).hexdigest()
        if record["evidence_id"] != evidence_hash:
            raise ValueError("evidence ID does not match its deterministic decision/candidate envelope")
        key = (record["decision_id"], record["action_id"])
        if key in by_key:
            raise ValueError("manifest repeats a decision/action evidence record")
        by_key[key] = record

    row_keys: set[tuple[str, str]] = set()
    for row in rows:
        candidate = row.get("candidate")
        if not isinstance(candidate, dict):
            raise ValueError("dataset candidate must be an object")
        action_id = _required_string(candidate.get("action_id"), "dataset candidate action_id")
        key = (row["decision_id"], action_id)
        if key in row_keys:
            raise ValueError("dataset repeats a decision/action row")
        row_keys.add(key)
        record = by_key.get(key)
        if record is None:
            raise ValueError("manifest is missing a dataset decision/action receipt")
        row_input = {
            key: row[key]
            for key in ("observation", "environment", "budget", "agent_catalog")
        }
        row_input["candidate"] = candidate
        input_hash = hashlib.sha256(_canonical(row_input).encode("utf-8")).hexdigest()
        if (
            row.get("evidence_id") != record["evidence_id"]
            or row.get("label") != record["label"]
            or row.get("verifier") != manifest["verifier"]
            or record["input_sha256"] != input_hash
        ):
            raise ValueError("manifest receipt metadata or input hash does not match its dataset row")
    if row_keys != set(by_key):
        raise ValueError("manifest has evidence records absent from the dataset")
    if len({record["evidence_id"] for record in evidence_records}) != len(evidence_records):
        raise ValueError("manifest evidence IDs must be unique per decision/candidate")
    return manifest


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValueError(f"{name} must be a non-empty string of at most 160 characters")
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decision_content_sha256(group: DecisionGroup) -> str:
    """Fingerprint the encoded choice set without caller-controlled IDs."""
    entries = sorted(
        (np.asarray(pair.features, dtype="<f4", order="C").tobytes(), pair.label)
        for pair in group.pairs
    )
    digest = hashlib.sha256()
    for feature_bytes, label in entries:
        digest.update(len(feature_bytes).to_bytes(4, "big"))
        digest.update(feature_bytes)
        digest.update(bytes((label,)))
    return digest.hexdigest()


def load_dataset(
    path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    allow_fixture: bool = False,
) -> Dataset:
    """Load verified pair labels and reject family or scenario leakage."""
    source = Path(path)
    raw = source.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSONL at line {line_number}") from error
        if not isinstance(row, dict) or set(row) != ROW_FIELDS:
            raise ValueError(f"line {line_number} has an unsupported row shape")
        if row["schema"] != DATASET_SCHEMA:
            raise ValueError(f"line {line_number} has an unsupported dataset schema")
        if not isinstance(row["dataset_kind"], str) or row["dataset_kind"] not in DATASET_KINDS:
            raise ValueError(f"line {line_number} has an unsupported dataset kind")
        if row["dataset_kind"] == "synthetic_fixture" and not allow_fixture:
            raise ValueError("synthetic fixture data cannot be used to train a Loran artifact")
        if row["split"] not in SPLITS:
            raise ValueError(f"line {line_number} has an unsupported split")
        for key in ("family", "scenario_id", "episode_id", "decision_id", "evidence_id"):
            _required_string(row[key], f"line {line_number} {key}")
        if type(row["verified"]) is not bool or row["verified"] is not True:
            raise ValueError(f"line {line_number} label must be marked verified")
        if not isinstance(row["verifier"], str) or row["verifier"] not in VERIFIERS:
            raise ValueError(f"line {line_number} has no recognized independent verifier")
        if type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError(f"line {line_number} label must be the integer 0 or 1")
        rows.append(row)
    if not rows:
        raise ValueError("dataset contains no rows")
    kinds = {row["dataset_kind"] for row in rows}
    if len(kinds) != 1:
        raise ValueError("one training file cannot mix verified traces and fixture data")
    dataset_kind = kinds.pop()
    manifest: dict[str, Any] | None = None
    manifest_sha256: str | None = None
    if dataset_kind == "verified_action_traces":
        if manifest_path is None:
            raise ValueError("verified action traces require their collector manifest")
        manifest = _validate_manifest(manifest_path, dataset_bytes=raw, rows=rows)
        manifest_sha256 = sha256_file(manifest_path)
    elif manifest_path is not None:
        raise ValueError("synthetic fixtures do not use a real-training manifest")

    split_by_family: dict[str, str] = {}
    split_by_scenario: dict[str, str] = {}
    split_by_episode: dict[str, str] = {}
    family_by_scenario: dict[str, str] = {}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        split = row["split"]
        family = row["family"]
        scenario_id = row["scenario_id"]
        episode_id = row["episode_id"]
        for key, value, registry in (
            ("family", family, split_by_family),
            ("scenario_id", scenario_id, split_by_scenario),
            ("episode_id", episode_id, split_by_episode),
        ):
            previous = registry.setdefault(value, split)
            if previous != split:
                raise ValueError(f"{key} {value!r} appears in more than one split")
        previous_family = family_by_scenario.setdefault(scenario_id, family)
        if previous_family != family:
            raise ValueError(f"scenario_id {scenario_id!r} appears under multiple families")
        grouped.setdefault((split, row["decision_id"]), []).append(row)

    families = {
        split: tuple(sorted({row["family"] for row in rows if row["split"] == split}))
        for split in SPLITS
    }
    for split in SPLITS:
        if len(families[split]) < ARTIFACT_MIN_FAMILIES_PER_SPLIT:
            raise ValueError(
                f"{split} split needs at least {ARTIFACT_MIN_FAMILIES_PER_SPLIT} task families"
            )
    if any(
        set(families[left]) & set(families[right])
        for index, left in enumerate(SPLITS)
        for right in SPLITS[index + 1:]
    ):
        raise ValueError("task families must be disjoint across train, validation, and test")

    groups_by_split: dict[str, list[DecisionGroup]] = {split: [] for split in SPLITS}
    decision_ids: set[str] = set()
    content_split: dict[str, str] = {}
    for (split, decision_id), group_rows in sorted(grouped.items()):
        if decision_id in decision_ids:
            raise ValueError("decision_id must be globally unique")
        decision_ids.add(decision_id)
        if len(group_rows) < 2:
            raise ValueError(f"decision {decision_id!r} must have at least two candidates")
        first = group_rows[0]
        fixed_fields = ("family", "scenario_id", "episode_id")
        for row in group_rows[1:]:
            if any(row[key] != first[key] for key in fixed_fields):
                raise ValueError(f"decision {decision_id!r} mixes scenario metadata")
            for key in ("observation", "environment", "budget", "agent_catalog"):
                if _canonical(row[key]) != _canonical(first[key]):
                    raise ValueError(f"decision {decision_id!r} has inconsistent {key}")
        candidate_ids: set[str] = set()
        pairs: list[Pair] = []
        for row in group_rows:
            candidate = row["candidate"]
            if not isinstance(candidate, dict):
                raise ValueError("candidate must be an object")
            action_id = _required_string(candidate.get("action_id"), "candidate.action_id")
            if action_id in candidate_ids:
                raise ValueError(f"decision {decision_id!r} repeats candidate action_id")
            candidate_ids.add(action_id)
            features = encode_state_action(
                row["observation"], row["environment"], row["budget"], row["agent_catalog"], candidate,
            )
            pairs.append(Pair(action_id, features, row["label"], row["verifier"], row["evidence_id"]))
        if sum(pair.label for pair in pairs) != 1:
            raise ValueError(f"decision {decision_id!r} must have exactly one verified preferred candidate")
        group = DecisionGroup(
            split, first["family"], first["scenario_id"], first["episode_id"],
            decision_id, tuple(pairs),
        )
        content_digest = _decision_content_sha256(group)
        previous_split = content_split.setdefault(content_digest, split)
        if previous_split != split:
            raise ValueError("identical decision content appears in more than one split")
        groups_by_split[split].append(group)
    for split in SPLITS:
        if not groups_by_split[split]:
            raise ValueError(f"{split} split has no decision groups")
        if len(families[split]) < ARTIFACT_MIN_FAMILIES_PER_SPLIT:
            raise ValueError(
                f"{split} split needs at least {ARTIFACT_MIN_FAMILIES_PER_SPLIT} task families"
            )
        if len(groups_by_split[split]) < ARTIFACT_MIN_DECISIONS_PER_SPLIT:
            raise ValueError(
                f"{split} split needs at least {ARTIFACT_MIN_DECISIONS_PER_SPLIT} decisions"
            )
    return Dataset(
        dataset_kind, hashlib.sha256(raw).hexdigest(),
        {split: tuple(groups_by_split[split]) for split in SPLITS},
        families,
        manifest["data_origin"] if manifest else "synthetic_fixture",
        manifest["production_traffic"] if manifest else False,
        manifest_sha256,
    )


def _initial_scorer(input_dim: int, hidden_dim: int, seed: int) -> NumpyScorer:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, math.sqrt(2.0 / input_dim), (input_dim, hidden_dim)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = rng.normal(0.0, math.sqrt(1.0 / hidden_dim), (hidden_dim, 1)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    return NumpyScorer(w1, b1, w2, b2)


def _copy_scorer(scorer: NumpyScorer) -> NumpyScorer:
    return NumpyScorer(scorer.w1.copy(), scorer.b1.copy(), scorer.w2.copy(), scorer.b2.copy())


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    values = np.exp(shifted)
    return values / np.sum(values)


def evaluate(scorer: NumpyScorer, groups: tuple[DecisionGroup, ...]) -> dict[str, float]:
    if not groups:
        raise ValueError("evaluation split cannot be empty")
    losses: list[float] = []
    correct = 0
    for group in groups:
        features = np.stack([pair.features for pair in group.pairs])
        scores = scorer.score_features(features)
        labels = np.asarray([pair.label for pair in group.pairs], dtype=np.float32)
        probabilities = _softmax(scores)
        selected = int(np.argmax(scores))
        target = int(np.argmax(labels))
        losses.append(float(-math.log(max(float(probabilities[target]), 1e-12))))
        correct += int(selected == target)
    return {
        "decision_count": float(len(groups)),
        "mean_cross_entropy": float(np.mean(losses)),
        "top1_accuracy": correct / len(groups),
    }


def _validate_fit_groups(
    train_groups: tuple[DecisionGroup, ...],
    validation_groups: tuple[DecisionGroup, ...],
) -> None:
    if any(group.split != "train" for group in train_groups):
        raise ValueError("fit() training groups must all come from the train split")
    if any(group.split != "validation" for group in validation_groups):
        raise ValueError("fit() validation groups must all come from the validation split")
    train_families = {group.family for group in train_groups}
    validation_families = {group.family for group in validation_groups}
    if train_families & validation_families:
        raise ValueError("fit() train and validation task families must be disjoint")
    train_episodes = {group.episode_id for group in train_groups}
    validation_episodes = {group.episode_id for group in validation_groups}
    if train_episodes & validation_episodes:
        raise ValueError("fit() train and validation episodes must be disjoint")
    train_decisions = {group.decision_id for group in train_groups}
    validation_decisions = {group.decision_id for group in validation_groups}
    if train_decisions & validation_decisions:
        raise ValueError("fit() train and validation decisions must be disjoint")
    for split, groups in (("train", train_groups), ("validation", validation_groups)):
        if len({group.family for group in groups}) < ARTIFACT_MIN_FAMILIES_PER_SPLIT:
            raise ValueError(
                f"fit() {split} split needs at least {ARTIFACT_MIN_FAMILIES_PER_SPLIT} task families"
            )
        if len(groups) < ARTIFACT_MIN_DECISIONS_PER_SPLIT:
            raise ValueError(
                f"fit() {split} split needs at least {ARTIFACT_MIN_DECISIONS_PER_SPLIT} decisions"
            )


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
) -> tuple[NumpyScorer, dict[str, Any]]:
    """Fit a pairwise softmax MLP with SGD/Adam and validation early stopping."""
    if not train_groups or not validation_groups:
        raise ValueError("training and validation groups must both be non-empty")
    _validate_fit_groups(train_groups, validation_groups)
    if hidden_dim < 1 or epochs < 1 or patience < 1:
        raise ValueError("hidden_dim, epochs, and patience must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be non-negative and finite")
    input_dim = len(FEATURE_NAMES)
    if any(pair.features.shape != (input_dim,) for group in (*train_groups, *validation_groups) for pair in group.pairs):
        raise ValueError("dataset feature vectors do not match the active feature schema")

    model = _initial_scorer(input_dim, hidden_dim, seed)
    initial_fingerprint = model.fingerprint()
    params = [model.w1.copy(), model.b1.copy(), model.w2.copy(), model.b2.copy()]
    first_moments = [np.zeros_like(value) for value in params]
    second_moments = [np.zeros_like(value) for value in params]
    rng = np.random.default_rng(seed + 1)
    best_params = [value.copy() for value in params]
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    step = 0
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_groups))
        for group_index in order:
            group = train_groups[int(group_index)]
            x = np.stack([pair.features for pair in group.pairs]).astype(np.float32, copy=False)
            target = np.asarray([pair.label for pair in group.pairs], dtype=np.float32)
            w1, b1, w2, b2 = params
            preactivation = x @ w1 + b1
            hidden = np.maximum(preactivation, 0.0)
            scores = (hidden @ w2 + b2).reshape(-1)
            probabilities = _softmax(scores)
            gradient_scores = probabilities - target
            gradient_w2 = hidden.T @ gradient_scores.reshape(-1, 1)
            gradient_b2 = np.asarray([gradient_scores.sum()], dtype=np.float32)
            gradient_hidden = gradient_scores.reshape(-1, 1) @ w2.T
            gradient_pre = gradient_hidden * (preactivation > 0.0)
            gradient_w1 = x.T @ gradient_pre + l2 * w1
            gradient_b1 = gradient_pre.sum(axis=0)
            gradients = [gradient_w1, gradient_b1, gradient_w2, gradient_b2]
            step += 1
            for index, gradient in enumerate(gradients):
                first_moments[index] = beta1 * first_moments[index] + (1.0 - beta1) * gradient
                second_moments[index] = beta2 * second_moments[index] + (1.0 - beta2) * gradient * gradient
                corrected_first = first_moments[index] / (1.0 - beta1 ** step)
                corrected_second = second_moments[index] / (1.0 - beta2 ** step)
                params[index] -= learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
            params = [np.asarray(value, dtype=np.float32) for value in params]

        model = NumpyScorer(*params)
        train_metrics = evaluate(model, train_groups)
        validation_metrics = evaluate(model, validation_groups)
        history.append({
            "epoch": float(epoch),
            "train_cross_entropy": train_metrics["mean_cross_entropy"],
            "train_top1_accuracy": train_metrics["top1_accuracy"],
            "validation_cross_entropy": validation_metrics["mean_cross_entropy"],
            "validation_top1_accuracy": validation_metrics["top1_accuracy"],
        })
        if validation_metrics["mean_cross_entropy"] < best_val_loss - 1e-9:
            best_val_loss = validation_metrics["mean_cross_entropy"]
            best_epoch = epoch
            best_params = [value.copy() for value in params]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    trained = NumpyScorer(*best_params)
    trained_fingerprint = trained.fingerprint()
    if trained_fingerprint == initial_fingerprint:
        raise RuntimeError("training did not change initialized weights")
    result = {
        "seed": seed,
        "hidden_dim": hidden_dim,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "learning_rate": learning_rate,
        "l2": l2,
        "initial_weights_sha256": initial_fingerprint,
        "trained_weights_sha256": trained_fingerprint,
        "train_metrics": evaluate(trained, train_groups),
        "validation_metrics": evaluate(trained, validation_groups),
        "history": history,
    }
    return trained, result


def export_onnx(
    scorer: NumpyScorer,
    output_path: str | Path,
    validation_groups: tuple[DecisionGroup, ...],
) -> tuple[str, float, int]:
    """Export and check score and argmax parity on validation decision groups."""
    if not validation_groups:
        raise ValueError("ONNX parity requires actual validation decision groups")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError("refusing to overwrite an existing ONNX artifact")
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, scorer.input_dim])
    outputs = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [None, 1])
    initializers = [
        numpy_helper.from_array(scorer.w1, "w1"),
        numpy_helper.from_array(scorer.b1, "b1"),
        numpy_helper.from_array(scorer.w2, "w2"),
        numpy_helper.from_array(scorer.b2, "b2"),
    ]
    nodes = [
        helper.make_node("Gemm", ["features", "w1", "b1"], ["preactivation"]),
        helper.make_node("Relu", ["preactivation"], ["hidden"]),
        helper.make_node("Gemm", ["hidden", "w2", "b2"], ["scores"]),
    ]
    graph = helper.make_graph(nodes, "loran_action_pair_scorer", [inputs], [outputs], initializers)
    model = helper.make_model(
        graph,
        producer_name="brain-loran-lab",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = min(model.ir_version, 8)
    model.metadata_props.add(key="feature_schema_id", value=FEATURE_SCHEMA_ID)
    model.metadata_props.add(key="feature_dim", value=str(scorer.input_dim))
    onnx.checker.check_model(model)
    onnx.save_model(model, output)
    artifact_hash = sha256_file(output)
    runtime_model = OnnxScorer(output, expected_sha256=artifact_hash)
    features_by_group = [np.stack([pair.features for pair in group.pairs]) for group in validation_groups]
    probes = np.vstack(features_by_group).astype(np.float32, copy=False)
    expected = scorer.score_features(probes)
    observed = runtime_model.score_features(probes)
    max_abs_error = float(np.max(np.abs(expected - observed)))
    if not np.allclose(expected, observed, rtol=1e-5, atol=1e-5):
        output.unlink(missing_ok=True)
        raise RuntimeError("NumPy and ONNX Runtime inference differ beyond tolerance")
    offset = 0
    for features in features_by_group:
        stop = offset + len(features)
        if int(np.argmax(expected[offset:stop])) != int(np.argmax(observed[offset:stop])):
            output.unlink(missing_ok=True)
            raise RuntimeError("NumPy and ONNX Runtime choose different candidates on validation data")
        offset = stop
    return artifact_hash, max_abs_error, len(validation_groups)


def _write_manifest(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError("refusing to overwrite an existing model manifest")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_artifact(
    data_path: str | Path,
    output_path: str | Path,
    *,
    manifest_path: str | Path,
    seed: int = 20261226,
    hidden_dim: int = 32,
    epochs: int = 100,
    learning_rate: float = 0.01,
    l2: float = 0.0001,
    patience: int = 15,
) -> dict[str, Any]:
    """Train only from verified traces, export ONNX, and write provenance."""
    dataset = load_dataset(data_path, manifest_path=manifest_path)
    scorer, training = fit(
        dataset.groups["train"], dataset.groups["validation"],
        seed=seed, hidden_dim=hidden_dim, epochs=epochs,
        learning_rate=learning_rate, l2=l2, patience=patience,
    )
    test_metrics = evaluate(scorer, dataset.groups["test"])
    output = Path(output_path)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if manifest_path.exists():
        raise FileExistsError("refusing to overwrite an existing model manifest")
    artifact_hash, parity_error, parity_decisions = export_onnx(
        scorer, output, dataset.groups["validation"],
    )
    sample_size_gate = {
        "passed": True,
        "is_quality_evidence": False,
        "minimum_families_per_split": ARTIFACT_MIN_FAMILIES_PER_SPLIT,
        "minimum_decisions_per_split": ARTIFACT_MIN_DECISIONS_PER_SPLIT,
        "counts": {
            split: {
                "families": len(dataset.families[split]),
                "decisions": len(dataset.groups[split]),
                "candidate_rows": sum(len(group.pairs) for group in dataset.groups[split]),
            }
            for split in SPLITS
        },
    }
    manifest = {
        "schema": "loran-neural-controller-artifact-v1",
        "artifact_kind": "trained_structured_action_scorer",
        "dataset_kind": dataset.kind,
        "dataset_sha256": dataset.sha256,
        "training_manifest_sha256": dataset.manifest_sha256,
        "data_origin": dataset.data_origin,
        "production_traffic": dataset.production_traffic,
        "artifact_sample_size_gate": sample_size_gate,
        "family_assignment": {key: list(value) for key, value in dataset.families.items()},
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": len(FEATURE_NAMES),
        "architecture": "candidate-pair MLP: input -> ReLU(hidden) -> scalar score",
        "training_algorithm": "grouped softmax cross-entropy with Adam and validation early stopping",
        "training": training,
        "test_metrics": test_metrics,
        "onnx_sha256": artifact_hash,
        "numpy_onnx_max_abs_error": parity_error,
        "numpy_onnx_argmax_parity_decisions": parity_decisions,
        "provenance_limit": (
            "Checksums bind this manifest, JSONL, decision/candidate records, and replay protocol together. "
            "A JSON manifest is not a cryptographic signature and cannot authenticate its producer or source."
        ),
        "claim_boundary": (
            "This artifact is a trained structured action-selection policy. It is not a language model "
            "and does not establish a quality gain without a locked practical holdout evaluation."
        ),
    }
    _write_manifest(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="verified JSONL pair dataset")
    parser.add_argument("--manifest", required=True, type=Path, help="collector provenance/replay manifest")
    parser.add_argument("--output", required=True, type=Path, help="new ONNX artifact path")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--l2", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args(argv)
    try:
        manifest = train_artifact(
            args.data, args.output, manifest_path=args.manifest,
            seed=args.seed, hidden_dim=args.hidden_dim,
            epochs=args.epochs, learning_rate=args.learning_rate, l2=args.l2,
            patience=args.patience,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps({
        "artifact": str(args.output),
        "sha256": manifest["onnx_sha256"],
        "families": manifest["family_assignment"],
        "artifact_sample_size_gate": manifest["artifact_sample_size_gate"],
        "training_metrics": manifest["training"]["train_metrics"],
        "validation_metrics": manifest["training"]["validation_metrics"],
        "test_metrics": manifest["test_metrics"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
