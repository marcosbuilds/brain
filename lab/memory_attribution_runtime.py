"""CPU inference for the archived MSC memory-attribution experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from braincore.paths import LOCAL_ROOT, WORKSPACE_ROOT


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class MemoryAttributionRuntime:
    """Load a hash-checked head and reuse the Brain's local text encoder."""

    def __init__(self, workspace_root: str | Path, encoder: Any) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.encoder = encoder
        registry_path = self.workspace_root / "experiments" / "evaluations" / "memory_attribution" / "model-registry.json"
        self.registry = json.loads(registry_path.read_text(encoding="utf-8"))
        if (self.registry.get("model") != "msc_memory_attribution_experiment"
                or self.registry.get("release_status") != "archived_experiment"):
            raise ValueError("MSC memory-attribution registry is not an archived experiment")
        artifact = self.registry["artifacts"]
        self.head_path = (WORKSPACE_ROOT / artifact["head"]["path"]).resolve()
        self.encoder_path = (
            LOCAL_ROOT / "runtime" / "fastembed-cache"
            / "models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"
            / "snapshots" / artifact["encoder_revision"] / "model_optimized.onnx"
        ).resolve()
        self.tokenizer_path = self.encoder_path.parent / "tokenizer.json"
        self.contract_path = self.workspace_root / "experiments" / "evaluations" / "memory_attribution" / "FEATURE_CONTRACT.json"
        self._verify_artifact(self.head_path, artifact["head"]["sha256"], "MSC memory-attribution ONNX head")
        self._verify_artifact(self.encoder_path, artifact["encoder_onnx_sha256"], "MiniLM encoder")
        self._verify_artifact(self.tokenizer_path, artifact["tokenizer_sha256"], "MiniLM tokenizer")
        contract_hash = self.registry["reproducibility"]["feature_contract_sha256"]
        self._verify_artifact(self.contract_path, contract_hash, "MSC memory-attribution feature contract")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.head_path), sess_options=options, providers=["CPUExecutionProvider"],
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "pair_features" or len(outputs) != 1 or outputs[0].name != "probability":
            raise ValueError("MSC memory-attribution ONNX artifact does not match the registered feature contract")
        self.threshold = float(self.registry["evidence"]["primary_seed_test_metrics"]["threshold"])

    def _verify_artifact(self, path: Path, expected_hash: str, label: str) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"{label} is missing from the local experiment bundle")
        actual = _sha256(path)
        if actual.lower() != expected_hash.lower():
            raise ValueError(f"{label} SHA-256 does not match the MSC memory-attribution registry")

    @staticmethod
    def _normalise(vector: object) -> np.ndarray:
        array = np.asarray(vector, dtype=np.float32)
        if array.shape != (384,) or not np.isfinite(array).all():
            raise ValueError("MiniLM returned an invalid 384-value embedding")
        norm = float(np.linalg.norm(array))
        if norm <= 0:
            raise ValueError("MiniLM returned a zero-length embedding")
        return array / norm

    def provenance(self) -> dict[str, object]:
        return {
            "model": self.registry["model"],
            "version": self.registry["version"],
            "build_sha256": self.registry["build_sha256"],
            "head_sha256": self.registry["artifacts"]["head"]["sha256"],
            "encoder_sha256": self.registry["artifacts"]["encoder_onnx_sha256"],
            "tokenizer_sha256": self.registry["artifacts"]["tokenizer_sha256"],
            "execution_provider": "CPUExecutionProvider",
            "task_scope": self.registry["scope"],
        }

    def score(self, prior_history: str, current_turn: str, candidate: str) -> dict[str, object]:
        values = (prior_history, current_turn, candidate)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("history, current turn and candidate must be non-empty text")
        evidence_context = (
            f"Prior turns by this speaker: {prior_history.strip()}\n"
            f"Current utterance: {current_turn.strip()}"
        )
        vectors = self.encoder.encode_passages([evidence_context, candidate.strip()])
        history_vector = self._normalise(vectors[0])
        candidate_vector = self._normalise(vectors[1])
        features = np.concatenate((
            history_vector,
            candidate_vector,
            np.abs(history_vector - candidate_vector),
            history_vector * candidate_vector,
            np.asarray([np.dot(history_vector, candidate_vector)], dtype=np.float32),
        )).astype(np.float32, copy=False).reshape(1, -1)
        if features.shape[1] != 1537:
            raise ValueError("Memory-attribution feature vector differs from its registered 1537-value contract")
        score = float(self.session.run(["probability"], {"pair_features": features})[0][0, 0])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Memory-attribution experiment returned a non-finite or out-of-range score")
        return {
            "score": score,
            "threshold": self.threshold,
            "predicted_same_speaker": score >= self.threshold,
            "model": self.registry["model"],
            "version": self.registry["version"],
        }

    def score_first_heldout_pair(self, dataset_path: str | Path) -> dict[str, object]:
        path = Path(dataset_path)
        rows: list[dict[str, Any]] = []
        pair_id: str | None = None
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if pair_id is None:
                    pair_id = row["pair_group_id"]
                if row.get("pair_group_id") != pair_id:
                    break
                rows.append(row)
                if len(rows) == 2:
                    break
        if len(rows) != 2 or {row.get("label") for row in rows} != {0, 1}:
            raise ValueError("held-out dataset does not begin with one complete labelled pair")
        results = []
        for row in rows:
            result = self.score(row["prior_history"], row["current_turn"], row["candidate"])
            result.update({
                "label": int(row["label"]),
                "correct": bool(result["predicted_same_speaker"] == bool(row["label"])),
            })
            results.append(result)
        return {"pair": tuple(results), "pair_both_correct": all(item["correct"] for item in results)}


def serialisable_demo_result(result: dict[str, object], provenance: dict[str, object]) -> dict[str, object]:
    pair = result["pair"]
    assert isinstance(pair, tuple)
    return {
        "schema": "memory-attribution-terminal-inference-v1",
        "provenance": provenance,
        "heldout_pair": [
            {
                "label": item["label"],
                "score": item["score"],
                "threshold": item["threshold"],
                "predicted_same_speaker": item["predicted_same_speaker"],
                "correct": item["correct"],
            }
            for item in pair
        ],
        "pair_both_correct": result["pair_both_correct"],
        "raw_text_saved": False,
    }
