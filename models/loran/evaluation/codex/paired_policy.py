"""Exploratory Loran v2 paired utility head for verified Codex repairs.

The outcome classifier in train_v2 has a separate data contract. These scores
are utility contrasts, never calibrated probabilities of a correct patch.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import onnx

from models.loran.training.features_v2 import FEATURE_NAMES_V2, encode_state_action_v2
from models.loran.training.train_v2 import (
    CandidateOutcome, DecisionGroup, NumpyScorerV2, OnnxScorerV2, export_onnx,
)
from .run import canonical, policy_input, sha


STRATEGIES = ("minimal_patch", "defensive_validation")
SIGNALS = ("goals.source_ref_count", "goals.evidence_count")
RIDGE = 0.25
MAX_TOKEN_PREFERENCE = 0.20
OBJECTIVE = "paired-success-then-output-v1"


def observe(root: Path, task: dict) -> dict[str, int]:
    """Count source definitions and existing public test methods before dispatch."""
    def functions(path: Path):
        tree = ast.parse(path.read_bytes())
        return [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]

    return {
        "source_ref_count": sum(len(functions(root / name)) for name in task["allowed_files"]),
        "evidence_count": sum(node.name.startswith("test_") for name in task["public_tests"]
                              for node in functions(root / "tests" / name)),
    }


def features(state: dict, timeout: float) -> np.ndarray:
    if set(state) != {"source_ref_count", "evidence_count"}:
        raise ValueError("only pre-action counts may enter the policy")
    data = policy_input(timeout)
    data["observation"]["goal_criteria"][0].update(state)
    context = [data[key] for key in ("observation", "environment", "budget", "agent_catalog")]
    return np.stack([
        encode_state_action_v2(*context, {**data["candidates"][0], "action_id": "action." + strategy,
                                         "strategy_class": strategy})
        for strategy in STRATEGIES
    ])


def target(direct: dict, focused: dict) -> float:
    """Signed advantage of the focused strategy on this one paired observation."""
    for row, strategy in zip((direct, focused), STRATEGIES):
        if (row["strategy"] != strategy or row["execution"]["status"] != "completed"
                or row["receipt"]["status"] not in {"passed", "failed"}
                or type(row["success"]) is not bool
                or row["success"] != (row["edits"]["valid"] and row["receipt"]["status"] == "passed")):
            raise ValueError("unverified or mismatched outcome")
    if direct["success"] != focused["success"]:
        return 1.0 if focused["success"] else -1.0
    if not direct["success"]:
        return 0.0
    a, b = (row["execution"]["usage"]["output_tokens"] for row in (direct, focused))
    if any(type(x) is not int or x <= 0 for x in (a, b)):
        raise ValueError("positive measured output counts required for successful ties")
    return MAX_TOKEN_PREFERENCE * (a - b) / max(a, b)


def _hidden_layer() -> tuple[np.ndarray, np.ndarray]:
    # Three ReLU units per strategy. For counts x in [0,1], relu(x+s-1)
    # implements x if that strategy is active (s=1), zero otherwise.
    weights = np.zeros((len(FEATURE_NAMES_V2), 6), dtype=np.float32)
    bias = np.zeros(6, dtype=np.float32)
    for offset, strategy in zip((0, 3), STRATEGIES):
        weights[FEATURE_NAMES_V2.index("candidate.strategy." + strategy), offset:offset + 3] = 1
        for i, signal in enumerate(SIGNALS, offset + 1):
            weights[FEATURE_NAMES_V2.index(signal), i] = 1
            bias[i] = -1
    return weights, bias


def fit_head(inputs: list[np.ndarray], advantages: list[float]) -> tuple[NumpyScorerV2, dict]:
    """Train just three coefficients. Do not fit a large network to five families."""
    if len(inputs) != len(advantages) or len(inputs) < 2:
        raise ValueError("incomplete pairs")
    w1, b1 = _hidden_layer()
    matrix = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(advantages, dtype=np.float64)
    if (matrix.shape != (len(inputs), 2, len(FEATURE_NAMES_V2)) or not np.isfinite(matrix).all()
            or y.shape != (len(inputs),) or not np.isfinite(y).all() or (np.abs(y) > 1).any()):
        raise ValueError("invalid training inputs")
    hidden = np.maximum(matrix @ w1 + b1, 0)
    x = hidden[:, 1, 3:]
    if (not np.array_equal(x, hidden[:, 0, :3]) or not (x[:, 0] == 1).all()
            or hidden[:, 0, 3:].any() or hidden[:, 1, :3].any()):
        raise ValueError("strategies must share the same pre-action counts")
    # Unpenalized intercept, shrink the two state effects toward a fixed strategy.
    coef = np.linalg.solve(x.T @ x + np.diag([0, RIDGE, RIDGE]), x.T @ y)
    w2 = np.concatenate((-coef, coef)).reshape(-1, 1) * 0.5
    initial = NumpyScorerV2(w1, b1, np.zeros_like(w2), np.zeros(1))
    model = NumpyScorerV2(w1, b1, w2, np.zeros(1))
    return model, {
        "initial_sha256": initial.fingerprint(), "trained_sha256": model.fingerprint(),
        "ridge": RIDGE, "coefficients": dict(zip(("intercept", *SIGNALS), coef.tolist())),
        "train_mse_initial": float(np.mean(y ** 2)), "train_mse": float(np.mean((x @ coef - y) ** 2)),
    }


def choose(model, matrix: np.ndarray) -> dict:
    scores = model.score_features(matrix)
    if not np.allclose(scores, model.score_features(matrix[::-1].copy())[::-1], atol=1e-6, rtol=0):
        raise RuntimeError("batch order changed model scores")
    gap = float(scores[1] - scores[0])
    return {"strategy": STRATEGIES[int(gap > 1e-6)], "scores": dict(zip(STRATEGIES, scores.tolist())),
            "tie": abs(gap) <= 1e-6, "advantage": gap, "reversed_order_checked": True,
            "features_sha256": sha(matrix.astype("<f4").tobytes())}


def fixed_control(pairs: list[dict]) -> str:
    """Choose the constant policy on train only, success count before tokens."""
    values = [p["target"] for p in pairs if p["split"] == "train"]
    if not values:
        raise ValueError("no train contrasts for fixed control")
    wins = sum(v == 1 for v in values) - sum(v == -1 for v in values)
    tie_break = sum(v for v in values if abs(v) < 1)
    return STRATEGIES[int((wins, tie_break) > (0, 0))]


def train(tasks: list[dict], records: list[dict], path: Path, timeout: float) -> dict:
    """Use fresh paired records only. Validation is diagnostic, never tuned on."""
    index = {(r["task_id"], r["strategy"]): r for r in records}
    expected = {(t["id"], s) for t in tasks for s in STRATEGIES}
    if (len(index) != len(records) or set(index) != expected
            or len({t["family"] for t in tasks}) != len(tasks)
            or {t["split"] for t in tasks} != {"train", "validation"}):
        raise ValueError("need distinct complete train and validation families")
    inputs, advantages, validation, audit = [], [], [], []
    for task in tasks:
        rows = [index[task["id"], s] for s in STRATEGIES]
        if any(row["split"] != task["split"] or row["arm"] != s or row["rep"] != 1
               or row["before_sha256"] != task["snapshot_sha256"]
               or row["receipt"]["grader_sha256"] != task["grader_sha256"]
               or row["prompt_sha256"] != task["prompts"][s] for row, s in zip(rows, STRATEGIES)):
            raise ValueError("pair does not match its frozen task")
        x, y = features(task["state"], timeout), target(*rows)
        audit.append({"task_id": task["id"], "split": task["split"], "target": y,
                      "record_sha256": [sha(canonical(r)) for r in rows]})
        if task["split"] == "train":
            inputs.append(x)
            advantages.append(y)
        else:
            candidates = tuple(CandidateOutcome(r["strategy"], vector, int(r["success"]),
                                                sha(canonical(r["receipt"]))) for r, vector in zip(rows, x))
            validation.append(DecisionGroup("validation", task["family"], task["id"], task["id"], candidates))
    model, fit = fit_head(inputs, advantages)
    export_onnx(model, path, tuple(validation))
    graph = onnx.load(path)
    graph.metadata_props.add(key="objective", value=OBJECTIVE)
    graph.metadata_props.add(key="scope", value="development-only; relative utility; no probability calibration")
    onnx.save(graph, path)
    digest = sha(path.read_bytes())
    runtime = OnnxScorerV2(path, expected_sha256=digest)
    errors = []
    for task, item in zip(tasks, audit):
        x = features(task["state"], timeout)
        errors.append(float(np.abs(model.score_features(x) - runtime.score_features(x)).max()))
        item["prediction"] = choose(runtime, x)
    if max(errors) > 1e-5:
        raise RuntimeError("final ONNX differs from NumPy")
    return {"objective": OBJECTIVE, "development_only": True, "promotion_eligible": False,
            "fixed_control_chosen_on_train": fixed_control(audit),
            "fit": fit, "onnx_sha256": digest, "max_abs_error": max(errors), "pairs": audit}
