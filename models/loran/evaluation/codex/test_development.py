from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from models.loran.evaluation.codex import development as study, paired_policy as policy, tasks
from models.loran.training.train_v2 import OnnxScorerV2


def record(strategy, tokens, success=True):
    return {"arm": strategy, "strategy": strategy, "rep": 1,
            "execution": {"status": "completed", "usage": {"output_tokens": tokens}},
            "edits": {"valid": True}, "success": success,
            "receipt": {"status": "passed" if success else "failed", "grader_sha256": "grader"},
            "before_sha256": "files", "prompt_sha256": strategy}


DIRECT, FOCUSED = policy.STRATEGIES


def example():
    cases, rows = [], []
    for i, (direct, focused) in enumerate([(300, 400), (500, 200), (300, 250)]):
        split = "train" if i < 2 else "validation"
        cases.append({"id": str(i), "family": str(i), "split": split,
                      "state": {"source_ref_count": i * 40, "evidence_count": 3},
                      "snapshot_sha256": "files", "grader_sha256": "grader",
                      "prompts": {s: s for s in policy.STRATEGIES}})
        rows += [dict(record(s, n), task_id=str(i), split=split)
                 for s, n in zip(policy.STRATEGIES, (direct, focused))]
    return cases, rows


def test_token_tiebreak_never_rewards_cheaper_failure():
    assert policy.target(record(DIRECT, 1, False), record(FOCUSED, 100000)) == 1
    assert policy.target(record(DIRECT, 100000), record(FOCUSED, 1, False)) == -1
    assert policy.target(record(DIRECT, 1, False), record(FOCUSED, 900, False)) == 0
    assert policy.target(record(DIRECT, 100), record(FOCUSED, 50)) == pytest.approx(0.1)
    assert policy.target(record(DIRECT, 50), record(FOCUSED, 100)) == pytest.approx(-0.1)
    for unknown in (None, False, 0, -1):
        with pytest.raises(ValueError):
            policy.target(record(DIRECT, unknown), record(FOCUSED, 1))
    with pytest.raises(ValueError):
        policy.target(dict(record(DIRECT, 400), execution={"status": "timeout"}), record(FOCUSED, 200))
    with pytest.raises(ValueError):
        policy.target(dict(record(DIRECT, 400), edits={"valid": False}), record(FOCUSED, 200))


def test_fixed_selected_without_validation_or_test():
    assert policy.fixed_control([{"split": "train", "target": 1}, {"split": "validation", "target": -1},
                                 {"split": "test", "target": -1}]) == FOCUSED
    assert policy.fixed_control([{"split": "train", "target": -1}] +
                                [{"split": "train", "target": 0.2}] * 10) == DIRECT


def test_features_reject_labels_and_include_strategy():
    state = {"source_ref_count": 5, "evidence_count": 3}
    x = policy.features(state, 480)
    assert np.count_nonzero(x[0] != x[1]) == 2
    with pytest.raises(ValueError):
        policy.features({**state, "success": True}, 480)
    with pytest.raises(ValueError):
        policy.fit_head([x, x[::-1]], [1, -1])


def test_fit_on_training_only_and_runtime_parity(tmp_path: Path):
    cases, rows = example()
    path = tmp_path / "model.onnx"
    fit = policy.train(cases, rows, path, 480)
    assert fit["fit"]["train_mse"] < fit["fit"]["train_mse_initial"]
    assert fit["fit"]["initial_sha256"] != fit["fit"]["trained_sha256"]
    assert fit["max_abs_error"] < 1e-5
    assert fit["promotion_eligible"] is False
    runtime = OnnxScorerV2(path, expected_sha256=fit["onnx_sha256"])
    for t, p in zip(cases, fit["pairs"]):
        assert policy.choose(runtime, policy.features(t["state"], 480)) == p["prediction"]
    changed = deepcopy(rows)
    changed[-1]["execution"]["usage"]["output_tokens"] = 50000
    second = policy.train(cases, changed, tmp_path / "second.onnx", 480)
    assert fit["onnx_sha256"] == second["onnx_sha256"]
    assert fit["pairs"][-1]["target"] != second["pairs"][-1]["target"]


@pytest.mark.parametrize("problem", ["test", "missing", "repeat", "overlap", "grader", "prompt", "snapshot"])
def test_training_rejects_unverified_or_overlapping_pairs(problem, tmp_path):
    cases, rows = example()
    if problem == "test":
        cases[-1]["split"] = "test"
    elif problem == "missing":
        rows.pop()
    elif problem == "repeat":
        rows.append(rows[0])
    elif problem == "overlap":
        cases[0]["family"] = cases[-1]["family"]
    elif problem == "grader":
        rows[-1]["receipt"]["grader_sha256"] = "changed"
    elif problem == "prompt":
        rows[0]["prompt_sha256"] = "changed"
    elif problem == "snapshot":
        rows[0]["before_sha256"] = "changed"
    with pytest.raises(ValueError):
        policy.train(cases, rows, tmp_path / "model.onnx", 480)


def test_disjoint_catalog_and_locked_schedule():
    original = tasks.TASKS
    with study.catalog() as cases:
        assert [t["split"] for t in cases] == ["train"] * 5 + ["validation"] + ["test"] * 3
        planned = study.schedule(cases)
        assert len(planned) == 30
        assert study.schedule(cases) == planned
        assert all((row["arm"] != study.ROUTED) for row in planned[:12])
        assert len({(r["task_id"], r["arm"], r["rep"]) for r in planned}) == 30
        for task in cases:
            assert study.prompt(task, DIRECT) == study.run.prompt_for(task, DIRECT)
            assert study.prompt(task, FOCUSED) == study.prompt(task, DIRECT) + study.FOCUS
            assert task["id"] in tasks.REGRESSIONS
    assert tasks.TASKS is original
