"""Regression checks for study integrity, not performance evidence."""
from pathlib import Path

import numpy as np
import pytest

from models.loran.evaluation.codex.run import (
    ARMS, check_edits, execution_metadata, inventory, make_schedule, matrix_coverage, policy_input, summarize,
)
from models.loran.training.features import encode_state_action
from models.loran.training.features_v2 import encode_state_action_v2
from models.loran.training.inference import select_candidate


def test_repeated_tasks_are_scheduled_once_per_arm_and_randomized_reproducibly():
    schedule = make_schedule(["alpha", "beta", "gamma"], 2, 412)
    assert schedule == make_schedule(["alpha", "beta", "gamma"], 2, 412)
    assert len(schedule) == 18
    expected = {(task, repetition, arm) for task in ("alpha", "beta", "gamma")
                for repetition in (1, 2) for arm in ARMS}
    assert {(row["task_id"], row["repetition"], row["arm"]) for row in schedule} == expected
    assert schedule != make_schedule(["alpha", "beta", "gamma"], 2, 413)


def test_original_tests_cannot_be_changed_or_removed_but_new_tests_are_allowed():
    before = {"braincore/code.py": "a", "tests/test_original.py": "b", "data/manifest.json": "c"}
    after = {"braincore/code.py": "x", "tests/test_original.py": "b", "data/manifest.json": "c",
             "tests/test_regression.py": "z"}
    assert check_edits(before, after, ["braincore/code.py"])["valid"]
    after["tests/test_original.py"] = "modified"
    assert check_edits(before, after, ["braincore/code.py"])["forbidden_files"] == ["tests/test_original.py"]
    del after["tests/test_original.py"]
    assert not check_edits(before, after, ["braincore/code.py"])["valid"]
    after["braincore/extra.py"] = "new"
    assert "braincore/extra.py" in check_edits(before, after, ["braincore/code.py"])["forbidden_files"]


def test_inventory_ignores_caches_but_tracks_actual_source(tmp_path: Path):
    (tmp_path / "module.py").write_text("first", encoding="utf-8")
    before = inventory(tmp_path)
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__/module.pyc").write_bytes(b"cache")
    assert inventory(tmp_path) == before
    (tmp_path / "module.py").write_text("second", encoding="utf-8")
    assert inventory(tmp_path) != before


def test_legacy_schema_cannot_distinguish_these_strategies_and_tie_is_positional():
    data = policy_input(120)
    context = [data[key] for key in ("observation", "environment", "budget", "agent_catalog")]
    vectors = [encode_state_action(*context, candidate) for candidate in data["candidates"]]
    np.testing.assert_array_equal(vectors[0], vectors[1])

    class TiedScorer:
        def score_features(self, features):
            return np.zeros(len(features), dtype=np.float32)

    allowed = {candidate["action_id"] for candidate in data["candidates"]}
    first = select_candidate(TiedScorer(), *context, data["candidates"], host_allowed_action_ids=allowed)
    reversed_first = select_candidate(TiedScorer(), *context, list(reversed(data["candidates"])),
                                      host_allowed_action_ids=allowed)
    assert first != reversed_first


def test_v2_represents_strategy_without_using_outcomes_or_task_identifiers():
    data = policy_input(120)
    context = [data[key] for key in ("observation", "environment", "budget", "agent_catalog")]
    vectors = [encode_state_action_v2(*context, {**candidate, "strategy_class": strategy})
               for candidate, strategy in zip(data["candidates"], ("minimal_patch", "test_first"))]
    assert not np.array_equal(vectors[0], vectors[1])
    assert np.count_nonzero(vectors[0] != vectors[1]) == 2


def test_operational_failure_has_no_quality_label_and_unknown_usage_stays_unknown():
    schedule = make_schedule(["a"], 1, 1)
    protocol = {"schedule": schedule, "tasks": [{"family": "numeric"}]}
    rows = [
        {"arm": "direct", "task_id": "a", "repetition": 1, "objective_success": None,
         "execution_status": "timeout", "policy": None, "wall_ms": 500, "usage": {"input_tokens": None, "output_tokens": None}},
        {"arm": "fixed_test_first", "task_id": "a", "repetition": 1, "objective_success": True,
         "execution_status": "completed", "wall_ms": 250, "usage": {"input_tokens": 5, "output_tokens": 2}},
    ]
    for row in rows:
        row["run_id"] = next(cell["run_id"] for cell in schedule if cell["arm"] == row["arm"])
    report = summarize(protocol, rows)
    assert not report["matrix_complete"]
    assert report["arms"]["direct"]["operational_failures"] == 1
    assert report["arms"]["direct"]["quality_scorable"] == 0
    assert report["arms"]["direct"]["input_tokens"] is None
    assert report["scorable_strategy_pairs"] == 0
    assert report["training"]["eligible"] is False
    assert report["training"]["performed"] is False


def test_tied_successes_do_not_become_supervised_preferences():
    schedule = [row for row in make_schedule(["a"], 1, 1) if row["arm"] != "loran_v1"]
    protocol = {"schedule": schedule, "tasks": [{"family": "same_root_cause"}]}
    rows = [{"arm": arm, "task_id": "a", "repetition": 1, "objective_success": True,
             "execution_status": "completed", "wall_ms": 100, "usage": {"input_tokens": 5, "output_tokens": 2}}
            for arm in ("direct", "fixed_test_first")]
    for row in rows:
        row["run_id"] = next(cell["run_id"] for cell in schedule if cell["arm"] == row["arm"])
    report = summarize(protocol, rows)
    assert report["matrix_complete"]
    assert report["scorable_strategy_pairs"] == 1
    assert report["discordant_strategy_pairs"] == 0
    assert report["training"]["eligible"] is False


def test_duplicate_records_cannot_make_a_matrix_complete():
    schedule = make_schedule(["a"], 1, 1)
    assert matrix_coverage(schedule, schedule)["complete"]
    duplicated = [schedule[0], schedule[0], schedule[2]]
    report = matrix_coverage(schedule, duplicated)
    assert not report["complete"]
    assert not report["unique"]
    assert report["missing"]


def test_report_metadata_drops_all_unallowlisted_text_and_invalid_usage():
    result = execution_metadata({"status": "completed", "exit_code": 0,
                                 "stdout": "private", "reasoning": "private", "error_body": "private",
                                 "usage": {"input_tokens": True, "output_tokens": 2, "cached_input_tokens": -1}})
    assert set(result) == {"status", "error_class", "usage", "exit_code", "model_requested", "effort_requested",
                           "effective_model_independently_attested"}
    assert result["usage"] == {"input_tokens": None, "output_tokens": 2, "cached_input_tokens": None}


@pytest.mark.parametrize("tasks,repetitions", [([], 2), (["a", "a"], 2), (["a"], 0)])
def test_invalid_schedules_are_rejected(tasks, repetitions):
    with pytest.raises(ValueError):
        make_schedule(tasks, repetitions, 12)
