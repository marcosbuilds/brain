import pytest

from models.loran.evaluation.codex import audit, delivery, review_patch, saved_test_trial


def sample(arm, rep, success, cost):
    return {"task": "task", "rep": rep, "arm": arm, "strategy": arm, "prompt": "same",
            "success": success, "added_test_file": False, "checks": int(success), "total": 1,
            "input_tokens": 20, "cached_input_tokens": None, "wall_ms": 70, "output_tokens": cost}


def test_resource_comparison_only_on_joint_success():
    rows = [sample("router", 1, True, 12), sample("direct", 1, True, 10),
            sample("router", 2, False, 1), sample("direct", 2, True, 100)]
    stats = audit.contrast(rows, "router", "direct")
    assert stats["both_pass"] == 1 and stats["control_only"] == 1
    assert stats["same_prompt"] == 2
    assert stats["resources_on_joint_success"]["output_tokens"]["relative_change"] == pytest.approx(0.2)
    assert audit.summarize(rows)["router"]["cached_input_tokens"] is None
    with pytest.raises(ValueError):
        audit.contrast(rows[:-1], "router", "direct")
    with pytest.raises(ValueError):
        audit.contrast(rows + rows[:1], "router", "direct")


def test_missing_usage_never_counted_as_savings():
    rows = [sample("router", 1, True, None), sample("direct", 1, True, 10)]
    assert audit.contrast(rows, "router", "direct")["resources_on_joint_success"]["output_tokens"] is None
    assert audit.summarize(rows)["router"]["output_tokens"] is None


def test_delivery_requires_a_loaded_red_then_green_suite():
    green = dict(loaded=True, total=2, ids_sha256="tests", ok=True, failed=0, errors=0, skipped=0)
    red = dict(green, ok=False, failed=1)
    assert delivery.detected(red, green)
    assert not delivery.detected(green, green)
    assert not delivery.detected(red, red)
    assert not delivery.detected(dict(red, loaded=False), green)
    assert not delivery.detected(red, dict(green, skipped=1))
    assert not delivery.detected(red, dict(green, ids_sha256="different"))


def test_replay_uses_only_existing_control_outcomes():
    rows = [{"task": "a", "rep": rep, "arm": arm, "full_delivery": arm == "loran_v2"}
            for arm in ("loran_v2", "minimal_patch", "defensive_validation") for rep in (1, 2)]
    decisions = {"a": {"strategy": "defensive_validation"}}
    stats = delivery.replay(rows, decisions)
    assert stats["full_delivery"] == stats["calls_added"] == 0
    assert stats["observations"] == 2
    with pytest.raises(ValueError):
        delivery.replay(rows[:-1], decisions)


def test_secondary_artifact_needs_both_verified_classes(tmp_path):
    cases = [{"id": name, "family": name, "split": split,
              "state": {"source_ref_count": 6, "evidence_count": 4}}
             for name, split in (("a", "train"), ("b", "validation"), ("c", "test"))]
    spec = {"tasks": cases, "timeout": 480}
    rows = [{"task": name, "arm": s, "full_delivery": True}
            for name in ("a", "b") for s in delivery.policy.STRATEGIES]
    assert not delivery.fit_secondary(tmp_path, spec, rows)["trained"]
    rows[0]["full_delivery"] = False
    fit = delivery.fit_secondary(tmp_path, spec, rows)
    assert fit["trained"] and fit["replay_only"] and not fit["promotion_eligible"]
    assert set(fit["decisions"]) == {"c"}
    assert fit["fit"]["trained_weights_sha256"] != fit["fit"]["initial_weights_sha256"]


def test_corrective_trial_requires_saved_test_from_both():
    task = {"prompt": "repair", "allowed_files": ["braincore/solver.py"]}
    direct = saved_test_trial.instruction(task, "direct")
    focused = saved_test_trial.instruction(task, "focused")
    assert direct.endswith(saved_test_trial.SAVE) and focused == direct + saved_test_trial.FOCUS
    with pytest.raises(ValueError):
        saved_test_trial.instruction(task, "loran_v2")


def test_review_diff_marks_new_files_and_missing_trailing_newline():
    patch = review_patch.diff("tests/test_example.py", None, b"pass")
    assert b"--- /dev/null" in patch and b"+++ b/tests/test_example.py" in patch
    assert patch.endswith(b"+pass\n\\ No newline at end of file\n")
    change = review_patch.diff("braincore/example.py", b"first\n", b"second\n")
    assert b"--- a/braincore/example.py" in change
    assert change.endswith(b"-first\n+second\n")
