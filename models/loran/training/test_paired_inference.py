from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.loran.training.paired_inference import compare_conditions, compare_report_file


def _report(rows: list[dict]) -> dict:
    return {
        "schema": "brain-practical-work-evaluation-v2",
        "conditions": ["candidate", "baseline"],
        "runs": rows,
    }


def _row(condition: str, family: str, task_id: str, repetition: int, success: bool, wall_ms: int) -> dict:
    return {
        "condition_id": condition,
        "task_family": family,
        "task_id": task_id,
        "repetition": repetition,
        "objective_success": success,
        "wall_ms": wall_ms,
    }


def _known_report() -> dict:
    rows = []
    values = [
        ("f1", "t1", 1, True, False),
        ("f1", "t1", 2, False, False),
        ("f2", "t2", 1, True, True),
        ("f2", "t2", 2, True, False),
    ]
    for family, task_id, repetition, candidate_success, baseline_success in values:
        rows.append(_row("candidate", family, task_id, repetition, candidate_success, 100))
        rows.append(_row("baseline", family, task_id, repetition, baseline_success, 200))
    return _report(rows)


def test_known_paired_difference_and_throughput_ratio() -> None:
    result = compare_conditions(_known_report(), "candidate", "baseline", bootstrap_replicates=500, seed=17)
    estimates = result["estimates"]
    assert estimates["verified_success_rate_difference"]["estimate"] == pytest.approx(0.5)
    # Candidate: 3 successes / 400 ms; baseline: 1 / 800 ms => ratio 6.
    assert estimates["verified_throughput_tasks_per_hour"]["candidate"] == pytest.approx(27_000)
    assert estimates["verified_throughput_tasks_per_hour"]["baseline"] == pytest.approx(4_500)
    assert estimates["verified_throughput_ratio"]["estimate"] == pytest.approx(6.0)
    assert result["pairing"]["paired_blocks"] == 4
    assert result["pairing"]["family_clusters"] == 2
    assert result["estimates"]["verified_success_rate_difference"]["ci95"] is not None
    assert result["estimates"]["verified_throughput_ratio"]["ci95"] is None
    assert any("only 2 family clusters" in warning for warning in result["warnings"])
    assert result["method"]["seed"] == 17
    assert result["method"]["name"] == "paired_family_cluster_percentile_bootstrap"


def test_v3_throughput_includes_recorded_schedule_pacing() -> None:
    report = {
        "schema": "brain-practical-work-evaluation-v3",
        "conditions": ["candidate", "baseline"],
        "runs": [
            {**_row("candidate", "f1", "t1", 1, True, 100), "schedule_pause_ms": 100},
            {**_row("baseline", "f1", "t1", 1, True, 200), "schedule_pause_ms": 200},
            {**_row("candidate", "f1", "t2", 1, True, 100), "schedule_pause_ms": 100},
            {**_row("baseline", "f1", "t2", 1, True, 200), "schedule_pause_ms": 200},
        ],
    }
    result = compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100, seed=9)
    estimates = result["estimates"]
    assert estimates["verified_throughput_tasks_per_hour"]["candidate"] == pytest.approx(18_000)
    assert estimates["verified_throughput_tasks_per_hour"]["baseline"] == pytest.approx(12_000)
    assert estimates["verified_throughput_ratio"]["estimate"] == pytest.approx(1.5)
    assert not any("legacy v2" in warning for warning in result["warnings"])

    del report["runs"][0]["schedule_pause_ms"]
    with pytest.raises(ValueError, match="schedule_pause_ms is required for report v3"):
        compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100, seed=9)


def test_provider_failure_counts_as_operational_failure_but_not_quality_score() -> None:
    report = {
        "schema": "brain-practical-work-evaluation-v3",
        "conditions": ["candidate", "baseline"],
        "runs": [
            {
                **_row("candidate", "f1", "t1", 1, True, 100),
                "status": "completed", "schedule_pause_ms": 10,
            },
            {
                **_row("baseline", "f1", "t1", 1, False, 200),
                "objective_success": None, "status": "provider_failed", "schedule_pause_ms": 0,
            },
        ],
    }
    result = compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100, seed=11)
    estimates = result["estimates"]
    assert estimates["end_to_end_failure_rate"] == {"candidate": 0.0, "baseline": 1.0}
    assert estimates["end_to_end_failure_ratio"]["estimate"] == 0.0
    assert estimates["conditional_quality_success_rate_difference"]["evaluable_paired_runs"] == 0
    assert estimates["conditional_quality_success_rate_difference"]["estimate"] is None
    assert estimates["conditional_quality_failure_ratio"]["estimate"] is None
    assert result["matrix_execution"]["complete"] is False
    assert any("provider-failed runs count as end-to-end failures" in warning for warning in result["warnings"])
    assert any("matrix not confirmatory-complete" in warning for warning in result["warnings"])


def test_complete_v3_matrix_is_marked_complete_but_interrupted_matrix_is_not() -> None:
    report = {
        "schema": "brain-practical-work-evaluation-v3",
        "conditions": ["candidate", "baseline"],
        "randomized_blocks": [{"task_id": "t1", "repetition": 1, "condition_order": ["baseline", "candidate"]}],
        "run_count": 2,
        "stop_reason": None,
        "runs": [
            {**_row("candidate", "f1", "t1", 1, True, 100), "status": "completed", "schedule_pause_ms": 10},
            {**_row("baseline", "f1", "t1", 1, False, 200), "status": "completed", "schedule_pause_ms": 0},
        ],
    }
    result = compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100, seed=12)
    assert result["matrix_execution"]["complete"] is True
    assert result["pairing"]["conditional_quality_family_clusters"] == 1
    assert result["estimates"]["conditional_quality_failure_ratio"]["estimate"] == 0.0
    assert any("remain in conditional quality" in warning for warning in result["warnings"])

    report["stop_reason"] = "provider_failure"
    stopped = compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100, seed=12)
    assert stopped["matrix_execution"]["complete"] is False


def test_zero_reference_success_marks_throughput_ratio_undefined() -> None:
    rows = [
        _row("candidate", "f1", "t1", 1, True, 100),
        _row("baseline", "f1", "t1", 1, False, 200),
        _row("candidate", "f2", "t2", 1, False, 100),
        _row("baseline", "f2", "t2", 1, False, 200),
    ]
    result = compare_conditions(_report(rows), "candidate", "baseline", bootstrap_replicates=100, seed=8)
    ratio = result["estimates"]["verified_throughput_ratio"]
    assert ratio["estimate"] is None
    assert ratio["ci95"] is None
    assert "zero verified successes" in ratio["undefined_reason"]
    assert ratio["undefined_bootstrap_replicates"] > 0


def test_bootstrap_is_reproducible_and_reports_interval_method() -> None:
    first = compare_conditions(_known_report(), "candidate", "baseline", bootstrap_replicates=300, seed=91)
    second = compare_conditions(_known_report(), "candidate", "baseline", bootstrap_replicates=300, seed=91)
    assert first == second
    assert first["method"]["confidence_level"] == 0.95
    assert first["method"]["bootstrap_replicates"] == 300
    assert "with replacement" in first["method"]["description"]


def test_requires_exact_paired_blocks_and_positive_wall_time() -> None:
    report = _known_report()
    report["runs"].pop()
    with pytest.raises(ValueError, match="same paired"):
        compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100)

    report = _known_report()
    report["runs"][0]["wall_ms"] = 0
    with pytest.raises(ValueError, match="wall_ms must be positive"):
        compare_conditions(report, "candidate", "baseline", bootstrap_replicates=100)


def test_reads_report_json_file(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(_known_report()), encoding="utf-8")
    result = compare_report_file(path, "candidate", "baseline", bootstrap_replicates=100, seed=3)
    assert result["pairing"]["paired_blocks"] == 4
