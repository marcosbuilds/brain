"""Paired family-cluster bootstrap comparisons for practical-work reports.

The report is observational benchmark data. This module computes descriptive
paired estimates and percentile cluster-bootstrap intervals; it does not turn
a small or biased task set into general evidence.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np


SCHEMA = "brain-practical-work-paired-inference-v2"
REPORT_SCHEMA = "brain-practical-work-evaluation-v3"
LEGACY_REPORT_SCHEMA = "brain-practical-work-evaluation-v2"
FEW_FAMILY_WARNING_BELOW = 10
METHOD = (
    "Paired percentile bootstrap: sample task_family clusters with replacement; "
    "retain all matched task_id/repetition blocks within each sampled family; "
    "recompute end-to-end and conditional verified-quality failure ratios, paired quality among jointly "
    "scorable runs, and verified-throughput ratio using task wall time plus pacing."
)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if result < 0 or (positive and result <= 0):
        expectation = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {expectation}")
    return result


def _paired_rows(
    report: dict[str, Any], condition_a: str, condition_b: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[str, str, int]]]:
    if not isinstance(report, dict) or report.get("schema") not in (REPORT_SCHEMA, LEGACY_REPORT_SCHEMA):
        raise ValueError(f"report schema must be {REPORT_SCHEMA!r} or legacy {LEGACY_REPORT_SCHEMA!r}")
    schema = report["schema"]
    conditions = report.get("conditions")
    if not isinstance(conditions, list) or condition_a not in conditions or condition_b not in conditions:
        raise ValueError("both conditions must be listed in report.conditions")
    if condition_a == condition_b:
        raise ValueError("condition_a and condition_b must be different")
    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError("report.runs must be an array")
    mean_schedule_interval_ms = 0.0
    if schema == REPORT_SCHEMA:
        observed_schedule_ms = 0.0
        for index, row in enumerate(runs):
            if not isinstance(row, dict):
                raise ValueError(f"runs[{index}] must be an object")
            if "schedule_pause_ms" not in row:
                raise ValueError(f"runs[{index}].schedule_pause_ms is required for report v3")
            observed_schedule_ms += _number(
                row["schedule_pause_ms"], f"runs[{index}].schedule_pause_ms",
            )
        interval_count = max(len(runs) - 1, 0)
        mean_schedule_interval_ms = observed_schedule_ms / interval_count if interval_count else 0.0

    selected: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {
        condition_a: {}, condition_b: {},
    }
    key_family: dict[tuple[str, str, int], str] = {}
    for index, row in enumerate(runs):
        if not isinstance(row, dict):
            raise ValueError(f"runs[{index}] must be an object")
        condition = row.get("condition_id")
        if condition not in selected:
            continue
        task_id, family, repetition = row.get("task_id"), row.get("task_family"), row.get("repetition")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"runs[{index}].task_id must be a non-empty string")
        if not isinstance(family, str) or not family:
            raise ValueError(f"runs[{index}].task_family must be a non-empty string")
        if type(repetition) is not int or repetition < 1:
            raise ValueError(f"runs[{index}].repetition must be a positive integer")
        key = (family, task_id, repetition)
        previous_family = key_family.setdefault(key, family)
        if previous_family != family:
            raise ValueError("paired task/repetition has inconsistent task_family")
        if key in selected[condition]:
            raise ValueError(f"duplicate run for {condition!r} and paired block {key!r}")
        success = row.get("objective_success")
        status = row.get("status")
        if status == "provider_failed":
            if success is True:
                raise ValueError(f"runs[{index}] cannot be a provider failure and a verified success")
            operational_success = False
            quality_success = None
        elif type(success) is bool:
            operational_success = success
            quality_success = success
        else:
            raise ValueError(f"runs[{index}].objective_success must be boolean unless status is provider_failed")
        wall_ms = _number(row.get("wall_ms"), f"runs[{index}].wall_ms", positive=True)
        selected[condition][key] = {
            "success": operational_success,
            "quality_success": quality_success,
            "provider_failure": status == "provider_failed",
            "wall_ms": wall_ms,
            "mean_schedule_interval_ms": mean_schedule_interval_ms if schema == REPORT_SCHEMA else 0.0,
            "family": family,
            "task_id": task_id,
            "repetition": repetition,
        }

    keys_a, keys_b = set(selected[condition_a]), set(selected[condition_b])
    if not keys_a or not keys_b:
        raise ValueError("both conditions need at least one run")
    if keys_a != keys_b:
        missing_a = sorted(keys_b - keys_a)
        missing_b = sorted(keys_a - keys_b)
        raise ValueError(
            "conditions must contain the same paired task_id/family/repetition blocks "
            f"(missing from {condition_a}: {missing_a}; missing from {condition_b}: {missing_b})"
        )
    families = sorted({key[0] for key in keys_a})
    grouped = {
        condition_a: {family: [] for family in families},
        condition_b: {family: [] for family in families},
    }
    for key in sorted(keys_a):
        family = key[0]
        for condition in (condition_a, condition_b):
            grouped[condition][family].append(selected[condition][key])
    return grouped, sorted(keys_a)


def _success_difference(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> float:
    return (
        sum(row["success"] for row in a_rows) / len(a_rows)
        - sum(row["success"] for row in b_rows) / len(b_rows)
    )


def _throughput_ratio(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> float | None:
    successes_a = sum(row["success"] for row in a_rows)
    successes_b = sum(row["success"] for row in b_rows)
    pacing_a = a_rows[0]["mean_schedule_interval_ms"] if a_rows else 0.0
    pacing_b = b_rows[0]["mean_schedule_interval_ms"] if b_rows else 0.0
    elapsed_a = sum(row["wall_ms"] for row in a_rows) + max(len(a_rows) - 1, 0) * pacing_a
    elapsed_b = sum(row["wall_ms"] for row in b_rows) + max(len(b_rows) - 1, 0) * pacing_b
    throughput_a = successes_a / elapsed_a
    throughput_b = successes_b / elapsed_b
    if throughput_b <= 0:
        return None
    return throughput_a / throughput_b


def _failure_ratio(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> float | None:
    failures_a = sum(not row["success"] for row in a_rows) / len(a_rows)
    failures_b = sum(not row["success"] for row in b_rows) / len(b_rows)
    if failures_b == 0:
        return None
    return failures_a / failures_b


def _conditional_quality_failure_ratio(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> float | None:
    quality_a = [row["quality_success"] for row in a_rows if type(row["quality_success"]) is bool]
    quality_b = [row["quality_success"] for row in b_rows if type(row["quality_success"]) is bool]
    if not quality_a or len(quality_a) != len(quality_b):
        return None
    failures_a = sum(not value for value in quality_a) / len(quality_a)
    failures_b = sum(not value for value in quality_b) / len(quality_b)
    return None if failures_b == 0 else failures_a / failures_b


def _matrix_execution_status(report: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check whether report v3 completed every randomized matrix cell."""
    if report.get("schema") != REPORT_SCHEMA:
        return False, ["legacy report does not carry full-matrix completion metadata"]
    reasons: list[str] = []
    if "stop_reason" not in report or report.get("stop_reason") is not None:
        reasons.append("runner recorded a stop reason or omitted stop_reason")
    conditions = report.get("conditions")
    blocks = report.get("randomized_blocks")
    runs = report.get("runs")
    if (
        not isinstance(conditions, list) or not conditions
        or any(not isinstance(condition, str) for condition in conditions)
        or not isinstance(blocks, list) or not blocks or not isinstance(runs, list)
    ):
        return False, reasons + ["report is missing randomized matrix metadata"]
    expected: set[tuple[str, int, str]] = set()
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            reasons.append(f"randomized block {index} is not an object")
            continue
        task_id, repetition, order = block.get("task_id"), block.get("repetition"), block.get("condition_order")
        if not isinstance(task_id, str) or type(repetition) is not int or repetition < 1:
            reasons.append(f"randomized block {index} has an invalid task or repetition")
            continue
        if (
            not isinstance(order, list)
            or any(not isinstance(condition, str) for condition in order)
            or len(order) != len(conditions)
            or set(order) != set(conditions)
        ):
            reasons.append(f"randomized block {index} does not schedule every report condition once")
            continue
        expected.update((task_id, repetition, condition) for condition in order)
    actual: set[tuple[str, int, str]] = set()
    for index, row in enumerate(runs):
        if not isinstance(row, dict):
            reasons.append(f"run {index} is not an object")
            continue
        task_id, repetition, condition = row.get("task_id"), row.get("repetition"), row.get("condition_id")
        if not isinstance(task_id, str) or type(repetition) is not int or not isinstance(condition, str):
            reasons.append(f"run {index} has an invalid task, repetition or condition")
            continue
        key = (task_id, repetition, condition)
        if key in actual:
            reasons.append(f"duplicate completed run cell {key!r}")
        actual.add(key)
    if expected != actual:
        reasons.append(f"observed matrix cells {len(actual)} do not match planned cells {len(expected)}")
    if report.get("run_count") != len(runs):
        reasons.append("run_count does not match the stored run records")
    return not reasons, reasons


def _bootstrap_ci(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    families: list[str],
    metric: Callable[[list[dict[str, Any]], list[dict[str, Any]]], float | None],
    *,
    condition_a: str,
    condition_b: str,
    replicates: int,
    seed: int,
) -> tuple[list[float] | None, int]:
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    undefined = 0
    family_indices = np.arange(len(families))
    for _ in range(replicates):
        chosen = rng.choice(family_indices, size=len(families), replace=True)
        rows_a: list[dict[str, Any]] = []
        rows_b: list[dict[str, Any]] = []
        for family_index in chosen:
            family = families[int(family_index)]
            rows_a.extend(grouped[condition_a][family])
            rows_b.extend(grouped[condition_b][family])
        value = metric(rows_a, rows_b)
        if value is None or not math.isfinite(value):
            undefined += 1
        else:
            samples.append(value)
    # Undefined bootstrap draws are not silently discarded: doing so can bias
    # the interval, especially for ratios whose reference success rate is zero.
    if undefined or len(samples) != replicates:
        return None, undefined
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))], 0


def compare_conditions(
    report: dict[str, Any],
    condition_a: str,
    condition_b: str,
    *,
    bootstrap_replicates: int = 10_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compare two report conditions on identical task/repetition blocks.

    Success difference is ``condition_a - condition_b`` in proportions.
    Throughput ratio is ``condition_a / condition_b`` where throughput is
    verified successful tasks per summed wall-clock hour.
    """
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be an integer >= 100")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    grouped, paired_keys = _paired_rows(report, condition_a, condition_b)
    families = sorted(grouped[condition_a])
    a_rows = [row for family in families for row in grouped[condition_a][family]]
    b_rows = [row for family in families for row in grouped[condition_b][family]]

    difference = _success_difference(a_rows, b_rows)
    difference_ci, difference_undefined = _bootstrap_ci(
        grouped, families, _success_difference,
        condition_a=condition_a, condition_b=condition_b,
        replicates=bootstrap_replicates, seed=seed,
    )
    failure_ratio = _failure_ratio(a_rows, b_rows)
    failure_ratio_ci, failure_ratio_undefined = _bootstrap_ci(
        grouped, families, _failure_ratio,
        condition_a=condition_a, condition_b=condition_b,
        replicates=bootstrap_replicates, seed=seed + 2,
    )
    mean_pacing_a = a_rows[0]["mean_schedule_interval_ms"] if a_rows else 0.0
    mean_pacing_b = b_rows[0]["mean_schedule_interval_ms"] if b_rows else 0.0
    elapsed_a = sum(row["wall_ms"] for row in a_rows) + max(len(a_rows) - 1, 0) * mean_pacing_a
    elapsed_b = sum(row["wall_ms"] for row in b_rows) + max(len(b_rows) - 1, 0) * mean_pacing_b
    throughput_a = sum(row["success"] for row in a_rows) / (elapsed_a / 3_600_000)
    throughput_b = sum(row["success"] for row in b_rows) / (elapsed_b / 3_600_000)
    ratio = _throughput_ratio(a_rows, b_rows)
    ratio_ci, ratio_undefined = _bootstrap_ci(
        grouped, families, _throughput_ratio,
        condition_a=condition_a, condition_b=condition_b,
        replicates=bootstrap_replicates, seed=seed + 1,
    )

    quality_grouped = {
        condition_a: {family: [] for family in families},
        condition_b: {family: [] for family in families},
    }
    quality_pair_count = 0
    for family in families:
        rows_a_family = grouped[condition_a][family]
        rows_b_family = grouped[condition_b][family]
        for row_a, row_b in zip(rows_a_family, rows_b_family):
            if type(row_a["quality_success"]) is bool and type(row_b["quality_success"]) is bool:
                quality_grouped[condition_a][family].append(row_a)
                quality_grouped[condition_b][family].append(row_b)
                quality_pair_count += 1
    quality_families = [family for family in families if quality_grouped[condition_a][family]]
    quality_a = [row for family in quality_families for row in quality_grouped[condition_a][family]]
    quality_b = [row for family in quality_families for row in quality_grouped[condition_b][family]]
    quality_difference = _success_difference(quality_a, quality_b) if quality_pair_count else None
    quality_ci, quality_undefined = (
        _bootstrap_ci(
            quality_grouped, quality_families, _success_difference,
            condition_a=condition_a, condition_b=condition_b,
            replicates=bootstrap_replicates, seed=seed + 3,
        )
        if quality_pair_count else (None, 0)
    )
    conditional_quality_failure_ratio = _conditional_quality_failure_ratio(quality_a, quality_b)
    conditional_quality_failure_ratio_ci, conditional_quality_failure_ratio_undefined = (
        _bootstrap_ci(
            quality_grouped, quality_families, _conditional_quality_failure_ratio,
            condition_a=condition_a, condition_b=condition_b,
            replicates=bootstrap_replicates, seed=seed + 4,
        )
        if quality_pair_count else (None, 0)
    )

    matrix_complete, matrix_completion_reasons = _matrix_execution_status(report)

    warnings: list[str] = []
    if report.get("schema") == LEGACY_REPORT_SCHEMA:
        warnings.append(
            "legacy v2 report has no recorded schedule_pause_ms; throughput excludes inter-session pacing and is not end-to-end"
        )
    if len(families) < FEW_FAMILY_WARNING_BELOW:
        warnings.append(
            f"only {len(families)} family clusters; bootstrap interval is unstable and should not be treated as confirmatory"
        )
    if quality_pair_count and len(quality_families) < FEW_FAMILY_WARNING_BELOW:
        warnings.append(
            f"only {len(quality_families)} family clusters remain in conditional quality; its bootstrap interval is unstable"
        )
    if ratio is None:
        warnings.append(f"throughput ratio undefined: {condition_b} has zero verified successes")
    elif ratio_undefined:
        warnings.append(
            f"throughput-ratio bootstrap CI undefined: {ratio_undefined}/{bootstrap_replicates} resamples had zero verified successes in {condition_b}"
        )
    if difference_undefined:
        warnings.append(f"success-difference bootstrap had {difference_undefined} undefined resamples")
    if failure_ratio is None:
        warnings.append(f"failure ratio undefined: {condition_b} has zero end-to-end failures")
    elif failure_ratio_undefined:
        warnings.append(
            f"failure-ratio bootstrap CI undefined: {failure_ratio_undefined}/{bootstrap_replicates} resamples had zero end-to-end failures in {condition_b}"
        )
    provider_failures = sum(row["provider_failure"] for row in a_rows + b_rows)
    if provider_failures:
        warnings.append(
            f"{provider_failures} provider-failed runs count as end-to-end failures and are excluded from conditional quality pairs"
        )
    if quality_undefined:
        warnings.append(f"conditional-quality bootstrap had {quality_undefined} undefined resamples")
    if conditional_quality_failure_ratio is None:
        warnings.append(f"conditional quality-failure ratio undefined: {condition_b} has zero evaluable quality failures or no paired evaluable runs")
    elif conditional_quality_failure_ratio_undefined:
        warnings.append(
            f"conditional quality-failure ratio CI undefined: {conditional_quality_failure_ratio_undefined}/{bootstrap_replicates} resamples had zero quality failures in {condition_b}"
        )
    if not matrix_complete:
        warnings.extend(f"matrix not confirmatory-complete: {reason}" for reason in matrix_completion_reasons)

    return {
        "schema": SCHEMA,
        "conditions": {"numerator": condition_a, "reference": condition_b},
        "pairing": {
            "block_key": ["task_family", "task_id", "repetition"],
            "cluster_key": "task_family",
            "paired_blocks": len(paired_keys),
            "family_clusters": len(families),
            "conditional_quality_family_clusters": len(quality_families),
        },
        "method": {
            "name": "paired_family_cluster_percentile_bootstrap",
            "description": METHOD,
            "confidence_level": 0.95,
            "interval": "two-sided percentile quantiles 0.025 and 0.975",
            "bootstrap_replicates": bootstrap_replicates,
            "seed": seed,
            "throughput_ratio_seed": seed + 1,
            "failure_ratio_seed": seed + 2,
            "conditional_quality_seed": seed + 3,
            "conditional_quality_failure_ratio_seed": seed + 4,
            "mean_measured_inter_session_pacing_ms": round(mean_pacing_a, 2),
            "pacing_allocation": "use the matrix mean interval for each condition's own n-1 standalone gaps; do not attribute randomized gaps to the preceding condition",
            "few_family_warning_below": FEW_FAMILY_WARNING_BELOW,
        },
        "estimates": {
            "verified_success_rate_difference": {
                "estimate": difference,
                "ci95": difference_ci,
                "units": "end-to-end proportion; provider failures count as unsuccessful (numerator minus reference)",
                "undefined_bootstrap_replicates": difference_undefined,
            },
            "end_to_end_failure_rate": {
                condition_a: sum(not row["success"] for row in a_rows) / len(a_rows),
                condition_b: sum(not row["success"] for row in b_rows) / len(b_rows),
            },
            "end_to_end_failure_ratio": {
                "estimate": failure_ratio,
                "ci95": failure_ratio_ci,
                "units": "numerator failure rate divided by reference failure rate",
                "undefined_reason": (
                    f"reference condition {condition_b} has zero end-to-end failures"
                    if failure_ratio is None else
                    "bootstrap CI withheld because at least one resample has zero reference failures"
                    if failure_ratio_undefined else None
                ),
                "undefined_bootstrap_replicates": failure_ratio_undefined,
            },
            "conditional_quality_success_rate_difference": {
                "estimate": quality_difference,
                "ci95": quality_ci,
                "units": "proportion among paired runs with an evaluable result (numerator minus reference)",
                "evaluable_paired_runs": quality_pair_count,
                "undefined_bootstrap_replicates": quality_undefined,
            },
            "conditional_quality_failure_ratio": {
                "estimate": conditional_quality_failure_ratio,
                "ci95": conditional_quality_failure_ratio_ci,
                "units": "numerator verified-quality failure rate divided by reference verified-quality failure rate, among paired evaluable runs",
                "evaluable_paired_runs": quality_pair_count,
                "undefined_reason": (
                    f"reference condition {condition_b} has zero evaluable quality failures"
                    if conditional_quality_failure_ratio is None and quality_pair_count else
                    "no paired evaluable quality runs"
                    if conditional_quality_failure_ratio is None else
                    "bootstrap CI withheld because at least one resample has zero reference quality failures"
                    if conditional_quality_failure_ratio_undefined else None
                ),
                "undefined_bootstrap_replicates": conditional_quality_failure_ratio_undefined,
            },
            "verified_throughput_tasks_per_hour": {
                condition_a: throughput_a,
                condition_b: throughput_b,
            },
            "verified_throughput_ratio": {
                "estimate": ratio,
                "ci95": ratio_ci,
                "units": "numerator divided by reference",
                "undefined_reason": (
                    f"reference condition {condition_b} has zero verified successes"
                    if ratio is None else
                    "bootstrap CI withheld because at least one resample has zero reference throughput"
                    if ratio_undefined else None
                ),
                "undefined_bootstrap_replicates": ratio_undefined,
            },
        },
        "warnings": warnings,
        "matrix_execution": {
            "complete": matrix_complete,
            "confirmatory_eligible_on_execution_completeness_only": matrix_complete,
            "reasons": matrix_completion_reasons,
        },
        "limitations": [
            "Cluster bootstrap resamples task families, not independent rows; with few families its interval is coarse and unstable.",
            "The interval describes this sampled task population and does not correct task selection, benchmark leakage, provider drift, or other confounding.",
            "A zero-success reference makes a throughput ratio undefined; no continuity correction is applied.",
            "The report must contain paired condition runs for every task_id/family/repetition block.",
            "End-to-end throughput requires report v3 with schedule_pause_ms recorded for each run.",
        ],
    }


def compare_report_file(
    report_path: str | Path,
    condition_a: str,
    condition_b: str,
    *,
    bootstrap_replicates: int = 10_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("could not read evaluation report JSON") from error
    return compare_conditions(
        report, condition_a, condition_b,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="runner evaluation JSON")
    parser.add_argument("--condition-a", required=True, help="numerator condition")
    parser.add_argument("--condition-b", required=True, help="reference condition")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    try:
        result = compare_report_file(
            args.report, args.condition_a, args.condition_b,
            bootstrap_replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
