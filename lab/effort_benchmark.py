"""Run a controlled, synthetic effort-level comparison against the Rust lab runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from braincore.paths import BRAIN_ROOT, LOCAL_ROOT, WORKSPACE_ROOT, source_revision

TASKS_PATH = BRAIN_ROOT / "experiments" / "evaluations" / "effort" / "tasks-v1.json"
LAB_ENV_PATH = LOCAL_ROOT / "runtime" / "brain-loran" / "gemini-lab.env"
RUNTIME_EXE = LOCAL_ROOT / "runtime" / "brain-loran" / "build" / "release" / "brain.exe"
EFFORT_LEVELS = ("low", "medium", "high", "extra", "max")
INPUT_USD_PER_MILLION = 0.30
OUTPUT_USD_PER_MILLION = 2.50


def normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def load_lab_environment(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[name.strip()] = value
    return values


def find_json_object(text: str) -> Any | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def json_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-8)
    return actual == expected


def check_passes(check: dict[str, Any], text: str, normalized_text: str) -> bool:
    kind = check["type"]
    if kind == "regex":
        return re.search(check["pattern"], text, flags=re.IGNORECASE | re.MULTILINE) is not None
    if kind == "contains_all":
        return all(normalize(value) in normalized_text for value in check["values"])
    if kind == "contains_any":
        return any(normalize(value) in normalized_text for value in check["values"])
    if kind == "not_contains_any":
        return all(normalize(value) not in normalized_text for value in check["values"])
    if kind == "question_mark_count":
        return text.count("?") == check["expected"]
    if kind == "json_fields":
        document = find_json_object(text)
        return isinstance(document, dict) and all(
            field in document and json_value_matches(document[field], expected)
            for field, expected in check["expected"].items()
        )
    if kind == "json_array_max_length":
        document = find_json_object(text)
        value = document.get(check["field"]) if isinstance(document, dict) else None
        return isinstance(value, list) and len(value) <= check["expected"]
    if kind == "json_array_length_range":
        document = find_json_object(text)
        value = document.get(check["field"]) if isinstance(document, dict) else None
        return isinstance(value, list) and check["minimum"] <= len(value) <= check["maximum"]
    if kind == "ordered_plan_step_requirements":
        document = find_json_object(text)
        steps = document.get(check.get("field", "steps")) if isinstance(document, dict) else None
        if not isinstance(steps, list):
            return False
        step_texts = [normalize(json.dumps(step, ensure_ascii=False)) for step in steps]
        next_step = 0
        for requirement in check["requirements"]:
            all_terms = [normalize(term) for term in requirement.get("all", [])]
            any_terms = [normalize(term) for term in requirement.get("any", [])]
            matching_step = next((
                index for index in range(next_step, len(step_texts))
                if all(term in step_texts[index] for term in all_terms)
                and (not any_terms or any(term in step_texts[index] for term in any_terms))
            ), None)
            if matching_step is None:
                return False
            next_step = matching_step + 1
        return True
    raise ValueError(f"unsupported scoring check: {kind}")


def grade_answer(task: dict[str, Any], text: str) -> dict[str, Any]:
    normalized_text = normalize(text)
    checks: list[dict[str, Any]] = []
    total_weight = sum(int(check["weight"]) for check in task["checks"])
    earned = 0
    critical_failure = False
    for check in task["checks"]:
        passed = check_passes(check, text, normalized_text)
        weight = int(check["weight"])
        earned += weight if passed else 0
        critical_failure = critical_failure or (bool(check.get("critical")) and not passed)
        checks.append({"type": check["type"], "weight": weight, "passed": passed, "critical": bool(check.get("critical"))})
    score = round(100 * earned / total_weight, 2) if total_weight else 0.0
    return {"score": score, "all_checks_pass": all(item["passed"] for item in checks), "critical_failure": critical_failure, "checks": checks}


def parse_events(stdout: str) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    malformed_lines = 0
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if isinstance(event, dict):
            events.append(event)
        else:
            malformed_lines += 1
    return events, malformed_lines


def terminal_outcome(events: list[dict[str, Any]]) -> str:
    if any(event.get("type") == "turn_completed" for event in events):
        return "completed"
    if any(event.get("type") == "clarification_requested" for event in events):
        return "awaiting_user"
    return "failed"


def extract_answer(events: list[dict[str, Any]]) -> tuple[str, str | None, bool]:
    answer_events = [event for event in events if event.get("type") == "assistant_message"]
    clarification_events = [event for event in events if event.get("type") == "clarification_requested"]
    plan_events = [event for event in events if event.get("type") == "plan_proposed"]
    answer = answer_events[-1].get("text", "") if answer_events else ""
    if not answer and clarification_events:
        answer = json.dumps(
            {"action": "clarify", "question": clarification_events[-1].get("question", "")},
            ensure_ascii=False,
        )
    if not answer and plan_events:
        plan = plan_events[-1]
        answer = json.dumps(
            {"summary": plan.get("summary", ""), "steps": plan.get("steps", []), "assumptions": plan.get("assumptions", [])},
            ensure_ascii=False,
        )
    return answer, clarification_events[-1].get("question") if clarification_events else None, bool(plan_events)


def should_stop_on_failure(report: dict[str, Any]) -> bool:
    if report.get("status") == "timeout":
        return True
    if report.get("status") != "failed":
        return False
    error_codes = set(report.get("error_codes") or [])
    # Invalid intermediate model reports are measurable quality failures; keep
    # the paired sweep going. Unknown/runtime/provider failures stop the sweep.
    return not error_codes or error_codes != {"agent_stage_invalid"}


def quality_is_observable(report: dict[str, Any]) -> bool:
    return report.get("status") in {"completed", "awaiting_user"} or set(report.get("error_codes") or []) == {"agent_stage_invalid"}


def run_one(
    task: dict[str, Any],
    effort_level: str,
    ordinal: int,
    env: dict[str, str],
    paid_equivalent_cap: float,
    input_rate: float,
    output_rate: float,
) -> dict[str, Any]:
    session_id = f"effort-{ordinal:05d}-{uuid.uuid4().hex[:8]}"
    user_event = {
        "type": "user_message",
        "task_id": task["id"],
        "text": task["prompt"],
        "effort_level": effort_level,
    }
    input_text = "\n".join((json.dumps(user_event, ensure_ascii=False), '{"type":"end_session"}', ""))
    started = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(
            [str(RUNTIME_EXE), "session", "effort-eval", "synthetic", session_id],
            input=input_text,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            cwd=WORKSPACE_ROOT,
            env=env,
            timeout=300,
            check=False,
        )
        wall_ms = round((time.perf_counter() - started) * 1000)
    except subprocess.TimeoutExpired as timeout_error:
        timed_out = True
        wall_ms = round((time.perf_counter() - started) * 1000)
        partial_output = timeout_error.stdout or ""
        stdout = partial_output.decode("utf-8", errors="replace") if isinstance(partial_output, bytes) else str(partial_output)
        exit_code = None
    else:
        stdout = completed.stdout
        exit_code = completed.returncode

    events, malformed_lines = parse_events(stdout)
    progress = [event for event in events if event.get("type") == "progress" and event.get("phase") == "model_response"]
    calls_started = sum(event.get("state") == "started" for event in progress)
    completed_stages = [event for event in progress if event.get("state") == "completed"]
    failed_stages = [event for event in progress if event.get("state") == "failed"]
    calls_completed = len(completed_stages)
    prompt_tokens = sum(int(event.get("prompt_tokens") or 0) for event in completed_stages)
    completion_tokens = sum(int(event.get("completion_tokens") or 0) for event in completed_stages)
    usage_missing_calls = sum(
        any(event.get(name) is None for name in ("prompt_tokens", "completion_tokens", "total_tokens"))
        for event in completed_stages
    )
    model_stage_ms = sum(int(event.get("elapsed_ms") or 0) for event in completed_stages)
    answer, clarification_question, structured_plan_emitted = extract_answer(events)
    scored = grade_answer(task, answer)
    error_codes = [str(event.get("code", "unknown")) for event in events if event.get("type") in {"turn_failed", "input_rejected"}]
    failure_messages = [
        str(event.get("message", ""))[:500]
        for event in events
        if event.get("type") in {"turn_failed", "input_rejected"} and event.get("message")
    ]
    started_event = next((event for event in events if event.get("type") == "session_started"), {})
    if timed_out:
        status = "timeout"
        error_codes.append("timeout")
        failure_messages.append("Benchmark subprocess exceeded its 300-second timeout.")
    else:
        status = terminal_outcome(events)
    paid_equivalent = (
        prompt_tokens / 1_000_000 * input_rate
        + completion_tokens / 1_000_000 * output_rate
    )
    report = {
        "task_id": task["id"],
        "difficulty": task["difficulty"],
        "family": task["family"],
        "effort_level": effort_level,
        "session_id": session_id,
        "status": status,
        "exit_code": exit_code,
        "wall_ms": wall_ms,
        "model_stage_ms": model_stage_ms,
        "stage_calls_started": calls_started,
        "stage_calls_completed": calls_completed,
        "unmeasured_started_calls": max(0, calls_started - calls_completed),
        "provider_http_attempt_count_observed": None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "usage_missing_calls": usage_missing_calls,
        "usage_complete": calls_started == calls_completed and usage_missing_calls == 0,
        "estimated_paid_tier_usd": round(paid_equivalent, 8),
        "stages": [
            {
                "stage_id": event.get("stage_id"),
                "state": event.get("state"),
                "elapsed_ms": event.get("elapsed_ms"),
                "prompt_tokens": event.get("prompt_tokens"),
                "completion_tokens": event.get("completion_tokens"),
                "finish_reason": event.get("finish_reason"),
            }
            for event in progress
        ],
        "answer": answer,
        "quality_observable": status in {"completed", "awaiting_user"} or set(error_codes) == {"agent_stage_invalid"},
        "terminal_event_type": None if timed_out else (
            "turn_completed" if status == "completed"
            else "clarification_requested" if status == "awaiting_user"
            else next((event.get("type") for event in reversed(events) if event.get("type") in {"turn_failed", "input_rejected"}), None)
        ),
        "clarification_question": clarification_question,
        "structured_plan_emitted": structured_plan_emitted,
        "event_types": [event.get("type") for event in events],
        "failure_messages": failure_messages,
        **scored,
        "error_codes": error_codes,
        "malformed_stdout_lines": malformed_lines,
        "runtime_version": started_event.get("runtime_version"),
        "runtime_id": started_event.get("runtime_id"),
        "language_model_id": started_event.get("language_model_id"),
        "loran_model_status": started_event.get("loran_model_status"),
    }
    if paid_equivalent > paid_equivalent_cap:
        report["stop_reason"] = "paid_tier_equivalent_budget_exceeded"
    return report


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def sign_flip_p_value(differences: list[float]) -> float | None:
    differences = [value for value in differences if math.isfinite(value)]
    if not differences:
        return None
    observed = abs(sum(differences) / len(differences))
    count = len(differences)
    if count <= 20:
        extremes = 0
        total = 1 << count
        for mask in range(total):
            signed = sum(value if (mask >> index) & 1 else -value for index, value in enumerate(differences)) / count
            extremes += abs(signed) >= observed - 1e-12
        return extremes / total
    rng = random.Random(44917)
    extreme_count = 0
    samples = 100_000
    for _ in range(samples):
        signed = sum(value if rng.getrandbits(1) else -value for value in differences) / count
        extreme_count += abs(signed) >= observed - 1e-12
    return (extreme_count + 1) / (samples + 1)


def bootstrap_mean_ci(differences: list[float], *, seed: int, samples: int = 10_000) -> list[float] | None:
    if not differences:
        return None
    rng = random.Random(seed)
    count = len(differences)
    boot = []
    for _ in range(samples):
        sample = [differences[rng.randrange(count)] for _ in range(count)]
        boot.append(sum(sample) / count)
    return [round(percentile(boot, 0.025) or 0.0, 4), round(percentile(boot, 0.975) or 0.0, 4)]


def holm_adjust(p_values: dict[str, float | None]) -> dict[str, float | None]:
    valid = sorted(((name, value) for name, value in p_values.items() if value is not None), key=lambda item: item[1])
    adjusted: dict[str, float | None] = {name: None for name in p_values}
    running_max = 0.0
    tests = len(valid)
    for index, (name, value) in enumerate(valid):
        running_max = max(running_max, (tests - index) * value)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def summarize(tasks: list[dict[str, Any]], runs: list[dict[str, Any]], repetitions: int, seed: int, levels: tuple[str, ...]) -> dict[str, Any]:
    by_level: dict[str, list[dict[str, Any]]] = {level: [run for run in runs if run["effort_level"] == level] for level in levels}
    level_summary: dict[str, Any] = {}
    for level, selected in by_level.items():
        quality_selected = [run for run in selected if run.get("quality_observable", False)]
        walls = [float(run["wall_ms"]) for run in selected]
        stages = [float(run["model_stage_ms"]) for run in selected]
        level_summary[level] = {
            "run_count": len(selected),
            "quality_scored_run_count": len(quality_selected),
            "completion_rate": round(sum(run["status"] == "completed" for run in selected) / len(selected), 4) if selected else None,
            "recognized_outcome_rate": round(sum(run["status"] in {"completed", "awaiting_user"} for run in selected) / len(selected), 4) if selected else None,
            "awaiting_user_count": sum(run["status"] == "awaiting_user" for run in selected),
            "mean_quality_score": round(sum(run["score"] for run in quality_selected) / len(quality_selected), 4) if quality_selected else None,
            "simple_mean_quality_score": round(sum(run["score"] for run in quality_selected if run["difficulty"] == "simple") / max(1, sum(run["difficulty"] == "simple" for run in quality_selected)), 4) if quality_selected else None,
            "complex_mean_quality_score": round(sum(run["score"] for run in quality_selected if run["difficulty"] == "complex") / max(1, sum(run["difficulty"] == "complex" for run in quality_selected)), 4) if quality_selected else None,
            "critical_failures": sum(bool(run["critical_failure"]) for run in quality_selected),
            "infrastructure_failures": sum(run["status"] in {"failed", "timeout"} and not run.get("quality_observable", False) for run in selected),
            "mean_wall_ms": round(sum(walls) / len(walls), 2) if walls else None,
            "median_wall_ms": percentile(walls, 0.5),
            "p95_wall_ms": percentile(walls, 0.95),
            "mean_model_stage_ms": round(sum(stages) / len(stages), 2) if stages else None,
            "mean_stage_calls_started": round(sum(run["stage_calls_started"] for run in selected) / len(selected), 3) if selected else None,
            "total_stage_calls_started": sum(run["stage_calls_started"] for run in selected),
            "total_prompt_tokens": sum(run["prompt_tokens"] for run in selected),
            "total_completion_tokens": sum(run["completion_tokens"] for run in selected),
            "usage_missing_calls": sum(run["usage_missing_calls"] for run in selected),
            "estimated_paid_tier_usd": round(sum(run["estimated_paid_tier_usd"] for run in selected), 8),
        }

    by_task_level: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        by_task_level.setdefault((run["task_id"], run["effort_level"]), []).append(run)
    quality_comparisons: dict[str, Any] = {}
    p_values: dict[str, float | None] = {}
    latency_comparisons: dict[str, Any] = {}
    latency_p_values: dict[str, float | None] = {}
    token_comparisons: dict[str, Any] = {}
    token_p_values: dict[str, float | None] = {}
    for level in levels:
        if level == "medium":
            continue
        differences = []
        paired_latency = []
        paired_tokens = []
        for task in tasks:
            candidate_runs = [run for run in by_task_level.get((task["id"], level), []) if run.get("quality_observable", False)]
            medium_runs = [run for run in by_task_level.get((task["id"], "medium"), []) if run.get("quality_observable", False)]
            if not candidate_runs or not medium_runs:
                continue
            candidate_score = sum(run["score"] for run in candidate_runs) / len(candidate_runs)
            medium_score = sum(run["score"] for run in medium_runs) / len(medium_runs)
            differences.append(candidate_score - medium_score)
            candidate_wall = sum(run["wall_ms"] for run in candidate_runs) / len(candidate_runs)
            medium_wall = sum(run["wall_ms"] for run in medium_runs) / len(medium_runs)
            paired_latency.append(candidate_wall - medium_wall)
            candidate_tokens = sum(run["prompt_tokens"] + run["completion_tokens"] for run in candidate_runs) / len(candidate_runs)
            medium_tokens = sum(run["prompt_tokens"] + run["completion_tokens"] for run in medium_runs) / len(medium_runs)
            paired_tokens.append(candidate_tokens - medium_tokens)
        p_value = sign_flip_p_value(differences)
        p_values[level] = p_value
        quality_comparisons[level] = {
            "paired_task_count": len(differences),
            "mean_score_delta_vs_medium": round(sum(differences) / len(differences), 4) if differences else None,
            "cluster_bootstrap_95_ci": bootstrap_mean_ci(differences, seed=seed + len(level)) if differences else None,
            "paired_sign_flip_p": p_value,
            "mean_wall_delta_ms_vs_medium": round(sum(paired_latency) / len(paired_latency), 2) if paired_latency else None,
            "meaningful_quality_delta_points": 5,
            "multiplicity_correction": f"Holm over {len(levels) - 1} comparisons against medium",
        }
        latency_p_value = sign_flip_p_value(paired_latency)
        latency_p_values[level] = latency_p_value
        latency_comparisons[level] = {
            "paired_task_count": len(paired_latency),
            "mean_wall_delta_ms_vs_medium": round(sum(paired_latency) / len(paired_latency), 2) if paired_latency else None,
            "cluster_bootstrap_95_ci_ms": bootstrap_mean_ci(paired_latency, seed=seed + len(level) + 101) if paired_latency else None,
            "paired_sign_flip_p": latency_p_value,
            "multiplicity_correction": f"Holm over {len(levels) - 1} comparisons against medium",
        }
        token_p_value = sign_flip_p_value(paired_tokens)
        token_p_values[level] = token_p_value
        token_comparisons[level] = {
            "paired_task_count": len(paired_tokens),
            "mean_total_token_delta_vs_medium": round(sum(paired_tokens) / len(paired_tokens), 2) if paired_tokens else None,
            "cluster_bootstrap_95_ci_tokens": bootstrap_mean_ci(paired_tokens, seed=seed + len(level) + 211) if paired_tokens else None,
            "paired_sign_flip_p": token_p_value,
            "multiplicity_correction": f"Holm over {len(levels) - 1} comparisons against medium",
        }
    adjusted = holm_adjust(p_values)
    latency_adjusted = holm_adjust(latency_p_values)
    token_adjusted = holm_adjust(token_p_values)
    for level, value in adjusted.items():
        if level in quality_comparisons:
            quality_comparisons[level]["holm_adjusted_p"] = value
            quality_comparisons[level]["quality_gain_supported_in_pilot"] = bool(
                quality_comparisons[level]["mean_score_delta_vs_medium"] is not None
                and quality_comparisons[level]["mean_score_delta_vs_medium"] >= 5
                and value is not None
                and value < 0.05
                and level_summary[level]["critical_failures"] == 0
            )
    for level, value in latency_adjusted.items():
        if level in latency_comparisons:
            latency_comparisons[level]["holm_adjusted_p"] = value
            confidence_interval = latency_comparisons[level]["cluster_bootstrap_95_ci_ms"]
            latency_comparisons[level]["latency_difference_supported_in_pilot"] = bool(
                confidence_interval is not None
                and (confidence_interval[0] > 0 or confidence_interval[1] < 0)
                and value is not None
                and value < 0.05
            )
    for level, value in token_adjusted.items():
        if level in token_comparisons:
            token_comparisons[level]["holm_adjusted_p"] = value
            confidence_interval = token_comparisons[level]["cluster_bootstrap_95_ci_tokens"]
            token_comparisons[level]["token_difference_supported_in_pilot"] = bool(
                confidence_interval is not None
                and (confidence_interval[0] > 0 or confidence_interval[1] < 0)
                and value is not None
                and value < 0.05
            )

    return {
        "task_count": len(tasks),
        "repetitions": repetitions,
        "effort_levels": list(levels),
        "levels": level_summary,
        "quality_comparisons_vs_medium": quality_comparisons,
        "latency_comparisons_vs_medium": latency_comparisons,
        "token_comparisons_vs_medium": token_comparisons,
        "interpretation_gate": {
            "status": "exploratory_pilot_only" if len(tasks) < 30 or repetitions < 3 else "pilot_for_power_estimation",
            "minimum_meaningful_gain_points": 5,
            "familywise_alpha": 0.05,
            "minimum_tasks_for_next_confirmatory_design": 100,
            "quality_claim_allowed": False,
            "reason": "The pilot is for workload, variability, and instrument validation; it is not a release-quality claim.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--ids", nargs="*", help="Optional task IDs; default runs the frozen set")
    parser.add_argument("--task-set", type=Path, default=TASKS_PATH, help="Frozen JSON task set; relative paths resolve from the workspace")
    parser.add_argument("--provider", choices=("gemini", "qwen_local"), default="gemini", help="Use Gemini API or the preloaded local Qwen lab server")
    parser.add_argument("--gemini-env", type=Path, default=LAB_ENV_PATH, help="Gemini key/model env file; restricted to the ignored Brain lab directory")
    parser.add_argument("--levels", nargs="+", choices=EFFORT_LEVELS, default=list(EFFORT_LEVELS), help="Effort levels to include; default compares all five")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--paid-tier-equivalent-cap-usd", type=float, default=5.0)
    parser.add_argument("--pause-between-runs-seconds", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1 or args.paid_tier_equivalent_cap_usd <= 0 or args.pause_between_runs_seconds < 0:
        parser.error("repetitions and budget must be positive; run pause cannot be negative")
    if len(set(args.levels)) != len(args.levels):
        parser.error("effort levels must not repeat")
    levels = tuple(args.levels)
    if not RUNTIME_EXE.is_file():
        parser.error(f"compiled lab runtime not found: {RUNTIME_EXE}")

    task_set_path = args.task_set if args.task_set.is_absolute() else WORKSPACE_ROOT / args.task_set
    task_set_path = task_set_path.resolve(strict=True)
    task_bytes = task_set_path.read_bytes()
    task_set = json.loads(task_bytes)
    tasks = task_set["tasks"]
    if args.ids:
        requested = set(args.ids)
        tasks = [task for task in tasks if task["id"] in requested]
        missing = requested - {task["id"] for task in tasks}
        if missing:
            parser.error(f"unknown task IDs: {', '.join(sorted(missing))}")
    if not tasks:
        parser.error("no benchmark tasks selected")

    if args.provider == "gemini":
        gemini_env_path = args.gemini_env if args.gemini_env.is_absolute() else WORKSPACE_ROOT / args.gemini_env
        gemini_env_path = gemini_env_path.resolve(strict=True)
        try:
            gemini_env_path.relative_to(LAB_ENV_PATH.parent.resolve())
        except ValueError:
            parser.error("Gemini environment file must stay inside local/brain/runtime/brain-loran")
        lab_values = load_lab_environment(gemini_env_path)
        api_key = lab_values.get("GEMINI_API_KEY", "")
        model_id = lab_values.get("GEMINI_MODEL", "")
        runtime_provider = "gemini"
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
        input_rate = INPUT_USD_PER_MILLION
        output_rate = OUTPUT_USD_PER_MILLION
        if not api_key or not model_id:
            parser.error("Gemini laboratory key/model is missing from the selected ignored env file")
    else:
        model_id = "bartowski/Qwen_Qwen3.5-9B-GGUF"
        runtime_provider = "openai_compatible"
        base_url = "http://127.0.0.1:8001/v1"
        api_key = "local-lab-only"
        input_rate = 0.0
        output_rate = 0.0
        try:
            with urlopen(f"{base_url}/models", timeout=5) as response:
                served_models = json.loads(response.read().decode("utf-8"))
            available_ids = {item.get("id") for item in served_models.get("data", []) if isinstance(item, dict)}
        except Exception as error:
            parser.error(f"local Qwen model server is not reachable: {type(error).__name__}")
        if model_id not in available_ids:
            parser.error("local Qwen server is not serving the expected lab model")

    run_id = uuid.uuid4().hex[:12]
    child_env = os.environ.copy()
    child_env.pop("GEMINI_API_KEY", None)
    child_env.pop("GEMINI_MODEL", None)
    child_env.update({
        "BRAIN_MODEL_PROVIDER": runtime_provider,
        "BRAIN_MODEL_ID": model_id,
        "BRAIN_MODEL_API_KEY": api_key,
        "BRAIN_MODEL_BASE_URL": base_url,
        "BRAIN_PRIVACY_MODE": "remote_allowed",
        "BRAIN_CHAT_MEMORY_MODE": "off",
        "BRAIN_TASK_MEMORY_MODE": "off",
        "BRAIN_ENVIRONMENT": f"effort-eval-{run_id}",
        "BRAIN_MEMORY_DB": str(WORKSPACE_ROOT / "local" / "runtime" / "brain-loran" / f"effort-eval-{run_id}.sqlite3"),
    })
    rng = random.Random(args.seed)
    runs: list[dict[str, Any]] = []
    ordinal = 0
    total = len(tasks) * args.repetitions * len(levels)
    total_estimated_usd = 0.0
    print(f"Benchmark {run_id}: {len(tasks)} tasks × {args.repetitions} repetitions × {len(levels)} effort levels; provider={args.provider}; model={model_id}", flush=True)
    print("Synthetic prompts only; memory modes off; no harness retry; runtime may retry HTTP 503 twice; API key is not logged.", flush=True)
    stop_reason: str | None = None
    for repetition in range(args.repetitions):
        for task in tasks:
            order = list(levels)
            rng.shuffle(order)
            for effort_level in order:
                ordinal += 1
                report = run_one(task, effort_level, ordinal, child_env, args.paid_tier_equivalent_cap_usd, input_rate, output_rate)
                report["repetition"] = repetition + 1
                report["randomized_position"] = len(runs) % len(levels) + 1
                runs.append(report)
                total_estimated_usd += float(report["estimated_paid_tier_usd"])
                print(
                    f"{ordinal}/{total} {task['id']} {effort_level}: {report['status']}, "
                    f"score={report['score']:.1f}, stages={report['stage_calls_completed']}/{report['stage_calls_started']}, "
                    f"tokens={report['prompt_tokens']}+{report['completion_tokens']}, wall={report['wall_ms']}ms",
                    flush=True,
                )
                if report.get("stop_reason"):
                    stop_reason = report["stop_reason"]
                elif should_stop_on_failure(report):
                    stop_reason = "runtime_or_provider_failure"
                elif not report["usage_complete"]:
                    stop_reason = "provider_usage_incomplete_or_call_unmeasured"
                if stop_reason:
                    print(f"Stopping: {stop_reason}.", flush=True)
                    break
                if total_estimated_usd > args.paid_tier_equivalent_cap_usd:
                    stop_reason = "paid_tier_equivalent_budget_exceeded"
                    print(f"Stopping: {stop_reason}.", flush=True)
                    break
                if ordinal < total and args.pause_between_runs_seconds:
                    time.sleep(args.pause_between_runs_seconds)
            if stop_reason:
                break
        if stop_reason:
            break

    summary = summarize(tasks, runs, args.repetitions, args.seed, levels)
    session_events = [run for run in runs if run.get("runtime_id")]
    completed_blocks = 0
    runs_by_block: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for run in runs:
        runs_by_block.setdefault((run["task_id"], run["repetition"]), []).append(run)
    for block_runs in runs_by_block.values():
        if len(block_runs) == len(levels) and all(run["status"] in {"completed", "awaiting_user"} for run in block_runs):
            completed_blocks += 1
    report = {
        "schema": "brain-effort-level-evaluation-v1",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_executable": str(RUNTIME_EXE.relative_to(WORKSPACE_ROOT)),
        "runtime_executable_sha256": hashlib.sha256(RUNTIME_EXE.read_bytes()).hexdigest(),
        "benchmark_runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "effort_profile_source_sha256": hashlib.sha256((BRAIN_ROOT / "runtime" / "src" / "effort.rs").read_bytes()).hexdigest(),
        "source_revision": source_revision(WORKSPACE_ROOT),
        "runtime_version": session_events[0].get("runtime_version") if session_events else None,
        "runtime_id": session_events[0].get("runtime_id") if session_events else None,
        "loran_model_status": session_events[0].get("loran_model_status") if session_events else "not_observed",
        "provider": args.provider,
        "runtime_provider": runtime_provider,
        "model_id": model_id,
        "credential_env_file": str(gemini_env_path.relative_to(WORKSPACE_ROOT)) if args.provider == "gemini" else None,
        "provider_retry_policy": "The runtime retries HTTP 503 up to two times per logical stage call; actual HTTP attempt count is not exposed.",
        "provider_model_version": "not exposed by the current runtime adapter",
        "runtime_temperature": 0.2,
        "environment_id": f"effort-eval-{run_id}",
        "chat_memory_mode": "off",
        "task_memory_mode": "off",
        "task_set_path": str(task_set_path.relative_to(WORKSPACE_ROOT)),
        "task_set_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "seed": args.seed,
        "pause_between_runs_seconds": args.pause_between_runs_seconds,
        "paid_tier_equivalent_cap_usd": args.paid_tier_equivalent_cap_usd,
        "repetitions_requested": args.repetitions,
        "completed_task_repetition_blocks": completed_blocks,
        "runs_completed": len(runs),
        "logical_stage_calls_started": sum(run["stage_calls_started"] for run in runs),
        "logical_stage_calls_completed": sum(run["stage_calls_completed"] for run in runs),
        "usage_complete_for_all_logical_stage_calls": all(run.get("usage_complete", False) for run in runs),
        "paid_tier_estimate_is_lower_bound": any(not run.get("usage_complete", False) for run in runs),
        "paid_tier_reference": {
            "input_usd_per_million_tokens": input_rate,
            "output_usd_per_million_tokens": output_rate,
            "estimate_is_invoice": False,
            "note": (
                "Published standard paid-tier equivalent at experiment design time; account may be free-tier and no bill is observed by this runner."
                if args.provider == "gemini"
                else "Local inference has no provider invoice; electricity and hardware cost are not estimated."
            ),
        },
        "stop_reason": stop_reason,
        "summary": summary,
        "runs": runs,
    }
    output_path = args.output or (WORKSPACE_ROOT / "local" / "data" / "brain-lab" / f"effort-eval-{run_id}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {output_path.relative_to(WORKSPACE_ROOT) if output_path.is_relative_to(WORKSPACE_ROOT) else output_path}", flush=True)
    print(f"Runs recorded: {len(runs)}; paid-tier equivalent: ${total_estimated_usd:.6f}; report is exploratory.", flush=True)
    return 0 if runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
