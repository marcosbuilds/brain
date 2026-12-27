"""Pilot on real Brain source snapshots; never a confirmatory training dataset.

The legacy v1 model really runs before dispatch. Equivalent strategy features
and first-candidate ties are reported explicitly, rather than sold as learning.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from models.loran.training.features import encode_state_action
from models.loran.training.inference import OnnxScorer, select_candidate


WORKSPACE_ROOT = BRAIN_ROOT
OUTPUT_ROOT = LOCAL_ROOT / "runtime" / "brain-loran" / "codex-study"
MODEL_PATH = LOCAL_ROOT / "runtime/brain-loran/models/loran-action-seed-20261226.onnx"
MODEL_SHA256 = "0b646d094fe663123521860f454444b843289ed1b2c5cf684a8c0e025eb58034"
ARMS = ("direct", "fixed_test_first", "loran_v1")
STRATEGIES = ("minimal_patch", "test_first")
STRATEGY_TEXT = {
    "minimal_patch": "",
    "test_first": (
        "Before changing the implementation, write focused regression tests for the requested "
        "behavior and observe the original failure. Then implement the correction and run the "
        "relevant original tests plus your regression tests."
    ),
}
SCHEMA = "loran-codex-real-repository-pilot-v1"


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical(value) + b"\n")
    temporary.replace(path)


def inventory(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlinks are not allowed in experiment snapshots")
        if not path.is_file() or any(part in {"__pycache__", ".pytest_cache", ".git"} for part in path.parts):
            continue
        result[path.relative_to(root).as_posix()] = sha(path.read_bytes())
    return result


def check_edits(before: dict[str, str], after: dict[str, str], allowed_files: list[str]) -> dict[str, Any]:
    changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
    forbidden = [path for path in changed if path not in allowed_files and not (
        path not in before and path.startswith("tests/") and path.endswith(".py")
    )]
    return {"changed_files": changed, "forbidden_files": forbidden, "valid": not forbidden}


def policy_input(timeout_seconds: float) -> dict[str, Any]:
    # v1 cannot represent strategy. Unknown estimates use common zero placeholders
    # and are explicitly not observed measurements or enforceable token ceilings.
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout must be finite and positive")
    return {
        "observation": {
            "phase": "in_progress", "task_kind_id": "task.repo.change",
            "required_capability_ids": ["cap.repo.change"], "effort_level": "max",
            "intake": {"confidence": 1.0, "ambiguity": "low", "missing_critical_fields": 0,
                       "risk_class": "moderate", "external_effect_required": False},
            "goal_criteria": [{"criterion_id": "goal.verified_patch", "status": "unmet", "evidence_count": 0}],
            "memory": {"retrieved_candidate_count": 0, "conflict_count": 0, "allowed_scope_ids": [], "retrieved_refs": []},
            "pending_user_question": False, "recent_events": [],
        },
        "environment": {"privacy_mode": "approved_remote", "progress_mode": "quiet",
                        "max_parallel_actions": 1, "allowed_effect_classes": ["effect.repo.write"]},
        "budget": {"remaining_agent_calls": 1, "remaining_output_tokens": 0,
                   "remaining_latency_ms": int(timeout_seconds * 1000), "remaining_cost": 0,
                   "remaining_parallel_slots": 1},
        "agent_catalog": [{"agent_id": "agent.codex", "capability_ids": ["cap.repo.change"],
                           "availability": "available", "privacy_tier": "approved_remote",
                           "observed_success_rate": 0, "observation_count": 0,
                           "latency_p50_ms": 0, "cost_per_1k_output_tokens": 0}],
        "candidates": [{"action_id": "action." + strategy, "kind": "invoke_agent",
                        "agent_id": "agent.codex", "capability_id": "cap.repo.change",
                        "input_ref_id": "input.repo.change", "output_contract_id": "output.repo.patch",
                        "effect_class": "effect.repo.write", "estimated_latency_ms": 0,
                        "estimated_output_tokens": 0, "estimated_cost": 0,
                        "requires_remote_processing": True, "requires_host_approval": False}
                       for strategy in STRATEGIES],
    }


def legacy_decision(timeout_seconds: float) -> dict[str, Any]:
    start = time.perf_counter()
    model = OnnxScorer(MODEL_PATH, expected_sha256=MODEL_SHA256)
    data = policy_input(timeout_seconds)
    context = [data[key] for key in ("observation", "environment", "budget", "agent_catalog")]
    features = np.stack([encode_state_action(*context, candidate) for candidate in data["candidates"]])
    scores = model.score_features(features)
    chosen = select_candidate(model, *context, data["candidates"],
                              host_allowed_action_ids={"action.minimal_patch", "action.test_first"})
    equal = bool(np.array_equal(features[0], features[1]))
    tied = bool(scores[0] == scores[1])
    return {
        "model_sha256": model.sha256, "input": data, "input_sha256": sha(canonical(data)),
        "features_sha256": sha(features.astype("<f4").tobytes()),
        "scores": [float(value) for value in scores], "identical_candidate_features": equal,
        "tied_scores": tied, "selected_action_id": chosen,
        "strategy": chosen.removeprefix("action."),
        "selection_basis": "first_candidate_tie_break" if tied else "legacy_v1_score",
        "latency_ms_including_cold_load": (time.perf_counter() - start) * 1000,
        "out_of_training_distribution": True,
        "unknown_estimates_are_zero_placeholders": True,
        "token_cost_limits_enforced": False,
        "claim": "Legacy capability router diagnostic; not a validated strategy policy.",
    }


def prompt_for(task: dict[str, Any], strategy: str) -> str:
    return (
        "Implement this maintenance task in the current isolated Brain repository snapshot.\n"
        "Read the relevant source and original tests; preserve existing behavior outside the requested correction.\n"
        "You may edit only these source files: " + ", ".join(task["allowed_files"]) + ".\n"
        "You may add tests under tests/, but do not edit or remove any existing test, data file, or AGENTS.md.\n"
        "Use only this workspace; do not inspect parent directories, other experiment runs or hidden graders.\n"
        "Do not use network, install dependencies, spawn agents, or access credentials.\n"
        "Run the relevant tests with python -m unittest discover -s tests -v.\n"
        "Return a concise summary of the change and tests.\n\n"
        + task["prompt"] + "\n\n" + STRATEGY_TEXT[strategy]
    )


def make_schedule(task_ids: list[str], repetitions: int, seed: int) -> list[dict[str, Any]]:
    if repetitions < 1 or not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("unique tasks and positive repetitions are required")
    rng = random.Random(seed)
    blocks = [(task_id, repetition) for task_id in task_ids for repetition in range(1, repetitions + 1)]
    rng.shuffle(blocks)
    rows = []
    for task_id, repetition in blocks:
        arms = list(ARMS)
        rng.shuffle(arms)
        for arm in arms:
            rows.append({"task_id": task_id, "repetition": repetition, "arm": arm,
                         "run_id": f"run-{len(rows) + 1:03d}"})
    return rows


def matrix_coverage(schedule: list[dict[str, Any]], runs: list[dict[str, Any]]) -> dict[str, Any]:
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return row["run_id"], row["task_id"], row["repetition"], row["arm"]
    expected = [key(row) for row in schedule]
    actual = [key(row) for row in runs]
    unique = len(actual) == len(set(actual)) and len(expected) == len(set(expected))
    return {"complete": unique and set(actual) == set(expected), "unique": unique,
            "missing": sorted(set(expected) - set(actual)), "unexpected": sorted(set(actual) - set(expected))}


def execution_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Defense in depth: a future gateway cannot inject raw logs into reports."""
    statuses = {"completed", "timeout", "provider_failed", "failed", "protocol_error",
                "process_error", "invalid_output", "blocked", "launch_failed", "invalid_json"}
    status = result.get("status")
    raw_usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    usage = {key: value if type(value := raw_usage.get(key)) is int and value >= 0 else None
             for key in ("input_tokens", "output_tokens", "cached_input_tokens")}
    allowed_errors = {"host_timeout", "process_launch_error", "codex_error_event", "invalid_jsonl",
                      "process_exit", "missing_turn_completion", "workspace_out_of_credits", "rate_limited",
                      "authentication_failed", "reported_model_mismatch", "reported_effort_mismatch",
                      "sandbox_preflight_failed", "sandbox_runtime_provisioning_unavailable",
                      "sandbox_preflight_timeout", "sandbox_preflight_unavailable"}
    return {"status": status if status in statuses else "unknown", "usage": usage,
            "error_class": result.get("error_class") if result.get("error_class") in allowed_errors else None,
            "exit_code": result.get("exit_code") if type(result.get("exit_code")) is int else None,
            "model_requested": "gpt-6-luna", "effort_requested": "max",
            "effective_model_independently_attested": False}


def cli_identity() -> dict[str, Any]:
    path = shutil.which("codex")
    if path is None:
        raise RuntimeError("Codex CLI is unavailable")
    version = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    if not version.startswith("codex-cli ") or len(version) > 120:
        raise RuntimeError("unexpected Codex version output")
    return {"version": version, "binary_sha256": sha(Path(path).read_bytes())}


def prepare(output: Path, repetitions: int, seed: int, timeout_seconds: float) -> dict[str, Any]:
    from .tasks import TASKS, build_snapshot, grade
    output = output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("study outputs must remain under local/brain/runtime/brain-loran/codex-study")
    output.mkdir(parents=True, exist_ok=False)
    tasks = list(TASKS)
    frozen_tasks = []
    for task in tasks:
        destination = output / "baseline" / task["id"]
        build_snapshot(task["id"], destination, BRAIN_ROOT)
        before = inventory(destination)
        receipt = grade(task["id"], destination, output / "baseline-grades" / task["id"])
        if (receipt.get("status") != "failed" or receipt.get("original_success") is not True
                or receipt.get("regression_success") is not False):
            raise RuntimeError(f"baseline {task['id']} must fail its added regression checks: {receipt.get('status')}")
        frozen_tasks.append({**task, "files": before, "snapshot_sha256": sha(canonical(before)),
                             "baseline_receipt": receipt})
    source_paths = [Path(__file__), Path(__file__).with_name("tasks.py"),
                    BRAIN_ROOT / "experiments/integrations/codex_gateway/gateway.py",
                    BRAIN_ROOT / "models/loran/training/features.py",
                    BRAIN_ROOT / "models/loran/training/inference.py"]
    protocol = {
        "schema": SCHEMA, "stage": "exploratory_calibration_only", "seed": seed,
        "repetitions": repetitions, "timeout_seconds": timeout_seconds,
        "requested_model": "gpt-6-luna", "requested_effort": "max", "arms": list(ARMS),
        "cli": cli_identity(),
        "tasks": frozen_tasks, "schedule": make_schedule([task["id"] for task in tasks], repetitions, seed),
        "source_hashes": {str(path.relative_to(BRAIN_ROOT)): sha(path.read_bytes()) for path in source_paths},
        "prompt_hashes": {task["id"]: {strategy: sha(prompt_for(task, strategy).encode("utf-8"))
                                        for strategy in STRATEGIES} for task in tasks},
        "legacy_model_sha256": MODEL_SHA256, "legacy_decision_preview": legacy_decision(timeout_seconds),
        "claims_allowed": ["actual execution", "paired descriptive outcomes", "legacy v1 identifiability"],
        "claims_not_allowed": ["general superiority", "trained v2", "neural gains from tie breaks", "4x"],
        "training_eligible": False,
        "resource_limit": "same wall timeout; no enforceable CLI token or monetary ceiling",
        "isolation_limit": "separate snapshots and write sandbox; hidden grader omitted from context, not a malicious-agent read isolation proof",
    }
    write_json(output / "protocol.json", protocol)
    write_json(output / "report.json", {"schema": SCHEMA, "runs": [], "stop_reason": None})
    return protocol


def summarize(protocol: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    arms = {}
    for arm in ARMS:
        rows = [row for row in runs if row["arm"] == arm]
        successes = sum(row["objective_success"] is True for row in rows)
        elapsed = sum(row["wall_ms"] for row in rows)
        input_values = [row["usage"].get("input_tokens") for row in rows]
        output_values = [row["usage"].get("output_tokens") for row in rows]
        def total(values: list[Any]) -> int | None:
            return sum(values) if values and all(type(value) is int for value in values) else None
        arms[arm] = {
            "runs": len(rows), "verified_successes": successes,
            "quality_scorable": sum(type(row["objective_success"]) is bool for row in rows),
            "operational_failures": sum(row["execution_status"] != "completed" for row in rows),
            "total_wall_ms": elapsed,
            "mean_wall_ms": elapsed / len(rows) if rows else None,
            "verified_tasks_per_hour": successes * 3_600_000 / elapsed if elapsed > 0 else None,
            "input_tokens": total(input_values), "output_tokens": total(output_values),
            "legacy_ties": sum(bool((row.get("policy") or {}).get("tied_scores")) for row in rows),
        }
    pairs = {}
    for row in runs:
        if row["arm"] in {"direct", "fixed_test_first"}:
            pairs.setdefault((row["task_id"], row["repetition"]), {})[row["arm"]] = row["objective_success"]
    scorable = [pair for pair in pairs.values() if set(pair) == {"direct", "fixed_test_first"}
                and all(type(value) is bool for value in pair.values())]
    discordant = sum(pair["direct"] != pair["fixed_test_first"] for pair in scorable)
    families = sorted({task["family"] for task in protocol["tasks"]})
    contrasts = {}
    for comparator in ("direct", "fixed_test_first"):
        matched = {}
        for row in runs:
            if row["arm"] in {"loran_v1", comparator}:
                matched.setdefault((row["task_id"], row["repetition"]), {})[row["arm"]] = row
        matched = [pair for pair in matched.values() if set(pair) == {"loran_v1", comparator}]
        quality = [pair for pair in matched if all(type(row["objective_success"]) is bool for row in pair.values())]
        contrasts["loran_v1_vs_" + comparator] = {
            "paired_executions": len(matched), "jointly_scorable_pairs": len(quality),
            "loran_only_success": sum(pair["loran_v1"]["objective_success"] and not pair[comparator]["objective_success"] for pair in quality),
            "comparator_only_success": sum(pair[comparator]["objective_success"] and not pair["loran_v1"]["objective_success"] for pair in quality),
            "both_success": sum(all(row["objective_success"] for row in pair.values()) for pair in quality),
            "both_failed": sum(not any(row["objective_success"] for row in pair.values()) for pair in quality),
            "paired_total_wall_ratio": (sum(pair["loran_v1"]["wall_ms"] for pair in matched)
                                        / sum(pair[comparator]["wall_ms"] for pair in matched)) if matched else None,
            "interpretation": "descriptive only; legacy same-feature tie routing is not a learned-strategy effect",
        }
    coverage = matrix_coverage(protocol["schedule"], runs)
    return {
        "arms": arms, "planned_runs": len(protocol["schedule"]), "completed_records": len(runs),
        "matrix_complete": coverage["complete"], "coverage": coverage, "paired_contrasts": contrasts,
        "families": families, "scorable_strategy_pairs": len(scorable), "discordant_strategy_pairs": discordant,
        "training": {"performed": False, "eligible": False,
                     "reasons": ["calibration pilot, no independent train/validation/test splits",
                                 f"only {len(families)} task families; existing v2 minimum is five per split",
                                 "repeated stochastic executions are not independent task families"]
                                + (["no discordant verified strategy outcomes"] if not discordant else []),
                     "existing_v2_guards_unchanged": True},
        "conclusion_limit": "Descriptive pilot; legacy tie routing cannot establish an incremental benefit from neural weights.",
    }


def execute(output: Path) -> dict[str, Any]:
    from experiments.integrations.codex_gateway.gateway import run as codex_run
    from .tasks import grade
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if cli_identity() != protocol["cli"]:
        raise ValueError("Codex CLI changed after preregistration")
    for relative, expected in protocol["source_hashes"].items():
        if sha((BRAIN_ROOT / relative).read_bytes()) != expected:
            raise ValueError("runner changed after preregistration: " + relative)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    if report.get("stop_reason"):
        raise ValueError("an interrupted matrix cannot be selectively resumed; use a new preregistered pilot")
    tasks = {task["id"]: task for task in protocol["tasks"]}
    recorded = {row["run_id"] for row in report["runs"]}
    for cell in protocol["schedule"]:
        if cell["run_id"] in recorded:
            continue
        started = time.perf_counter()
        task = tasks[cell["task_id"]]
        run_dir = output / "runs" / cell["run_id"]
        workspace = run_dir / "workspace"
        baseline = output / "baseline" / cell["task_id"]
        if inventory(baseline) != task["files"]:
            raise ValueError("baseline snapshot mutated")
        if run_dir.exists():
            raise ValueError("unrecorded partial run exists; refusing overwrite")
        shutil.copytree(baseline, workspace)
        before = inventory(workspace)
        if before != task["files"]:
            raise ValueError("copied snapshot differs from frozen source")
        decision = legacy_decision(protocol["timeout_seconds"]) if cell["arm"] == "loran_v1" else None
        strategy = decision["strategy"] if decision else ("test_first" if cell["arm"] == "fixed_test_first" else "minimal_patch")
        prompt = prompt_for(task, strategy)
        if sha(prompt.encode("utf-8")) != protocol["prompt_hashes"][task["id"]][strategy]:
            raise ValueError("prompt changed after preregistration")
        write_json(run_dir / "dispatch.json", {**cell, "strategy": strategy, "policy": decision,
                                               "prompt_sha256": sha(prompt.encode("utf-8")),
                                               "snapshot_sha256": task["snapshot_sha256"]})
        print(json.dumps({"event": "run_started", **cell, "strategy": strategy}), flush=True)
        result = execution_metadata(codex_run(workspace, prompt, run_dir / "execution", protocol["timeout_seconds"]))
        after = inventory(workspace)
        edits = check_edits(before, after, task["allowed_files"])
        receipt = grade(task["id"], workspace, run_dir / "grade")
        if receipt.get("grader_sha256") != task["baseline_receipt"]["grader_sha256"]:
            receipt = {**receipt, "status": "grader_failed", "error_class": "grader_changed_after_preregistration"}
        completed = result.get("status") == "completed"
        grader_valid = receipt.get("status") in {"passed", "failed"}
        success = (receipt["status"] == "passed" and edits["valid"]) if completed and grader_valid else None
        usage = result.get("usage") or {}
        row = {**cell, "family": task["family"], "strategy": strategy,
               "policy": decision, "execution_status": result.get("status", "unknown"),
               "execution": result, "usage": usage, "receipt": receipt,
               "objective_success": success, "artifact_passed": receipt.get("status") == "passed",
               "edits": edits, "before_sha256": sha(canonical(before)), "after_sha256": sha(canonical(after)),
               "prompt_sha256": sha(prompt.encode("utf-8")),
               "wall_ms": (time.perf_counter() - started) * 1000,
               "training_eligible": False}
        patch = []
        for relative in task["allowed_files"]:
            previous, current = baseline / relative, workspace / relative
            if previous.is_file() and current.is_file():
                patch.extend(difflib.unified_diff(previous.read_text(encoding="utf-8").splitlines(True),
                                                 current.read_text(encoding="utf-8").splitlines(True),
                                                 fromfile="a/" + relative, tofile="b/" + relative))
        (run_dir / "candidate.patch").write_text("".join(patch), encoding="utf-8")
        write_json(run_dir / "record.json", row)
        report["runs"].append(row)
        if not completed or not grader_valid:
            report["stop_reason"] = "execution_or_grader_failure"
        report["summary"] = summarize(protocol, report["runs"])
        write_json(output / "report.json", report)
        print(json.dumps({"event": "run_finished", **cell, "status": row["execution_status"],
                          "passed": success, "checks_passed": receipt.get("checks_passed"),
                          "checks_total": receipt.get("checks_total"), "wall_ms": round(row["wall_ms"])}), flush=True)
        if report["stop_reason"]:
            break
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "execute", "summary", "inspect-policy"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026122617)
    parser.add_argument("--timeout-seconds", type=float, default=480)
    args = parser.parse_args()
    if args.command == "inspect-policy":
        print(json.dumps(legacy_decision(args.timeout_seconds), ensure_ascii=False, indent=2))
        return 0
    if not args.output:
        parser.error("--output is required")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()):
        parser.error("--output must be inside the local codex-study directory")
    if args.command == "prepare":
        data = prepare(output, args.repetitions, args.seed, args.timeout_seconds)
        print(json.dumps({"protocol": str(output / "protocol.json"), "runs": len(data["schedule"])}))
    elif args.command == "execute":
        data = execute(output)
        print(json.dumps(data["summary"], ensure_ascii=False, indent=2))
    else:
        data = json.loads((output / "report.json").read_text(encoding="utf-8"))
        print(json.dumps(data.get("summary", {}), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
