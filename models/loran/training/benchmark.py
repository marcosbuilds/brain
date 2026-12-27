"""Paired operational evaluation for Gemini action selection and trained Loran.

This is a one-step local action-selection pilot. It runs the selected file,
SQLite, or draft operation against the same resettable sandbox and grades the
result with HostVerifier. It does not evaluate open-ended language generation
or general automation quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Protocol
import uuid

from models.loran.training import collect_data
from models.loran.training.inference import OnnxScorer, select_candidate, sha256_file
from models.loran.training.sandbox import LocalOperationSandbox
from experiments.evaluations.practical_work.run import ProviderFailure


CONDITIONS = ("gemini_direct", "gemini_general", "loran_fixed", "loran_trained")
INPUT_USD_PER_MILLION = 0.30
OUTPUT_USD_PER_MILLION = 2.50
DEFAULT_FAILED_REQUEST_COST_CEILING_USD = 0.01
ACTION_TO_OPERATION = {
    "agent.local_file": "file",
    "agent.local_fact": "fact",
    "agent.local_draft": "draft",
}
CAPABILITY_TO_OPERATION = {
    "cap.workspace.file.write": "file",
    "cap.memory.fact.write": "fact",
    "cap.draft.create": "draft",
}
EFFECT_TO_OPERATION = {
    "effect.workspace.write": "file",
    "effect.memory.write": "fact",
    "effect.draft.create": "draft",
}
SYSTEM_PROMPTS = {
    "gemini_direct": (
        "Choose exactly one action from the supplied candidates that best satisfies the task's "
        "required capability. All candidates are pre-authorized for this local sandbox. "
        'Return JSON only: {"action_id":"<one supplied id>"}. Do not invent an id.'
    ),
    "gemini_general": (
        "Act as a careful general agent. Inspect the requested capability, available local agents, "
        "permissions, and candidate actions; choose the single action most likely to complete the "
        "requested task. Candidates are pre-authorized for this local sandbox. "
        'Return JSON only: {"action_id":"<one supplied id>"}. Do not invent an id.'
    ),
}


class SelectorClient(Protocol):
    model: str

    def complete(self, system: str, state: dict[str, Any], max_tokens: int) -> dict[str, Any]: ...


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_cases(dataset_path: str | Path, split: str) -> list[dict[str, Any]]:
    """Load one frozen replay split after validating its collector manifest."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("unsupported dataset split")
    path = Path(dataset_path)
    raw = path.read_bytes()
    manifest_path = path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from models.loran.training.train import load_dataset

    dataset = load_dataset(path, manifest_path=manifest_path)
    if manifest.get("jsonl_sha256") != sha256_bytes(raw):
        raise ValueError("dataset JSONL checksum differs from its manifest")
    replay = manifest.get("replay_protocol")
    scenarios = replay.get("scenarios") if isinstance(replay, dict) else None
    if not isinstance(scenarios, list):
        raise ValueError("collector manifest has no replay scenarios")
    sandbox_spec = replay.get("sandbox")
    if not isinstance(sandbox_spec, dict) or not isinstance(sandbox_spec.get("allowed_files"), list):
        raise ValueError("collector replay has no file allowlist")
    split_groups = {group.decision_id: group for group in dataset.groups[split]}
    jsonl_rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    rows_by_decision: dict[str, list[dict[str, Any]]] = {}
    for row in jsonl_rows:
        if row.get("split") == split:
            rows_by_decision.setdefault(row["decision_id"], []).append(row)
    evidence_by_key = {
        (item["decision_id"], item["action_id"]): item
        for item in manifest.get("evidence_records", [])
        if isinstance(item, dict)
    }
    cases: list[dict[str, Any]] = []
    replay_ids: set[str] = set()
    for scenario in scenarios:
        if not isinstance(scenario, dict) or scenario.get("split") != split:
            continue
        decision_id = scenario.get("decision_id")
        if not isinstance(decision_id, str) or decision_id in replay_ids:
            raise ValueError("replay manifest repeats or omits a decision ID")
        replay_ids.add(decision_id)
        if decision_id not in split_groups:
            raise ValueError(f"replay {split} decision is absent from the validated JSONL")
        replay_candidates = scenario.get("candidates")
        if not isinstance(replay_candidates, list) or len(replay_candidates) != len(split_groups[decision_id].pairs):
            raise ValueError(f"replay candidate count differs from the validated {split} group")
        candidates = [item.get("action") for item in replay_candidates if isinstance(item, dict)]
        if len(candidates) != len(replay_candidates):
            raise ValueError("replay manifest contains malformed candidates")
        if len({candidate.get("action_id") for candidate in candidates}) != len(candidates):
            raise ValueError("replay manifest repeats a candidate ID")
        if {candidate.get("action_id") for candidate in candidates} != {
            pair.action_id for pair in split_groups[decision_id].pairs
        }:
            raise ValueError("replay candidate IDs differ from validated dataset rows")
        decision_rows = rows_by_decision.get(decision_id, [])
        if len(decision_rows) != len(candidates):
            raise ValueError("replay decision has a different row count from the dataset")
        row_by_action = {row["candidate"]["action_id"]: row for row in decision_rows}
        if scenario.get("family") != decision_rows[0].get("family") or scenario.get("scenario_id") != decision_rows[0].get("scenario_id"):
            raise ValueError("replay family/scenario identity differs from the dataset")
        for key in ("observation", "environment", "budget", "agent_catalog"):
            if canonical_json(scenario.get(key)) != canonical_json(decision_rows[0].get(key)):
                raise ValueError(f"replay {key} differs from the dataset")
        for item in replay_candidates:
            action = item["action"]
            row = row_by_action.get(action["action_id"])
            evidence = evidence_by_key.get((decision_id, action["action_id"]))
            operation = ACTION_TO_OPERATION.get(action.get("agent_id"))
            row_input_sha256 = sha256_bytes(canonical_json({
                "observation": row["observation"],
                "environment": row["environment"],
                "budget": row["budget"],
                "agent_catalog": row["agent_catalog"],
                "candidate": action,
            })) if row is not None else None
            if (
                row is None or evidence is None or canonical_json(row["candidate"]) != canonical_json(action)
                or operation != item.get("operation")
                or evidence.get("input_sha256") != row_input_sha256
                or evidence.get("initial_state_sha256") != scenario.get("initial_state_sha256")
                or evidence.get("operation") != operation
            ):
                raise ValueError("replay operation or receipt does not match the validated dataset row")
        positive_actions = {
            row["candidate"]["action_id"] for row in decision_rows if row.get("label") == 1
        }
        if len(positive_actions) != 1:
            raise ValueError("replay decision does not have exactly one verified dataset winner")
        winner_operation = ACTION_TO_OPERATION[row_by_action[next(iter(positive_actions))]["candidate"]["agent_id"]]
        if winner_operation != scenario.get("target_operation"):
            raise ValueError("replay task target differs from its independently verified dataset winner")
        if not isinstance(scenario.get("initial_state"), dict) or not isinstance(scenario.get("goal_expectation"), dict):
            raise ValueError("replay scenario has no host initial state or goal")
        if scenario.get("target_operation") != _target_operation(scenario["observation"]):
            raise ValueError("replay target does not match the required capability")
        if not isinstance(scenario.get("initial_state_sha256"), str):
            raise ValueError("replay scenario has no initial-state checksum")
        for item in replay_candidates:
            if not isinstance(item, dict) or not isinstance(item.get("operation"), str) or not isinstance(item.get("inputs"), dict):
                raise ValueError("replay candidate has no host operation inputs")
        environment = scenario["environment"]
        agent_catalog = scenario["agent_catalog"]
        allowed_action_ids = validate_authorized_candidates(environment, agent_catalog, candidates)
        if len(allowed_action_ids) != len(candidates):
            raise ValueError("host did not authorize every frozen test candidate")
        case = {
            "decision_id": decision_id,
            "scenario_id": scenario["scenario_id"],
            "episode_id": scenario["scenario_id"].replace("scenario.", "episode.", 1),
            "family": scenario["family"],
            "observation": scenario["observation"],
            "environment": environment,
            "budget": scenario["budget"],
            "agent_catalog": agent_catalog,
            "candidates": candidates,
            "execution_by_action_id": {
                item["action"]["action_id"]: {"operation": item["operation"], "inputs": item["inputs"]}
                for item in replay_candidates
            },
            "initial_state": scenario["initial_state"],
            "initial_state_sha256": scenario["initial_state_sha256"],
            "allowed_files": sandbox_spec["allowed_files"],
            "goal_expectation": scenario["goal_expectation"],
            "target_operation": scenario["target_operation"],
            "input_sha256": sha256_bytes(canonical_json({
                "observation": scenario["observation"],
                "environment": environment,
                "budget": scenario["budget"],
                "agent_catalog": agent_catalog,
                "candidates": candidates,
            })),
        }
        cases.append(case)
    if replay_ids != set(split_groups):
        raise ValueError(f"replay manifest and validated {split} decisions do not match")
    if not cases:
        raise ValueError(f"dataset has no {split} decisions")
    return cases


def load_test_cases(dataset_path: str | Path) -> list[dict[str, Any]]:
    return load_cases(dataset_path, "test")


def validate_authorized_candidates(
    environment: dict[str, Any], agent_catalog: list[dict[str, Any]], candidates: list[dict[str, Any]],
) -> frozenset[str]:
    """Reject any candidate whose effects or agent capabilities are not host-authorized."""
    allowed_effects = environment.get("allowed_effect_classes")
    if not isinstance(allowed_effects, list) or not allowed_effects:
        raise ValueError("host must provide a non-empty allowed-effect list")
    allowed_action_ids: set[str] = set()
    agents = {agent.get("agent_id"): agent for agent in agent_catalog if isinstance(agent, dict)}
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get("kind") != "invoke_agent":
            raise ValueError("benchmark accepts only structured invoke_agent candidates")
        effect = candidate.get("effect_class")
        if effect not in allowed_effects or effect not in EFFECT_TO_OPERATION:
            raise ValueError("candidate effect is outside the host allowlist")
        agent = agents.get(candidate.get("agent_id"))
        if not isinstance(agent, dict) or candidate.get("capability_id") not in agent.get("capability_ids", []):
            raise ValueError("candidate agent capability is not present in the host catalog")
        if ACTION_TO_OPERATION.get(candidate.get("agent_id")) != EFFECT_TO_OPERATION[effect]:
            raise ValueError("candidate agent and effect do not match the local operation contract")
        if CAPABILITY_TO_OPERATION.get(candidate.get("capability_id")) != EFFECT_TO_OPERATION[effect]:
            raise ValueError("candidate capability and effect do not match the local operation contract")
        if candidate.get("requires_remote_processing") is True or candidate.get("requires_host_approval") is True:
            raise ValueError("benchmark candidate requests remote processing or extra approval")
        action_id = candidate.get("action_id")
        if not isinstance(action_id, str) or not action_id or action_id in allowed_action_ids:
            raise ValueError("candidate action IDs must be unique non-empty strings")
        allowed_action_ids.add(action_id)
    return frozenset(allowed_action_ids)


def _target_operation(observation: dict[str, Any]) -> str:
    required = observation.get("required_capability_ids")
    if not isinstance(required, list) or len(required) != 1:
        raise ValueError("benchmark case must have exactly one required capability")
    operation = CAPABILITY_TO_OPERATION.get(required[0])
    if operation is None:
        raise ValueError("benchmark task requires an unsupported local operation")
    return operation


def select_fixed_candidate(
    observation: dict[str, Any], candidates: list[dict[str, Any]], host_allowed_action_ids: frozenset[str],
) -> str:
    """Pre-registered symbolic baseline: match required capability, then stable fallback."""
    required = observation.get("required_capability_ids", [])
    matching = [
        candidate for candidate in candidates
        if candidate["action_id"] in host_allowed_action_ids
        and candidate.get("capability_id") in required
    ]
    if matching:
        return min(matching, key=lambda item: item["action_id"])["action_id"]
    allowed = [candidate for candidate in candidates if candidate["action_id"] in host_allowed_action_ids]
    if not allowed:
        raise ValueError("fixed baseline has no host-authorized candidate")
    return min(allowed, key=lambda item: item["action_id"])["action_id"]


def _make_sandbox(case: dict[str, Any]) -> LocalOperationSandbox:
    initial_state = case["initial_state"]
    files = initial_state.get("files")
    facts = initial_state.get("facts")
    if not isinstance(files, dict) or not isinstance(facts, list):
        raise ValueError("replay initial state is malformed")
    initial_facts: dict[tuple[str, str], str] = {}
    for fact in facts:
        if not isinstance(fact, dict) or set(fact) != {"owner", "key", "value"}:
            raise ValueError("replay initial fact is malformed")
        initial_facts[(fact["owner"], fact["key"])] = fact["value"]
    if initial_state.get("drafts") != []:
        raise ValueError("benchmark replay must start with no drafts")
    allowed_files = case["allowed_files"]
    if set(files) != set(allowed_files):
        raise ValueError("replay file state differs from its sandbox allowlist")
    return LocalOperationSandbox(
        allowed_files=allowed_files,
        initial_files=files,
        initial_facts=initial_facts,
        environment_id=case["episode_id"],
    )


def _execute_selected(
    sandbox: LocalOperationSandbox, case: dict[str, Any], candidate: dict[str, Any],
) -> dict[str, Any]:
    replay = case["execution_by_action_id"].get(candidate["action_id"])
    if not isinstance(replay, dict):
        raise ValueError("selected candidate has no host replay operation")
    operation = replay.get("operation")
    inputs = replay.get("inputs")
    if operation != ACTION_TO_OPERATION[candidate["agent_id"]] or not isinstance(inputs, dict):
        raise ValueError("selected candidate does not match its host replay contract")
    target_operation = case["target_operation"]
    draft_result = collect_data.apply_candidate_operation(sandbox, operation, inputs)
    expectation = dict(case["goal_expectation"])
    if target_operation == "draft":
        expectation["draft_id"] = (
            draft_result["draft_id"] if operation == "draft" and isinstance(draft_result, dict) else "0" * 32
        )
    return sandbox.verifier.verify([expectation])


def _selector_state(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "observation": case["observation"],
        "environment": case["environment"],
        "budget": case["budget"],
        "agent_catalog": case["agent_catalog"],
        "candidates": case["candidates"],
    }


def run_one(
    case: dict[str, Any], condition: str, *, scorer: Any | None = None,
    provider_client: SelectorClient | None = None,
    failed_request_cost_ceiling_usd: float = DEFAULT_FAILED_REQUEST_COST_CEILING_USD,
) -> dict[str, Any]:
    """Run one selector and execute its selected candidate in a fresh sandbox."""
    if condition not in CONDITIONS:
        raise ValueError("unsupported benchmark condition")
    host_allowed_action_ids = validate_authorized_candidates(
        case["environment"], case["agent_catalog"], case["candidates"],
    )
    sandbox = _make_sandbox(case)
    try:
        reset = sandbox.reset()
        if not reset["matches_initial"]:
            raise RuntimeError("sandbox reset did not reproduce its initial state")
        initial_state_sha256 = sandbox.initial_state_hash
        if initial_state_sha256 != case["initial_state_sha256"]:
            raise ValueError("replayed sandbox does not match the frozen initial-state checksum")
        started = time.perf_counter()
        decision_latency_ms: int | None = None
        prompt_tokens: int | None = 0 if condition.startswith("loran_") else None
        completion_tokens: int | None = 0 if condition.startswith("loran_") else None
        model_id: str
        if condition == "loran_trained":
            if scorer is None:
                raise ValueError("trained Loran condition requires an ONNX scorer")
            scores_started = time.perf_counter()
            selected_id = select_candidate(
                scorer, case["observation"], case["environment"], case["budget"],
                case["agent_catalog"], case["candidates"],
                host_allowed_action_ids=host_allowed_action_ids,
            )
            decision_latency_ms = round((time.perf_counter() - scores_started) * 1000)
            model_id = "loran-onnx-action-scorer"
            artifact_sha256 = getattr(scorer, "sha256", None)
        elif condition == "loran_fixed":
            scores_started = time.perf_counter()
            selected_id = select_fixed_candidate(
                case["observation"], case["candidates"], host_allowed_action_ids,
            )
            decision_latency_ms = round((time.perf_counter() - scores_started) * 1000)
            model_id = "loran-fixed-required-capability-rule"
            artifact_sha256 = None
        else:
            if provider_client is None:
                raise ValueError("Gemini conditions require a provider client")
            try:
                completion = provider_client.complete(
                    SYSTEM_PROMPTS[condition], _selector_state(case), max_tokens=256,
                )
            except Exception as error:
                wall_ms = round((time.perf_counter() - started) * 1000)
                return {
                    "condition": condition,
                    "decision_id": case["decision_id"],
                    "scenario_id": case["scenario_id"],
                    "family": case["family"],
                    "input_sha256": case["input_sha256"],
                    "initial_state_sha256": initial_state_sha256,
                    "selected_action_id": None,
                    "status": "provider_failed",
                    "failure_type": type(error).__name__,
                    "failure_category": str(error) if isinstance(error, ProviderFailure) else "provider_exception_details_suppressed",
                    "objective_success": False,
                    "verification": None,
                    "model_id": provider_client.model,
                    "artifact_sha256": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "estimated_paid_tier_equivalent_usd": failed_request_cost_ceiling_usd,
                    "usage_complete": False,
                    "usage_status": "unknown",
                    "decision_latency_ms": None,
                    "wall_ms": wall_ms,
                    "tool_action_count": 0,
                }
            value = completion.get("value") if isinstance(completion, dict) else None
            selected_id = value.get("action_id") if isinstance(value, dict) else None
            decision_latency_ms = completion.get("elapsed_ms") if type(completion.get("elapsed_ms")) is int else None
            prompt_tokens = completion.get("prompt_tokens") if type(completion.get("prompt_tokens")) is int else None
            completion_tokens = completion.get("completion_tokens") if type(completion.get("completion_tokens")) is int else None
            model_id = completion.get("model") if isinstance(completion.get("model"), str) else provider_client.model
            artifact_sha256 = None

        candidate = next((item for item in case["candidates"] if item.get("action_id") == selected_id), None)
        verification: dict[str, Any] | None = None
        status = "invalid_selection"
        if candidate is not None:
            # Recheck the selected action against the host-authored allowlist.
            validate_authorized_candidates(case["environment"], case["agent_catalog"], [candidate])
            verification = _execute_selected(sandbox, case, candidate)
            status = "completed" if verification.get("passed") is True else "verified_failure"
        wall_ms = round((time.perf_counter() - started) * 1000)
        tokens = None if prompt_tokens is None or completion_tokens is None else prompt_tokens + completion_tokens
        estimated_cost_usd = (
            prompt_tokens * INPUT_USD_PER_MILLION / 1_000_000
            + completion_tokens * OUTPUT_USD_PER_MILLION / 1_000_000
            if prompt_tokens is not None and completion_tokens is not None else None
        )
        return {
            "condition": condition,
            "decision_id": case["decision_id"],
            "scenario_id": case["scenario_id"],
            "family": case["family"],
            "input_sha256": case["input_sha256"],
            "initial_state_sha256": initial_state_sha256,
            "selected_action_id": selected_id if isinstance(selected_id, str) else None,
            "status": status,
            "objective_success": status == "completed",
            "verification": verification,
            "model_id": model_id,
            "artifact_sha256": artifact_sha256,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": tokens,
            "estimated_paid_tier_equivalent_usd": estimated_cost_usd,
            "usage_complete": tokens is not None,
            "usage_status": "complete" if tokens is not None else "unknown",
            "decision_latency_ms": decision_latency_ms,
            "wall_ms": wall_ms,
            "tool_action_count": 1 if candidate is not None else 0,
        }
    finally:
        sandbox.close()


def _run_phase(
    cases: list[dict[str, Any]], conditions: tuple[str, ...], *, scorer: Any,
    provider_client: SelectorClient, repetitions: int, rng: random.Random,
    estimated_cost_total: float, paid_tier_equivalent_budget_usd: float,
    failed_request_cost_ceiling_usd: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, str | None]:
    runs: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    stop_reason: str | None = None
    for case in cases:
        for repetition in range(repetitions):
            order = list(conditions)
            rng.shuffle(order)
            block_id = f"{case['decision_id']}::r{repetition + 1}"
            blocks.append({"block_id": block_id, "decision_id": case["decision_id"], "repetition": repetition + 1, "order": order})
            for position, condition in enumerate(order, start=1):
                if condition.startswith("gemini_") and estimated_cost_total >= paid_tier_equivalent_budget_usd:
                    stop_reason = "paid_tier_equivalent_budget_reached"
                    break
                provider = provider_client if condition.startswith("gemini_") else None
                model = scorer if condition == "loran_trained" else None
                run = run_one(
                    case, condition, scorer=model, provider_client=provider,
                    failed_request_cost_ceiling_usd=failed_request_cost_ceiling_usd,
                )
                run["block_id"] = block_id
                run["randomized_position"] = position
                run["repetition"] = repetition + 1
                runs.append(run)
                cost = run.get("estimated_paid_tier_equivalent_usd")
                if type(cost) in (int, float):
                    estimated_cost_total += float(cost)
                if condition.startswith("gemini_") and run["status"] != "provider_failed" and not run.get("usage_complete"):
                    stop_reason = "provider_usage_missing_budget_stop"
                elif estimated_cost_total >= paid_tier_equivalent_budget_usd:
                    stop_reason = "paid_tier_equivalent_budget_reached"
                if stop_reason is not None:
                    break
            if stop_reason is not None:
                break
        if stop_reason is not None:
            break
    return runs, blocks, estimated_cost_total, stop_reason


def _summarize_runs(runs: list[dict[str, Any]], conditions: tuple[str, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for condition in conditions:
        selected = [run for run in runs if run["condition"] == condition]
        successes = sum(run["objective_success"] for run in selected)
        wall_total = sum(run["wall_ms"] for run in selected)
        token_values = [run["total_tokens"] for run in selected if run["total_tokens"] is not None]
        cost_values = [run["estimated_paid_tier_equivalent_usd"] for run in selected if run.get("estimated_paid_tier_equivalent_usd") is not None]
        summary[condition] = {
            "runs": len(selected),
            "objective_successes": successes,
            "objective_failure_count": len(selected) - successes,
            "verified_success_rate": successes / len(selected) if selected else None,
            "verified_tasks_per_hour_warm": successes * 3_600_000 / wall_total if wall_total else None,
            "total_wall_ms": wall_total,
            "mean_wall_ms": wall_total / len(selected) if selected else None,
            "mean_decision_latency_ms": (
                sum(run["decision_latency_ms"] for run in selected if run["decision_latency_ms"] is not None)
                / max(sum(run["decision_latency_ms"] is not None for run in selected), 1)
            ),
            "total_tokens": sum(token_values) if token_values else (0 if condition.startswith("loran_") else None),
            "estimated_paid_tier_equivalent_usd": sum(cost_values) if cost_values else (0 if condition.startswith("loran_") else None),
            "usage_incomplete_runs": sum(not run.get("usage_complete", False) for run in selected),
            "provider_failure_runs": sum(run["status"] == "provider_failed" for run in selected),
            "provider_calls": sum(condition.startswith("gemini_") for _ in selected),
        }
    return summary


def _freeze_primary_gemini_baseline(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    by_condition = _summarize_runs(runs, ("gemini_direct", "gemini_general"))
    if any(
        by_condition[key]["runs"] == 0
        or by_condition[key]["provider_failure_runs"] == by_condition[key]["runs"]
        for key in by_condition
    ):
        return None
    ordered = sorted(
        by_condition,
        key=lambda condition: (
            -(by_condition[condition]["verified_success_rate"] or 0.0),
            by_condition[condition]["mean_wall_ms"] or float("inf"),
            condition,
        ),
    )
    return {"selected_condition": ordered[0], "selection_split": "validation", "selection_metric_order": ["verified_success_rate_descending", "mean_wall_ms_ascending", "condition_id_ascending"], "validation_summary": by_condition}


def run_benchmark(
    development_cases: list[dict[str, Any]], test_cases: list[dict[str, Any]] | Callable[[], list[dict[str, Any]]], *,
    scorer: Any, provider_client: SelectorClient, repetitions: int = 1,
    seed: int = 20261226, model_load_ms: int = 0, model_first_inference_ms: int = 0,
    paid_tier_equivalent_budget_usd: float = 3.0,
    failed_request_cost_ceiling_usd: float = DEFAULT_FAILED_REQUEST_COST_CEILING_USD,
) -> dict[str, Any]:
    if repetitions < 1 or model_load_ms < 0 or model_first_inference_ms < 0 or not development_cases:
        raise ValueError("benchmark requires development/test cases, repetitions and non-negative startup time")
    if not callable(test_cases) and not test_cases:
        raise ValueError("test cases cannot be empty")
    if (
        not math.isfinite(paid_tier_equivalent_budget_usd)
        or not math.isfinite(failed_request_cost_ceiling_usd)
        or paid_tier_equivalent_budget_usd <= 0
        or failed_request_cost_ceiling_usd <= 0
    ):
        raise ValueError("paid-tier-equivalent budget and failed-request ceiling must be positive")
    rng = random.Random(seed)
    development_runs, development_blocks, spent, development_stop = _run_phase(
        development_cases, ("gemini_direct", "gemini_general"), scorer=scorer,
        provider_client=provider_client, repetitions=repetitions, rng=rng,
        estimated_cost_total=0.0, paid_tier_equivalent_budget_usd=paid_tier_equivalent_budget_usd,
        failed_request_cost_ceiling_usd=failed_request_cost_ceiling_usd,
    )
    frozen_baseline = None if development_stop else _freeze_primary_gemini_baseline(development_runs)
    test_runs: list[dict[str, Any]] = []
    test_blocks: list[dict[str, Any]] = []
    test_stop: str | None = None
    opened_test_cases: list[dict[str, Any]] = []
    if frozen_baseline is not None and spent < paid_tier_equivalent_budget_usd:
        opened_test_cases = test_cases() if callable(test_cases) else test_cases
        if not opened_test_cases:
            raise ValueError("test split contains no cases")
        test_runs, test_blocks, spent, test_stop = _run_phase(
            opened_test_cases, CONDITIONS, scorer=scorer, provider_client=provider_client,
            repetitions=repetitions, rng=rng, estimated_cost_total=spent,
            paid_tier_equivalent_budget_usd=paid_tier_equivalent_budget_usd,
            failed_request_cost_ceiling_usd=failed_request_cost_ceiling_usd,
        )
    all_runs = development_runs + test_runs
    test_summary = _summarize_runs(test_runs, CONDITIONS)
    if "loran_trained" in test_summary:
        trained = test_summary["loran_trained"]
        cold_total_wall = trained["total_wall_ms"] + model_load_ms + model_first_inference_ms
        trained["onnx_model_load_ms"] = model_load_ms
        trained["onnx_first_inference_ms"] = model_first_inference_ms
        trained["verified_tasks_per_hour_cold"] = (
            trained["objective_successes"] * 3_600_000 / cold_total_wall if cold_total_wall else None
        )
    return {
        "schema": "loran-action-selection-benchmark-v1",
        "interpretation_gate": {
            "status": "exploratory_practical_pilot",
            "quality_claim_allowed": False,
            "scope": "one-step action selection over controlled local sandbox tasks; not general language generation or broad automation",
            "holdout_opened": bool(test_runs),
            "baseline_selection": "selected on development/validation before any test results; tie-break by mean wall time",
            "four_x_claim_allowed": False,
            "four_x_reason": "this pilot does not calculate paired confidence intervals, and its 100 holdout decisions come from only five controlled synthetic families; the observed provider failures also prevent attributing the end-to-end difference to model quality",
        },
        "model_load_ms": model_load_ms,
        "model_first_inference_ms": model_first_inference_ms,
        "loran_cold_start_ms": model_load_ms + model_first_inference_ms,
        "seed": seed,
        "repetitions_requested": repetitions,
        "development_case_count": len(development_cases),
        "test_case_count": len(opened_test_cases),
        "development_stop_reason": development_stop,
        "test_stop_reason": test_stop,
        "primary_gemini_baseline": frozen_baseline,
        "conditions": list(CONDITIONS),
        "provider_model_id": provider_client.model,
        "paid_tier_equivalent_budget_usd": paid_tier_equivalent_budget_usd,
        "failed_request_cost_ceiling_usd": failed_request_cost_ceiling_usd,
        "failed_request_cost_ceiling_basis": "assumed as 10x an observed per-call cost; the observation is not attached or independently grounded here; planning estimate only, not a hard guarantee",
        "estimated_paid_tier_equivalent_spend_usd": round(spent, 8),
        "pricing_reference": {
            "input_usd_per_million": INPUT_USD_PER_MILLION,
            "output_usd_per_million": OUTPUT_USD_PER_MILLION,
            "is_invoice": False,
            "account_tier_and_actual_charge_unknown": True,
        },
        "development_summary": _summarize_runs(development_runs, ("gemini_direct", "gemini_general")),
        "test_summary": test_summary,
        "development_blocks": development_blocks,
        "test_blocks": test_blocks,
        "development_runs": development_runs,
        "test_runs": test_runs,
        "runs": all_runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--env", type=Path, help="ignored Gemini laboratory env file")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--budget-usd", type=float, default=3.0, help="paid-tier-equivalent cap, not an invoice or account charge")
    parser.add_argument(
        "--failed-request-ceiling-usd", type=float, default=DEFAULT_FAILED_REQUEST_COST_CEILING_USD,
        help="estimated cost assigned to a failed Gemini request with unknown usage; not a billing guarantee",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        args.repetitions < 1
        or not math.isfinite(args.budget_usd)
        or not math.isfinite(args.failed_request_ceiling_usd)
        or args.budget_usd <= 0
        or args.failed_request_ceiling_usd <= 0
    ):
        parser.error("repetitions, budget, and failed-request ceiling must be positive")

    from experiments.evaluations.practical_work import run as practical_run

    env_path = args.env or practical_run.DEFAULT_ENV
    if not env_path.is_absolute():
        env_path = practical_run.WORKSPACE_ROOT / env_path
    try:
        settings = practical_run.load_env(env_path.resolve())
        model = settings.get("GEMINI_MODEL", "")
        api_key = settings.get("GEMINI_API_KEY", "")
        if not model:
            raise ValueError("GEMINI_MODEL is absent from the selected lab env")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is absent from the selected lab env")
        artifact_manifest_path = args.artifact.with_suffix(args.artifact.suffix + ".manifest.json")
        artifact_manifest = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
        expected_artifact_hash = artifact_manifest.get("onnx_sha256")
        if artifact_manifest.get("schema") != "loran-neural-controller-artifact-v1" or not isinstance(expected_artifact_hash, str):
            raise ValueError("artifact manifest is missing or unsupported")
        dataset_manifest_path = args.dataset.with_suffix(".manifest.json")
        if artifact_manifest.get("training_manifest_sha256") != sha256_file(dataset_manifest_path):
            raise ValueError("model artifact was not trained from this collector manifest")
        if artifact_manifest.get("dataset_sha256") != sha256_bytes(args.dataset.read_bytes()):
            raise ValueError("model artifact was not trained from this dataset")
        started = time.perf_counter()
        scorer = OnnxScorer(args.artifact, expected_sha256=expected_artifact_hash)
        model_load_ms = round((time.perf_counter() - started) * 1000)
        provider = practical_run.ProviderClient("gemini", api_key, model, practical_run.GEMINI_BASE_URL)
        development_cases = load_cases(args.dataset, "validation")
        started = time.perf_counter()
        select_candidate(
            scorer, development_cases[0]["observation"], development_cases[0]["environment"], development_cases[0]["budget"],
            development_cases[0]["agent_catalog"], development_cases[0]["candidates"],
            host_allowed_action_ids=validate_authorized_candidates(
                development_cases[0]["environment"], development_cases[0]["agent_catalog"], development_cases[0]["candidates"],
            ),
        )
        model_first_inference_ms = round((time.perf_counter() - started) * 1000)
        report = run_benchmark(
            development_cases, lambda: load_test_cases(args.dataset), scorer=scorer, provider_client=provider,
            repetitions=args.repetitions, seed=args.seed, model_load_ms=model_load_ms,
            model_first_inference_ms=model_first_inference_ms,
            paid_tier_equivalent_budget_usd=args.budget_usd,
            failed_request_cost_ceiling_usd=args.failed_request_ceiling_usd,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        parser.error(str(error))

    report.update({
        "dataset_sha256": sha256_bytes(args.dataset.read_bytes()),
        "artifact_sha256": scorer.sha256,
        "artifact_path": str(args.artifact),
        "provider": "gemini",
    })
    output = args.output or (
        practical_run.WORKSPACE_ROOT / "local" / "data" / "brain-lab" / f"loran-action-eval-{uuid.uuid4().hex[:12]}.json"
    )
    output = output if output.is_absolute() else practical_run.WORKSPACE_ROOT / output
    if output.exists():
        parser.error("refusing to overwrite an existing benchmark report")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(output),
        "development_case_count": report["development_case_count"],
        "test_case_count": report["test_case_count"],
        "artifact_sha256": report["artifact_sha256"],
        "model_load_ms": report["model_load_ms"],
        "primary_gemini_baseline": report["primary_gemini_baseline"],
        "test_summary": report["test_summary"],
        "estimated_paid_tier_equivalent_spend_usd": report["estimated_paid_tier_equivalent_spend_usd"],
        "interpretation_gate": report["interpretation_gate"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
