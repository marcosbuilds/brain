from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from models.loran.training import benchmark, collect_data, train
from models.loran.training.features import FEATURE_NAMES
from models.loran.training.sandbox import LocalOperationSandbox


class RequiredCapabilityScorer:
    sha256 = "b" * 64

    def score_features(self, features):
        index = FEATURE_NAMES.index("candidate.capability_matches_required")
        return features[:, index]


class CapabilityGeminiDouble:
    model = "gemini-test-double"

    def __init__(self, *, invalid: bool = False, missing_usage: bool = False) -> None:
        self.invalid = invalid
        self.missing_usage = missing_usage
        self.calls: list[dict[str, Any]] = []

    def complete(self, system: str, state: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        self.calls.append({"system": system, "state": state, "max_tokens": max_tokens})
        action_id = "forged.action.id"
        if not self.invalid:
            needed = state["observation"]["required_capability_ids"][0]
            action_id = next(candidate["action_id"] for candidate in state["candidates"] if candidate["capability_id"] == needed)
        return {
            "value": {"action_id": action_id},
            "model": self.model,
            "elapsed_ms": 2,
            "prompt_tokens": None if self.missing_usage else 40,
            "completion_tokens": None if self.missing_usage else 7,
        }


class FailingOnceGeminiDouble(CapabilityGeminiDouble):
    def __init__(self) -> None:
        super().__init__()
        self.failures_remaining = 1

    def complete(self, system: str, state: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        if self.failures_remaining:
            self.calls.append({"system": system, "state": state, "max_tokens": max_tokens})
            self.failures_remaining -= 1
            raise benchmark.ProviderFailure("gemini returned HTTP 503; body suppressed")
        return super().complete(system, state, max_tokens)


class AlwaysFailingGeminiDouble(CapabilityGeminiDouble):
    def complete(self, system: str, state: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        self.calls.append({"system": system, "state": state, "max_tokens": max_tokens})
        raise benchmark.ProviderFailure("gemini request failed; details suppressed")


def make_case() -> dict[str, Any]:
    family = "family.workspace_state"
    variant = 3
    values = collect_data._scenario_values(family, variant)
    observation = collect_data._observation("fact", variant, family)
    environment = collect_data._environment("fact")
    budget = collect_data._budget(variant)
    agents = collect_data._agent_catalog(family)
    candidates = collect_data._candidates(variant)
    initial_files = {
        values["target_file"]: f"initial-target-{values['family_token']}-{variant:04d}\n",
        values["side_file"]: f"initial-side-{values['family_token']}-{variant:04d}\n",
    }
    initial_facts = {
        (values["owner"], values["key"]): f"initial-fact-{values['family_token']}-{variant:04d}",
    }
    initial_state = {
        "files": initial_files,
        "facts": [{"owner": key[0], "key": key[1], "value": value} for key, value in initial_facts.items()],
        "drafts": [],
    }
    with LocalOperationSandbox(
        allowed_files=initial_files.keys(), initial_files=initial_files,
        initial_facts=initial_facts, environment_id="episode.test.workspace_state.0003",
    ) as sandbox:
        initial_hash = sandbox.initial_state_hash
    execution_by_action_id = {
        candidate["action_id"]: {
            "operation": operation,
            "inputs": collect_data._candidate_inputs(operation, "fact", values),
        }
        for candidate, operation in zip(candidates, collect_data.OPERATIONS, strict=True)
    }
    encoded = {
        "observation": observation,
        "environment": environment,
        "budget": budget,
        "agent_catalog": agents,
        "candidates": candidates,
    }
    return {
        "decision_id": "decision.test.workspace_state.0003",
        "scenario_id": "scenario.test.workspace_state.0003",
        "episode_id": "episode.test.workspace_state.0003",
        "family": family,
        "observation": observation,
        "environment": environment,
        "budget": budget,
        "agent_catalog": agents,
        "candidates": candidates,
        "execution_by_action_id": execution_by_action_id,
        "initial_state": initial_state,
        "initial_state_sha256": initial_hash,
        "allowed_files": list(initial_files),
        "goal_expectation": collect_data._task_expectation("fact", values),
        "target_operation": "fact",
        "input_sha256": benchmark.sha256_bytes(benchmark.canonical_json(encoded)),
    }


def test_load_test_cases_uses_verified_manifest_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = make_case()
    rows: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    scenarios: list[dict[str, Any]] = []
    groups: dict[str, list[Any]] = {"validation": [], "test": []}
    for split in ("validation", "test"):
        decision_id = base["decision_id"].replace(".test.", f".{split}.")
        scenario_id = base["scenario_id"].replace(".test.", f".{split}.")
        case = {**base, "decision_id": decision_id, "scenario_id": scenario_id,
                "episode_id": scenario_id.replace("scenario.", "episode.", 1)}
        replay_candidates = []
        pairs = []
        for candidate in case["candidates"]:
            action_id = candidate["action_id"]
            replay = case["execution_by_action_id"][action_id]
            input_hash = benchmark.sha256_bytes(benchmark.canonical_json({
                "observation": case["observation"], "environment": case["environment"],
                "budget": case["budget"], "agent_catalog": case["agent_catalog"],
                "candidate": candidate,
            }))
            label = int(candidate["capability_id"] == "cap.memory.fact.write")
            rows.append({
                "schema": "loran-supervised-pairs-v1", "dataset_kind": "verified_action_traces",
                "split": split, "family": case["family"], "scenario_id": scenario_id,
                "episode_id": case["episode_id"], "decision_id": decision_id,
                "observation": case["observation"], "environment": case["environment"],
                "budget": case["budget"], "agent_catalog": case["agent_catalog"],
                "candidate": candidate, "label": label, "verified": True,
                "verifier": "independent_tool", "evidence_id": action_id + "0" * (64 - len(action_id)),
            })
            evidence.append({
                "decision_id": decision_id, "action_id": action_id, "input_sha256": input_hash,
                "initial_state_sha256": case["initial_state_sha256"], "operation": replay["operation"],
            })
            replay_candidates.append({"action": candidate, **replay})
            pairs.append(SimpleNamespace(action_id=action_id))
        groups[split].append(SimpleNamespace(decision_id=decision_id, pairs=pairs))
        scenarios.append({
            "split": split, "decision_id": decision_id, "scenario_id": scenario_id,
            "family": case["family"], "target_operation": case["target_operation"],
            "observation": case["observation"], "environment": case["environment"],
            "budget": case["budget"], "agent_catalog": case["agent_catalog"],
            "initial_state": case["initial_state"], "initial_state_sha256": case["initial_state_sha256"],
            "goal_expectation": case["goal_expectation"], "candidates": replay_candidates,
        })
    payload = b"".join(benchmark.canonical_json(row) + b"\n" for row in rows)
    manifest = {
        "jsonl_sha256": benchmark.sha256_bytes(payload),
        "evidence_records": evidence,
        "replay_protocol": {"sandbox": {"allowed_files": base["allowed_files"]}, "scenarios": scenarios},
    }
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(payload)
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(train, "load_dataset", lambda _path, manifest_path: SimpleNamespace(
        groups={split: groups[split] for split in groups},
    ))

    test_cases = benchmark.load_test_cases(path)
    validation_cases = benchmark.load_cases(path, "validation")

    assert len(test_cases) == 1
    assert len(validation_cases) == 1
    assert test_cases[0]["decision_id"] != validation_cases[0]["decision_id"]
    assert len(benchmark.validate_authorized_candidates(test_cases[0]["environment"], test_cases[0]["agent_catalog"], test_cases[0]["candidates"])) == 3
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        benchmark.load_test_cases(path)


def test_paired_arms_run_same_snapshot_and_independent_verifier() -> None:
    case = make_case()
    provider = CapabilityGeminiDouble()

    direct = benchmark.run_one(case, "gemini_direct", provider_client=provider)
    general = benchmark.run_one(case, "gemini_general", provider_client=provider)
    fixed = benchmark.run_one(case, "loran_fixed")
    loran = benchmark.run_one(case, "loran_trained", scorer=RequiredCapabilityScorer())

    assert all(run["objective_success"] for run in (direct, general, fixed, loran))
    assert len({run["input_sha256"] for run in (direct, general, fixed, loran)}) == 1
    assert len({run["initial_state_sha256"] for run in (direct, general, fixed, loran)}) == 1
    assert len(provider.calls) == 2
    assert all(call["max_tokens"] == 256 for call in provider.calls)
    assert all(run["verification"]["passed"] for run in (direct, general, fixed, loran))


def test_host_rejects_invalid_provider_selection_without_running_action() -> None:
    run = benchmark.run_one(make_case(), "gemini_direct", provider_client=CapabilityGeminiDouble(invalid=True))

    assert run["status"] == "invalid_selection"
    assert run["objective_success"] is False
    assert run["tool_action_count"] == 0


def test_host_rejects_candidate_outside_effect_allowlist() -> None:
    case = make_case()
    case["environment"]["allowed_effect_classes"] = ["effect.memory.write"]

    with pytest.raises(ValueError, match="allowlist"):
        benchmark.validate_authorized_candidates(case["environment"], case["agent_catalog"], case["candidates"])


def test_missing_provider_usage_stops_before_another_gemini_request() -> None:
    cases = [make_case()]
    provider = CapabilityGeminiDouble(missing_usage=True)

    report = benchmark.run_benchmark(
        cases, cases, scorer=RequiredCapabilityScorer(), provider_client=provider,
        paid_tier_equivalent_budget_usd=3.0,
    )

    assert len(provider.calls) == 1
    assert report["development_stop_reason"] == "provider_usage_missing_budget_stop"
    assert report["test_runs"] == []
    assert report["interpretation_gate"]["holdout_opened"] is False


def test_provider_failure_is_counted_and_validation_continues_to_holdout() -> None:
    cases = [make_case(), make_case()]
    provider = FailingOnceGeminiDouble()

    report = benchmark.run_benchmark(
        cases, lambda: [make_case()], scorer=RequiredCapabilityScorer(), provider_client=provider,
        paid_tier_equivalent_budget_usd=3.0,
    )

    failures = [run for run in report["development_runs"] if run["status"] == "provider_failed"]
    assert len(failures) == 1
    assert failures[0]["objective_success"] is False
    assert failures[0]["failure_category"] == "gemini returned HTTP 503; body suppressed"
    assert failures[0]["usage_status"] == "unknown"
    assert failures[0]["estimated_paid_tier_equivalent_usd"] == 0.01
    assert report["development_stop_reason"] is None
    assert report["test_runs"]
    assert report["interpretation_gate"]["holdout_opened"] is True
    assert report["development_summary"]["gemini_direct"]["provider_failure_runs"] + report["development_summary"]["gemini_general"]["provider_failure_runs"] == 1
    assert report["failed_request_cost_ceiling_usd"] == 0.01
    assert "not attached or independently grounded" in report["failed_request_cost_ceiling_basis"]
    assert report["estimated_paid_tier_equivalent_spend_usd"] >= 0.01


def test_provider_failures_stop_before_holdout_when_estimated_budget_is_reached() -> None:
    cases = [make_case(), make_case(), make_case()]
    provider = AlwaysFailingGeminiDouble()
    test_cases_opened = False

    def unopened_test_cases() -> list[dict[str, Any]]:
        nonlocal test_cases_opened
        test_cases_opened = True
        return [make_case()]

    report = benchmark.run_benchmark(
        cases, unopened_test_cases, scorer=RequiredCapabilityScorer(), provider_client=provider,
        paid_tier_equivalent_budget_usd=0.015,
    )

    assert len(report["development_runs"]) == 2
    assert all(run["status"] == "provider_failed" for run in report["development_runs"])
    assert report["development_summary"]["gemini_direct"]["provider_failure_runs"] + report["development_summary"]["gemini_general"]["provider_failure_runs"] == 2
    assert report["development_stop_reason"] == "paid_tier_equivalent_budget_reached"
    assert report["estimated_paid_tier_equivalent_spend_usd"] == 0.02
    assert test_cases_opened is False
    assert report["interpretation_gate"]["holdout_opened"] is False


def test_all_failed_validation_does_not_freeze_a_baseline_or_open_holdout() -> None:
    cases = [make_case()]
    provider = AlwaysFailingGeminiDouble()
    test_cases_opened = False

    def unopened_test_cases() -> list[dict[str, Any]]:
        nonlocal test_cases_opened
        test_cases_opened = True
        return [make_case()]

    report = benchmark.run_benchmark(
        cases, unopened_test_cases, scorer=RequiredCapabilityScorer(), provider_client=provider,
        paid_tier_equivalent_budget_usd=3.0,
    )

    assert len(provider.calls) == 2
    assert report["development_stop_reason"] is None
    assert report["primary_gemini_baseline"] is None
    assert test_cases_opened is False
    assert report["interpretation_gate"]["holdout_opened"] is False
