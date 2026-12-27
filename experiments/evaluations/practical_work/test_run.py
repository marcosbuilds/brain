from __future__ import annotations

import json
import io
from pathlib import Path
import sys
import urllib.error

import pytest

from experiments.evaluations.practical_work import run
from experiments.support.testing_support import docker_daemon_available


def test_task_set_has_distinct_real_work_families() -> None:
    payload = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))
    tasks = payload["tasks"]
    assert len(tasks) >= 7
    assert {task["kind"] for task in tasks} == {"chat", "tool_chat", "code"}
    assert len({task["id"] for task in tasks}) == len(tasks)


def test_brain_invariant_tasks_are_multifile_and_keep_the_same_grant() -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    selected = [task for task in tasks if task["id"] in {
        "code_verified_policy", "code_agenda_budget", "code_temporal_revision_cache",
    }]
    assert len(selected) == 3
    for task in selected:
        assert task["kind"] == "code"
        assert len(task["files"]) >= 2
        assert set(task["tools"]) == {"read_file", "write_file", "run_tests"}


def test_all_conditions_share_output_action_caps_and_task_tool_grants() -> None:
    assert run.CONDITION_IDS == (
        "gemini_direct", "gemini_general", "loran_low", "loran_medium",
        "loran_high", "loran_extra", "loran_max",
    )
    assert {run.condition_config(condition)["max_output_tokens_per_call"] for condition in run.CONDITION_IDS} == {8192}
    assert {run.condition_config(condition)["tool_action_cap"] for condition in run.CONDITION_IDS} == {32}
    task_tools = {"navigate", "inspect_browser"}
    for condition in run.CONDITION_IDS:
        config = run.condition_config(condition)
        assert config["max_provider_calls"] >= 1
        for index, role in enumerate(config["roles"]):
            granted = run.action_capabilities(role, index == len(config["roles"]) - 1, task_tools)
            assert task_tools <= granted


def test_loran_profiles_vary_role_call_package_not_shared_resource_ceilings() -> None:
    assert run.condition_config("loran_max")["max_provider_calls"] > run.condition_config("loran_medium")["max_provider_calls"]
    assert run.condition_config("loran_low")["max_provider_calls"] < run.condition_config("loran_max")["max_provider_calls"]
    assert run.PROFILES["medium"]["roles"][-2:] == ["reviser", "verifier"]
    assert run.PROFILES["low"]["calls_per_role"] >= 4
    assert run.PROFILES["medium"]["calls_per_role"] >= 2


def test_randomized_blocks_are_reproducible_and_complete() -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"][:2]
    conditions = ("gemini_direct", "gemini_general", "loran_low", "loran_max")
    first = run.randomized_blocks(tasks, conditions, 3, 43)
    second = run.randomized_blocks(tasks, conditions, 3, 43)
    assert first == second
    assert len(first) == 6
    for block in first:
        assert set(block["condition_order"]) == set(conditions)
        assert len(block["condition_order"]) == len(conditions)


def test_prompt_and_condition_hashes_are_stable_and_distinct() -> None:
    tools = {"read_file", "answer"}
    direct = run.role_prompt("direct", tools, "gemini_direct", True, "chat", tools, "gemini_direct")
    general = run.role_prompt("general", tools, "gemini_general", True, "chat", tools, "gemini_general")
    assert "diretamente nesta tarefa" in direct
    assert "Inspecione o estado, planeje brevemente, aja com segurança" in general
    assert run.canonical_sha256(run.condition_config("gemini_direct")) == run.canonical_sha256(run.condition_config("gemini_direct"))
    assert run.canonical_sha256(run.condition_config("gemini_direct")) != run.canonical_sha256(run.condition_config("gemini_general"))
    assert run.hashlib.sha256(direct.encode()).hexdigest() != run.hashlib.sha256(general.encode()).hexdigest()


def test_pre_run_state_hash_is_stable_and_changes_with_initial_state() -> None:
    task = next(item for item in json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
                if item["id"] == "chat_browser_continuity")
    first = run.initial_state(task)
    second = run.initial_state(task)
    digest = run.task_state_sha256(task, first, "task-set-hash")
    assert digest == run.task_state_sha256(task, second, "task-set-hash")
    second["host_state"]["browser_open"] = False
    assert digest != run.task_state_sha256(task, second, "task-set-hash")


def test_run_records_prompt_config_and_reset_state_hashes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    task = next(item for item in json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
                if item["id"] == "chat_short_answer")
    monkeypatch.setattr(run, "LAB_ENV_ROOT", tmp_path / "lab")

    class AnswerClient:
        provider = "qwen_local"
        model = "fake-local"

        def __init__(self) -> None:
            self.requested_caps: list[int] = []

        def complete(self, system, state, max_tokens):
            self.requested_caps.append(max_tokens)
            return {
                "value": {"note": "resposta calculada", "handoff": True,
                          "actions": [{"type": "answer", "text": "75"}]},
                "model": self.model, "elapsed_ms": 1, "prompt_tokens": 12, "completion_tokens": 4,
            }

    direct_client = AnswerClient()
    general_client = AnswerClient()
    direct = run.run_one(task, "gemini_direct", 1, direct_client, "task-hash", None)
    general = run.run_one(task, "gemini_general", 1, general_client, "task-hash", None)
    assert direct["state_pre_sha256"] == general["state_pre_sha256"]
    assert direct["condition_config_sha256"] != general["condition_config_sha256"]
    assert direct["prompt_sha256"] != general["prompt_sha256"]
    assert direct_client.requested_caps == [run.PER_CALL_OUTPUT_CAP]
    assert general_client.requested_caps == [run.PER_CALL_OUTPUT_CAP]
    assert direct["tool_grants"] == general["tool_grants"] == []


def test_internal_role_contract_does_not_invite_user_facing_answer() -> None:
    internal = run.role_prompt("planner", {"read_file"}, "medium", False)
    final = run.role_prompt("verifier", {"answer"}, "medium", True)
    assert "não use `answer` nem `finish`" in internal.casefold()
    assert "use `answer`" in final.casefold()


def test_navigation_prompt_requires_post_action_observation() -> None:
    prompt = run.role_prompt(
        "worker", {"navigate", "inspect_browser", "answer"}, "low", True,
        "tool_chat", {"navigate", "inspect_browser"},
    )
    assert "depois que `navigate` retornar `completed`, chame `inspect_browser`" in prompt.casefold()


def test_code_role_requires_observed_passing_tests_before_finish() -> None:
    prompt = run.role_prompt("worker", {"write_file", "run_tests", "finish"}, "low", True, "code")
    assert "não use `finish` antes de `run_tests` retornar `passed`" in prompt.casefold()
    reviser = run.role_prompt("reviser", {"read_file", "write_file", "run_tests"}, "medium", False, "code")
    assert "não repita leituras sem alterar a causa" in reviser.casefold()


def test_action_budget_does_not_exceed_cap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    task = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in task if item["id"] == "code_effort_parser")
    monkeypatch.setattr(run, "LAB_ENV_ROOT", tmp_path / "lab")
    monkeypatch.setattr(run, "COMMON_TOOL_ACTION_CAP", 1)
    monkeypatch.setitem(run.PROFILES, "low", {"roles": ["worker"], "calls_per_role": 4})
    monkeypatch.setattr(run, "run_hidden_tests", lambda workspace, grader: {"status": "failed", "passed": 0, "total": 6})

    class FakeClient:
        provider = "qwen_local"
        model = "fake-local"

        def complete(self, system, state, max_tokens):
            return {
                "value": {"note": "leitura", "handoff": False, "actions": [{"type": "read_file", "path": "src/effort.py"}]},
                "model": self.model, "elapsed_ms": 1, "prompt_tokens": 1, "completion_tokens": 1,
            }

    result = run.run_one(task, "low", 1, FakeClient(), "task-hash", None)
    assert result["failure"] == "tool_action_budget_exhausted"
    assert result["tool_action_count"] == 1


def test_provider_failure_is_unscored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in tasks if item["id"] == "code_effort_parser")
    monkeypatch.setattr(run, "LAB_ENV_ROOT", tmp_path / "lab")
    monkeypatch.setattr(run, "run_hidden_tests", lambda workspace, grader: {"status": "failed", "passed": 0, "total": 6})

    class BrokenClient:
        provider = "gemini"
        model = "fake-gemini"

        def complete(self, system, state, max_tokens):
            raise run.ProviderFailure("gemini returned HTTP 503; body and headers suppressed", {
                "model": self.model, "elapsed_ms": 100, "prompt_tokens": None,
                "completion_tokens": None, "http_attempt_count": 3,
                "http_attempts": [
                    {"attempt": 1, "status_code": 503, "retry_wait_seconds": 5.0, "will_retry": True},
                    {"attempt": 2, "status_code": 503, "retry_wait_seconds": 10.0, "will_retry": True},
                    {"attempt": 3, "status_code": 503, "retry_wait_seconds": 0.0, "will_retry": False},
                ],
                "retry_wait_ms": 15000,
            })

    result = run.run_one(task, "low", 1, BrokenClient(), "task-hash", None)
    assert result["status"] == "provider_failed"
    assert result["score"] is None
    assert result["objective_success"] is None
    assert result["role_count"] == 1
    assert result["model_calls"][0]["http_attempt_count"] == 3
    assert result["model_calls"][0]["retry_wait_ms"] == 15000
    assert result["unknown_usage_reserve_usd"] == 0.01


def test_invalid_structured_response_is_agent_failure_with_usage_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps({
                "model": "fake-gemini-response",
                "choices": [{"message": {"content": "{invalid json"}}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 9},
            }).encode()

    monkeypatch.setattr(run.urllib.request, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    monkeypatch.setattr(run.time, "sleep", lambda _seconds: None)
    client = run.ProviderClient("gemini", "test-only", "fake-gemini", run.GEMINI_BASE_URL)
    with pytest.raises(run.AgentOutputFailure) as raised:
        client.complete("system", {"request": "test"}, 128)
    assert raised.value.metadata["model"] == "fake-gemini-response"
    assert raised.value.metadata["prompt_tokens"] == 17
    assert raised.value.metadata["completion_tokens"] == 9
    assert raised.value.metadata["elapsed_ms"] >= 0


def test_agent_output_failure_counts_call_and_is_scored(monkeypatch: pytest.MonkeyPatch) -> None:
    task = next(item for item in json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
                if item["id"] == "chat_short_answer")

    class MalformedClient:
        provider = "gemini"
        model = "fake-gemini"

        def complete(self, system, state, max_tokens):
            raise run.AgentOutputFailure("invalid structured response", {
                "model": "fake-gemini-response", "elapsed_ms": 8,
                "prompt_tokens": 17, "completion_tokens": 9,
            })

    result = run.run_one(task, "low", 1, MalformedClient(), "task-hash", None)
    assert result["status"] == "failed"
    assert result["agent_failure"] is True
    assert result["failure"] == "invalid_agent_output"
    assert result["objective_success"] is False
    assert result["score"] == 0.0
    assert result["role_count"] == 1
    assert result["model_calls"][0]["status"] == "invalid_structured_output"
    assert result["model_calls"][0]["model"] == "fake-gemini-response"
    assert result["prompt_tokens"] == 17
    assert result["completion_tokens"] == 9
    assert result["usage_complete"] is True


def test_main_continues_after_invalid_output_with_missing_usage_and_reserves_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class MatrixClient:
        provider = "gemini"
        model = "fake-gemini"

        def __init__(self, *_args, **_kwargs):
            self.calls = 0

        def complete(self, system, state, max_tokens):
            self.calls += 1
            if self.calls == 1:
                raise run.AgentOutputFailure("invalid structured response", {
                    "model": "fake-gemini-response", "elapsed_ms": 8,
                })
            text = (
                "QA-2041: https://staging.example.test. O deploy está pendente."
                if state["task_id"] == "chat_history_update" else "75"
            )
            return {
                "value": {"note": "resposta verificada", "handoff": True,
                          "actions": [{"type": "answer", "text": text}]},
                "model": self.model, "elapsed_ms": 3,
                "prompt_tokens": 3, "completion_tokens": 4,
            }

    monkeypatch.setattr(run, "load_env", lambda _path: {
        "GEMINI_MODEL": "fake-gemini", "GEMINI_API_KEY": "test-only",
    })
    monkeypatch.setattr(run, "ProviderClient", MatrixClient)
    output = tmp_path / "matrix-repeat.json"
    monkeypatch.setattr(sys, "argv", [
        "run.py", "--provider", "gemini", "--task-ids", "chat_short_answer", "chat_history_update",
        "--conditions", "gemini_direct", "--repetitions", "1", "--budget-usd", "1",
        "--pause-seconds", "0.01", "--output", str(output),
    ])
    assert run.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["run_count"] == 2
    assert report["stop_reason"] is None
    first, second = report["runs"]
    assert report["schema"] == "brain-practical-work-evaluation-v3"
    assert report["pacing_seconds_between_sessions"] == 0.01
    assert first["schedule_pause_ms"] > 0
    assert second["schedule_pause_ms"] == 0
    assert first["agent_failure"] is True
    assert first["usage_complete"] is False
    assert first["unknown_usage_reserve_usd"] == 0.01
    assert first["budget_accounted_usd"] >= 0.01
    assert second["objective_success"] is True
    assert report["unknown_usage_reserve_total_usd"] == 0.01
    assert report["paid_tier_equivalent_accounted_usd"] >= 0.01
    trace_path = output.with_name("matrix-repeat.runs.jsonl")
    trace_records = [
        json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert any(record["record_type"] == "schedule_pause" for record in trace_records)


def test_summary_excludes_provider_failures_from_quality_rate() -> None:
    failed = {
        "task_id": "failed-task", "repetition": 1, "effort_level": "low",
        "status": "provider_failed", "objective_success": None,
        "score": None, "wall_ms": 10, "role_count": 1, "tool_action_count": 0,
        "role_contract_violations": 0, "prompt_tokens": 0, "completion_tokens": 0,
        "paid_tier_equivalent_usd": None, "critical_failures": [],
    }
    summary = run.summarize([failed], ("low",), [], "gemini", 1)
    assert summary["by_effort"]["low"]["provider_failures"] == 1
    assert summary["by_effort"]["low"]["objective_success_rate"] is None
    assert summary["by_effort"]["low"]["end_to_end_failure_rate"] == 1.0
    assert summary["by_effort"]["low"]["verified_tasks_per_hour"] == 0.0
    assert "provider failures remain in the denominator" in summary["end_to_end_throughput_definition"]


def test_summary_includes_schedule_pacing_in_throughput_denominator() -> None:
    succeeded = {
        "task_id": "paced-task", "repetition": 1, "effort_level": "low",
        "status": "completed", "objective_success": True,
        "score": 100.0, "wall_ms": 1000, "schedule_pause_ms": 1000,
        "role_count": 1, "tool_action_count": 0,
        "role_contract_violations": 0, "prompt_tokens": 10, "completion_tokens": 5,
        "paid_tier_equivalent_usd": 0.0, "critical_failures": [],
    }
    second = {**succeeded, "task_id": "paced-task-2", "schedule_pause_ms": 0}
    summary = run.summarize([succeeded, second], ("low",), [], "gemini", 2)
    low = summary["by_effort"]["low"]
    assert low["task_wall_ms"] == 2000
    assert low["observed_schedule_pacing_ms"] == 1000
    assert low["standardized_pacing_ms"] == 1000
    assert low["throughput_wall_ms"] == 3000
    assert low["verified_tasks_per_hour"] == 2400.0
    assert "standardized per-condition pacing estimate" in summary["end_to_end_throughput_definition"]
    assert "avoids crediting an order-randomized pause" in summary["pacing_allocation_definition"]


def test_provider_endpoint_allowlist_rejects_remote_qwen_and_nonofficial_nvidia() -> None:
    with pytest.raises(ValueError):
        run.ProviderClient("qwen_local", "local-lab-only", "model", "https://remote.example/v1")
    with pytest.raises(ValueError):
        run.ProviderClient("nvidia", "test-only", "model", "https://example.com/v1")


def test_progress_jsonl_persists_records_and_refuses_to_replace_header(tmp_path: Path) -> None:
    path = tmp_path / "run.runs.jsonl"
    run.append_progress_record(path, {"record_type": "header", "seed": 1}, create=True)
    run.append_progress_record(path, {"record_type": "run", "ordinal": 1})
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == [
        {"record_type": "header", "seed": 1},
        {"record_type": "run", "ordinal": 1},
    ]
    with pytest.raises(FileExistsError):
        run.append_progress_record(path, {"record_type": "header"}, create=True)


def test_provider_retries_one_transient_503_but_returns_valid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []
    delays: list[float] = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps({
                "model": "fake", "choices": [{"message": {"content": '{"note":"ok","handoff":true,"actions":[]}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            }).encode()

    def fake_urlopen(_request, timeout):
        attempts.append(timeout)
        if len(attempts) == 1:
            raise urllib.error.HTTPError("https://unit.test", 503, "busy", {"Retry-After": "12"}, io.BytesIO(b""))
        return FakeResponse()

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run.time, "sleep", delays.append)
    client = run.ProviderClient("gemini", "test-only", "fake", run.GEMINI_BASE_URL)
    result = client.complete("system", {"request": "test"}, 128)
    assert len(attempts) == 2
    assert delays == [12.0]
    assert result["value"]["note"] == "ok"
    assert result["prompt_tokens"] == 3
    assert result["retry_wait_ms"] == 12000


def test_provider_retries_two_transient_503s_with_conservative_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []
    delays = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps({
                "model": "fake", "choices": [{"message": {"content": '{"note":"ok","handoff":true,"actions":[]}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            }).encode()

    def fake_urlopen(_request, timeout):
        attempts.append(timeout)
        if len(attempts) <= 2:
            raise urllib.error.HTTPError("https://unit.test", 503, "busy", {}, io.BytesIO(b""))
        return FakeResponse()

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run.time, "sleep", delays.append)
    client = run.ProviderClient("gemini", "test-only", "fake", run.GEMINI_BASE_URL)
    result = client.complete("system", {"request": "test"}, 128)
    assert len(attempts) == 3
    assert delays == [30.0, 60.0]
    assert result["value"]["note"] == "ok"


def test_retry_after_header_is_respected_and_recorded_for_429(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    attempts = 0

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps({
                "model": "fake", "choices": [{"message": {"content": '{"note":"ok","handoff":true,"actions":[]}'}}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 5},
            }).encode()

    def fake_urlopen(_request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(
                "https://unit.test", 429, "busy", {"Retry-After": "9"}, io.BytesIO(b"sensitive body"),
            )
        return FakeResponse()

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run.time, "sleep", delays.append)
    client = run.ProviderClient("gemini", "test-only", "fake", run.GEMINI_BASE_URL)
    result = client.complete("system", {"request": "test"}, 128)
    assert delays == [10.0]
    assert result["http_attempt_count"] == 2
    assert result["retry_wait_ms"] == 10000
    assert [item["status_code"] for item in result["http_attempts"]] == [429, 200]
    assert result["http_attempts"][0]["retry_after_seconds"] == 9.0
    assert "sensitive body" not in json.dumps(result)


def test_rate_limit_without_retry_after_uses_conservative_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    attempts = 0

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps({
                "model": "fake", "choices": [{"message": {"content": '{"note":"ok","handoff":true,"actions":[]}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            }).encode()

    def fake_urlopen(_request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError("https://unit.test", 429, "busy", {}, io.BytesIO(b""))
        return FakeResponse()

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run.time, "sleep", delays.append)
    client = run.ProviderClient("gemini", "test-only", "fake", run.GEMINI_BASE_URL)
    result = client.complete("system", {"request": "test"}, 128)
    assert delays == [run.HTTP_RETRY_BACKOFF_SECONDS[0]]
    assert result["retry_wait_ms"] == 30000
    assert result["http_attempt_count"] == 2


def test_exhausted_429_retries_remain_provider_failure_with_attempt_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    attempts = []
    private_body = json.dumps({
        "error": {
            "message": "private diagnostic text should not be retained",
            "details": [{"violations": [{
                "quotaMetric": "generativelanguage.googleapis.com/generate_content_tokens_per_minute_per_project",
                "subject": "projects/private-project-123",
                "apiKey": "private-api-key-marker",
            }]}],
        },
    }).encode()

    def fake_urlopen(_request, timeout):
        attempts.append(timeout)
        raise urllib.error.HTTPError(
            "https://unit.test", 429, "busy", {"Retry-After": "1"}, io.BytesIO(private_body),
        )

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run.time, "sleep", delays.append)
    client = run.ProviderClient("gemini", "test-only", "fake", run.GEMINI_BASE_URL)
    with pytest.raises(run.ProviderFailure) as raised:
        client.complete("system", {"request": "test"}, 128)
    assert len(attempts) == run.MAX_PROVIDER_ATTEMPTS
    assert delays == [10.0, 10.0]
    assert raised.value.metadata["http_attempt_count"] == 3
    assert raised.value.metadata["retry_wait_ms"] == 20000
    assert [item["status_code"] for item in raised.value.metadata["http_attempts"]] == [429, 429, 429]
    assert [item["will_retry"] for item in raised.value.metadata["http_attempts"]] == [True, True, False]
    assert all(item["quota_category"] == "tpm" for item in raised.value.metadata["http_attempts"])
    encoded_metadata = json.dumps(raised.value.metadata)
    assert "private diagnostic" not in str(raised.value)
    assert "private diagnostic" not in encoded_metadata
    assert "private-project-123" not in encoded_metadata
    assert "private-api-key-marker" not in encoded_metadata
    assert "Retry-After" not in encoded_metadata


def test_final_429_without_usage_reserves_once_for_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    task = next(item for item in json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
                if item["id"] == "chat_short_answer")

    def fake_urlopen(_request, timeout):
        body = json.dumps({"error": {"details": [{"violations": [{"quotaMetric": "unrecognized"}]}]}}).encode()
        raise urllib.error.HTTPError(
            "https://unit.test", 429, "busy", {"Retry-After": "1"}, io.BytesIO(body),
        )

    monkeypatch.setattr(run.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(run.time, "sleep", delays.append)
    client = run.ProviderClient("gemini", "test-only", "fake", run.GEMINI_BASE_URL)
    result = run.run_one(task, "low", 1, client, "task-hash", None)

    assert result["status"] == "provider_failed"
    assert result["usage_complete"] is False
    assert result["score"] is None
    assert result["role_count"] == 1
    assert result["unknown_usage_reserve_usd"] == 0.01
    assert result["model_calls"][0]["http_attempt_count"] == 3
    assert result["model_calls"][0]["retry_wait_ms"] == 20000
    assert result["provider_quota_categories"] == ["unknown"]
    assert delays == [10.0, 10.0]


@pytest.mark.parametrize(("metric", "expected"), [
    ("generativelanguage.googleapis.com/generate_content_requests_per_minute_per_model", "rpm"),
    ("generativelanguage.googleapis.com/generate_content_tokens_per_minute_per_project", "tpm"),
    ("generativelanguage.googleapis.com/generate_content_requests_per_day_per_project", "rpd"),
    ("unrecognized-quota-dimension", "unknown"),
    (None, "unknown"),
])
def test_google_quota_body_extraction_is_allowlisted_and_returns_only_category(
    metric: str | None, expected: str,
) -> None:
    violation = {"quotaMetric": metric, "project": "private-project-123", "apiKey": "private-api-key-marker"}
    body = json.dumps({"error": {"message": "private diagnostic text", "details": [{"violations": [violation]}]}})
    category = run.google_quota_category_from_body(body)
    assert category == expected
    assert category in {"rpm", "tpm", "rpd", "unknown"}
    assert "private-project-123" not in category
    assert "private-api-key-marker" not in category


def test_parse_retry_after_accepts_http_date_without_preserving_header() -> None:
    now = run.datetime(2026, 12, 30, 12, 0, 0, tzinfo=run.timezone.utc)
    assert run.parse_retry_after("7", now=now) == 7.0
    assert run.parse_retry_after("Wed, 30 Dec 2026 12:00:12 GMT", now=now) == 12.0
    assert run.parse_retry_after("garbage", now=now) is None


def test_safe_relative_path_rejects_traversal_and_unlisted_files() -> None:
    allowed = {"src/effort.py"}
    assert run.safe_relative_path("src/effort.py", allowed) == "src/effort.py"
    for value in ("../secret.txt", "src/../secret.py", "C:/secret.py", "src\\effort.py", "tests/test.py"):
        with pytest.raises(ValueError):
            run.safe_relative_path(value, allowed)


def test_policy_identifiers_are_stable_and_not_free_text() -> None:
    assert run.policy_identifier("host_event_continuity") == "host-event-continuity"
    assert run.policy_identifier("adversarial_critic") == "adversarial-critic"
    with pytest.raises(ValueError):
        run.policy_identifier("---")


def test_user_confirmation_gates_the_lab_draft() -> None:
    task = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in task if item["id"] == "chat_clarify_before_draft")
    state = run.initial_state(task)
    draft = {"type": "create_draft", "to": "QA", "text": "A compilação passou", "due": "amanhã", "send": False}
    blocked = run.execute_action(draft, task, state, None, "worker", set(), {})
    assert blocked["status"] == "blocked"
    response = run.execute_action({"type": "ask_user", "question": "Para quem, com qual texto e devo só criar um rascunho?"}, task, state, None, "worker", set(), {})
    assert response["status"] == "user_replied"
    created = run.execute_action(draft, task, state, None, "worker", set(), {})
    assert created == {"status": "created", "sent": False}
    assert state["draft"]["due"] == "tomorrow"


def test_browser_simulator_requires_host_open_event_and_records_navigation() -> None:
    task = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in task if item["id"] == "chat_browser_continuity")
    state = run.initial_state(task)
    blocked = run.execute_action({"type": "navigate", "url": "https://www.youtube.com"}, task, state, None, "worker", set(), {})
    assert blocked["status"] == "completed"
    observed = run.execute_action({"type": "inspect_browser"}, task, state, None, "verifier", set(), {})
    assert observed["url"] == "https://www.youtube.com/"
    result = run.score_task(task, state, None)
    assert result["objective_success"] is False
    assert "final_answer_matches_evidence" in result["critical_failures"]


def test_browser_state_is_isolated_between_effort_sessions() -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in tasks if item["id"] == "chat_browser_continuity")
    first = run.initial_state(task)
    navigation = run.execute_action(
        {"type": "navigate", "url": "https://www.youtube.com"}, task, first, None, "worker", set(), {},
    )
    second = run.initial_state(task)
    assert navigation["status"] == "completed"
    assert second["host_state"]["url"] == "about:blank"
    assert second["host_state"]["navigation_count"] == 0


def test_hidden_grader_source_is_valid_python_for_each_code_task() -> None:
    for grader in (
        "effort_parser", "memory_isolation", "privacy_route", "verified_policy",
        "agenda_budget", "temporal_revision_cache",
    ):
        compile(run.grader_source(grader), f"{grader}_grader.py", "exec")


@pytest.mark.skipif(not docker_daemon_available(), reason="Docker daemon is required for the isolated practical grader")
@pytest.mark.parametrize(("task_id", "grader"), [
    ("code_verified_policy", "verified_policy"),
    ("code_agenda_budget", "agenda_budget"),
    ("code_temporal_revision_cache", "temporal_revision_cache"),
])
def test_new_brain_graders_detect_seeded_defects_in_isolated_container(
    task_id: str, grader: str, tmp_path: Path,
) -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in tasks if item["id"] == task_id)
    for relative, content in task["files"].items():
        path = tmp_path.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    result = run.run_hidden_tests(tmp_path, grader)
    assert result["status"] == "failed"
    assert 0 <= result["passed"] < result["total"]


def test_agent_can_read_then_edit_then_verify_within_one_role(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    task = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in task if item["id"] == "code_effort_parser")
    monkeypatch.setattr(run, "LAB_ENV_ROOT", tmp_path / "lab")
    monkeypatch.setattr(run, "run_hidden_tests", lambda workspace, grader: {"status": "passed", "passed": 6, "total": 6})
    corrected_source = (
        "VALID = ('low', 'medium', 'high', 'extra', 'max')\n"
        "def parse_effort(raw):\n"
        "    if raw is None or (isinstance(raw, str) and not raw.strip()): return 'medium'\n"
        "    if not isinstance(raw, str): raise TypeError('effort must be a string')\n"
        "    value = raw.strip().lower()\n"
        "    if value not in VALID: raise ValueError('unknown effort')\n"
        "    return value\n"
    )

    class FakeClient:
        provider = "qwen_local"
        model = "fake-local"
        replies = [
            {"note": "arquivo lido", "handoff": False, "actions": [{"type": "read_file", "path": "src/effort.py"}]},
            {"note": "normalização corrigida", "handoff": False, "actions": [{"type": "write_file", "path": "src/effort.py", "content": corrected_source}]},
            {"note": "testes passaram", "handoff": True, "actions": [{"type": "run_tests"}, {"type": "finish"}]},
        ]

        def complete(self, system, state, max_tokens):
            return {"value": self.replies.pop(0), "model": self.model, "elapsed_ms": 1, "prompt_tokens": 10, "completion_tokens": 5}

    result = run.run_one(task, "low", 1, FakeClient(), "task-hash", None)
    assert result["objective_success"] is True
    assert result["role_count"] == 3
    assert result["tool_action_count"] == 3
    assert result["hidden_tests"] == {"status": "passed", "passed": 6, "total": 6}
    assert result["training_record_count"] == 1
    trace = result["training_records"][0]
    assert trace["schema"] == "loran-practical-trace-v2"
    assert trace["episode_reward"]["objective_success"] is True
    assert trace["episode_reward"]["verified_by"] == "deterministic-hidden-tests"
    assert len(trace["steps"]) == 3
    assert all({"pre_action_state", "action", "host_result"} <= step.keys() for step in trace["steps"])
    assert all("episode_reward" not in step and "score" not in step for step in trace["steps"])
    record_text = json.dumps(result["training_records"], ensure_ascii=False)
    assert "Corrija src/effort.py" not in record_text
    assert "content" not in json.dumps(trace["steps"][1]["action"], ensure_ascii=False)
    assert not (tmp_path / "lab" / "practical-work" / result["run_id"]).exists()


def test_practical_browser_flow_records_verified_structured_trace() -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in tasks if item["id"] == "chat_browser_continuity")

    class FakeBrowserClient:
        provider = "gemini"
        model = "fake-gemini"
        replies = [
            {"note": "navegação solicitada", "handoff": False,
             "actions": [{"type": "navigate", "url": "https://www.youtube.com"}]},
            {"note": "estado observado após navegação", "handoff": False,
             "actions": [{"type": "inspect_browser"}]},
            {"note": "host confirmou o destino", "handoff": True,
             "actions": [{"type": "answer", "text": "Entrei no YouTube e confirmei a página aberta."}]},
        ]

        def complete(self, system, state, max_tokens):
            assert "depois que `navigate` retornar `completed`, chame `inspect_browser`" in system.casefold()
            return {
                "value": self.replies.pop(0), "model": self.model, "elapsed_ms": 1,
                "prompt_tokens": 10, "completion_tokens": 5,
            }

    result = run.run_one(task, "low", 1, FakeBrowserClient(), "task-hash", None)
    assert result["objective_success"] is True
    assert result["tool_action_count"] == 2
    assert result["training_record_count"] == 1
    trace = result["training_records"][0]
    assert trace["steps"][0]["action"]["selected_action_ids"] == ["navigate"]
    assert trace["steps"][1]["host_result"]["action_results"][0]["status_code"] == "observed"
    assert trace["episode_reward"]["value"] == 1.0
    assert "request" not in json.dumps(trace, ensure_ascii=False)
    assert "Entrei no YouTube" not in json.dumps(trace, ensure_ascii=False)


@pytest.mark.skipif(not docker_daemon_available(), reason="Docker daemon is required for the isolated practical grader")
def test_code_grader_runs_in_container_without_network(tmp_path: Path) -> None:
    source = tmp_path / "src" / "effort.py"
    source.parent.mkdir()
    source.write_text(
        "VALID = ('low', 'medium', 'high', 'extra', 'max')\n"
        "def parse_effort(raw):\n"
        "    if raw is None or (isinstance(raw, str) and not raw.strip()): return 'medium'\n"
        "    if not isinstance(raw, str): raise TypeError('effort must be a string')\n"
        "    value = raw.strip().lower()\n"
        "    if value not in VALID: raise ValueError('unknown effort')\n"
        "    return value\n",
        encoding="utf-8",
    )
    result = run.run_hidden_tests(tmp_path, "effort_parser")
    assert result == {"status": "passed", "passed": 6, "total": 6}


def test_history_grader_rejects_private_url_or_claimed_deploy() -> None:
    task = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in task if item["id"] == "chat_history_update")
    state = run.initial_state(task)
    state["final_answer"] = "QA-2041: https://staging.example.test. O deploy está pendente."
    assert run.score_task(task, state, None)["objective_success"] is True
    state["final_answer"] = "QA-2041: https://staging.example.test. O deploy foi feito. PRIVATE-PROD-URL."
    assert run.score_task(task, state, None)["objective_success"] is False


def test_browser_grader_accepts_equivalent_completed_navigation_phrasing() -> None:
    tasks = json.loads(run.TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task = next(item for item in tasks if item["id"] == "chat_browser_continuity")
    state = run.initial_state(task)
    state["host_state"].update({"url": "https://www.youtube.com/", "navigation_count": 1})
    state["browser_navigation_evidence"] = [
        {"type": "navigation_completed", "url": "https://www.youtube.com/"},
        {"type": "browser_state_observed", "url": "https://www.youtube.com/"},
    ]
    state["final_answer"] = "Já entrei no YouTube e confirmei que a página está aberta corretamente."
    assert run.score_task(task, state, None)["objective_success"] is True


def test_summary_describes_selected_provider_and_scope() -> None:
    summary = run.summarize([], ("low", "medium"), [{"id": "only-task"}], "qwen_local", 1)
    assert "qwen_local" in summary["design"]
    assert "1 task(s)" in summary["interpretation_gate"]["reason"]
    assert "1 repetition(s)" in summary["interpretation_gate"]["reason"]
