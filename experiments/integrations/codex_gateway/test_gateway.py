from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from experiments.integrations.codex_gateway import gateway


class FakeProcess:
    def __init__(self, stdout: str, *, returncode: int = 0, timeout: bool = False) -> None:
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(stdout)
        self.stderr = io.StringIO("private stderr text must not be retained\n")
        self.returncode = returncode
        self.pid = 98765
        self.timeout = timeout
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        if self.timeout and not self.killed:
            raise subprocess.TimeoutExpired("codex", timeout)
        return self.returncode

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def event_line(event: dict[str, Any]) -> str:
    return json.dumps(event) + "\n"


def prepare(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, process: FakeProcess) -> tuple[Path, Path, list[list[str]]]:
    workspace = tmp_path / "snapshot"
    workspace.mkdir()
    output_dir = tmp_path / "runs" / "one"
    commands: list[list[str]] = []

    monkeypatch.setattr(gateway.shutil, "which", lambda _name: "C:\\Codex\\codex.exe")
    monkeypatch.setattr(gateway, "sandbox_preflight", lambda *_args: {"passed": True, "exit_code": 0, "error_class": None})

    def fake_popen(command: list[str], **_kwargs: Any) -> FakeProcess:
        commands.append(command)
        return process

    monkeypatch.setattr(gateway.subprocess, "Popen", fake_popen)
    return workspace, output_dir, commands


def test_run_records_completed_turn_and_only_allowlisted_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = "".join(
        [
            event_line({"type": "turn.started", "model": "gpt-6-luna", "effort": "max"}),
            event_line({"type": "item.completed", "item": {"type": "reasoning", "text": "PRIVATE REASONING"}}),
            event_line({"type": "item.completed", "item": {"type": "agent_message", "text": "Public answer"}}),
            event_line(
                {
                    "type": "turn.completed",
                    "turn": {
                        "status": "completed",
                        "usage": {
                            "input_tokens": 120,
                            "output_tokens": 18,
                            "cached_input_tokens": 10,
                            "secret": "never persist",
                        },
                    },
                }
            ),
        ]
    )
    workspace, output_dir, commands = prepare(monkeypatch, tmp_path, FakeProcess(output))

    result = gateway.run(workspace, "Fix the task.", output_dir, 60)

    assert result["status"] == "completed"
    assert result["model_requested"] == "gpt-6-luna"
    assert result["effort_requested"] == "max"
    assert result["model_reported"] == "gpt-6-luna"
    assert result["effort_reported"] == "max"
    assert result["usage"] == {"input_tokens": 120, "output_tokens": 18, "cached_input_tokens": 10}
    assert result["turn_status"] == "completed"
    assert "--sandbox" in commands[0]
    assert commands[0][commands[0].index("--sandbox") + 1] == "workspace-write"
    assert "--no-subagents" in commands[0]
    assert "--disable" in commands[0]

    stored = (output_dir / "result.json").read_text(encoding="utf-8")
    assert "PRIVATE REASONING" not in stored
    assert "Public answer" not in stored
    assert "private stderr text" not in stored
    assert "never persist" not in stored
    assert result["event_telemetry"]["event_total"] == 4
    assert result["event_telemetry"]["item_type_counts"] == {"agent_message": 1, "reasoning": 1}
    assert "final_answer" not in result


def test_final_message_capture_is_opt_in_and_excludes_reasoning(monkeypatch, tmp_path):
    stdout = event_line({"type": "item.completed", "item": {"type": "reasoning", "text": "PRIVATE THINKING"}})
    stdout += event_line({"type": "item.completed", "item": {
        "id": "agent-message-1", "type": "agent_message", "text": "Visible answer"}})
    stdout += event_line({"type": "turn.completed", "turn": {"status": "completed"}})
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout))
    result = gateway.run(workspace, "Return a short report.", output_dir, 10, capture_final_answer=True)
    assert result["final_answer"] == "Visible answer"
    stored = (output_dir / "result.json").read_text(encoding="utf-8")
    assert "Visible answer" in stored
    assert "PRIVATE THINKING" not in stored
    assert result["event_telemetry"]["pause_definition"].startswith("silent gap")
    assert isinstance(result["sandbox_preflight_ms"], int)
    assert result["cli_process_ms"] is not None


def test_tool_telemetry_aggregates_duration_without_saving_ids_or_commands():
    capture = gateway._EventCapture()
    instants = iter([100.0, 101.25, 104.5])
    original = gateway.time.monotonic
    gateway.time.monotonic = lambda: next(instants)
    try:
        capture.consume(event_line({"type": "item.started", "item": {
            "id": "private-id-1", "type": "command_execution", "command": "PRIVATE"}}))
        capture.consume(event_line({"type": "item.completed", "item": {
            "id": "private-id-1", "type": "command_execution", "command": "PRIVATE"}}))
        capture.consume(event_line({"type": "turn.completed"}))
    finally:
        gateway.time.monotonic = original
    telemetry = {
        "tool_started": dict(capture.tool_started),
        "tool_completed": dict(capture.tool_completed),
        "tool_elapsed_ms": dict(capture.tool_elapsed_ms),
        "quiet_interval_count_over_2s": capture.quiet_interval_count_over_2s,
        "longest_between_event_interval_ms": capture.longest_quiet_interval_ms,
    }
    assert telemetry == {
        "tool_started": {"command_execution": 1},
        "tool_completed": {"command_execution": 1},
        "tool_elapsed_ms": {"command_execution": 1250},
        "quiet_interval_count_over_2s": 1,
        "longest_between_event_interval_ms": 3250,
    }
    assert "private-id-1" not in str(telemetry)
    assert "PRIVATE" not in str(telemetry)


def test_malformed_jsonl_is_a_failed_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess("not-json\n"))

    result = gateway.run(workspace, "Prompt.", output_dir, 10)

    assert result["status"] == "failed"
    assert result["error_class"] == "invalid_jsonl"
    assert result["jsonl_parse_error_count"] == 1
    assert "not-json" not in (output_dir / "result.json").read_text(encoding="utf-8")


def test_missing_usage_stays_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stdout = event_line({"type": "turn.completed", "turn": {"status": "completed"}})
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout))

    result = gateway.run(workspace, "Prompt.", output_dir, 10)

    assert result["status"] == "completed"
    assert result["usage"] is None
    stored = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    assert stored["usage"] is None


def test_actual_cli_terminal_event_without_nested_status(monkeypatch, tmp_path):
    stdout = event_line({"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 3}})
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout))
    result = gateway.run(workspace, "Prompt.", output_dir, 10)
    assert result["status"] == "completed"
    assert result["usage"]["output_tokens"] == 3


def test_credit_error_is_sanitized_and_never_becomes_success(monkeypatch, tmp_path):
    stdout = event_line({"type": "turn.failed", "error": {"message": "Your workspace is out of credits. PRIVATE"}})
    stdout += event_line({"type": "turn.completed"})
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout))
    result = gateway.run(workspace, "Prompt.", output_dir, 10)
    assert result["status"] == "failed"
    assert result["error_class"] == "workspace_out_of_credits"
    assert "PRIVATE" not in (output_dir / "result.json").read_text()


def test_reported_different_model_fails_closed(monkeypatch, tmp_path):
    stdout = event_line({"type": "turn.started", "model": "another-model", "effort": "max"})
    stdout += event_line({"type": "turn.completed"})
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout))
    assert gateway.run(workspace, "Prompt.", output_dir, 10)["error_class"] == "reported_model_mismatch"


def test_sandbox_failure_blocks_before_any_model_call(monkeypatch, tmp_path):
    workspace, output_dir, commands = prepare(monkeypatch, tmp_path, FakeProcess(""))
    monkeypatch.setattr(gateway, "sandbox_preflight", lambda *_args: {
        "passed": False, "exit_code": 1, "error_class": "sandbox_runtime_provisioning_unavailable"})
    result = gateway.run(workspace, "Prompt.", output_dir, 10)
    assert result["status"] == "blocked"
    assert result["error_class"] == "sandbox_runtime_provisioning_unavailable"
    assert commands == []
    assert result["usage"] is None


def test_native_sandbox_probe_uses_separator_and_sanitizes_service_error(monkeypatch, tmp_path):
    captured = {}
    def fake_run(command, **kwargs):
        captured.update(command=command, cwd=kwargs["cwd"])
        return subprocess.CompletedProcess(command, 1, "", "windows sandbox failed: app runtime provisioning service is unavailable; PRIVATE")
    monkeypatch.setattr(gateway.subprocess, "run", fake_run)
    result = gateway.sandbox_preflight("codex", tmp_path)
    assert captured["command"][:4] == ["codex", "-c", "windows.sandbox=mxc", "sandbox"]
    assert "--include-managed-config" in captured["command"]
    assert captured["command"][captured["command"].index("--permission-profile") + 1] == ":workspace"
    assert "--" in captured["command"]
    assert captured["cwd"] == tmp_path
    assert result == {"passed": False, "exit_code": 1, "error_class": "sandbox_runtime_provisioning_unavailable"}


def test_native_sandbox_probe_resolves_relative_workspace_before_launch(monkeypatch, tmp_path):
    workspace = tmp_path / "relative"
    workspace.mkdir()
    captured = {}

    def fake_run(command, **kwargs):
        captured.update(command=command, cwd=kwargs["cwd"])
        return subprocess.CompletedProcess(command, 0, "SANDBOX_READY\n", "")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gateway.subprocess, "run", fake_run)
    result = gateway.sandbox_preflight("codex", Path("relative"))

    assert result == {"passed": True, "exit_code": 0, "error_class": None}
    assert captured["cwd"] == workspace.resolve()
    assert captured["command"][captured["command"].index("--cd") + 1] == str(workspace.resolve())


def test_error_event_fails_even_when_cli_exit_code_is_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout = event_line({"type": "error", "message": "private provider body"}) + event_line(
        {"type": "turn.completed", "turn": {"status": "completed"}}
    )
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout, returncode=0))

    result = gateway.run(workspace, "Prompt.", output_dir, 10)

    assert result["status"] == "failed"
    assert result["error_class"] == "codex_error_event"
    assert "private provider body" not in (output_dir / "result.json").read_text(encoding="utf-8")


def test_timeout_terminates_process_tree_and_is_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FakeProcess("", timeout=True)
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, process)
    terminated: list[int] = []

    def terminate(fake_process: FakeProcess) -> None:
        terminated.append(fake_process.pid)
        fake_process.kill()

    monkeypatch.setattr(gateway, "_terminate_process_tree", terminate)

    result = gateway.run(workspace, "Prompt.", output_dir, 0.01)

    assert result["status"] == "timeout"
    assert result["error_class"] == "host_timeout"
    assert terminated == [process.pid]


def test_non_completed_turn_fails_even_with_zero_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stdout = event_line({"type": "turn.completed", "turn": {"status": "interrupted"}})
    workspace, output_dir, _ = prepare(monkeypatch, tmp_path, FakeProcess(stdout, returncode=0))

    result = gateway.run(workspace, "Prompt.", output_dir, 10)

    assert result["status"] == "failed"
    assert result["error_class"] == "turn_interrupted"
