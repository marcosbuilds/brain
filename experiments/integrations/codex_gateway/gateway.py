"""Run one bounded Codex CLI task and persist allowlisted run metadata."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

MODEL_ID = "gpt-6-luna"
REASONING_EFFORT = "max"
SANDBOX = "workspace-write"
WINDOWS_SANDBOX = "mxc"
RESULT_FILENAME = "result.json"
RESULT_SCHEMA = "loran-codex-gateway-run-v2"

_TURN_EVENT_TYPES = {"turn.completed", "turn.failed", "turn.interrupted"}
_SAFE_STATUSES = {
    "completed",
    "failed",
    "interrupted",
    "in_progress",
    "running",
    "waiting_for_approval",
    "cancelled",
    "error",
}
_SAFE_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


class _EventCapture:
    """Keep only safe metadata while consuming Codex's JSONL stream."""

    def __init__(self) -> None:
        self.jsonl_parse_error_count = 0
        self.turn_completed = False
        self.turn_status: str | None = None
        self.error_event = False
        self.failure_class: str | None = None
        self.model_reported: str | None = None
        self.effort_reported: str | None = None
        self.usage: dict[str, int] | None = None
        self.event_total = 0
        self.event_type_counts: Counter[str] = Counter()
        self.item_type_counts: Counter[str] = Counter()
        self.tool_started: Counter[str] = Counter()
        self.tool_completed: Counter[str] = Counter()
        self.tool_elapsed_ms: Counter[str] = Counter()
        self._open_items: dict[str, tuple[str, float]] = {}
        self._previous_event_at: float | None = None
        self.first_event_at: float | None = None
        self.last_event_at: float | None = None
        self.longest_quiet_interval_ms = 0
        self.quiet_interval_count_over_2s = 0
        self.final_answer: str | None = None
        self.final_answer_truncated = False

    def read(self, stream: TextIO) -> None:
        try:
            for line in stream:
                self.consume(line)
        except (OSError, UnicodeError):
            self.jsonl_parse_error_count += 1

    def consume(self, line: str) -> None:
        if not line.strip():
            return
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            self.jsonl_parse_error_count += 1
            return
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            self.jsonl_parse_error_count += 1
            return

        event_type = event["type"].replace("/", ".").lower()
        now = time.monotonic()
        self.event_total += 1
        safe_event_type = event_type if event_type in {
            "thread.started", "turn.started", "turn.completed", "turn.failed", "turn.interrupted",
            "item.started", "item.updated", "item.completed", "turn.diff.updated", "error",
            "rate_limits.updated", "stream.error",
        } else "other"
        self.event_type_counts[safe_event_type] += 1
        if self.first_event_at is None:
            self.first_event_at = now
        if self._previous_event_at is not None:
            gap_ms = max(0, round((now - self._previous_event_at) * 1000))
            self.longest_quiet_interval_ms = max(self.longest_quiet_interval_ms, gap_ms)
            self.quiet_interval_count_over_2s += int(gap_ms >= 2000)
        self._previous_event_at = now
        self.last_event_at = now

        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        raw_item_type = item.get("type")
        item_type = raw_item_type if isinstance(raw_item_type, str) else "unknown"
        safe_item_type = item_type if item_type in {
            "command_execution", "file_change", "mcp_tool_call", "web_search", "function_call",
            "agent_message", "reasoning", "plan_update", "other",
        } else "other"
        if event_type in {"item.started", "item.updated", "item.completed"}:
            self.item_type_counts[safe_item_type] += 1
        item_id = item.get("id")
        if (isinstance(item_id, str) and len(item_id) <= 256
                and safe_item_type in {"command_execution", "file_change", "mcp_tool_call", "web_search", "function_call"}):
            if event_type == "item.started" and len(self._open_items) < 512:
                self._open_items[item_id] = (safe_item_type, now)
                self.tool_started[safe_item_type] += 1
            elif event_type == "item.completed":
                opened = self._open_items.pop(item_id, None)
                if opened and opened[0] == safe_item_type:
                    self.tool_completed[safe_item_type] += 1
                    self.tool_elapsed_ms[safe_item_type] += max(0, round((now - opened[1]) * 1000))
        if (event_type == "item.completed" and safe_item_type == "agent_message"
                and isinstance(item.get("text"), str)):
            text = item["text"]
            self.final_answer_truncated = len(text) > 12000
            self.final_answer = text[-12000:]

        if event_type in {"error", "turn.failed", "turn.interrupted"}:
            self.error_event = True
            # Classify a few operational failures without retaining error prose.
            error = event.get("error")
            message = event.get("message", "")
            if isinstance(error, dict):
                message = error.get("message", message)
            if isinstance(message, str):
                lowered = message.lower()
                if "out of credits" in lowered or "insufficient_quota" in lowered:
                    self.failure_class = "workspace_out_of_credits"
                elif "rate limit" in lowered or "too many requests" in lowered:
                    self.failure_class = "rate_limited"
                elif "unauthorized" in lowered or "authentication" in lowered:
                    self.failure_class = "authentication_failed"

        turn = event.get("turn") if isinstance(event.get("turn"), dict) else {}
        for source in (event, turn):
            if self.model_reported is None:
                model = source.get("model")
                if isinstance(model, str) and _MODEL_ID_RE.fullmatch(model):
                    self.model_reported = model
            if self.effort_reported is None:
                effort = source.get("effort")
                if isinstance(effort, str) and effort.lower() in _SAFE_EFFORTS:
                    self.effort_reported = effort.lower()

        if event_type in _TURN_EVENT_TYPES:
            self.turn_completed = event_type == "turn.completed"
            status = turn.get("status") if isinstance(turn.get("status"), str) else event.get("status")
            # CLI JSONL uses a terminal event type without a nested status.
            if status is None:
                status = event_type.removeprefix("turn.")
            self.turn_status = status if status in _SAFE_STATUSES else "unknown"
            usage_obj = event.get("usage") if isinstance(event.get("usage"), dict) else turn.get("usage")
            self.usage = _allowlisted_usage(usage_obj)


def _allowlisted_usage(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    aliases = {
        "input_tokens": ("input_tokens", "inputTokenCount", "prompt_tokens"),
        "output_tokens": ("output_tokens", "outputTokenCount", "completion_tokens"),
        "total_tokens": ("total_tokens", "totalTokenCount"),
        "cached_input_tokens": ("cached_input_tokens", "cachedInputTokenCount"),
    }
    safe: dict[str, int] = {}
    for target, keys in aliases.items():
        for key in keys:
            count = value.get(key)
            if type(count) is int and count >= 0:
                safe[target] = count
                break
    return safe or None


def _drain(stream: TextIO) -> None:
    """Read a stream without retaining its contents."""
    try:
        for _line in stream:
            pass
    except (OSError, UnicodeError):
        pass


def _send_prompt(stream: TextIO, prompt: str) -> None:
    try:
        stream.write(prompt)
        if not prompt.endswith("\n"):
            stream.write("\n")
        stream.flush()
    except (BrokenPipeError, OSError, UnicodeError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Stop the specific Codex process and descendants after a host timeout."""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            try:
                process.kill()
            except OSError:
                pass
    try:
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _result_status(
    *,
    timed_out: bool,
    launch_error: bool,
    exit_code: int | None,
    capture: _EventCapture,
) -> tuple[str, str | None]:
    if timed_out:
        return "timeout", "host_timeout"
    if launch_error:
        return "failed", "process_launch_error"
    if capture.error_event:
        return "failed", capture.failure_class or "codex_error_event"
    if capture.model_reported is not None and capture.model_reported != MODEL_ID:
        return "failed", "reported_model_mismatch"
    if capture.effort_reported is not None and capture.effort_reported != REASONING_EFFORT:
        return "failed", "reported_effort_mismatch"
    if capture.jsonl_parse_error_count:
        return "failed", "invalid_jsonl"
    if exit_code != 0:
        return "failed", "process_exit"
    if not capture.turn_completed:
        return "failed", "missing_turn_completion"
    if capture.turn_status != "completed":
        return "failed", f"turn_{capture.turn_status or 'unknown'}"
    return "completed", None


def sandbox_preflight(cli_path: str, workspace: Path) -> dict[str, Any]:
    """Verify a real sandboxed write before spending a model turn.

    Never retry with broader permissions or an unsandboxed execution mode.
    """
    try:
        workspace = Path(workspace).expanduser().resolve(strict=True)
    except OSError:
        return {"passed": False, "exit_code": None, "error_class": "sandbox_workspace_unavailable"}
    if not workspace.is_dir():
        return {"passed": False, "exit_code": None, "error_class": "sandbox_workspace_unavailable"}

    probe_name = ".loran-sandbox-probe-" + uuid.uuid4().hex
    probe = workspace / probe_name
    code = ("from pathlib import Path; p=Path(" + repr(probe_name) + "); "
            "p.write_text('READY', encoding='utf-8'); "
            "assert p.read_text(encoding='utf-8') == 'READY'; p.unlink(); print('SANDBOX_READY')")
    try:
        completed = subprocess.run(
            [cli_path, "-c", "windows.sandbox=" + WINDOWS_SANDBOX,
             "sandbox", "--include-managed-config", "--permission-profile", ":workspace",
             "--cd", str(workspace), "--", sys.executable, "-c", code],
            cwd=workspace,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        valid = completed.returncode == 0 and completed.stdout.strip() == "SANDBOX_READY" and not probe.exists()
        error_class = None if valid else "sandbox_preflight_failed"
        if "app runtime provisioning service is unavailable" in completed.stderr.lower():
            error_class = "sandbox_runtime_provisioning_unavailable"
        return {"passed": valid, "exit_code": completed.returncode, "error_class": error_class}
    except subprocess.TimeoutExpired:
        return {"passed": False, "exit_code": None, "error_class": "sandbox_preflight_timeout"}
    except OSError:
        return {"passed": False, "exit_code": None, "error_class": "sandbox_preflight_unavailable"}
    finally:
        # Only our exact newly-created probe name, never a recursive cleanup.
        if probe.is_file() and not probe.is_symlink():
            probe.unlink()


def run(
    workspace: str | Path,
    prompt: str,
    output_dir: str | Path,
    timeout_seconds: float,
    *,
    capture_final_answer: bool = False,
) -> dict[str, Any]:
    """Run GPT-6 Luna at max effort in one writable project snapshot.

    The prompt is sent through stdin. Raw stdout/stderr, tool output, and
    reasoning events are consumed in memory and discarded; result.json contains
    only run status, requested/reported model settings, and allowlisted usage.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("timeout_seconds must be a positive finite number")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be a positive finite number")

    workspace_path = Path(workspace).expanduser().resolve(strict=True)
    if not workspace_path.is_dir():
        raise ValueError("workspace must be an existing directory")
    output_path = Path(output_dir).expanduser().resolve()
    try:
        output_path.relative_to(workspace_path)
    except ValueError:
        pass
    else:
        raise ValueError("output_dir must be outside the writable workspace")

    output_path.mkdir(parents=True, exist_ok=True)
    result_path = output_path / RESULT_FILENAME
    if result_path.exists():
        raise FileExistsError("result.json already exists; choose a fresh output directory")

    cli_path = shutil.which("codex")
    capture = _EventCapture()
    started = time.monotonic()
    preflight_started = time.monotonic()
    process: subprocess.Popen[str] | None = None
    timed_out = False
    launch_error = cli_path is None
    preflight = sandbox_preflight(cli_path, workspace_path) if cli_path else {
        "passed": False, "exit_code": None, "error_class": "process_launch_error"}
    preflight_ms = round((time.monotonic() - preflight_started) * 1000)
    process_started: float | None = None
    process_finished: float | None = None

    if cli_path is not None and preflight["passed"]:
        command = [
            cli_path,
            "-c",
            "windows.sandbox=" + WINDOWS_SANDBOX,
            "--ask-for-approval",
            "never",
            "--disable",
            "multi_agent",
            "--disable",
            "multi_agent_v2",
            "--disable",
            "plugins",
            "--disable",
            "remote_plugin",
            "exec",
            "--json",
            "--model",
            MODEL_ID,
            "--effort",
            REASONING_EFFORT,
            "--sandbox",
            SANDBOX,
            "--no-subagents",
            "--no-read-memories",
            "--ignore-user-config",
            "--ephemeral",
            "--reasoning-summary",
            "none",
            "--web-search",
            "disabled",
            "--skip-git-repo-check",
            "--cd",
            str(workspace_path),
            "-",
        ]
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError:
            launch_error = True
        else:
            process_started = time.monotonic()
            assert process.stdin is not None
            assert process.stdout is not None
            assert process.stderr is not None
            threads = [
                threading.Thread(target=capture.read, args=(process.stdout,), daemon=True),
                threading.Thread(target=_drain, args=(process.stderr,), daemon=True),
                threading.Thread(target=_send_prompt, args=(process.stdin, prompt), daemon=True),
            ]
            for thread in threads:
                thread.start()
            try:
                process.wait(timeout=float(timeout_seconds))
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_tree(process)
            process_finished = time.monotonic()
            for thread in threads:
                thread.join(timeout=5)

    exit_code = process.returncode if process is not None else None
    status, error_class = _result_status(
        timed_out=timed_out,
        launch_error=launch_error,
        exit_code=exit_code,
        capture=capture,
    )
    if not preflight["passed"]:
        status, error_class = "blocked", preflight["error_class"]
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "status": status,
        "error_class": error_class,
        "sandbox_preflight": preflight,
        "model_requested": MODEL_ID,
        "effort_requested": REASONING_EFFORT,
        "model_reported": capture.model_reported,
        "effort_reported": capture.effort_reported,
        "sandbox": SANDBOX,
        "windows_sandbox": WINDOWS_SANDBOX,
        "subagents": "disabled",
        "plugins": "disabled",
        "session": "ephemeral",
        "workspace": str(workspace_path),
        "timeout_seconds": float(timeout_seconds),
        "wall_ms": round((time.monotonic() - started) * 1000),
        "sandbox_preflight_ms": preflight_ms,
        "cli_process_ms": round((process_finished - process_started) * 1000)
        if process_started is not None and process_finished is not None else None,
        "event_telemetry": {
            "event_total": capture.event_total,
            "event_type_counts": dict(sorted(capture.event_type_counts.items())),
            "item_type_counts": dict(sorted(capture.item_type_counts.items())),
            "tool_started": dict(sorted(capture.tool_started.items())),
            "tool_completed": dict(sorted(capture.tool_completed.items())),
            "tool_elapsed_ms": dict(sorted(capture.tool_elapsed_ms.items())),
            "first_event_ms_from_capture_start": round((capture.first_event_at - started) * 1000)
            if capture.first_event_at is not None else None,
            "event_stream_span_ms": round((capture.last_event_at - capture.first_event_at) * 1000)
            if capture.first_event_at is not None and capture.last_event_at is not None else None,
            "quiet_interval_count_over_2s": capture.quiet_interval_count_over_2s,
            "longest_between_event_interval_ms": capture.longest_quiet_interval_ms,
            "pause_definition": "silent gap between delivered JSONL events; not a measure of private reasoning",
        },
        "exit_code": exit_code,
        "turn_status": capture.turn_status,
        "usage": capture.usage,
        "jsonl_parse_error_count": capture.jsonl_parse_error_count,
    }
    if capture_final_answer:
        result["final_answer"] = capture.final_answer
        result["final_answer_truncated"] = capture.final_answer_truncated
    with result_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    result["result_path"] = str(result_path)
    return result


__all__ = ["EFFORT", "MODEL_ID", "REASONING_EFFORT", "SANDBOX", "run"]

# Compatibility alias for callers that name the effort value directly.
EFFORT = REASONING_EFFORT
