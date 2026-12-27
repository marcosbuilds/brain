"""Replay saved code-task outputs through the current isolated Docker grader.

The input report is accepted only when its task-set digest matches the current
practical-work task file. Provider status is preserved separately from artifact replay; no prompt,
answer, source contents, credential path, or raw provider data is copied to the
replay artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from braincore.paths import BRAIN_ROOT, LOCAL_ROOT

TASKS_PATH = BRAIN_ROOT / "experiments" / "evaluations" / "practical_work" / "tasks.json"
DEFAULT_INPUT = LOCAL_ROOT / "data" / "brain-lab" / "loran-brain-core-gemini-secondary-rerun3-20261226.json"
SCHEMA = "loran-practical-candidate-replay-v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _files_digest(files: dict[str, str]) -> str:
    items = [
        {"path": name, "content_sha256": _sha256_bytes(content.encode("utf-8"))}
        for name, content in sorted(files.items())
    ]
    return _sha256_bytes(_canonical(items))


def _load_runner():
    runner_path = BRAIN_ROOT / "experiments" / "evaluations" / "practical_work" / "run.py"
    spec = importlib.util.spec_from_file_location("brain_practical_work_run_for_candidate_replay", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load practical-work runner at {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, runner_path


def _candidate_files(task: dict[str, Any], value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != set(task["files"]):
        raise ValueError("candidate files do not exactly match the task snapshot paths")
    files: dict[str, str] = {}
    for name, content in value.items():
        relative = PurePosixPath(name)
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or ":" in name
            or relative.is_absolute()
            or any(part in {"", ".", ".."} for part in relative.parts)
            or not isinstance(content, str)
            or "\x00" in content
        ):
            raise ValueError("candidate contains an unsafe path or non-text file")
        files[name] = content
    return files


def _write_snapshot(root: Path, files: dict[str, str]) -> None:
    for name, content in sorted(files.items()):
        destination = root.joinpath(*PurePosixPath(name).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8", newline="")


def _read_snapshot(root: Path, names: list[str]) -> dict[str, str]:
    return {
        name: root.joinpath(*PurePosixPath(name).parts).read_text(encoding="utf-8")
        for name in sorted(names)
    }


def _receipt_fields(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    status, passed, total = value.get("status"), value.get("passed"), value.get("total")
    if (
        status not in {"passed", "failed"}
        or type(passed) is not int
        or type(total) is not int
        or total <= 0
        or not 0 <= passed <= total
        or (status == "passed") != (passed == total)
    ):
        return None
    return {"status": status, "passed": passed, "total": total}


def replay(input_path: Path, output_root: Path | None = None) -> tuple[Path, dict[str, Any]]:
    source_bytes = input_path.read_bytes()
    source = json.loads(source_bytes)
    task_bytes = TASKS_PATH.read_bytes()
    task_document = json.loads(task_bytes)
    task_digest = _sha256_bytes(task_bytes)
    if source.get("task_set_sha256") != task_digest:
        raise ValueError("source report task-set SHA-256 does not match current tasks.json")
    tasks = {row["id"]: row for row in task_document.get("tasks", []) if row.get("kind") == "code"}
    runner, runner_path = _load_runner()

    source_rows = source.get("runs")
    if not isinstance(source_rows, list):
        raise ValueError("source report does not contain a runs list")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
    if output_root is None:
        output_root = Path(runner.WORKSPACE_ROOT) / "local" / "runtime" / "brain-loran" / "candidate-replay"
    run_dir = output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    rows: list[dict[str, Any]] = []
    for ordinal, original in enumerate(source_rows):
        if not isinstance(original, dict):
            raise ValueError(f"source row {ordinal} is not an object")
        task_id = original.get("task_id")
        task = tasks.get(task_id)
        if task is None or task.get("family") != original.get("task_family"):
            raise ValueError(f"source row {ordinal} does not match a code task and family")
        if original.get("task_set_sha256") != task_digest:
            raise ValueError(f"source row {ordinal} task-set digest does not match the report")

        row: dict[str, Any] = {
            "schema": SCHEMA,
            "replay_run_id": run_id,
            "source_run_id": original.get("run_id"),
            "source_row_position": ordinal,
            "task_id": task_id,
            "task_family": task["family"],
            "source_status": original.get("status"),
            "outcome_target": "candidate_artifact_passes_current_grader",
            "condition_id": original.get("condition_id"),
            "effort_level": original.get("effort_level"),
            "repetition": original.get("repetition"),
            "randomized_block_id": original.get("randomized_block_id"),
            "measured_wall_ms": original.get("wall_ms"),
            "prompt_tokens": original.get("prompt_tokens"),
            "completion_tokens": original.get("completion_tokens"),
            "model_calls": original.get("model_calls"),
            "tool_action_count": original.get("tool_action_count"),
            "provider_retry_wait_ms": original.get("provider_retry_wait_ms"),
            "task_set_sha256": task_digest,
        }
        files = _candidate_files(task, original.get("final_files"))
        candidate_digest = _files_digest(files)
        row["candidate_workspace_sha256"] = candidate_digest
        names = sorted(files)
        with tempfile.TemporaryDirectory(prefix="loran-candidate-replay-") as candidate_dir:
            workspace = Path(candidate_dir).resolve()
            _write_snapshot(workspace, files)
            before = _files_digest(_read_snapshot(workspace, names))
            receipt = runner.run_hidden_tests(workspace, task["grader"])
            after = _files_digest(_read_snapshot(workspace, names))
        validated = _receipt_fields(receipt)
        if before != after:
            validated = None
            replay_status = "workspace_changed_by_grader"
        elif validated is None:
            replay_status = "grader_unavailable_or_invalid_receipt"
        else:
            replay_status = "replayed"

        original_receipt = _receipt_fields(original.get("hidden_tests"))
        replay_match = validated is not None and original_receipt == validated
        row.update({
            "replay_status": replay_status,
            "candidate_id": "candidate." + candidate_digest[:20],
            "workspace_before_grader_sha256": before,
            "workspace_after_grader_sha256": after,
            "workspace_unchanged_by_grader": before == after,
            "receipt": receipt,
            "source_receipt_summary": original_receipt,
            "verified_outcome": None if validated is None else validated["status"] == "passed",
            "receipt_replay_status": (
                "matched" if replay_match else "mismatch" if validated is not None else "unavailable"
            ),
            "receipt_replay_match": replay_match if validated is not None else None,
            "grader": task["grader"],
            "grader_source_sha256": _sha256_bytes(runner.grader_source(task["grader"]).encode("utf-8")),
            "docker_image": runner.DOCKER_IMAGE,
        })
        rows.append(row)

    counts = {
        "pass": sum(row.get("verified_outcome") is True for row in rows),
        "fail": sum(row.get("verified_outcome") is False for row in rows),
        "undefined": sum(row.get("verified_outcome") is None for row in rows),
    }
    replayed = [row for row in rows if row.get("replay_status") == "replayed"]
    grader_unavailable = [row for row in rows if row.get("replay_status") == "grader_unavailable_or_invalid_receipt"]
    manifest = {
        "schema": SCHEMA,
        "run_id": run_id,
        "source_report_sha256": _sha256_bytes(source_bytes),
        "source_report_name": input_path.name,
        "source_task_set_sha256": source.get("task_set_sha256"),
        "task_set_sha256": task_digest,
        "runner_sha256": _sha256_bytes(runner_path.read_bytes()),
        "docker_image": runner.DOCKER_IMAGE,
        "source_rows": len(source_rows),
        "replayed_rows": len(replayed),
        "provider_failed_source_rows": sum(row.get("source_status") == "provider_failed" for row in rows),
        "grader_unavailable_rows": len(grader_unavailable),
        "receipt_replay_matches": sum(row.get("receipt_replay_match") is True for row in replayed),
        "receipt_replay_mismatches": sum(row.get("receipt_replay_match") is False for row in replayed),
        "receipt_replay_unavailable": len(grader_unavailable),
        "outcome_counts": counts,
        "task_families": sorted({row["task_family"] for row in rows}),
        "pilot_only": True,
        "training_eligible": False,
        "claim_limit": "Replayed observed Gemini outputs for three code-task families; no training, adaptation, or cross-family generalization claim.",
        "limitations": [
            "Candidate source outputs were produced by prior Loran/Gemini sessions, not by the neural scorer.",
            "Only three independent task families are present.",
            "A provider-failed source row is regraded only as a saved code artifact; its end-to-end status remains provider_failed.",
            "The replay validates candidate artifacts, not end-to-end operational success or throughput.",
        ],
        "rows_sha256": _sha256_bytes(b"".join(_canonical(row) + b"\n" for row in rows)),
    }
    rows_path = run_dir / "candidate_outcomes.jsonl"
    with rows_path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_canonical(row).decode("utf-8") + "\n")
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return run_dir, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    run_dir, manifest = replay(args.input, args.output_root)
    print(json.dumps({"run_dir": str(run_dir), **manifest}, ensure_ascii=False, indent=2))
    return 0 if manifest["receipt_replay_mismatches"] == 0 and manifest["outcome_counts"]["undefined"] == manifest["grader_unavailable_rows"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
