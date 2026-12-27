"""Collect a controlled, local Docker-graded counterfactual pilot.

This is a harness/receipt pilot for one parser task family. Candidate outcomes
come only from the existing independent Docker grader. The rows are not a
training dataset and do not support claims about generalization or Loran.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from braincore.paths import BRAIN_ROOT

TASKS_PATH = BRAIN_ROOT / "experiments" / "evaluations" / "practical_work" / "tasks.json"
PILOT_SCHEMA = "loran-local-counterfactual-pilot-v1"
TASK_ID = "code_effort_parser"
RANDOMIZATION_SEED = 913_771

# Candidate variants are explicit code artifacts. No outcome field is defined
# here; pass/fail is read from the independent Docker grader for each variant.
_FIXED_VARIANTS: dict[str, str] = {
    "strip_only": '''VALID = ('low', 'medium', 'high', 'extra', 'max')

def parse_effort(raw):
    if raw is None:
        return 'medium'
    if not isinstance(raw, str):
        raise TypeError('effort must be a string')
    value = raw.strip().lower()
    if value not in VALID:
        raise ValueError('unknown effort')
    return value
''',
    "strip_and_empty_default": '''VALID = ('low', 'medium', 'high', 'extra', 'max')

def parse_effort(raw):
    if raw is None:
        return 'medium'
    if not isinstance(raw, str):
        raise TypeError('effort must be a string')
    value = raw.strip().lower()
    if not value:
        return 'medium'
    if value not in VALID:
        raise ValueError('unknown effort')
    return value
''',
    "empty_check_before_type": '''VALID = ('low', 'medium', 'high', 'extra', 'max')

def parse_effort(raw):
    if raw is None or not raw.strip():
        return 'medium'
    if not isinstance(raw, str):
        raise TypeError('effort must be a string')
    value = raw.strip().lower()
    if value not in VALID:
        raise ValueError('unknown effort')
    return value
''',
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_map_digest(files: dict[str, str]) -> str:
    payload = [{"path": path, "content_sha256": _sha256_bytes(content.encode("utf-8"))}
               for path, content in sorted(files.items())]
    return _sha256_bytes(_canonical(payload))


def _load_runner():
    runner_path = BRAIN_ROOT / "experiments" / "evaluations" / "practical_work" / "run.py"
    spec = importlib.util.spec_from_file_location("brain_practical_work_run_for_local_pilot", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load practical-work runner at {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_task() -> tuple[dict[str, Any], str]:
    raw = TASKS_PATH.read_bytes()
    document = json.loads(raw)
    matches = [task for task in document["tasks"] if task.get("id") == TASK_ID]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {TASK_ID} in tasks.json")
    task = matches[0]
    if task.get("kind") != "code" or task.get("grader") != "effort_parser":
        raise RuntimeError("the selected task no longer has the expected code grader contract")
    return task, _sha256_bytes(raw)


def _candidate_code(task: dict[str, Any]) -> dict[str, str]:
    starter = task["files"].get("src/effort.py")
    if not isinstance(starter, str):
        raise RuntimeError("parser starter file is missing")
    candidates = {"starter_snapshot": starter, **_FIXED_VARIANTS}
    # IDs are content-derived; names are descriptive only and never imply outcomes.
    return candidates


def _write_snapshot(root: Path, files: dict[str, str]) -> None:
    for relative, content in sorted(files.items()):
        path_part = PurePosixPath(relative)
        if path_part.is_absolute() or any(part in {"", ".", ".."} for part in path_part.parts):
            raise RuntimeError(f"unsafe task path: {relative!r}")
        destination = root.joinpath(*path_part.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8", newline="")


def _read_snapshot(root: Path, relative_paths: list[str]) -> dict[str, str]:
    return {relative: root.joinpath(*PurePosixPath(relative).parts).read_text(encoding="utf-8")
            for relative in sorted(relative_paths)}


def _host_verify_receipt(receipt: Any) -> tuple[bool | None, str]:
    """Validate Docker grader evidence and derive the only candidate label."""
    if not isinstance(receipt, dict):
        return None, "invalid_receipt_shape"
    status = receipt.get("status")
    passed, total = receipt.get("passed"), receipt.get("total")
    if status not in {"passed", "failed"}:
        return None, f"grader_{status or 'missing'}"
    if type(passed) is not int or type(total) is not int or total <= 0 or not 0 <= passed <= total:
        return None, "invalid_test_counts"
    if (status == "passed") != (passed == total):
        return None, "status_count_mismatch"
    return passed == total, "docker_counts_valid"


def collect(output_root: Path | None = None) -> tuple[Path, dict[str, Any]]:
    runner = _load_runner()
    task, tasks_sha256 = _load_task()
    initial_files = dict(task["files"])
    relative_paths = sorted(initial_files)
    starter_snapshot_sha256 = _file_map_digest(initial_files)
    variants = _candidate_code(task)
    randomized = list(variants.items())
    random.Random(RANDOMIZATION_SEED).shuffle(randomized)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
    if output_root is None:
        output_root = Path(runner.WORKSPACE_ROOT) / "local" / "runtime" / "brain-loran" / "counterfactual-pilot"
    run_dir = output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    grader_source_sha256 = _sha256_bytes(runner.grader_source(task["grader"]).encode("utf-8"))
    rows: list[dict[str, Any]] = []
    for ordinal, (variant_name, candidate_source) in enumerate(randomized):
        candidate_files = dict(initial_files)
        candidate_files["src/effort.py"] = candidate_source
        candidate_sha256 = _file_map_digest(candidate_files)
        candidate_id = "candidate." + candidate_sha256[:20]
        with tempfile.TemporaryDirectory(prefix="loran-counterfactual-") as candidate_dir:
            workspace = Path(candidate_dir).resolve()
            _write_snapshot(workspace, candidate_files)
            before_sha256 = _file_map_digest(_read_snapshot(workspace, relative_paths))
            docker_receipt = runner.run_hidden_tests(workspace, task["grader"])
            after_sha256 = _file_map_digest(_read_snapshot(workspace, relative_paths))
            outcome, host_verification = _host_verify_receipt(docker_receipt)
            if before_sha256 != after_sha256:
                outcome = None
                host_verification = "workspace_changed_by_grader"

        receipt_id = "receipt." + uuid.uuid4().hex
        rows.append({
            "schema": PILOT_SCHEMA,
            "run_id": run_id,
            "task_id": task["id"],
            "task_family": task["family"],
            "task_snapshot_sha256": starter_snapshot_sha256,
            "candidate_id": candidate_id,
            "candidate_name": variant_name,
            "candidate_workspace_sha256": candidate_sha256,
            "candidate_order_position": ordinal,
            "candidate_order_seed": RANDOMIZATION_SEED,
            "workspace_before_grader_sha256": before_sha256,
            "workspace_after_grader_sha256": after_sha256,
            "workspace_unchanged_by_grader": before_sha256 == after_sha256,
            "docker_receipt": docker_receipt,
            "host_receipt_validation": host_verification,
            "verified_outcome": outcome,
            "receipt_id": receipt_id,
            "grader": task["grader"],
            "grader_source_sha256": grader_source_sha256,
            "docker_image": runner.DOCKER_IMAGE,
            "tasks_json_sha256": tasks_sha256,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })

    manifest = {
        "schema": PILOT_SCHEMA,
        "pilot_only": True,
        "training_eligible": False,
        "claim_limit": "One controlled task family with hand-authored candidate variants; this validates execution and receipts only.",
        "dataset_scope": {"task_count": 1, "family_count": 1, "task_id": task["id"], "family": task["family"]},
        "tasks_json_sha256": tasks_sha256,
        "starter_snapshot_sha256": starter_snapshot_sha256,
        "grader": task["grader"],
        "grader_source_sha256": grader_source_sha256,
        "docker_image": runner.DOCKER_IMAGE,
        "randomization_seed": RANDOMIZATION_SEED,
        "candidate_count": len(rows),
        "verified_count": sum(row["verified_outcome"] is not None and row["workspace_unchanged_by_grader"] for row in rows),
        "outcome_counts": {
            "pass": sum(row["verified_outcome"] is True for row in rows),
            "fail": sum(row["verified_outcome"] is False for row in rows),
            "undefined": sum(row["verified_outcome"] is None for row in rows),
        },
        "rows_sha256": _sha256_bytes(b"".join(_canonical(row) + b"\n" for row in rows)),
        "limitations": [
            "Only one task family and one task instance are included.",
            "Candidate implementations are hand-authored controlled variants, not model outputs.",
            "No train/validation/test split or statistical generalization claim is valid.",
            "A Docker blocked/error result is undefined and is never converted into failure.",
        ],
    }
    rows_path = run_dir / "candidate_outcomes.jsonl"
    manifest_path = run_dir / "manifest.json"
    with rows_path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_canonical(row).decode("utf-8") + "\n")
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return run_dir, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, help="optional artifact root; defaults under ignored local/")
    args = parser.parse_args()
    run_dir, manifest = collect(args.output_root)
    print(json.dumps({"run_dir": str(run_dir), **manifest}, ensure_ascii=False, indent=2))
    return 0 if manifest["verified_count"] == manifest["candidate_count"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
