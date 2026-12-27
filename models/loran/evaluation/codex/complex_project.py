"""Blind paired Codex build comparison for a neutral research workspace fixture."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any

from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from experiments.integrations.codex_gateway import gateway
from models.loran.training.train_v2 import OnnxScorerV2
from . import paired_policy
from .run import canonical, inventory, sha, write_json


WORKSPACE_ROOT = BRAIN_ROOT
EXPERIMENT_ROOT = LOCAL_ROOT / "runtime/brain-loran/codex-study"
STUDY_ID = "neutral-ui-01"
SEED = 2026122704
TIMEOUT = 480
ARMS = ("pure", "loran", "fixed_solvers")
MODEL_RELATIVE = LOCAL_ROOT / "runtime" / "brain-loran" / "codex-study" / "v2-dev-01" / "loran-v2-utility-dev.onnx"

BRIEF_PATH = Path(__file__).with_name("COMPLEX_PROJECT.md")
SCORING_PATH = Path(__file__).with_name("COMPLEX_PROJECT_SCORING.md")


def _copy_source(destination: Path) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=False)
    app = destination / "app"
    app.mkdir()
    (app / "index.html").write_text(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Research workspace</title><link rel=\"stylesheet\" href=\"styles.css\">"
        "</head><body><header><a href=\"/\">Research workspace</a>"
        "<nav aria-label=\"Main navigation\"><a href=\"/research-lab/\">Experiment lab</a></nav>"
        "</header><main><h1>Research workspace</h1>"
        "<p>Use the local fixture to review a controlled experiment.</p></main>"
        "<script src=\"app.js\" defer></script></body></html>\n",
        encoding="utf-8",
    )
    (app / "styles.css").write_text(
        ":root{color-scheme:dark;background:#111;color:#eee;font:16px system-ui,sans-serif}"
        "body{margin:0 auto;max-width:72rem;padding:2rem}a{color:#8bd5ca}\n",
        encoding="utf-8",
    )
    (app / "app.js").write_text(
        'document.documentElement.dataset.fixture = "ready";\n', encoding="utf-8"
    )
    return inventory(destination)


def _readme_prompt() -> str:
    return BRIEF_PATH.read_text(encoding="utf-8")


def _work_rules() -> str:
    return (
        "Work only in this writable workspace. The complete brief is in COMPLEX_PROJECT.md. "
        "Read COMPLEX_PROJECT_SCORING.md as a frozen, read-only rubric. "
        "Read the synthetic starter frontend and preserve its unrelated behavior. "
        "You may modify only frontend/app/index.html and files below frontend/app/research-lab/. "
        "Use only the local fixture at http://127.0.0.1:4179/api/evaluation/analyze. "
        "Do not access parent directories, other study runs, credentials, provider keys or external hosts. "
        "Do not spawn subagents, install packages, publish, deploy or commit. "
        "Run available syntax and contract checks. Write concise project docs and an honest final report."
    )


def _direct_prompt() -> str:
    return (
        "Implement the complete project described in COMPLEX_PROJECT.md. You are one senior product, "
        "research-workflow and frontend engineer working independently. Make decisions, build the feature, "
        "review your work, verify it, and return the final report. " + _work_rules()
    )


PHASES = (
    {
        "id": "architecture_solver",
        "role": "research workflow architect",
        "prompt": (
            "You are the research workflow architect. Read COMPLEX_PROJECT.md and the starter "
            "frontend, then write only PRODUCT_PLAN.md. Specify the user flow, request contract, "
            "request/response shape, failure states, the evidence/conflict visualization and test plan. "
            "List decisions and the most dangerous failure. Do not modify source code or other files. "
            + _work_rules()
        ),
    },
    {
        "id": "implementation_solver",
        "role": "frontend and fixture integration solver",
        "prompt": (
            "You are the implementation solver. Read COMPLEX_PROJECT.md and PRODUCT_PLAN.md, verify the plan "
            "against the starter frontend, implement the route, navigation entry, local fixture request and "
            "responsive accessible interface. Add the required docs. Run checks. Fix any "
            "defect you find. Do not remove the plan. " + _work_rules()
        ),
    },
    {
        "id": "adversarial_solver",
        "role": "independent failure analyst and release reviewer",
        "prompt": (
            "You are the adversarial reviewer. Assume the implementation may be visually generic or may "
            "silently fake AI. Verify each item in COMPLEX_PROJECT.md against source and browser-checkable "
            "behavior. Look specifically for external URLs/secrets, unescaped fixture "
            "output, false claims about independent solver models, inaccessible state, missing failure handling, "
            "responsive defects, generic empty panels, broken exports and undocumented behavior. Fix concrete "
            "issues in the permitted files, re-run checks, and produce a concise final message with evidence, "
            "limitations and run instructions. " + _work_rules()
        ),
    },
)


def _safe_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _source_complexity(root: Path) -> int:
    """Existing frontend function-like declarations for the model's OOD state."""
    count = 0
    for name in ("app/app.js", "app/library.js", "app/markdown.js", "scripts/site.js", "scripts/route.js"):
        path = root / name
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            count += len(re.findall(r"\bfunction\s*(?:[\w$]+\s*)?\(", text))
            count += len(re.findall(r"=>", text))
    return min(10000, count)


def _route(model_path: Path, baseline: Path, model_sha: str) -> dict[str, Any]:
    state = {"source_ref_count": _source_complexity(baseline),
             "evidence_count": len(list((baseline / "app").rglob("*.test.js")))}
    features = paired_policy.features(state, TIMEOUT)
    model = OnnxScorerV2(model_path, expected_sha256=model_sha)
    decision = paired_policy.choose(model, features)
    return {"state": state, "state_is_out_of_training_distribution": True,
            "choice": decision["strategy"], "scores": decision["scores"],
            "features_sha256": decision["features_sha256"],
            "model_sha256": model.sha256,
            "elapsed_ms": decision.get("elapsed_ms", None)}


def _protocol(root: Path, repetitions: int = 2) -> dict:
    if repetitions != 2:
        raise ValueError("this preregistered study has two paired repetitions")
    root.mkdir(parents=True, exist_ok=False)
    model_path = WORKSPACE_ROOT / MODEL_RELATIVE
    if not model_path.is_file():
        raise FileNotFoundError("previously trained v2 ONNX checkpoint is required")
    model_sha = sha(model_path.read_bytes())
    model_manifest = json.loads((EXPERIMENT_ROOT / "v2-dev-01/training.json").read_bytes())
    if model_sha != model_manifest["onnx_sha256"]:
        raise ValueError("development v2 checkpoint checksum does not match its training receipt")
    base_hashes = _copy_source(root / "baseline/frontend")
    shutil.copy2(BRIEF_PATH, root / "baseline/COMPLEX_PROJECT.md")
    shutil.copy2(SCORING_PATH, root / "baseline/COMPLEX_PROJECT_SCORING.md")
    obs_hashes = {
        "brief_sha256": sha(BRIEF_PATH.read_bytes()),
        "scoring_sha256": sha(SCORING_PATH.read_bytes()),
        "source_sha256": sha(canonical(inventory(root / "baseline"))),
        "model_sha256": model_sha,
        "gateway_sha256": sha(Path(gateway.__file__).read_bytes()),
        "runner_sha256": sha(Path(__file__).read_bytes()),
        "policy_sha256": sha(Path(paired_policy.__file__).read_bytes()),
        "fixture_sha256": sha(Path(__file__).with_name("mock_ai_server.py").read_bytes()),
    }
    state = {"source_ref_count": _source_complexity(root / "baseline/frontend"),
             "evidence_count": len(list((root / "baseline/frontend/app").rglob("*.test.js")))}
    features = paired_policy.features(state, TIMEOUT)
    route_started = time.perf_counter()
    onnx = OnnxScorerV2(model_path, expected_sha256=model_sha)
    route = paired_policy.choose(onnx, features)
    route["elapsed_ms"] = round((time.perf_counter() - route_started) * 1000)
    rng = random.Random(SEED)
    schedule = []
    for rep in (1, 2):
        order = list(ARMS)
        rng.shuffle(order)
        for arm in order:
            schedule.append({"run_id": f"build-{len(schedule)+1:02d}", "rep": rep, "arm": arm})
    return {
        "schema": "brain-neutral-ui-study-v1", "study_id": STUDY_ID, "seed": SEED,
        "created_utc": _safe_timestamp(), "repetitions": 2, "max_parallelism": 1,
        "timeout_seconds_per_turn": TIMEOUT, "model_requested": gateway.MODEL_ID,
        "effort_requested": gateway.REASONING_EFFORT, "arms": list(ARMS),
        "schedule": schedule, "route_input": {"state": state, "out_of_training_distribution": True,
                                               "features_sha256": route["features_sha256"]},
        "loran_decision": {**route, "frozen_before_any_build": True},
        "source_files": base_hashes, "provenance": obs_hashes,
        "phase_prompts": [{"id": p["id"], "role": p["role"], "prompt_sha256": sha(p["prompt"].encode())}
                          for p in PHASES],
        "direct_prompt_sha256": sha(_direct_prompt().encode()),
        "requires_final_answer_capture": True,
        "pause_measurement": "gaps between delivered JSONL events >= 2000ms, not private reasoning",
        "live_ai_page_validation": "Local synthetic fixture only; no user session or production provider call",
        "training_run_reused": False, "promotion_eligible": False,
    }


def _find_edits(baseline: dict, workspace: Path, *, allow_plan: bool) -> dict:
    after = inventory(workspace)
    allowed = {"frontend/app/index.html"}
    if allow_plan:
        allowed.add("PRODUCT_PLAN.md")
    changed = [name for name in set(baseline) | set(after) if baseline.get(name) != after.get(name)]
    forbidden = [name for name in changed if name not in allowed
                 and not name.startswith("frontend/app/research-lab/")]
    return {"changed_files": sorted(changed), "forbidden_files": sorted(forbidden),
            "valid": not forbidden, "after_sha256": sha(canonical(after))}


def _phase_result(workspace: Path, folder: Path, phase: dict, prompt: str, last_gap_ms: int | None) -> dict:
    start = time.perf_counter()
    start_utc = _safe_timestamp()
    response = gateway.run(workspace, prompt, folder / phase["id"], TIMEOUT, capture_final_answer=True)
    result = json.loads((folder / phase["id"] / "result.json").read_bytes())
    done_utc = _safe_timestamp()
    return {
        "phase": phase["id"], "role": phase["role"], "started_utc": start_utc, "ended_utc": done_utc,
        "host_elapsed_ms": round((time.perf_counter() - start) * 1000),
        "gateway_result": result, "final_answer": result.get("final_answer"),
        "inter_phase_host_gap_from_previous_ms": last_gap_ms,
    }


def _execute_cell(root: Path, spec: dict, cell: dict) -> dict:
    case_dir = root / "runs" / cell["run_id"]
    work = case_dir / "workspace"
    work.mkdir(parents=True, exist_ok=False)
    shutil.copytree(root / "baseline/frontend", work / "frontend")
    shutil.copy2(root / "baseline/COMPLEX_PROJECT.md", work / "COMPLEX_PROJECT.md")
    shutil.copy2(root / "baseline/COMPLEX_PROJECT_SCORING.md", work / "COMPLEX_PROJECT_SCORING.md")
    before = inventory(work)
    if sha(canonical(before)) != spec["provenance"]["source_sha256"]:
        raise ValueError("frozen build snapshot changed")
    arm = cell["arm"]
    phases = []
    if arm == "pure":
        phases.append(_phase_result(work, case_dir, {"id": "single_build", "role": "generalist"}, _direct_prompt(), None))
    else:
        if arm == "loran":
            selected = spec["loran_decision"]["strategy"]
            if selected != "defensive_validation":
                raise ValueError("this build workflow only implements the trained defensive_validation action")
        last_end = None
        phase_prompts = [
            PHASES[0]["prompt"],
            PHASES[1]["prompt"],
            PHASES[2]["prompt"],
        ]
        for phase, prompt in zip(PHASES, phase_prompts):
            gap = round(max(0, (time.perf_counter() - last_end) * 1000)) if last_end is not None else None
            phases.append(_phase_result(work, case_dir, phase, prompt, gap))
            if phases[-1]["gateway_result"]["status"] != "completed":
                break
            last_end = time.perf_counter()
    record = _build_record(root, spec, cell, phases, before)
    write_json(case_dir / "record.json", record)
    print(json.dumps({"event": "build_finished", "run_id": cell["run_id"], "arm": arm,
                      "ok": record["execution_ok"], "edits": len(record["edits"]["changed_files"]),
                      "tokens": record["usage"], "elapsed_ms": record["execution_total_wall_ms"]}), flush=True)
    return record


def _build_record(root: Path, spec: dict, cell: dict, phases: list[dict], before: dict) -> dict:
    work = root / "runs" / cell["run_id"] / "workspace"
    expected_phase_count = 1 if cell["arm"] == "pure" else len(PHASES)
    execution_ok = (
        len(phases) == expected_phase_count
        and all(p["gateway_result"]["status"] == "completed" for p in phases)
        and all(isinstance(p.get("final_answer"), str) and p["final_answer"].strip() for p in phases)
    )
    edits = _find_edits(before, work, allow_plan=cell["arm"] != "pure")
    telemetry = [p["gateway_result"]["event_telemetry"] for p in phases]
    return {
        **cell, "created_utc": _safe_timestamp(), "execution_ok": execution_ok,
        "selected_route": spec["loran_decision"]["strategy"] if cell["arm"] == "loran" else
        ("defensive_validation" if cell["arm"] == "fixed_solvers" else "one_turn_generalist"),
        "phases": phases, "edits": edits,
        "final_answer": phases[-1].get("final_answer") if phases else None,
        "workspace_before_sha256": sha(canonical(before)),
        "execution_total_wall_ms": sum(p["gateway_result"]["wall_ms"] for p in phases),
        "cli_total_process_ms": sum(p["gateway_result"].get("cli_process_ms") or 0 for p in phases),
        "sandbox_preflight_total_ms": sum(p["gateway_result"].get("sandbox_preflight_ms") or 0 for p in phases),
        "tool_started": dict(_sum_dicts(t["tool_started"] for t in telemetry)),
        "tool_completed": dict(_sum_dicts(t["tool_completed"] for t in telemetry)),
        "usage": _sum_usage(phases),
        "quiet_intervals_over_2s": sum(t["quiet_interval_count_over_2s"] for t in telemetry),
        "longest_observed_event_gap_ms": max((t["longest_between_event_interval_ms"] for t in telemetry), default=0),
        "inter_phase_host_gaps_ms": [p["inter_phase_host_gap_from_previous_ms"] for p in phases
                                      if p["inter_phase_host_gap_from_previous_ms"] is not None],
    }


def _recover_existing_cell(root: Path, spec: dict, cell: dict) -> dict:
    """Rebuild a record from saved gateway results after a host aggregation failure."""
    case_dir = root / "runs" / cell["run_id"]
    work = case_dir / "workspace"
    before = inventory(root / "baseline")
    if sha(canonical(before)) != spec["provenance"]["source_sha256"]:
        raise ValueError("frozen recovery snapshot changed")
    descriptors = ([{"id": "single_build", "role": "generalist"}] if cell["arm"] == "pure" else list(PHASES))
    phases = []
    previous_end = None
    for descriptor in descriptors:
        result_path = case_dir / descriptor["id"] / "result.json"
        if not result_path.is_file():
            break
        result = json.loads(result_path.read_bytes())
        ended = datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc)
        started = ended - timedelta(milliseconds=int(result.get("wall_ms", 0)))
        gap = max(0, round((started - previous_end).total_seconds() * 1000)) if previous_end else None
        phases.append({
            "phase": descriptor["id"], "role": descriptor["role"],
            "started_utc": started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "ended_utc": ended.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "host_elapsed_ms": result.get("wall_ms", 0), "gateway_result": result,
            "final_answer": result.get("final_answer"),
            "inter_phase_host_gap_from_previous_ms": gap,
        })
        previous_end = ended
        if result.get("status") != "completed":
            break
    record = _build_record(root, spec, cell, phases, before)
    write_json(case_dir / "record.json", record)
    return record


def _sum_dicts(items) -> Counter:
    total: Counter = Counter()
    for item in items:
        total.update(item)
    return total


def _sum_usage(phases: list[dict]) -> dict:
    keys = ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")
    return {key: sum(p["gateway_result"]["usage"].get(key, 0) for p in phases
                     if isinstance(p["gateway_result"].get("usage"), dict))
            if all(isinstance(p["gateway_result"].get("usage"), dict)
                   and type(p["gateway_result"]["usage"].get(key)) is int for p in phases) else None
            for key in keys}


def execute(root: Path) -> dict:
    protocol = json.loads((root / "protocol.json").read_bytes())
    expected = protocol["provenance"]
    model_path = WORKSPACE_ROOT / MODEL_RELATIVE
    model_manifest = json.loads((EXPERIMENT_ROOT / "v2-dev-01/training.json").read_bytes())
    if (sha(model_path.read_bytes()) != expected["model_sha256"]
            or model_manifest.get("onnx_sha256") != expected["model_sha256"]
            or sha(Path(__file__).with_name("mock_ai_server.py").read_bytes()) != expected["fixture_sha256"]):
        raise ValueError("model or browser fixture changed after protocol freeze")
    if (sha(BRIEF_PATH.read_bytes()) != expected["brief_sha256"]
            or sha(SCORING_PATH.read_bytes()) != expected["scoring_sha256"]
            or sha(Path(gateway.__file__).read_bytes()) != expected["gateway_sha256"]
            or sha(Path(__file__).read_bytes()) != expected["runner_sha256"]
            or sha(Path(paired_policy.__file__).read_bytes()) != expected["policy_sha256"]):
        raise ValueError("protocol program changed after freeze")
    existing = json.loads((root / "report.json").read_bytes())
    rows = existing.get("runs", [])
    completed_ids = [row.get("run_id") for row in rows]
    expected_prefix = [row["run_id"] for row in protocol["schedule"][:len(rows)]]
    if completed_ids != expected_prefix:
        raise ValueError("saved runs are not a sequential prefix of the frozen schedule")
    for cell in protocol["schedule"][len(rows):]:
        result_file = root / "runs" / cell["run_id"] / "record.json"
        if result_file.is_file():
            record = json.loads(result_file.read_bytes())
        elif any((root / "runs" / cell["run_id"]).glob("*/result.json")):
            record = _recover_existing_cell(root, protocol, cell)
        else:
            record = _execute_cell(root, protocol, cell)
        rows.append(record)
        existing.update({
            "protocol_sha256": sha(canonical(protocol)), "updated_utc": _safe_timestamp(),
            "completed": len(rows), "planned": len(protocol["schedule"]), "runs": rows,
        })
        write_json(root / "report.json", existing)
    return {"runs": len(rows), "planned": len(protocol["schedule"]),
            "all_completed": len(rows) == len(protocol["schedule"]) and all(r["execution_ok"] for r in rows)}


def prepare_and_execute(root: Path) -> dict:
    prepare(root)
    return execute(root)


def prepare(root: Path) -> dict:
    spec = _protocol(root)
    write_json(root / "protocol.json", spec)
    write_json(root / "report.json", {"protocol_sha256": sha(canonical(spec)), "runs": [],
                                     "updated_utc": _safe_timestamp()})
    return {"prepared": True, "study_id": spec["study_id"],
            "protocol_sha256": sha(canonical(spec)), "schedule": spec["schedule"],
            "loran_decision": spec["loran_decision"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "execute", "summary"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != EXPERIMENT_ROOT.resolve() or output.name != STUDY_ID:
        parser.error(f"use a fresh child named {STUDY_ID} under the codex-study directory")
    if args.command == "prepare":
        summary = prepare(output)
    elif args.command == "run":
        summary = prepare_and_execute(output)
    elif args.command == "execute":
        summary = execute(output)
    else:
        summary = json.loads((output / "summary.json").read_bytes())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
