"""Run fresh paired Codex repairs, fit a v2 development head, then dispatch on unseen modules."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import difflib
import json
from pathlib import Path
import random
import shutil
import time

from experiments.integrations.codex_gateway import gateway
from models.loran.training.train_v2 import OnnxScorerV2
from . import paired_policy as policy, run, tasks
from .run import canonical, inventory, sha, write_json


SEED = 2026122702
TIMEOUT = 480
MODEL = "loran-v2-utility-dev.onnx"
ROUTED = "loran_v2"
FOCUS = (
    "Use focused defensive validation. Read the target module and its public tests together. "
    "Identify the invariant and its boundary cases, patch the narrowest shared boundary, "
    "and exercise those cases with a compact in-memory check alongside the required tests. "
    "Avoid unrelated exploration and keep the final summary to two lines."
)


def prompt(task: dict, strategy: str) -> str:
    if strategy not in policy.STRATEGIES:
        raise ValueError("unsupported strategy")
    return run.prompt_for(task, "minimal_patch") + (FOCUS if strategy == "defensive_validation" else "")


@contextmanager
def catalog():
    """Extend the pilot grader registry locally for this dedicated CLI invocation."""
    from . import holdout_cases, learning_cases
    old_tasks, old_regressions = tasks.TASKS, tasks.REGRESSIONS
    all_tasks = (*old_tasks, *learning_cases.TASKS, *holdout_cases.TASKS)
    regressions = {**old_regressions, **learning_cases.REGRESSIONS, **holdout_cases.REGRESSIONS}
    if len(all_tasks) != 9 or len(regressions) != len(all_tasks):
        raise ValueError("need nine distinct tasks")
    for key in ("id", "family", "allowed_files", "public_tests"):
        values = [value for t in all_tasks for value in (t[key] if isinstance(t[key], list) else [t[key]])]
        if len(set(values)) != len(values):
            raise ValueError("overlap: " + key)
    try:
        tasks.TASKS, tasks.REGRESSIONS = all_tasks, regressions
        yield [dict(t, split=split) for t, split in zip(all_tasks, ["train"] * 5 + ["validation"] + ["test"] * 3)]
    finally:
        tasks.TASKS, tasks.REGRESSIONS = old_tasks, old_regressions


def runner_hashes() -> dict:
    folder = Path(__file__).parent
    files = [folder / name for name in ("development.py", "paired_policy.py", "run.py", "tasks.py",
                                        "learning_cases.py", "holdout_cases.py")]
    files += [folder.parent.parent / "training" / name for name in ("features.py", "features_v2.py", "train_v2.py")]
    files.append(Path(gateway.__file__))
    return {path.relative_to(run.BRAIN_ROOT).as_posix(): sha(path.read_bytes()) for path in files}


def schedule(cases: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    for split in ("train", "validation", "test"):
        blocks = [(t["id"], rep) for t in cases if t["split"] == split
                  for rep in range(1, 3 if split == "test" else 2)]
        rng.shuffle(blocks)
        for task_id, rep in blocks:
            arms = list(policy.STRATEGIES) + ([ROUTED] if split == "test" else [])
            rng.shuffle(arms)
            for arm in arms:
                rows.append({"run_id": f"cell-{len(rows)+1:02d}", "task_id": task_id,
                             "split": split, "rep": rep, "arm": arm})
    return rows


def prepare(root: Path, cases: list[dict]) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    frozen = []
    for t in cases:
        baseline = root / "baseline" / t["id"]
        tasks.build_snapshot(t["id"], baseline)
        receipt = tasks.grade(t["id"], baseline, root / "controls" / t["id"])
        if receipt["status"] != "failed" or not receipt["original_success"] or receipt["regression_success"]:
            raise RuntimeError(f"invalid baseline {t['id']}: {receipt}")
        frozen.append({**t, "snapshot_sha256": sha(canonical(inventory(baseline))),
                       "grader_sha256": receipt["grader_sha256"], "state": policy.observe(baseline, t),
                       "prompts": {s: sha(prompt(t, s).encode()) for s in policy.STRATEGIES}})
    protocol = {"study": "loran-v2-codex-development-1", "seed": SEED, "timeout": TIMEOUT,
                "cli": run.cli_identity(), "runner_hashes": runner_hashes(), "tasks": frozen,
                "schedule": schedule(frozen), "model": gateway.MODEL_ID, "effort": gateway.REASONING_EFFORT,
                "objective": policy.OBJECTIVE, "success_gap_weight": 1, "tie_cost_cap": policy.MAX_TOKEN_PREFERENCE,
                "ridge": policy.RIDGE, "held_out_repetitions": 2, "parallel_jobs": 2,
                "promotion_eligible": False, "pilot_records_used": False}
    write_json(root / "protocol.json", protocol)
    return protocol


def execute_cell(root: Path, t: dict, cell: dict, decision: dict | None) -> dict:
    started = time.perf_counter()
    folder = root / "runs" / cell["run_id"]
    workspace = folder / "workspace"
    baseline = root / "baseline" / t["id"]
    if folder.exists():
        raise FileExistsError("refusing to overwrite " + str(folder))
    shutil.copytree(baseline, workspace)
    files = inventory(workspace)
    digest = sha(canonical(files))
    if digest != t["snapshot_sha256"]:
        raise RuntimeError("baseline changed")
    strategy = decision["strategy"] if decision else cell["arm"]
    instruction = prompt(t, strategy)
    prompt_hash = sha(instruction.encode())
    if prompt_hash != t["prompts"][strategy]:
        raise RuntimeError("prompt changed")
    dispatch = {**cell, "strategy": strategy, "policy": decision, "before_sha256": digest,
                "prompt_sha256": prompt_hash}
    write_json(folder / "dispatch.json", dispatch)
    print("start", cell["run_id"], t["id"], cell["arm"], strategy, flush=True)
    result = run.execution_metadata(gateway.run(workspace, instruction, folder / "execution", TIMEOUT))
    after = inventory(workspace)
    edits = run.check_edits(files, after, t["allowed_files"])
    grade = tasks.grade(t["id"], workspace, folder / "grade")
    valid = (result["status"] == "completed" and grade["grader_sha256"] == t["grader_sha256"]
             and grade["status"] in {"passed", "failed"})
    row = {**dispatch, "execution": result, "after_sha256": sha(canonical(after)), "edits": edits,
           "receipt": grade, "success": (grade["status"] == "passed" and edits["valid"]) if valid else None,
           "wall_ms": round(1000 * (time.perf_counter() - started))}
    patch = []
    for relative in t["allowed_files"]:
        source, output = baseline / relative, workspace / relative
        if output.is_file():
            patch.extend(difflib.unified_diff(source.read_text(encoding="utf-8").splitlines(True),
                                              output.read_text(encoding="utf-8").splitlines(True),
                                              fromfile="a/" + relative, tofile="b/" + relative))
    (folder / "candidate.patch").write_text("".join(patch), encoding="utf-8")
    write_json(folder / "record.json", row)
    print("finish", cell["run_id"], row["success"], result["usage"], result["error_class"], flush=True)
    return row


def execute(root: Path, protocol: dict) -> None:
    if runner_hashes() != protocol["runner_hashes"] or run.cli_identity() != protocol["cli"]:
        raise RuntimeError("runner changed")
    cases = {t["id"]: t for t in protocol["tasks"]}
    training = [t for t in cases.values() if t["split"] != "test"]
    rows = []
    decisions = {}
    report = {"protocol_sha256": sha(canonical(protocol)), "complete": False, "runs": rows}
    write_json(root / "report.json", report)
    with ThreadPoolExecutor(max_workers=protocol["parallel_jobs"]) as workers:
        for held in (False, True):
            cells = [cell for cell in protocol["schedule"] if (cell["split"] == "test") == held]
            if held:
                if runner_hashes() != protocol["runner_hashes"] or run.cli_identity() != protocol["cli"]:
                    raise RuntimeError("runner changed before training")
                start = time.perf_counter()
                fit = policy.train(training, rows, root / MODEL, TIMEOUT)
                write_json(root / "training.json", fit)
                model = OnnxScorerV2(root / MODEL, expected_sha256=fit["onnx_sha256"])
                for t in cases.values():
                    if t["split"] == "test":
                        x = policy.features(t["state"], TIMEOUT)
                        decisions[t["id"]] = {**policy.choose(model, x), "onnx_sha256": model.sha256}
                report["fit_and_decisions_ms"] = round(1000 * (time.perf_counter() - start))
                write_json(root / "frozen-decisions.json", decisions)
                report["frozen_decisions_sha256"] = sha(canonical(decisions))
                write_json(root / "report.json", report)
                print("frozen before held-out dispatch", decisions, flush=True)
            # Bound in-flight work. Never retry by selecting good patches.
            for i in range(0, len(cells), protocol["parallel_jobs"]):
                batch = cells[i:i + protocol["parallel_jobs"]]
                jobs = [workers.submit(execute_cell, root, cases[c["task_id"]], c,
                                       decisions[c["task_id"]] if c["arm"] == ROUTED else None) for c in batch]
                rows.extend(job.result() for job in jobs)
                write_json(root / "report.json", report)
                if any(r["success"] is None for r in rows):
                    raise RuntimeError("unscorable execution, inspect retained records")
    report["complete"] = [r["run_id"] for r in rows] == [c["run_id"] for c in protocol["schedule"]]
    write_json(root / "report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.parent != run.OUTPUT_ROOT.resolve():
        parser.error("use a fresh direct child of local/brain/runtime/brain-loran/codex-study")
    with catalog() as cases:
        execute(root, prepare(root, cases))


if __name__ == "__main__":
    main()
