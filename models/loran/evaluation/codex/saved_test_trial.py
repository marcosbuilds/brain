"""Follow-up on three already observed training tasks, never a held-out comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import time

from experiments.integrations.codex_gateway import gateway
from . import audit, delivery, development, run, tasks
from .run import canonical, inventory, sha, write_json


TRAIN_ONLY = ("solver_plan_input_validation", "graph_encoder_contract", "policy_resource_consistency")
SEED = 2026122703
SAVE = (
    "Save a focused regression in a new tests/test_*.py file. It must run with unittest, "
    "fail against the original source because of the defect, and pass after your repair. "
    "Keep it in the final workspace. Both a working repair and the permanent test are required."
)
FOCUS = (
    " Use focused defensive validation. Inspect the target source and its public tests together. "
    "Locate the invariant, use a compact table of boundary cases in the saved regression, "
    "and edit only the narrowest shared boundary. Batch related checks, avoid redundant "
    "exploration, and limit the final summary to two lines."
)


def instruction(t: dict, arm: str) -> str:
    if arm not in ("direct", "focused"):
        raise ValueError("unexpected arm")
    return run.prompt_for(t, "minimal_patch") + SAVE + (FOCUS if arm == "focused" else "")


def prepare(parent: Path, root: Path) -> dict:
    prior = audit.read(parent / "protocol.json")
    cases = {t["id"]: t for t in prior["tasks"] if t["split"] == "train" and t["id"] in TRAIN_ONLY}
    if set(cases) != set(TRAIN_ONLY) or development.runner_hashes() != prior["runner_hashes"]:
        raise ValueError("training snapshots or harness changed")
    root.mkdir(parents=True, exist_ok=False)
    schedule = []
    rng = random.Random(SEED)
    for task_id in rng.sample(TRAIN_ONLY, len(TRAIN_ONLY)):
        t = cases[task_id]
        baseline = root / "baseline" / task_id
        shutil.copytree(parent / "baseline" / task_id, baseline)
        if sha(canonical(inventory(baseline))) != t["snapshot_sha256"]:
            raise ValueError("baseline drift")
        t["prompts"] = {s: sha(instruction(t, s).encode()) for s in ("direct", "focused")}
        for arm in rng.sample(["direct", "focused"], 2):
            schedule.append({"run_id": f"repair-{len(schedule)+1:02d}", "task_id": task_id, "arm": arm, "rep": 1})
    protocol = {"study": "saved-test-instruction-repair", "seed": SEED, "schedule": schedule, "tasks": cases,
                "parent_protocol_sha256": sha(canonical(prior)), "source_sha256": sha(Path(__file__).read_bytes()),
                "delivery_sha256": sha(Path(delivery.__file__).read_bytes()), "cli": run.cli_identity(),
                "timeout": prior["timeout"], "training_eligible": False, "new_held_out_evidence": False}
    write_json(root / "protocol.json", protocol)
    return protocol


def trial(parent: Path, root: Path) -> dict:
    spec = prepare(parent, root)
    rows = []
    for cell in spec["schedule"]:
        start = time.perf_counter()
        folder = root / "runs" / cell["run_id"]
        t = spec["tasks"][cell["task_id"]]
        workspace = folder / "workspace"
        shutil.copytree(root / "baseline" / t["id"], workspace)
        before = inventory(workspace)
        msg = instruction(t, cell["arm"])
        dispatch = {**cell, "strategy": cell["arm"], "policy": None, "prompt_sha256": sha(msg.encode()),
                    "before_sha256": sha(canonical(before))}
        if dispatch["prompt_sha256"] != t["prompts"][cell["arm"]] or dispatch["before_sha256"] != t["snapshot_sha256"]:
            raise RuntimeError("changed prompt or initial state")
        write_json(folder / "dispatch.json", dispatch)
        print("start", cell, flush=True)
        execution = run.execution_metadata(gateway.run(workspace, msg, folder / "execution", spec["timeout"]))
        after = inventory(workspace)
        edits = run.check_edits(before, after, t["allowed_files"])
        grade = tasks.grade(t["id"], workspace, folder / "grade")
        valid = (execution["status"] == "completed" and grade["grader_sha256"] == t["grader_sha256"]
                 and grade["status"] in {"passed", "failed"})
        row = {**dispatch, "execution": execution, "edits": edits, "after_sha256": sha(canonical(after)),
               "receipt": grade, "success": edits["valid"] and grade["status"] == "passed" if valid else None,
               "wall_ms": round(1000 * (time.perf_counter() - start))}
        write_json(folder / "record.json", row)
        if not valid:
            raise RuntimeError("unscorable run, preserved without a quality label")
        item = audit.verify_cell(root, t, cell, row, dev=True)
        verified = delivery.collect(root, t, cell, row, dev=True)
        item.update(primary=item["success"], success=verified["full_delivery"])
        rows.append(item)
        report = {"runs": rows, "arms": audit.summarize(rows), "complete": len(rows) == len(spec["schedule"])}
        if report["complete"]:
            report["paired"] = audit.contrast(rows, "focused", "direct")
        write_json(root / "report.json", report)
        print("finish", cell["run_id"], item["success"], item["output_tokens"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    parent, root = args.parent.resolve(), args.output.resolve()
    if parent.parent != run.OUTPUT_ROOT.resolve() or root.parent != parent.parent:
        parser.error("use direct children of the studies directory")
    with development.catalog():
        print(trial(parent, root)["paired"])


if __name__ == "__main__":
    main()
