"""Secondary endpoint: working patch plus a saved test detecting the defect.

The new tests run in disposable Docker containers. Only the fixed strategy
arms supply potential outcomes for the secondary policy's offline replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import uuid

from models.loran.training import train_v2
from . import paired_policy as policy, run, tasks
from .audit import read, require, verify_cell
from .development import ROUTED, SEED
from .run import canonical, sha, write_json


MODEL = "loran-v2-saved-regression-dev.onnx"
HARNESS = r"""
import contextlib, io, json, sys, unittest
sys.path.insert(0, '/project')
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    suite = unittest.TestLoader().discover('/project/tests', pattern='test*.py')
    def flatten(node):
        if isinstance(node, unittest.TestSuite):
            for item in node:
                yield from flatten(item)
        else:
            yield node.id()
    ids = sorted(flatten(suite))
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
print(json.dumps(dict(total=result.testsRun, failed=len(result.failures), errors=len(result.errors),
                      skipped=len(result.skipped), ok=result.wasSuccessful(),
                      loaded=not any('_FailedTest' in value for value in ids), ids=ids)))
"""


def _test(project: Path) -> dict:
    name = "loran-delivery-" + uuid.uuid4().hex[:12]
    command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
               "--memory", "256m", "--cpus", "1", "--pids-limit", "64", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:rw,nosuid,size=32m",
               "--mount", f"type=bind,source={project.resolve()},target=/project,readonly",
               "--workdir", "/project", tasks.DOCKER_IMAGE, "python", "-IB", "-c", HARNESS]
    try:
        proc = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=50, check=True)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
        raise
    data = json.loads(proc.stdout)
    ids = data.pop("ids")
    require(isinstance(ids, list) and all(isinstance(s, str) for s in ids), "invalid discovered test IDs")
    data["ids_sha256"] = sha(canonical(ids))
    for key in ("total", "failed", "errors", "skipped"):
        require(type(data[key]) is int and data[key] >= 0, "invalid test counts")
    require(type(data["ok"]) is bool and type(data["loaded"]) is bool, "invalid test outcome")
    return data


def detected(before: dict, after: dict) -> bool:
    return (before["loaded"] and after["loaded"] and before["total"] == after["total"] > 0
            and before["ids_sha256"] == after["ids_sha256"] and not before["ok"]
            and before["failed"] + before["errors"] > 0 and after["ok"]
            and before["skipped"] == after["skipped"] == 0)


def collect(root: Path, task: dict, cell: dict, row: dict, *, dev: bool) -> dict:
    item = verify_cell(root, task, cell, row, dev=dev)
    folder = root / "delivery" / cell["run_id"]
    path = folder / "result.json"
    parent = root / "runs" / cell["run_id"] / "workspace"
    original = root / "baseline" / task["id"]
    files = [f for f in row["edits"]["changed_files"] if f.startswith("tests/")
             and f.endswith(".py") and not (original / f).exists()]
    binding = {"record_sha256": sha(canonical(row)), "harness_sha256": sha(HARNESS.encode()),
               "image": tasks.DOCKER_IMAGE, "files": files}
    if path.is_file():
        result = read(path)
        require(result["binding"] == binding, "stale secondary receipt")
        return result
    result = {"binding": binding, "primary": item["success"], "detects_regression": False,
              "arm": cell["arm"], "task": task["id"], "rep": item["rep"]}
    if files and row["edits"]["valid"]:
        # Copy only frozen package sources, shared test data and the exact added tests.
        # Never import the generated Python into the host interpreter.
        for label, source in (("before", original), ("after", parent)):
            dest = folder / label
            shutil.copytree(source / "braincore", dest / "braincore",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copytree(original / "data", dest / "data")
            for f in files:
                (dest / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(parent / f, dest / f)
            result[label] = _test(dest)
        result["detects_regression"] = detected(result["before"], result["after"])
    result["full_delivery"] = result["primary"] and result["detects_regression"]
    write_json(path, result)
    return result


def fit_secondary(root: Path, spec: dict, receipts: list[dict]) -> dict:
    groups = {"train": [], "validation": []}
    for t in spec["tasks"]:
        if t["split"] == "test":
            continue
        x = policy.features(t["state"], spec["timeout"])
        rows = [r for r in receipts if r["task"] == t["id"]]
        by_strategy = {r["arm"]: r for r in rows}
        require(len(rows) == 2 and set(by_strategy) == set(policy.STRATEGIES), "incomplete strategy pair")
        candidates = tuple(train_v2.CandidateOutcome(s, vector, int(by_strategy[s]["full_delivery"]),
                                                     sha(canonical(by_strategy[s])))
                           for s, vector in zip(policy.STRATEGIES, x))
        groups[t["split"]].append(train_v2.DecisionGroup(t["split"], t["family"], t["id"], t["id"], candidates))
    training, validation = tuple(groups["train"]), tuple(groups["validation"])
    labels = Counter(c.label for g in training for c in g.candidates)
    result = {"objective": "primary success and saved red-green regression", "development_only": True,
              "promotion_eligible": False, "training_labels": dict(labels),
              "receipt_hashes": [c.receipt_sha256 for g in (*training, *validation) for c in g.candidates]}
    if set(labels) != {0, 1}:
        return {**result, "trained": False, "reason": "one training class only"}
    model, fit, calibration = train_v2.fit(training, validation, seed=SEED, hidden_dim=8, epochs=100)
    path = root / "delivery" / MODEL
    digest, error = train_v2.export_onnx(model, path, validation)
    runtime = train_v2.OnnxScorerV2(path, expected_sha256=digest)
    # As in the live comparison, a choice is required. No abstention or
    # tuning of the operating threshold on the reserved families.
    decisions = {t["id"]: policy.choose(runtime, policy.features(t["state"], spec["timeout"]))
                 for t in spec["tasks"] if t["split"] == "test"}
    return {**result, "trained": True, "fit": fit, "onnx_sha256": digest, "max_abs_error": error,
            "diagnostic_calibration": calibration, "replay_only": True, "decisions": decisions}


def replay(receipts: list[dict], decisions: dict) -> dict:
    rows = [r for r in receipts if r["arm"] != ROUTED and r["arm"] == decisions[r["task"]]["strategy"]]
    require(len(rows) == len({(r["task"], r["rep"]) for r in rows}) == 2 * len(decisions), "missing replay data")
    return {"calls_added": 0, "observations": len(rows), "full_delivery": sum(r["full_delivery"] for r in rows),
            "choices": {k: d["strategy"] for k, d in decisions.items()}}


def process(root: Path, stage: str) -> dict:
    spec = read(root / "protocol.json")
    dev = spec.get("study") == "loran-v2-codex-development-1"
    tasks_by_id = {t["id"]: t for t in spec["tasks"]}
    remaining = [c for c in spec["schedule"] if not dev or c["split"] == "test"]
    folder = root / "delivery"
    trained = folder / "training.json"
    if stage == "fit":
        require(dev and not trained.exists(), "need fresh development training data")
        cells = [c for c in spec["schedule"] if c["split"] != "test"]
    else:
        require(not dev or trained.is_file(), "fit and freeze the secondary model first")
        cells = remaining
    receipts = []
    for c in cells:
        row = read(root / "runs" / c["run_id"] / "record.json")
        item = collect(root, tasks_by_id[c["task_id"]], c, row, dev=dev)
        receipts.append(item)
        print(c["run_id"], item["full_delivery"], flush=True)
    if stage == "fit":
        result = fit_secondary(root, spec, receipts)
        write_json(trained, result)
        return {k: v for k, v in result.items() if k not in {"fit", "diagnostic_calibration", "receipt_hashes"}}
    result = {}
    for arm in sorted({r["arm"] for r in receipts}):
        group = [r for r in receipts if r["arm"] == arm]
        result[arm] = {"observations": len(group), "saved_tests": sum(bool(r["binding"]["files"]) for r in group),
                       "full_delivery": sum(r["full_delivery"] for r in group)}
    if dev:
        model = read(trained)
        if model["trained"]:
            result["mlp_offline_replay"] = replay(receipts, model["decisions"])
        result["utility_offline_replay"] = replay(receipts, read(root / "frozen-decisions.json"))
    write_json(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.parent != run.OUTPUT_ROOT.resolve():
        parser.error("choose an existing study")
    print(json.dumps(process(root, args.stage), indent=2))


if __name__ == "__main__":
    main()
