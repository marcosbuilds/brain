"""Recompute paired outcomes from persisted artifacts without calling a model provider."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from models.loran.training.train_v2 import OnnxScorerV2
from . import development as study, paired_policy as policy, run
from .run import canonical, inventory, sha


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def require(flag: bool, reason: str) -> None:
    if not flag:
        raise ValueError(reason)


def verify_cell(root: Path, task: dict, cell: dict, row: dict, *, dev: bool) -> dict:
    folder = root / "runs" / cell["run_id"]
    dispatch = read(folder / "dispatch.json")
    require(row == read(folder / "record.json"), "record mismatch")
    require(all(dispatch[k] == row[k] == v for k, v in cell.items()), "schedule mismatch")
    require(all(row[k] == dispatch[k] for k in ("strategy", "policy", "prompt_sha256")), "dispatch mismatch")
    before, after = inventory(root / "baseline" / task["id"]), inventory(folder / "workspace")
    require(sha(canonical(before)) == row["before_sha256"] == task["snapshot_sha256"], "source drift")
    require(sha(canonical(after)) == row["after_sha256"], "workspace drift")
    require(run.check_edits(before, after, task["allowed_files"]) == row["edits"], "scope mismatch")
    result = read(folder / "execution/result.json")
    require(run.execution_metadata(result) == row["execution"], "gateway record mismatch")
    require(result["status"] == "completed" and result["sandbox_preflight"]["passed"]
            and result["sandbox"] == "workspace-write" and result["windows_sandbox"] == "mxc"
            and result["model_requested"] == "gpt-6-luna" and result["effort_requested"] == "max",
            "unexpected gateway environment")
    receipt = read(folder / "grade/receipt.json")
    expected = task if dev else task["baseline_receipt"]
    require(receipt == row["receipt"] and receipt["grader_sha256"] == expected["grader_sha256"],
            "grader mismatch")
    require(receipt["status"] in {"passed", "failed"}, "unscorable")
    success = receipt["status"] == "passed" and row["edits"]["valid"]
    require(row["success" if dev else "objective_success"] is success, "inconsistent objective")
    return {"task": task["id"], "rep": cell["rep" if dev else "repetition"], "arm": row["arm"],
            "strategy": row["strategy"], "success": success, "wall_ms": row["wall_ms"],
            "prompt": row["prompt_sha256"], "checks": receipt["checks_passed"],
            "total": receipt["checks_total"], **row["execution"]["usage"],
            "added_test_file": any(p.startswith("tests/") and p not in before for p in after)}


def summarize(rows: list[dict]) -> dict:
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        stats = {}
        for key in ("wall_ms", "input_tokens", "cached_input_tokens", "output_tokens"):
            stats[key] = sum(r[key] for r in group) if all(r[key] is not None for r in group) else None
        result[arm] = {"runs": len(group), "success": sum(r["success"] for r in group),
                       "strategies": dict(Counter(r["strategy"] for r in group)),
                       "added_test_file": sum(r["added_test_file"] for r in group),
                       "checks": sum(r["checks"] for r in group), "total": sum(r["total"] for r in group),
                       **stats}
    return result


def contrast(rows: list[dict], router: str, control: str) -> dict:
    def by_pair(arm):
        group = [r for r in rows if r["arm"] == arm]
        index = {(r["task"], r["rep"]): r for r in group}
        require(len(group) == len(index), "duplicate paired execution")
        return index

    a, b = by_pair(router), by_pair(control)
    require(bool(a) and set(a) == set(b), "missing paired execution")
    passed = [k for k in a if a[k]["success"] and b[k]["success"]]
    deltas = {}
    for metric in ("wall_ms", "input_tokens", "output_tokens"):
        if not passed or any(r[k][metric] is None for r in (a, b) for k in passed):
            deltas[metric] = None
            continue
        x, y = (sum(r[k][metric] for k in passed) for r in (a, b))
        deltas[metric] = {"router": x, "control": y, "relative_change": (x / y - 1) if y else None,
                          "lower_in_pairs": sum(a[k][metric] < b[k][metric] for k in passed)}
    return {"pairs": len(a), "same_prompt": sum(a[k]["prompt"] == b[k]["prompt"] for k in a),
            "router_only": sum(a[k]["success"] and not b[k]["success"] for k in a),
            "control_only": sum(b[k]["success"] and not a[k]["success"] for k in a),
            "neither": sum(not a[k]["success"] and not b[k]["success"] for k in a),
            "both_pass": len(passed), "resources_on_joint_success": deltas}


def count_domain(models: dict, timeout: float) -> dict:
    """Enumerate the finite encoder domain of this experiment, not a task sample.

    The only state inputs that vary are two integer counts divided by 128
    and clipped to 1 in features.py. Use the actual encoder at every point.
    """
    maximum = {"source_ref_count": 128, "evidence_count": 128}
    clipped = {"source_ref_count": 10000, "evidence_count": 10000}
    require(np.array_equal(policy.features(maximum, timeout), policy.features(clipped, timeout)),
            "state clipping changed")
    result = {key: {"choices": Counter(), "ties": 0, "min_gap": float("inf"), "max_gap": -float("inf")}
              for key in models}
    for definitions in range(129):
        matrix = np.vstack([policy.features({"source_ref_count": definitions, "evidence_count": tests}, timeout)
                            for tests in range(129)])
        for key, model in models.items():
            scores = model.score_features(matrix).reshape(-1, 2)
            gap = scores[:, 1] - scores[:, 0]
            stats = result[key]
            stats["min_gap"] = min(stats["min_gap"], float(gap.min()))
            stats["max_gap"] = max(stats["max_gap"], float(gap.max()))
            stats["ties"] += int((np.abs(gap) <= 1e-6).sum())
            stats["choices"].update(policy.STRATEGIES[int(v > 1e-6)] for v in gap)
    return {"encoded_count_combinations": 129 ** 2, "additional_real_executions": 0, "models": result}


def inspect_domain(root: Path) -> dict:
    from .delivery import MODEL as SECONDARY

    spec = read(root / "protocol.json")
    require(spec["runner_hashes"] == study.runner_hashes(), "runner source drift")
    primary, secondary = read(root / "training.json"), read(root / "delivery/training.json")
    models = {"utility": OnnxScorerV2(root / study.MODEL, expected_sha256=primary["onnx_sha256"])}
    if secondary["trained"]:
        models["saved_test"] = OnnxScorerV2(root / "delivery" / SECONDARY, expected_sha256=secondary["onnx_sha256"])
    result = count_domain(models, spec["timeout"])
    result["artifacts"] = {k: v.sha256 for k, v in models.items()}
    run.write_json(root / "count-domain.json", result)
    return result


def audit(root: Path) -> dict:
    protocol, report = read(root / "protocol.json"), read(root / "report.json")
    dev = protocol.get("study") == "loran-v2-codex-development-1"
    tasks = {t["id"]: t for t in protocol["tasks"]}
    planned, records = protocol["schedule"], report["runs"]
    require(len(planned) == len(records) == len(set(c["run_id"] for c in planned)), "incomplete matrix")
    extra = {}
    if dev:
        require(report["complete"] and sha(canonical(protocol)) == report["protocol_sha256"], "protocol mismatch")
        require(study.runner_hashes() == protocol["runner_hashes"], "runner source drift")
        fit, frozen = read(root / "training.json"), read(root / "frozen-decisions.json")
        first_dispatch = min((root / "runs" / c["run_id"] / "dispatch.json").stat().st_mtime_ns
                             for c in planned if c["split"] == "test")
        require((root / "frozen-decisions.json").stat().st_mtime_ns <= first_dispatch, "unexpected freeze order")
        require(sha(canonical(frozen)) == report["frozen_decisions_sha256"], "policy changed")
        model = OnnxScorerV2(root / study.MODEL, expected_sha256=fit["onnx_sha256"])
        inputs, advantages = [], []
        for pair in fit["pairs"]:
            task = tasks[pair["task_id"]]
            require(pair["split"] == task["split"] != "test", "test contamination")
            arm_rows = {r["arm"]: r for r in records if r["task_id"] == task["id"]}
            ordered = [arm_rows[s] for s in policy.STRATEGIES]
            require([sha(canonical(r)) for r in ordered] == pair["record_sha256"], "training record drift")
            require(pair["target"] == policy.target(*ordered), "wrong training target")
            if task["split"] == "train":
                inputs.append(policy.features(task["state"], protocol["timeout"]))
                advantages.append(pair["target"])
        require([p["task_id"] for p in fit["pairs"]] == [t["id"] for t in tasks.values() if t["split"] != "test"],
                "training coverage mismatch")
        retrained, details = policy.fit_head(inputs, advantages)
        require(details == fit["fit"], "retrained weights differ")
        for task in tasks.values():
            require(policy.observe(root / "baseline" / task["id"], task) == task["state"], "state mismatch")
            x = policy.features(task["state"], protocol["timeout"])
            decision = policy.choose(model, x)
            require(abs(decision["advantage"] - policy.choose(retrained, x)["advantage"]) < 1e-5,
                    "artifact differs from retrained model")
            if task["split"] == "test":
                require(frozen[task["id"]] == {**decision, "onnx_sha256": model.sha256}, "decision drift")
        require(fit["fixed_control_chosen_on_train"] == policy.fixed_control(fit["pairs"]), "wrong control")
        extra = {"train_selected_control": fit["fixed_control_chosen_on_train"],
                 "fit_and_decisions_ms": report["fit_and_decisions_ms"], "weights_reproduced": True,
                 "freeze_order_evidence": "local file times only, no independent attestation"}
    rows = []
    for cell, record in zip(planned, records):
        task = tasks[cell["task_id"]]
        row = verify_cell(root, task, cell, record, dev=dev)
        if dev:
            decision = frozen[task["id"]] if cell["arm"] == study.ROUTED else None
            require(record["policy"] == decision and row["strategy"] == (decision or {}).get("strategy", cell["arm"]),
                    "wrong dispatch")
            require(row["prompt"] == task["prompts"][row["strategy"]], "wrong instruction")
            if cell["split"] != "test":
                continue
        else:
            require(row["prompt"] == protocol["prompt_hashes"][task["id"]][row["strategy"]], "wrong instruction")
        rows.append(row)
    router, controls = (study.ROUTED, policy.STRATEGIES) if dev else ("loran_v1", ("direct", "fixed_test_first"))
    return {"audited": len(records), "comparison_rows": len(rows), **extra, "arms": summarize(rows),
            "by_task": {k: summarize([r for r in rows if r["task"] == k]) for k in sorted({r["task"] for r in rows})},
            "versus": {control: contrast(rows, router, control) for control in controls}}


def audit_delivery(root: Path) -> dict:
    """Recheck the saved-test claims and refit the separate MLP from the original receipts."""
    from . import delivery

    spec = read(root / "protocol.json")
    dev = spec.get("study") == "loran-v2-codex-development-1"
    trial = spec.get("study") == "saved-test-instruction-repair"
    cases = spec["tasks"] if trial else {t["id"]: t for t in spec["tasks"]}
    train, public = [], []
    rechecked = 0
    for c in spec["schedule"]:
        folder = root / "runs" / c["run_id"]
        t = cases[c["task_id"]]
        row = read(folder / "record.json")
        path = root / "delivery" / c["run_id"]
        require((path / "result.json").is_file(), "missing secondary outcome")
        item = delivery.collect(root, t, c, row, dev=dev or trial)
        require(item["primary"] == row["success" if dev or trial else "objective_success"], "primary drift")
        require((item["task"], item["rep"], item["arm"]) ==
                (t["id"], c["rep" if dev or trial else "repetition"], c["arm"]), "secondary record drift")
        detected = False
        if item["binding"]["files"] and row["edits"]["valid"]:
            for stage, source in (("before", root / "baseline" / t["id"]), ("after", folder / "workspace")):
                saved = path / stage
                expected = {p: d for p, d in inventory(source).items() if p.startswith(("data/", "braincore/"))}
                expected.update({p: sha((folder / "workspace" / p).read_bytes()) for p in item["binding"]["files"]})
                require(inventory(saved) == expected, "saved-test inputs changed")
                require(delivery._test(saved) == item[stage], "red/green test replay differed")
                rechecked += 1
            detected = delivery.detected(item["before"], item["after"])
        require(item["detects_regression"] == detected and item["full_delivery"] == (detected and item["primary"]),
                "secondary label mismatch")
        (train if dev and c["split"] != "test" else public).append(item)
    result = {"verified_receipts": len(train) + len(public), "container_replays": rechecked}
    if dev:
        saved = read(root / "delivery/training.json")
        with TemporaryDirectory(prefix="refit-", dir=root) as temp:
            refit = delivery.fit_secondary(Path(temp), spec, train)
            require(json.loads(canonical(refit)) == saved, "secondary model does not reproduce")
        if saved["trained"]:
            require(sha((root / "delivery" / delivery.MODEL).read_bytes()) == saved["onnx_sha256"], "MLP changed")
            result["mlp_refit_verified"] = True
        result["mlp_replay"] = delivery.replay(public, saved["decisions"]) if saved["trained"] else None
    if trial:
        trial_rows = read(root / "report.json")["runs"]
        require(len(trial_rows) == len(public) and all(
            item["full_delivery"] == row["success"] and item["arm"] == row["arm"]
            and item["task"] == row["task"] for item, row in zip(public, trial_rows)
        ), "trial delivery mismatch")
    else:
        saved_summary = read(root / "delivery/summary.json")
        for arm in {item["arm"] for item in public}:
            group = [item for item in public if item["arm"] == arm]
            require(saved_summary[arm] == {"observations": len(group),
                                            "saved_tests": sum(bool(r["binding"]["files"]) for r in group),
                                            "full_delivery": sum(r["full_delivery"] for r in group)}, "summary drift")
        if dev:
            require(saved_summary.get("mlp_offline_replay") == result["mlp_replay"], "MLP replay mismatch")
            require(saved_summary["utility_offline_replay"] == delivery.replay(public, read(root / "frozen-decisions.json")),
                    "utility replay mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recheck-delivery", action="store_true")
    parser.add_argument("--count-domain", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if root.parent != run.OUTPUT_ROOT.resolve():
        parser.error("choose an existing study")
    if args.count_domain:
        print(json.dumps(inspect_domain(root), indent=2))
        return
    trial = read(root / "protocol.json").get("study") == "saved-test-instruction-repair"
    data = {} if trial else audit(root)
    if args.recheck_delivery or trial:
        data["delivery"] = audit_delivery(root)
    run.write_json(root / "audit.json", data)
    print(json.dumps({k: v for k, v in data.items() if k != "by_task"}, indent=2))


if __name__ == "__main__":
    main()
