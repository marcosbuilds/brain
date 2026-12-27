"""Package first direct repairs with saved red/green tests, outside the product tree."""
from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import re
import shutil
import subprocess

from . import audit, delivery, development, run, tasks
from .audit import read, require


def diff(path: str, original: bytes | None, edited: bytes) -> bytes:
    """Generate an applicable review patch even if the new file has no final LF."""
    name = path.encode()
    src = b"a/" + name if original is not None else b"/dev/null"
    dst = b"b/" + name
    pieces = [b"diff --git a/" + name + b" " + dst + b"\n"]
    if original is None:
        pieces.append(b"new file mode 100644\n")
    for line in difflib.diff_bytes(difflib.unified_diff, (original or b"").splitlines(True),
                                   edited.splitlines(True), fromfile=src, tofile=dst):
        pieces.append(line if line.endswith(b"\n") else line + b"\n\\ No newline at end of file\n")
    return b"".join(pieces)


def package(root: Path, dest: Path) -> dict:
    spec = read(root / "protocol.json")
    require(spec["runner_hashes"] == development.runner_hashes(), "study source drift")
    cases = {t["id"]: t for t in spec["tasks"]}
    first = [c for c in spec["schedule"] if c["rep"] == 1 and c["arm"] == "minimal_patch"]
    require(len(cases) == len(first) == len({c["task_id"] for c in first}), "incomplete first controls")
    for c in first:
        require((root / "delivery" / c["run_id"] / "result.json").is_file(), "await first direct controls")
    dest.mkdir(parents=True, exist_ok=False)
    project = dest / "combined"
    included, skipped, files = [], [], {}
    for c in first:
        t = cases[c["task_id"]]
        folder = root / "runs" / c["run_id"]
        source = root / "baseline" / t["id"]
        row = read(folder / "record.json")
        item = delivery.collect(root, t, c, row, dev=True)
        if not item["full_delivery"]:
            skipped.append(c["task_id"])
            continue
        if not included:
            shutil.copytree(source / "braincore", project / "braincore")
            shutil.copytree(source / "data", project / "data")
        for rel in row["edits"]["changed_files"]:
            require(rel not in files, "two repairs edit the same file")
            require(rel in t["allowed_files"] or re.fullmatch(r"tests/test_[a-zA-Z0-9_]+\.py", rel),
                    "unexpected path in proposed patch")
            baseline, current = source / rel, run.BRAIN_ROOT / rel
            previous = baseline.read_bytes() if baseline.is_file() else None
            require((current.read_bytes() if current.is_file() else None) == previous, "current project drift")
            content = (folder / "workspace" / rel).read_bytes()
            content.decode("utf-8")
            files[rel] = diff(rel, previous, content)
            (project / rel).parent.mkdir(parents=True, exist_ok=True)
            (project / rel).write_bytes(content)
        included.append(c)
    require(bool(included), "no complete repairs")
    patch = dest / "brain-repairs.patch"
    patch.write_bytes(b"".join(files[k] for k in sorted(files)))
    subprocess.run(["git", "apply", "--check", str(patch.resolve())], cwd=run.WORKSPACE_ROOT, check=True)
    saved_tests = delivery._test(project)
    outcomes = {}
    for c in included:
        tid = c["task_id"]
        receipt = tasks.grade(tid, project, dest / "grade" / tid)
        require(receipt["grader_sha256"] == cases[tid]["grader_sha256"], "grader drift")
        outcomes[tid] = receipt
    result = {"applied_to_runtime": False, "review_only": True, "selected": included, "omitted": skipped,
              "patch_sha256": run.sha(patch.read_bytes()), "files": sorted(files), "git_apply_check": True,
              "saved_tests": saved_tests, "joint_grades": outcomes,
              "passed": saved_tests["ok"] and saved_tests["total"] > 0 and saved_tests["skipped"] == 0
                        and all(g["status"] == "passed" for g in outcomes.values())}
    run.write_json(dest / "review.json", result)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    root, dest = args.study.resolve(), args.destination.resolve()
    if root.parent != run.OUTPUT_ROOT.resolve() or dest.parent != root:
        p.error("place a fresh review directory inside the local study")
    with development.catalog():
        result = package(root, dest)
    print(result["passed"], len(result["selected"]), result["omitted"], result["saved_tests"])


if __name__ == "__main__":
    main()
