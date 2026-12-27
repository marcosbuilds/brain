#!/usr/bin/env python3
"""Report conservative risk signals from the current Git diff."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


SECRET_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA|EC|OPENSSH|PRIVATE) KEY-----"),
    "token_assignment": re.compile(r"(?i)\b(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"]{12,}"),
    "cloud_key": re.compile(r"AKIA[0-9A-Z]{16}"),
}


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, text=True, capture_output=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout


def build_report(root: Path) -> dict:
    status = git(root, "status", "--short").splitlines()
    names = git(root, "diff", "--name-status").splitlines()
    stat = git(root, "diff", "--stat").strip()
    patch = git(root, "diff", "--no-color")
    secret_hits = []
    for name, pattern in SECRET_PATTERNS.items():
        if pattern.search(patch):
            secret_hits.append(name)
    added = sum(1 for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in patch.splitlines() if line.startswith("-") and not line.startswith("---"))
    return {
        "schema_version": 1,
        "root": str(root),
        "signals_only": True,
        "working_tree_status": status,
        "changed_files": names,
        "additions": added,
        "deletions": removed,
        "stat": stat,
        "secret_pattern_hits": secret_hits,
        "large_diff": added + removed > 1000,
        "review_questions": [
            "Does the diff touch unrelated files?",
            "Are public contracts or data formats changing?",
            "Are retries, timeouts and unknown results handled?",
            "Do tests distinguish plausible wrong behavior?",
            "Was any external effect verified independently?",
        ],
    }


def print_text(report: dict) -> None:
    print("Change audit (signals, not approval)")
    print(f"Added: {report['additions']} | Removed: {report['deletions']} | Large diff: {report['large_diff']}")
    print(f"Secret pattern hits: {', '.join(report['secret_pattern_hits']) or 'none detected'}")
    print("\nChanged files:")
    for item in report["changed_files"] or ["none"]:
        print(f"  {item}")
    print("\nReview questions:")
    for question in report["review_questions"]:
        print(f"  - {question}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    try:
        report = build_report(root)
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
