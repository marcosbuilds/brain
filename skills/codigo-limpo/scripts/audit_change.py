#!/usr/bin/env python3
"""Audit the current Git diff for review signals.

This tool does not decide whether a change is correct. It exposes diff size,
test coverage of the change, risky paths, whitespace errors and suspicious
added-line patterns so a maintainer can focus review effort.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


TEST_RE = re.compile(r"(^|/)(test|tests|spec|specs)(/|$)|(^|[._-])(test|spec)([._-]|$)", re.I)
RISK_RE = re.compile(
    r"(^|/)(auth|security|permission|policy|migration|migrations|deploy|infra|secret|credential)"
    r"(/|$)|(^|[._-])(auth|security|permission|policy|migration|deploy|secret|credential)([._-]|$)",
    re.I,
)
SECRET_RE = re.compile(r"(?i)(api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*[\"'][^\"']{8,}[\"']")


def run_git(root: Path, *args: str) -> tuple[int, str, str]:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.returncode, result.stdout, result.stderr


def parse_diff(diff: str) -> dict:
    files: set[str] = set()
    added_lines: list[str] = []
    removed_lines = 0
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            files.add(line[6:])
        elif line.startswith("+") and not line.startswith("+++"):
            added_lines.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            removed_lines += 1
    test_files = sorted(path for path in files if TEST_RE.search(path))
    risky_files = sorted(path for path in files if RISK_RE.search(path))
    suspicious_added = [line for line in added_lines if SECRET_RE.search(line)]
    source_files = sorted(
        path for path in files if Path(path).suffix.lower() in {
            ".c", ".cc", ".cpp", ".cs", ".go", ".java", ".js", ".jsx", ".kt",
            ".php", ".py", ".rb", ".rs", ".sh", ".swift", ".ts", ".tsx"
        }
    )
    return {
        "files": sorted(files),
        "source_files": source_files,
        "test_files": test_files,
        "risky_files": risky_files,
        "added_lines": len(added_lines),
        "removed_lines": removed_lines,
        "suspicious_added_lines": suspicious_added,
    }


def untracked_paths(status: str) -> list[str]:
    return sorted(
        line[3:].strip()
        for line in status.splitlines()
        if line.startswith("?? ") and line[3:].strip()
    )


def inspect_untracked(root: Path, paths: list[str]) -> dict:
    added_lines = 0
    suspicious_added: list[str] = []
    for relative in paths:
        path = (root / relative).resolve()
        try:
            path.relative_to(root.resolve())
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        added_lines += len(text.splitlines())
        suspicious_added.extend(line for line in text.splitlines() if SECRET_RE.search(line))
    return {"added_lines": added_lines, "suspicious_added_lines": suspicious_added}


def build_report(root: Path, max_added: int) -> dict:
    status_code, status, status_error = run_git(root, "status", "--short")
    if status_code != 0:
        return {
            "schema_version": 1,
            "git_available": False,
            "root": str(root),
            "warning": status_error.strip() or "not a Git repository",
        }
    diff_code, diff, diff_error = run_git(root, "diff", "--no-ext-diff", "--unified=0")
    check_code, _, check_error = run_git(root, "diff", "--check")
    parsed = parse_diff(diff)
    new_paths = untracked_paths(status)
    untracked = inspect_untracked(root, new_paths)
    parsed["files"] = sorted(set(parsed["files"]) | set(new_paths))
    parsed["source_files"] = sorted(
        set(parsed["source_files"])
        | {
            path for path in new_paths if Path(path).suffix.lower() in {
                ".c", ".cc", ".cpp", ".cs", ".go", ".java", ".js", ".jsx", ".kt",
                ".php", ".py", ".rb", ".rs", ".sh", ".swift", ".ts", ".tsx"
            }
        }
    )
    parsed["test_files"] = sorted(
        set(parsed["test_files"]) | {path for path in new_paths if TEST_RE.search(path)}
    )
    parsed["risky_files"] = sorted(
        set(parsed["risky_files"]) | {path for path in new_paths if RISK_RE.search(path)}
    )
    parsed["added_lines"] += untracked["added_lines"]
    parsed["suspicious_added_lines"].extend(untracked["suspicious_added_lines"])
    parsed.update(
        {
            "schema_version": 1,
            "git_available": True,
            "root": str(root),
            "worktree_status_lines": len([line for line in status.splitlines() if line.strip()]),
            "diff_command_ok": diff_code == 0,
            "diff_error": diff_error.strip(),
            "whitespace_check_ok": check_code == 0,
            "whitespace_check_error": check_error.strip(),
            "large_change": parsed["added_lines"] > max_added,
            "source_change_without_test_change": bool(parsed["source_files"] and not parsed["test_files"]),
        }
    )
    return parsed


def print_text(report: dict) -> None:
    if not report.get("git_available"):
        print("Change audit unavailable: " + report.get("warning", "unknown Git error"))
        return
    print("Git change audit (signals only)")
    print(
        f"Files: {len(report['files'])} | Added: {report['added_lines']} | "
        f"Removed: {report['removed_lines']} | Tests changed: {len(report['test_files'])}"
    )
    print(f"Whitespace check: {'ok' if report['whitespace_check_ok'] else 'attention needed'}")
    print(f"Risky paths: {len(report['risky_files'])} | Large change: {report['large_change']}")
    print(f"Source change without test change: {report['source_change_without_test_change']}")
    if report["risky_files"]:
        print("Risky paths:")
        for path in report["risky_files"]:
            print(f"  {path}")
    if report["suspicious_added_lines"]:
        print("Suspicious added lines (inspect; false positives are possible):")
        for line in report["suspicious_added_lines"]:
            print(f"  {line}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--max-added", type=int, default=400)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    if args.max_added < 1:
        print("error: --max-added must be positive", file=sys.stderr)
        return 2
    report = build_report(root, args.max_added)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
