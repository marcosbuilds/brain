#!/usr/bin/env python3
"""Create a conservative, dependency-free repository triage report.

This script deliberately reports signals rather than quality verdicts. It does
not parse languages and should be followed by source inspection and tests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


EXTENSIONS = {
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".kt": "kotlin",
    ".php": "php",
    ".py": "python",
    ".rb": "ruby",
    ".rs": "rust",
    ".sh": "shell",
    ".swift": "swift",
    ".ts": "typescript",
    ".tsx": "typescript",
}

IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "target",
    ".next",
    "coverage",
}

BRANCH_RE = re.compile(
    r"\b(if|elif|else|for|while|case|catch|except|match|switch|when|and|or)\b"
)
TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b", re.IGNORECASE)


def iter_source_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        try:
            relative_parts = path.relative_to(root).parts
        except ValueError:
            continue
        if any(part in IGNORE_DIRS for part in relative_parts):
            continue
        yield path


def inspect_file(root: Path, path: Path) -> dict:
    relative = path.relative_to(root).as_posix()
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return {
            "path": relative,
            "language": EXTENSIONS[path.suffix.lower()],
            "readable": False,
            "lines": 0,
            "non_empty_lines": 0,
            "long_lines": 0,
            "todo_markers": 0,
            "branch_signals": 0,
            "score": 0,
        }

    lines = text.splitlines()
    non_empty = [line for line in lines if line.strip()]
    long_lines = sum(len(line) > 120 for line in lines)
    todo_markers = len(TODO_RE.findall(text))
    branch_signals = sum(len(BRANCH_RE.findall(line)) for line in lines)
    score = round(
        len(lines) / 200 + long_lines / 4 + todo_markers + max(0, branch_signals - 10) / 2,
        2,
    )
    return {
        "path": relative,
        "language": EXTENSIONS[path.suffix.lower()],
        "readable": True,
        "lines": len(lines),
        "non_empty_lines": len(non_empty),
        "long_lines": long_lines,
        "todo_markers": todo_markers,
        "branch_signals": branch_signals,
        "score": score,
    }


def build_report(root: Path, limit: int) -> dict:
    files = [inspect_file(root, path) for path in iter_source_files(root)]
    by_language: dict[str, dict[str, int]] = {}
    for item in files:
        language = item["language"]
        stats = by_language.setdefault(language, {"files": 0, "lines": 0})
        stats["files"] += 1
        stats["lines"] += item["lines"]

    files.sort(key=lambda item: (-item["score"], item["path"]))
    return {
        "schema_version": 1,
        "root": str(root),
        "signals_only": True,
        "summary": {
            "files": len(files),
            "lines": sum(item["lines"] for item in files),
            "non_empty_lines": sum(item["non_empty_lines"] for item in files),
            "long_lines": sum(item["long_lines"] for item in files),
            "todo_markers": sum(item["todo_markers"] for item in files),
        },
        "languages": dict(sorted(by_language.items())),
        "hotspots": files[:limit],
    }


def print_text(report: dict) -> None:
    summary = report["summary"]
    print("Repository triage signals (not a quality verdict)")
    print(f"Files: {summary['files']} | Lines: {summary['lines']} | Non-empty: {summary['non_empty_lines']}")
    print(f"Long lines >120: {summary['long_lines']} | TODO/FIXME/HACK/XXX: {summary['todo_markers']}")
    print("\nLanguages:")
    for language, stats in report["languages"].items():
        print(f"  {language}: {stats['files']} files, {stats['lines']} lines")
    print("\nCandidate hotspots:")
    if not report["hotspots"]:
        print("  none")
        return
    for item in report["hotspots"]:
        print(
            "  {path} [{language}] score={score} lines={lines} long={long_lines} "
            "branches={branch_signals} markers={todo_markers}".format(**item)
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", help="repository root")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--limit", type=int, default=20, help="number of hotspots to report")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    if args.limit < 1:
        print("error: --limit must be positive", file=sys.stderr)
        return 2

    report = build_report(root, args.limit)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
