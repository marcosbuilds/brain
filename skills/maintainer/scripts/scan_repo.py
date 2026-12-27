#!/usr/bin/env python3
"""Produce conservative repository signals; never a quality verdict."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


LANGUAGES = {
    ".c": "c", ".cc": "cpp", ".cpp": "cpp", ".cs": "csharp",
    ".go": "go", ".java": "java", ".js": "javascript", ".jsx": "javascript",
    ".json": "json", ".kt": "kotlin", ".php": "php", ".py": "python",
    ".rb": "ruby", ".rs": "rust", ".sh": "shell", ".swift": "swift",
    ".toml": "toml", ".ts": "typescript", ".tsx": "typescript", ".yaml": "yaml",
    ".yml": "yaml",
}
IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules",
    "vendor", "dist", "build", "target", ".next", "coverage", ".tox",
}
TEST_PARTS = {"test", "tests", "spec", "specs", "__tests__"}
BRANCH_RE = re.compile(r"\b(if|elif|else|for|while|case|catch|except|match|switch|when|and|or)\b")
MARKER_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b", re.IGNORECASE)


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if any(part in IGNORE_DIRS for part in relative.parts):
            continue
        yield path, relative


def inspect(path: Path, relative: Path) -> dict:
    suffix = path.suffix.lower()
    language = LANGUAGES.get(suffix, "other")
    try:
        text = path.read_text(encoding="utf-8")
        readable = True
    except (UnicodeDecodeError, OSError):
        text = ""
        readable = False
    lines = text.splitlines()
    branches = sum(len(BRANCH_RE.findall(line)) for line in lines)
    long_lines = sum(len(line) > 120 for line in lines)
    markers = len(MARKER_RE.findall(text))
    complexity_signal = round(len(lines) / 200 + branches / 20 + long_lines / 5 + markers, 2)
    is_test = any(part.lower() in TEST_PARTS for part in relative.parts) or bool(
        re.search(r"(^|[_.-])(test|spec)([_.-]|$)", relative.name, re.I)
    )
    return {
        "path": relative.as_posix(),
        "language": language,
        "readable": readable,
        "lines": len(lines),
        "long_lines_over_120": long_lines,
        "branch_tokens": branches,
        "todo_markers": markers,
        "is_test_like": is_test,
        "hotspot_signal": complexity_signal,
    }


def build_report(root: Path, limit: int) -> dict:
    files = [inspect(path, relative) for path, relative in iter_files(root)]
    by_language: dict[str, dict[str, int]] = {}
    for item in files:
        stats = by_language.setdefault(item["language"], {"files": 0, "lines": 0})
        stats["files"] += 1
        stats["lines"] += item["lines"]
    files.sort(key=lambda item: (-item["hotspot_signal"], item["path"]))
    return {
        "schema_version": 2,
        "root": str(root),
        "signals_only": True,
        "summary": {
            "files": len(files),
            "lines": sum(item["lines"] for item in files),
            "test_like_files": sum(item["is_test_like"] for item in files),
            "long_lines_over_120": sum(item["long_lines_over_120"] for item in files),
            "todo_markers": sum(item["todo_markers"] for item in files),
        },
        "languages": dict(sorted(by_language.items())),
        "hotspots": files[:limit],
    }


def print_text(report: dict) -> None:
    summary = report["summary"]
    print("Repository signals (not a quality verdict)")
    print(
        f"Files: {summary['files']} | Lines: {summary['lines']} | "
        f"Test-like: {summary['test_like_files']}"
    )
    print(
        f"Long lines >120: {summary['long_lines_over_120']} | "
        f"TODO/FIXME/HACK/XXX: {summary['todo_markers']}"
    )
    print("\nLanguages:")
    for language, stats in report["languages"].items():
        print(f"  {language}: {stats['files']} files, {stats['lines']} lines")
    print("\nCandidate hotspots:")
    for item in report["hotspots"] or []:
        print(
            f"  {item['path']} [{item['language']}] signal={item['hotspot_signal']} "
            f"lines={item['lines']} branches={item['branch_tokens']} "
            f"long={item['long_lines_over_120']} markers={item['todo_markers']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir() or args.limit < 1:
        print("error: root must be a directory and limit must be positive", file=sys.stderr)
        return 2
    report = build_report(root, args.limit)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
