#!/usr/bin/env python3
"""Audit Markdown structure, IDs, links and common knowledge-card fields."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlparse


DEFAULT_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        "__pycache__",
        "node_modules",
        "vendor",
        "dist",
        "build",
        "target",
        "local",
        "bin",
        "obj",
    }
)

ID_RE = re.compile(r"(?im)^\s*(?:id|identifier)\s*:\s*['\"]?([A-Z][A-Z0-9_-]+)['\"]?\s*$")
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^#{1,6}\s+\S")
REQUIRED_FIELDS = {"id", "type", "status"}


def markdown_files(root: Path, excluded_dirs=DEFAULT_EXCLUDED_DIRS):
    for current, directories, filenames in os.walk(root):
        directories[:] = sorted(name for name in directories if name not in excluded_dirs)
        for name in sorted(filenames):
            if name.lower().endswith(".md"):
                yield Path(current) / name


def audit_file(root: Path, path: Path) -> dict:
    relative = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    issues: list[str] = []
    if not text.lstrip().startswith("#") and not text.lstrip().startswith("---"):
        issues.append("missing_top_level_heading_or_front_matter")
    headings = [line for line in text.splitlines() if line.startswith("#")]
    if not headings:
        issues.append("no_heading")
    if "  " in text and re.search(r"^\s*$", text, re.M):
        pass
    local_links = []
    for target in LINK_RE.findall(text):
        parsed = urlparse(target)
        if parsed.scheme in {"http", "https", "mailto"} or target.startswith("#"):
            continue
        clean = target.split("#", 1)[0]
        target_path = (path.parent / clean).resolve()
        local_links.append(clean)
        if not target_path.exists():
            issues.append(f"broken_local_link:{clean}")
    ids = ID_RE.findall(text)
    field_names = {m.group(1).lower() for m in re.finditer(r"(?im)^\s*([a-z][a-z0-9_]*)\s*:", text)}
    if ids and not REQUIRED_FIELDS.issubset(field_names):
        missing = sorted(REQUIRED_FIELDS - field_names)
        issues.append("knowledge_card_missing_fields:" + ",".join(missing))
    return {
        "path": relative,
        "lines": len(text.splitlines()),
        "headings": len(headings),
        "ids": ids,
        "local_links": local_links,
        "issues": issues,
    }


def build_report(root: Path, excluded_dirs=DEFAULT_EXCLUDED_DIRS) -> dict:
    files = [audit_file(root, path) for path in markdown_files(root, excluded_dirs)]
    seen: dict[str, list[str]] = {}
    for item in files:
        for identifier in item["ids"]:
            seen.setdefault(identifier, []).append(item["path"])
    duplicates = {key: value for key, value in seen.items() if len(value) > 1}
    return {
        "schema_version": 1,
        "root": str(root),
        "files": len(files),
        "duplicate_ids": duplicates,
        "issues": sum(len(item["issues"]) for item in files) + len(duplicates),
        "file_reports": files,
    }


def print_text(report: dict) -> None:
    print("Documentation audit (signals, not semantic proof)")
    print(f"Markdown files: {report['files']} | Issues: {report['issues']}")
    if report["duplicate_ids"]:
        print("\nDuplicate IDs:")
        for identifier, paths in report["duplicate_ids"].items():
            print(f"  {identifier}: {', '.join(paths)}")
    print("\nFile findings:")
    any_issue = False
    for item in report["file_reports"]:
        if item["issues"]:
            any_issue = True
            print(f"  {item['path']}")
            for issue in item["issues"]:
                print(f"    - {issue}")
    if not any_issue and not report["duplicate_ids"]:
        print("  none")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        metavar="NAME",
        help="additional directory name to prune (can be repeated)",
    )
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    report = build_report(root, DEFAULT_EXCLUDED_DIRS.union(args.exclude_dir))
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
