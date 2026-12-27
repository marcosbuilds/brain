#!/usr/bin/env python3
"""Audit Markdown structure, links and optional knowledge-card fields.

The checker is intentionally conservative. It reports mechanical problems and
does not judge whether a source actually supports a claim.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
IGNORE_DIRS = {".git", "node_modules", "dist", "build", "target", ".venv", "__pycache__"}
LINK_RE = re.compile(r"!?(?:\[[^\]]*\])\(([^)]+)\)")
BARE_URL_RE = re.compile(r"(?<![\[(])https?://[^\s)]+")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ID_RE = re.compile(r"\b(?:CLM|PAT|ANTI|EXP|ADR)-\d{3,}\b")


def markdown_files(root: Path):
    for path in sorted(root.rglob("*.md")):
        if any(part in IGNORE_DIRS for part in path.relative_to(root).parts):
            continue
        yield path


def local_target(root: Path, source: Path, target: str) -> Path | None:
    cleaned = target.split("#", 1)[0].strip()
    if not cleaned or cleaned.startswith(("http://", "https://", "mailto:")):
        return None
    candidate = (source.parent / cleaned).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def audit_file(root: Path, path: Path, required_fields: list[str]) -> dict:
    relative = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    headings = [HEADING_RE.match(line).group(2) for line in lines if HEADING_RE.match(line)]
    h1_count = sum(line.startswith("# ") for line in lines)
    links = []
    broken_links = []
    for match in LINK_RE.finditer(text):
        target = match.group(1).strip().strip("<>")
        links.append(target)
        target_path = local_target(root, path, target)
        if target_path is not None and not target_path.exists():
            broken_links.append(target)

    normalized = text.lower()
    missing_fields = [field for field in required_fields if field.lower() not in normalized]
    ids = sorted(set(ID_RE.findall(text)))
    return {
        "path": relative,
        "lines": len(lines),
        "h1_count": h1_count,
        "headings": headings,
        "links": len(links),
        "broken_links": broken_links,
        "bare_urls": BARE_URL_RE.findall(text),
        "ids": ids,
        "missing_required_fields": missing_fields,
        "empty": not text.strip(),
    }


def build_report(root: Path, required_fields: list[str]) -> dict:
    files = [audit_file(root, path, required_fields) for path in markdown_files(root)]
    id_locations: dict[str, list[str]] = {}
    for item in files:
        for identifier in item["ids"]:
            id_locations.setdefault(identifier, []).append(item["path"])
    duplicate_ids = {
        identifier: paths for identifier, paths in id_locations.items() if len(paths) > 1
    }
    return {
        "schema_version": 1,
        "root": str(root),
        "summary": {
            "files": len(files),
            "empty_files": sum(item["empty"] for item in files),
            "files_without_h1": sum(item["h1_count"] == 0 for item in files),
            "broken_links": sum(len(item["broken_links"]) for item in files),
            "bare_urls": sum(len(item["bare_urls"]) for item in files),
            "missing_required_fields": sum(len(item["missing_required_fields"]) for item in files),
            "duplicate_ids": len(duplicate_ids),
        },
        "required_fields": required_fields,
        "duplicate_ids": duplicate_ids,
        "files": files,
    }


def print_text(report: dict) -> None:
    summary = report["summary"]
    print("Markdown documentation audit (mechanical signals only)")
    print(
        "Files: {files} | Empty: {empty_files} | Without H1: {files_without_h1} | "
        "Broken links: {broken_links} | Bare URLs: {bare_urls} | Missing fields: "
        "{missing_required_fields} | Duplicate IDs: {duplicate_ids}".format(**summary)
    )
    if report["duplicate_ids"]:
        print("\nDuplicate IDs:")
        for identifier, paths in sorted(report["duplicate_ids"].items()):
            print(f"  {identifier}: {', '.join(paths)}")
    print("\nFiles needing attention:")
    found = False
    for item in report["files"]:
        problems = []
        if item["empty"]:
            problems.append("empty")
        if item["h1_count"] == 0:
            problems.append("no H1")
        if item["broken_links"]:
            problems.append(f"broken links={len(item['broken_links'])}")
        if item["missing_required_fields"]:
            problems.append("missing=" + ",".join(item["missing_required_fields"]))
        if problems:
            found = True
            print(f"  {item['path']}: {'; '.join(problems)}")
    if not found:
        print("  none")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--required-fields",
        default="",
        help="comma-separated fields to require in every Markdown file",
    )
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    required = [field.strip() for field in args.required_fields.split(",") if field.strip()]
    report = build_report(root, required)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
