#!/usr/bin/env python3
"""Validate the installable skill package without external dependencies."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


REQUIRED = [Path("SKILL.md"), Path("agents/openai.yaml")]
REFERENCE_RE = re.compile(r"`(references/[^`]+|scripts/[^`]+|templates/[^`]+)`")


def validate(root: Path) -> dict:
    issues: list[str] = []
    for relative in REQUIRED:
        if not (root / relative).is_file():
            issues.append(f"missing:{relative.as_posix()}")
    skill = root / "SKILL.md"
    if skill.exists():
        text = skill.read_text(encoding="utf-8", errors="replace")
        if not text.startswith("---\n"):
            issues.append("SKILL.md:missing_front_matter")
        if "name: maintainer" not in text:
            issues.append("SKILL.md:wrong_or_missing_name")
        for reference in REFERENCE_RE.findall(text):
            if not (root / reference).exists():
                issues.append(f"SKILL.md:missing_referenced_path:{reference}")
    yaml_file = root / "agents/openai.yaml"
    if yaml_file.exists():
        yaml_text = yaml_file.read_text(encoding="utf-8", errors="replace")
        for marker in ("display_name:", "short_description:", "default_prompt:"):
            if marker not in yaml_text:
                issues.append(f"agents/openai.yaml:missing:{marker}")
    forbidden = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".md", ".yaml", ".py"}:
            text = path.read_text(encoding="utf-8", errors="replace").lower()
            forbidden_terms = ("b" + "rain view",)
            for term in forbidden_terms:
                if term in text:
                    forbidden.append(f"{path.relative_to(root).as_posix()}:{term}")
    if forbidden:
        issues.extend(f"forbidden_project_reference:{item}" for item in forbidden)
    return {
        "schema_version": 1,
        "root": str(root),
        "valid": not issues,
        "files": sum(1 for path in root.rglob("*") if path.is_file()),
        "issues": issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2
    report = validate(root)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("Skill package validation")
        print(f"Valid: {report['valid']} | Files: {report['files']}")
        for issue in report["issues"] or ["none"]:
            print(f"  - {issue}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
