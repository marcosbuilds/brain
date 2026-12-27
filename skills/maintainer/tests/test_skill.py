#!/usr/bin/env python3
"""Small dependency-free self-checks for the package scripts."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SkillTests(unittest.TestCase):
    def test_package_validation_passes(self):
        module = load_script("validate_skill.py")
        report = module.validate(ROOT)
        self.assertTrue(report["valid"], report["issues"])

    def test_doc_audit_detects_broken_local_link(self):
        module = load_script("audit_docs.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "note.md").write_text("# Note\n\n[missing](nope.md)\n", encoding="utf-8")
            report = module.build_report(root)
            issues = report["file_reports"][0]["issues"]
            self.assertTrue(any("broken_local_link" in issue for issue in issues))

    def test_repo_scan_is_signals_only(self):
        module = load_script("scan_repo.py")
        report = module.build_report(ROOT, limit=3)
        self.assertTrue(report["signals_only"])
        self.assertIn("summary", report)


if __name__ == "__main__":
    unittest.main()
