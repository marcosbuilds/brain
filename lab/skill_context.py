"""Load user-provided software skills only for software engineering tasks."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable


_SOFTWARE_DOMAINS = frozenset({
    "concept.task_code", "concept.task_debug", "concept.task_test",
})
_DOMAIN_PRIORITY = (
    "concept.task_code", "concept.task_debug", "concept.task_test",
)

_PACKAGES = {
    "skill.codigo_limpo": {
        "directory": "codigo-limpo",
        "references": {
            "concept.task_code": (
                "references/brain-engineering.md",
                "references/review-protocol.md",
            ),
            "concept.task_debug": (
                "references/evidence-and-tradeoffs.md",
                "references/review-protocol.md",
            ),
            "concept.task_test": (
                "references/evidence-and-tradeoffs.md",
                "references/review-protocol.md",
            ),
        },
    },
    "skill.maintainer": {
        "directory": "maintainer",
        "references": {
            "concept.task_code": (
                "references/architecture.md",
                "references/refactoring.md",
            ),
            "concept.task_debug": (
                "references/evidence.md",
                "references/review.md",
            ),
            "concept.task_test": (
                "references/evidence.md",
                "references/testing.md",
            ),
        },
    },
}

_COMPACT_RULES = {
    "skill.codigo_limpo": (
        "Preserve unrelated work; inspect the contract; make the smallest change that fixes the observed behavior; "
        "verify plausible failure cases and report evidence and limits."
    ),
    "skill.maintainer": (
        "Keep Brain authority, state and effects in the runtime; validate typed actions; make pause, cancellation, "
        "unknown results and recovery explicit; never claim an unobserved effect."
    ),
}
_MAX_CONTEXT_CHARS = 1_600


@dataclass(frozen=True)
class LoadedSkillContext:
    payload: str
    skill_ids: tuple[str, ...]
    source_hashes: tuple[tuple[str, str], ...]


class SkillPackageLoader:
    """Resolve package text from the Brain tree without executing package code."""

    def __init__(self, brain_root: str | Path) -> None:
        self.brain_root = Path(brain_root).resolve()
        self.package_root = (self.brain_root / "skills").resolve()
        if not self.package_root.is_relative_to(self.brain_root):
            raise ValueError("skill package root escapes the Brain directory")

    def load(self, task_domains: Iterable[str]) -> LoadedSkillContext | None:
        observed = frozenset(task_domains)
        matched = tuple(sorted(observed & _SOFTWARE_DOMAINS))
        if not matched:
            return None
        primary_domain = next(domain for domain in _DOMAIN_PRIORITY if domain in observed)

        packages: list[dict[str, object]] = []
        hashes: list[tuple[str, str]] = []
        total_chars = 0
        for skill_id, config in _PACKAGES.items():
            directory = str(config["directory"])
            references = config["references"]
            selected_refs = tuple(dict.fromkeys(
                reference
                for reference in references.get(primary_domain, ())
            ))
            paths = ("SKILL.md", *selected_refs)
            for relative in paths:
                source = (self.package_root / directory / relative).resolve()
                if not source.is_relative_to(self.package_root):
                    raise ValueError("skill source escapes the Brain skill directory")
                text = source.read_text(encoding="utf-8")
                if len(text) > 24_000:
                    raise ValueError("skill source is too large for lab context")
                total_chars += len(text)
                if total_chars > 70_000:
                    raise ValueError("selected skill packages exceed the lab context budget")
                source_name = f"{directory}/{relative}"
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                hashes.append((source_name, digest))
            version_path = self.package_root / directory / "VERSION"
            version = version_path.read_text(encoding="utf-8").strip() if version_path.exists() else "user-package"
            packages.append({
                "id": skill_id,
                "version": version,
                "matched_task_domains": list(matched),
                "rule": _COMPACT_RULES[skill_id],
            })

        payload = json.dumps({
            "schema": "brain-lab-skill-packages-v1",
            "activation": "software_engineering_task_domains_only",
            "packages": packages,
        }, ensure_ascii=False, separators=(",", ":"))
        if len(payload) > _MAX_CONTEXT_CHARS:
            raise ValueError("compact lab skill context exceeded its fixed budget")
        return LoadedSkillContext(
            payload=payload,
            skill_ids=tuple(package["id"] for package in packages),  # type: ignore[arg-type]
            source_hashes=tuple(hashes),
        )
