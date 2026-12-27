"""Local ledger for reviewed, transferable Brain skill corrections."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Literal

from braincore.global_corrections import (
    CorrectionProposal,
    CorrectionSkill,
    GlobalCorrectionAgent,
    RegressionCheck,
    RegressionStatus,
)


class CorrectionLedger:
    SCHEMA = "brain-global-correction-ledger-v1"
    MAX_ACTIVE_SKILLS = 4
    MAX_ACTIVE_CONTEXT_CHARS = 1_600

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.agent = GlobalCorrectionAgent()

    def list(self) -> tuple[CorrectionSkill, ...]:
        if not self.path.is_file():
            return ()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != self.SCHEMA:
            raise ValueError("unsupported global-correction ledger schema")
        return tuple(self._from_payload(item) for item in payload.get("skills", []))

    def add(self, proposal: CorrectionProposal) -> CorrectionSkill:
        skill = self.agent.curate(proposal)
        items = list(self.list())
        if any(item.skill_id == skill.skill_id for item in items):
            raise ValueError("skill ID already exists; choose a new versioned slug")
        items.append(skill)
        self._write(items)
        return skill

    def record(
        self, skill_id: str, platform: str, status: RegressionStatus, evidence_ref: str | None,
    ) -> CorrectionSkill:
        items = list(self.list())
        for index, skill in enumerate(items):
            if skill.skill_id == skill_id:
                updated = self.agent.record_regression(skill, platform, status, evidence_ref)
                items[index] = updated
                self._write(items)
                return updated
        raise KeyError(f"unknown correction skill: {skill_id}")

    def active_context(self, platform: str, task_domains: tuple[str, ...]) -> tuple[str, ...]:
        active = [
            skill
            for skill in self.list()
            if self.agent.activate(skill, platform, task_domains)
        ]
        active.sort(key=lambda skill: (skill.scope != "platform", skill.skill_id))
        context: list[str] = []
        used_chars = 0
        for skill in active:
            item = json.dumps({
                "id": skill.skill_id,
                "v": skill.version,
                "rule": skill.principle.strip(),
            }, ensure_ascii=False, separators=(",", ":"))
            if len(context) >= self.MAX_ACTIVE_SKILLS:
                break
            if used_chars + len(item) > self.MAX_ACTIVE_CONTEXT_CHARS:
                continue
            context.append(item)
            used_chars += len(item)
        return tuple(context)

    def _write(self, skills: list[CorrectionSkill]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": self.SCHEMA,
            "skills": [self._to_payload(skill) for skill in skills],
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    @staticmethod
    def _to_payload(skill: CorrectionSkill) -> dict[str, object]:
        data = asdict(skill)
        data["regression_matrix"] = [asdict(item) for item in skill.regression_matrix]
        return data

    @staticmethod
    def _from_payload(data: object) -> CorrectionSkill:
        if not isinstance(data, dict):
            raise ValueError("correction ledger entry must be an object")
        matrix = data.get("regression_matrix")
        if not isinstance(matrix, list):
            raise ValueError("correction regression matrix must be a list")
        checks = tuple(
            RegressionCheck(
                platform=item["platform"], case_id=item["case_id"],
                status=item["status"], evidence_ref=item.get("evidence_ref"),
            )
            for item in matrix if isinstance(item, dict)
        )
        if len(checks) != len(matrix):
            raise ValueError("correction regression matrix contains an invalid item")
        return CorrectionSkill(
            skill_id=data["skill_id"], version=data["version"], scope=data["scope"],
            source_platform=data["source_platform"], principle=data["principle"],
            task_domains=tuple(data["task_domains"]), evidence_refs=tuple(data["evidence_refs"]),
            transfer_rationale=data["transfer_rationale"], regression_matrix=checks,
        )
