"""Lab-only curation for transferable behavioral corrections.

The module turns a reviewed correction into either a platform-independent
skill or an explicitly platform-scoped skill. It does not infer scope from raw
conversation text, call a model, persist user data, or authorize tool effects.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
from typing import Literal


CorrectionScope = Literal["global", "platform"]
RegressionStatus = Literal["not_run", "passed", "failed"]

_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,79}$")


@dataclass(frozen=True)
class CorrectionProposal:
    """A redacted correction plus the human/reviewer scope decision.

    ``principle`` contains the reusable behavior. Platform names and source
    details stay in provenance and in the regression plan instead of becoming
    accidental trigger words for a global rule.
    """

    correction_id: str
    skill_slug: str
    source_platform: str
    scope: CorrectionScope
    principle: str
    task_domains: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    transfer_rationale: str
    regression_platforms: tuple[str, ...]


@dataclass(frozen=True)
class RegressionCheck:
    platform: str
    case_id: str
    status: RegressionStatus = "not_run"
    evidence_ref: str | None = None


@dataclass(frozen=True)
class CorrectionSkill:
    skill_id: str
    version: int
    scope: CorrectionScope
    source_platform: str
    principle: str
    task_domains: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    transfer_rationale: str
    regression_matrix: tuple[RegressionCheck, ...]

    def applies_to(self, platform: str) -> bool:
        if self.scope == "global":
            return True
        return platform == self.source_platform


class GlobalCorrectionAgent:
    """Curate a behavioral correction and prepare cross-platform regressions.

    This first lab implementation is a deterministic curator. A reviewer must
    explicitly choose global or platform scope and provide the transfer reason;
    the class validates that decision and prevents platform-only observations
    from silently becoming global knowledge.
    """

    def curate(self, proposal: CorrectionProposal) -> CorrectionSkill:
        self._validate_proposal(proposal)
        if proposal.scope == "global":
            principle = proposal.principle.casefold()
            named_platforms = tuple(
                platform for platform in proposal.regression_platforms
                if re.search(
                    rf"(?<![a-z0-9]){re.escape(platform.casefold())}(?![a-z0-9])",
                    principle,
                )
            )
            if named_platforms:
                raise ValueError("global principle must not depend on platform names")
            if len(proposal.regression_platforms) < 2:
                raise ValueError("global corrections require cross-platform regression coverage")
            if proposal.source_platform not in proposal.regression_platforms:
                raise ValueError("global regression matrix must include the source platform")
            skill_id = f"skill.global.{proposal.skill_slug}"
        else:
            if proposal.regression_platforms != (proposal.source_platform,):
                raise ValueError("platform-scoped corrections must stay on the source platform")
            skill_id = f"skill.platform.{proposal.source_platform}.{proposal.skill_slug}"

        matrix = tuple(
            RegressionCheck(
                platform=platform,
                case_id=f"{proposal.correction_id}.{platform}",
            )
            for platform in proposal.regression_platforms
        )
        return CorrectionSkill(
            skill_id=skill_id,
            version=1,
            scope=proposal.scope,
            source_platform=proposal.source_platform,
            principle=proposal.principle.strip(),
            task_domains=proposal.task_domains,
            evidence_refs=proposal.evidence_refs,
            transfer_rationale=proposal.transfer_rationale.strip(),
            regression_matrix=matrix,
        )

    def activate(
        self, skill: CorrectionSkill, platform: str, task_domains: tuple[str, ...],
    ) -> bool:
        """Match task and scope only after required regression evidence passes."""
        if not isinstance(skill, CorrectionSkill) or not isinstance(platform, str):
            return False
        if not set(skill.task_domains).intersection(task_domains):
            return False
        if skill.scope == "global":
            # A global rule is held back until every planned cross-platform
            # case passes. Once its transferable principle passes that matrix,
            # it applies to the same task on platforms added later too.
            return bool(skill.regression_matrix) and all(
                check.status == "passed" and self._valid_id(check.evidence_ref)
                for check in skill.regression_matrix
            )
        if skill.scope == "platform":
            source_check = next((
                check for check in skill.regression_matrix
                if check.platform == skill.source_platform
            ), None)
            return (
                platform == skill.source_platform
                and source_check is not None
                and source_check.status == "passed"
                and self._valid_id(source_check.evidence_ref)
            )
        return False

    def record_regression(
        self, skill: CorrectionSkill, platform: str, status: RegressionStatus,
        evidence_ref: str | None = None,
    ) -> CorrectionSkill:
        """Return a new skill version after a scoped regression result."""
        if status not in {"not_run", "passed", "failed"}:
            raise ValueError("unsupported regression status")
        if status in {"passed", "failed"} and not self._valid_id(evidence_ref):
            raise ValueError("completed regressions require an evidence reference")
        if status == "not_run" and evidence_ref is not None:
            raise ValueError("unrun regressions cannot claim evidence")
        if not any(check.platform == platform for check in skill.regression_matrix):
            raise ValueError("platform is outside this skill's regression matrix")
        updated = tuple(
            replace(check, status=status, evidence_ref=evidence_ref)
            if check.platform == platform else check
            for check in skill.regression_matrix
        )
        return replace(skill, version=skill.version + 1, regression_matrix=updated)

    def context(
        self, skill: CorrectionSkill, platform: str, task_domains: tuple[str, ...],
    ) -> str:
        """Create a versioned, redacted context record for a lab reader."""
        active = self.activate(skill, platform, task_domains)
        return json.dumps({
            "schema": "brain-correction-skill-v1",
            "active": active,
            "skill": {
                "id": skill.skill_id,
                "version": skill.version,
                "scope": skill.scope,
                "source_platform": skill.source_platform,
                "principle": skill.principle,
                "task_domains": list(skill.task_domains),
                "evidence_refs": list(skill.evidence_refs),
                "transfer_rationale": skill.transfer_rationale,
                "regression_matrix": [
                    {
                        "platform": check.platform,
                        "case_id": check.case_id,
                        "status": check.status,
                        "evidence_ref": check.evidence_ref,
                    }
                    for check in skill.regression_matrix
                ],
            },
        }, ensure_ascii=True, separators=(",", ":"))

    @classmethod
    def _validate_proposal(cls, proposal: CorrectionProposal) -> None:
        if not isinstance(proposal, CorrectionProposal):
            raise TypeError("correction agent requires a typed proposal")
        if not cls._valid_id(proposal.correction_id) or not cls._valid_id(proposal.skill_slug):
            raise ValueError("correction and skill IDs must be lowercase opaque IDs")
        if not cls._valid_id(proposal.source_platform):
            raise ValueError("source platform must be a lowercase platform ID")
        if proposal.scope not in {"global", "platform"}:
            raise ValueError("correction scope must be global or platform")
        if not proposal.principle.strip() or len(proposal.principle) > 320:
            raise ValueError("correction principle must be concise and non-empty")
        if not proposal.transfer_rationale.strip() or len(proposal.transfer_rationale) > 320:
            raise ValueError("correction requires a concise scope rationale")
        if not proposal.task_domains or any(
            not domain.startswith("concept.task_") for domain in proposal.task_domains
        ):
            raise ValueError("corrections require registered task concept IDs")
        if not proposal.evidence_refs or any(
            not cls._valid_id(item) for item in proposal.evidence_refs
        ):
            raise ValueError("corrections require opaque evidence references")
        if len(proposal.evidence_refs) != len(set(proposal.evidence_refs)):
            raise ValueError("evidence references must be unique")
        if not proposal.regression_platforms or any(
            not cls._valid_id(platform) for platform in proposal.regression_platforms
        ):
            raise ValueError("regression platforms must use lowercase platform IDs")
        if len(proposal.regression_platforms) != len(set(proposal.regression_platforms)):
            raise ValueError("regression platforms must be unique")

    @staticmethod
    def _valid_id(value: str | None) -> bool:
        return isinstance(value, str) and bool(_ID_RE.fullmatch(value))
