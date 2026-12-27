import json
import tempfile
import unittest
from pathlib import Path

from lab.corrections import CorrectionLedger
from braincore.global_corrections import CorrectionProposal


def proposal(scope="global", platforms=("whatsapp", "instagram")):
    return CorrectionProposal(
        correction_id="correction.review_before_send",
        skill_slug="review_before_send",
        source_platform="whatsapp",
        scope=scope,
        principle="Show the exact recipient and message, then wait for explicit approval before sending on behalf of the user.",
        task_domains=("concept.task_operate",),
        evidence_refs=("evidence.case.10",),
        transfer_rationale="The correction concerns authorization for an external communication effect.",
        regression_platforms=platforms,
    )


class LabCorrectionLedgerTests(unittest.TestCase):
    def test_pending_global_correction_is_stored_but_not_active(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = CorrectionLedger(Path(directory) / "corrections.json")
            ledger.add(proposal())
            self.assertEqual(ledger.active_context("instagram", ("concept.task_operate",)), ())
            self.assertEqual(len(ledger.list()), 1)

    def test_global_correction_activates_only_after_every_platform_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = CorrectionLedger(Path(directory) / "corrections.json")
            skill = ledger.add(proposal())
            ledger.record(skill.skill_id, "whatsapp", "passed", "evidence.case.11")
            self.assertEqual(ledger.active_context("whatsapp", skill.task_domains), ())
            ledger.record(skill.skill_id, "instagram", "passed", "evidence.case.12")
            self.assertEqual(len(ledger.active_context("instagram", skill.task_domains)), 1)

    def test_active_corrections_are_compact_and_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = CorrectionLedger(Path(directory) / "corrections.json")
            for index in range(6):
                item = CorrectionProposal(
                    correction_id=f"correction.rule_{index}",
                    skill_slug=f"rule_{index}",
                    source_platform="whatsapp",
                    scope="global",
                    principle=f"Reusable global behavior rule {index}: keep the same safety invariant across every supported surface.",
                    task_domains=("concept.task_operate",),
                    evidence_refs=(f"evidence.source_{index}",),
                    transfer_rationale="This rule applies to the underlying user intent across different interfaces.",
                    regression_platforms=("whatsapp", "instagram"),
                )
                skill = ledger.add(item)
                ledger.record(skill.skill_id, "whatsapp", "passed", f"evidence.wa_{index}")
                ledger.record(skill.skill_id, "instagram", "passed", f"evidence.ig_{index}")

            context = ledger.active_context("instagram", ("concept.task_operate",))
            parsed = [json.loads(item) for item in context]
            self.assertEqual(len(parsed), ledger.MAX_ACTIVE_SKILLS)
            self.assertLessEqual(sum(len(item) for item in context), ledger.MAX_ACTIVE_CONTEXT_CHARS)
            self.assertTrue(all(set(item) == {"id", "v", "rule"} for item in parsed))


if __name__ == "__main__":
    unittest.main()
