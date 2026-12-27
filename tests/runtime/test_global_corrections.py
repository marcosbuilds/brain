import json
import unittest

from braincore.global_corrections import CorrectionProposal, GlobalCorrectionAgent


def global_proposal() -> CorrectionProposal:
    return CorrectionProposal(
        correction_id="correction.ask_before_send",
        skill_slug="ask_before_send",
        source_platform="whatsapp",
        scope="global",
        principle="Before sending a message on behalf of the user, show the exact recipient and text, then wait for explicit approval.",
        task_domains=("concept.task_operate",),
        evidence_refs=("evidence.case.0042",),
        transfer_rationale="The correction concerns user authorization for external communication, which applies across supported services.",
        regression_platforms=("whatsapp", "instagram", "web"),
    )


class GlobalCorrectionAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = GlobalCorrectionAgent()

    def test_global_rule_transfers_without_platform_name_trigger(self):
        skill = self.agent.curate(global_proposal())

        self.assertEqual(skill.scope, "global")
        self.assertNotIn("whatsapp", skill.principle.casefold())
        self.assertFalse(self.agent.activate(skill, "instagram", ("concept.task_operate",)))
        skill = self._approve_all(skill)
        self.assertTrue(self.agent.activate(skill, "instagram", ("concept.task_operate",)))
        self.assertTrue(self.agent.activate(skill, "web", ("concept.task_operate",)))
        self.assertFalse(self.agent.activate(skill, "instagram", ("concept.task_debug",)))
        self.assertTrue(self.agent.activate(skill, "email", ("concept.task_operate",)))
        self.assertEqual(
            [(check.platform, check.status) for check in skill.regression_matrix],
            [("whatsapp", "passed"), ("instagram", "passed"), ("web", "passed")],
        )

    def test_context_keeps_scope_provenance_and_unrun_evidence_explicit(self):
        skill = self.agent.curate(global_proposal())
        context = json.loads(self.agent.context(skill, "instagram", ("concept.task_operate",)))

        self.assertEqual(context["schema"], "brain-correction-skill-v1")
        self.assertFalse(context["active"])
        self.assertEqual(context["skill"]["source_platform"], "whatsapp")
        self.assertEqual(context["skill"]["evidence_refs"], ["evidence.case.0042"])
        self.assertEqual(context["skill"]["regression_matrix"][1]["platform"], "instagram")
        self.assertEqual(context["skill"]["regression_matrix"][1]["status"], "not_run")

    def test_platform_specific_correction_stays_local(self):
        proposal = CorrectionProposal(
            correction_id="correction.whatsapp.reply_thread",
            skill_slug="reply_thread",
            source_platform="whatsapp",
            scope="platform",
            principle="Use the platform's quoted-reply control when the user requests a reply to one message.",
            task_domains=("concept.task_operate",),
            evidence_refs=("evidence.case.0043",),
            transfer_rationale="This behavior depends on a WhatsApp-specific interface control.",
            regression_platforms=("whatsapp",),
        )
        skill = self.agent.curate(proposal)

        self.assertFalse(self.agent.activate(skill, "instagram", ("concept.task_operate",)))
        self.assertFalse(self.agent.activate(skill, "whatsapp", ("concept.task_operate",)))
        skill = self.agent.record_regression(
            skill, "whatsapp", "passed", "evidence.case.0045"
        )
        self.assertTrue(self.agent.activate(skill, "whatsapp", ("concept.task_operate",)))
        self.assertFalse(self.agent.activate(skill, "instagram", ("concept.task_operate",)))

    def test_global_skill_stays_inactive_until_every_platform_passes(self):
        skill = self.agent.curate(global_proposal())
        self.assertFalse(self.agent.activate(skill, "whatsapp", ("concept.task_operate",)))

        skill = self.agent.record_regression(
            skill, "whatsapp", "passed", "evidence.case.0045"
        )
        self.assertFalse(self.agent.activate(skill, "whatsapp", ("concept.task_operate",)))

    def test_failure_on_one_platform_blocks_global_activation_everywhere(self):
        skill = self.agent.curate(global_proposal())
        skill = self.agent.record_regression(
            skill, "whatsapp", "passed", "evidence.case.0045"
        )
        skill = self.agent.record_regression(
            skill, "instagram", "failed", "evidence.case.0046"
        )
        skill = self.agent.record_regression(
            skill, "web", "passed", "evidence.case.0047"
        )

        self.assertFalse(self.agent.activate(skill, "whatsapp", ("concept.task_operate",)))
        self.assertFalse(self.agent.activate(skill, "instagram", ("concept.task_operate",)))
        self.assertFalse(self.agent.activate(skill, "web", ("concept.task_operate",)))

    def test_global_skill_activates_on_matrix_platforms_after_all_pass(self):
        skill = self._approve_all(self.agent.curate(global_proposal()))

        for platform in ("whatsapp", "instagram", "web"):
            self.assertTrue(self.agent.activate(skill, platform, ("concept.task_operate",)))

    def test_global_correction_requires_cross_platform_evidence_plan(self):
        proposal = global_proposal()
        invalid = CorrectionProposal(
            **{**proposal.__dict__, "regression_platforms": ("whatsapp",)}
        )

        with self.assertRaisesRegex(ValueError, "cross-platform"):
            self.agent.curate(invalid)

    def test_global_principle_cannot_bake_in_its_source_platform(self):
        proposal = global_proposal()
        invalid = CorrectionProposal(
            **{**proposal.__dict__, "principle": "On WhatsApp, ask before sending."}
        )

        with self.assertRaisesRegex(ValueError, "must not depend"):
            self.agent.curate(invalid)

    def test_regression_result_requires_evidence_and_known_platform(self):
        skill = self.agent.curate(global_proposal())

        with self.assertRaisesRegex(ValueError, "evidence reference"):
            self.agent.record_regression(skill, "instagram", "passed")
        with self.assertRaisesRegex(ValueError, "outside"):
            self.agent.record_regression(skill, "email", "passed", "evidence.case.9")

        updated = self.agent.record_regression(
            skill, "instagram", "passed", "evidence.case.0044"
        )
        self.assertEqual(updated.version, 2)
        self.assertEqual(updated.regression_matrix[1].status, "passed")
        self.assertEqual(updated.regression_matrix[1].evidence_ref, "evidence.case.0044")
        self.assertEqual(skill.regression_matrix[1].status, "not_run")

    def _approve_all(self, skill):
        for check in skill.regression_matrix:
            skill = self.agent.record_regression(
                skill, check.platform, "passed", f"evidence.regression.{check.platform}"
            )
        return skill


if __name__ == "__main__":
    unittest.main()
