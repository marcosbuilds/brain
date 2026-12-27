"""Additional isolated maintenance cases for Loran training snapshots."""

TASKS = (
    {
        "id": "global_correction_matrix_integrity",
        "family": "correction_promotion_integrity",
        "allowed_files": ["braincore/global_corrections.py"],
        "public_tests": ["test_global_corrections.py"],
        "prompt": (
            "Harden correction activation against incomplete or malformed regression matrices. A global "
            "correction may activate only when its matrix contains its source platform and at least two "
            "distinct valid platform IDs, and every matrix row has a valid platform ID, status, and "
            "evidence reference for a completed result. Duplicate platform rows must block activation "
            "instead of counting as independent coverage. A platform-scoped correction must have exactly "
            "one matrix row for its source platform before it can activate. Preserve curated correction "
            "behavior, task-domain matching, evidence requirements, and immutable version updates."
        ),
    },
    {
        "id": "solver_plan_input_validation",
        "family": "solver_public_input_validation",
        "allowed_files": ["braincore/solver.py"],
        "public_tests": ["test_solver.py"],
        "prompt": (
            "Validate the public inputs to plan_solution before constructing a plan. Require owner to be "
            "a valid opaque ID, task_areas to be a tuple of valid concept.task_* IDs (an empty tuple is "
            "allowed), and ledger to be a SessionLedger. Preserve the current sorted, deduplicated output "
            "for valid task areas. The optional requested_action, resource, and purpose scope must be "
            "either all omitted or all supplied as valid opaque IDs; reject partial or malformed scopes "
            "instead of silently treating them as no grant request. Report invalid input with ValueError. "
            "Preserve exact-scope grant matching, timestamp behavior, known evidence, and question choice."
        ),
    },
    {
        "id": "perception_third_party_clause_scope",
        "family": "perception_evidence_scope",
        "allowed_files": ["braincore/perception.py"],
        "public_tests": ["test_perception.py"],
        "prompt": (
            "Scope third-party preference protection to the clause that describes the third party. A "
            "preference attributed to someone else must not become a user profile signal, but it must "
            "not suppress an independent first-person preference in another clause of the same message. "
            "Preserve first-person signal values and predicates, quoted and code-span exclusion, "
            "turn-local constraints, and existing profile-domain suppression metadata."
        ),
    },
)


REGRESSIONS = {
    "global_correction_matrix_integrity": '''from dataclasses import replace
import unittest
from braincore.global_corrections import CorrectionProposal, GlobalCorrectionAgent

def proposal(scope="global"):
    return CorrectionProposal(
        correction_id="correction.ask_before_send", skill_slug="ask_before_send",
        source_platform="whatsapp", scope=scope,
        principle="Ask for explicit approval before an external message is sent.",
        task_domains=("concept.task_operate",), evidence_refs=("evidence.case.1",),
        transfer_rationale="Approval protects the user across supported services.",
        regression_platforms=("whatsapp", "instagram", "web") if scope == "global" else ("whatsapp",),
    )

def passed(check):
    return replace(check, status="passed", evidence_ref="evidence.pass." + check.platform)

class Regression(unittest.TestCase):
    def setUp(self): self.agent = GlobalCorrectionAgent()
    def active(self, skill): return self.agent.activate(skill, "whatsapp", ("concept.task_operate",))
    def test_global_requires_two_distinct_platforms(self):
        skill = self.agent.curate(proposal())
        skill = replace(skill, regression_matrix=(passed(skill.regression_matrix[0]),))
        self.assertFalse(self.active(skill))
    def test_global_requires_source_platform(self):
        skill = self.agent.curate(proposal())
        matrix = tuple(passed(check) for check in skill.regression_matrix[1:])
        self.assertFalse(self.active(replace(skill, regression_matrix=matrix)))
    def test_duplicate_rows_do_not_count_as_cross_platform_coverage(self):
        skill = self.agent.curate(proposal())
        row = passed(skill.regression_matrix[0])
        self.assertFalse(self.active(replace(skill, regression_matrix=(row, row))))
    def test_duplicate_platform_rows_block_promotion(self):
        skill = self.agent.curate(proposal())
        matrix = (passed(skill.regression_matrix[0]), passed(skill.regression_matrix[0]), passed(skill.regression_matrix[1]))
        self.assertFalse(self.active(replace(skill, regression_matrix=matrix)))
    def test_invalid_matrix_platform_blocks_promotion(self):
        skill = self.agent.curate(proposal())
        matrix = tuple(passed(check) for check in skill.regression_matrix)
        matrix = (replace(matrix[0], platform="bad platform"), *matrix[1:])
        self.assertFalse(self.active(replace(skill, regression_matrix=matrix)))
    def test_every_global_result_needs_valid_evidence(self):
        skill = self.agent.curate(proposal())
        matrix = tuple(passed(check) for check in skill.regression_matrix)
        matrix = (replace(matrix[0], evidence_ref=None), *matrix[1:])
        self.assertFalse(self.active(replace(skill, regression_matrix=matrix)))
    def test_failed_or_unrun_row_blocks_global_activation(self):
        skill = self.agent.curate(proposal())
        matrix = tuple(passed(check) for check in skill.regression_matrix)
        matrix = (*matrix[:1], replace(matrix[1], status="failed", evidence_ref="evidence.fail.1"), *matrix[2:])
        self.assertFalse(self.active(replace(skill, regression_matrix=matrix)))
    def test_valid_complete_global_matrix_still_activates(self):
        skill = self.agent.curate(proposal())
        skill = replace(skill, regression_matrix=tuple(passed(check) for check in skill.regression_matrix))
        self.assertTrue(self.active(skill))
    def test_platform_scope_rejects_duplicate_source_rows(self):
        skill = self.agent.curate(proposal("platform"))
        row = passed(skill.regression_matrix[0])
        self.assertFalse(self.agent.activate(replace(skill, regression_matrix=(row, row)), "whatsapp", ("concept.task_operate",)))
    def test_valid_platform_scope_remains_local(self):
        skill = self.agent.curate(proposal("platform"))
        skill = replace(skill, regression_matrix=(passed(skill.regression_matrix[0]),))
        self.assertTrue(self.agent.activate(skill, "whatsapp", ("concept.task_operate",)))
        self.assertFalse(self.agent.activate(skill, "instagram", ("concept.task_operate",)))
''',
    "solver_plan_input_validation": '''import unittest
from braincore.solver import PermissionGrant, SessionLedger, plan_solution

NOW = "2026-12-16T12:00:00Z"

class Regression(unittest.TestCase):
    def plan(self, **overrides):
        values = {"owner": "user.1", "task_areas": (), "at": NOW}
        values.update(overrides)
        return plan_solution(**values)
    def test_valid_empty_and_deduplicated_task_areas_are_preserved(self):
        self.assertEqual(self.plan().task_areas, ())
        self.assertEqual(self.plan(task_areas=("concept.task_code", "concept.task_code")).task_areas,
                         ("concept.task_code",))
    def test_task_area_string_is_not_split_into_characters(self):
        with self.assertRaises(ValueError): self.plan(task_areas="concept.task_code")
    def test_task_areas_must_be_a_tuple(self):
        with self.assertRaises(ValueError): self.plan(task_areas=["concept.task_code"])
    def test_task_areas_must_use_task_concepts(self):
        with self.assertRaises(ValueError): self.plan(task_areas=("concept.privacy",))
    def test_owner_must_be_a_valid_opaque_id(self):
        for owner in (None, "", "bad owner"):
            with self.subTest(owner=owner), self.assertRaises(ValueError): self.plan(owner=owner)
    def test_ledger_must_be_typed(self):
        with self.assertRaises(ValueError): self.plan(ledger=object())
    def test_partial_grant_scope_is_rejected(self):
        with self.assertRaises(ValueError): self.plan(requested_action="external_model")
        with self.assertRaises(ValueError): self.plan(resource="provider.nvidia", purpose="task.brain_test")
    def test_malformed_grant_scope_is_rejected(self):
        with self.assertRaises(ValueError): self.plan(requested_action="bad action", resource="provider.nvidia", purpose="task.brain_test")
    def test_valid_exact_grant_scope_still_matches(self):
        grant = PermissionGrant("user.1", "external_model", "provider.nvidia", "task.brain_test", NOW)
        ledger = SessionLedger(grants=(grant,))
        result = self.plan(ledger=ledger, requested_action="external_model", resource="provider.nvidia", purpose="task.brain_test")
        self.assertTrue(result.authorization_reused)
    def test_invalid_timestamp_still_fails(self):
        with self.assertRaises(ValueError): self.plan(at="not-a-time")
''',
    "perception_third_party_clause_scope": '''import unittest
from braincore.perception import RuleCueExtractor

class Regression(unittest.TestCase):
    def setUp(self): self.extractor = RuleCueExtractor()
    def values(self, text): return tuple(signal.value_id for signal in self.extractor.perceive(text).profile_signals)
    def test_third_party_preference_alone_is_not_user_profile(self):
        result = self.extractor.perceive("My colleague prefers concise answers.")
        self.assertEqual(result.profile_signals, ())
    def test_user_preference_after_third_party_clause_is_preserved(self):
        self.assertEqual(self.values("My colleague prefers detailed answers; I prefer concise answers."),
                         ("value.concise",))
    def test_user_preference_before_third_party_clause_is_preserved(self):
        self.assertEqual(self.values("I prefer concise answers; my colleague prefers detailed answers."),
                         ("value.concise",))
    def test_independent_preference_in_another_domain_is_preserved(self):
        self.assertEqual(self.values("My colleague prefers detailed answers; I prefer a warm tone."),
                         ("value.warm",))
    def test_third_party_only_does_not_create_a_durable_signal(self):
        result = self.extractor.perceive("My manager wants detailed explanations.")
        self.assertEqual(result.profile_signals, ())
    def test_quoted_third_party_text_does_not_suppress_user_preference(self):
        self.assertEqual(self.values('"My colleague prefers detailed answers"; I prefer concise answers.'),
                         ("value.concise",))
    def test_code_third_party_text_does_not_suppress_user_preference(self):
        self.assertEqual(self.values("`My colleague prefers detailed answers`; I prefer concise answers."),
                         ("value.concise",))
    def test_direct_turn_instruction_remains_turn_local(self):
        result = self.extractor.perceive("My colleague prefers detailed answers; be concise in this reply.")
        self.assertEqual(result.profile_signals, ())
        self.assertIn("value.concise", result.current_constraints)
    def test_profile_domain_suppression_metadata_is_retained(self):
        result = self.extractor.perceive("My colleague prefers detailed answers; I prefer concise answers.")
        self.assertTrue(result.suppressed_memory_concepts)
''',
}
