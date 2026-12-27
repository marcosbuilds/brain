import unittest

from braincore.solver import (
    KnownSlot, PermissionGrant, RequiredSlot, SessionLedger, plan_solution,
)


NOW = "2026-12-16T12:00:00Z"


class SolverTests(unittest.TestCase):
    def test_known_answer_suppresses_redundant_question(self):
        ledger = SessionLedger(
            known_slots=(KnownSlot("deployment.date", "src.calendar.event.7"),),
            required_slots=(RequiredSlot("deployment.date", True),),
        )
        plan = plan_solution(owner="user.1", task_areas=("concept.task_planning",), at=NOW, ledger=ledger)
        self.assertIsNone(plan.essential_unknown_slot)
        self.assertEqual(plan.known_evidence, (("deployment.date", "src.calendar.event.7"),))

    def test_only_one_unasked_essential_unknown_can_be_asked(self):
        ledger = SessionLedger(required_slots=(
            RequiredSlot("project.name", True), RequiredSlot("output.format", True),
        ))
        plan = plan_solution(owner="user.1", task_areas=(), at=NOW, ledger=ledger)
        self.assertEqual(plan.essential_unknown_slot, "project.name")

    def test_previously_asked_slot_is_not_repeated(self):
        ledger = SessionLedger(
            required_slots=(RequiredSlot("project.name", True),),
            previously_asked=("project.name",),
        )
        self.assertIsNone(plan_solution(owner="user.1", task_areas=(), at=NOW, ledger=ledger).essential_unknown_slot)

    def test_ledger_rejects_untyped_entries(self):
        with self.assertRaises(ValueError):
            SessionLedger(known_slots=("release.date",))
        with self.assertRaises(ValueError):
            SessionLedger(grants=(object(),))

    def test_permission_is_reused_only_for_exact_live_scope(self):
        grant = PermissionGrant("user.1", "external_model", "provider.nvidia", "task.brain_test", NOW,
                                "2026-12-17T12:00:00Z")
        ledger = SessionLedger(grants=(grant,))
        def plan(action="external_model", resource="provider.nvidia", purpose="task.brain_test", at=NOW, owner="user.1"):
            return plan_solution(owner=owner, task_areas=(), at=at, ledger=ledger,
                                 requested_action=action, resource=resource, purpose=purpose)
        self.assertTrue(plan().authorization_reused)
        self.assertFalse(plan(resource="provider.other").authorization_reused)
        self.assertFalse(plan(purpose="task.other").authorization_reused)
        self.assertFalse(plan(owner="user.2").authorization_reused)
        self.assertFalse(plan(at="2026-12-18T12:00:00Z").authorization_reused)
        # Device approval is intentionally outside the reusable-grant set.
        self.assertFalse(plan(action="device_approval").authorization_reused)


if __name__ == "__main__":
    unittest.main()
