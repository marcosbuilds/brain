import json
import unittest

from braincore.skills import BrainSkill, SkillActivation, SkillRegistry


class BrainSkillTests(unittest.TestCase):
    def test_selection_is_exact_deterministic_and_supports_multiple_domains(self):
        registry = SkillRegistry()
        first = registry.select(("concept.task_debug", "concept.task_test", "concept.unknown"))
        second = registry.select(("concept.task_test", "concept.task_debug"))
        self.assertEqual(first, second)
        self.assertEqual(
            [item.skill_id for item in first],
            ["skill.debugging", "skill.validation"],
        )
        self.assertEqual(first[0].matched_task_domains, ("concept.task_debug",))

    def test_unknown_or_empty_task_areas_do_not_activate_a_skill(self):
        registry = SkillRegistry()
        self.assertEqual(registry.select(()), ())
        self.assertEqual(registry.select(("concept.task_unregistered",)), ())

    def test_prompt_context_is_versioned_and_has_explicit_safety_boundaries(self):
        registry = SkillRegistry()
        activations = registry.select(("concept.task_operate",))
        context = json.loads(registry.context(activations))
        self.assertEqual(context["schema"], "brain-skills-v1")
        self.assertEqual(context["skills"][0]["id"], "skill.operations")
        self.assertTrue(any("autorização" in item for item in context["skills"][0]["boundaries"]))

    def test_context_rejects_forged_or_duplicate_activations(self):
        registry = SkillRegistry()
        with self.assertRaises(ValueError):
            registry.context((SkillActivation("skill.unknown", ("concept.task_code",)),))
        with self.assertRaises(ValueError):
            registry.context((
                SkillActivation("skill.code_change", ("concept.task_code",)),
                SkillActivation("skill.code_change", ("concept.task_code",)),
            ))

    def test_registry_rejects_duplicate_ids_and_non_task_domains(self):
        skill = BrainSkill(
            "skill.example", 1, "Exemplo", ("concept.task_code",), ("Etapa",), ("Limite",),
        )
        with self.assertRaises(ValueError):
            SkillRegistry((skill, skill))
        with self.assertRaises(ValueError):
            BrainSkill(
                "skill.bad", 1, "Ruim", ("fact.private",), ("Etapa",), ("Limite",),
            )


if __name__ == "__main__":
    unittest.main()
