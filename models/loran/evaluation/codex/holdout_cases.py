"""Reserved maintenance cases for independent Loran evaluation."""

TASKS = (
    {
        "id": "temporal_fold_normalization",
        "family": "temporal_walltime_resolution",
        "allowed_files": ["braincore/temporal.py"],
        "public_tests": ["test_temporal.py"],
        "prompt": (
            "Make local wall-time resolution strict and deterministic. Accept only an omitted fold or an exact integer 0 or 1; "
            "booleans and other values must raise ValueError. For an unambiguous wall time, accept an omitted fold or 0 and "
            "reject an explicit 1 because no second occurrence exists. For an ambiguous wall time, require an explicit 0 or 1 "
            "and return the selected occurrence. When both fold candidates represent the same instant, resolve the unambiguous "
            "time with fold 0. Keep UTC normalization canonical for equivalent aware datetime and ISO-8601 inputs, including Z "
            "and numeric offsets. Preserve gap detection, IANA-zone validation, and all existing temporal behavior."
        ),
    },
    {
        "id": "skills_definition_validation",
        "family": "skill_registry_validation",
        "allowed_files": ["braincore/skills.py"],
        "public_tests": ["test_skills.py"],
        "prompt": (
            "Harden BrainSkill and SkillRegistry definition validation. A BrainSkill must have a text skill ID in the "
            "skill.* namespace with a nonempty suffix and at most 80 characters, a nonempty text title, and an exact positive "
            "integer version. Its task_domains, procedure, and boundaries must each be nonempty tuples of nonempty strings; "
            "task domains must be unique and use the concept.task_* namespace, and each guidance string must remain at most "
            "240 characters. Reject malformed definitions with ValueError instead of incidental attribute or iteration errors. "
            "SkillRegistry must receive a nonempty tuple of BrainSkill instances with unique skill IDs. Preserve the reviewed "
            "built-in skills, deterministic exact-domain selection, context schema, and valid activation behavior."
        ),
    },
    {
        "id": "agenda_immutable_ids",
        "family": "agenda_immutable_identity_validation",
        "allowed_files": ["braincore/agenda.py"],
        "public_tests": ["test_agenda.py"],
        "prompt": (
            "Enforce well-formed, deeply immutable retrieval agenda definitions. RetrievalGap IDs must be text matching the "
            "existing opaque-ID rule; seed_nodes must be a nonempty tuple of unique, nonempty strings; predicates must be a "
            "frozenset containing only registered predicate strings; and priority must retain its existing 0-to-100 integer "
            "rule. RecallAgenda must contain at most 16 RetrievalGap instances in a tuple, with unique IDs. Invalid values "
            "must raise ValueError rather than leaking TypeError or AttributeError. Preserve valid IDs, ordering, budget "
            "allocation, and recall results."
        ),
    },
)


REGRESSIONS = {
    "temporal_fold_normalization": '''import unittest
from datetime import datetime
from braincore.temporal import NonexistentLocalTime, resolve_local, utc_iso

class Regression(unittest.TestCase):
    def test_fold_requires_exact_integer(self):
        wall = datetime(2026, 11, 1, 1, 30)
        for value in (False, True, 0.0, 1.0, "0", 2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_local(wall, "America/New_York", value)

    def test_unambiguous_time_rejects_unavailable_second_fold(self):
        wall = datetime(2026, 1, 15, 12, 0)
        with self.assertRaises(ValueError):
            resolve_local(wall, "America/New_York", 1)
        self.assertEqual(resolve_local(wall, "America/New_York", 0).fold, 0)

    def test_unambiguous_default_is_normalized_to_fold_zero(self):
        resolved = resolve_local(datetime(2026, 1, 15, 12, 0), "America/New_York")
        self.assertEqual(resolved.fold, 0)
        self.assertEqual(utc_iso(resolved), "2026-01-15T17:00:00.000000Z")

    def test_ambiguous_fold_selects_distinct_instants(self):
        wall = datetime(2026, 11, 1, 1, 30)
        first = resolve_local(wall, "America/New_York", 0)
        second = resolve_local(wall, "America/New_York", 1)
        self.assertEqual(first.fold, 0)
        self.assertEqual(second.fold, 1)
        self.assertEqual(utc_iso(first), "2026-11-01T05:30:00.000000Z")
        self.assertEqual(utc_iso(second), "2026-11-01T06:30:00.000000Z")

    def test_equivalent_aware_inputs_have_one_utc_representation(self):
        expected = "2026-05-01T10:00:00.000000Z"
        self.assertEqual(utc_iso("2026-05-01T12:00:00+02:00"), expected)
        self.assertEqual(utc_iso("2026-05-01T10:00:00Z"), expected)
        self.assertEqual(utc_iso(datetime.fromisoformat("2026-05-01T12:00:00+02:00")), expected)

    def test_naive_and_nonexistent_inputs_stay_rejected(self):
        with self.assertRaises(ValueError):
            utc_iso("2026-05-01T10:00:00")
        with self.assertRaises(NonexistentLocalTime):
            resolve_local(datetime(2026, 3, 8, 2, 30), "America/New_York", 0)
''',
    "skills_definition_validation": '''import unittest
from braincore.skills import BrainSkill, SkillRegistry

class Regression(unittest.TestCase):
    def assert_value_error(self, callback):
        try:
            callback()
        except Exception as error:
            self.assertIsInstance(error, ValueError)
        else:
            self.fail("invalid definition was accepted")

    def skill(self, **changes):
        values = dict(skill_id="skill.example", version=1, title="Example",
                      task_domains=("concept.task_code",), procedure=("Do the work.",),
                      boundaries=("Keep effects authorized.",))
        values.update(changes)
        return BrainSkill(**values)

    def test_definition_collections_must_be_immutable_tuples(self):
        for field, value in (("task_domains", ["concept.task_code"]),
                             ("procedure", ["Do the work."]),
                             ("boundaries", ["Keep effects authorized."])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.skill(**{field: value})

    def test_domains_are_nonempty_unique_task_ids(self):
        for domains in ((), ("concept.task_",), ("concept.task_code", "concept.task_code"),
                        ("concept.task_code", 7)):
            with self.subTest(domains=domains):
                self.assert_value_error(lambda: self.skill(task_domains=domains))

    def test_ids_titles_and_versions_have_valid_types_and_values(self):
        invalid = (("skill_id", "skill."), ("skill_id", 12), ("skill_id", "other.example"),
                   ("skill_id", "skill." + "x" * 80), ("title", "   "), ("title", None),
                   ("version", True), ("version", 0))
        for field, value in invalid:
            with self.subTest(field=field, value=value):
                self.assert_value_error(lambda: self.skill(**{field: value}))

    def test_guidance_requires_bounded_nonempty_text(self):
        for field, value in (("procedure", ("",)), ("boundaries", ("x" * 241,)),
                             ("procedure", (None,))):
            with self.subTest(field=field):
                self.assert_value_error(lambda: self.skill(**{field: value}))

    def test_registry_requires_immutable_typed_unique_definitions(self):
        item = self.skill()
        for skills in ([], [item], (item, object()), (item, item)):
            with self.subTest(skills=skills):
                self.assert_value_error(lambda: SkillRegistry(skills))

    def test_valid_definition_selects_and_serializes_without_change(self):
        registry = SkillRegistry((self.skill(),))
        activation = registry.select(("concept.task_code",))
        self.assertEqual(activation[0].matched_task_domains, ("concept.task_code",))
        self.assertIn('"schema":"brain-skills-v1"', registry.context(activation))
''',
    "agenda_immutable_ids": '''import unittest
from braincore.agenda import RecallAgenda, RetrievalGap

class Regression(unittest.TestCase):
    def assert_value_error(self, callback):
        try:
            callback()
        except Exception as error:
            self.assertIsInstance(error, ValueError)
        else:
            self.fail("invalid agenda input was accepted")

    def gap(self, **changes):
        values = dict(id="profile.style", seed_nodes=("concept.response_style",),
                      predicates=frozenset({"prefers"}), priority=50)
        values.update(changes)
        return RetrievalGap(**values)

    def test_predicates_must_be_frozen(self):
        self.assert_value_error(lambda: self.gap(predicates={"prefers"}))

    def test_seed_nodes_must_be_unique_nonempty_strings_in_a_tuple(self):
        invalid = ([], ("concept.response_style", "concept.response_style"), ("",), (7,),
                   ("concept.response_style", []))
        for seeds in invalid:
            with self.subTest(seeds=seeds):
                self.assert_value_error(lambda: self.gap(seed_nodes=seeds))

    def test_gap_ids_must_be_text_with_the_existing_shape(self):
        for gap_id in (None, 7, "", " bad", "x" * 129):
            with self.subTest(gap_id=gap_id):
                self.assert_value_error(lambda: self.gap(id=gap_id))

    def test_agenda_requires_typed_tuple_and_unique_gap_ids(self):
        valid = self.gap()
        for gaps in ([valid], (object(),), (valid, valid)):
            with self.subTest(gaps=gaps):
                self.assert_value_error(lambda: RecallAgenda(gaps))
        self.assertEqual(RecallAgenda(()).gaps, ())

    def test_unknown_predicate_is_rejected_but_valid_frozen_input_works(self):
        self.assert_value_error(lambda: self.gap(predicates=frozenset({"made_up_relation"})))
        accepted = self.gap(seed_nodes=("concept.response_style", "value.concise"),
                            predicates=frozenset({"prefers", "supports"}))
        self.assertEqual(accepted.priority, 50)
        self.assertEqual(RecallAgenda((accepted,)).gaps, (accepted,))
''',
}
