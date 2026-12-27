import json
import unittest
from pathlib import Path
import tempfile

from lab.skill_context import SkillPackageLoader


class LabSkillContextTests(unittest.TestCase):
    def setUp(self):
        self.brain_root = Path(__file__).resolve().parents[2]
        self.loader = SkillPackageLoader(self.brain_root)

    def test_user_skills_do_not_activate_for_business_or_browser_tasks(self):
        self.assertIsNone(self.loader.load(("concept.task_operate",)))
        self.assertIsNone(self.loader.load(("concept.task_planning",)))

    def test_user_skills_activate_for_code_and_keep_source_hashes(self):
        loaded = self.loader.load(("concept.task_code",))
        self.assertIsNotNone(loaded)
        assert loaded is not None
        payload = json.loads(loaded.payload)
        self.assertEqual(payload["schema"], "brain-lab-skill-packages-v1")
        self.assertEqual(
            {item["id"] for item in payload["packages"]},
            {"skill.codigo_limpo", "skill.maintainer"},
        )
        self.assertLess(len(loaded.payload), 1_600)
        self.assertTrue(all(set(item) == {"id", "version", "matched_task_domains", "rule"} for item in payload["packages"]))
        self.assertNotIn("documents", payload["packages"][0])
        self.assertTrue(all(digest for _source, digest in loaded.source_hashes))
        self.assertTrue(any(source.endswith("brain-engineering.md") for source, _digest in loaded.source_hashes))
        self.assertFalse(any("scripts/" in source for source, _digest in loaded.source_hashes))

    def test_markdown_skill_sources_are_hashed_but_never_sent_in_model_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            brain_root = Path(temp)
            source_files = (
                "codigo-limpo/SKILL.md",
                "codigo-limpo/references/brain-engineering.md",
                "codigo-limpo/references/review-protocol.md",
                "maintainer/SKILL.md",
                "maintainer/references/architecture.md",
                "maintainer/references/refactoring.md",
            )
            for relative in source_files:
                source = brain_root / "skills" / relative
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("MARKDOWN_SENTINEL_7A2C only for loader regression", encoding="utf-8")

            loaded = SkillPackageLoader(brain_root).load(("concept.task_code",))

        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertNotIn("MARKDOWN_SENTINEL_7A2C", loaded.payload)
        self.assertEqual({name for name, _digest in loaded.source_hashes}, set(source_files))


if __name__ == "__main__":
    unittest.main()
