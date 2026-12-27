import json
from pathlib import Path
import sqlite3
import unittest

from braincore.behavior import BehaviorPolicy
from braincore.perception import RuleCueExtractor
from braincore.style_memory import StyleMemory


class BehaviorAndStyleTests(unittest.TestCase):
    def test_behavior_policy_is_versioned_and_independent_of_shared_memory(self):
        policy = BehaviorPolicy.workspace_default()
        self.assertEqual(policy.version, 1)
        manifest = json.loads((Path(__file__).parents[2] / "data" / "universal" / "behavior-v1.json").read_text())
        self.assertEqual(manifest["schema"], "brain-behavior-policy-v1")
        self.assertEqual(len(manifest["components"]), 9)
        self.assertIn("universal_behavior_policy_read_only", policy.to_context())
        self.assertIn("no_redundant_questions", policy.to_context())
        permission_rule = next(item["rule"] for item in manifest["components"]
                               if item["id"] == "scoped_permission_reuse")
        self.assertIn("escopo mudar", permission_rule)
        self.assertNotIn("dispositivo", permission_rule)

    def test_style_feedback_requires_three_distinct_interactions_and_hashes(self):
        db = sqlite3.connect(":memory:")
        memory = StyleMemory(db)
        extractor = RuleCueExtractor()
        for i in range(2):
            text = f"A resposta ficou longa demais; resuma {i}"
            result = extractor.perceive(text)
            accepted = memory.observe(owner="user.one", conversation_id=f"conv.{i}",
                                      signals=result.profile_signals,
                                      content_hash=(str(i) * 64),
                                      observed_at=f"2026-12-{15+i:02d}T12:00:00Z")
            self.assertEqual(accepted, 1)
            self.assertEqual(memory.recall("user.one", "2026-12-16T12:00:00Z"), ())
        third_text = "A resposta ficou longa demais; resuma 2"
        third = extractor.perceive(third_text)
        memory.observe(owner="user.one", conversation_id="conv.2", signals=third.profile_signals,
                       content_hash="a" * 64, observed_at="2026-12-17T12:00:00Z")
        learned = memory.recall("user.one", "2026-12-17T12:00:00Z")
        self.assertEqual([(x.dimension, x.value, x.repeated_interactions) for x in learned],
                         [("concept.response_style", "value.concise", 3)])
        self.assertEqual(memory.recall("user.two", "2026-12-17T12:00:00Z"), ())
        db.close()

    def test_missing_conversation_id_still_records_one_text_free_signal(self):
        db = sqlite3.connect(":memory:")
        memory = StyleMemory(db)
        signal = RuleCueExtractor().perceive("A resposta ficou longa demais; resuma").profile_signals
        self.assertEqual(memory.observe(owner="user.one", conversation_id=None, signals=signal,
                                        content_hash="b" * 64, observed_at="2026-12-16T12:00:00Z"), 1)
        self.assertEqual(db.execute("SELECT count(*) FROM style_observations").fetchone()[0], 1)
        self.assertEqual(memory.recall("user.one", "2026-12-16T12:00:00Z"), ())
        db.close()

    def test_quotes_and_code_do_not_create_implicit_style_evidence(self):
        result = RuleCueExtractor().perceive('Meu colega escreveu: "a resposta ficou longa demais; resuma"')
        self.assertEqual(result.profile_signals, ())

    def test_current_turn_concision_request_does_not_become_persistent_feedback(self):
        result = RuleCueExtractor().perceive(
            "Resumo solicitado: resuma o resultado e seja conciso."
        )
        self.assertFalse(any(signal.source_kind == "interaction_feedback"
                             for signal in result.profile_signals))
        self.assertIn("value.concise", result.current_constraints)

    def test_feedback_requires_comment_about_the_previous_answer(self):
        feedback = RuleCueExtractor().perceive("A resposta ficou longa demais; resuma a próxima.")
        direct = RuleCueExtractor().perceive("Resuma a nota em três itens.")
        self.assertEqual([signal.source_kind for signal in feedback.profile_signals],
                         ["interaction_feedback"])
        self.assertFalse(any(signal.source_kind == "interaction_feedback"
                             for signal in direct.profile_signals))

    def test_natural_feedback_paraphrases_map_to_bounded_style_signals(self):
        cases = (
            ("A resposta ficou longa demais; resuma a próxima.", "value.concise"),
            ("Você explicou com detalhes demais; vá ao ponto.", "value.concise"),
            ("A resposta anterior se alongou; prefiro só o essencial.", "value.concise"),
            ("A resposta ficou curta e faltou explicar o motivo.", "value.detailed"),
            ("Pode desenvolver melhor os exemplos nas próximas respostas?", "value.detailed"),
            ("Faltou contexto e os passos da explicação anterior.", "value.detailed"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                signals = RuleCueExtractor().perceive(text).profile_signals
                self.assertEqual([signal.value_id for signal in signals], [expected])
                self.assertEqual([signal.source_kind for signal in signals],
                                 ["interaction_feedback"])

    def test_paraphrased_feedback_can_train_separate_owner_profiles(self):
        db = sqlite3.connect(":memory:")
        memory = StyleMemory(db)
        extractor = RuleCueExtractor()
        profiles = {
            "user.concise": (
                "A resposta ficou longa demais; resuma a próxima.",
                "Você explicou com detalhes demais; vá ao ponto.",
                "A resposta anterior se alongou; prefiro só o essencial.",
            ),
            "user.detailed": (
                "A resposta ficou curta e faltou explicar o motivo.",
                "Pode desenvolver melhor os exemplos nas próximas respostas?",
                "Faltou contexto e os passos da explicação anterior.",
            ),
        }
        for owner, messages in profiles.items():
            for index, text in enumerate(messages):
                signals = extractor.perceive(text).profile_signals
                accepted = memory.observe(
                    owner=owner, conversation_id=f"{owner}.session.{index}",
                    signals=signals, content_hash=f"{index + 1:x}" * 64,
                    observed_at=f"2026-12-16T13:0{index}:00Z",
                )
                self.assertEqual(accepted, 1)
                if index < 2:
                    self.assertEqual(memory.recall(owner, "2026-12-16T14:00:00Z"), ())
            learned = memory.recall(owner, "2026-12-16T14:00:00Z")
            expected = "value.concise" if owner.endswith("concise") else "value.detailed"
            self.assertEqual([(item.value, item.repeated_interactions) for item in learned],
                             [(expected, 3)])
        self.assertEqual(memory.recall("user.other", "2026-12-16T14:00:00Z"), ())
        db.close()


if __name__ == "__main__":
    unittest.main()
