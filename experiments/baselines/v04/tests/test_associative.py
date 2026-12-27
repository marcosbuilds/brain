import unittest

from experiments.baselines.v04.brain.associative import AssociativeMemory
from experiments.baselines.v04.brain.core import Budget, Scope, Store


class FixtureEncoder:
    def __init__(self):
        self.passage_calls = 0
        self.vectors = {
            "O projeto usa SQLite no protótipo.": [1.0, 0.0, 0.0],
            "O PC aprova um dispositivo antes da conexão.": [0.0, 1.0, 0.0],
            "A receita usa farinha e água.": [0.0, 0.0, 1.0],
        }

    def encode_query(self, text):
        return {
            "Qual banco é usado no protótipo?": [1.0, 0.0, 0.0],
            "Quem aprova o aparelho?": [0.0, 1.0, 0.0],
        }[text]

    def encode_passages(self, texts):
        self.passage_calls += 1
        return [self.vectors[text] for text in texts]


class AssociativeMemoryTests(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.store.source("alice", "chat")
        self.store.put("alice", "e1", "brain", "fact", "O projeto usa SQLite no protótipo.", "chat", "2026-12-15T10:00:00Z")
        self.store.put("alice", "e2", "brain", "fact", "O PC aprova um dispositivo antes da conexão.", "chat", "2026-12-15T10:01:00Z")
        self.store.put("alice", "e3", "brain", "fact", "A receita usa farinha e água.", "chat", "2026-12-15T10:02:00Z")
        self.memory = AssociativeMemory(self.store, FixtureEncoder())
        self.scope = Scope("alice", frozenset({"brain"}))

    def test_pattern_completion_recovers_from_partial_query(self):
        packet = self.memory.retrieve(self.scope, "Qual banco é usado no protótipo?", "2026-12-15T11:00:00Z", Budget(items=1, chars=300))
        self.assertEqual(packet.status, "evidence")
        self.assertEqual([item.id for item in packet.fragments], ["e1"])
        self.assertIn("pattern_completion", packet.trace)

    def test_pattern_separation_keeps_distinct_engrams(self):
        packet = self.memory.retrieve(self.scope, "Quem aprova o aparelho?", "2026-12-15T11:00:00Z", Budget(items=2, chars=600))
        self.assertEqual(packet.fragments[0].id, "e2")
        self.assertEqual(len({item.id for item in packet.fragments}), len(packet.fragments))
        self.assertIn("pattern_separation", packet.trace)

    def test_scope_filters_before_encoder_output(self):
        packet = self.memory.retrieve(Scope("bob", frozenset({"brain"})), "Qual banco é usado no protótipo?", "2026-12-15T11:00:00Z")
        self.assertEqual(packet.status, "abstain")
        self.assertEqual(packet.fragments, ())

    def test_passage_vectors_are_reused_without_bypassing_scope(self):
        budget = Budget(items=1, chars=300)
        self.memory.retrieve(self.scope, "Qual banco é usado no protótipo?", "2026-12-15T11:00:00Z", budget)
        self.memory.retrieve(self.scope, "Qual banco é usado no protótipo?", "2026-12-15T11:00:00Z", budget)
        self.assertEqual(self.memory.encoder.passage_calls, 1)


if __name__ == "__main__":
    unittest.main()
