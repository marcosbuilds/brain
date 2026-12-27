import unittest

from braincore.agenda import RecallAgenda, RetrievalGap, recall_by_gap
from braincore.graph import CognitiveGraph, GraphBudget, GraphScope


class RetrievalAgendaTests(unittest.TestCase):
    def setUp(self):
        self.graph = CognitiveGraph()
        for node_id, kind in (
            ("concept.task_debugging", "concept"),
            ("concept.response_style", "concept"),
            ("value.concise", "preference"),
            ("evidence.trace", "evidence"),
        ):
            self.graph.ensure_node("user.test", node_id, kind)
        self.graph.add_fact(
            "user.test", "edge.debug", "concept.task_debugging", "supports",
            "evidence.trace", "src.debug", "2026-12-16T10:00:00Z",
        )
        self.graph.add_fact(
            "user.test", "edge.style", "concept.response_style", "prefers",
            "value.concise", "src.style", "2026-12-16T10:00:00Z",
        )

    def tearDown(self):
        self.graph.db.close()

    def test_equal_budget_preserves_evidence_from_each_gap(self):
        agenda = RecallAgenda((
            RetrievalGap("task.debugging", ("concept.task_debugging",),
                         frozenset({"supports"}), priority=70),
            RetrievalGap("profile.style", ("concept.response_style",),
                         frozenset({"prefers"}), priority=90),
        ))
        packet, gaps = recall_by_gap(
            self.graph, GraphScope("user.test"), agenda, "2026-12-16T12:00:00Z",
            GraphBudget(edges=2, hops=1),
        )
        self.assertEqual({fact.id for fact in packet.facts}, {"edge.debug", "edge.style"})
        self.assertEqual({item.allocated_edges for item in gaps}, {1})
        self.assertTrue(all(item.status == "evidence" for item in gaps))

    def test_priority_only_allocates_budget_remainder(self):
        agenda = RecallAgenda((
            RetrievalGap("task.debugging", ("concept.task_debugging",),
                         frozenset({"supports"}), priority=70),
            RetrievalGap("profile.style", ("concept.response_style",),
                         frozenset({"prefers"}), priority=90),
        ))
        packet, gaps = recall_by_gap(
            self.graph, GraphScope("user.test"), agenda, "2026-12-16T12:00:00Z",
            GraphBudget(edges=1, hops=1),
        )
        self.assertEqual([fact.id for fact in packet.facts], ["edge.style"])
        self.assertEqual([(item.gap_id, item.allocated_edges) for item in gaps],
                         [("profile.style", 1), ("task.debugging", 0)])

    def test_agenda_rejects_duplicate_gap_ids_and_invalid_predicates(self):
        gap = RetrievalGap("profile.style", ("concept.response_style",), frozenset({"prefers"}))
        with self.assertRaises(ValueError):
            RecallAgenda((gap, gap))
        with self.assertRaises(ValueError):
            RetrievalGap("profile.style", ("concept.response_style",), frozenset({"invented"}))


if __name__ == "__main__":
    unittest.main()
