import unittest

from braincore.graph import (
    CognitiveGraph, ConceptPerceiver, GraphBudget, GraphCue, GraphScope,
)


NOW = "2026-12-15T12:00:00Z"


class CognitiveGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = CognitiveGraph()
        for owner in ("user.alice", "user.bob"):
            for node_id, kind in (
                (owner, "user"),
                ("concept.response_style", "concept"),
                ("value.concise", "preference"),
                ("value.detailed", "preference"),
                ("state.urgent", "state"),
                ("state.frustrated", "state"),
                ("goal.project_alpha", "goal"),
            ):
                self.graph.add_node(owner, node_id, kind)

    def tearDown(self):
        self.graph.db.close()

    def add_pref(self, owner, eid, value, at, evidence):
        self.graph.add_fact(owner, eid, "concept.response_style", "prefers", value, evidence, at)

    def test_recall_returns_typed_triples_without_source_prose(self):
        self.add_pref("user.alice", "pref.1", "value.concise", NOW, "src.001")
        packet = self.graph.recall(
            GraphScope("user.alice"),
            GraphCue(("concept.response_style",), NOW, frozenset({"prefers"})),
        )
        self.assertEqual(packet.status, "evidence")
        self.assertEqual(packet.facts[0].object, "value.concise")
        self.assertEqual(packet.as_payload()["facts"][0]["p"], "prefers")
        self.assertNotIn("I prefer concise answers", packet.to_compact_json())
        self.assertNotIn("text", packet.as_payload()["facts"][0])

    def test_semantic_packet_exposes_bounded_node_labels_not_transcript(self):
        self.graph.add_node("user.alice", "concept.style", "concept", "response style")
        self.graph.add_node("user.alice", "value.short", "preference", "concise")
        self.graph.add_fact("user.alice", "edge.style", "concept.style", "prefers", "value.short",
                            "src.profile.1", NOW)
        packet = self.graph.recall(
            GraphScope("user.alice"),
            GraphCue(("concept.style",), NOW, frozenset({"prefers"})),
        )
        semantic = packet.to_semantic_json()
        self.assertIn('"s":"response style"', semantic)
        self.assertIn('"o":"concise"', semantic)
        self.assertNotIn("I prefer concise answers", semantic)

    def test_graph_node_labels_reject_sentences_and_newlines(self):
        with self.assertRaises(ValueError):
            self.graph.add_node("user.alice", "value.prose", "preference", "I prefer short answers.")
        with self.assertRaises(ValueError):
            self.graph.add_node("user.alice", "value.lines", "preference", "short\nanswers")

    def test_owner_partition_blocks_cross_user_fact_with_same_node_names(self):
        self.add_pref("user.alice", "pref.a", "value.concise", NOW, "src.a")
        self.add_pref("user.bob", "pref.b", "value.detailed", NOW, "src.b")
        packet = self.graph.recall(
            GraphScope("user.alice"),
            GraphCue(("concept.response_style",), NOW, frozenset({"prefers"})),
        )
        self.assertEqual([fact.object for fact in packet.facts], ["value.concise"])

    def test_correction_retracts_old_profile_edge_but_keeps_history(self):
        self.add_pref("user.alice", "pref.old", "value.detailed", "2026-12-01T10:00:00Z", "src.old")
        self.graph.retract("user.alice", "pref.old", "2026-12-10T10:00:00Z")
        self.add_pref("user.alice", "pref.new", "value.concise", "2026-12-10T10:00:00Z", "src.new")
        scope = GraphScope("user.alice")
        cue_now = GraphCue(("concept.response_style",), NOW, frozenset({"prefers"}))
        cue_then = GraphCue(("concept.response_style",), "2026-12-05T10:00:00Z", frozenset({"prefers"}))
        self.assertEqual([fact.object for fact in self.graph.recall(scope, cue_now).facts], ["value.concise"])
        self.assertEqual([fact.object for fact in self.graph.recall(scope, cue_then).facts], ["value.detailed"])
        self.assertEqual(self.graph.counts()["edges"], 2)

    def test_candidates_are_not_emitted_as_confirmed_memory(self):
        self.graph.add_fact(
            "user.alice", "candidate.1", "concept.response_style", "related",
            "value.concise", "src.candidate", NOW, state="candidate",
        )
        packet = self.graph.recall(
            GraphScope("user.alice"), GraphCue(("concept.response_style",), NOW, frozenset({"prefers"}))
        )
        self.assertEqual(packet.status, "abstain")

    def test_repeated_profile_signals_accumulate_but_require_user_confirmation(self):
        for index in range(3):
            at = f"2026-12-{10 + index:02d}T10:00:00Z"
            self.graph.add_fact(
                "user.alice", f"candidate.style.{index}", "concept.response_style", "prefers",
                "value.concise", f"src.session.{index}", at, confidence=0.9, state="candidate",
            )
        belief = self.graph.candidate_belief(
            "user.alice", "concept.response_style", "prefers", "value.concise", NOW,
            minimum_evidence=3,
        )
        self.assertEqual(belief.distinct_evidence, 3)
        self.assertTrue(belief.eligible_for_user_confirmation)
        before = self.graph.recall(
            GraphScope("user.alice"), GraphCue(("concept.response_style",), NOW, frozenset({"prefers"}))
        )
        self.assertEqual(before.status, "abstain")
        with self.assertRaises(PermissionError):
            self.graph.confirm_candidate(
                "user.alice", "profile.style.confirmed", "concept.response_style", "prefers",
                "value.concise", "src.confirmation", NOW, explicitly_confirmed=False,
            )
        self.graph.confirm_candidate(
            "user.alice", "profile.style.confirmed", "concept.response_style", "prefers",
            "value.concise", "src.confirmation", NOW, explicitly_confirmed=True,
        )
        after = self.graph.recall(
            GraphScope("user.alice"), GraphCue(("concept.response_style",), NOW, frozenset({"prefers"}))
        )
        self.assertEqual([fact.object for fact in after.facts], ["value.concise"])

    def test_query_budget_bounds_graph_expansion(self):
        self.graph.add_fact("user.alice", "e1", "concept.response_style", "related", "value.concise", "src.1", NOW)
        self.graph.add_fact("user.alice", "e2", "value.concise", "supports", "goal.project_alpha", "src.2", NOW)
        packet = self.graph.recall(
            GraphScope("user.alice"), GraphCue(("concept.response_style",), NOW, max_hops=4),
            GraphBudget(edges=1, hops=4),
        )
        self.assertLessEqual(len(packet.facts), 1)
        self.assertLessEqual(packet.nodes_visited, 3)

    def test_relevant_edge_wins_budget_over_high_degree_noise(self):
        for index in range(20):
            node_id = f"noise.{index}"
            self.graph.add_node("user.alice", node_id, "concept")
            self.graph.add_fact(
                "user.alice", f"edge.noise.{index}", "concept.response_style", "related",
                node_id, f"src.noise.{index}", NOW,
            )
        self.add_pref("user.alice", "pref.target", "value.concise", NOW, "src.target")
        packet = self.graph.recall(
            GraphScope("user.alice"),
            GraphCue(("concept.response_style",), NOW, frozenset({"prefers"})),
            GraphBudget(edges=1, hops=1),
        )
        self.assertEqual([fact.object for fact in packet.facts], ["value.concise"])
        self.assertLessEqual(packet.edges_examined, 1)

    def test_segmented_perception_batches_queries_without_changing_rankings(self):
        class BatchEncoder:
            def __init__(self):
                self.batch_calls = 0

            def encode_passages(self, texts):
                return [[1.0, 0.0] if "style" in text else [0.0, 1.0] for text in texts]

            def encode_query(self, text):
                return [1.0, 0.0] if "short" in text else [0.0, 1.0]

            def encode_queries(self, texts):
                self.batch_calls += 1
                return [self.encode_query(text) for text in texts]

        encoder = BatchEncoder()
        perceiver = ConceptPerceiver(
            encoder,
            {"concept.response_style": "response style", "concept.project": "project goal"},
            min_score=0.8,
        )
        batched = perceiver.perceive_segments("keep it short. explain the project")
        single = tuple({hit.node_id: hit for part in ("keep it short", "explain the project")
                        for hit in perceiver.perceive(part, len(perceiver._ids))}.values())
        self.assertEqual([hit.node_id for hit in batched], ["concept.project", "concept.response_style"])
        self.assertEqual(encoder.batch_calls, 1)
        self.assertEqual({hit.node_id: hit.score for hit in batched},
                         {hit.node_id: hit.score for hit in single})

    def test_urgency_cue_does_not_activate_unrelated_affect_state(self):
        self.graph.add_node("user.alice", "concept.urgency", "concept")
        self.graph.add_fact("user.alice", "about.urgent", "state.urgent", "about",
                            "concept.urgency", "src.ontology.urgent", NOW)
        self.graph.add_fact("user.alice", "state.edge.urgent", "user.alice", "in_state",
                            "state.urgent", "src.turn.urgent", NOW)
        self.graph.add_fact("user.alice", "state.edge.frustrated", "user.alice", "in_state",
                            "state.frustrated", "src.turn.frustrated", NOW)
        packet = self.graph.recall(
            GraphScope("user.alice"),
            GraphCue(("concept.urgency",), NOW, frozenset({"in_state"}), max_hops=2),
        )
        self.assertEqual([fact.object for fact in packet.facts], ["state.urgent"])

    def test_free_form_prose_cannot_be_persisted_as_graph_identity(self):
        with self.assertRaises(ValueError):
            self.graph.add_node("user.alice", "I like long explanations", "preference")

    def test_local_perceiver_maps_text_to_typed_concept_ids(self):
        class Encoder:
            def encode_passages(self, texts):
                return [[1.0, 0.0] if "style" in text else [0.0, 1.0] for text in texts]

            def encode_query(self, text):
                return [1.0, 0.0] if "short" in text else [0.0, 1.0]

        perceiver = ConceptPerceiver(
            Encoder(),
            {"concept.response_style": "response style", "concept.project": "project goal"},
            min_score=0.8,
        )
        hits = perceiver.perceive("keep the answer short, please")
        self.assertEqual([hit.node_id for hit in hits], ["concept.response_style"])


if __name__ == "__main__":
    unittest.main()
