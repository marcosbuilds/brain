import unittest

from braincore.graph import CognitiveGraph, GraphCue, GraphScope
from braincore.perception import RuleCueExtractor, TurnPerception, fuse_concept_activations


class RuleCueExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = RuleCueExtractor()

    def test_explicit_task_cue_preserves_independent_semantic_intent(self):
        perception = TurnPerception((), (), (), ("concept.task_debug",), 0)

        fused = fuse_concept_activations(("concept.task_code",), perception)

        self.assertEqual(fused, ("concept.task_code", "concept.task_debug"))

    def test_fused_explicit_and_semantic_concepts_are_deduplicated(self):
        perception = TurnPerception((), (), (), ("concept.task_debug",), 0)

        fused = fuse_concept_activations(
            ("concept.task_debug", "concept.task_code", "concept.task_code"),
            perception,
        )

        self.assertEqual(fused, ("concept.task_code", "concept.task_debug"))
        self.assertEqual(len(fused), len(set(fused)))

    def test_explicit_preference_becomes_candidate_signal(self):
        result = self.extractor.perceive("Eu prefiro respostas curtas e diretas.")
        self.assertEqual(len(result.profile_signals), 1)
        self.assertEqual(result.profile_signals[0].value_id, "value.concise")
        self.assertEqual(result.profile_signals[0].predicate, "prefers")

    def test_negated_preference_flips_only_the_preference_value(self):
        result = self.extractor.perceive("Não prefiro respostas curtas; gosto de respostas detalhadas.")
        self.assertEqual(result.profile_signals[-1].value_id, "value.detailed")

    def test_immediate_want_is_a_turn_control_not_a_durable_profile(self):
        result = self.extractor.perceive("Quero respostas curtas nesta resposta.")
        self.assertEqual(result.profile_signals, ())
        self.assertIn("value.concise", result.current_constraints)

    def test_preference_marker_does_not_spread_across_comma_to_another_domain(self):
        result = self.extractor.perceive(
            "Prefiro respostas curtas, compare as opções com justificativa."
        )
        self.assertEqual(
            {(signal.concept_id, signal.value_id) for signal in result.profile_signals},
            {("concept.response_style", "value.concise")},
        )

    def test_direct_instruction_affects_turn_but_is_not_profile_memory(self):
        result = self.extractor.perceive("Responda curto e compare as opções passo a passo.")
        self.assertEqual(result.profile_signals, ())
        self.assertIn("value.concise", result.current_constraints)
        self.assertIn("value.stepwise", result.current_constraints)

    def test_negated_direct_instruction_flips_current_control(self):
        result = self.extractor.perceive("Não seja conciso; explique passo a passo.")
        self.assertIn("value.detailed", result.current_constraints)
        self.assertIn("value.stepwise", result.current_constraints)

    def test_quoted_or_code_content_is_not_treated_as_user_memory(self):
        result = self.extractor.perceive(
            'O arquivo dizia `eu prefiro respostas curtas` e citava "meus dados ficam offline".'
        )
        self.assertTrue(result.abstained)
        self.assertEqual(result.profile_signals, ())
        self.assertEqual(result.ignored_untrusted_spans, 2)

    def test_assistant_messages_never_create_profile_signals(self):
        result = self.extractor.perceive("Eu prefiro respostas curtas.", role="assistant")
        self.assertTrue(result.abstained)

    def test_affect_and_urgency_are_turn_local_states(self):
        result = self.extractor.perceive("Estou frustrado e preciso resolver agora.")
        self.assertEqual(set(result.current_states), {"state.frustrated", "state.urgent"})
        self.assertEqual(result.profile_signals, ())

    def test_task_intent_does_not_become_personality(self):
        result = self.extractor.perceive("Investigue o erro e corrija a falha observada.")
        self.assertIn("concept.task_debug", result.task_areas)
        self.assertEqual(result.profile_signals, ())

    def test_concurrency_diagnosis_maps_to_debugging_gap(self):
        result = self.extractor.perceive(
            "Liste a sequência mínima para investigar a duplicação de jobs."
        )
        self.assertIn("concept.task_debug", result.task_areas)
        self.assertEqual(result.profile_signals, ())

    def test_incident_and_concurrent_duplicate_map_to_debugging_gap(self):
        result = self.extractor.perceive(
            "Incidente: teste concorrente encontrou duplicação de jobs com a mesma chave."
        )
        self.assertIn("concept.task_debug", result.task_areas)

    def test_ambiguous_unknown_message_abstains(self):
        result = self.extractor.perceive("Qual receita combina com uma viagem chuvosa?")
        self.assertTrue(result.abstained)

    def test_profile_write_persists_only_candidate_triple_and_short_labels(self):
        graph = CognitiveGraph()
        result = self.extractor.perceive("Eu prefiro respostas curtas.")
        written = self.extractor.persist_profile_signals(
            graph, "user.alfa", result, "source.turn.01", "2026-12-15T12:00:00Z",
        )
        self.assertEqual(written, 1)
        candidate = graph.candidate_belief(
            "user.alfa", "concept.response_style", "prefers", "value.concise",
            "2026-12-15T12:00:00Z",
        )
        self.assertEqual(candidate.distinct_evidence, 1)
        packet = graph.recall(
            GraphScope("user.alfa"),
            GraphCue(("concept.response_style",), "2026-12-15T12:00:00Z", frozenset({"prefers"})),
        )
        self.assertEqual(packet.status, "abstain")
        labels = graph.db.execute("SELECT label FROM graph_nodes WHERE owner=?", ("user.alfa",)).fetchall()
        self.assertTrue(all("prefiro respostas" not in (row[0] or "") for row in labels))

    def test_current_emotion_expires_without_changing_profile(self):
        graph = CognitiveGraph()
        result = self.extractor.perceive("Estou frustrado.")
        self.extractor.persist_current_states(
            graph, "user.alfa", result, "source.turn.02", "2026-12-15T12:00:00Z",
        )
        active = graph.recall(
            GraphScope("user.alfa"),
            GraphCue(("user.alfa",), "2026-12-15T12:30:00Z", frozenset({"in_state"})),
        )
        expired = graph.recall(
            GraphScope("user.alfa"),
            GraphCue(("user.alfa",), "2026-12-15T14:00:00Z", frozenset({"in_state"})),
        )
        self.assertEqual(active.status, "evidence")
        self.assertEqual(expired.status, "abstain")


if __name__ == "__main__":
    unittest.main()
