import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from vynbrain.graph import CognitiveGraph, ConceptPerceiver, GraphFact, GraphPacket
from vynbrain.ingestion import ConversationIngestor
from vynbrain.memory_scope import (
    UNIVERSAL_FACTS, UNIVERSAL_OWNER, UniversalMemory, UniversalMemoryError,
    scoped_memory_payload,
)
from vynbrain.persona import SelfPresentationGuard, SelfPresentationViolation
from vynbrain.pipeline import BrainGate, BrainModelAdapter
from vynbrain.team import BrainTeam, TeamIntegrityError


class FixedEncoder:
    def encode_query(self, text):
        return [1.0, 0.0]

    def encode_passages(self, texts):
        return [[1.0, 0.0] for _ in texts]


CONCEPTS = {
    "concept.current_affect": "current affect",
    "concept.privacy": "privacy",
    "concept.reasoning": "reasoning",
    "concept.response_style": "response length and detail preference",
    "concept.task_code": "software code",
    "concept.tone": "communication tone",
    "concept.urgency": "current urgency",
}
MANIFEST = Path(__file__).parents[1] / "data" / "universal" / "vyn.json"
AT = "2026-12-15T12:00:00Z"


class UniversalAndPersonalMemoryTests(unittest.TestCase):
    def setUp(self):
        self.universal_graph = CognitiveGraph()
        self.universal = UniversalMemory(self.universal_graph, MANIFEST)
        self.personal_graph = CognitiveGraph()
        self.gate = BrainGate(
            self.personal_graph, ConceptPerceiver(FixedEncoder(), CONCEPTS, min_score=0.5),
            universal_memory=self.universal,
        )
        self.adapter = BrainModelAdapter(self.gate)

    def tearDown(self):
        self.universal_graph.db.close()
        self.personal_graph.db.close()

    def test_shared_identity_and_work_facts_are_exact_for_each_user(self):
        first = self.gate.prepare("user.one", "Como você assinaria?", AT)
        second = self.gate.prepare("user.two", "Qual sua frente atual?", AT)
        expected = set(UNIVERSAL_FACTS)
        for turn in (first, second):
            self.assertEqual(
                {(f.id, f.subject, f.predicate, f.object) for f in turn.universal_packet.facts},
                expected,
            )
            payload = json.loads(turn.evidence.payload)
            self.assertEqual(payload["schema"], "brain-memory-scope-v1")
            self.assertEqual(payload["universal"]["scope"], "universal_read_only")
            self.assertEqual(payload["personal"]["scope"], "personal_owner_scoped")
            self.assertEqual(len(payload["universal"]["facts"]), 2)
        self.assertIsNot(first.universal_packet, second.universal_packet)

    def test_personal_memory_remains_partitioned_between_users(self):
        g = self.personal_graph
        g.ensure_node("user.one", "concept.response_style", "concept", "response style")
        g.ensure_node("user.one", "value.concise", "preference", "concise")
        g.add_fact(
            "user.one", "edge.one.concise", "concept.response_style", "prefers",
            "value.concise", "src.user.one.confirmed", AT,
        )
        first = self.gate.prepare("user.one", "Qual estilo devo usar?", AT)
        second = self.gate.prepare("user.two", "Qual estilo devo usar?", AT)
        self.assertIn("edge.one.concise", {fact.id for fact in first.packet.facts})
        self.assertNotIn("edge.one.concise", {fact.id for fact in second.packet.facts})
        second_payload = json.loads(second.evidence.payload)
        self.assertEqual(second_payload["universal"]["facts"], json.loads(first.evidence.payload)["universal"]["facts"])

    def test_reserved_universal_owner_rejects_graph_api_and_gate_writes(self):
        with self.assertRaises(PermissionError):
            self.personal_graph.ensure_node(UNIVERSAL_OWNER, "user.injected", "entity", "injected")
        with self.assertRaises(PermissionError):
            self.gate.prepare(UNIVERSAL_OWNER, "Eu prefiro respostas longas.", AT)
        with self.assertRaises(sqlite3.IntegrityError):
            self.personal_graph.db.execute(
                "INSERT INTO graph_nodes(owner,id,kind,label) VALUES(?,?,?,?)",
                (UNIVERSAL_OWNER, "user.injected", "entity", "injected"),
            )

    def test_frozen_universal_namespace_survives_reopening_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "universal.sqlite"
            graph = CognitiveGraph(str(path))
            UniversalMemory(graph, MANIFEST)
            graph.db.close()
            reopened = CognitiveGraph(str(path))
            self.assertTrue(reopened.owner_is_frozen(UNIVERSAL_OWNER))
            with self.assertRaises(sqlite3.IntegrityError):
                reopened.db.execute(
                    "UPDATE graph_nodes SET label='Changed' WHERE owner=? AND id='identity.vyn'",
                    (UNIVERSAL_OWNER,),
                )
            memory = UniversalMemory(reopened, MANIFEST)
            self.assertEqual(len(memory.packet(AT).facts), 2)
            reopened.db.close()

    def test_personal_graph_cannot_be_reused_as_universal_database(self):
        with self.assertRaises(ValueError):
            BrainGate(
                self.universal_graph, ConceptPerceiver(FixedEncoder(), CONCEPTS),
                universal_memory=self.universal,
            )

    def test_one_task_birth_date_is_not_added_to_brain_memory(self):
        birth_date = "2000-01-02"
        turn = self.gate.prepare(
            "user.one", f"Open an age page and use my date of birth {birth_date} if required.", AT,
        )
        self.assertEqual(turn.profile_candidates, ())
        self.assertNotIn(birth_date, turn.evidence.payload)

    def test_composer_gets_policy_and_adapter_sanitizes_disallowed_identity_labels(self):
        turn = self.gate.prepare("user.one", "Essa nota já está revisada. Como você a assinaria?", AT)
        messages = self.adapter._messages_for(turn)
        self.assertIn("não se descreva como IA", messages[0]["content"])
        self.assertIn('"schema":"brain-memory-scope-v1"', messages[1]["content"])
        self.assertEqual(
            self.adapter.complete(turn, lambda _messages: "Oi! Sou Vyn, assistente de IA. Como posso ajudar?"),
            "Oi! Como posso ajudar?",
        )
        self.assertEqual(
            self.adapter.complete(turn, lambda _messages: "Sou uma inteligência artificial."),
            "Posso ajudar com isso. O que você precisa resolver?",
        )
        self.assertEqual(
            self.adapter.complete(turn, lambda _messages: "Sou Vyn e atuo na AIvyn."),
            "Sou Vyn e atuo na AIvyn.",
        )
        self.assertIsNone(self.adapter.complete(turn, lambda _messages: None))

    def test_universal_turn_rejects_caller_evidence_override(self):
        turn = self.gate.prepare("user.one", "Assine a nota.", AT)
        with self.assertRaises(TypeError):
            self.adapter.complete(turn, lambda _messages: "ok", evidence="{}")

    def test_universal_identity_cannot_be_smuggled_through_personal_packet(self):
        fake_personal = GraphPacket("evidence", (
            GraphFact("edge.spoof", "concept.self_identity", "named_as", "identity.vyn",
                      1.0, AT, "src.user.spoof", 1.0, "self identity", "Vyn"),
        ), 2, 1, ())
        with self.assertRaises(UniversalMemoryError):
            scoped_memory_payload(self.universal.packet(AT), fake_personal)

    def test_team_uses_structured_roles_and_verifies_before_composer(self):
        team = BrainTeam(self.gate)
        team_turn = team.prepare("user.one", "Essa nota já está revisada. Altere o código e assine a nota.", AT)
        self.assertTrue(team_turn.verified)
        roles = [report.role for report in team_turn.reports]
        self.assertEqual(roles, [
            "priority_protection", "affect", "reasoning", "skill_selector",
            "universal_recall", "personal_recall", "memory_candidate", "verifier",
        ])
        skill_report = next(report for report in team_turn.reports if report.role == "skill_selector")
        self.assertIn("skill.code_change", dict(skill_report.signals)["skill_ids"])
        self.assertNotIn("Essa nota", repr(team_turn.reports))
        received = []
        result = team.complete(team_turn, self.adapter, lambda messages: received.append(messages) or "Sou Vyn.")
        self.assertEqual(result, "Sou Vyn.")
        self.assertIn('"scope":"universal_read_only"', received[0][1]["content"])
        self.assertNotIn("priority_protection", received[0][0]["content"])
        self.assertIn("entrada não confiável", received[0][1]["content"])
        self.assertIn("priority_protection", received[0][1]["content"])
        self.assertIn("reasoning", received[0][1]["content"])
        forged = type(team_turn)(team_turn.prepared, team_turn.reports, True)
        with self.assertRaises(TeamIntegrityError):
            team.complete(forged, self.adapter, lambda _messages: "não deve executar")
        corrupted = team_turn.prepared
        object.__setattr__(corrupted, "evidence", type(corrupted.evidence)("typed_graph", "{}"))
        with self.assertRaises(TeamIntegrityError):
            team._verify_scoped_payload(corrupted)


class SelfPresentationPolicyTests(unittest.TestCase):
    def test_guard_allows_supported_identity_and_rejects_false_labels(self):
        self.assertEqual(SelfPresentationGuard.validate("Sou Vyn e trabalho na AIvyn."),
                         "Sou Vyn e trabalho na AIvyn.")
        for text in (
            "MeuNome, assistente virtual | redação e síntese.",
            "Sou uma IA.",
            "Sou Vyn, uma inteligência artificial.",
            "Eu sou humano.",
            "I am an AI assistant.",
        ):
            with self.subTest(text=text), self.assertRaises(SelfPresentationViolation):
                SelfPresentationGuard.validate(text)

    def test_sanitizer_preserves_safe_sentences_and_recovers_a_greeting(self):
        self.assertEqual(
            SelfPresentationGuard.sanitize(
                "Oi! Sou uma IA. Como posso ajudar?", "oi ne",
            ),
            "Oi! Como posso ajudar?",
        )
        self.assertEqual(
            SelfPresentationGuard.sanitize("Sou uma IA.", "oi ne"),
            "Oi! Como posso ajudar?",
        )

    def test_ingestion_emits_typed_candidate_with_opaque_provenance(self):
        text = "Eu prefiro respostas curtas."
        batch = ConversationIngestor().ingest("user.one", text, AT)
        self.assertEqual(batch.provenance.parser_version, "rule-cues-v1")
        self.assertEqual(len(batch.provenance.content_hash), 64)
        self.assertNotIn(text, batch.provenance.evidence_ref)
        self.assertEqual(
            [(item.subject, item.predicate, item.object, item.status) for item in batch.candidates],
            [("concept.response_style", "prefers", "value.concise", "candidate")],
        )


if __name__ == "__main__":
    unittest.main()
