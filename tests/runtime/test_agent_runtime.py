import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from braincore.agent_runtime import (
    AGENT_API_KEY_ENV,
    AgentCompletion,
    AgentDecision,
    AgentModelRoute,
    AgentTeamFailure,
    NVIDIAAgentClient,
    NVIDIAAgentError,
    NvidiaBrainAgentTeam,
)
from braincore.provider_contract import (
    AgentModelProvider,
    ChatJsonProvider,
    StructuredChoiceProvider,
)
from braincore.graph import CognitiveGraph, ConceptPerceiver
from braincore.pipeline import BrainGate, BrainModelAdapter
from braincore.team import BrainTeam, TeamIntegrityError


class FixedEncoder:
    def encode_query(self, _text):
        return [1.0, 0.0]

    def encode_passages(self, texts):
        return [[1.0, 0.0] for _ in texts]


CONCEPTS = {
    "concept.current_affect": "current affect",
    "concept.privacy": "privacy",
    "concept.reasoning": "reasoning",
    "concept.response_style": "response style",
    "concept.task_analysis": "analyze data and results",
    "concept.task_code": "write or change code",
    "concept.task_debug": "debug an error",
    "concept.task_operate": "operate a service",
    "concept.task_planning": "plan work",
    "concept.task_test": "run tests",
    "concept.tone": "tone",
    "concept.urgency": "urgency",
}


class FakeNVIDIAResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit=-1):
        return self.payload


class NVIDIAAgentClientTests(unittest.TestCase):
    def test_nvidia_adapter_implements_provider_neutral_contracts(self):
        client = NVIDIAAgentClient("unit-test-secret", urlopen=lambda *_args, **_kwargs: None)

        self.assertIsInstance(client, ChatJsonProvider)
        self.assertIsInstance(client, StructuredChoiceProvider)
        self.assertIsInstance(client, AgentModelProvider)

    def test_from_environment_uses_brain_neutral_key(self):
        self.assertEqual(AGENT_API_KEY_ENV, "BRAIN_AGENT_API_KEY")
        with patch.dict(os.environ, {AGENT_API_KEY_ENV: "unit-test-secret"}, clear=True):
            client = NVIDIAAgentClient.from_environment()

        self.assertIsInstance(client, AgentModelProvider)

    def test_chat_and_systemone_use_typed_endpoints_and_token_usage(self):
        seen = []
        responses = [
            {"model": "chat-model", "choices": [{"message": {"content": "{}"}}],
             "usage": {"prompt_tokens": 13, "completion_tokens": 4}},
            {"model": "decision-model", "answers": {},
             "usage": {"input_tokens": 11, "output_tokens": 2}},
        ]

        def urlopen(request, timeout):
            seen.append((request.full_url, json.loads(request.data), timeout))
            return FakeNVIDIAResponse(responses[len(seen) - 1])

        client = NVIDIAAgentClient("unit-test-secret", timeout_seconds=7, urlopen=urlopen)
        chat = client.complete_chat("chat-model", [{"role": "user", "content": "synthetic"}])
        decision = client.decide("decision-model", "synthetic state", {"skill": {"type": "choice"}})

        self.assertTrue(seen[0][0].endswith("/chat/completions"))
        self.assertTrue(seen[1][0].endswith("/systemone"))
        self.assertEqual(seen[0][2], 7)
        self.assertEqual(chat.input_tokens, 13)
        self.assertEqual(chat.output_tokens, 4)
        self.assertIsInstance(chat, AgentCompletion)
        self.assertEqual(decision.input_tokens, 11)
        self.assertEqual(decision.output_tokens, 2)
        self.assertIsInstance(decision, AgentDecision)

    def test_http_failure_is_redacted_and_not_retried(self):
        calls = []
        secret = "unit-test-secret"

        def urlopen(_request, timeout):
            calls.append(timeout)
            raise urllib.error.HTTPError(
                "https://provider.invalid", 401, "unauthorized", {},
                None,
            )

        client = NVIDIAAgentClient(secret, urlopen=urlopen)
        with self.assertRaises(NVIDIAAgentError) as caught:
            client.complete_chat("model", [{"role": "user", "content": "synthetic"}])
        self.assertEqual(len(calls), 1)
        self.assertNotIn(secret, str(caught.exception))
        self.assertIn("HTTP 401", str(caught.exception))

    def test_malformed_chat_output_is_rejected(self):
        client = NVIDIAAgentClient(
            "unit-test-secret",
            urlopen=lambda *_args, **_kwargs: FakeNVIDIAResponse({"choices": []}),
        )
        with self.assertRaisesRegex(NVIDIAAgentError, "no usable choice"):
            client.complete_chat("model", [{"role": "user", "content": "synthetic"}])


class FakeAgentTeamClient:
    def __init__(self, invalid_plan=False):
        self.invalid_plan = invalid_plan
        self.calls = []

    def decide(self, model, state, questions):
        self.calls.append(("decision", model, state, questions))
        return AgentDecision({"answers": {"skill": {
            "type": "choice", "choice": "skill.code_change",
            "probabilities": {"skill.code_change": 0.9, "none": 0.1},
        }}}, model, 10, 2)

    def complete_chat(self, model, messages):
        self.calls.append(("chat", model, messages))
        wrapper = json.loads(messages[1]["content"])
        if "planning specialist" in messages[0]["content"]:
            brain = wrapper["input"]["local_brain"]
            body = {
                "relevant_fact_ids": ["fact.not-in-packet"] if self.invalid_plan else brain["known_fact_ids"],
                "selected_checks": brain["available_checks"],
                "selected_unknown_slots": brain["unresolved_slot_ids"],
                "goal_codes": brain["task_areas"],
            }
        else:
            body = {"issue_codes": [], "evidence_refs": []}
        return AgentCompletion(json.dumps(body), model, 17, 3)


class NVIDIAAgentTeamTests(unittest.TestCase):
    def setUp(self):
        self.graph = CognitiveGraph()
        perceiver = ConceptPerceiver(FixedEncoder(), CONCEPTS, min_score=0.5)
        self.gate = BrainGate(self.graph, perceiver)
        self.team = BrainTeam(self.gate)
        self.turn = self.team.prepare(
            "user.synthetic", "Implemente uma função no código e execute os testes.",
            "2026-12-16T12:00:00Z",
        )

    def tearDown(self):
        self.graph.db.close()

    def test_three_external_roles_are_bounded_and_handoff_is_verified(self):
        client = FakeAgentTeamClient()
        agents = NvidiaBrainAgentTeam(client)
        result = agents.run(self.turn)

        self.assertEqual([item.role for item in result.reports], [
            "nvidia_skill_mapper", "nvidia_plan_reviewer", "nvidia_evidence_critic",
        ])
        self.assertEqual([item.model for item in result.calls], [
            "nvidia/nemotron-3.5-decision-8b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
        ])
        self.assertEqual([item.status for item in result.calls], ["completed"] * 3)
        self.assertEqual(result.calls[0].decision_confidence, 0.9)
        criteria = client.calls[0][3]["skill"]["criteria"]
        self.assertEqual(set(criteria), {"none", "skill.code_change", "skill.validation"})
        plan_contract = json.loads(client.calls[1][2][1]["content"])["instruction"]
        critic_contract = json.loads(client.calls[2][2][1]["content"])["instruction"]
        self.assertIn('"relevant_fact_ids":[]', plan_contract)
        self.assertIn("available_checks -> selected_checks", plan_contract)
        self.assertIn('"issue_codes":[]', critic_contract)
        final_messages = []
        answer = self.team.complete(
            self.turn, BrainModelAdapter(self.gate),
            lambda messages: final_messages.append(messages) or "resposta sintética",
            external_reports=result.reports,
        )
        self.assertEqual(answer, "resposta sintética")
        self.assertIn("nvidia_evidence_critic", final_messages[0][0]["content"])
        self.assertNotIn("Implemente uma função", repr(result.reports))

    def test_unknown_fact_from_remote_agent_blocks_brain_handoff(self):
        agents = NvidiaBrainAgentTeam(FakeAgentTeamClient(invalid_plan=True))
        with self.assertRaises(AgentTeamFailure) as caught:
            agents.run(self.turn)
        self.assertEqual(caught.exception.role, "plan_reviewer")
        self.assertEqual(caught.exception.reason, "invalid_output")
        self.assertEqual([item.status for item in caught.exception.calls], [
            "completed", "failed",
        ])

    def test_agent_route_table_is_closed_and_protocol_specific(self):
        client = FakeAgentTeamClient()
        with self.assertRaisesRegex(ValueError, "three declared"):
            NvidiaBrainAgentTeam(client, routes={"skill_router": AgentModelRoute("x", "chat")})
        with self.assertRaisesRegex(ValueError, "typed NVIDIA decision"):
            NvidiaBrainAgentTeam(client, routes={
                "skill_router": AgentModelRoute("x", "chat"),
                "plan_reviewer": AgentModelRoute("x", "chat"),
                "evidence_critic": AgentModelRoute("x", "chat"),
            })


if __name__ == "__main__":
    unittest.main()
