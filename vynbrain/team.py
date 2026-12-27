"""Deterministic Brain specialists and a verified handoff to the reader model.

These roles are bounded local processors, not separate language models. Their
inputs are typed activations and graph packets; the current request remains
with the coordinator and is sent only to the final composer adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable, TypeVar
from weakref import WeakValueDictionary

from .graph import GraphPacket
from .pipeline import BrainGate, BrainModelAdapter, PreparedTurn
from .memory_scope import UNIVERSAL_FACTS, UniversalMemory
from .solver import SessionLedger, SolutionPlan
from .agenda import GapRecall

T = TypeVar("T")


@dataclass(frozen=True)
class SpecialistInput:
    controls: tuple[str, ...]
    suppressed_concepts: tuple[str, ...]
    current_states: tuple[str, ...]
    task_areas: tuple[str, ...]
    skill_ids: tuple[str, ...]
    activated_concepts: tuple[str, ...]
    profile_candidates: tuple[tuple[str, str], ...]
    universal_packet: GraphPacket | None
    personal_packet: GraphPacket
    solution_plan: SolutionPlan
    recall_gaps: tuple[GapRecall, ...]


@dataclass(frozen=True)
class AgentReport:
    role: str
    signals: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class TeamTurn:
    prepared: PreparedTurn
    reports: tuple[AgentReport, ...]
    verified: bool


class TeamIntegrityError(ValueError):
    """A specialist packet failed the scope or closed-set checks."""


class _PriorityProtectionAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        return AgentReport("priority_protection", (
            ("current_controls", data.controls),
            ("suppressed_memory_concepts", data.suppressed_concepts),
        ))


class _AffectAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        return AgentReport("affect", (("current_states", data.current_states),))


class _ReasoningAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        return AgentReport("reasoning", (
            ("task_areas", data.task_areas),
            ("activated_concepts", data.activated_concepts),
            ("unresolved_slots", data.solution_plan.unresolved_slots),
            ("essential_unknown_slot", (data.solution_plan.essential_unknown_slot or "",)),
            ("planned_checks", data.solution_plan.planned_checks),
            ("recall_gaps", tuple(
                f"{item.gap_id}:{item.status}:{item.returned_edges}/{item.allocated_edges}"
                for item in data.recall_gaps
            )),
        ))


class _SkillSelectorAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        return AgentReport("skill_selector", (("skill_ids", data.skill_ids),))


class _UniversalRecallAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        ids = tuple(fact.id for fact in data.universal_packet.facts) if data.universal_packet else ()
        return AgentReport("universal_recall", (("fact_ids", ids),))


class _PersonalRecallAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        return AgentReport("personal_recall", (
            ("fact_ids", tuple(fact.id for fact in data.personal_packet.facts)),
        ))


class _CandidateWriterAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        # Candidate signals are surfaced for an explicit confirmation flow;
        # this role never writes or confirms a durable profile fact.
        values = tuple(f"{subject}|{value}" for subject, value in data.profile_candidates)
        return AgentReport("memory_candidate", (("unconfirmed_candidates", values),))


class _VerifierAgent:
    def run(self, data: SpecialistInput) -> AgentReport:
        universal_ok = data.universal_packet is None
        if data.universal_packet is not None:
            actual = {
                (fact.id, fact.subject, fact.predicate, fact.object)
                for fact in data.universal_packet.facts
            }
            universal_ok = data.universal_packet.status == "evidence" and actual == set(UNIVERSAL_FACTS)
        return AgentReport("verifier", (("universal_closed_set", (str(universal_ok).lower(),)),))


class BrainTeam:
    """Run local role agents in a fixed order, then gate the composer handoff."""

    def __init__(self, gate: BrainGate) -> None:
        self.gate = gate
        self._issued_turns: WeakValueDictionary[int, TeamTurn] = WeakValueDictionary()
        self._agents = (
            _PriorityProtectionAgent(), _AffectAgent(), _ReasoningAgent(),
            _SkillSelectorAgent(), _UniversalRecallAgent(), _PersonalRecallAgent(),
            _CandidateWriterAgent(), _VerifierAgent(),
        )

    def prepare(self, owner: str, request_text: str, requested_at: str,
                session_ledger: SessionLedger | None = None,
                conversation_id: str | None = None,
                requested_action: str | None = None,
                authorization_resource: str | None = None,
                authorization_purpose: str | None = None) -> TeamTurn:
        prepared = self.gate.prepare(
            owner, request_text, requested_at, session_ledger, conversation_id,
            requested_action, authorization_resource, authorization_purpose,
        )
        specialist_input = SpecialistInput(
            prepared.current_controls, prepared.suppressed_memory_concepts,
            prepared.current_states, prepared.task_areas,
            tuple(item.skill_id for item in prepared.selected_skills),
            prepared.activated_concepts,
            prepared.profile_candidates, prepared.universal_packet, prepared.packet,
            prepared.solution_plan, prepared.recall_gaps,
        )
        reports = tuple(agent.run(specialist_input) for agent in self._agents)
        verification = dict(reports[-1].signals).get("universal_closed_set", ("false",))
        verified = verification == ("true",)
        if prepared.universal_packet is not None:
            self._verify_scoped_payload(prepared)
            verified = verified and prepared.presentation_policy == UniversalMemory.presentation_policy()
        turn = TeamTurn(prepared, reports, verified)
        self._issued_turns[id(turn)] = turn
        return turn

    @staticmethod
    def _verify_scoped_payload(turn: PreparedTurn) -> None:
        try:
            payload = json.loads(turn.evidence.payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise TeamIntegrityError("scoped memory payload is invalid JSON") from exc
        if not isinstance(payload, dict) or payload.get("schema") != "brain-memory-scope-v1":
            raise TeamIntegrityError("scoped memory payload has an unknown schema")
        universal = payload.get("universal", {})
        personal = payload.get("personal", {})
        if not isinstance(universal, dict) or not isinstance(personal, dict):
            raise TeamIntegrityError("memory namespace payloads must be objects")
        if universal.get("scope") != "universal_read_only" or personal.get("scope") != "personal_owner_scoped":
            raise TeamIntegrityError("memory namespaces lost their scope tags")
        universal_facts = universal.get("facts", [])
        personal_facts = personal.get("facts", [])
        actual = {
            (item.get("s"), item.get("p"), item.get("o"))
            for item in universal_facts
        }
        expected = {
            (subject_label, predicate, object_label)
            for _edge_id, subject, predicate, object_id in UNIVERSAL_FACTS
            for subject_label, object_label in [
                ("self identity" if subject == "concept.self_identity" else "Vyn",
                 "Vyn" if object_id == "identity.vyn" else "AIvyn"),
            ]
        }
        if len(universal_facts) != 2 or actual != expected or any(
            item.get("scope") != "universal_read_only" for item in universal_facts
        ):
            raise TeamIntegrityError("universal facts differ from the approved identity allowlist")
        if any(item.get("scope") != "personal_owner_scoped" for item in personal_facts):
            raise TeamIntegrityError("personal fact escaped its owner-scoped namespace")

    def complete(
        self, turn: TeamTurn, adapter: BrainModelAdapter,
        transport: Callable[[list[dict[str, str]]], T],
        conversation_history: tuple[dict[str, str], ...] | list[dict[str, str]] | None = None,
    ) -> T:
        if (not isinstance(turn, TeamTurn) or self._issued_turns.get(id(turn)) is not turn
                or not turn.verified):
            raise TeamIntegrityError("composer requires a turn issued by this BrainTeam")
        expected_roles = (
            "priority_protection", "affect", "reasoning", "skill_selector",
            "universal_recall", "personal_recall", "memory_candidate", "verifier",
        )
        if tuple(report.role for report in turn.reports) != expected_roles:
            raise TeamIntegrityError("Brain team reports are incomplete or out of order")
        if turn.prepared.universal_packet is not None:
            self._verify_scoped_payload(turn.prepared)
        context = json.dumps([
            {"role": report.role, "signals": [[key, list(values)] for key, values in report.signals]}
            for report in turn.reports
        ], ensure_ascii=True, separators=(",", ":"))
        return adapter.complete(
            turn.prepared, transport, agent_context=context,
            conversation_history=conversation_history,
        )
