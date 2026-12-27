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
            universal_ok = data.universal_packet.status == "abstain" and not data.universal_packet.facts
        return AgentReport("verifier", (("shared_scope_valid", (str(universal_ok).lower(),)),))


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
        verification = dict(reports[-1].signals).get("shared_scope_valid", ("false",))
        verified = verification == ("true",)
        if prepared.universal_packet is not None:
            self._verify_scoped_payload(prepared)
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
        if (universal.get("status") != "abstain" or not isinstance(universal_facts, list)
                or universal_facts):
            raise TeamIntegrityError("shared namespace violates the empty contract")
        if not isinstance(personal_facts, list):
            raise TeamIntegrityError("personal facts must remain a list")
        if any(not isinstance(item, dict) or item.get("scope") != "personal_owner_scoped"
               for item in personal_facts):
            raise TeamIntegrityError("personal fact escaped its owner-scoped namespace")

    def complete(
        self, turn: TeamTurn, adapter: BrainModelAdapter,
        transport: Callable[[list[dict[str, str]]], T],
        external_reports: tuple[AgentReport, ...] = (),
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
        if external_reports:
            self._verify_external_reports(turn, external_reports)
        context = json.dumps([
            {"role": report.role, "signals": [[key, list(values)] for key, values in report.signals]}
            for report in (*turn.reports, *external_reports)
        ], ensure_ascii=True, separators=(",", ":"))
        return adapter.complete(turn.prepared, transport, agent_context=context)

    def _verify_external_reports(
        self, turn: TeamTurn, reports: tuple[AgentReport, ...],
    ) -> None:
        expected_roles = (
            "nvidia_skill_mapper", "nvidia_plan_reviewer", "nvidia_evidence_critic",
        )
        if tuple(report.role for report in reports) != expected_roles:
            raise TeamIntegrityError("external Brain agent reports are incomplete or out of order")

        known_fact_ids = {fact.id for fact in turn.prepared.packet.facts}
        if turn.prepared.universal_packet is not None:
            known_fact_ids.update(fact.id for fact in turn.prepared.universal_packet.facts)
        skill_ids = {activation.skill_id for activation in turn.prepared.selected_skills}
        task_areas = set(turn.prepared.task_areas)
        checks = set(turn.prepared.solution_plan.planned_checks)
        unknown_slots = set(turn.prepared.solution_plan.unresolved_slots)
        issue_codes = {"unsupported_evidence", "contradiction", "out_of_scope",
                       "unknown_time", "ambiguous_input"}

        mapper = self._signals(reports[0])
        if set(mapper) != {"suggested_skill_ids"} or len(mapper["suggested_skill_ids"]) > 1:
            raise TeamIntegrityError("external skill report has an invalid shape")
        self._validate_subset(mapper["suggested_skill_ids"], skill_ids, "skill")

        planner = self._signals(reports[1])
        planner_fields = {
            "relevant_fact_ids", "selected_checks", "selected_unknown_slots", "goal_codes",
        }
        if set(planner) != planner_fields:
            raise TeamIntegrityError("external plan report has an invalid shape")
        self._validate_subset(planner["relevant_fact_ids"], known_fact_ids, "fact")
        self._validate_subset(planner["selected_checks"], checks, "check")
        self._validate_subset(planner["selected_unknown_slots"], unknown_slots, "unknown slot")
        self._validate_subset(planner["goal_codes"], task_areas, "task area")

        critic = self._signals(reports[2])
        if set(critic) != {"issue_codes", "evidence_refs"}:
            raise TeamIntegrityError("external critic report has an invalid shape")
        self._validate_subset(critic["issue_codes"], issue_codes, "issue code")
        self._validate_subset(critic["evidence_refs"], known_fact_ids | {"request"}, "evidence reference")

    @staticmethod
    def _signals(report: AgentReport) -> dict[str, tuple[str, ...]]:
        signals = dict(report.signals)
        if len(signals) != len(report.signals) or any(
            not isinstance(key, str) or not isinstance(values, tuple)
            or any(not isinstance(value, str) for value in values)
            for key, values in report.signals
        ):
            raise TeamIntegrityError("agent signals must be unique typed string lists")
        return signals

    @staticmethod
    def _validate_subset(values: tuple[str, ...], allowed: set[str], label: str) -> None:
        if len(values) != len(set(values)) or any(value not in allowed for value in values):
            raise TeamIntegrityError(f"external agent returned an unknown or repeated {label}")
