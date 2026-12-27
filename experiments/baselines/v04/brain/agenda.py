"""Typed, bounded reasoning agenda for evidence-oriented retrieval."""
from dataclasses import dataclass
import json
import re

from .core import Budget, Runtime, Scope, lexical
from .models import CompletionRequest, ModelError


_STATES = {'open', 'supported', 'conflicted', 'unknown', 'closed'}
_EVIDENCE_TYPES = {'any', 'fact', 'evidence', 'episode', 'personal'}


@dataclass(frozen=True)
class Requirement:
    id: str
    question: str
    evidence_type: str = 'any'
    compartments: frozenset[str] | None = None
    priority: int = 0
    depends_on: tuple[str, ...] = ()
    state: str = 'open'

    def __post_init__(self):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', self.id):
            raise ValueError('invalid requirement id')
        if not isinstance(self.question, str) or not self.question.strip() or len(self.question) > 1024:
            raise ValueError('requirement question must contain 1–1024 characters')
        if not isinstance(self.evidence_type, str) or self.evidence_type not in _EVIDENCE_TYPES:
            raise ValueError('unsupported evidence type')
        if self.compartments is not None and (type(self.compartments) is not frozenset or
                                               not all(isinstance(c, str) and c for c in self.compartments)):
            raise ValueError('invalid compartment')
        if type(self.priority) is not int or not 0 <= self.priority <= 100:
            raise ValueError('priority must be an integer from 0 to 100')
        if type(self.depends_on) is not tuple or any(not isinstance(d, str) for d in self.depends_on):
            raise ValueError('dependencies must be a tuple of ids')
        if len(set(self.depends_on)) != len(self.depends_on) or self.id in self.depends_on:
            raise ValueError('invalid dependencies')
        if self.state not in _STATES:
            raise ValueError('unsupported requirement state')


@dataclass(frozen=True)
class ReasoningAgenda:
    requirements: tuple[Requirement, ...]
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1 or type(self.requirements) is not tuple or not 1 <= len(self.requirements) <= 16:
            raise ValueError('agenda must contain 1–16 requirements at version 1')
        ids = {r.id for r in self.requirements}
        if len(ids) != len(self.requirements):
            raise ValueError('duplicate requirement id')
        if any(dep not in ids for r in self.requirements for dep in r.depends_on):
            raise ValueError('dependency does not exist in agenda')
        by_id = {r.id: r for r in self.requirements}
        visiting, visited = set(), set()

        def visit(rid):
            if rid in visiting:
                raise ValueError('agenda dependencies must be acyclic')
            if rid in visited:
                return
            visiting.add(rid)
            for dep in by_id[rid].depends_on:
                visit(dep)
            visiting.remove(rid)
            visited.add(rid)

        for rid in sorted(ids):
            visit(rid)


def planner_prompt(task: str, allowed_compartments) -> str:
    """Build a planning-only prompt; it never includes memory evidence."""
    if not isinstance(task, str) or not task.strip() or len(task) > 4096:
        raise ValueError('task must contain 1–4096 characters')
    compartments = sorted(set(allowed_compartments))
    return (
        'Decompose the user task into the smallest set of independently verifiable evidence requirements. '
        'Return only JSON matching {"version":1,"requirements":[{"id":"r1","question":"...",'
        '"evidence_type":"any|fact|evidence|episode|personal","compartments":[...],'
        '"priority":0,"depends_on":[]} ]}. Use at most 16 requirements. '
        'Do not answer the task, invent facts, request new permissions, or add compartments. '
        'A requirement is a retrieval target, not proof that it is true. '
        f'Allowed compartments: {json.dumps(compartments, ensure_ascii=False)}\n'
        f'Task: {json.dumps(task, ensure_ascii=False)}'
    )


def parse_agenda(value, allowed_compartments) -> ReasoningAgenda:
    """Validate untrusted planner output against the trusted caller's scope."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError('planner output is not valid JSON') from exc
    if not isinstance(value, dict) or set(value) != {'version', 'requirements'} or type(value['version']) is not int or value['version'] != 1:
        raise ValueError('invalid agenda envelope')
    if not isinstance(value['requirements'], list):
        raise ValueError('requirements must be a list')
    allowed = frozenset(allowed_compartments)
    requirements = []
    fields = {'id', 'question', 'evidence_type', 'compartments', 'priority', 'depends_on'}
    for raw in value['requirements']:
        if not isinstance(raw, dict) or set(raw) - fields or not {'id', 'question'} <= set(raw):
            raise ValueError('invalid requirement fields')
        compartments = raw.get('compartments')
        if compartments is not None:
            if not isinstance(compartments, list) or any(not isinstance(c, str) for c in compartments):
                raise ValueError('compartments must be a list of strings')
            compartments = frozenset(compartments)
            if not compartments <= allowed:
                raise PermissionError('planner requested a compartment outside trusted scope')
        depends = raw.get('depends_on', [])
        if not isinstance(depends, list) or any(not isinstance(d, str) for d in depends):
            raise ValueError('depends_on must be a list of requirement ids')
        requirements.append(Requirement(
            id=raw['id'], question=raw['question'],
            evidence_type=raw.get('evidence_type', 'any'),
            compartments=compartments, priority=raw.get('priority', 0),
            depends_on=tuple(depends),
        ))
    return ReasoningAgenda(tuple(requirements))


def plan_with_model(task: str, trusted_scope: Scope, adapter, budget,
                    model: str, experiment_id: str, max_output_tokens: int = 512):
    """Ask a model for requirements only, then validate its plan locally."""
    request = CompletionRequest(model, planner_prompt(task, trusted_scope.compartments),
                                max_output_tokens, experiment_id)
    result = adapter.complete(request, budget)
    try:
        agenda = parse_agenda(result.text, trusted_scope.compartments)
    except (ValueError, PermissionError):
        raise ModelError('invalid_plan', 'planner output failed local agenda validation',
                         request_id=result.request_id) from None
    return agenda, result


class AgendaRuntime:
    """Round-robin seed allocation; evidence candidates remain unverified."""
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    def run(self, scope: Scope, agenda: ReasoningAgenda, asof: str,
            budget: Budget = Budget(), max_seeds_per_requirement: int = 3):
        if type(max_seeds_per_requirement) is not int or not 0 <= max_seeds_per_requirement <= 20:
            raise ValueError('max_seeds_per_requirement must be from 0 to 20')
        rows = self.runtime.store.visible(scope, asof)
        by_requirement = {}
        ordered_requirements = sorted(
            (r for r in agenda.requirements if r.state != 'closed'),
            key=lambda r: (-r.priority, r.id),
        )
        for requirement in ordered_requirements:
            compartments = scope.compartments if requirement.compartments is None else requirement.compartments
            if not compartments <= scope.compartments:
                raise PermissionError('requirement scope exceeds trusted scope')
            scoped = {eid: row for eid, row in rows.items() if row['compartment'] in compartments
                      and (requirement.evidence_type == 'any' or row['kind'] == requirement.evidence_type)}
            scores = lexical(requirement.question, scoped)
            by_requirement[requirement.id] = sorted(
                ((eid, score) for eid, score in scores.items() if score > 0),
                key=lambda pair: (-pair[1], pair[0]),
            )

        seeds, per_requirement = {}, {r.id: [] for r in ordered_requirements}
        limit = min(budget.items, max_seeds_per_requirement * len(ordered_requirements))
        for rank in range(max_seeds_per_requirement):
            for requirement in ordered_requirements:
                candidates = by_requirement[requirement.id]
                if rank >= len(candidates):
                    continue
                eid, score = candidates[rank]
                if eid not in seeds and len(seeds) >= limit:
                    continue
                seeds[eid] = max(score, seeds.get(eid, 0.0))
                per_requirement[requirement.id].append(eid)

        combined_query = ' '.join(r.question for r in ordered_requirements)
        run = self.runtime.run_seeded(scope, combined_query, asof, seeds, budget, method='adaptive')
        reports = []
        for requirement in agenda.requirements:
            selected = per_requirement.get(requirement.id, [])
            raw_available = len(by_requirement.get(requirement.id, []))
            if requirement.state == 'closed':
                candidate_status = 'closed'
            elif selected:
                candidate_status = 'candidates'
            elif raw_available:
                candidate_status = 'budget_exhausted'
            else:
                candidate_status = 'none_found'
            reports.append({
                'requirement_id': requirement.id,
                'state': (requirement.state if selected or requirement.state != 'open' or raw_available
                          else 'unknown'),
                'candidate_status': candidate_status,
                'candidate_ids': selected,
                'available_candidates': raw_available,
            })
        run['agenda'] = reports
        run['seed_ids'] = sorted(seeds)
        run['unverified_candidate_ids'] = sorted(seeds)
        return run

    def run_controlled(self, scope: Scope, agenda: ReasoningAgenda, asof: str,
                       policy, state, budget: Budget = Budget(),
                       max_seeds_per_requirement: int = 3):
        """Apply a symbolic policy choice; learning remains an external verified step."""
        active_gaps = sum(r.state != 'closed' for r in agenda.requirements)
        expected_gap_bucket = 'multi' if active_gaps > 1 else 'single'
        if state.gap_count != expected_gap_bucket:
            raise ValueError('policy gap feature does not match the validated agenda')
        decision = policy.choose(state)
        action = decision['action']
        if action == 'per_gap':
            result = self.run(scope, agenda, asof, budget, max_seeds_per_requirement)
        elif action in {'top3_global', 'top6_global'}:
            query = ' '.join(r.question for r in agenda.requirements if r.state != 'closed')
            limit = 3 if action == 'top3_global' else 6
            result = self.runtime.run(scope, query, asof, budget, 'adaptive', seed_limit=limit)
            rows = self.runtime.store.visible(scope, asof)
            selected_ids = {item['id'] for item in result['evidence']}
            reports = []
            for requirement in agenda.requirements:
                if requirement.state == 'closed':
                    reports.append({'requirement_id': requirement.id, 'state': 'closed',
                                    'candidate_status': 'closed', 'candidate_ids': [],
                                    'available_candidates': 0})
                    continue
                compartments = scope.compartments if requirement.compartments is None else requirement.compartments
                scoped = {eid: row for eid, row in rows.items()
                          if row['compartment'] in compartments and
                          (requirement.evidence_type == 'any' or row['kind'] == requirement.evidence_type)}
                available = lexical(requirement.question, scoped)
                direct_selected = sorted(eid for eid in selected_ids
                                         if eid in available and available[eid] > 0)
                if direct_selected:
                    status = 'candidates'
                elif any(score > 0 for score in available.values()):
                    status = 'budget_exhausted'
                else:
                    status = 'none_found'
                reports.append({
                    'requirement_id': requirement.id,
                    'state': requirement.state if status != 'none_found' else 'unknown',
                    'candidate_status': status,
                    'candidate_ids': direct_selected,
                    'available_candidates': sum(score > 0 for score in available.values()),
                })
            result['agenda'] = reports
            result['unverified_candidate_ids'] = sorted(selected_ids)
        else:
            raise ValueError('policy selected an unsupported retrieval action')
        result['control_policy'] = {
            **decision,
            'state': state.to_dict(),
            'action': action,
            'verified_during_run': False,
        }
        return result
