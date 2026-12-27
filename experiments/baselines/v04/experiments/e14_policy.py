"""E14: offline replay for the symbolic control policy; no model/network calls."""
import json
import statistics
import time
from pathlib import Path

from experiments.baselines.v04.brain.agenda import AgendaRuntime, ReasoningAgenda, Requirement
from experiments.baselines.v04.brain.core import Budget, Runtime, Scope
from braincore.policy import PolicyState, StructuredPolicy, VerifiedOutcome
from experiments.baselines.v04.experiments.dataset import CASES, NOW, build


def _score(ids, gold):
    true_positive = len(ids & gold)
    precision = true_positive / len(ids) if ids else float(not gold)
    recall = true_positive / len(gold) if gold else float(not ids)
    return precision, recall


def _state_for(name, store, scope):
    visible_count = len(store.visible(scope, NOW))
    density = 'sparse' if visible_count <= 10 else 'balanced' if visible_count <= 64 else 'dense'
    return PolicyState(
        gap_count='multi' if name == 'mixed' else 'single',
        evidence_density=density,
        temporal=False,
        contradiction=False,
        budget='normal',
    )


def evaluate():
    store = build(40)
    runtime = Runtime(store)
    agenda_runtime = AgendaRuntime(runtime)
    budget = Budget(1600, 20, 2, 6)
    policy = StructuredPolicy(min_samples=3, token_budget=4096, token_penalty=0.05)
    rows = []
    totals = {
        action: {'exact': 0, 'precision': [], 'recall': [], 'chars': [], 'local_ms': []}
        for action in ('top3_global', 'top6_global', 'per_gap')
    }

    for name, query, compartments, gold in CASES:
        scope = Scope('alice', frozenset(compartments))
        if name == 'mixed':
            requirements = (
                Requirement('opera', 'Opera', compartments=frozenset(compartments)),
                Requirement('engram', 'Engram', compartments=frozenset(compartments)),
            )
        else:
            requirements = (Requirement('task', query, compartments=frozenset(compartments)),)
        agenda = ReasoningAgenda(requirements)
        state = _state_for(name, store, scope)
        action_outputs = {}
        for action in ('top3_global', 'top6_global', 'per_gap'):
            start = time.perf_counter()
            if action == 'per_gap':
                output = agenda_runtime.run(scope, agenda, NOW, budget, max_seeds_per_requirement=3)
            else:
                output = runtime.run(scope, query, NOW, budget, 'adaptive',
                                     seed_limit=3 if action == 'top3_global' else 6)
            local_ms = (time.perf_counter() - start) * 1000
            selected = {item['id'] for item in output['evidence']}
            precision, recall = _score(selected, gold)
            totals[action]['exact'] += int(selected == gold)
            totals[action]['precision'].append(precision)
            totals[action]['recall'].append(recall)
            totals[action]['chars'].append(output['context_chars'])
            totals[action]['local_ms'].append(local_ms)
            action_outputs[action] = {'selected': sorted(selected), 'precision': precision,
                                      'recall': recall, 'exact': selected == gold,
                                      'context_chars': output['context_chars'],
                                      'local_ms': local_ms}
            # Fixture gold is the independent deterministic verifier for this
            # exploratory replay; no model self-rating or text is used.
            policy.update(VerifiedOutcome(
                state=state, action=action, precision=precision, recall=recall,
                verifier='deterministic_gold', verified=True,
                input_tokens=None, output_tokens=None, latency_ms=local_ms,
            ))
        rows.append({'case': name, 'state': state.to_dict(), 'actions': action_outputs})

    summary = {}
    for action, metrics in totals.items():
        summary[action] = {
            'cases': len(CASES), 'exact': metrics['exact'],
            'macro_precision': statistics.mean(metrics['precision']),
            'macro_recall': statistics.mean(metrics['recall']),
            'mean_context_chars': statistics.mean(metrics['chars']),
            'mean_local_retrieval_ms': statistics.mean(metrics['local_ms']),
            'provider_tokens': None,
        }
    decisions = {}
    for row in rows:
        state = PolicyState(**row['state'])
        key = json.dumps(row['state'], sort_keys=True, separators=(',', ':'))
        decisions[key] = policy.choose(state)
    result = {
        'experiment': 'E14-symbolic-policy-replay',
        'status': 'exploratory_in_sample_replay',
        'dataset': '12-case synthetic v0.2 fixture; not independent or held out',
        'verifier': 'fixture gold IDs; structured precision/recall only',
        'learning': 'aggregate finite-state table; all three actions evaluated per case; no online exploration',
        'token_measurement': 'unavailable; characters and local CPU latency are reported separately',
        'quality_claim': 'no generalization or token-saving claim; these outcomes are not an independent test',
        'budget': {'chars': budget.chars, 'steps': budget.steps, 'depth': budget.depth, 'items': budget.items},
        'summary': summary,
        'learned_policy': policy.to_dict(),
        'in_sample_choices': decisions,
        'details': rows,
    }
    store.db.close()
    return result


if __name__ == '__main__':
    path = Path('experiments/e14_policy.json')
    result = evaluate()
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for action, row in result['summary'].items():
        print(action, row['exact'], row['cases'], round(row['macro_precision'], 3),
              round(row['macro_recall'], 3), round(row['mean_context_chars']))
    print('in-sample policy replay:', len(result['learned_policy']['cells']), 'aggregate cells')
