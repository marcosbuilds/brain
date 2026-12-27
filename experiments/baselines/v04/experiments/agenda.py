"""Exploratory E02 pilot on the v0.2 synthetic corpus; not a held-out benchmark."""
import json
import statistics
from pathlib import Path

from experiments.baselines.v04.brain.agenda import AgendaRuntime, ReasoningAgenda, Requirement
from experiments.baselines.v04.brain.core import Budget, Runtime, Scope
from experiments.baselines.v04.experiments.dataset import CASES, NOW, build


def _score(ids, gold):
    tp = len(ids & gold)
    return {
        'precision': tp / len(ids) if ids else float(not gold),
        'recall': tp / len(gold) if gold else float(not ids),
        'exact': ids == gold,
    }


def evaluate():
    store = build(40)
    runtime = Runtime(store)
    agenda_runtime = AgendaRuntime(runtime)
    budget = Budget(1600, 20, 2, 6)
    methods = {'top3_global': [], 'top6_global': [], 'per_gap': []}
    for name, query, compartments, gold in CASES:
        scope = Scope('alice', frozenset(compartments))
        global3 = runtime.run(scope, query, NOW, budget, 'adaptive', seed_limit=3)
        global6 = runtime.run(scope, query, NOW, budget, 'adaptive', seed_limit=6)
        if name == 'mixed':
            requirements = (Requirement('opera', 'Opera', compartments=frozenset(compartments)),
                            Requirement('engram', 'Engram', compartments=frozenset(compartments)))
        else:
            requirements = (Requirement('task', query, compartments=frozenset(compartments)),)
        agenda = ReasoningAgenda(requirements)
        per_gap = agenda_runtime.run(scope, agenda, NOW, budget, max_seeds_per_requirement=3)
        outputs = {'top3_global': global3, 'top6_global': global6, 'per_gap': per_gap}
        for method, output in outputs.items():
            selected = {item['id'] for item in output['evidence']}
            score = _score(selected, gold)
            methods[method].append({
                'case': name, 'selected': sorted(selected), 'gold': sorted(gold),
                **score, 'context_chars': output['context_chars'],
                'seed_ids': output.get('seed_ids', []),
                'agenda': output.get('agenda', []),
            })
    store.db.close()
    summary = {}
    for method, rows in methods.items():
        summary[method] = {
            'cases': len(rows),
            'exact': sum(row['exact'] for row in rows),
            'macro_precision': statistics.mean(row['precision'] for row in rows),
            'macro_recall': statistics.mean(row['recall'] for row in rows),
            'mean_context_chars': statistics.mean(row['context_chars'] for row in rows),
            'details': rows,
        }
    return {
        'experiment': 'E02-pilot',
        'dataset': 'v0.2 fixture reused; queries and gold are not independent or held out',
        'status': 'exploratory; not a gate result or generalization claim',
        'budget': {'chars': budget.chars, 'steps': budget.steps, 'depth': budget.depth, 'items': budget.items},
        'results': summary,
    }


if __name__ == '__main__':
    data = evaluate()
    path = Path('experiments/agenda_e02.json')
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, row in data['results'].items():
        print(name, row['exact'], row['cases'], round(row['macro_precision'], 3),
              round(row['macro_recall'], 3), round(row['mean_context_chars']))
