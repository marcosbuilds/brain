import unittest

from experiments.baselines.v04.brain.agenda import AgendaRuntime, ReasoningAgenda, Requirement, parse_agenda, planner_prompt, plan_with_model
from experiments.baselines.v04.brain.core import Budget, Runtime, Scope
from braincore.policy import PolicyState, StructuredPolicy, VerifiedOutcome
from experiments.baselines.v04.experiments.dataset import NOW, build
from types import SimpleNamespace


class AgendaTests(unittest.TestCase):
    def setUp(self):
        self.store = build()
        self.runtime = AgendaRuntime(Runtime(self.store))

    def tearDown(self):
        self.store.db.close()

    def test_multi_gap_seeds_preserve_both_topics(self):
        scope = Scope('alice', frozenset({'brain', 'study'}))
        agenda = ReasoningAgenda((
            Requirement('opera', 'Opera', compartments=frozenset({'study'})),
            Requirement('engram', 'Engram', compartments=frozenset({'brain'})),
        ))
        result = self.runtime.run(scope, agenda, NOW, Budget(1600, 20, 2, 6))
        self.assertEqual(set(result['seed_ids']), {'a04', 'a05', 'b01', 'b02'})
        self.assertEqual({r['requirement_id']: set(r['candidate_ids']) for r in result['agenda']}, {
            'opera': {'b01', 'b02'}, 'engram': {'a04', 'a05'},
        })
        self.assertTrue(all(r['state'] == 'open' for r in result['agenda']))
        self.assertEqual(set(result['unverified_candidate_ids']), {'a04', 'a05', 'b01', 'b02'})

    def test_global_budget_exhaustion_is_not_called_unknown(self):
        scope = Scope('alice', frozenset({'brain', 'study'}))
        agenda = ReasoningAgenda((
            Requirement('opera', 'Opera', compartments=frozenset({'study'}), priority=10),
            Requirement('engram', 'Engram', compartments=frozenset({'brain'})),
        ))
        result = self.runtime.run(scope, agenda, NOW, Budget(200, 0, 0, 1))
        rows = {r['requirement_id']: r for r in result['agenda']}
        self.assertEqual(rows['opera']['candidate_status'], 'candidates')
        self.assertEqual(rows['engram']['candidate_status'], 'budget_exhausted')
        self.assertEqual(rows['engram']['state'], 'open')

    def test_no_evidence_keeps_gap_unknown(self):
        scope = Scope('alice', frozenset({'brain'}))
        agenda = ReasoningAgenda((Requirement('missing', 'quasar', compartments=frozenset({'brain'})),))
        result = self.runtime.run(scope, agenda, NOW)
        self.assertEqual(result['agenda'][0]['candidate_status'], 'none_found')
        self.assertEqual(result['agenda'][0]['state'], 'unknown')

    def test_untrusted_plan_cannot_expand_scope(self):
        value = {'version': 1, 'requirements': [{'id': 'r1', 'question': 'Opera',
                 'compartments': ['private']}]}
        with self.assertRaises(PermissionError):
            parse_agenda(value, {'brain'})

    def test_untrusted_plan_rejects_unknown_fields_and_cycles(self):
        with self.assertRaises(ValueError):
            parse_agenda({'version': 1, 'requirements': [{'id': 'r1', 'question': 'Opera', 'tools': ['web']}]}, {'brain'})
        with self.assertRaises(ValueError):
            ReasoningAgenda((Requirement('a', 'one', depends_on=('b',)),
                             Requirement('b', 'two', depends_on=('a',))))

    def test_planner_prompt_contains_task_not_memory(self):
        prompt = planner_prompt('What did I study?', {'study'})
        self.assertIn('What did I study?', prompt)
        self.assertIn('Allowed compartments', prompt)
        self.assertNotIn('favorite breakfast', prompt)

    def test_model_proposal_is_parsed_before_retrieval(self):
        class FixtureAdapter:
            def complete(self, request, budget):
                self.request = request
                return SimpleNamespace(text='{"version":1,"requirements":[{"id":"study","question":"Opera",'
                    '"compartments":["study"],"priority":5}]}', request_id='fixture')
        adapter = FixtureAdapter()
        scope = Scope('alice', frozenset({'study'}))
        agenda, result = plan_with_model('What did I study?', scope, adapter, object(),
                                         'fixture-model', 'offline-e02')
        self.assertEqual(agenda.requirements[0].id, 'study')
        self.assertEqual(result.request_id, 'fixture')
        self.assertEqual(adapter.request.model, 'fixture-model')
        self.assertIn('Allowed compartments', adapter.request.input)

    def test_control_policy_selects_symbolic_action_and_marks_candidates_unverified(self):
        scope = Scope('alice', frozenset({'brain'}))
        agenda = ReasoningAgenda((Requirement('task', 'Engram', compartments=frozenset({'brain'})),))
        state = PolicyState('single', 'balanced')
        policy = StructuredPolicy(min_samples=1)
        for _ in range(3):
            policy.update(VerifiedOutcome(state, 'top6_global', 1, 1, 'deterministic_gold', True,
                                          input_tokens=200, output_tokens=40))
            policy.update(VerifiedOutcome(state, 'top3_global', 1, 0.5, 'deterministic_gold', True,
                                          input_tokens=100, output_tokens=20))
        result = self.runtime.run_controlled(scope, agenda, NOW, policy, state, Budget(1600, 20, 2, 6))
        self.assertEqual(result['control_policy']['action'], 'top6_global')
        self.assertFalse(result['control_policy']['verified_during_run'])
        self.assertEqual(result['llm_calls'], 0)
        self.assertEqual(result['agenda'][0]['state'], 'open')
        self.assertEqual(result['agenda'][0]['candidate_status'], 'candidates')

    def test_control_policy_rejects_gap_count_that_disagrees_with_agenda(self):
        scope = Scope('alice', frozenset({'brain'}))
        agenda = ReasoningAgenda((Requirement('task', 'Engram', compartments=frozenset({'brain'})),))
        with self.assertRaises(ValueError):
            self.runtime.run_controlled(scope, agenda, NOW, StructuredPolicy(),
                                        PolicyState('multi', 'balanced'))


if __name__ == '__main__':
    unittest.main()
