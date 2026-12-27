import unittest

from braincore.policy import PolicyState, StructuredPolicy, VerifiedOutcome


class StructuredPolicyTests(unittest.TestCase):
    def setUp(self):
        self.state = PolicyState('single', 'balanced')

    def signal(self, action, precision, recall, tokens=None, verified=True, scope_violation=False):
        return VerifiedOutcome(
            state=self.state, action=action, precision=precision, recall=recall,
            verifier='deterministic_gold', verified=verified,
            scope_violation=scope_violation,
            input_tokens=None if tokens is None else tokens - 20,
            output_tokens=None if tokens is None else 20,
        )

    def test_updates_only_from_verified_results_and_quarantines_unsafe_feedback(self):
        policy = StructuredPolicy(min_samples=1)
        self.assertFalse(policy.update(self.signal('top3_global', 1, 1, verified=False)))
        self.assertFalse(policy.update(self.signal('top3_global', 1, 1, scope_violation=True)))
        self.assertEqual(policy.rejected_feedback, 2)
        self.assertEqual(policy.choose(self.state)['basis'], 'conservative_prior')

    def test_prefers_lower_token_action_when_verified_quality_is_equal(self):
        policy = StructuredPolicy(min_samples=3, token_budget=4000, token_penalty=0.5)
        for _ in range(3):
            policy.update(self.signal('top3_global', 1, 1, 1000))
            policy.update(self.signal('per_gap', 1, 1, 1600))
            policy.update(self.signal('top6_global', 1, 1, 3000))
        decision = policy.choose(self.state)
        self.assertEqual(decision['action'], 'top3_global')
        self.assertEqual(decision['basis'], 'verified_quality_and_tokens')
        self.assertEqual(decision['mean_total_tokens'], 1000)

    def test_without_token_measurements_policy_does_not_claim_token_savings(self):
        policy = StructuredPolicy(min_samples=2)
        for _ in range(2):
            policy.update(self.signal('per_gap', 1, 1))
            policy.update(self.signal('top3_global', 0.8, 0.7))
        decision = policy.choose(self.state)
        self.assertEqual(decision['action'], 'per_gap')
        self.assertEqual(decision['basis'], 'verified_quality_only')
        self.assertIsNone(decision['mean_total_tokens'])

    def test_policy_ir_round_trip_stores_only_finite_state_aggregates(self):
        policy = StructuredPolicy(min_samples=1)
        policy.update(self.signal('top3_global', 1, 0.5, 96))
        encoded = policy.to_dict()
        restored = StructuredPolicy.from_dict(encoded)
        self.assertEqual(restored.to_dict(), encoded)
        self.assertEqual(restored.fingerprint(), policy.fingerprint())
        self.assertNotIn('prompt', str(encoded).lower())
        encoded['cells'][0]['state']['compartments'] = ['personal']
        with self.assertRaises(ValueError):
            StructuredPolicy.from_dict(encoded)

    def test_untrusted_model_quality_fields_are_not_accepted_as_verifier(self):
        with self.assertRaises(ValueError):
            VerifiedOutcome(self.state, 'top3_global', 1, 1, 'model_self_report', True)
        with self.assertRaises(ValueError):
            VerifiedOutcome(self.state, 'top3_global', 1, 1, 'human_review', 'yes')


if __name__ == '__main__':
    unittest.main()
