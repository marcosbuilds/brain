"""Structured, non-linguistic policy learning from verified experiment outcomes.

The policy stores only finite control features and aggregate counters. It never
reads prompts, evidence text, model prose, chain-of-thought, or personal records.
"""
from dataclasses import dataclass
import hashlib
import json
import math


POLICY_VERSION = 1
_GAPS = {'single', 'multi'}
_DENSITIES = {'sparse', 'balanced', 'dense'}
_BUDGETS = {'tight', 'normal', 'ample'}
_ACTIONS = ('top3_global', 'per_gap', 'top6_global')
_VERIFIERS = {'deterministic_gold', 'human_review', 'independent_tool'}


@dataclass(frozen=True)
class PolicyState:
    """Finite structural state produced by trusted Attention/measurement code."""
    gap_count: str
    evidence_density: str
    temporal: bool = False
    contradiction: bool = False
    budget: str = 'normal'

    def __post_init__(self):
        if (not isinstance(self.gap_count, str) or not isinstance(self.evidence_density, str)
                or not isinstance(self.budget, str) or self.gap_count not in _GAPS
                or self.evidence_density not in _DENSITIES or self.budget not in _BUDGETS):
            raise ValueError('unsupported symbolic policy feature')
        if type(self.temporal) is not bool or type(self.contradiction) is not bool:
            raise ValueError('boolean policy features must be explicit booleans')

    def key(self):
        return (self.gap_count, self.evidence_density, self.temporal,
                self.contradiction, self.budget)

    def to_dict(self):
        return {'gap_count': self.gap_count, 'evidence_density': self.evidence_density,
                'temporal': self.temporal, 'contradiction': self.contradiction,
                'budget': self.budget}


@dataclass(frozen=True)
class VerifiedOutcome:
    """A structured signal from gold labels, human review, or an independent tool."""
    state: PolicyState
    action: str
    precision: float
    recall: float
    verifier: str
    verified: bool
    scope_violation: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None

    def __post_init__(self):
        if not isinstance(self.action, str) or self.action not in _ACTIONS:
            raise ValueError('unsupported policy action')
        if not isinstance(self.verifier, str) or self.verifier not in _VERIFIERS:
            raise ValueError('outcome requires an independent verifier')
        if type(self.verified) is not bool or type(self.scope_violation) is not bool:
            raise ValueError('verification and scope flags must be booleans')
        for name in ('precision', 'recall'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be between 0 and 1')
        if (self.input_tokens is None) != (self.output_tokens is None):
            raise ValueError('token counts must both be present or both be unavailable')
        for value in (self.input_tokens, self.output_tokens):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError('token counts must be non-negative integers')
        if self.latency_ms is not None and (type(self.latency_ms) not in (int, float)
                                            or not math.isfinite(self.latency_ms) or self.latency_ms < 0):
            raise ValueError('latency_ms must be finite and non-negative')

    @property
    def quality(self):
        total = self.precision + self.recall
        return 0.0 if total == 0 else 2 * self.precision * self.recall / total

    @property
    def tokens(self):
        if self.input_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


@dataclass
class _Cell:
    samples: int = 0
    quality_sum: float = 0.0
    token_samples: int = 0
    token_sum: int = 0
    latency_samples: int = 0
    latency_sum_ms: float = 0.0


class StructuredPolicy:
    """Finite-state controller with shrinkage-free, auditable aggregate learning.

    It is not a trained language model. Updates are post-run and require verified
    feedback. Live selection never explores; experiments evaluate arms separately.
    """
    def __init__(self, *, min_samples=3, token_budget=4096, token_penalty=0.05):
        if type(min_samples) is not int or min_samples < 1:
            raise ValueError('min_samples must be positive')
        if type(token_budget) is not int or token_budget < 1:
            raise ValueError('token_budget must be positive')
        if type(token_penalty) not in (int, float) or not math.isfinite(token_penalty) or not 0 <= token_penalty <= 1:
            raise ValueError('token_penalty must be between 0 and 1')
        self.min_samples = min_samples
        self.token_budget = token_budget
        self.token_penalty = float(token_penalty)
        self._cells = {}
        self.rejected_feedback = 0

    @staticmethod
    def _state_key(state):
        if not isinstance(state, PolicyState):
            raise TypeError('state must be a PolicyState')
        return state.key()

    def update(self, outcome: VerifiedOutcome):
        if not isinstance(outcome, VerifiedOutcome):
            raise TypeError('outcome must be a VerifiedOutcome')
        if not outcome.verified or outcome.scope_violation:
            self.rejected_feedback += 1
            return False
        key = (self._state_key(outcome.state), outcome.action)
        cell = self._cells.setdefault(key, _Cell())
        cell.samples += 1
        cell.quality_sum += outcome.quality
        if outcome.tokens is not None:
            cell.token_samples += 1
            cell.token_sum += outcome.tokens
        if outcome.latency_ms is not None:
            cell.latency_samples += 1
            cell.latency_sum_ms += float(outcome.latency_ms)
        return True

    def _exact_cell(self, state, action):
        return self._cells.get((self._state_key(state), action), _Cell())

    def choose(self, state: PolicyState):
        """Choose a measured action or a conservative rule-based prior."""
        cells = {action: self._exact_cell(state, action) for action in _ACTIONS}
        eligible = {a: c for a, c in cells.items() if c.samples >= self.min_samples}
        token_complete = bool(eligible) and all(c.token_samples == c.samples for c in eligible.values())
        use_token_cost = token_complete and all(c.token_samples >= self.min_samples for c in eligible.values())
        if eligible:
            ranked = []
            for action, cell in eligible.items():
                quality = cell.quality_sum / cell.samples
                mean_tokens = cell.token_sum / cell.token_samples if cell.token_samples else None
                utility = quality
                if use_token_cost:
                    utility -= self.token_penalty * min(1.0, mean_tokens / self.token_budget)
                ranked.append((utility, -_ACTIONS.index(action), action, quality, mean_tokens))
            utility, _, action, quality, mean_tokens = max(ranked)
            return {
                'action': action,
                'basis': 'verified_quality_and_tokens' if use_token_cost else 'verified_quality_only',
                'samples': cells[action].samples,
                'mean_verified_f1': round(quality, 6),
                'mean_total_tokens': None if mean_tokens is None else round(mean_tokens, 2),
                'utility': round(utility, 6),
                'policy_version': POLICY_VERSION,
            }
        action = 'per_gap' if state.gap_count == 'multi' else 'top3_global'
        return {
            'action': action,
            'basis': 'conservative_prior',
            'samples': 0,
            'mean_verified_f1': None,
            'mean_total_tokens': None,
            'utility': None,
            'policy_version': POLICY_VERSION,
        }

    def aggregate(self):
        rows = []
        for (state_key, action), cell in sorted(self._cells.items(), key=lambda item: (item[0][0], item[0][1])):
            state = PolicyState(*state_key[:2], temporal=state_key[2],
                                contradiction=state_key[3], budget=state_key[4])
            rows.append({
                'state': state.to_dict(), 'action': action,
                'samples': cell.samples, 'quality_sum': round(cell.quality_sum, 9),
                'token_samples': cell.token_samples, 'token_sum': cell.token_sum,
                'latency_samples': cell.latency_samples,
                'latency_sum_ms': round(cell.latency_sum_ms, 6),
            })
        return rows

    def to_dict(self):
        return {
            'version': POLICY_VERSION,
            'representation': 'symbolic_finite_state_utility',
            'min_samples': self.min_samples,
            'token_budget': self.token_budget,
            'token_penalty': self.token_penalty,
            'rejected_feedback': self.rejected_feedback,
            'cells': self.aggregate(),
        }

    def fingerprint(self):
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_dict(cls, value):
        expected = {'version', 'representation', 'min_samples', 'token_budget',
                    'token_penalty', 'rejected_feedback', 'cells'}
        if (not isinstance(value, dict) or set(value) != expected
                or type(value.get('version')) is not int or value.get('version') != POLICY_VERSION):
            raise ValueError('invalid PolicyIR envelope')
        if value['representation'] != 'symbolic_finite_state_utility' or not isinstance(value['cells'], list):
            raise ValueError('unsupported PolicyIR representation')
        policy = cls(min_samples=value['min_samples'], token_budget=value['token_budget'],
                     token_penalty=value['token_penalty'])
        rejected = value['rejected_feedback']
        if type(rejected) is not int or rejected < 0:
            raise ValueError('invalid rejected feedback count')
        policy.rejected_feedback = rejected
        row_fields = {'state', 'action', 'samples', 'quality_sum', 'token_samples',
                      'token_sum', 'latency_samples', 'latency_sum_ms'}
        state_fields = {'gap_count', 'evidence_density', 'temporal', 'contradiction', 'budget'}
        for row in value['cells']:
            if not isinstance(row, dict) or set(row) != row_fields or not isinstance(row['state'], dict) or set(row['state']) != state_fields:
                raise ValueError('invalid PolicyIR cell')
            state = PolicyState(**row['state'])
            action = row['action']
            if not isinstance(action, str) or action not in _ACTIONS:
                raise ValueError('invalid PolicyIR action')
            samples, quality_sum = row['samples'], row['quality_sum']
            token_samples, token_sum = row['token_samples'], row['token_sum']
            latency_samples, latency_sum = row['latency_samples'], row['latency_sum_ms']
            if (type(samples) is not int or samples < 1 or type(token_samples) is not int
                    or not 0 <= token_samples <= samples or type(token_sum) is not int or token_sum < 0
                    or type(latency_samples) is not int or not 0 <= latency_samples <= samples
                    or type(quality_sum) not in (int, float) or not math.isfinite(quality_sum)
                    or not 0 <= quality_sum <= samples
                    or type(latency_sum) not in (int, float) or not math.isfinite(latency_sum) or latency_sum < 0):
                raise ValueError('invalid PolicyIR aggregates')
            key = (state.key(), action)
            if key in policy._cells:
                raise ValueError('duplicate PolicyIR cell')
            policy._cells[key] = _Cell(samples, float(quality_sum), token_samples,
                                       token_sum, latency_samples, float(latency_sum))
        return policy
