# Review and change protocol

## Before editing

1. Read repository-local instructions and identify the target scope.
2. Inspect `git status --short` and preserve unrelated work.
3. Identify build, test, lint, format and type-check commands from project files.
4. Inspect callers, tests, schemas, docs and integrations before judging a target file.
5. Establish a focused baseline and record failures.
6. Use `scan_repo.py` when a structural inventory will help.

## Build a change map

Write a small table before implementation:

| Item | Answer |
|---|---|
| behavior preserved | what must not change? |
| behavior added | what new contract is required? |
| callers | who depends on this interface? |
| state | what is stored, versioned or invalidated? |
| effects | what can leave the process? |
| failure | what can time out, duplicate or become unknown? |
| tests | what would fail for a plausible wrong implementation? |
| rollback | how can the change be reversed or contained? |

## Review priority

Review in this order:

1. security, permissions and data integrity;
2. external effects and idempotency;
3. state transitions, retries and recovery;
4. public contracts and compatibility;
5. correctness and negative paths;
6. observability and diagnostics;
7. maintainability and cognitive load;
8. style and consistency.

Do not spend a high-risk review on formatting before checking effects and contracts.

## Refactoring protocol

### Safe refactor

Use when behavior is known and tests are adequate:

1. state the behavior contract;
2. add or strengthen a focused test;
3. make one structural change;
4. run focused checks;
5. inspect the diff;
6. repeat only if the previous step is green.

### Legacy or untested code

Use characterization tests before changing behavior:

1. choose a seam or narrow entry point;
2. capture representative inputs, outputs and failure behavior;
3. label the test as observed behavior, not necessarily intended behavior;
4. isolate one dependency or responsibility;
5. introduce the requested change;
6. compare old and new behavior where the contract requires equivalence;
7. replace characterization assertions with explicit requirements when intent becomes known.

Do not begin with a rewrite unless migration, compatibility, data and rollback are understood.

## Decision rules

### Split a function or module when

- it represents a meaningful concept;
- it has a different reason to change;
- it can be tested or reused independently;
- it hides a volatile decision;
- it reduces the reader's active context.

### Keep a function or module together when

- the steps form one cohesive narrative;
- extraction would create trivial forwarding layers;
- the caller must jump across files to understand the invariant;
- the extracted piece has no independent contract;
- the boundary hides important failure behavior.

### Introduce an abstraction when

- at least two real variations share a stable concept;
- the abstraction hides meaningful volatility;
- the interface is easier to use than the implementation;
- the cost of future duplication is demonstrated.

### Defer an abstraction when

- there is only one use;
- the variants differ in reason to change;
- the interface is speculative;
- the abstraction would hide important effects;
- a simple local implementation is easier to verify.

## Test selection

Choose the narrowest test that protects the risk, then add broader tests when boundaries justify them:

- pure calculation: example and property tests;
- parser/schema: contract and invalid-input tests;
- state machine: transition and invariant tests;
- integration: boundary and failure tests;
- external effect: authorization, idempotency, timeout, unknown-result and recovery tests;
- legacy behavior: characterization tests;
- migration: compatibility, rollback and data-integrity tests.

For AI-assisted changes, add at least one independent check that the generator did not author as its own defense. Prefer a property, mutation, differential, fuzz, adversarial-security or contract test. Inspect generated tests for assertions that merely check non-null values, snapshots with no semantic coverage, tautologies, or execution paths that never exercise the changed behavior.

## AI-assisted patch review

Use this gate whenever a model generated or materially edited the patch:

| Check | Question |
|---|---|
| specification | what behavior is required independently of the patch? |
| scope | did the model touch unrelated files or broaden behavior? |
| semantics | does it preserve invariants and error behavior? |
| tests | would the tests fail for a plausible wrong implementation? |
| security | are input, auth, secret, dependency and unsafe-default paths checked? |
| maintainability | did it add wrappers, duplication, hidden state or speculative abstractions? |
| provenance | can the change be identified as assisted if policy requires it? |
| independence | was at least one validation path not authored by the same reasoning step? |

Do not accept a green test suite as sufficient when the tests are incomplete, generated with the patch, known to be weak, or unable to distinguish multiple plausible behaviors.

## Review labels

- `BLOCKER`: cannot safely merge or complete.
- `RISK`: needs mitigation or explicit acceptance.
- `QUESTION`: missing context or evidence.
- `SUGGESTION`: useful improvement, not required now.
- `NIT`: style or minor clarity; never block alone.

## Stop conditions

Pause implementation and report instead of guessing when:

- the target scope is ambiguous;
- the requested behavior conflicts with a documented contract;
- a destructive action is required but not authorized;
- an external effect's actual state is unknown;
- tests cannot distinguish intended behavior from an accident;
- a migration has no safe compatibility or rollback path.
