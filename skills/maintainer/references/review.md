# Review protocol

## Before editing

1. Read repository-local instructions.
2. Inspect `git status --short` and preserve unrelated modifications.
3. Identify build, test, lint, format and type-check commands.
4. Inspect callers, schemas, tests, docs and integrations.
5. Establish a focused baseline.
6. Use the repository scanner when it will change the decision.

## Change map

```text
target:
behavior_preserved:
behavior_added:
callers:
state_and_data:
external_effects:
failure_and_recovery:
tests_that_would_catch_a_wrong_patch:
rollback_or_containment:
```

## Review priority

1. security and permissions;
2. data integrity;
3. external effects and idempotency;
4. state, retry and recovery behavior;
5. public contracts and compatibility;
6. correctness and negative paths;
7. observability;
8. maintainability;
9. style.

Do not spend a high-risk review on formatting before checking behavior and effects.

## Finding format

```text
severity: BLOCKER|RISK|QUESTION|SUGGESTION|NIT
location:
observed_behavior:
impact:
evidence:
recommended_fix:
verification:
```

## Refactoring protocol

### Tested code

1. state the behavior contract;
2. strengthen a focused test if needed;
3. make one structural change;
4. run focused checks;
5. inspect the diff;
6. repeat only from a green state.

### Untested or legacy code

1. choose a narrow seam;
2. capture representative outputs and failures;
3. label tests as observed behavior;
4. isolate one dependency or responsibility;
5. make the requested change;
6. compare old and new behavior where equivalence is required;
7. replace characterization assertions with explicit requirements when intent becomes known.

Do not rewrite first unless compatibility, migration and rollback are understood.

## Stop conditions

Pause instead of guessing when:

- target scope is ambiguous;
- the requested behavior conflicts with a documented contract;
- a destructive action lacks authorization;
- remote state is unknown after timeout;
- tests cannot distinguish intent from accident;
- migration lacks a safe rollback path.
