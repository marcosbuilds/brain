# Testing strategy

## Test by risk, not by fashion

The right test is the narrowest test that protects the important risk. Add broader tests where boundaries or failure modes justify them.

## Test selection

| Area | Useful checks |
|---|---|
| pure function | examples, properties and boundary values |
| parser or schema | valid, invalid, missing, extra, malformed and compatibility inputs |
| state machine | transitions, illegal transitions, restart, cancellation and invariants |
| integration | boundary contract, timeout, dependency error and partial response |
| external effect | authorization, idempotency, duplicate request, unknown result and recovery |
| legacy path | characterization plus explicit requirements when known |
| migration | compatibility, rollback, partial failure, data integrity and repeatability |
| security boundary | abuse cases, privilege reduction, injection and secret handling |

## Strong assertions

Prefer assertions about:

- observable result;
- state transition;
- externally visible effect;
- error class and recovery behavior;
- invariant that must hold after failure;
- provenance or authorization when relevant.

Avoid tests that only assert:

- the value is not null;
- a mock was called without checking arguments;
- a snapshot remained identical without semantic reason;
- a generated response contains a chosen word;
- the code did not raise when an error should be classified.

## Independent validation

When a model authored the patch or tests, add one path that was not authored as part of the same generation step. Examples:

- hand-written property test;
- mutation of a branch or comparison;
- differential comparison against the previous implementation;
- fuzzing malformed input;
- adversarial authorization test;
- contract test against a real adapter;
- manual inspection of an external effect.

## Failure injection

For stateful or external work, inject failure:

- before the operation;
- after validation;
- after a dependency returns and before persistence;
- after persistence and before handoff;
- during retry delay;
- after timeout with unknown remote state;
- during recovery from a previous failure.

The expected result must distinguish `succeeded`, `failed`, `blocked`, `cancelled` and `unknown`. Absence of an exception is not proof of success.

## Mutation testing

Target mutation testing at code where a weak assertion could allow a plausible wrong patch. A surviving mutant is a signal that the test suite did not discriminate a meaningful behavior; it is not automatically a reason to add arbitrary tests.

## Test maintenance

A test that preserves accidental behavior should be labeled as characterization until the intended contract is known. Update it deliberately when the contract changes; do not silently rewrite tests just to make a patch green.
