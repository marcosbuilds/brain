# Model-assisted engineering

## Position

Model assistance can increase throughput, but it changes the verification burden. The model is a high-throughput proposal generator, not the owner of the contract or the only reviewer.

## Required gate

### Specification

State the required behavior independently of generated code.

### Scope

Inspect the complete diff, including tests, configuration, dependencies, generated files and scripts.

### Semantics

Check invariants, error behavior, compatibility, cancellation and resource ownership.

### Tests

Check whether tests fail for a plausible wrong implementation. Treat weak assertions and self-authored snapshots as evidence gaps.

### Security

Review inputs, authorization, secrets, dependency additions, injection paths, unsafe defaults and data exposure.

### Maintainability

Look for wrappers, duplication, speculative abstractions, hidden state, broad edits and invented APIs.

### Independence

Run at least one validation path not authored by the same model response. Prefer a property, differential, mutation, fuzz, adversarial or contract test.

### Provenance

Record model assistance when policy, auditability or future diagnosis requires it.

## Common model failure modes

- compiles but violates the requested semantics;
- implements the common path and ignores negative paths;
- invents a library API;
- catches and discards errors;
- retries an external action without deduplication;
- changes a public contract unintentionally;
- adds an unnecessary dependency;
- writes tests that assert only non-null or no-throw;
- overfits a visible benchmark or test suite;
- copies a pattern without checking local ownership and lifecycle.

## Acceptance rule

Do not accept “the model said it worked”, “the tests are green” or “the patch looks clean” as standalone evidence. Tie acceptance to the contract and an observable verification result.
