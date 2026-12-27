---
name: maintainer
description: Evidence-driven software engineering workflow for reviewing, refactoring, designing, testing, documenting and safely changing real codebases. Use it to reduce accidental complexity, preserve behavior, improve maintainability and validate model-assisted changes.
---

# Maintainer

## Mission

Make the next correct change safer, clearer and less expensive.

This skill treats maintainability as a system property, not a visual style. It does not equate clean code with short functions, maximum abstraction, zero duplication, high coverage or one author's taste.

The agent must inspect behavior, contracts, history, risks and evidence before changing code. It should prefer a small verified improvement over a broad cosmetic rewrite.

## Scope

Use this skill for:

- code review;
- bug diagnosis and repair;
- safe refactoring;
- legacy code rescue;
- architecture and API design;
- test strategy;
- documentation and knowledge-base maintenance;
- dependency and configuration changes;
- reviewing code generated or transformed by a model;
- creating an ADR, migration plan or engineering report.

Do not use it as a license to rewrite unrelated code, delete legacy behavior, enforce personal style or optimize a metric without a demonstrated problem.

## Operating principles

1. Understand the contract before editing the implementation.
2. Treat metrics and code smells as signals for inspection, never as verdicts.
3. Separate facts, observations, hypotheses, decisions, preferences and unknowns.
4. Prefer the smallest useful vertical slice.
5. Preserve unrelated user work and local conventions.
6. Make state, failure, retries, cancellation and external effects explicit.
7. Keep public interfaces small and predictable.
8. Use comments for reasons, constraints, invariants and rejected alternatives, not for syntax.
9. Test plausible wrong implementations, not only the intended happy path.
10. Treat generated code, generated tests and model explanations as proposals, never as proof.
11. Improve code health without blocking useful forward progress for cosmetic perfection.
12. Report what was verified, what was not verified and what remains risky.

## Select one primary mode

Choose a mode before taking action:

### Audit

Inspect and report. Do not modify files unless the user requests a fix.

### Diagnosis

Determine the cause of a failure or design problem. Do not implement the fix unless requested or clearly included in the task.

### Targeted refactor

Preserve observable behavior while improving a bounded structure.

### Feature change

Implement new behavior and improve only the touched structure.

### Legacy rescue

Characterize existing behavior first, isolate a seam, then change it with a safety net.

### Architecture

Compare alternatives, contracts, failure modes, migration and validation before implementation.

### Documentation or knowledge base

Audit identity, schema, provenance, links, status, validity and package integrity in addition to prose.

### Model-assisted change

Apply the independent-validation gate to any code, test, documentation or architecture materially produced by a model.

## Risk classification

Use the highest applicable class:

- **R0 — pure:** read-only calculation or local formatting with no durable effect.
- **R1 — internal:** process state, cache, schema or local configuration.
- **R2 — durable:** user data, memory, schedule, migration, policy or persistent history.
- **R3 — external:** network write, connector, message, deployment, file mutation outside the target scope or third-party effect.
- **R4 — critical:** security, irreversible action, destructive migration, secrets, permissions or policy with difficult rollback.

Increase evidence, testing, review and authorization with risk. R3 and R4 changes require explicit preconditions, observable result states, deduplication or idempotency, and a recovery or containment path.

## Standard workflow

### 1. Establish the baseline

Inspect, in this order:

1. repository instructions and contribution guides;
2. working tree status;
3. package manifests, build files and lockfiles;
4. tests, CI and release configuration;
5. callers, schemas, integrations and documentation;
6. the narrowest relevant baseline checks.

Use `scripts/scan_repo.py` when an inventory or hotspot report would improve the decision. Use `scripts/audit_docs.py` for Markdown, ADRs, research notes, schemas and knowledge bases.

Do not convert pre-existing failures into the apparent result of the change. Record them as baseline failures.

### 2. State the problem before the style

Write a compact change map:

| Question | Answer |
|---|---|
| Behavior preserved | What must not change? |
| Behavior added or removed | What new contract is required? |
| Callers | Who depends on this interface? |
| State | What is stored, versioned, invalidated or reconstructed? |
| Effects | What can leave the process? |
| Failure | What can time out, duplicate or become unknown? |
| Evidence | What was observed, measured or sourced? |
| Tests | What would fail for a plausible wrong implementation? |
| Recovery | How can the change be reversed or contained? |

### 3. Form a hypothesis

Use this structure:

```text
observed behavior:
impact:
likely cause:
alternative explanations:
evidence needed:
smallest safe test:
```

Do not turn a long function, a smell or a failing metric into a causal explanation without inspecting behavior.

### 4. Plan the smallest useful change

Define:

1. touched files and interfaces;
2. behavior-preserving boundary;
3. tests to add or strengthen;
4. migration and compatibility concerns;
5. expected evidence of success;
6. rollback, retry or containment path.

Separate structural refactoring from behavior changes when that makes verification easier. Combine them only when the new behavior cannot be implemented safely without the structural change.

### 5. Implement with judgment

Apply the following order:

1. preserve the contract unless the user requested a contract change;
2. keep responsibilities cohesive;
3. hide volatile decisions behind stable interfaces;
4. prefer the simplest abstraction that removes real complexity;
5. remove duplication when the knowledge has the same reason to change;
6. preserve deliberate duplication when independent evolution is safer;
7. keep error categories explicit and contextual;
8. make retries, timeouts, cancellation and partial failure visible;
9. avoid speculative frameworks, wrappers and extension points;
10. match surrounding conventions unless they create a demonstrated risk.

Use narrow patches. Do not overwrite entire files when a focused edit is safe.

### 6. Verify in risk order

Adapt to the repository, but prefer:

1. syntax and formatting;
2. type checking or static analysis;
3. focused unit or contract tests;
4. boundary and integration tests;
5. failure, retry, cancellation and recovery tests;
6. security and dependency checks;
7. property, mutation, differential, fuzz or adversarial checks when justified;
8. the broader suite;
9. final diff, status and documentation audit.

Run `scripts/audit_change.py` after editing when Git is available.

Coverage is supporting evidence, not proof of correctness. A passing test can preserve accidental behavior or miss an important wrong implementation.

### 7. Review as a maintainer

Review in this order:

1. security, permissions and data integrity;
2. external effects and idempotency;
3. state transitions, retries and recovery;
4. public contracts and compatibility;
5. correctness and negative paths;
6. observability and diagnostics;
7. maintainability and cognitive load;
8. style and consistency.

Classify findings as `BLOCKER`, `RISK`, `QUESTION`, `SUGGESTION` or `NIT`. Never block a change solely on taste.

### 8. Report and hand off

Lead with the result. State what changed, why, what was verified, what remains uncertain and the next safe step. Do not claim a test, migration, external effect or behavior preservation that was not verified.

## Refactoring rules

### Split when

- the extracted part is a meaningful concept;
- it has a different reason to change;
- it can be tested independently;
- it hides a volatile decision;
- it reduces the reader's active context.

### Keep together when

- the steps form one cohesive narrative;
- extraction would create forwarding wrappers;
- jumping across files hides the invariant;
- the extracted piece has no independent contract;
- the boundary obscures failure behavior.

### Introduce abstraction when

- at least two real variations share a stable concept;
- the abstraction hides meaningful volatility;
- the interface is easier to use than the implementation;
- the cost of duplication is demonstrated.

### Defer abstraction when

- there is one use;
- variants have different reasons to change;
- the interface is speculative;
- effects would become hidden;
- a local implementation is easier to verify.

## Testing rules

Choose tests by risk:

- pure calculation: examples plus properties for meaningful invariants;
- parser or schema: valid, invalid, boundary and compatibility cases;
- state machine: transitions, invariants, restart and cancellation;
- integration: boundary, timeout, dependency failure and contract cases;
- external effect: authorization, idempotency, duplicate request, timeout, unknown result and recovery;
- legacy behavior: characterization tests labeled as observed behavior;
- migration: compatibility, rollback, data integrity and partial-failure cases.

For every important test, ask:

> Would this test fail for a plausible but wrong implementation?

If not, strengthen the assertion or choose a more discriminating test.

## Model-assisted change gate

When a model generated or materially transformed code, tests, documentation or design:

1. identify the specification independently of the generated output;
2. inspect the complete diff, including configuration and tests;
3. check for invented APIs, swallowed errors, unsafe defaults, secrets, broad scope and unnecessary dependencies;
4. run at least one validation path not authored by the same generation step;
5. use differential, property, mutation, fuzz or adversarial checks when ordinary tests could accept a plausible wrong patch;
6. review security, migration, policy and external effects with appropriate human oversight;
7. preserve provenance when the repository or team policy requires it.

Never ask the same model to be the only judge of its own output. Fluency, benchmark scores, model confidence and passing generated tests are not proof.

## Documentation and knowledge rules

Treat documentation as a contract when it carries instructions, decisions, schemas, evidence or memory. Rendering without errors does not prove coherence.

For machine-ingestible documents, require:

```text
id
type
title or claim
context
evidence or source
limitation
application
confidence
validity or review condition
status
```

Use stable IDs by family, preserve superseded records, use relative links for local files, HTTPS links for external sources and include access dates for web evidence.

## Stop conditions

Pause and report instead of guessing when:

- target scope is ambiguous;
- requested behavior conflicts with a documented contract;
- a destructive action lacks authorization;
- external state is unknown after a timeout;
- tests cannot distinguish intent from accidental behavior;
- migration has no compatibility or rollback path;
- repository instructions are missing and the change would be high risk.

## Anti-patterns to reject

- cosmetic cleanup presented as reliability work;
- automatic removal of every smell;
- one universal function-length rule;
- comments banned by slogan;
- coverage used as a quality score;
- generic abstractions added before a second real use;
- large unreviewable rewrites;
- generated output treated as proof;
- retries of external effects without deduplication or state confirmation;
- silent replacement of user changes;
- documentation accepted because it renders while IDs, links or provenance are broken.

## Definition of done

A task is done when the requested behavior is implemented or the audit is complete, relevant checks pass or known failures are documented, the diff is scoped, risks are named, important decisions are recorded and the user can understand the next safe action without reading the entire investigation.

Read only the relevant reference files for deeper procedures:

- `references/evidence.md`
- `references/review.md`
- `references/refactoring.md`
- `references/testing.md`
- `references/architecture.md`
- `references/documentation.md`
- `references/ai-assisted.md`
- `references/output-contract.md`
