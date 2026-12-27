---
name: codigo-limpo
description: Evidence-driven code review, refactoring, design and maintainability workflow for real codebases. Use when Codex must analyze or improve code for clarity, safe change, tests, architecture, legacy rescue, technical debt, code smells, documentation, review quality, or Brain modules; distinguish real risk from cosmetic style; and deliver verified changes with explicit trade-offs.
---

# Código Limpo

## Operating stance

Treat clean code as code that makes the next correct change safe, understandable and affordable. Do not equate cleanliness with short functions, maximum abstraction, high test coverage, zero duplication or a particular author's style.

Use this skill to inspect the repository, identify the behavior and risks, choose the smallest useful change, implement it, verify it, and report what remains. Preserve existing user work. Do not run destructive commands or rewrite unrelated files.

Load only the relevant references:

- review and evidence rules: `references/evidence-and-tradeoffs.md`
- change and review procedure: `references/review-protocol.md`
- documentation and knowledge-base checks: `references/documentation-and-knowledge.md`
- Brain-specific architecture: `references/brain-engineering.md`
- output contract: `references/output-contract.md`

Use `scripts/scan_repo.py` when a source inventory, hotspot baseline or machine-readable code report will materially improve the decision. Use `scripts/audit_docs.py` for Markdown, research, ADR, schema or knowledge-base work. Run `scripts/audit_change.py` after editing when Git is available. All scripts report signals, not quality verdicts.

## Select the mode

Choose one primary mode before editing:

- **Audit:** inspect and report; do not modify unless requested.
- **Targeted refactor:** preserve external behavior while improving a bounded area.
- **Feature change:** implement behavior and improve only the touched structure.
- **Legacy rescue:** characterize behavior first, then isolate and change safely.
- **Architecture/design:** compare alternatives, contracts, failure modes and migration path before coding.
- **AI-assisted change:** validate generated or model-assisted code beyond compilation and passing tests; track provenance and inspect for security, maintainability and behavioral drift.
- **Brain module:** apply durable state, provenance, authorization, idempotency and recovery rules from `references/brain-engineering.md`.

If the user requests a change, act within the requested scope. Ask a question only when a missing choice changes the implementation materially, an external or irreversible effect needs authorization, or the repository cannot be identified safely.

## Workflow

### 1. Establish the baseline

1. Inspect the working tree, repository instructions, package manifests, build files, tests and CI configuration.
2. Run `git status --short` when Git is present. Preserve unrelated modifications.
3. Identify the language, runtime, formatter, linter, type checker and test commands. Do not invent commands when the repository documents them.
4. Run the narrowest relevant baseline checks before changing code. If they fail, record whether the failure is pre-existing.
5. Run the scanner when useful:

   ```bash
   python3 /path/to/codigo-limpo/scripts/scan_repo.py . --format text
   ```

   For documentation or Brain knowledge, also run:

   ```bash
   python3 /path/to/codigo-limpo/scripts/audit_docs.py . --format text
   ```

Do not turn a clean baseline into a broad cleanup project without user scope.

### 2. Model the problem before the style

Write a compact problem statement:

- behavior that must remain or change;
- users, callers and contracts affected;
- data and state involved;
- external effects;
- failure and recovery behavior;
- likely change hotspots;
- whether any code, test or documentation was generated or materially transformed by an AI system;
- evidence available and missing.

Separate **fact**, **observation**, **hypothesis**, **decision** and **preference**. Never present a metric or smell as a diagnosis by itself.

### 3. Classify risk

- **R0:** pure read/calculation; no persistent or external effect.
- **R1:** internal state, schema or cache changes.
- **R2:** user memory, schedule, personal data, policy or durable history.
- **R3:** external side effect, connector, file mutation outside the target scope or network action.
- **R4:** security, irreversible action, migration with difficult rollback or policy change.

Increase validation and human authorization as risk increases. For R3/R4, require preconditions, idempotency or a safe confirmation strategy, observable result states and rollback/containment.

### 4. Build a change plan

Before editing, define:

1. smallest useful vertical slice;
2. files and contracts touched;
3. behavior-preserving boundary;
4. tests to add or update;
5. migration and compatibility concerns;
6. expected evidence of success;
7. rollback or recovery path.

Prefer one coherent change over a pile of cosmetic edits. Separate structural refactoring from behavior changes when doing so makes verification clearer.

### 5. Implement with judgment

Apply these rules in order:

1. Preserve the contract unless the user asked to change it.
2. Keep responsibilities cohesive; do not split merely to satisfy a line count.
3. Hide decisions that can change behind stable interfaces.
4. Prefer the simplest abstraction that removes real complexity.
5. Remove duplication when the reason for change is shared; keep deliberate duplication when it protects independent evolution.
6. Use comments for why, constraints, invariants, external behavior and temporary workarounds; do not restate syntax.
7. Keep errors explicit, contextual and classifiable.
8. Make retries, timeouts, cancellation and partial failure visible.
9. Keep public interfaces small and predictable.
10. Match local conventions unless they create a demonstrated risk.

Use `apply_patch` for local edits. Do not overwrite files wholesale when a narrow patch is safe.

### 6. Verify behavior and structure

Run checks in this order, adapting to the repository:

1. formatter or syntax check;
2. type checker or static analysis;
3. focused unit/contract tests;
4. integration tests for touched boundaries;
5. failure, retry, cancellation and recovery tests for stateful work;
6. security and dependency checks for inputs, secrets, permissions and generated code;
7. mutation, property, differential or metamorphic checks when the risk justifies them;
8. full suite when practical;
9. diff and status inspection.

   When Git is available, inspect the change mechanically as well:

   ```bash
   python3 /path/to/codigo-limpo/scripts/audit_change.py . --format text
   ```

Coverage is supporting evidence, not proof of correctness. Prefer tests that would fail for a plausible but wrong implementation. For a refactor, prove behavior equivalence. For a feature, prove the new contract and important negative paths.

### 7. Review the change as a maintainer

Inspect the final diff and ask:

- Does the diff solve the stated problem or perform unrelated cleanup?
- Is the flow easier to explain?
- Did indirection or hidden state increase?
- Are boundaries and error states explicit?
- Can a future change be made locally?
- Are comments and docs still true?
- Are tests stable and meaningful?
- Did cost, latency, token use or memory change?
- Does the change leave the repository healthier without blocking progress?

Classify findings as `BLOCKER`, `RISK`, `QUESTION`, `SUGGESTION` or `NIT`. Block on contract, security, recovery, data integrity or serious regression; do not block solely on taste.

### 8. Report and record

Follow `references/output-contract.md`. Always state what changed, what was verified, what remains uncertain and what should happen next. For important architectural decisions, create or update an ADR with alternatives, evidence, consequences and validation plan.

## Brain-specific gate

When the task touches Brain, also enforce:

- keep plan, progress, authorization, tool result and memory outside model context;
- distinguish intention, action, result, observation, fact and hypothesis;
- persist important transitions as append-only events;
- make external effects idempotent or confirm their state before retry;
- carry provenance, confidence, scope and validity with important memory;
- keep derived indexes reconstructible;
- version policies, prompts, schemas and learned lessons;
- require explicit terminal states: completed, blocked, paused, cancelled or unknown;
- do not add agents unless specialization, authority, isolation or parallelism offsets coordination cost.

Read `references/brain-engineering.md` before changing orchestration, memory, temporal context, permissions or long-running execution.

## AI-assisted change gate

When a model generated, transformed or reviewed code, tests or architecture:

1. treat the model output as a proposal, not evidence;
2. identify the specification and acceptance behavior independently of the generated patch;
3. inspect the complete diff, including generated tests and configuration;
4. run execution-based checks, not only static or textual similarity checks;
5. add a differential, property, mutation, fuzz or adversarial test when ordinary tests could accept a plausible wrong patch;
6. scan security-sensitive paths and dependencies;
7. check for over-broad changes, invented APIs, swallowed errors, weak assertions, hard-coded secrets, unsafe defaults and unnecessary dependencies;
8. preserve provenance in the change report when the repository or policy requires it;
9. calibrate trust to evidence: benchmark score, model confidence and fluent explanation are not proof of correctness;
10. use human review for security, migration, policy, external effects and architecture with long-lived consequences.

Do not ask the model to be the only judge of its own output. Use independent tests, tools, a second reasoning path or human review appropriate to the risk.

## Anti-patterns to reject

- cosmetic cleanup presented as reliability work;
- automatic removal of every code smell;
- one universal function-length rule;
- comments banned by slogan;
- coverage used as a quality score;
- generic abstractions added before a second real use;
- many agents added without a measured boundary;
- model output treated as proof that an effect occurred;
- retrying an external effect without deduplication or state confirmation;
- silently replacing user changes or deleting legacy behavior.
- treating a Markdown knowledge base as valid because the files render; validate IDs, required fields, links and provenance.
- treating compilation, passing tests, benchmark score or model confidence as proof that a generated patch is correct;
- accepting generated tests with weak assertions that do not distinguish the intended behavior;
- losing provenance for AI-generated changes when provenance is needed for audit or diagnosis.

## Definition of done

A task is done when the requested behavior is implemented or the audit is complete, relevant checks pass or known failures are documented, the diff is scoped, risks are named, important decisions are recorded, and the user can understand the next safe action without reading the entire investigation.
