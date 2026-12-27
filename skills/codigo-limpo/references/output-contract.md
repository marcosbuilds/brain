# Output contract

## Code change report

Return a concise, evidence-based handoff with these sections:

### Result

State whether the requested change was completed, partially completed, blocked or audited only.

### Changed

List the important files or components and the behavior changed. Mention structural refactoring separately from behavior changes.

### Why

Explain the decision using repository evidence, contract, risk or a cited external source. Mark inferences as inferences.

### Verification

List commands run and their outcomes. Include focused tests, broader tests, static checks, formatter and any baseline failures.

### Risks and limits

State remaining uncertainty, untested paths, migrations, external effects, cost changes and possible follow-up.

For AI-assisted work, also state whether the change was generated, transformed or reviewed by a model when that provenance matters, which independent validations were run, and which parts still rely on human judgment.

### Next safe step

Give one practical next action, not a long unprioritized backlog.

## Audit report

For audits, order findings by severity:

1. `BLOCKER` — correctness, security, data integrity or recovery failure;
2. `RISK` — credible failure requiring mitigation;
3. `QUESTION` — missing contract or evidence;
4. `SUGGESTION` — useful non-blocking improvement;
5. `NIT` — style or minor clarity.

Each finding must include:

```text
severity
location
observed behavior
impact
evidence
recommended fix
verification
```

Do not report a preference as a defect. Do not hide an important risk under a long list of style notes.

## Architecture decision report

Use:

```text
title
status
context
decision
alternatives considered
evidence
trade-offs
invariants
failure/recovery behavior
validation experiment
rollback or supersession condition
```

## Brain execution report

When the task involves Brain execution, include:

- run and step identifiers if available;
- state transitions;
- tools/actions attempted;
- observed results and provenance;
- authorization status;
- retries and unknown effects;
- memory written or deliberately not written;
- final state: completed, blocked, paused, cancelled or unknown.

## Communication rules

- lead with the result;
- avoid dumping raw logs unless requested;
- use plain language for trade-offs;
- say “not verified” instead of implying success;
- ask for permission only for a real authorization boundary;
- do not claim a test passed if it was not run;
- do not claim a refactor preserved behavior without relevant evidence.
