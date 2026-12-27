# Output contract

## Change report

Use these sections:

### Result

Completed, partially completed, blocked, diagnosed only or audited only.

### Changed

Important files or components and behavior changed. Separate structural refactoring from behavior changes.

### Why

Decision based on repository evidence, contract, risk or source. Mark inferences as inferences.

### Verification

Commands run, outcomes, focused tests, broader tests, static checks, formatter and baseline failures.

### Risks and limits

Remaining uncertainty, untested paths, migrations, external effects, cost changes and follow-up.

### Next safe step

One practical next action, not an unprioritized backlog.

## Audit report

Order findings by severity:

1. `BLOCKER` — correctness, security, data integrity or recovery failure;
2. `RISK` — credible failure requiring mitigation;
3. `QUESTION` — missing contract or evidence;
4. `SUGGESTION` — useful but non-blocking;
5. `NIT` — style or minor clarity.

Each finding must include severity, location, observed behavior, impact, evidence, recommended fix and verification.

Do not report a preference as a defect.

## Architecture decision report

```text
title
status
context
decision
alternatives_considered
evidence
trade_offs
invariants
failure_and_recovery
validation_experiment
rollback_or_supersession_condition
```

## Communication rules

- lead with the result;
- avoid dumping raw logs unless requested;
- use plain language for trade-offs;
- say “not verified” instead of implying success;
- ask permission only at a real authorization boundary;
- do not claim a test passed if it was not run;
- do not claim behavior preservation without relevant evidence.
