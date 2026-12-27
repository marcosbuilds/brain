# Evidence and trade-offs

## Evidence hierarchy

Use the strongest available evidence without overstating it:

1. behavior and tests in the current repository;
2. primary empirical study or official project documentation;
3. systematic review or meta-analysis;
4. experienced maintainer practice or technical book;
5. design inference for the current system;
6. personal preference.

A respected book can provide an excellent heuristic without proving universal causality. Label the difference.

## Claim record

For every important recommendation, record:

```text
claim:
observation_or_measurement:
context:
source:
evidence_class: FACT|PRIMARY|SYNTHESIS|HEURISTIC|INFERENCE|UNKNOWN
relation: correlation|causation|heuristic|decision
limitations:
application:
validation_or_falsification:
```

## What evidence supports

### Complexity is a maintenance risk

Large or highly coupled areas tend to cost more to understand and change, and some datasets associate complexity with failures. No single metric captures human understanding reliably. Use metrics to locate candidates, then inspect behavior, history, ownership and change patterns.

### Code smells are triage signals

Smells can correlate with change or fault proneness in some datasets, but their removal alone is weak evidence of improved maintenance. Do not auto-refactor every warning.

### Review has several outputs

Review can find defects, improve understanding, transfer knowledge and expose hidden assumptions. Review depth should follow risk. Automate style so human attention remains available for behavior and design.

### TDD is contextual

Test-first can improve feedback and contract design, but it is not a universal productivity guarantee. Use characterization, property, integration, scenario and recovery tests when those better protect the risk.

### Refactoring needs a safety net

Small behavior-preserving transformations plus focused tests reduce ambiguity. A passing test may preserve accidental behavior, so distinguish observed behavior from intended contract.

### Simplicity is not minimal line count

Prefer fewer concepts and hidden decisions, not fewer lines at any cost. A larger cohesive function can be easier to understand than many trivial wrappers.

### Duplication is semantic

Remove duplication when the same knowledge has the same reason to change. Preserve duplication when similar code represents independent policies or is safer to evolve separately.

### Metrics are proxies

LOC, complexity, coverage, churn, latency and token count measure slices of a system. Pair each metric with a result metric and a gaming risk.

### Generated code needs independent validation

Generated code can compile, pass a visible suite and still fail the intended behavior, security assumptions or maintainability boundary. Treat generation as a proposal mechanism, not as evidence.

### Mutation and adversarial testing reveal weak assertions

If tests do not detect plausible mutations, high line coverage can be misleading. Target mutation, property, differential or adversarial testing at high-risk boundaries.

## False rules

| Slogan | Better question |
|---|---|
| every function must be short | is the flow cohesive and testable? |
| all duplication is bad | does the knowledge change together? |
| comments are bad | does the comment preserve a non-obvious reason? |
| more abstraction is cleaner | what complexity does it remove? |
| every smell must be fixed | does it affect a real risk or this change? |
| high coverage means safe | which important wrong behaviors are caught? |
| one agent per responsibility | does separation reduce total complexity? |
| a tool said success | can the runtime prove the effect? |

## Sources

- [Google Engineering Practices](https://google.github.io/eng-practices/)
- [Google code review standard](https://google.github.io/eng-practices/review/reviewer/standard.html)
- [Google review checklist](https://google.github.io/eng-practices/review/reviewer/looking-for.html)
- [DORA continuous delivery capabilities](https://dora.dev/capabilities/continuous-delivery/)
- [DORA trunk-based development](https://dora.dev/capabilities/trunk-based-development/)
- [SQLite testing](https://www.sqlite.org/testing.html)
- [Linux kernel coding style](https://www.kernel.org/doc/html/latest/process/coding-style.html)
- [Effective Go](https://go.dev/doc/effective_go)
- [Martin Fowler — Code Smell](https://martinfowler.com/bliki/CodeSmell.html)
- [Martin Fowler — Refactoring](https://martinfowler.com/books/refactoring.html)
- [Code smell systematic review](https://doi.org/10.1016/j.jss.2018.08.001)
- [Long-term effects of mutation testing](https://research.google/pubs/long-term-effects-of-mutation-testing/)
- [SWE-bench plausible-patch correctness study](https://arxiv.org/abs/2503.15223)

When a source may have changed, browse it before relying on the claim.
