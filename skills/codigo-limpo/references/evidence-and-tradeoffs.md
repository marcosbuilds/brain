# Evidence and trade-offs

## Evidence hierarchy

Use the following order when making a claim:

1. behavior and tests in the current repository;
2. primary empirical study or official project documentation;
3. systematic review or meta-analysis;
4. experienced technical book or maintainer practice;
5. design inference for the current system;
6. personal preference.

Never upgrade a lower class into a higher one. A respected book can provide an excellent heuristic without proving universal causality.

## Claim format

For every important recommendation, record:

```text
claim
what was observed or measured
context
source
correlation, causation, heuristic or decision
limitations
application to this repository
validation or falsification plan
```

## What the research supports

### Complexity is a maintenance risk

Large, complex or highly coupled areas tend to cost more to understand and change, and some studies associate them with failures. No single metric captures human understanding reliably. Use metrics to locate candidates, then inspect behavior, history and change patterns.

### Code smells are triage signals

Smells can correlate with change or fault proneness in some datasets, but systematic reviews report heterogeneous effects and weak evidence that smell removal alone improves maintenance. Do not auto-refactor every warning. Combine smell, churn, criticality, ownership, defect history and the proposed change.

### Code review has several outputs

Review may find defects, improve understanding, transfer knowledge, create alternatives and expose hidden assumptions. Review depth should follow risk. Style should be automated or governed by a local guide so human attention remains available for behavior and design.

### TDD is contextual

Meta-analysis finds a small average quality benefit and little or no average productivity benefit, with variation by experience, task and testing effort. Use test-first when it improves feedback or contract design. Use characterization, property, integration, scenario and recovery tests when those better protect the risk.

### Refactoring needs a safety net

Behavior-preserving refactoring is safer when performed in small steps with tests. A passing test can preserve an accidental behavior, so distinguish “what happens” from “what the contract should be.”

### Simplicity is not minimal line count

Prefer fewer concepts and hidden decisions, not simply fewer lines. A larger cohesive function can be easier to understand than many trivial wrappers. A short abstraction is not automatically deep or useful.

### Duplication is semantic

Remove duplication when the same knowledge has the same reason to change. Preserve duplication when two similar paths evolve for independent reasons and coupling them would make future changes unsafe.

### Comments are design evidence

Reject comments that restate syntax. Keep comments that explain why, constraints, invariants, external behavior, rejected alternatives or a temporary workaround. Add a review condition when a comment can become stale.

### Metrics are proxies

LOC, cyclomatic complexity, cognitive complexity, coverage, churn, token count and latency each measure a slice. Pair each metric with a result metric and a gaming risk. Never use a single score as a quality verdict.

### AI-generated code needs independent validation

Empirical studies of generated code report correctness, compilation/runtime failures and maintainability issues in the same population. Other studies show that generated patches can pass an evaluation suite while differing from the intended fix or failing additional tests. The practical rule is not “never use AI”; it is to treat generation as a high-throughput proposal mechanism whose output requires independent behavioral and security validation.

### Passing tests can still be an overfit

Automated repair research and benchmark audits show that a patch can optimize for the available tests without satisfying the full specification. Use differential, property, mutation, fuzz or adversarial tests when ordinary tests are not discriminating enough. Compare behavior against the stated contract, not only against a test score.

### Mutation testing provides stronger test feedback than coverage alone

Large-scale evidence from Google projects found that exposure to mutants was associated with developers writing more tests, fewer surviving mutants and tests that related to real faults. Mutation testing still has cost and should be targeted at high-risk code; it is a stronger diagnostic than treating line coverage as a quality verdict.

## Common false rules

| Rule | Better question |
|---|---|
| every function must be short | is the flow cohesive and easy to test? |
| all duplication is bad | do the copies represent the same knowledge and change together? |
| comments are bad | does the comment preserve a non-obvious reason? |
| more abstractions are cleaner | what complexity does this abstraction remove? |
| every smell must be fixed | does this warning affect the change or a real risk? |
| high coverage means safe | which important wrong behaviors would the tests catch? |
| one agent per responsibility | does separation reduce total complexity and risk? |
| a model said it succeeded | can the runtime prove the effect and persist its result? |

## Evidence labels for reports

- `FACT`: directly observed in the repository or test output.
- `PRIMARY`: supported by a primary study or official project source.
- `SYNTHESIS`: supported by a review or meta-analysis.
- `HEURISTIC`: experienced practice, not universal proof.
- `INFERENCE`: application to the current design.
- `UNKNOWN`: insufficient evidence; propose an experiment.

## Source set

Use these sources when external research is requested or a decision needs support:

- [Google Engineering Practices](https://google.github.io/eng-practices/)
- [Linux kernel coding style](https://www.kernel.org/doc/html/latest/process/coding-style.html)
- [Effective Go](https://go.dev/doc/effective_go)
- [SQLite testing](https://www.sqlite.org/testing.html)
- [Code smell review](https://www.sciencedirect.com/science/article/pii/S0164121218301444)
- [Large-scale smell study](https://link.springer.com/article/10.1007/s10664-017-9535-z)
- [Microsoft modern code review study](https://www.microsoft.com/en-us/research/publication/expectations-outcomes-and-challenges-of-modern-code-review/)
- [Review across large projects](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/rigby2013convergent.pdf)
- [TDD meta-analysis](https://explore.openaire.eu/search/result?pid=10.1109%2Ftse.2012.28)
- [DORA research](https://dora.dev/research/)
- [ChatGPT-generated code quality study](https://doi.org/10.1145/3643674)
- [Long-term effects of mutation testing](https://research.google/pubs/long-term-effects-of-mutation-testing/)
- [SWE-bench plausible-patch correctness study](https://arxiv.org/abs/2503.15223)
- [Change decomposition and code review experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924728/)

When the user asks for current facts, browse and cite current primary sources. Do not rely on this static list if a source may have changed.
