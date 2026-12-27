# Documentation and knowledge-base checks

## Document families

Identify the family before editing:

- user guide;
- runbook;
- API reference;
- architecture decision;
- research note;
- evidence card;
- schema;
- release note;
- migration plan.

Each family needs different required fields. Prose quality alone is not enough.

## Knowledge-card minimum

For machine-ingestible records, require:

```text
id
type
title_or_claim
context
evidence_or_source
limitation
application
confidence
validity_or_review_condition
status
```

Patterns may additionally require problem, forces, solution, consequences and validation. Experiments may require hypothesis, baseline, treatment, measures, criterion and result.

## Identity

Use stable IDs by family, for example:

- `CLM-001` — claim;
- `PAT-001` — pattern;
- `ANTI-001` — anti-pattern;
- `EXP-001` — experiment;
- `ADR-001` — architecture decision.

Do not silently reuse an ID for a different meaning. Supersede a record explicitly.

## Provenance

A source record should include author or organization, title, publication date when known, URL or local path, access date for web material and evidence class.

Do not present a design inference as an external fact. Use labels such as `FACT`, `PRIMARY`, `SYNTHESIS`, `HEURISTIC`, `INFERENCE` and `UNKNOWN`.

## Markdown links

- use relative links for local files;
- use HTTPS Markdown links for external sources;
- check local targets exist;
- use descriptive labels;
- avoid ambiguous “here” links;
- do not turn a citation into a claim stronger than the source.

## Package integrity

For a delivered archive:

1. build from an explicit source directory;
2. test with `unzip -t` or equivalent;
3. compare archive contents with the intended source set;
4. record file count and checksum when reproducibility matters;
5. do not claim that an omitted or empty directory was included.

## What an auditor cannot prove

A checker can detect missing fields, broken links and duplicate IDs. It cannot prove that a source supports a claim, that a decision is wise or that a summary preserves meaning. Human or model review must inspect those relationships.
