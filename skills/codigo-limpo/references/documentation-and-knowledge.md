# Documentation and knowledge-base checks

## Purpose

Documentation is part of the system when it carries contracts, decisions, evidence, schemas, memory or operating instructions. Rendering without errors does not prove that a knowledge base is coherent or ingestible.

## Audit order

1. identify the document family: guide, ADR, evidence card, schema, runbook, research note or user-facing text;
2. identify the required fields and ID format for that family;
3. check duplicate or unstable IDs;
4. check headings and required sections;
5. check internal links and referenced files;
6. check source links and provenance;
7. check stale dates, status and ownership where applicable;
8. compare generated packages with the source tree if an archive is delivered.

## Knowledge-card minimum

Every machine-ingestible card should carry, in front matter or clearly labeled sections:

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

Patterns may additionally include problem, forces, solution, consequences and validation. Experiments may additionally include hypothesis, baseline, treatment, measures, criterion and result.

## Stable identity

Use globally unique IDs by family, for example:

- `CLM-001` — claim;
- `PAT-001` — pattern;
- `ANTI-001` — anti-pattern;
- `EXP-001` — experiment;
- `ADR-001` — architecture decision.

Do not reuse a number for a different meaning. If a card is superseded, keep the ID and record the successor; do not silently relabel the old card.

## Provenance

Link a claim to canonical source IDs, not only to a human-readable title. A source record should include author or organization, title, publication date when known, URL or local path, access date for web material, and evidence class.

Use `FACT`, `PRIMARY`, `SYNTHESIS`, `HEURISTIC`, `INFERENCE` and `UNKNOWN` labels to avoid presenting a design inference as an external fact.

## Markdown link rules

- use relative Markdown links for files in the same workspace;
- use HTTPS Markdown links for external sources;
- check that linked local targets exist;
- avoid bare URLs in prose when a descriptive link is possible;
- do not hide a source behind an ambiguous label such as “here”.

## Package integrity

When delivering a ZIP or generated documentation package:

1. build from an explicit file list;
2. test the archive with `unzip -t` or the platform equivalent;
3. compare archive contents with the intended source set;
4. record the package name, date, file count and checksum if reproducibility matters;
5. do not claim that the package includes a folder that is empty or omitted.

## What the checker cannot prove

The documentation auditor cannot prove that a citation supports a claim, that a decision is wise, or that a summary preserves meaning. Human or model review must still inspect the relationship between claim, evidence, limitation and application.
