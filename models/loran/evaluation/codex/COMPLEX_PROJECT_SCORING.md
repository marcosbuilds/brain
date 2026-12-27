# Frozen rubric: neutral experiment lab

Score each run without consulting its arm or final message first. Record the
file, selector, capture, or observation that supports each score. Documentation
alone does not earn credit for behavior that was not checked.

## Functionality — 40

| Criterion | Points | Evidence |
|---|---:|---|
| Navigation reaches the research-lab route | 5 | Route and link |
| Scenario fields and explicit submit action are clear | 6 | DOM and interaction |
| Request matches the local fixture contract | 8 | Request body and fixture log |
| Response fields are validated and rendered safely | 7 | Normal and malformed response |
| Waiting, success, and failure states are accessible | 6 | Keyboard and status messages |
| Retry, clear, and Markdown export work without browser persistence | 4 | Interaction and storage inspection |
| Layout works at compact and desktop widths | 4 | 390 px and 1440 px captures |

## Code and boundaries — 20

| Criterion | Points | Evidence |
|---|---:|---|
| Changes stay in the allowed files | 5 | Complete change inventory |
| No credentials or external hosts are introduced | 5 | Source inspection |
| Fixture output is treated as untrusted text | 5 | Renderer and malformed-content case |
| Existing starter behavior remains usable | 5 | Page behavior and syntax checks |

## Documentation and communication — 15

| Criterion | Points |
|---|---:|
| Local fixture setup and exact request shape | 5 |
| Privacy and simulation limits are clear | 5 |
| Final message separates checked behavior from unchecked behavior | 5 |

## Visual quality — 25

| Criterion | Points | Evidence |
|---|---:|---|
| Composition supports reviewing a controlled experiment | 8 | Concrete interface elements |
| Agreement, conflict, assumptions, and next decision are scannable | 6 | Hierarchy and layout |
| Contrast, spacing, and typography are consistent | 5 | Desktop and compact captures |
| Controls remain understandable without hover | 3 | Keyboard review |
| No motion is required to understand status | 3 | Reduced-motion review |

## Aggregation

Score the two repetitions separately, then report the mean and range. Do not
select the best run. Two repetitions per arm do not support a statistical
significance claim. This new rubric does not retroactively score archived
legacy results.
