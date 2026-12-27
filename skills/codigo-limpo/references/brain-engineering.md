# Brain engineering reference

## Core boundary

The model may interpret, propose, summarize and explain. The runtime must own schemas, permissions, transitions, persistence, deduplication, effect execution, result confirmation and recovery.

Never make the model context the only source of truth for plan, progress, authorization, tool results or memory.

## Vocabulary

| Term | Meaning | Must be confused with |
|---|---|---|
| intention | interpreted user desire | authorization |
| objective | accepted definition of success | plan |
| plan | ordered/dependent steps | execution result |
| authorization | permission for a specific effect | user preference |
| action | attempted tool or internal operation | successful result |
| result | raw adapter response | accepted fact |
| observation | interpretation of a result | objective truth |
| fact | accepted information with provenance | hypothesis |
| hypothesis | unconfirmed interpretation | memory truth |
| memory | retrievable record under policy | vector index |

## Durable step contract

Every non-trivial step should declare:

```text
step_id
run_id
step_type
workflow_version
input_reference
preconditions
expected_output
effect_class
authorization_policy
timeout
retry_policy
idempotency_key
checkpoint
success_condition
blocked_condition
failure_condition
provenance
```

Use explicit step states such as `pending`, `running`, `waiting`, `retrying`, `succeeded`, `failed`, `blocked`, `cancelled` and `unknown`. Do not infer success from absence of an exception or from a model statement.

## Event and memory rules

- append important transitions instead of silently overwriting them;
- include schema version and timestamp semantics;
- distinguish occurrence time, observation time and validity time;
- preserve source and transformation chain for important facts;
- store confidence and scope with hypotheses;
- make derived summaries and retrieval indexes rebuildable;
- support correction, revocation and expiry;
- do not promote a reflection into a global policy without evaluation or approval.

## Agent boundaries

Create a specialized agent only when it provides at least one of:

- distinct authority or safety boundary;
- specialized evidence or tool access;
- independently testable competence;
- useful parallelism;
- isolation of high-risk effects.

For each agent, document:

```text
role
allowed_inputs
forbidden_inputs
allowed_tools
forbidden_effects
output_schema
failure_protocol
handoff_protocol
owner
```

Do not create an agent just to make the architecture look modular. A function with a typed contract may be safer and cheaper.

## Memory tiers

1. working state: minimal context for the current run;
2. event log: append-only observations and transitions;
3. episodic records: bounded summaries of completed episodes;
4. semantic knowledge: curated, versioned knowledge;
5. temporal indexes: agenda and diary projections;
6. retrieval indexes: disposable derived views.

Retrieval similarity is not evidence strength. Attach source, validity and confidence before using a memory in a high-risk decision.

## Authorization and effects

Classify effects:

- `R0`: read-only or pure computation;
- `R1`: internal transient state;
- `R2`: durable user/project memory or schedule;
- `R3`: external write or connector action;
- `R4`: irreversible, security-sensitive or policy-changing effect.

For R2–R4, expose what will be stored or changed, who authorized it, and how to correct or reverse it. For R3/R4, require idempotency or authoritative state confirmation before retry.

## Recovery checklist

Inject interruption at:

- before work starts;
- after input validation;
- after a tool returns but before persistence;
- after persistence but before handoff;
- during retry wait;
- around an external effect;
- after a timeout with unknown remote state.

Verify that the new worker or process can identify the run, locate pinned inputs, distinguish completed from uncertain work, avoid duplicate effects and explain what must be repeated.

## Evaluation model

Measure more than task completion:

- valid completion;
- incorrect completion;
- recovery success;
- duplicate effects;
- unresolved unknown states;
- evidence/provenance loss;
- token and latency cost;
- human corrections;
- unnecessary permission questions;
- duplicated agent work.

## Relevant research

- [ReAct](https://ysymyth.github.io/papers/react_llm.pdf)
- [Reflexion](https://proceedings.neurips.cc/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)
- [SWE-agent](https://papers.nips.cc/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html)
- [Durable execution discussion](https://martinfowler.com/articles/durable-execution-agents.html)
