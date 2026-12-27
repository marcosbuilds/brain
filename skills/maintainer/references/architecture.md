# Architecture and boundary design

## Start with a contract

Before choosing a pattern, define inputs and outputs, invariants, ownership, failure states, side effects, compatibility expectations, observability and rollback or migration.

## Boundary quality

A useful boundary:

- has one clear reason to change;
- exposes a small contract;
- makes invalid states difficult or explicit;
- owns a coherent failure policy;
- can be tested without importing the whole system;
- does not hide external effects.

## Interface before implementation

Prefer interfaces that describe capability and error semantics, not internal steps. Do not create an interface solely to make a class mockable if it hides the real dependency boundary.

## State ownership

Every durable state must have one owner, a schema version, validation rules, a write policy, an invalidation or expiry policy, a recovery path and an observable result.

Derived indexes and caches should be reconstructible from authoritative state.

## Distributed and external operations

For an operation that can leave the process:

```text
validate -> authorize -> prepare -> execute -> confirm -> persist result
```

Retries require a deduplication key or authoritative state check. A timeout means the result may be unknown; it does not mean the effect did not happen.

## Modularity test

Do not split a system just to create more files or agents. A new boundary is justified by at least one of:

- distinct authority or security boundary;
- independent evidence or tool access;
- separately testable competence;
- useful parallelism;
- isolation of a high-risk effect;
- independent deployment or ownership.

Otherwise, a typed function or module may be safer and cheaper.

## Migration

For a structural change, document the old contract, new contract, compatibility bridge, data transformation, dual-read or dual-write period, cutover condition, rollback condition and cleanup point.

## Architecture decision record

Every long-lived choice should retain alternatives, evidence, trade-offs and a condition for supersession. An architecture that cannot explain how it can change is already coupled to its current assumptions.
