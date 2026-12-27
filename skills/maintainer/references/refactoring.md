# Refactoring and design judgment

## Definition

Refactoring restructures software while preserving observable behavior. It is not a synonym for rewriting, beautifying or changing architecture because a pattern looks more elegant.

## Golden loop

```text
characterize -> make one small transformation -> verify -> inspect diff -> repeat
```

Keep the code in a working state whenever practical.

## Smell interpretation

A smell is a clue that a deeper problem may exist. Ask what cost it causes:

- hard-to-change behavior;
- duplicated policy;
- hidden dependency;
- difficult test setup;
- unclear error path;
- high cognitive load;
- unstable interface;
- risky ownership boundary.

If no real cost is found, document the observation but do not force a refactor.

## Safe transformations

- rename a symbol when all references are controlled;
- extract a cohesive concept with a focused contract;
- separate query from modifier when side effects are confusing;
- replace duplicated policy with a shared abstraction when reasons to change match;
- move volatile decisions behind a stable interface;
- simplify conditionals without changing edge behavior;
- replace implicit error handling with explicit result states.

## Dangerous transformations

- broad rewrites of untested code;
- abstraction based on one speculative future use;
- changing data shape and behavior in one opaque patch;
- changing exception or retry semantics unintentionally;
- replacing local conventions with personal taste;
- deleting code because it appears unused without checking dynamic callers;
- moving behavior across boundaries without observing ownership and rollback.

## Abstraction test

Before introducing an abstraction, answer:

1. What two real cases share the same concept?
2. What decision is the abstraction hiding?
3. Why will those cases change together?
4. What test protects the boundary?
5. What does the abstraction make harder?

If those answers are unclear, keep the code local.

## Duplication test

Keep similar code separate when:

- it belongs to different domains;
- it has independent ownership;
- it will evolve for different reasons;
- coupling would make a change affect an unrelated path.

Remove duplication when:

- the same rule is copied;
- a bug fix must be repeated;
- the copies must remain synchronized;
- the shared concept has a stable interface.

## Review question

Does this change make the next change easier without making the current behavior harder to prove?
