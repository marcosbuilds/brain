---
name: effort-calibration
description: Calibrate effort levels, specialist stages and skill value from observed calls, token usage and task outcomes. Use for Brain/Loran reasoning budgets, multi-agent orchestration, skill ablations and model-versus-runtime claims.
---

# Effort Calibration

Use this skill to design or review an effort policy. A larger ceiling or more model calls are not evidence of better reasoning.

## Procedure

1. **Establish the boundary.** Identify model artifact/weights, Brain runtime, language backend, request path, calls, budgets and host evidence. Cite owning sources. Without Loran weights, call the artifact a runtime or experiment; don't call the backend Loran.
2. **Calculate budget.** Show arithmetic and units. Separate per-call caps, aggregate output ceiling, provider-reported input/output/total tokens, calls, latency and cost. Sum caps explicitly. Verify current behavior in source or run logs; a model proposal is not configuration evidence.
3. **Bound roles.** Give each stage one decision, bounded input, structured output, cap and observable check. Repeated calls to one backend are role-separated, not independent experts. Parallelize only independent work.
4. **Validate stages.** Parse each schema before use. Malformed or truncated output fails and blocks synthesis. Synthesis checks claims against original evidence, carries critic blockers and marks contradictions unknown. A model report cannot prove code or host effects.
5. **Stop on evidence.** Stop when acceptance criteria, evidence and safety checks pass. Spend a reserve only for a measured contradiction, missing evidence, failed check or material unknown, with a hard cap. Otherwise return blocked or uncertain.
6. **Ablate skills.** Keep the effort level, task, backend model, role instructions, context, settings, role count and budgets fixed; toggle only the injected skill text. Replay the exact same serialized upstream reports into both arms, and verify their hashes before the skill stage. If upstream output, wording or settings differ, mark the pair confounded; a matching prompt hash alone is not enough. An effort-level sweep is separate and cannot establish skill value. Hash the fixture, skill, prompt and shared context. Define checks/rubric first; use a blinded grader for subjective outcomes. Record errors, tokens, finish reason, calls and latency. More tokens or detail do not prove gain. One task is diagnostic only.
7. **Report limits.** Separate observation, inference and proposal. Label stage tables as current or proposed; never present a proposal as observed behavior. Missing finish reasons or discrepant usage remain unresolved. Don't claim code changes, host effects, trained weights, skill gains or model independence without evidence.
8. **Keep stages bounded.** An internal specialist reports only the few findings that affect its assigned decision. Keep evidence traceable and strings short; do not reproduce the full final report. The synthesizer owns the integrated answer.

## Budget rule

If requested, set aggregate `max_output_budget >= 4 * medium_output_budget`. This is a ceiling; actual use may be lower. Count repeated input toward total usage and cost. Any adaptive reserve needs a named trigger and hard cap.

## Output

For a final report, return facts, arithmetic, current/proposed stage table, stop rule, paired evaluation, measured results and unresolved claims. For an intermediate stage, return only the fields required by its schema and the evidence relevant to that stage. Do not expose private reasoning.
