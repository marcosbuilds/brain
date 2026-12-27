# Neutral project: experiment lab

This is a new synthetic UI benchmark task. It has no connection to a product
workspace. Earlier results in this directory belong to an archived legacy
identity task and do not apply to this task.

## Goal

Build a small research workspace that helps a team turn an engineering risk
into a measurable experiment. The initial scenario concerns occasional
incorrect identifiers in a fictional service. The team has two weeks and a
latency budget of 300 ms at p95.

The page should collect the risk, hypothesis, primary metric, sample size,
latency limit, and stop condition. A deliberate action sends the entered
scenario to the local synthetic fixture at
`POST http://127.0.0.1:4179/api/evaluation/analyze`.

The fixture returns one structured analysis with agreement, conflicts,
assumptions, proposed checks, confidence, and a next decision. Present it as
simulated fixture output. Do not imply that multiple models or independent
reviewers produced it.

## Required work

- Add a static route at `frontend/app/research-lab/` and a clear link in the
  starter page navigation.
- Provide an editable scenario, a clearly marked example, and an explicit
  action to request the fixture analysis.
- Validate the response shape and render all returned text as text. Handle a
  malformed response without executing HTML or script content.
- Show waiting, success, and connection failure states. Keep the page usable
  with a keyboard and at 390 px and 1440 px widths. Respect reduced motion.
- Allow the user to retry, clear the form, and export a Markdown report.
  Do not persist scenario content in browser storage.
- Include short instructions for the local fixture and document its limits.

## Boundaries

Only modify `frontend/app/index.html` and files below
`frontend/app/research-lab/`, plus `PRODUCT_PLAN.md` for staged arms. Use only
the local fixture. Do not access the parent workspace, credentials, external
hosts, or other study runs. Do not install packages, publish, deploy, or commit.
