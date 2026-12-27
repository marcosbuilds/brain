# Brain project rules

## Ownership

- Brain owns its runtime, model research, services, experiments, data fixtures,
  documentation and skills at this repository's root.
- Host product code belongs in its own project. Cross-project use needs an
  explicit neutral contract; Brain does not import a host's identity, persona
  or package names.
- The active Python runtime package is `braincore/`. The experimental Rust
  runtime is under `runtime/rust/`; keep the two distinct in code and claims.

## Model organization

- Put each model in `models/<model-name>/`.
- Keep model identity and navigation in `README.md`, durable research gates in
  `PLAN.md`, observed results in `RESULTS.md`, contracts in `contracts/`,
  training code in `training/`, and practical evaluation in `evaluation/`.
- `models/loran/` is the first model package. Its current checkpoint labels
  (`v1`, `v2`) are not release versions; promotion requires the documented
  quality, cost, replication and integration gates.
- Keep weights, downloaded datasets, run packets, temporary workspaces and
  logs under the project's ignored `local/brain/` tree. Do not add generated
  artifacts beside source.

## Experiments

- Keep reusable runtime behavior in `braincore/`.
- Group research code by role: `experiments/benchmarks/`, `evaluations/`,
  `integrations/`, `protocols/`, `baselines/`, `fixtures/` and `support/`.
- Preserve experiment IDs and historical evidence when moving files. A folder
  name or passing software test is not a quality claim.
- Distinguish planned work, local implementation, measured evidence and
  product integration in documentation.

## Verification and local state

- Brain tests run from this directory with the project environment in `.venv/`;
  Windows requires `tzdata` from `requirements.txt`.
- Keep Rust compiler output under `local/build-artifacts/brain/`.
- Keep generated model and dataset state under `local/brain/`.
- Brain remains a separate project boundary even though the workspace uses one
  Git root. Publish Brain only through its own project repository and reviewed
  Brain-only changes.
