# Host integration boundary

Brain owns its runtime, model work and research. A host owns end-user identity,
permissions, device approval, external data access, user experience and the
decision to execute any proposed action.

## Contract rules

- Exchange only a versioned, explicit, dependency-light contract.
- Represent end users with an opaque identifier supplied after host
  authentication. Do not send names, email addresses, credentials or raw host
  storage records.
- Treat Brain output as a proposal. The host validates scope, permission,
  freshness and evidence before creating an effect.
- Keep host identity, persona, package names, URLs and provider credentials out
  of Brain source and model artifacts.
- Keep Brain deploy and release decisions independent from the host project.

## Current status

No host product is integrated with Brain. `services/api/` is an experimental
adapter and does not establish production readiness. Loran remains behind its
research gates; its checkpoints and orchestration studies do not demonstrate a
release-quality advantage.

Any future integration must begin with a reviewed contract version and its
ownership documented in both projects. Until then, the projects communicate
only through separately reviewed proposals and documentation.
