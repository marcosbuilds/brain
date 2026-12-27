# Brain models

One directory per Brain model. Each model owns its plan, evidence, contracts,
training code and evaluations; runtime code stays in `braincore/` or a runtime
prototype and is not silently treated as model implementation.

| Model | Status | Index |
|---|---|---|
| Loran | Experimental; no release or production approval | [Loran](loran/README.md) |

Keep weights and generated artifacts in `../local/brain/models/<name>/`.
