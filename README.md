# Brain

Brain is an experimental Python research package maintained separately from AIvyn. This repository is for studying its current, source-controlled components; it does not claim production readiness or integration with AIvyn.

## Scope

The Python runtime is organized around typed memory, local perception, planning, and a policy-checked handoff to a host model. The repository contains runtime code, small universal manifests, and tests. It does not include model weights, datasets, user records, service credentials, or a production deployment.

The behavior manifest contains local source identifiers. They do not, by themselves, establish independent validation of each rule.

Provider adapters, model experiments, browser laboratory code, and the inactive Rust prototype are not part of this release.

## Development

Use Python 3.10 or newer. On Windows, install the IANA time-zone data dependency before running the suite:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

From Linux or macOS, activate the environment and run:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## License and credit

The source code is available under [Apache-2.0](LICENSE). Product terms and brand assets are separate. Brain is maintained by [@itsmarcos](https://github.com/itsmarcos) and is associated with the public [AIvyn repository](https://github.com/marcosbuilds/AIvyn).
