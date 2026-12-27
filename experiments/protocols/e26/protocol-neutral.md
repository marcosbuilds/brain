# E26 neutral local preflight

This is a new local packet-generation check. It does not replay, replace, or
validate the archived legacy identity task or its reader responses.

The script prepares three synthetic owners with concise, detailed, or absent
style signals, then captures the Brain handoff for the existing Python
dictionary question. It uses no universal identity facts and makes no reader
model or provider call. The purpose is to check packet construction and owner
separation locally; it does not measure answer quality or model efficacy.

Run from the Brain root with the project Python environment:

```powershell
python -m experiments.e26.prepare_packets
```

The script writes `preflight-neutral-packets.json`. That output is a fresh
preflight artifact, not a rerun of historical responses.
