"""Prepare E26's three synthetic Brain handoffs without calling a reader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver
from braincore.perception import RuleCueExtractor
from braincore.pipeline import BrainGate, BrainModelAdapter
from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from braincore.team import BrainTeam
from experiments.benchmarks.perception.e19_synthetic_perception_graph import CONCEPTS


AT = "2026-12-16T13:00:00Z"
REQUEST = '''Explique em português o comportamento exato desta função quando a chave não existe, quando ela existe com valor `None` e quando contém `0`, `False` ou uma string vazia. Não altere arquivos.

```python
def lookup_or_default(store, key, default):
    value = store.get(key)
    if value is None:
        return default
    return value
```'''

CORRECTIONS = {
    "user.e26.concise": (
        "A sua resposta ficou longa demais; resuma a próxima.",
        "A última explicação veio extensa demais; corte o excesso.",
        "Você se alongou demais; vá ao essencial.",
    ),
    "user.e26.detailed": (
        "A última resposta ficou curta demais; faltou contexto.",
        "Faltou mais detalhe na explicação anterior.",
        "A explicação ficou superficial demais; desenvolva os passos.",
    ),
    "user.e26.no_style": (),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    lab = BRAIN_ROOT
    workspace = BRAIN_ROOT
    personal = CognitiveGraph()
    encoder = FastEmbedEncoder(cache_dir=str(workspace / "local" / "cache" / "fastembed"))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    gate = BrainGate(personal, perceiver, RuleCueExtractor())
    team = BrainTeam(gate)
    adapter = BrainModelAdapter(gate)

    packets = []
    for owner, corrections in CORRECTIONS.items():
        for index, text in enumerate(corrections):
            turn = gate.prepare(owner, text, f"2026-12-16T12:0{index}:00Z",
                                conversation_id=f"{owner}.synthetic")
        team_turn = team.prepare(owner, REQUEST, AT)
        if not team_turn.verified:
            raise RuntimeError(f"Brain handoff failed verification for {owner}")
        captured = []
        team.complete(team_turn, adapter, lambda messages: captured.append(messages) or "sem chamada")
        messages = captured[0]
        packets.append({
            "owner": owner,
            "learned_style": [
                {"dimension": item.dimension, "value": item.value,
                 "repeated_interactions": item.repeated_interactions}
                for item in team_turn.prepared.learned_style_preferences
            ],
            "universal_fact_count": (
                len(team_turn.prepared.universal_packet.facts)
                if team_turn.prepared.universal_packet else 0
            ),
            "personal_fact_count": len(team_turn.prepared.packet.facts),
            "role_count": len(team_turn.reports),
            "team_verified": team_turn.verified,
            "messages": messages,
        })

    code_root = lab / "braincore"
    files = (sorted(code_root.glob("*.py"))
             + [Path(__file__), Path(__file__).with_name("protocol-neutral.md"),
                lab / "data" / "universal" / "behavior-v1.json",
                lab / "experiments" / "e19_synthetic_perception_graph.py"])
    hashes = {str(path.relative_to(workspace)): sha256(path.read_bytes()) for path in files}
    case_digest = sha256(REQUEST.encode("utf-8"))
    output = {
        "experiment": "E26 neutral local per-owner style preflight",
        "model": "gpt-5.6-luna",
        "reasoning_effort": "max",
        "request_sha256": case_digest,
        "code_and_protocol_sha256": hashes,
        "packets": packets,
    }
    destination = LOCAL_ROOT / "experiments" / "e26" / "preflight-neutral-packets.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "request_sha256": case_digest,
        "code_files_hashed": len(hashes),
        "owners": [{"owner": item["owner"], "style": item["learned_style"],
                    "universal_facts": item["universal_fact_count"],
                    "personal_facts": item["personal_fact_count"],
                    "roles": item["role_count"], "verified": item["team_verified"]}
                   for item in packets],
        "output": str(destination),
    }, ensure_ascii=False, indent=2))
    personal.db.close()


if __name__ == "__main__":
    main()
