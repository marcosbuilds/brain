"""Freeze E27 open-response Brain packets; no reader-model call is made here."""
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


AT = "2026-12-16T15:00:00Z"
REQUEST = '''Estou mantendo um dicionário Python em que `0`, `False`, `""` e até `None`
podem ser valores legítimos. Explique como evitar substituir esses valores por
um padrão só porque são falsy. Inclua um helper pequeno e uma armadilha comum.
Não altere arquivos.'''

CORRECTIONS = {
    "user.e27.concise": (
        "A resposta ficou longa demais; resuma a próxima.",
        "Você se alongou demais; vá ao essencial.",
        "A última explicação veio extensa demais; corte o excesso.",
    ),
    "user.e27.detailed": (
        "Faltou mais detalhe na explicação anterior.",
        "A resposta ficou curta demais; faltou contexto.",
        "A explicação ficou superficial demais; desenvolva os passos.",
    ),
    "user.e27.no_style": (),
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
        training_steps = []
        for index, text in enumerate(corrections):
            training_turn = gate.prepare(
                owner, text, f"2026-12-16T14:0{index}:00Z",
                conversation_id=f"{owner}.synthetic",
            )
            training_steps.append({
                "signal_values": [signal.value_id for signal in
                                  gate.rules.perceive(text).profile_signals],
                "learned_after_turn": [item.value for item in
                                       training_turn.learned_style_preferences],
            })
        team_turn = team.prepare(owner, REQUEST, AT)
        if not team_turn.verified:
            raise RuntimeError(f"Brain handoff failed verification for {owner}")
        captured = []
        team.complete(team_turn, adapter, lambda messages: captured.append(messages) or "sem chamada")
        packets.append({
            "owner": owner,
            "training_steps": training_steps,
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
            "messages": captured[0],
        })

    paths = (sorted((lab / "braincore").glob("*.py"))
             + [Path(__file__), Path(__file__).with_name("protocol-neutral.md"),
                lab / "data" / "universal" / "behavior-v1.json",
                lab / "experiments" / "e19_synthetic_perception_graph.py"])
    hashes = {str(path.relative_to(workspace)): sha256(path.read_bytes()) for path in paths}
    output = {
        "experiment": "E27 neutral local open-response style preflight",
        "model": "gpt-5.6-luna",
        "reasoning_effort": "max",
        "request_sha256": sha256(REQUEST.encode("utf-8")),
        "code_and_protocol_sha256": hashes,
        "packets": packets,
    }
    destination = LOCAL_ROOT / "experiments" / "e27" / "preflight-neutral-packets.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "request_sha256": output["request_sha256"],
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
