"""Local JSON-lines bridge for the E25 current Brain 0.9 Codex run.

Requests are transient. SQLite stores only typed graph/style structures and
opaque evidence references; the bridge never stores the request or response.
This is a lab adapter, not the historical E23 baseline and not production
integration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path

from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver
from braincore.memory_scope import UniversalMemory
from braincore.perception import RuleCueExtractor
from braincore.pipeline import BrainGate
from braincore.solver import KnownSlot, PermissionGrant, RequiredSlot, SessionLedger
from braincore.team import BrainTeam
from braincore.paths import LOCAL_ROOT
from experiments.benchmarks.perception.e19_synthetic_perception_graph import CONCEPTS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def main() -> None:
    parser = argparse.ArgumentParser(description="E25 Brain 0.9 bridge; reads JSON lines from stdin.")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=LOCAL_ROOT / "cache/fastembed")
    parser.add_argument("--universal-db", type=Path)
    parser.add_argument("--universal-manifest", type=Path)
    args = parser.parse_args()
    if bool(args.universal_db) != bool(args.universal_manifest):
        parser.error("--universal-db and --universal-manifest must be supplied together")
    args.db.parent.mkdir(parents=True, exist_ok=True)

    graph = CognitiveGraph(str(args.db))
    universal_graph = CognitiveGraph(str(args.universal_db)) if args.universal_db else None
    universal_memory = (
        UniversalMemory(universal_graph, args.universal_manifest)
        if universal_graph is not None else None
    )
    encoder = FastEmbedEncoder(cache_dir=str(args.cache_dir))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    gate = BrainGate(graph, perceiver, RuleCueExtractor(), universal_memory=universal_memory)
    team = BrainTeam(gate)

    for line in sys.stdin:
        try:
            command = json.loads(line)
            action = command.get("action")
            if action == "prepare":
                owner = command.get("owner", "user.e25.synthetic")
                request = command["text"]
                timestamp = command.get("at", _utc_now())
                ledger_data = command.get("session_ledger", {})
                if not isinstance(ledger_data, dict):
                    raise ValueError("session_ledger must be an object")
                ledger = SessionLedger(
                    known_slots=tuple(KnownSlot(**item) for item in ledger_data.get("known_slots", [])),
                    required_slots=tuple(RequiredSlot(**item) for item in ledger_data.get("required_slots", [])),
                    previously_asked=tuple(ledger_data.get("previously_asked", [])),
                    grants=tuple(PermissionGrant(**item) for item in ledger_data.get("grants", [])),
                )
                preflight_started = time.perf_counter()
                team_turn = team.prepare(
                    owner, request, timestamp,
                    session_ledger=ledger,
                    conversation_id=command.get("conversation_id"),
                    requested_action=command.get("requested_action"),
                    authorization_resource=command.get("authorization_resource"),
                    authorization_purpose=command.get("authorization_purpose"),
                )
                preflight_ms = round((time.perf_counter() - preflight_started) * 1000, 3)
                turn = team_turn.prepared
                result = {
                    "request_characters": len(request),
                    "preflight_ms": preflight_ms,
                    "status": turn.packet.status,
                    "memory_json": turn.evidence.payload,
                    "facts": len(turn.packet.facts),
                    "universal_facts": len(turn.universal_packet.facts) if turn.universal_packet else 0,
                    "presentation_policy": turn.presentation_policy,
                    "verified": team_turn.verified,
                    "brain_roles": [report.role for report in team_turn.reports],
                    "agent_reports": [
                        {"role": report.role,
                         "signals": [[key, list(values)] for key, values in report.signals]}
                        for report in team_turn.reports
                    ],
                    "solution_plan": turn.solution_plan.to_dict(),
                    "recall_gaps": [
                        {"id": item.gap_id, "status": item.status,
                         "allocated_edges": item.allocated_edges,
                         "returned_edges": item.returned_edges}
                        for item in turn.recall_gaps
                    ],
                    "behavior_policy": turn.behavior_context,
                    "learned_style_preferences": [
                        {"dimension": item.dimension, "value": item.value,
                         "repeated_interactions": item.repeated_interactions}
                        for item in turn.learned_style_preferences
                    ],
                    "activated_concepts": list(turn.activated_concepts),
                    "profile_candidates": [list(item) for item in turn.profile_candidates],
                    "current_states": list(turn.current_states),
                    "task_areas": list(turn.task_areas),
                    "evidence_ref": turn.evidence_ref,
                }
            elif action == "confirm_profile":
                timestamp = command.get("at", _utc_now())
                ref = command["confirmation_ref"]
                signals = command["signals"]
                confirmed = 0
                for index, (subject, value) in enumerate(signals):
                    graph.confirm_candidate(
                        command.get("owner", "user.e25.synthetic"),
                        f"edge.e25.confirmed.{index}.{ref[-12:]}",
                        subject, "prefers", value, ref, timestamp,
                        explicitly_confirmed=command.get("explicit") is True,
                        minimum_evidence=3,
                    )
                    confirmed += 1
                result = {"status": "confirmed", "relations": confirmed}
            elif action == "counts":
                result = graph.counts()
            elif action == "close":
                print(json.dumps({"status": "closed"}), flush=True)
                break
            else:
                raise ValueError("unsupported bridge action")
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), flush=True)
        except Exception as exc:  # return typed failure without echoing request text
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), flush=True)

    graph.db.close()
    if universal_graph is not None:
        universal_graph.db.close()


if __name__ == "__main__":
    main()
