"""E29: opt-in synthetic end-to-end Brain + NVIDIA specialist/model run.

No user memory, prompt text, model answer, credential, or raw provider body is
written to disk. Without --execute the script performs no network requests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from braincore.agent_runtime import (
    AGENT_API_KEY_ENV,
    DEFAULT_AGENT_ROUTES,
    NVIDIAAgentClient,
    NvidiaBrainAgentTeam,
    AgentTeamFailure,
)
from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver
from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from braincore.pipeline import BrainGate, BrainModelAdapter
from braincore.team import BrainTeam
from experiments.benchmarks.perception.e19_synthetic_perception_graph import CONCEPTS


TARGET_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
SYNTHETIC_OWNER = "user.e29.synthetic"
SYNTHETIC_TIME = "2026-12-16T12:00:00Z"
SYNTHETIC_REQUEST = (
    "Implemente uma função no código, analise os dados sintéticos e valide os testes. "
    "Qual versão está registrada no cenário?"
)


def _write_result(workspace: Path, result: dict) -> Path:
    path = workspace / "local" / "experiments" / "e29-nvidia-agent-team.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _call_metrics(calls) -> list[dict]:
    return [
        {
            "role": item.role,
            "model": item.model,
            "protocol": item.protocol,
            "status": item.status,
            "elapsed_ms": item.elapsed_ms,
            "input_tokens": item.input_tokens,
            "output_tokens": item.output_tokens,
            "decision_confidence": item.decision_confidence,
        }
        for item in calls
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic Brain + NVIDIA model integration check")
    parser.add_argument(
        "--execute", action="store_true",
        help="send this fixed synthetic request to the three agents and final model",
    )
    args = parser.parse_args()

    workspace = BRAIN_ROOT

    result = {
        "experiment": "E29 synthetic end-to-end Brain + NVIDIA agents + model",
        "data_class": "fixed synthetic fixture; no user data",
        "status": "dry_run" if not args.execute else "not_started",
        "model": TARGET_MODEL,
        "agent_models": {role: route.model for role, route in DEFAULT_AGENT_ROUTES.items()},
        "agent_protocols": {role: route.protocol for role, route in DEFAULT_AGENT_ROUTES.items()},
        "agent_calls": [],
        "model_call": None,
        "local": None,
    }
    if not args.execute:
        result["network_calls"] = 0
        _write_result(workspace, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if not os.environ.get(AGENT_API_KEY_ENV, "").strip():
        result.update(status="blocked", reason="agent_key_not_available_in_process_environment")
        _write_result(workspace, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2
    model_key = os.environ.get("BRAIN_MODEL_API_KEY", "").strip()
    if not model_key:
        result.update(status="blocked", reason="model_key_not_available_in_process_environment")
        _write_result(workspace, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2

    personal_graph = CognitiveGraph()
    started = time.perf_counter()
    agent_metrics = []
    model_started = None
    try:
        personal_graph.ensure_node(SYNTHETIC_OWNER, "concept.task_code", "concept", "code change task")
        personal_graph.ensure_node(SYNTHETIC_OWNER, "goal.release_v7", "goal", "synthetic release v7")
        personal_graph.add_fact(
            SYNTHETIC_OWNER, "fact.e29.release_v7", "concept.task_code", "has_goal",
            "goal.release_v7", "src.synthetic.e29", SYNTHETIC_TIME,
        )
        encoder = FastEmbedEncoder(cache_dir=str(LOCAL_ROOT / "cache" / "fastembed"))
        perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
        gate = BrainGate(personal_graph, perceiver)
        team = BrainTeam(gate)
        team_turn = team.prepare(SYNTHETIC_OWNER, SYNTHETIC_REQUEST, SYNTHETIC_TIME)

        agent_team = NvidiaBrainAgentTeam(NVIDIAAgentClient.from_environment())
        agent_result = agent_team.run(team_turn)
        agent_metrics = _call_metrics(agent_result.calls)
        result["agent_calls"] = agent_metrics

        model_client = NVIDIAAgentClient(model_key)
        adapter = BrainModelAdapter(gate)
        model_started = time.perf_counter()
        response = team.complete(
            team_turn,
            adapter,
            lambda messages: model_client.complete_chat(TARGET_MODEL, messages, max_tokens=512).content,
            external_reports=agent_result.reports,
        )
        result["model_call"] = {
            "model": TARGET_MODEL,
            "status": "completed",
            "elapsed_ms": max(0, round((time.perf_counter() - model_started) * 1000)),
            "response_characters": len(response),
            "contains_synthetic_version_v7": "v7" in response.casefold(),
        }
        result["local"] = {
            "team_verified": team_turn.verified,
            "local_roles": len(team_turn.reports),
            "task_areas": list(team_turn.prepared.task_areas),
            "selected_skill_ids": [skill.skill_id for skill in team_turn.prepared.selected_skills],
            "retrieved_synthetic_fact_ids": [
                fact.id for fact in team_turn.prepared.packet.facts
                if fact.id == "fact.e29.release_v7"
            ],
        }
        result.update(
            status="completed",
            network_calls=len(agent_result.calls) + 1,
            elapsed_ms=max(0, round((time.perf_counter() - started) * 1000)),
        )
        code = 0
    except AgentTeamFailure as exc:
        result["agent_calls"] = _call_metrics(exc.calls)
        result.update(status="blocked", reason=exc.reason, failed_role=exc.role)
        code = 2
    except Exception as exc:  # Safe summary only; provider payloads/prompts stay transient.
        if model_started is not None:
            result["model_call"] = {
                "model": TARGET_MODEL,
                "status": "failed",
                "elapsed_ms": max(0, round((time.perf_counter() - model_started) * 1000)),
            }
        result.update(status="failed", error_type=type(exc).__name__)
        code = 1
    finally:
        personal_graph.db.close()

    result["elapsed_ms"] = max(0, round((time.perf_counter() - started) * 1000))
    result["agent_calls"] = result.get("agent_calls", agent_metrics)
    output_path = _write_result(workspace, result)
    print(json.dumps({**result, "metrics_file": str(output_path)}, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
