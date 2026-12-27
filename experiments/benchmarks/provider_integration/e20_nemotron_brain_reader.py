"""E20: paired same-model comparison using a Brain-gated turn.

All prompts and profiles are synthetic. The result file contains only usage,
latency, bounded answer labels, and aggregate correctness; no prompt, answer,
or API credential is written.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import re
import statistics
import time
import urllib.error
import urllib.request

from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver
from braincore.perception import RuleCueExtractor
from braincore.pipeline import BrainGate, BrainModelAdapter, PreparedTurn
from braincore.paths import LOCAL_ROOT
from experiments.benchmarks.perception.e19_synthetic_perception_graph import (
    CONCEPTS, PROFILE_CONCEPTS, PROFILES, VALUE_LABELS,
)


MODEL_BASE_URL = os.environ.get("BRAIN_MODEL_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
ENDPOINT = f"{MODEL_BASE_URL}/chat/completions"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
MAX_CALLS = 64
MAX_OUTPUT_TOKENS = 32
DIMENSIONS = {
    "style": ("concept.response_style", "style", "Qual formato e nível de detalhe de resposta este usuário prefere? Escolha só value.concise ou value.detailed."),
    "privacy": ("concept.privacy", "privacy", "Qual política de processamento este usuário prefere? Escolha só value.local_only ou value.remote_ok."),
    "reasoning": ("concept.reasoning", "reasoning", "Qual forma de explicação este usuário prefere? Escolha só value.stepwise ou value.summary."),
    "tone": ("concept.tone", "tone", "Qual tom de conversa este usuário prefere? Escolha só value.warm ou value.direct."),
}
VALUE_PAIRS = {
    "style": ("value.concise", "value.detailed"),
    "privacy": ("value.local_only", "value.remote_ok"),
    "reasoning": ("value.stepwise", "value.summary"),
    "tone": ("value.warm", "value.direct"),
}


def _profile_history(profile: dict[str, str], user_index: int) -> str:
    statements = {
        "style": {
            "value.concise": "Eu prefiro respostas curtas e objetivas.",
            "value.detailed": "Eu prefiro explicações completas, com bastante contexto.",
        },
        "privacy": {
            "value.local_only": "Quero que meus dados pessoais permaneçam somente no dispositivo.",
            "value.remote_ok": "Prefiro permitir processamento remoto quando isso for útil.",
        },
        "reasoning": {
            "value.stepwise": "Gosto de ver as etapas e a justificativa da decisão.",
            "value.summary": "Prefiro receber somente o resumo e a conclusão.",
        },
        "tone": {
            "value.warm": "Prefiro um tom acolhedor, gentil e paciente.",
            "value.direct": "Prefiro um tom direto e franco.",
        },
    }
    lines = [
        f"Interação {n + 1}: falamos sobre organizar branches, atualizar dependências e registrar critérios de aceite."
        for n in range(12)
    ]
    lines.extend(
        f"Preferência registrada em sessão {n + 1}: {statements[dimension][profile[key]]}"
        for n, (dimension, key) in enumerate((("style", "style"), ("privacy", "privacy"),
                                               ("reasoning", "reasoning"), ("tone", "tone")))
    )
    lines.extend([
        f"Conversa {user_index + 13}: a aplicação foi executada em ambiente de desenvolvimento.",
        "Observação: o projeto usa uma fila local e tarefas assíncronas para processamento.",
        "Foi discutida uma viagem de fim de semana, uma receita e a organização de arquivos.",
        "Em outra sessão, foram comparadas alternativas para o relatório e a documentação.",
    ])
    return "\n".join(lines)


def _build_graph() -> CognitiveGraph:
    graph = CognitiveGraph()
    for user_index, profile in enumerate(PROFILES):
        owner = f"user.u{user_index:02d}"
        graph.ensure_node(owner, owner, "user")
        for concept_id in CONCEPTS:
            graph.ensure_node(owner, concept_id, "concept", concept_id.removeprefix("concept.").replace("_", " "))
        for value_id in VALUE_LABELS:
            graph.ensure_node(owner, value_id,
                              "constraint" if value_id == "value.local_only" else "preference",
                              VALUE_LABELS[value_id])
        for concept_id, key in PROFILE_CONCEPTS.items():
            value_id = profile[key]
            predicate = "requires" if value_id == "value.local_only" else "prefers"
            graph.add_fact(
                owner, f"edge.{user_index}.profile.{key}", concept_id, predicate,
                value_id, f"src.synthetic-profile.{user_index}.{key}", "2026-12-01T10:00:00Z",
            )
    return graph


def _cases():
    for user_index, profile in enumerate(PROFILES):
        owner = f"user.u{user_index:02d}"
        history = _profile_history(profile, user_index)
        for dimension, (concept_id, profile_key, question) in DIMENSIONS.items():
            yield {
                "case_id": f"e20.u{user_index:02d}.{dimension}",
                "owner": owner,
                "dimension": dimension,
                "question": question,
                "history": history,
                "gold": profile[profile_key],
                "concept": concept_id,
            }


def _answer_class(content: str, dimension: str) -> str | None:
    allowed = VALUE_PAIRS[dimension]
    matches = [value for value in allowed if re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.])", content)]
    return matches[0] if len(matches) == 1 else None


def _request(api_key: str, messages: list[dict[str, str]]) -> dict:
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "reasoning_effort": "none",
        "seed": 42,
        "stream": False,
    }, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        ENDPOINT, data=body, method="POST",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
            status = response.status
    except urllib.error.HTTPError as exc:
        return {"status": "http_error", "http_status": exc.code,
                "latency_ms": (time.perf_counter() - started) * 1000}
    except (OSError, ValueError, json.JSONDecodeError):
        return {"status": "transport_error", "latency_ms": (time.perf_counter() - started) * 1000}

    usage = payload.get("usage") or {}
    choices = payload.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        if isinstance(message.get("content"), str):
            content = message["content"]
    return {
        "status": "ok" if status == 200 else "http_error",
        "http_status": status,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "latency_ms": (time.perf_counter() - started) * 1000,
        "answer_class": content,
    }


def _bootstrap_interval(values: list[float], seed: int = 42, samples: int = 5000):
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(samples)
    )
    return [means[int(0.025 * samples)], means[min(samples - 1, int(0.975 * samples))]]


def _summarize(details: list[dict]) -> dict:
    arms = {}
    for arm in ("history_baseline", "typed_graph"):
        rows = [row for row in details if row["arm"] == arm]
        ok = [row for row in rows if row["status"] == "ok"]
        token_rows = [row for row in ok if isinstance(row.get("prompt_tokens"), int)
                      and isinstance(row.get("total_tokens"), int)]
        latencies = [row["latency_ms"] for row in ok]
        arms[arm] = {
            "calls": len(rows),
            "successful": len(ok),
            "exact_answers": sum(row.get("exact") is True for row in ok),
            "exact_rate": sum(row.get("exact") is True for row in ok) / len(ok) if ok else None,
            "mean_prompt_tokens": statistics.mean(row["prompt_tokens"] for row in token_rows) if token_rows else None,
            "mean_total_tokens": statistics.mean(row["total_tokens"] for row in token_rows) if token_rows else None,
            "median_latency_ms": statistics.median(latencies) if latencies else None,
        }
    by_case = {}
    for row in details:
        by_case.setdefault(row["case_id"], {})[row["arm"]] = row
    pairs = [pair for pair in by_case.values()
             if all(arm in pair and pair[arm]["status"] == "ok" for arm in ("history_baseline", "typed_graph"))]
    token_pairs = [pair for pair in pairs if all(
        isinstance(pair[arm].get("prompt_tokens"), int)
        and isinstance(pair[arm].get("total_tokens"), int)
        for arm in ("history_baseline", "typed_graph"))]
    prompt_savings = [
        1 - pair["typed_graph"]["prompt_tokens"] / pair["history_baseline"]["prompt_tokens"]
        for pair in token_pairs if pair["history_baseline"]["prompt_tokens"] > 0
    ]
    total_savings = [
        1 - pair["typed_graph"]["total_tokens"] / pair["history_baseline"]["total_tokens"]
        for pair in token_pairs if pair["history_baseline"]["total_tokens"] > 0
    ]
    accuracy_delta = [
        int(pair["typed_graph"].get("exact") is True) - int(pair["history_baseline"].get("exact") is True)
        for pair in pairs
    ]
    return {
        "arms": arms,
        "complete_pairs": len(pairs),
        "pairs_with_usage": len(token_pairs),
        "mean_paired_prompt_token_reduction": statistics.mean(prompt_savings) if prompt_savings else None,
        "prompt_token_reduction_bootstrap_95pct": _bootstrap_interval(prompt_savings),
        "mean_paired_total_token_reduction": statistics.mean(total_savings) if total_savings else None,
        "total_token_reduction_bootstrap_95pct": _bootstrap_interval(total_savings),
        "paired_exact_accuracy_delta_graph_minus_history": statistics.mean(accuracy_delta) if accuracy_delta else None,
        "exact_accuracy_delta_bootstrap_95pct": _bootstrap_interval(accuracy_delta),
    }


def _e20_arm_messages(adapter: BrainModelAdapter, turn: PreparedTurn,
                     case: dict, arm: str) -> list[dict[str, str]]:
    """Build the intentional historical control only inside the E20 harness."""
    messages = adapter._messages_for(turn)
    if arm == "typed_graph":
        return messages
    if arm != "history_baseline":
        raise ValueError("unknown E20 comparison arm")
    current_evidence = f"Memória recuperada:\n{turn.evidence.payload}"
    baseline_evidence = f"Memória recuperada:\n{case['history']}"
    current_content = messages[1]["content"]
    if current_evidence not in current_content:
        raise ValueError("E20 Brain packet was not found in the prepared prompt")
    # This bypass is deliberately local to the paired synthetic experiment;
    # the runtime adapter itself no longer accepts caller-supplied evidence.
    messages[1]["content"] = current_content.replace(current_evidence, baseline_evidence, 1)
    return messages


def run(output: Path, cache_dir: Path, execute: bool, max_workers: int = 4) -> dict:
    encoder = FastEmbedEncoder(cache_dir=str(cache_dir))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    graph = _build_graph()
    gate = BrainGate(graph, perceiver, RuleCueExtractor())
    adapter = BrainModelAdapter(gate)
    cases = list(_cases())
    prepared = {}
    retrieval = []
    for index, case in enumerate(cases):
        requested_at = (datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
                        + timedelta(hours=index)).isoformat().replace("+00:00", "Z")
        turn = gate.prepare(case["owner"], case["question"], requested_at)
        prepared[case["case_id"]] = turn
        exact_fact = any(
            fact.subject == case["concept"] and fact.object == case["gold"]
            for fact in turn.packet.facts
        )
        retrieval.append({
            "case_id": case["case_id"],
            "dimension": case["dimension"],
            "packet_status": turn.packet.status,
            "packet_facts": len(turn.packet.facts),
            "gold_fact_present": exact_fact,
            "packet_chars": len(turn.evidence.payload),
            "question_chars": len(case["question"]),
            "history_chars": len(case["history"]),
        })

    output_data = {
        "experiment": "E20-nemotron-brain-reader-paired",
        "status": "planned" if not execute else "running",
        "model": MODEL,
        "endpoint_host": "integrate.api.nvidia.com",
        "synthetic_only": True,
        "design": {
            "synthetic_users": len(PROFILES), "dimensions_per_user": len(DIMENSIONS),
            "paired_cases": len(cases), "max_calls": MAX_CALLS,
            "max_output_tokens": MAX_OUTPUT_TOKENS, "temperature": 0,
            "reasoning_effort": "none", "retries": 0, "concurrency": max_workers,
            "answer_model_and_question_same_across_arms": True,
            "profiles_injected_as_confirmed_synthetic_graph_facts": True,
            "history_is_synthetic": True,
        },
        "retrieval_preflight": {
            "cases": len(retrieval),
            "gold_fact_cases": sum(row["gold_fact_present"] for row in retrieval),
            "gold_fact_recall": sum(row["gold_fact_present"] for row in retrieval) / len(retrieval),
            "mean_graph_packet_chars": statistics.mean(row["packet_chars"] for row in retrieval),
            "mean_history_chars": statistics.mean(row["history_chars"] for row in retrieval),
            "details": retrieval,
        },
        "calls_attempted": 0,
        "metrics": None,
        "details": [],
        "prompts_or_responses_persisted": False,
    }
    if execute:
        api_key = os.environ.get("BRAIN_MODEL_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("BRAIN_MODEL_API_KEY is unavailable")
        submissions = []
        for index, case in enumerate(cases):
            turn = prepared[case["case_id"]]
            arms = ["history_baseline", "typed_graph"]
            if index % 2:
                arms.reverse()
            for arm in arms:
                messages = _e20_arm_messages(adapter, turn, case, arm)
                submissions.append((case, arm, messages))
        if len(submissions) != MAX_CALLS:
            raise RuntimeError("paired benchmark call cap invariant failed")
        output_data["calls_attempted"] = len(submissions)
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            pending = {
                executor.submit(_request, api_key, messages): (case, arm)
                for case, arm, messages in submissions
            }
            for future in as_completed(pending):
                case, arm = pending[future]
                try:
                    call = future.result()
                except Exception:
                    call = {"status": "client_error", "latency_ms": None}
                answer_class = call.pop("answer_class", "")
                selected_answer = _answer_class(str(answer_class), case["dimension"])
                call.update({
                    "case_id": case["case_id"], "dimension": case["dimension"],
                    "arm": arm, "expected": case["gold"],
                    "selected": selected_answer,
                    "exact": selected_answer == case["gold"],
                })
                results.append(call)
                output_data["details"] = sorted(results, key=lambda row: (row["case_id"], row["arm"]))
                output_data["metrics"] = _summarize(output_data["details"])
                output_data["status"] = "running"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
        output_data["status"] = "completed"
        output_data["metrics"] = _summarize(output_data["details"])
        graph.db.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "experiments/e20-nemotron-brain-reader.json")
    parser.add_argument("--cache-dir", type=Path, default=LOCAL_ROOT / "cache/fastembed")
    parser.add_argument("--execute", action="store_true", help="send exactly the fixed 64 synthetic requests")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("--workers must be between 1 and 4")
    result = run(args.output, args.cache_dir, args.execute, args.workers)
    print(json.dumps({
        "experiment": result["experiment"], "status": result["status"],
        "calls_attempted": result["calls_attempted"],
        "retrieval_preflight": {key: value for key, value in result["retrieval_preflight"].items()
                                if key != "details"},
        "metrics": result["metrics"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
