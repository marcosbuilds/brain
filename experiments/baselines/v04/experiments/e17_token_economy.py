"""E17: same answer model, full history versus compact Brain packet.

The model is used only as the final reader. Retrieval is local and the output
file contains provider usage and correctness flags, never prompts or answers.
Set NVIDIA_API_KEY only in the process environment when executing this file.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from experiments.baselines.v04.brain.associative import AssociativeMemory, FastEmbedEncoder
from experiments.baselines.v04.brain.core import Budget, Scope
from experiments.baselines.v04.experiments.e16_associative_memory import CASES, RECORDS, NOW, _store


ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"


def _call(api_key: str, context: str, query: str) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "Você é um leitor de memória. Use somente as memórias fornecidas. "
                "Retorne apenas o ID da memória que responde à pergunta, sem explicação."
            ),
        },
        {"role": "user", "content": f"Memórias:\n{context}\n\nPergunta: {query}\nID:"},
    ]
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": 16,
        "temperature": 0,
        "top_p": 1,
        "stream": False,
        "reasoning_effort": "none",
        "seed": 42,
    }, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        ENDPOINT,
        data=body,
        method="POST",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8"))
            status = response.status
    except urllib.error.HTTPError as exc:
        return {"status": "http_error", "http_status": exc.code, "latency_ms": (time.perf_counter() - started) * 1000}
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
        "content_chars": len(content),
        "content_has_id": content,
    }


def _summary(rows):
    good = [row for row in rows if row["status"] == "ok"]
    return {
        "cases": len(rows),
        "successful_calls": len(good),
        "exact_id_rate": sum(row["exact_id"] for row in good) / len(good) if good else None,
        "mean_prompt_tokens": sum(row["prompt_tokens"] for row in good) / len(good) if good else None,
        "mean_completion_tokens": sum(row["completion_tokens"] for row in good) / len(good) if good else None,
        "mean_total_tokens": sum(row["total_tokens"] for row in good) / len(good) if good else None,
        "median_latency_ms": sorted(row["latency_ms"] for row in good)[len(good) // 2] if good else None,
    }


def run(output: Path, cache_dir: Path, api_key: str):
    store = _store()
    scope = Scope("synthetic", frozenset({"brain"}), personal=False)
    memory = AssociativeMemory(store, FastEmbedEncoder(cache_dir=str(cache_dir)))
    full_context = "\n".join(f"[{eid}] {text}" for eid, text in RECORDS)
    results = {"full_history": [], "brain_packet": []}

    for case_id, query, gold in CASES:
        for arm in ("full_history", "brain_packet"):
            context = full_context
            if arm == "brain_packet":
                packet = memory.retrieve(scope, query, NOW, Budget(chars=900, items=3))
                context = packet.as_messages_context()
            call = _call(api_key, context, query)
            answer = str(call.pop("content_has_id", ""))
            call.update({
                "case": case_id,
                "arm": arm,
                "gold": sorted(gold),
                "exact_id": any(item in answer for item in gold),
            })
            results[arm].append(call)

    output_data = {
        "experiment": "E17-token-economy",
        "status": "completed",
        "model": MODEL,
        "endpoint_host": "integrate.api.nvidia.com",
        "synthetic_only": True,
        "same_answer_model_and_prompt_policy": True,
        "memory_encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "metrics": {arm: _summary(rows) for arm, rows in results.items()},
        "token_reduction": {
            "mean_prompt_tokens": None,
            "mean_total_tokens": None,
            "note": "calculated only when both arms report successful provider usage",
        },
        "details": results,
        "prompt_or_response_persisted": False,
    }
    full = output_data["metrics"]["full_history"]
    brain = output_data["metrics"]["brain_packet"]
    if full["mean_prompt_tokens"] is not None and brain["mean_prompt_tokens"] is not None:
        output_data["token_reduction"]["mean_prompt_tokens"] = 1 - brain["mean_prompt_tokens"] / full["mean_prompt_tokens"]
        output_data["token_reduction"]["mean_total_tokens"] = 1 - brain["mean_total_tokens"] / full["mean_total_tokens"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_data


def main():
    parser = argparse.ArgumentParser()
    local_root = Path(__file__).resolve().parents[4] / "local"
    parser.add_argument("--output", type=Path, default=local_root / "experiments/e17-token-economy.json")
    parser.add_argument("--cache-dir", type=Path, default=local_root / "cache/fastembed")
    parser.add_argument("--api-key-env", default="NVIDIA_API_KEY")
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env, "").strip()
    if not key:
        parser.error(f"{args.api_key_env} is required only in the process environment")
    result = run(args.output, args.cache_dir, key)
    print(json.dumps({"experiment": result["experiment"], "metrics": result["metrics"], "token_reduction": result["token_reduction"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
