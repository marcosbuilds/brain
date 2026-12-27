"""Measure a neutral local Brain preflight without calling a reader model."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver
from braincore.pipeline import BrainGate
from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from braincore.team import BrainTeam
from experiments.benchmarks.perception.e19_synthetic_perception_graph import CONCEPTS


REQUEST = '''Revise este trecho Python e explique por que a verificação explícita de chave
é necessária quando `0`, `False`, `""` e `None` são valores válidos. Não altere arquivos.

```python
def get_or_default(mapping, key, default):
    if key in mapping:
        return mapping[key]
    return default
```'''


def main() -> None:
    experiment_dir = Path(__file__).resolve().parent
    workspace = BRAIN_ROOT
    personal = CognitiveGraph()
    encoder = FastEmbedEncoder(cache_dir=str(workspace / "local" / "cache" / "fastembed"))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    team = BrainTeam(BrainGate(personal, perceiver))

    latencies = []
    last_turn = None
    for index in range(5):
        started = time.perf_counter()
        last_turn = team.prepare(
            "user.e25.neutral", REQUEST,
            f"2026-12-16T12:0{index}:00Z",
        )
        latencies.append((time.perf_counter() - started) * 1000)

    result = {
        "experiment": "E25 neutral local preflight only; no reader model call",
        "task_class": "synthetic code explanation",
        "request_characters": len(REQUEST),
        "runs": len(latencies),
        "latency_ms": [round(value, 3) for value in latencies],
        "median_ms": round(statistics.median(latencies), 3),
        "mean_ms": round(statistics.mean(latencies), 3),
        "min_ms": round(min(latencies), 3),
        "max_ms": round(max(latencies), 3),
        "task_areas": list(last_turn.prepared.task_areas),
        "recall_gaps": [item.gap_id for item in last_turn.prepared.recall_gaps],
        "style_preferences": [item.value for item in last_turn.prepared.learned_style_preferences],
        "verified_roles": len(last_turn.reports),
        "team_verified": last_turn.verified,
        "token_counts": None,
        "measurement_excludes": [
            "encoder/model initialization", "reader generation", "network/tools", "tokenization",
        ],
    }
    output = LOCAL_ROOT / "experiments" / "e25" / "preflight-neutral-batch-benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    personal.db.close()


if __name__ == "__main__":
    main()
