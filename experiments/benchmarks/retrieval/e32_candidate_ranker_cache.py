"""Measure cold/warm CPU cost on a bounded 90-item observed snapshot shape.

The fixture has no target-success labels. It measures only cache and inference
cost, not ranking quality. Raw candidate text is not written to the report.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

from braincore.candidate_ranking import Candidate, CandidateRanker
from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from braincore.semantic_artifacts import verify_artifacts


def main() -> None:
    verify_artifacts(BRAIN_ROOT)
    candidates = [
        Candidate(
            id=f"observed-{index:03d}",
            content=f"Observed interface item with distinct label {index:03d}",
            facets={"role": "button"},
            signals={"enabled": True, "visible": True},
        )
        for index in range(90)
    ]
    ranker = CandidateRanker()
    times: dict[str, float] = {}
    for name, query in (
        ("cold_first_query", "Choose an observed action to continue"),
        ("warm_same_query", "Choose an observed action to continue"),
        ("warm_new_query", "Select a visible action"),
    ):
        started = time.perf_counter()
        result = ranker.rank(query, candidates, mode="rerank", limit=5)
        times[name] = time.perf_counter() - started
        if result.get("status") != "ok":
            raise RuntimeError(f"candidate ranking unavailable: {result.get('reason')}")
    report = {
        "experiment": "E32-candidate-ranker-cache-cost",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "synthetic bounded interface snapshot for timing only; no success labels",
        "candidate_count": len(candidates),
        "input_views_per_candidate": 3,
        "cache_capacity_vectors": 1024,
        "unique_cached_vectors_after_cold_call": len(ranker._semantic._vectors),
        "mode": "rerank",
        "provider": "CPUExecutionProvider",
        "decision_graph": result.get("decision_graph"),
        "wall_seconds": {name: round(value, 6) for name, value in times.items()},
        "cold_includes": ["artifact integrity hashing", "model load", "first CPU inference", "decision graph run"],
        "warm_same_query_includes": ["cache lookup", "CPU cosine matrix", "decision graph run"],
        "warm_new_query_includes": ["one uncached query embedding", "cached candidate vectors", "decision graph run"],
        "limitations": [
            "Synthetic labels are not a success dataset and do not measure target quality.",
            "Exact text reuse is required for vector cache hits; changed candidate text needs new encoding.",
            "Callers should pass a filtered observed candidate sequence and only useful fields before ranking.",
            "Timings are host-specific; no service or end-to-end browser latency is included.",
        ],
    }
    output = LOCAL_ROOT / "experiments" / "e32-candidate-ranker-cache.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
