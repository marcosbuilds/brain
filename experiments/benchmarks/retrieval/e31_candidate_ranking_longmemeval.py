"""Retrieval-only ablation for multi-view candidate ranking on LongMemEval-S.

Uses only public benchmark questions, session evidence IDs and sessions. It
does not train a head, generate answers, or persist benchmark text in results.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from experiments.benchmarks.retrieval.e24_longmemeval_retrieval import iter_json_array
from braincore.candidate_ranking import Candidate, CandidateRanker
from braincore.semantic_artifacts import verify_artifacts
from braincore.paths import LOCAL_ROOT


TOP_K = (1, 3, 5, 10)


def session_views(session: object) -> tuple[str, dict[str, str]]:
    if not isinstance(session, list):
        return "", {}
    turns = [
        f"{turn.get('role', '')}: {turn.get('content', '')}"
        for turn in session if isinstance(turn, dict)
        and isinstance(turn.get("content"), str)
    ]
    return "\n".join(turns), {f"turn_{index:04d}": text for index, text in enumerate(turns)}


def evaluate(dataset_path: Path, *, limit: int = 0) -> dict:
    verified = verify_artifacts()
    ranker = CandidateRanker()
    modes = ("baseline", "rerank", "mean")
    counts = {mode: {"any": Counter(), "all": Counter()} for mode in modes}
    type_counts: dict[str, dict[str, dict[str, Counter]]] = {}
    type_sizes: Counter[str] = Counter()
    examples = 0
    start = time.perf_counter()
    inference_seconds = Counter()
    input_views = Counter()
    decision_graph_id: str | None = None
    for entry in iter_json_array(dataset_path):
        if limit and examples >= limit:
            break
        sessions = entry.get("haystack_sessions", [])
        source_ids = [str(value) for value in entry.get("haystack_session_ids", [])]
        ids = [f"session-{index:04d}" for index in range(len(source_ids))]
        if len(sessions) != len(source_ids):
            raise ValueError("session IDs and sessions do not align")
        candidates: list[Candidate] = []
        for index, (session_id, session) in enumerate(zip(ids, sessions, strict=True)):
            content, turns = session_views(session)
            candidates.append(Candidate(session_id, content, turns))
            input_views["sessions"] += 1
            input_views["turns"] += len(turns)
        source_gold = set(map(str, entry.get("answer_session_ids", [])))
        gold = {
            candidate_id for candidate_id, source_id in zip(ids, source_ids, strict=True)
            if source_id in source_gold
        }
        if not gold:
            continue
        qtype = str(entry.get("question_type", "unknown"))
        type_sizes[qtype] += 1
        if qtype not in type_counts:
            type_counts[qtype] = {
                mode: {"any": Counter(), "all": Counter()} for mode in modes
            }
        for mode in ("baseline", "rerank"):
            call_started = time.perf_counter()
            result = ranker.rank(
                str(entry.get("question", "")), candidates,
                mode=mode, limit=max(TOP_K),
            )
            inference_seconds[mode] += time.perf_counter() - call_started
            if result.get("status") != "ok":
                raise RuntimeError(f"{mode} ranking unavailable: {result.get('reason')}")
            if mode == "rerank" and isinstance(result.get("decision_graph"), str):
                decision_graph_id = result["decision_graph"]
            order = [str(hit["id"]) for hit in result["hits"]]
            for k in TOP_K:
                selected = set(order[:k])
                counts[mode]["any"][k] += int(bool(selected & gold))
                counts[mode]["all"][k] += int(gold <= selected)
                type_counts[qtype][mode]["any"][k] += int(bool(selected & gold))
                type_counts[qtype][mode]["all"][k] += int(gold <= selected)
        # A simple untrained mean-of-views control uses the exact same encoder
        # outputs as rerank. All view texts are cached by the preceding call.
        mean_started = time.perf_counter()
        view_candidates: dict[str, str] = {}
        view_owner: dict[str, str] = {}
        for candidate_index, candidate in enumerate(candidates):
            candidate_views = [("content", candidate.content)] if candidate.content.strip() else []
            candidate_views.extend(
                (name, value) for name, value in candidate.facets.items() if value.strip()
            )
            for view_index, (facet, text) in enumerate(candidate_views):
                view_id = f"mean-{candidate_index:04d}-{view_index:04d}"
                view_candidates[view_id] = text
                view_owner[view_id] = candidate.id
        mean_result = ranker._semantic.rank(
            str(entry.get("question", "")), view_candidates, limit=len(view_candidates),
        )
        if mean_result.get("status") != "ok":
            raise RuntimeError("mean-of-views diagnostic unavailable")
        mean_scores: dict[str, list[float]] = {}
        for hit in mean_result["hits"]:
            owner = view_owner.get(hit["id"])
            if owner is not None:
                mean_scores.setdefault(owner, []).append(float(hit["score"]))
        mean_order = sorted(
            mean_scores,
            key=lambda candidate_id: (
                -sum(mean_scores[candidate_id]) / len(mean_scores[candidate_id]),
                ids.index(candidate_id),
            ),
        )
        inference_seconds["mean_cached_control"] += time.perf_counter() - mean_started
        for k in TOP_K:
            selected = set(mean_order[:k])
            counts["mean"]["any"][k] += int(bool(selected & gold))
            counts["mean"]["all"][k] += int(gold <= selected)
            type_counts[qtype]["mean"]["any"][k] += int(bool(selected & gold))
            type_counts[qtype]["mean"]["all"][k] += int(gold <= selected)
        examples += 1

    with dataset_path.open("rb") as stream:
        dataset_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    def summarize(source: dict[str, Counter], n: int) -> dict[str, dict[str, float]]:
        denominator = max(n, 1)
        return {
            str(k): {
                "recall_any": source["any"][k] / denominator,
                "recall_all": source["all"][k] / denominator,
            }
            for k in TOP_K
        }

    n = examples
    return {
        "experiment": "E31-longmemeval-s-multiview-candidate-ranking",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_path.name,
        "dataset_sha256": dataset_sha256,
        "dataset_scope": "official cleaned LongMemEval-S full-history split; retrieval only",
        "examples": n,
        "subset_policy": f"first {limit} records in official benchmark order" if limit else "all records in official benchmark order",
        "methods": {
            "baseline": "one canonical session view; pinned multilingual MiniLM ONNX cosine",
            "rerank": "maximum ONNX cosine over session content and independent observed turn facets",
            "mean": "untrained arithmetic mean over the same candidate views; evaluator-only diagnostic, not the production decision graph",
            "total_retrieval_off": "no ranker call and no retrieved context; downstream LLM outcome is not measured by this retrieval-only benchmark",
        },
        "top_k_recall": {
            mode: summarize(counts[mode], n) for mode in modes
        },
        "by_question_type": {
            qtype: {
                mode: summarize(type_counts[qtype][mode], type_sizes[qtype])
                for mode in modes
            }
            for qtype in sorted(type_counts)
        },
        "model": {
            "id": ranker.model,
            "decision_graph": decision_graph_id,
            "provider": "CPUExecutionProvider",
            "dimension": verified["dimension"],
            "files_verified": sorted(verified["files"]),
        },
        "parameters": {
            "top_k": list(TOP_K), "cache_capacity_vectors": 1024,
            "session_candidates": input_views["sessions"],
            "observed_turn_facets": input_views["turns"],
        },
        "timing_seconds": {
            "baseline_calls_total": round(inference_seconds["baseline"], 3),
            "rerank_calls_total": round(inference_seconds["rerank"], 3),
            "mean_cached_control_total": round(inference_seconds["mean_cached_control"], 3),
            "wall_total": round(time.perf_counter() - start, 3),
        },
        "limitations": [
            "The benchmark contains English memory sessions and does not evaluate browser controls, action success, planning or generated answers.",
            "LongMemEval gold evidence session IDs are retrieval labels; no examples are used for training.",
            "Maximum-over-views is an untrained retrieval rule, not a learned reranker; scores must be compared to baseline before preferring it.",
            "Total retrieval off is exposed as a separate LLM-context ablation; its downstream quality requires an LLM run and is not inferred here.",
            "The first-N diagnostic is not a representative holdout; its metrics must not be presented as broad performance evidence.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=LOCAL_ROOT / "data/benchmarks/longmemeval_s_cleaned.json")
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "experiments/e31-candidate-ranking-longmemeval.json")
    parser.add_argument("--limit", type=int, default=0, help="first N examples; zero evaluates all 500")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be non-negative")
    if not args.data.is_file():
        parser.error(f"dataset file not found: {args.data}")
    result = evaluate(args.data, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
