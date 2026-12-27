"""E24 retrieval-only comparison over official full-history LongMemEval-S.

This runner never sends history to a model and writes aggregates only. It
measures a lexical BM25 baseline, full-history coverage/cost, and the oracle
evidence upper bound. It does not claim Brain end-to-end QA quality.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
import unicodedata

from braincore.paths import LOCAL_ROOT

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def iter_json_array(path: Path, chunk_size: int = 1 << 20):
    """Incrementally decode a top-level JSON array without loading it all."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as stream:
        buffer = stream.read(chunk_size)
        index = 0
        eof = not buffer
        while True:
            while index >= len(buffer) and not eof:
                buffer = stream.read(chunk_size)
                index = 0
                eof = not buffer
            while index < len(buffer) and buffer[index].isspace():
                index += 1
            if index < len(buffer) and buffer[index] == "[":
                index += 1
                break
            if index < len(buffer):
                raise ValueError("benchmark file must contain a top-level JSON array")
            if eof:
                raise ValueError("benchmark JSON array is empty or truncated")

        while True:
            while index < len(buffer) and (buffer[index].isspace() or buffer[index] == ","):
                index += 1
            if index < len(buffer) and buffer[index] == "]":
                return
            if index >= len(buffer):
                if eof:
                    raise ValueError("benchmark JSON array ended unexpectedly")
                buffer = buffer[index:] + stream.read(chunk_size)
                index = 0
                eof = not buffer
                continue
            try:
                value, end = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                if eof:
                    raise
                remainder = buffer[index:]
                more = stream.read(chunk_size)
                buffer = remainder + more
                index = 0
                eof = not more
                continue
            yield value
            index = end
            if index >= chunk_size:
                buffer = buffer[index:]
                index = 0


def tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return _TOKEN.findall(normalized)


def bm25_rank(question: str, documents: list[str]) -> list[int]:
    query = Counter(tokens(question))
    document_tokens = [tokens(text) for text in documents]
    if not documents:
        return []
    lengths = [len(items) for items in document_tokens]
    average_length = sum(lengths) / len(lengths) or 1.0
    document_frequency = Counter(
        token for items in document_tokens for token in set(items)
    )
    k1, b = 1.2, 0.75
    scores: list[tuple[float, int]] = []
    for index, items in enumerate(document_tokens):
        counts = Counter(items)
        score = 0.0
        for token, query_count in query.items():
            frequency = counts.get(token, 0)
            if not frequency:
                continue
            df = document_frequency[token]
            idf = math.log(1.0 + (len(documents) - df + 0.5) / (df + 0.5))
            norm = frequency + k1 * (1.0 - b + b * lengths[index] / average_length)
            score += idf * (frequency * (k1 + 1.0) / norm) * min(query_count, 2)
        scores.append((score, index))
    return [index for score, index in sorted(scores, key=lambda item: (-item[0], item[1]))]


def session_text(session) -> str:
    return "\n".join(
        f"{turn.get('role', '')}: {turn.get('content', '')}"
        for turn in session if isinstance(turn, dict)
        and isinstance(turn.get("content"), str)
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate(dataset_path: Path, limit: int = 0, top_k: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
    started = time.perf_counter()
    per_type = defaultdict(lambda: {
        "n": 0, "bm25_any": Counter(), "bm25_all": Counter(),
        "full_history_chars": 0, "bm25_context_chars": Counter(), "oracle_chars": 0,
    })
    totals = {
        "n": 0, "bm25_any": Counter(), "bm25_all": Counter(),
        "full_history_chars": 0, "bm25_context_chars": Counter(), "oracle_chars": 0,
    }
    for entry in iter_json_array(dataset_path):
        if limit and totals["n"] >= limit:
            break
        sessions = entry.get("haystack_sessions", [])
        ids = entry.get("haystack_session_ids", [])
        if len(sessions) != len(ids):
            raise ValueError("session IDs and full-history sessions do not align")
        documents = [session_text(session) for session in sessions]
        gold = set(entry.get("answer_session_ids", []))
        ranked = bm25_rank(entry.get("question", ""), documents)
        id_order = [str(value) for value in ids]
        gold_indexes = {i for i, session_id in enumerate(id_order) if session_id in gold}
        if gold and not gold_indexes:
            raise ValueError("gold evidence IDs are absent from full history")
        qtype = str(entry.get("question_type", "unknown"))
        row = per_type[qtype]
        row["n"] += 1
        totals["n"] += 1
        full_chars = sum(map(len, documents))
        oracle_chars = sum(len(documents[i]) for i in gold_indexes)
        row["full_history_chars"] += full_chars
        row["oracle_chars"] += oracle_chars
        totals["full_history_chars"] += full_chars
        totals["oracle_chars"] += oracle_chars
        for k in top_k:
            selected = set(ranked[:k])
            any_hit = bool(selected & gold_indexes) if gold else False
            all_hit = bool(gold_indexes) and gold_indexes <= selected
            row["bm25_any"][k] += int(any_hit)
            row["bm25_all"][k] += int(all_hit)
            totals["bm25_any"][k] += int(any_hit)
            totals["bm25_all"][k] += int(all_hit)
            context_chars = sum(len(documents[i]) for i in ranked[:k])
            row["bm25_context_chars"][k] += context_chars
            totals["bm25_context_chars"][k] += context_chars

    def summarize(source: dict) -> dict:
        n = source["n"]
        return {
            "questions": n,
            "bm25": {
                str(k): {
                    "recall_any": _ratio(source["bm25_any"][k], n),
                    "recall_all": _ratio(source["bm25_all"][k], n),
                    "mean_context_chars": _ratio(source["bm25_context_chars"][k], n),
                }
                for k in top_k
            },
            "mean_full_history_chars": _ratio(source["full_history_chars"], n),
            "mean_oracle_evidence_chars": _ratio(source["oracle_chars"], n),
            "oracle_evidence_session_recall": 1.0 if n else None,
        }

    with dataset_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "experiment": "E24-longmemeval-s-full-history-retrieval-only",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_path.name,
        "dataset_sha256": digest,
        "split": "official cleaned LongMemEval-S full history",
        "methods": ["lexical_bm25_full_history", "full_history_upper_bound", "oracle_evidence_upper_bound"],
        "parameters": {"limit": limit, "top_k_sessions": list(top_k), "bm25_k1": 1.2, "bm25_b": 0.75},
        "aggregate": summarize(totals),
        "by_question_type": {key: summarize(value) for key, value in sorted(per_type.items())},
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "Retrieval only: no answer generation, no human grading, no end-to-end Brain score.",
            "BM25 is a lexical baseline; full-history and oracle are coverage/cost bounds.",
            "Characters are reported for context size; tokens are not inferred.",
            "The dataset is English and is not production user traffic.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=LOCAL_ROOT / "data/benchmarks/longmemeval_s_cleaned.json")
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "experiments/e24-longmemeval-s-retrieval.json")
    parser.add_argument("--limit", type=int, default=0, help="evaluate first N rows; zero means the full split")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    if not args.data.is_file():
        parser.error(f"dataset file not found: {args.data}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(args.data, args.limit)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
