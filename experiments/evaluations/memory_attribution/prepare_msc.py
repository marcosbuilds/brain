"""Build temporal, owner-attribution pairs from public MSC personasummary data."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from braincore.paths import LOCAL_ROOT


def _norm(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold()).strip()


def _split_facts(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", value.strip()) if part.strip()]


def _facts(turn: dict[str, Any]) -> list[str]:
    values = turn.get("agg_persona_list") or []
    if not values and isinstance(turn.get("persona_text"), str):
        values = _split_facts(turn["persona_text"])
    unique: dict[str, str] = {}
    for fact in values:
        if isinstance(fact, str) and fact.strip():
            unique.setdefault(_norm(fact), fact.strip())
    return list(unique.values())


def _new_facts(turn: dict[str, Any]) -> list[str]:
    summary = turn.get("persona_text")
    if not isinstance(summary, str) or not summary.strip():
        return []
    unique: dict[str, str] = {}
    for fact in _split_facts(summary):
        unique.setdefault(_norm(fact), fact)
    return list(unique.values())


def _speaker(turn: dict[str, Any], index: int, *, initial_dialog: bool = False) -> str:
    value = turn.get("id")
    if value not in {"bot_0", "bot_1"}:
        if initial_dialog and value is None:
            return f"bot_{index % 2}"
        raise ValueError(f"Unknown MSC speaker id at turn {index}: {value!r}")
    return value


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _utterances_by_speaker(turns: list[dict[str, Any]], *, initial_dialog: bool = False
                           ) -> dict[str, list[str]]:
    result = {"bot_0": [], "bot_1": []}
    for index, turn in enumerate(turns):
        text = turn.get("text", "").strip()
        if text:
            result[_speaker(turn, index, initial_dialog=initial_dialog)].append(text)
    return result


def _seed_facts(row: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Prior-session persona facts with their source timestamp."""
    result: dict[str, dict[str, dict[str, Any]]] = {"bot_0": {}, "bot_1": {}}
    initial = row.get("init_personachat", {})
    personas = initial.get("personas") or initial.get("init_personas") or []
    for speaker_index, speaker in enumerate(("bot_0", "bot_1")):
        if speaker_index < len(personas):
            for raw in personas[speaker_index]:
                if isinstance(raw, str):
                    for fact in _split_facts(raw):
                        result[speaker].setdefault(_norm(fact), {
                            "fact": fact, "source_session": 1, "source_turn": -1,
                        })
    return result


def make_split(root: Path, split: str, max_history_turns: int
               ) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    base = root / "msc_personasummary"
    session_rows: dict[int, list[dict[str, Any]]] = {}
    session_by_id: dict[int, dict[str, dict[str, Any]]] = {}
    raw_ids: set[str] = set()
    for session in (2, 3):
        source = base / f"session_{session}" / f"{split}.txt"
        session_rows[session] = _load(source) if source.exists() else []
        session_by_id[session] = {row["initial_data_id"]: row for row in session_rows[session]}
        raw_ids.update(row["initial_data_id"] for row in session_rows[session])

    examples: list[dict[str, Any]] = []
    stats = {"session_rows": 0, "positive_pairs": 0, "negative_pairs": 0,
             "skipped_no_prior_negative": 0, "unrepresented_new_fact": 0,
             "session3_missing_prior": 0}
    for session in (2, 3):
        for row in session_rows[session]:
            conversation_id = row["initial_data_id"]
            stats["session_rows"] += 1
            initial = row.get("init_personachat", {}).get("dialog", [])
            history = _utterances_by_speaker(initial, initial_dialog=True)
            known_facts = _seed_facts(row)

            if session == 3:
                prior = session_by_id[2].get(conversation_id)
                if prior is None:
                    stats["session3_missing_prior"] += 1
                else:
                    for speaker, utterances in _utterances_by_speaker(prior.get("dialog", [])).items():
                        history[speaker].extend(utterances)
                    for index, prior_turn in enumerate(prior.get("dialog", [])):
                        prior_speaker = _speaker(prior_turn, index)
                        for fact in _facts(prior_turn):
                            known_facts[prior_speaker][_norm(fact)] = {
                                "fact": fact, "source_session": 2, "source_turn": index,
                            }

            for index, turn in enumerate(row.get("dialog", [])):
                speaker = _speaker(turn, index)
                current_text = turn.get("text", "").strip()
                prior_history = " ".join(history[speaker][-max_history_turns:]).strip()
                previously_known_own = set(known_facts[speaker])
                new_facts = [fact for fact in _new_facts(turn)
                             if _norm(fact) not in previously_known_own]
                aggregate = _facts(turn)
                opposite = "bot_1" if speaker == "bot_0" else "bot_0"
                own_known = set(known_facts[speaker])
                negatives = [item for key, item in known_facts[opposite].items()
                             if key not in own_known]
                aggregate_text = " ".join(_norm(item) for item in aggregate)

                if new_facts:
                    if not negatives:
                        stats["skipped_no_prior_negative"] += len(new_facts)
                    elif not current_text:
                        stats["unrepresented_new_fact"] += len(new_facts)
                    else:
                        for fact_index, fact in enumerate(new_facts):
                            normalized = _norm(fact)
                            if normalized not in aggregate_text:
                                stats["unrepresented_new_fact"] += 1
                                continue
                            negative = negatives[fact_index % len(negatives)]
                            if not prior_history:
                                prior_history = "[no earlier turns]"
                            pair_id = hashlib.sha256(
                                f"{split}|{conversation_id}|{session}|{index}|{speaker}|{normalized}".encode()
                            ).hexdigest()[:20]
                            common = {
                                "pair_group_id": pair_id,
                                "conversation_id": conversation_id,
                                "session": session,
                                "turn_index": index,
                                "prior_history": prior_history,
                                "current_turn": current_text,
                            }
                            examples.append({"example_id": pair_id, **common,
                                "candidate": fact, "label": 1,
                                "candidate_source_session": session,
                                "candidate_source_turn": index})
                            examples.append({"example_id": pair_id + "n", **common,
                                "candidate": negative["fact"], "label": 0,
                                "candidate_source_session": negative["source_session"],
                                "candidate_source_turn": negative["source_turn"]})
                            stats["positive_pairs"] += 1
                            stats["negative_pairs"] += 1

                # Make the current turn and its annotation available only after this example.
                if current_text:
                    history[speaker].append(current_text)
                for fact in aggregate:
                    known_facts[speaker][_norm(fact)] = {
                        "fact": fact, "source_session": session, "source_turn": index,
                    }

    return examples, stats, raw_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--msc-root", type=Path, default=LOCAL_ROOT / "data/msc/extracted")
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "data/memory-attribution/msc")
    parser.add_argument("--max-history-turns", type=int, default=12)
    args = parser.parse_args()
    if args.max_history_turns < 1:
        parser.error("--max-history-turns must be positive")
    root = args.msc_root.resolve()
    if not (root / "msc/msc_personasummary").is_dir():
        raise SystemExit(f"MSC personasummary data not found under {root}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    all_stats: dict[str, dict[str, int]] = {}
    raw_split_ids: dict[str, set[str]] = {}
    for split in ("train", "valid", "test"):
        examples, stats, raw_ids = make_split(root / "msc", split, args.max_history_turns)
        raw_split_ids[split] = raw_ids
        target = output / f"{split}.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as file:
            for item in examples:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        all_stats[split] = stats

    overlaps = {
        f"{left}_{right}": raw_split_ids[left] & raw_split_ids[right]
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    }
    if any(overlaps.values()):
        raise SystemExit(f"Raw conversation leakage across official splits: "
                         f"{ {key: len(value) for key, value in overlaps.items()} }")

    pair_rows = {split: _load_jsonl(output / f"{split}.jsonl")
                 for split in ("train", "valid", "test")}
    integrity = True
    for split, rows in pair_rows.items():
        seen: set[str] = set()
        for row in rows:
            if row["example_id"] in seen:
                raise SystemExit(f"Duplicate example id in {split}: {row['example_id']}")
            seen.add(row["example_id"])
            source_time = (row["candidate_source_session"], row["candidate_source_turn"])
            current_time = (row["session"], row["turn_index"])
            if row["label"] == 0 and not source_time < current_time:
                raise SystemExit(f"Future or same-turn negative in {split}: {row['example_id']}")
            if row["label"] == 1 and source_time != current_time:
                raise SystemExit(f"Positive label not attached to current turn in {split}: {row['example_id']}")
        if len(rows) % 2:
            raise SystemExit(f"Unbalanced pair count in {split}")

    manifest = {
        "dataset": "Multi-Session Chat personasummary v0.1",
        "source": "https://parl.ai/projects/msc/",
        "archive_sha256": "e640e37cf4317cd09fc02a4cd57ef130a185f23635f4003b0cee341ffcb45e60",
        "split_unit": "initial_data_id / conversation, checked before filtering",
        "sessions": [2, 3],
        "max_prior_history_turns_per_speaker": args.max_history_turns,
        "input_contract": "prior_history excludes current_turn; current_turn is explicit same-time evidence; no future utterances or future facts are included",
        "negative_contract": "candidate belongs to the other speaker and was observed in an earlier session/turn",
        "counts": all_stats,
        "raw_conversation_counts": {split: len(ids) for split, ids in raw_split_ids.items()},
        "raw_split_overlaps": {name: len(values) for name, values in overlaps.items()},
        "integrity_checks_passed": integrity,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


if __name__ == "__main__":
    main()
