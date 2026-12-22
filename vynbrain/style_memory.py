"""Owner-isolated, text-free adaptation from repeated interaction corrections."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import sqlite3
from datetime import datetime, timedelta

from .clock import instant


_VALUES = {
    "concept.response_style": frozenset({"value.concise", "value.detailed"}),
    "concept.tone": frozenset({"value.warm", "value.direct"}),
}


@dataclass(frozen=True)
class StylePreference:
    dimension: str
    value: str
    repeated_interactions: int


class StyleMemory:
    """Learns only low-risk delivery style after three distinct feedback turns.

    It stores opaque turn IDs, optional conversation IDs, content hashes, values, and timestamps;
    no user message, transcript, biography, or inferred personality trait.
    """

    def __init__(self, db: sqlite3.Connection, minimum_interactions: int = 3,
                 window_days: int = 180):
        if type(minimum_interactions) is not int or not 2 <= minimum_interactions <= 10:
            raise ValueError("minimum interactions must be between 2 and 10")
        if type(window_days) is not int or not 30 <= window_days <= 730:
            raise ValueError("style evidence window must be between 30 and 730 days")
        self.db = db
        self.db.row_factory = sqlite3.Row
        self.minimum_interactions = minimum_interactions
        self.window_days = window_days
        db.executescript("""
          CREATE TABLE IF NOT EXISTS style_observations(
            owner TEXT NOT NULL, interaction_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
            dimension TEXT NOT NULL,
            value TEXT NOT NULL, evidence_hash TEXT NOT NULL, observed_at TEXT NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('active','conflict')),
            PRIMARY KEY(owner,interaction_id,dimension));
          CREATE INDEX IF NOT EXISTS style_observations_recall
            ON style_observations(owner,dimension,observed_at,state);
        """)

    def observe(self, *, owner: str, conversation_id: str | None, signals,
                interaction_id: str, content_hash: str, observed_at: str) -> int:
        if not owner or (conversation_id is not None and (not conversation_id or len(conversation_id) > 128)):
            raise ValueError("owner and a bounded optional conversation ID are required")
        if not isinstance(interaction_id, str) or not interaction_id or len(interaction_id) > 128:
            raise ValueError("interaction_id must be a bounded turn identifier")
        if len(content_hash) != 64 or any(char not in "0123456789abcdef" for char in content_hash.lower()):
            raise ValueError("content_hash must be SHA-256 hex")
        timestamp = instant(observed_at)
        accepted = 0
        for signal in signals:
            if getattr(signal, "source_kind", None) != "interaction_feedback":
                continue
            if signal.concept_id not in _VALUES or signal.value_id not in _VALUES[signal.concept_id]:
                continue
            with self.db:
                row = self.db.execute(
                    "SELECT value,evidence_hash FROM style_observations WHERE owner=? AND interaction_id=? AND dimension=?",
                    (owner, interaction_id, signal.concept_id),
                ).fetchone()
                if row is None:
                    self.db.execute("INSERT INTO style_observations VALUES(?,?,?,?,?,?,?,'active')",
                                    (owner, interaction_id, conversation_id or "", signal.concept_id,
                                     signal.value_id, content_hash, timestamp))
                    accepted += 1
                elif row[0] != signal.value_id:
                    self.db.execute("UPDATE style_observations SET state='conflict' WHERE owner=? AND interaction_id=? AND dimension=?",
                                    (owner, interaction_id, signal.concept_id))
        return accepted

    def recall(self, owner: str, at: str) -> tuple[StylePreference, ...]:
        now = datetime.fromisoformat(instant(at))
        since = instant((now - timedelta(days=self.window_days)).isoformat())
        rows = self.db.execute(
            """SELECT dimension,value,count(DISTINCT interaction_id) AS n
               FROM style_observations
               WHERE owner=? AND state='active' AND observed_at>=? AND observed_at<=?
               GROUP BY dimension,value ORDER BY dimension,value""",
            (owner, since, instant(at)),
        )
        counts: dict[str, dict[str, int]] = {}
        for row in rows:
            counts.setdefault(row["dimension"], {})[row["value"]] = int(row["n"])
        result = []
        for dimension, values in sorted(counts.items()):
            ranked = sorted(values.items(), key=lambda item: (-item[1], item[0]))
            if not ranked or ranked[0][1] < self.minimum_interactions:
                continue
            runner_up = ranked[1][1] if len(ranked) > 1 else 0
            if ranked[0][1] - runner_up < 2:
                continue
            result.append(StylePreference(dimension, ranked[0][0], ranked[0][1]))
        return tuple(result)

    def fingerprint(self, owner: str) -> str:
        rows = self.db.execute(
            "SELECT interaction_id,conversation_id,dimension,value,evidence_hash,observed_at,state FROM style_observations WHERE owner=? ORDER BY interaction_id,dimension",
            (owner,),
        )
        digest = hashlib.sha256()
        for row in rows:
            digest.update("\0".join(str(item) for item in row).encode("utf-8"))
        return digest.hexdigest()
