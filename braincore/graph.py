"""Typed, owner-partitioned associative graph for the Brain laboratory.

Long-form source language belongs in an evidence store owned by its source.
This module persists canonical nodes, typed relations, time, confidence and
opaque evidence references; retrieval returns triples rather than prose.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import sqlite3
from typing import Iterable, Protocol, Sequence

from .clock import instant


NODE_KINDS = frozenset({
    "user", "concept", "entity", "episode", "goal", "preference",
    "constraint", "state", "evidence", "event", "time", "action",
})
PREDICATES = frozenset({
    "prefers", "avoids", "requires", "has_goal", "uses", "about",
    "in_state", "supports", "contradicts", "supersedes", "related",
    "named_as", "works_on",
})
SHARED_OWNER = "shared.read_only"
SHARED_NODES: dict[str, tuple[str, str]] = {}
SHARED_FACTS: frozenset[tuple[str, str, str, str]] = frozenset()
EDGE_STATES = frozenset({"candidate", "confirmed", "retracted"})
_ATOM = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")


class ConceptEncoder(Protocol):
    def encode_query(self, text: str) -> Sequence[float]: ...

    def encode_passages(self, texts: Sequence[str]) -> list[Sequence[float]]: ...


@dataclass(frozen=True)
class ConceptHit:
    node_id: str
    score: float


class ConceptPerceiver:
    """Map a message to ontology anchors using a local, non-generative encoder.

    It only proposes concept nodes. Identity, authorization, truth and memory
    contents are still decided by the graph and its trusted caller.
    """

    def __init__(
        self, encoder: ConceptEncoder, concepts: dict[str, str | Sequence[str]],
        min_score: float = 0.30,
    ) -> None:
        if not concepts or any(not _ATOM.fullmatch(key) for key in concepts):
            raise ValueError("concept catalog requires opaque node IDs")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        self.encoder = encoder
        self.min_score = min_score
        self._ids = tuple(sorted(concepts))
        phrases = {
            key: (value,) if isinstance(value, str) else tuple(value)
            for key, value in concepts.items()
        }
        if any(not variants or any(not isinstance(item, str) or not item.strip() for item in variants)
               for variants in phrases.values()):
            raise ValueError("each concept needs one or more non-empty descriptions")
        flat = [(key, phrase) for key in self._ids for phrase in phrases[key]]
        encoded = encoder.encode_passages([phrase for _, phrase in flat])
        grouped: dict[str, list[Sequence[float]]] = {key: [] for key in self._ids}
        for (key, _), vector in zip(flat, encoded):
            grouped[key].append(vector)
        self._vectors = {key: tuple(vectors) for key, vectors in grouped.items()}

    def perceive(self, message: str, limit: int = 4) -> tuple[ConceptHit, ...]:
        if not isinstance(message, str) or not message.strip():
            return ()
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        return self._rank(self.encoder.encode_query(message), limit)

    def _rank(self, query: Sequence[float], limit: int) -> tuple[ConceptHit, ...]:
        scored = [
            (node_id, max(0.0, max(self._cosine(query, vector) for vector in self._vectors[node_id])))
            for node_id in self._ids
        ]
        return tuple(
            ConceptHit(node_id, score)
            for node_id, score in sorted(scored, key=lambda item: (-item[1], item[0]))
            if score >= self.min_score
        )[:limit]

    def perceive_segments(
        self, message: str, per_segment_limit: int = 4, total_limit: int = 8,
        ambiguity_margin: float = 0.015,
    ) -> tuple[ConceptHit, ...]:
        """Attend to sentence-sized cues independently in long/multi-intent input."""
        if not isinstance(message, str) or not message.strip():
            return ()
        if type(per_segment_limit) is not int or per_segment_limit < 1:
            raise ValueError("per_segment_limit must be positive")
        if type(total_limit) is not int or total_limit < 1:
            raise ValueError("total_limit must be positive")
        if not 0 <= ambiguity_margin <= 1:
            raise ValueError("ambiguity_margin must be between 0 and 1")
        segments = [part.strip() for part in re.split(r"[.!?;\n]+", message) if part.strip()]
        if not segments:
            return ()
        batch_encoder = getattr(self.encoder, "encode_queries", None)
        if callable(batch_encoder):
            query_vectors = list(batch_encoder(segments))
            if len(query_vectors) != len(segments):
                raise ValueError("batch encoder returned a different number of query vectors")
        else:
            query_vectors = [self.encoder.encode_query(segment) for segment in segments]
        best: dict[str, float] = {}
        for query_vector in query_vectors:
            hits = self._rank(query_vector, len(self._ids))
            if not hits:
                continue
            ceiling = hits[0].score - ambiguity_margin
            accepted = 0
            for hit in hits:
                if hit.score < ceiling:
                    break
                best[hit.node_id] = max(best.get(hit.node_id, 0.0), hit.score)
                accepted += 1
                if accepted >= per_segment_limit:
                    break
        return tuple(
            ConceptHit(node_id, score)
            for node_id, score in sorted(best.items(), key=lambda item: (-item[1], item[0]))
        )[:total_limit]

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        dot = sum(float(a) * float(b) for a, b in zip(left, right))
        left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
        right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)


@dataclass(frozen=True)
class GraphScope:
    owner: str
    node_kinds: frozenset[str] = NODE_KINDS

    def __post_init__(self):
        if not _ATOM.fullmatch(self.owner):
            raise ValueError("owner must be an opaque identifier")
        if not self.node_kinds <= NODE_KINDS:
            raise ValueError("unknown node kind in scope")


@dataclass(frozen=True)
class GraphCue:
    seed_nodes: tuple[str, ...]
    at: str
    predicates: frozenset[str] = frozenset()
    max_hops: int = 2

    def __post_init__(self):
        object.__setattr__(self, "at", instant(self.at))
        if not self.seed_nodes or any(not _ATOM.fullmatch(node) for node in self.seed_nodes):
            raise ValueError("at least one opaque seed node is required")
        if not self.predicates <= PREDICATES:
            raise ValueError("unknown predicate in cue")
        if type(self.max_hops) is not int or not 0 <= self.max_hops <= 8:
            raise ValueError("max_hops must be between 0 and 8")


@dataclass(frozen=True)
class GraphBudget:
    edges: int = 12
    hops: int = 2

    def __post_init__(self):
        if type(self.edges) is not int or self.edges < 0:
            raise ValueError("edges budget must be non-negative")
        if type(self.hops) is not int or not 0 <= self.hops <= 8:
            raise ValueError("hops budget must be between 0 and 8")


@dataclass(frozen=True)
class GraphFact:
    id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    observed_at: str
    evidence_ref: str
    activation: float
    subject_label: str | None = None
    object_label: str | None = None


@dataclass(frozen=True)
class GraphCandidate:
    subject: str
    predicate: str
    object: str
    distinct_evidence: int
    mean_signal_confidence: float
    eligible_for_user_confirmation: bool


@dataclass(frozen=True)
class GraphPacket:
    status: str
    facts: tuple[GraphFact, ...]
    nodes_visited: int
    edges_examined: int
    trace: tuple[str, ...]

    def as_payload(self) -> dict:
        """Return a compact graph payload; no natural-language memory text."""
        return {
            "status": self.status,
            "facts": [
                {
                    "s": fact.subject,
                    "p": fact.predicate,
                    "o": fact.object,
                    "c": round(fact.confidence, 4),
                    "e": fact.evidence_ref,
                }
                for fact in self.facts
            ],
        }

    def to_compact_json(self) -> str:
        return json.dumps(self.as_payload(), ensure_ascii=True, separators=(",", ":"))

    def as_semantic_payload(self) -> dict:
        """Expose only bounded node labels needed to interpret the triples."""
        return {
            "schema": "brain-triples-v1",
            "status": self.status,
            "facts": [
                {
                    "s": fact.subject_label or fact.subject,
                    "p": fact.predicate,
                    "o": fact.object_label or fact.object,
                    "c": round(fact.confidence, 4),
                    "e": fact.evidence_ref,
                }
                for fact in self.facts
            ],
        }

    def to_semantic_json(self) -> str:
        return json.dumps(self.as_semantic_payload(), ensure_ascii=True, separators=(",", ":"))


class CognitiveGraph:
    """SQLite-backed typed graph; every query is owner and time partitioned."""

    def __init__(self, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self._frozen_owners: set[str] = set()
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS graph_nodes(
            owner TEXT NOT NULL, id TEXT NOT NULL, kind TEXT NOT NULL, label TEXT,
            PRIMARY KEY(owner,id));
        CREATE TABLE IF NOT EXISTS graph_edges(
            owner TEXT NOT NULL, id TEXT NOT NULL, subject TEXT NOT NULL,
            predicate TEXT NOT NULL, object TEXT NOT NULL,
            confidence REAL NOT NULL, observed_at TEXT NOT NULL,
            valid_from TEXT NOT NULL, valid_until TEXT,
            state TEXT NOT NULL, evidence_ref TEXT NOT NULL,
            PRIMARY KEY(owner,id),
            FOREIGN KEY(owner,subject) REFERENCES graph_nodes(owner,id),
            FOREIGN KEY(owner,object) REFERENCES graph_nodes(owner,id));
        CREATE TABLE IF NOT EXISTS graph_frozen_owners(owner TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS graph_installing_owners(owner TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS graph_reserved_owners(owner TEXT PRIMARY KEY);
        """)
        if self.db.execute(
            "SELECT 1 FROM graph_reserved_owners WHERE owner=?", (SHARED_OWNER,),
        ).fetchone() is None:
            self.db.execute(
                "INSERT INTO graph_reserved_owners(owner) VALUES(?)", (SHARED_OWNER,),
            )
        self.db.executescript("""
        CREATE TRIGGER IF NOT EXISTS graph_nodes_frozen_insert
            BEFORE INSERT ON graph_nodes
            WHEN EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=NEW.owner)
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=NEW.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=NEW.owner))
            BEGIN SELECT RAISE(ABORT,'graph owner is read-only'); END;
        CREATE TRIGGER IF NOT EXISTS graph_nodes_frozen_update
            BEFORE UPDATE ON graph_nodes
            WHEN EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=OLD.owner)
              OR EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=NEW.owner)
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=OLD.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=OLD.owner))
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=NEW.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=NEW.owner))
            BEGIN SELECT RAISE(ABORT,'graph owner is read-only'); END;
        CREATE TRIGGER IF NOT EXISTS graph_nodes_frozen_delete
            BEFORE DELETE ON graph_nodes
            WHEN EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=OLD.owner)
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=OLD.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=OLD.owner))
            BEGIN SELECT RAISE(ABORT,'graph owner is read-only'); END;
        CREATE TRIGGER IF NOT EXISTS graph_edges_frozen_insert
            BEFORE INSERT ON graph_edges
            WHEN EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=NEW.owner)
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=NEW.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=NEW.owner))
            BEGIN SELECT RAISE(ABORT,'graph owner is read-only'); END;
        CREATE TRIGGER IF NOT EXISTS graph_edges_frozen_update
            BEFORE UPDATE ON graph_edges
            WHEN EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=OLD.owner)
              OR EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=NEW.owner)
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=OLD.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=OLD.owner))
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=NEW.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=NEW.owner))
            BEGIN SELECT RAISE(ABORT,'graph owner is read-only'); END;
        CREATE TRIGGER IF NOT EXISTS graph_edges_frozen_delete
            BEFORE DELETE ON graph_edges
            WHEN EXISTS(SELECT 1 FROM graph_frozen_owners WHERE owner=OLD.owner)
              OR (EXISTS(SELECT 1 FROM graph_reserved_owners WHERE owner=OLD.owner)
                  AND NOT EXISTS(
                    SELECT 1 FROM graph_installing_owners WHERE owner=OLD.owner))
            BEGIN SELECT RAISE(ABORT,'graph owner is read-only'); END;
        CREATE TRIGGER IF NOT EXISTS graph_frozen_owner_update
            BEFORE UPDATE ON graph_frozen_owners
            BEGIN SELECT RAISE(ABORT,'frozen owner registry is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS graph_frozen_owner_delete
            BEFORE DELETE ON graph_frozen_owners
            BEGIN SELECT RAISE(ABORT,'frozen owner registry is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS graph_reserved_owner_insert
            BEFORE INSERT ON graph_reserved_owners
            BEGIN SELECT RAISE(ABORT,'reserved owner registry is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS graph_reserved_owner_update
            BEFORE UPDATE ON graph_reserved_owners
            BEGIN SELECT RAISE(ABORT,'reserved owner registry is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS graph_reserved_owner_delete
            BEFORE DELETE ON graph_reserved_owners
            BEGIN SELECT RAISE(ABORT,'reserved owner registry is immutable'); END;
        CREATE INDEX IF NOT EXISTS graph_edges_subject_time
            ON graph_edges(owner,subject,state,valid_from,valid_until);
        CREATE INDEX IF NOT EXISTS graph_edges_object_time
            ON graph_edges(owner,object,state,valid_from,valid_until);
        CREATE INDEX IF NOT EXISTS graph_edges_predicate
            ON graph_edges(owner,predicate,state);
        """)
        node_columns = {row["name"] for row in self.db.execute("PRAGMA table_info(graph_nodes)")}
        if "label" not in node_columns:
            self.db.execute("ALTER TABLE graph_nodes ADD COLUMN label TEXT")

    def add_node(self, owner: str, node_id: str, kind: str, label: str | None = None) -> None:
        self._identity(owner, node_id)
        self._assert_owner_mutable(owner)
        if kind not in NODE_KINDS:
            raise ValueError("unknown node kind")
        clean_label = self._node_label(label)
        with self.db:
            self.db.execute("INSERT INTO graph_nodes(owner,id,kind,label) VALUES(?,?,?,?)",
                            (owner, node_id, kind, clean_label))

    def ensure_node(self, owner: str, node_id: str, kind: str, label: str | None = None) -> None:
        """Create a typed node or attach its first short label without changing identity."""
        self._identity(owner, node_id)
        self._assert_owner_mutable(owner)
        if kind not in NODE_KINDS:
            raise ValueError("unknown node kind")
        clean_label = self._node_label(label)
        with self.db:
            row = self.db.execute(
                "SELECT kind,label FROM graph_nodes WHERE owner=? AND id=?", (owner, node_id),
            ).fetchone()
            if row is None:
                self.db.execute("INSERT INTO graph_nodes(owner,id,kind,label) VALUES(?,?,?,?)",
                                (owner, node_id, kind, clean_label))
                return
            if row["kind"] != kind:
                raise ValueError("node kind cannot change")
            if clean_label and row["label"] not in (None, clean_label):
                raise ValueError("node label cannot change after assignment")
            if clean_label and row["label"] is None:
                self.db.execute("UPDATE graph_nodes SET label=? WHERE owner=? AND id=?",
                                (clean_label, owner, node_id))

    def add_fact(
        self, owner: str, edge_id: str, subject: str, predicate: str, object: str,
        evidence_ref: str, observed_at: str, confidence: float = 1.0,
        valid_from: str | None = None, valid_until: str | None = None,
        state: str = "confirmed",
    ) -> None:
        for value in (owner, edge_id, subject, object, evidence_ref):
            self._identity(owner, value)
        self._assert_owner_mutable(owner)
        if predicate not in PREDICATES:
            raise ValueError("unknown predicate")
        if state not in EDGE_STATES:
            raise ValueError("unknown edge state")
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        observed = instant(observed_at)
        start = instant(valid_from) if valid_from else observed
        end = instant(valid_until) if valid_until else None
        if end is not None and end <= start:
            raise ValueError("valid_until must follow valid_from")
        with self.db:
            self.db.execute(
                "INSERT INTO graph_edges VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (owner, edge_id, subject, predicate, object, float(confidence),
                 observed, start, end, state, evidence_ref),
            )

    def retract(self, owner: str, edge_id: str, at: str) -> None:
        """Close a fact's validity interval while preserving its provenance."""
        self._assert_owner_mutable(owner)
        timestamp = instant(at)
        with self.db:
            row = self.db.execute(
                "SELECT valid_from,state FROM graph_edges WHERE owner=? AND id=?",
                (owner, edge_id),
            ).fetchone()
            if row is None:
                raise KeyError(edge_id)
            if row["state"] != "confirmed" or timestamp <= row["valid_from"]:
                raise ValueError("only confirmed facts can be retracted after becoming valid")
            self.db.execute(
                "UPDATE graph_edges SET state='retracted',valid_until=? WHERE owner=? AND id=?",
                (timestamp, owner, edge_id),
            )

    def candidate_belief(
        self, owner: str, subject: str, predicate: str, object: str, asof: str,
        minimum_evidence: int = 3,
    ) -> GraphCandidate:
        """Summarize repeated candidate signals without promoting them to memory."""
        for value in (owner, subject, object):
            self._identity(owner, value)
        if predicate not in PREDICATES:
            raise ValueError("unknown predicate")
        if type(minimum_evidence) is not int or minimum_evidence < 1:
            raise ValueError("minimum_evidence must be positive")
        timestamp = instant(asof)
        rows = self.db.execute(
            """SELECT evidence_ref,confidence FROM graph_edges
               WHERE owner=? AND subject=? AND predicate=? AND object=?
                 AND state='candidate' AND valid_from<=?
                 AND (valid_until IS NULL OR valid_until>?)""",
            (owner, subject, predicate, object, timestamp, timestamp),
        )
        independent = {}
        for row in rows:
            independent.setdefault(row["evidence_ref"], float(row["confidence"]))
        count = len(independent)
        return GraphCandidate(
            subject, predicate, object, count,
            sum(independent.values()) / count if count else 0.0,
            count >= minimum_evidence,
        )

    def confirm_candidate(
        self, owner: str, edge_id: str, subject: str, predicate: str, object: str,
        confirmation_ref: str, confirmed_at: str, explicitly_confirmed: bool,
        minimum_evidence: int = 3,
    ) -> None:
        """Commit a learned user profile relation only after explicit approval."""
        self._assert_owner_mutable(owner)
        if explicitly_confirmed is not True:
            raise PermissionError("explicit user confirmation is required")
        belief = self.candidate_belief(
            owner, subject, predicate, object, confirmed_at, minimum_evidence,
        )
        if not belief.eligible_for_user_confirmation:
            raise ValueError("candidate has insufficient distinct evidence")
        self.add_fact(
            owner, edge_id, subject, predicate, object, confirmation_ref,
            confirmed_at, confidence=belief.mean_signal_confidence,
            valid_from=confirmed_at, state="confirmed",
        )

    def recall(
        self, scope: GraphScope, cue: GraphCue,
        budget: GraphBudget = GraphBudget(),
    ) -> GraphPacket:
        if not set(cue.seed_nodes):
            raise ValueError("empty cue")
        seeds = self._visible_nodes(scope, cue.seed_nodes)
        if not seeds:
            return GraphPacket("abstain", (), 0, 0, ("authorize", "activate", "abstain"))

        activation = {node: 1.0 for node in seeds}
        visited_edges: dict[str, tuple[sqlite3.Row, float]] = {}
        examined = 0
        max_hops = min(cue.max_hops, budget.hops)
        traversal_predicates = cue.predicates | frozenset({"related", "about", "supports", "contradicts", "supersedes"})
        frontier = set(seeds)
        for hop in range(max_hops):
            remaining = budget.edges - len(visited_edges)
            if not frontier or remaining <= 0:
                break
            queried = self._edges_touching(
                scope, frontier, cue.at, remaining + len(visited_edges),
                traversal_predicates, cue.predicates,
            )
            examined += len(queried)
            rows = [row for row in queried if row["id"] not in visited_edges][:remaining]
            next_frontier = set()
            for row in rows:
                if cue.predicates and row["predicate"] not in cue.predicates:
                    # Keep traversal possible through typed relations, but only
                    # emit requested predicate types to the downstream reader.
                    pass
                left, right = row["subject"], row["object"]
                prior = max(activation.get(left, 0.0), activation.get(right, 0.0))
                score = prior * float(row["confidence"]) * (0.72 ** hop)
                visited_edges[row["id"]] = (row, score)
                neighbor = right if left in frontier else left
                if neighbor not in activation:
                    activation[neighbor] = score
                    next_frontier.add(neighbor)
            frontier = next_frontier

        ranked = sorted(
            (
                (row, score) for row, score in visited_edges.values()
                if not cue.predicates or row["predicate"] in cue.predicates
            ),
            key=lambda pair: (-pair[1], pair[0]["id"]),
        )[:budget.edges]
        facts = tuple(
            GraphFact(
                id=row["id"], subject=row["subject"], predicate=row["predicate"],
                object=row["object"], confidence=float(row["confidence"]),
                observed_at=row["observed_at"], evidence_ref=row["evidence_ref"],
                activation=score, subject_label=row["subject_label"],
                object_label=row["object_label"],
            )
            for row, score in ranked
        )
        return GraphPacket(
            "evidence" if facts else "abstain", facts, len(activation), examined,
            ("authorize_owner", "activate_seed_nodes", "spread_activation", "temporal_filter", "pack_triples"),
        )

    def counts(self) -> dict[str, int]:
        return {
            "nodes": self.db.execute("SELECT count(*) FROM graph_nodes").fetchone()[0],
            "edges": self.db.execute("SELECT count(*) FROM graph_edges").fetchone()[0],
        }

    def freeze_owner(self, owner: str) -> None:
        """Persistently block SQL mutations for one owner on this database."""
        self._identity(owner, owner)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO graph_frozen_owners(owner) VALUES(?)", (owner,))
        self._frozen_owners.add(owner)

    def owner_is_frozen(self, owner: str) -> bool:
        if owner in self._frozen_owners:
            return True
        exists = self.db.execute(
            "SELECT 1 FROM graph_frozen_owners WHERE owner=?", (owner,),
        ).fetchone()
        return exists is not None

    def _install_shared_memory(
        self, nodes: dict[str, tuple[str, str]], facts: set[tuple[str, str, str, str]],
        evidence_ref: str, observed_at: str,
    ) -> None:
        """Install the versioned empty shared namespace, then lock it in SQLite."""
        if nodes != SHARED_NODES or facts != set(SHARED_FACTS):
            raise PermissionError("shared namespace does not match the empty contract")
        if self.owner_is_frozen(SHARED_OWNER):
            raise PermissionError("shared memory is already installed")
        if self.db.execute(
            "SELECT 1 FROM graph_nodes WHERE owner=? UNION SELECT 1 FROM graph_edges WHERE owner=?",
            (SHARED_OWNER, SHARED_OWNER),
        ).fetchone():
            raise PermissionError("shared namespace is not empty")
        observed = instant(observed_at)
        with self.db:
            self.db.execute("INSERT INTO graph_installing_owners(owner) VALUES(?)", (SHARED_OWNER,))
            for node_id, (kind, label) in nodes.items():
                self.db.execute(
                    "INSERT INTO graph_nodes(owner,id,kind,label) VALUES(?,?,?,?)",
                    (SHARED_OWNER, node_id, kind, label),
                )
            for edge_id, subject, predicate, obj in facts:
                self.db.execute(
                    "INSERT INTO graph_edges VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (SHARED_OWNER, edge_id, subject, predicate, obj, 1.0,
                     observed, observed, None, "confirmed", evidence_ref),
                )
            self.db.execute(
                "INSERT INTO graph_frozen_owners(owner) VALUES(?)", (SHARED_OWNER,),
            )
            self.db.execute("DELETE FROM graph_installing_owners WHERE owner=?", (SHARED_OWNER,))
        self._frozen_owners.add(SHARED_OWNER)

    def _assert_owner_mutable(self, owner: str) -> None:
        if owner == SHARED_OWNER or self.owner_is_frozen(owner):
            raise PermissionError("this graph owner is read-only")

    def _visible_nodes(self, scope: GraphScope, node_ids: Iterable[str]) -> set[str]:
        ids = sorted(set(node_ids))
        marks = ",".join("?" for _ in ids)
        kinds = sorted(scope.node_kinds)
        kind_marks = ",".join("?" for _ in kinds)
        rows = self.db.execute(
            f"SELECT id FROM graph_nodes WHERE owner=? AND id IN ({marks}) AND kind IN ({kind_marks})",
            (scope.owner, *ids, *kinds),
        )
        return {row["id"] for row in rows}

    def _edges_touching(
        self, scope: GraphScope, node_ids: set[str], at: str, limit: int,
        traversal_predicates: frozenset[str], answer_predicates: frozenset[str],
    ):
        ids = sorted(node_ids)
        marks = ",".join("?" for _ in ids)
        traverse_marks = ",".join("?" for _ in traversal_predicates)
        answer_marks = ",".join("?" for _ in answer_predicates) or "NULL"
        return list(self.db.execute(
            f"""SELECT e.*,s.label AS subject_label,o.label AS object_label
            FROM graph_edges e
            JOIN graph_nodes s ON s.owner=e.owner AND s.id=e.subject
            JOIN graph_nodes o ON o.owner=e.owner AND o.id=e.object
            WHERE e.owner=? AND e.state IN ('confirmed','retracted')
              AND e.valid_from<=? AND (e.valid_until IS NULL OR e.valid_until>?)
              AND s.kind IN ({','.join('?' for _ in scope.node_kinds)})
              AND o.kind IN ({','.join('?' for _ in scope.node_kinds)})
              AND e.predicate IN ({traverse_marks})
              AND (e.subject IN ({marks}) OR e.object IN ({marks}))
            ORDER BY CASE WHEN e.predicate IN ({answer_marks}) THEN 0 ELSE 1 END,
                     e.confidence DESC,e.id LIMIT ?""",
            (scope.owner, at, at, *sorted(scope.node_kinds), *sorted(scope.node_kinds),
             *sorted(traversal_predicates), *ids, *ids, *sorted(answer_predicates), limit),
        ))

    @staticmethod
    def _identity(owner: str, value: str) -> None:
        if not isinstance(value, str) or not _ATOM.fullmatch(value):
            raise ValueError("graph values must be opaque machine identifiers, not prose")
        if value != owner and not _ATOM.fullmatch(owner):
            raise ValueError("owner must be an opaque identifier")

    @staticmethod
    def _node_label(label: str | None) -> str | None:
        if label is None:
            return None
        if not isinstance(label, str):
            raise ValueError("node label must be a short semantic value")
        if "\n" in label or "\r" in label:
            raise ValueError("node label must be a short, single-line semantic value")
        clean = " ".join(label.split())
        if (not clean or len(clean) > 96 or len(clean.split()) > 10
                or any(char in clean for char in "!?;")
                or clean.endswith(".")
                or re.search(r"\b(?:i|eu|meu|minha|prefiro|gosto|quero|because|should|would)\b", clean, re.I)):
            raise ValueError("node label must be a short, single-line semantic value")
        return clean
