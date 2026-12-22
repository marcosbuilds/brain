"""Separate immutable Vyn-wide identity from owner-scoped personal memory."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .clock import instant
from .graph import (
    CognitiveGraph, GraphBudget, GraphCue, GraphPacket, GraphScope,
    VYN_UNIVERSAL_FACTS, VYN_UNIVERSAL_NODES, VYN_UNIVERSAL_OWNER,
)


UNIVERSAL_OWNER = VYN_UNIVERSAL_OWNER
UNIVERSAL_SCHEMA = "vyn-universal-memory-v1"
UNIVERSAL_FACTS = VYN_UNIVERSAL_FACTS
UNIVERSAL_NODES = VYN_UNIVERSAL_NODES
UNIVERSAL_NODE_IDS = frozenset(UNIVERSAL_NODES)


class UniversalMemoryError(ValueError):
    """The shared manifest or its stored graph differs from the allowlist."""


class UniversalMemory:
    """Read-only, allowlisted facts that are shared across Vyn instances.

    This class deliberately exposes no write method. It can seed an empty
    dedicated graph from the checked-in manifest, then verifies the exact
    allowed fact set on every packet request. User-scoped writes stay in the
    separate graph owned by ``BrainGate``.
    """

    def __init__(self, graph: CognitiveGraph, manifest_path: str | Path) -> None:
        self._graph = graph
        self._manifest_path = Path(manifest_path)
        self._load_and_seed()

    @classmethod
    def from_manifest(
        cls, graph: CognitiveGraph, manifest_path: str | Path,
    ) -> "UniversalMemory":
        return cls(graph, manifest_path)

    @property
    def owner(self) -> str:
        return UNIVERSAL_OWNER

    @property
    def graph(self) -> CognitiveGraph:
        """The dedicated graph backing this immutable namespace."""
        return self._graph

    @staticmethod
    def _parse(path: Path) -> tuple[dict[str, tuple[str, str]], set[tuple[str, str, str, str]]]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise UniversalMemoryError("universal manifest cannot be read") from exc
        if not isinstance(data, dict) or data.get("schema") != UNIVERSAL_SCHEMA or data.get("version") != 1:
            raise UniversalMemoryError("unsupported universal manifest version")

        nodes: dict[str, tuple[str, str]] = {}
        for item in data.get("nodes", []):
            if not isinstance(item, dict) or set(item) != {"id", "kind", "label"}:
                raise UniversalMemoryError("universal node does not match the typed schema")
            node_id, kind, label = item["id"], item["kind"], item["label"]
            if node_id in nodes or not isinstance(label, str) or len(label) > 32:
                raise UniversalMemoryError("universal node is duplicated or has an invalid label")
            nodes[node_id] = (kind, label)

        facts: set[tuple[str, str, str, str]] = set()
        for item in data.get("facts", []):
            if not isinstance(item, dict) or set(item) != {"id", "subject", "predicate", "object"}:
                raise UniversalMemoryError("universal fact does not match the typed schema")
            fact = (item["id"], item["subject"], item["predicate"], item["object"])
            if fact in facts:
                raise UniversalMemoryError("universal fact is duplicated")
            facts.add(fact)

        if nodes != UNIVERSAL_NODES or facts != set(UNIVERSAL_FACTS):
            raise UniversalMemoryError("universal manifest contains facts outside the approved identity and project")
        return nodes, facts

    def _load_and_seed(self) -> None:
        nodes, facts = self._parse(self._manifest_path)
        existing_nodes = {
            row[0]: (row[1], row[2])
            for row in self._graph.db.execute(
                "SELECT id,kind,label FROM graph_nodes WHERE owner=?", (UNIVERSAL_OWNER,),
            )
        }
        existing_facts = {
            (row[0], row[1], row[2], row[3])
            for row in self._graph.db.execute(
                "SELECT id,subject,predicate,object FROM graph_edges WHERE owner=?", (UNIVERSAL_OWNER,),
            )
        }
        if not existing_nodes and not existing_facts:
            self._graph._install_vyn_universal_memory(
                nodes, facts, "src.universal.vyn.v1", "2026-12-15T00:00:00Z",
            )
        self._verify_stored_graph(nodes, facts)
        if not self._graph.owner_is_frozen(UNIVERSAL_OWNER):
            self._graph.freeze_owner(UNIVERSAL_OWNER)

    def _verify_stored_graph(
        self, nodes: dict[str, tuple[str, str]], facts: set[tuple[str, str, str, str]],
    ) -> None:
        owners = {
            row[0] for row in self._graph.db.execute(
                "SELECT owner FROM graph_nodes UNION SELECT owner FROM graph_edges",
            )
        }
        if owners - {UNIVERSAL_OWNER}:
            raise UniversalMemoryError("universal graph database contains another memory owner")
        stored_nodes = {
            row[0]: (row[1], row[2])
            for row in self._graph.db.execute(
                "SELECT id,kind,label FROM graph_nodes WHERE owner=?", (UNIVERSAL_OWNER,),
            )
        }
        stored_facts = {
            tuple(row)
            for row in self._graph.db.execute(
                """SELECT id,subject,predicate,object,confidence,observed_at,valid_from,
                          valid_until,state,evidence_ref
                   FROM graph_edges WHERE owner=?""", (UNIVERSAL_OWNER,),
            )
        }
        canonical_timestamp = instant("2026-12-15T00:00:00Z")
        expected_facts = {
            (edge_id, subject, predicate, obj, 1.0, canonical_timestamp,
             canonical_timestamp, None, "confirmed", "src.universal.vyn.v1")
            for edge_id, subject, predicate, obj in facts
        }
        if stored_nodes != nodes or stored_facts != expected_facts:
            raise UniversalMemoryError("stored universal graph differs from the immutable manifest")

    def packet(self, requested_at: str) -> GraphPacket:
        nodes, facts = self._parse(self._manifest_path)
        self._verify_stored_graph(nodes, facts)
        if not self._graph.owner_is_frozen(UNIVERSAL_OWNER):
            raise UniversalMemoryError("universal graph lost its read-only lock")
        timestamp = instant(requested_at)
        packet = self._graph.recall(
            GraphScope(UNIVERSAL_OWNER),
            GraphCue(
                ("concept.self_identity",), timestamp,
                frozenset({"named_as", "works_on"}), max_hops=2,
            ),
            GraphBudget(edges=2, hops=2),
        )
        actual = {(fact.id, fact.subject, fact.predicate, fact.object) for fact in packet.facts}
        if packet.status != "evidence" or actual != set(UNIVERSAL_FACTS):
            raise UniversalMemoryError("universal packet failed its closed-set verification")
        return packet

    @staticmethod
    def presentation_policy() -> str:
        return (
            "Política universal: ao falar de si, diga somente que é Vyn e trabalha na AIvyn; não se descreva como IA, "
            "chatbot ou humana. Não se apresente espontaneamente; a uma saudação, responda apenas à saudação. "
            "Não invente fatos."
        )


def scoped_memory_payload(universal: GraphPacket, personal: GraphPacket) -> str:
    """Serialize the two namespaces with explicit scope labels for the reader."""
    if any(fact.subject in UNIVERSAL_NODE_IDS or fact.object in UNIVERSAL_NODE_IDS
           for fact in personal.facts):
        raise UniversalMemoryError("personal packet contains an identity reserved for universal memory")
    def tagged(packet: GraphPacket, scope: str) -> dict[str, Any]:
        data = json.loads(packet.to_semantic_json())
        data["scope"] = scope
        for fact in data.get("facts", []):
            fact["scope"] = scope
        return data

    return json.dumps({
        "schema": "brain-memory-scope-v1",
        "universal": tagged(universal, "universal_read_only"),
        "personal": tagged(personal, "personal_owner_scoped"),
    }, ensure_ascii=False, separators=(",", ":"))
