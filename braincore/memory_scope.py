"""Keep the empty shared namespace separate from owner-scoped personal memory.

The shared manifest is a versioned, read-only contract reserved for future
curated facts. Version 1 intentionally contains no shared facts. Personal
memory remains isolated in a separate owner-scoped graph.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .clock import instant
from .graph import CognitiveGraph, GraphPacket, SHARED_FACTS, SHARED_NODES, SHARED_OWNER


UNIVERSAL_OWNER = SHARED_OWNER
UNIVERSAL_SCHEMA = "brain-shared-memory-v1"
UNIVERSAL_FACTS = SHARED_FACTS
UNIVERSAL_NODES = SHARED_NODES


class UniversalMemoryError(ValueError):
    """The shared manifest or its stored graph violates the empty contract."""


class UniversalMemory:
    """Read-only empty shared namespace with persistent graph protections.

    Version 1 reserves a dedicated graph owner but carries no facts. This
    keeps the typed scope boundary explicit without supplying project identity
    to a model. User-scoped writes stay in the separate graph owned by
    ``BrainGate``.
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
        if (not isinstance(data, dict)
                or set(data) != {"schema", "version", "nodes", "facts"}
                or data.get("schema") != UNIVERSAL_SCHEMA
                or type(data.get("version")) is not int or data["version"] != 1):
            raise UniversalMemoryError("unsupported universal manifest version")
        if data["nodes"] != [] or data["facts"] != []:
            raise UniversalMemoryError("shared manifest version 1 must remain empty")
        return {}, set()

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
        if (not existing_nodes and not existing_facts
                and not self._graph.owner_is_frozen(UNIVERSAL_OWNER)):
            self._graph._install_shared_memory(
                nodes, facts, "src.shared.manifest.v1", "2026-12-15T00:00:00Z",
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
        expected_facts = set()
        if stored_nodes != nodes or stored_facts != expected_facts:
            raise UniversalMemoryError("stored universal graph differs from the immutable manifest")

    def packet(self, requested_at: str) -> GraphPacket:
        nodes, facts = self._parse(self._manifest_path)
        self._verify_stored_graph(nodes, facts)
        if not self._graph.owner_is_frozen(UNIVERSAL_OWNER):
            raise UniversalMemoryError("universal graph lost its read-only lock")
        instant(requested_at)
        return GraphPacket("abstain", (), 0, 0, ())


def scoped_memory_payload(universal: GraphPacket, personal: GraphPacket) -> str:
    """Serialize the two namespaces with explicit scope labels for the reader."""
    if universal.status != "abstain" or universal.facts:
        raise UniversalMemoryError("shared packet violates the empty shared contract")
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
