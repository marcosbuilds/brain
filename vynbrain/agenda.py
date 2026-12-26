"""Typed, per-gap retrieval agenda over the owner-scoped cognitive graph.

The agenda stores concept IDs and task state, never a transcript or a copied
question. Natural-language task decomposition remains outside this module;
the gate supplies only cues already produced by trusted perception.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .graph import (
    PREDICATES, CognitiveGraph, GraphBudget, GraphCue, GraphPacket, GraphScope,
)


_GAP_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")


@dataclass(frozen=True)
class RetrievalGap:
    id: str
    seed_nodes: tuple[str, ...]
    predicates: frozenset[str]
    priority: int = 50

    def __post_init__(self) -> None:
        if not _GAP_ID.fullmatch(self.id):
            raise ValueError("agenda gap requires an opaque ID")
        if (type(self.seed_nodes) is not tuple or not self.seed_nodes
                or len(set(self.seed_nodes)) != len(self.seed_nodes)):
            raise ValueError("agenda gap requires unique graph seed IDs")
        if not self.predicates <= PREDICATES:
            raise ValueError("agenda gap contains an unknown relation type")
        if type(self.priority) is not int or not 0 <= self.priority <= 100:
            raise ValueError("agenda priority must be between 0 and 100")


@dataclass(frozen=True)
class RecallAgenda:
    gaps: tuple[RetrievalGap, ...]

    def __post_init__(self) -> None:
        if type(self.gaps) is not tuple or len(self.gaps) > 16:
            raise ValueError("recall agenda must contain at most 16 typed gaps")
        if len({gap.id for gap in self.gaps}) != len(self.gaps):
            raise ValueError("recall agenda gap IDs must be unique")


@dataclass(frozen=True)
class GapRecall:
    gap_id: str
    status: str
    allocated_edges: int
    returned_edges: int
    nodes_visited: int
    edges_examined: int


def recall_by_gap(
    graph: CognitiveGraph,
    scope: GraphScope,
    agenda: RecallAgenda,
    requested_at: str,
    budget: GraphBudget,
) -> tuple[GraphPacket, tuple[GapRecall, ...]]:
    """Allocate a fixed edge budget across independent retrieval gaps.

    Priority breaks only the remainder when the budget cannot be divided
    evenly. Each gap remains owner/time scoped by ``CognitiveGraph.recall``.
    """
    if not agenda.gaps:
        return GraphPacket("abstain", (), 0, 0, ("authorize_owner", "empty_agenda", "abstain")), ()

    ordered = tuple(sorted(agenda.gaps, key=lambda gap: (-gap.priority, gap.id)))
    base, remainder = divmod(budget.edges, len(ordered))
    facts = []
    seen = set()
    gap_results = []
    nodes_visited = 0
    edges_examined = 0

    for index, gap in enumerate(ordered):
        allocation = base + (1 if index < remainder else 0)
        if allocation == 0:
            packet = GraphPacket("abstain", (), 0, 0, ("budget_exhausted",))
        else:
            packet = graph.recall(
                scope,
                GraphCue(gap.seed_nodes, requested_at, gap.predicates, max_hops=budget.hops),
                GraphBudget(edges=allocation, hops=budget.hops),
            )
        nodes_visited += packet.nodes_visited
        edges_examined += packet.edges_examined
        for fact in packet.facts:
            if fact.id in seen:
                continue
            seen.add(fact.id)
            facts.append(fact)
        gap_results.append(GapRecall(
            gap.id, packet.status, allocation, len(packet.facts),
            packet.nodes_visited, packet.edges_examined,
        ))

    packet = GraphPacket(
        "evidence" if facts else "abstain", tuple(facts), nodes_visited,
        edges_examined,
        ("authorize_owner", "partition_task_gaps", "allocate_recall_budget",
         "spread_activation_per_gap", "deduplicate_typed_edges", "pack_triples"),
    )
    return packet, tuple(gap_results)
