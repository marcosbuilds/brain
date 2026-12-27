"""Neural multi-view ranking for caller-supplied task candidates.

The pinned multilingual ONNX encoder supplies all semantic scores. The
multi-view aggregation is a retrieval rule, not a learned head or action
policy. Candidate IDs remain opaque and scoped to the caller's input.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .candidate_graph import CandidateDecisionGraph
from .semantic_context import SemanticContext


_Signal = str | bool | int | float | None
_Mode = Literal["baseline", "rerank", "off"]


@dataclass(frozen=True)
class Candidate:
    """One caller-owned candidate and its observed semantic/structural views."""

    id: str
    content: str
    facets: Mapping[str, str] = field(default_factory=dict)
    signals: Mapping[str, _Signal] = field(default_factory=dict)


class CandidateRanker:
    """Rank text and observed targets with the existing local ONNX encoder.

    ``baseline`` encodes one canonical candidate serialization. ``rerank``
    encodes its content, individual facets and a serialized observed-signals
    view, then retains the best cosine for each candidate. No output is an
    instruction to execute a tool effect.
    """

    def __init__(self, semantic_context: SemanticContext | None = None) -> None:
        self._semantic = semantic_context or SemanticContext(cache_entries=1024)
        self._decision_graph: CandidateDecisionGraph | None = None
        self._decision_graph_unavailable: str | None = None

    @property
    def model(self) -> str:
        return self._semantic.model

    def rank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        *,
        mode: _Mode = "rerank",
        limit: int = 5,
    ) -> dict[str, Any]:
        """Return a JSON-safe ranking; ``off`` performs no model inference."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if mode not in {"baseline", "rerank", "off"}:
            raise ValueError("mode must be baseline, rerank or off")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        records = list(candidates)
        self._validate(records)
        if mode == "off":
            return {"status": "disabled", "mode": "off", "model": None, "hits": []}
        if limit == 0 or not query.strip() or not records:
            return {
                "status": "ok", "mode": mode, "model": self.model, "hits": [],
            }

        if mode == "baseline":
            serialized = {item.id: self._canonical(item) for item in records}
            ranked = self._semantic.rank(query, serialized, limit=len(records))
            if ranked.get("status") != "ok":
                return self._unavailable(mode, ranked.get("reason"))
            hits = [
                {"id": str(hit["id"]), "score": float(hit["score"]), "matched_facet": "canonical"}
                for hit in ranked.get("hits", [])
                if isinstance(hit, dict) and hit.get("id") in serialized
            ]
            return {"status": "ok", "mode": mode, "model": ranked.get("model"), "hits": hits[:limit]}

        decision_graph = self._get_decision_graph()
        if decision_graph is None:
            return {
                "status": "unavailable", "mode": mode, "model": self.model,
                "decision_graph": None,
                "reason": self._decision_graph_unavailable or "decision_graph_unavailable",
                "hits": [],
            }

        views: dict[str, str] = {}
        owner_by_view: dict[str, tuple[str, str]] = {}
        for record_index, item in enumerate(records):
            view_index = 0
            raw_views: list[tuple[str, str]] = []
            if item.content.strip():
                raw_views.append(("content", item.content))
            raw_views.extend(
                (f"facet:{name}", value)
                for name, value in sorted(item.facets.items()) if value.strip()
            )
            if item.signals:
                encoded = "; ".join(
                    f"{name}={self._signal_text(value)}"
                    for name, value in sorted(item.signals.items())
                )
                if encoded:
                    raw_views.append(("observed_signals", encoded))
            # Empty records are still candidates; their complete representation
            # yields an empty embedding request and therefore no semantic hit.
            for facet, text in raw_views:
                internal_id = f"candidate-{record_index:08d}-view-{view_index:04d}"
                view_index += 1
                views[internal_id] = text
                owner_by_view[internal_id] = (item.id, facet)

        if not views:
            return {"status": "ok", "mode": mode, "model": self.model, "hits": []}
        ranked = self._semantic.rank(query, views, limit=len(views))
        if ranked.get("status") != "ok":
            return self._unavailable(mode, ranked.get("reason"))

        scores_by_view: dict[str, float] = {}
        for hit in ranked.get("hits", []):
            if not isinstance(hit, dict) or hit.get("id") not in owner_by_view:
                continue
            scores_by_view[str(hit["id"])] = float(hit["score"])

        candidate_order = {item.id: index for index, item in enumerate(records)}
        view_lists: list[list[tuple[str, str]]] = [[] for _ in records]
        for internal_id, (candidate_id, facet) in owner_by_view.items():
            view_lists[candidate_order[candidate_id]].append((internal_id, facet))
        width = max(1, max((len(views_for_candidate) for views_for_candidate in view_lists), default=0))
        view_scores = np.zeros((len(records), width), dtype=np.float32)
        view_mask = np.zeros((len(records), width), dtype=np.bool_)
        facet_lists: list[list[str]] = [[] for _ in records]
        for row, views_for_candidate in enumerate(view_lists):
            for column, (internal_id, facet) in enumerate(views_for_candidate):
                score = scores_by_view.get(internal_id)
                if score is None:
                    continue
                view_scores[row, column] = score
                view_mask[row, column] = True
                facet_lists[row].append(facet)

        try:
            decision = decision_graph.decide(view_scores, view_mask, limit)
        except Exception:
            return {
                "status": "unavailable", "mode": mode, "model": ranked.get("model"),
                "decision_graph": decision_graph.model,
                "reason": "decision_graph_inference_failed", "hits": [],
            }
        hits: list[dict[str, Any]] = []
        for ranked_index, score in zip(
            decision["ranked_indices"], decision["ranked_scores"], strict=True,
        ):
            index = int(ranked_index)
            if index >= len(records) or not view_mask[index].any():
                continue
            best_view_index = int(decision["best_view_indices"][index])
            facets = facet_lists[index]
            hits.append({
                "id": records[index].id,
                "score": float(score),
                "matched_facet": facets[best_view_index] if best_view_index < len(facets) else "unknown",
            })
        return {
            "status": "ok", "mode": mode, "model": ranked.get("model"),
            "decision_graph": decision_graph.model,
            "selection": {
                "top_score": float(decision["top_score"]),
                "top1_margin": float(decision["top1_margin"]),
                "score_kind": "cosine_similarity_not_calibrated_probability",
            },
            "hits": hits,
        }

    def _get_decision_graph(self) -> CandidateDecisionGraph | None:
        if self._decision_graph is not None:
            return self._decision_graph
        if self._decision_graph_unavailable is not None:
            return None
        try:
            self._decision_graph = CandidateDecisionGraph()
        except FileNotFoundError:
            self._decision_graph_unavailable = "decision_graph_missing"
        except ValueError:
            self._decision_graph_unavailable = "decision_graph_integrity_failed"
        except Exception:
            self._decision_graph_unavailable = "decision_graph_unavailable"
        return self._decision_graph

    @classmethod
    def _canonical(cls, item: Candidate) -> str:
        parts = [item.content.strip()] if item.content.strip() else []
        parts.extend(f"{name}: {value.strip()}" for name, value in sorted(item.facets.items()) if value.strip())
        if item.signals:
            parts.append("observed signals: " + "; ".join(
                f"{name}={cls._signal_text(value)}"
                for name, value in sorted(item.signals.items())
            ))
        return "\n".join(parts)

    @staticmethod
    def _signal_text(value: _Signal) -> str:
        if value is None:
            return "unknown"
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    @classmethod
    def _validate(cls, candidates: list[Candidate]) -> None:
        ids: set[str] = set()
        for item in candidates:
            if not isinstance(item, Candidate):
                raise TypeError("candidates must contain Candidate records")
            if not isinstance(item.id, str) or not item.id.strip() or item.id in ids:
                raise ValueError("candidate IDs must be unique, non-empty strings")
            if not isinstance(item.content, str):
                raise TypeError("candidate content must be a string")
            if not isinstance(item.facets, Mapping) or any(
                not isinstance(name, str) or not isinstance(value, str)
                for name, value in item.facets.items()
            ):
                raise TypeError("candidate facets must map strings to strings")
            if not isinstance(item.signals, Mapping) or any(
                not isinstance(name, str)
                or (value is not None and not isinstance(value, (str, bool, int, float)))
                for name, value in item.signals.items()
            ):
                raise TypeError("candidate signals must map strings to scalar values")
            ids.add(item.id)

    def _unavailable(self, mode: _Mode, reason: object) -> dict[str, Any]:
        return {
            "status": "unavailable", "mode": mode, "model": self.model,
            "reason": reason if isinstance(reason, str) else "local_encoder_unavailable",
            "hits": [],
        }
