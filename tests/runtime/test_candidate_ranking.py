from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from braincore.candidate_graph import CandidateDecisionGraph, verify_graph
from braincore.candidate_ranking import Candidate, CandidateRanker
from braincore.semantic_artifacts import verify_artifacts


class _SemanticStub:
    model = "stub-encoder@1"

    def __init__(self) -> None:
        self.calls = 0

    def rank(self, query, candidates, limit=5):
        self.calls += 1
        hits = []
        for candidate_id, text in candidates.items():
            score = 0.9 if "address field" in text.casefold() else 0.1
            hits.append({"id": candidate_id, "score": score})
        hits.sort(key=lambda hit: (-hit["score"], hit["id"]))
        return {"status": "ok", "model": self.model, "hits": hits[:limit]}


class CandidateRankerTests(unittest.TestCase):
    def require_candidate_graph(self) -> None:
        try:
            verify_graph()
        except (FileNotFoundError, ValueError):
            self.skipTest("pinned local candidate-ranking graph is not installed")

    def test_decision_graph_cpu_parity_mask_order_and_margin(self) -> None:
        self.require_candidate_graph()
        graph = CandidateDecisionGraph()
        verified = verify_graph()
        result = graph.decide(
            np.asarray([[0.1, 0.8], [0.7, 0.0]], dtype=np.float32),
            np.asarray([[True, True], [True, False]], dtype=np.bool_),
            2,
        )
        self.assertEqual(verified["sha256"], "80849cdf1d4fb38784ae86997267d50d8cc4207dcb4aa7fff652b82656c14a79")
        self.assertEqual(graph._session.get_providers(), ["CPUExecutionProvider"])
        scores = np.asarray([[0.1, 0.8], [0.7, 0.0]], dtype=np.float32)
        mask = np.asarray([[True, True], [True, False]], dtype=np.bool_)
        masked = np.where(mask, scores, -1.0e9)
        expected_scores = np.max(masked, axis=1)
        expected_order = np.argsort(-expected_scores, kind="stable")
        expected_best_views = np.argmax(masked, axis=1)
        expected_margin = expected_scores[expected_order[0]] - expected_scores[expected_order[1]]
        np.testing.assert_array_equal(result["ranked_indices"], expected_order)
        np.testing.assert_allclose(result["candidate_scores"], expected_scores, atol=1e-6)
        self.assertAlmostEqual(result["top1_margin"], float(expected_margin), places=6)
        np.testing.assert_array_equal(result["best_view_indices"], expected_best_views)

    def test_one_candidate_has_zero_selection_margin(self) -> None:
        self.require_candidate_graph()
        result = CandidateDecisionGraph().decide(
            np.asarray([[0.42]], dtype=np.float32),
            np.asarray([[True]], dtype=np.bool_),
            1,
        )
        self.assertEqual(result["ranked_indices"].tolist(), [0])
        self.assertEqual(result["top1_margin"], 0.0)

    def test_90_candidate_multiview_snapshot_reuses_cached_vectors(self) -> None:
        self.require_candidate_graph()
        from braincore.semantic_context import SemanticContext

        class CountingEncoder:
            def __init__(self) -> None:
                self.calls = 0

            def embed(self, texts, batch_size=32):
                self.calls += len(texts)
                for _ in texts:
                    yield np.ones(384, dtype=np.float32)

        semantic = SemanticContext(cache_entries=1024)
        encoder = CountingEncoder()
        with patch.object(semantic, "_make_encoder", return_value=encoder):
            ranker = CandidateRanker(semantic)
            snapshot = [
                Candidate(
                    f"candidate-{index:03d}", f"item content {index}",
                    {"role": f"control type {index % 7}"},
                    {"enabled": True, "visible": True},
                )
                for index in range(90)
            ]
            first = ranker.rank("select an observed item", snapshot, mode="rerank", limit=5)
            first_encoded = encoder.calls
            second = ranker.rank("select an observed item", snapshot, mode="rerank", limit=5)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")
        self.assertEqual(first_encoded, 99)  # query + 90 labels + 7 repeated roles + one repeated signal view
        self.assertEqual(encoder.calls, first_encoded)
        self.assertEqual(len(semantic._vectors), 99)

    def test_off_ablation_does_not_call_encoder(self) -> None:
        semantic = _SemanticStub()
        ranker = CandidateRanker(semantic)
        result = ranker.rank("find field", [Candidate("x", "address field")], mode="off")
        self.assertEqual(result, {"status": "disabled", "mode": "off", "model": None, "hits": []})
        self.assertEqual(semantic.calls, 0)

    def test_multiview_reranks_a_semantic_facet_and_keeps_input_ids(self) -> None:
        self.require_candidate_graph()
        semantic = _SemanticStub()
        ranker = CandidateRanker(semantic)
        candidates = [
            Candidate("weak", "unrelated overview", {"name": "General information"}),
            Candidate(
                "strong", "unrelated overview",
                {"accessible_name": "Open address field", "role": "textbox"},
                {"enabled": True, "visible": True},
            ),
        ]
        result = ranker.rank("find address field", candidates, mode="rerank", limit=2)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([hit["id"] for hit in result["hits"]], ["strong", "weak"])
        self.assertEqual(result["hits"][0]["matched_facet"], "facet:accessible_name")
        self.assertEqual(semantic.calls, 1)
        self.assertTrue(set(hit["id"] for hit in result["hits"]) <= {item.id for item in candidates})
        json.dumps(result)

    def test_baseline_uses_one_canonical_view_per_candidate(self) -> None:
        semantic = _SemanticStub()
        result = CandidateRanker(semantic).rank(
            "find address field",
            [Candidate("step", "", {"goal": "find address field"})],
            mode="baseline",
        )
        self.assertEqual(result["hits"][0]["id"], "step")
        self.assertEqual(result["hits"][0]["matched_facet"], "canonical")

    def test_duplicate_or_foreign_candidate_records_are_rejected(self) -> None:
        ranker = CandidateRanker(_SemanticStub())
        with self.assertRaises(ValueError):
            ranker.rank("query", [Candidate("same", "a"), Candidate("same", "b")])
        with self.assertRaises(TypeError):
            ranker.rank("query", [object()])  # type: ignore[list-item]

    def test_cache_validation_accepts_80_plus_multiview_budget(self) -> None:
        with patch("braincore.semantic_context.verify_artifacts", return_value={}):
            from braincore.semantic_context import SemanticContext
            context = SemanticContext(cache_entries=1024)
        self.assertEqual(context._cache_entries, 1024)
        with self.assertRaises(ValueError):
            SemanticContext(cache_entries=0)

    def test_real_onnx_cpu_model_runs_and_returns_current_candidates(self) -> None:
        try:
            verified = verify_artifacts()
        except (FileNotFoundError, ValueError):
            self.skipTest("pinned local model bundle is not installed")
        ranker = CandidateRanker()
        result = ranker.rank(
            "Encontre o lugar para inserir um endereço",
            [
                Candidate(
                    "observed-17", "Campo de pesquisa ou endereço",
                    {"role": "textbox", "accessible_name": "Pesquisar ou digitar endereço"},
                    {"enabled": True, "visible": True},
                ),
                Candidate("doc-4", "Como gerenciar endereços salvos"),
            ],
            mode="rerank", limit=2,
        )
        self.assertEqual(result["status"], "ok")
        self.assertIn(result["hits"][0]["id"], {"observed-17", "doc-4"})
        self.assertEqual(result["model"], ranker.model)
        self.assertEqual(verified["dimension"], 384)


if __name__ == "__main__":
    unittest.main()
