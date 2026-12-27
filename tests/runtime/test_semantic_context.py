from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from braincore.semantic_artifacts import verify_artifacts
from braincore.semantic_context import SemanticContext


class _FixedEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str], batch_size: int = 32):
        self.calls += 1
        for _ in texts:
            yield np.ones(384, dtype=np.float32)


class SemanticContextTests(unittest.TestCase):
    def test_constructor_is_lazy_and_empty_requests_need_no_model(self) -> None:
        context = SemanticContext()
        with patch.object(context, "_make_encoder", side_effect=AssertionError("eager load")):
            self.assertEqual(context.rank("", {"a": "candidate"})["hits"], [])
            self.assertEqual(context.rank("query", {})["hits"], [])
            self.assertEqual(context.rank("query", {"a": "candidate"}, limit=0)["hits"], [])

    def test_missing_model_returns_explicit_unavailable_state(self) -> None:
        context = SemanticContext()
        with tempfile.TemporaryDirectory() as directory:
            context._root = Path(directory)
            result = context.rank("buscar contexto", {"one": "continuar uma tarefa"})
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "model_artifact_missing")
        self.assertEqual(result["hits"], [])

    def test_cache_is_bounded_and_does_not_keep_text(self) -> None:
        context = SemanticContext()
        encoder = _FixedEncoder()
        with patch.object(context, "_make_encoder", return_value=encoder):
            first = context.rank("consulta privada", {"x": "conteúdo candidato privado"}, limit=1)
            second = context.rank("consulta privada", {"y": "conteúdo candidato privado"}, limit=1)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["hits"][0]["id"], "y")
        self.assertEqual(encoder.calls, 1)
        self.assertLessEqual(len(context._vectors), 128)
        self.assertTrue(all(isinstance(key, bytes) for key in context._vectors))
        self.assertTrue(all(isinstance(vector, np.ndarray) for vector in context._vectors.values()))
        self.assertTrue(all(np.isfinite(vector).all() for vector in context._vectors.values()))

    def test_real_cpu_model_retrieves_portuguese_paraphrase(self) -> None:
        try:
            verify_artifacts()
        except (FileNotFoundError, ValueError):
            self.skipTest("pinned local model bundle is not installed")
        result = SemanticContext().rank(
            "Quero retomar mais tarde uma atividade sem perder o que foi decidido e já realizado.",
            {
                "resume": "Reabrir o trabalho em outra sessão mantendo o contexto, o progresso e as decisões anteriores.",
                "recipe": "Misture a farinha, a água e o fermento e deixe a massa crescer.",
                "calendar": "Agende um compromisso e avise as pessoas antes da reunião.",
            },
            limit=3,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["dimension"], 384)
        self.assertEqual(result["metric"], "cosine_similarity")
        self.assertEqual(result["hits"][0]["id"], "resume")
        self.assertTrue(all(-1 <= hit["score"] <= 1 for hit in result["hits"]))
        json.dumps(result)

    def test_cache_evicts_past_the_configured_bound(self) -> None:
        context = SemanticContext()
        encoder = _FixedEncoder()
        candidates = {f"candidate-{index:03d}": f"unique text {index}" for index in range(140)}
        with patch.object(context, "_make_encoder", return_value=encoder):
            result = context.rank("unique query", candidates, limit=140)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["hits"]), 140)
        self.assertEqual(len(context._vectors), 128)


if __name__ == "__main__":
    unittest.main()
