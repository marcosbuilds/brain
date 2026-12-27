from __future__ import annotations

import json
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.evaluations.memory_attribution.prepare_msc import _speaker
from experiments.evaluations.memory_attribution.train import auc_ap, best_f1_threshold
from braincore.paths import LOCAL_ROOT


class ProtocolMetricTests(unittest.TestCase):
    def test_threshold_finds_best_group_boundary(self):
        threshold, f1 = best_f1_threshold(np.asarray([1, 0, 1, 0]),
                                          np.asarray([0.9, 0.8, 0.7, 0.1]))
        self.assertEqual(threshold, 0.7)
        self.assertAlmostEqual(f1, 0.8)

    def test_auc_and_average_precision_known_order(self):
        auc, ap = auc_ap(np.asarray([1, 0, 1, 0]), np.asarray([0.9, 0.8, 0.7, 0.1]))
        self.assertAlmostEqual(auc, 0.75)
        self.assertAlmostEqual(ap, 5 / 6)

    def test_tied_scores_have_half_auc(self):
        auc, ap = auc_ap(np.asarray([1, 0, 1, 0]), np.asarray([0.4, 0.4, 0.4, 0.4]))
        self.assertAlmostEqual(auc, 0.5)
        self.assertAlmostEqual(ap, 0.5)

    def test_unknown_speaker_fails_closed(self):
        with self.assertRaises(ValueError):
            _speaker({"id": "bot_unknown"}, 0)


class PreparedDataIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = LOCAL_ROOT / "data" / "memory-attribution" / "msc"
        cls.data = cls.data.resolve()
        if not (cls.data / "manifest.json").exists():
            raise unittest.SkipTest("Prepared local MSC data is not present")
        cls.manifest = json.loads((cls.data / "manifest.json").read_text(encoding="utf-8"))

    def test_manifest_has_disjoint_raw_splits_and_integrity_pass(self):
        self.assertTrue(self.manifest["integrity_checks_passed"])
        self.assertTrue(all(value == 0 for value in self.manifest["raw_split_overlaps"].values()))

    def test_pairs_have_no_future_negative_and_keep_current_turn_separate(self):
        for split in ("train", "valid", "test"):
            groups = defaultdict(list)
            with (self.data / f"{split}.jsonl").open(encoding="utf-8") as file:
                for line in file:
                    row = json.loads(line)
                    groups[row["pair_group_id"]].append(row)
            for pair in groups.values():
                self.assertEqual(len(pair), 2)
                self.assertEqual({row["label"] for row in pair}, {0, 1})
                self.assertEqual(pair[0]["prior_history"], pair[1]["prior_history"])
                self.assertEqual(pair[0]["current_turn"], pair[1]["current_turn"])
                for row in pair:
                    current = (row["session"], row["turn_index"])
                    source = (row["candidate_source_session"], row["candidate_source_turn"])
                    if row["label"] == 0:
                        self.assertLess(source, current)
                    else:
                        self.assertEqual(source, current)


class OnnxArtifactSmokeTests(unittest.TestCase):
    def test_onnx_shapes_finite_range_and_determinism(self):
        import onnxruntime as ort

        artifact = LOCAL_ROOT / "models" / "memory-attribution" / \
            "exp-msc-temporal-v1" / "memory_attribution_head.onnx"
        if not artifact.exists():
            self.skipTest("MSC memory-attribution ONNX artifact has not been trained yet")
        session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
        input_dim = session.get_inputs()[0].shape[1]
        rng = np.random.default_rng(93)
        for batch in (0, 1, 512):
            values = rng.normal(size=(batch, input_dim)).astype(np.float32)
            first = session.run(None, {"pair_features": values})[0]
            second = session.run(None, {"pair_features": values})[0]
            self.assertEqual(first.shape, (batch, 1))
            self.assertTrue(np.isfinite(first).all())
            self.assertTrue(((first >= 0) & (first <= 1)).all())
            np.testing.assert_allclose(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
