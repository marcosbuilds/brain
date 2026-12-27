"""Post-hoc grouped confidence intervals for the frozen primary ONNX head."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from braincore.paths import LOCAL_ROOT

from experiments.evaluations.memory_attribution.train import (ENCODER_NAME, embed_unique, metrics, pair_features,
                           read_split)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=LOCAL_ROOT / "data/memory-attribution/msc")
    parser.add_argument("--model-dir", type=Path,
                        default=LOCAL_ROOT / "models/memory-attribution/exp-msc-temporal-v1")
    parser.add_argument("--encoder-cache", type=Path, default=LOCAL_ROOT / "runtime/fastembed-cache")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=741)
    args = parser.parse_args()
    import onnxruntime as ort

    data_dir, model_dir = args.data.resolve(), args.model_dir.resolve()
    rows = read_split(data_dir / "test.jsonl")
    vectors, embedding = embed_unique({"test": rows}, args.encoder_cache.resolve(), 512)
    features = pair_features(rows, vectors)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int32)
    report = json.loads((model_dir / "report.json").read_text(encoding="utf-8"))
    baseline_threshold = report["baseline"]["test"]["threshold"]
    primary = report["trained_model"]["seed_sweep"][0]
    model_threshold = primary["test"]["threshold"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "memory_attribution_head.onnx"),
                                   sess_options=options,
                                   providers=["CPUExecutionProvider"])
    model_scores = session.run(["probability"], {"pair_features": features})[0][:, 0]
    baseline_scores = features[:, -1]
    base_metrics = metrics(labels, baseline_scores, baseline_threshold)
    model_metrics = metrics(labels, model_scores, model_threshold)

    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["conversation_id"], []).append(index)
    names = sorted(groups)
    rng = np.random.default_rng(args.seed)
    deltas = {key: [] for key in ("f1", "auroc", "auprc")}
    started = time.perf_counter()
    for index in range(args.samples):
        chosen = rng.choice(names, size=len(names), replace=True)
        sample_indices = np.fromiter((item for name in chosen for item in groups[name]),
                                     dtype=np.int64)
        baseline = metrics(labels[sample_indices], baseline_scores[sample_indices],
                           baseline_threshold)
        candidate = metrics(labels[sample_indices], model_scores[sample_indices],
                            model_threshold)
        for key in deltas:
            deltas[key].append(candidate[key] - baseline[key])
        if index and index % 250 == 0:
            print(f"bootstrap {index}/{args.samples}", flush=True)
    intervals = {
        key: {"mean_delta": float(np.mean(values)),
              "ci95_low": float(np.percentile(values, 2.5)),
              "ci95_high": float(np.percentile(values, 97.5))}
        for key, values in deltas.items()
    }
    result = {
        "test_conversations": len(names),
        "test_pairs": len(rows),
        "primary_seed": primary["seed"],
        "baseline_threshold_from_validation": baseline_threshold,
        "model_threshold_from_validation": model_threshold,
        "baseline_metrics": base_metrics,
        "model_metrics": model_metrics,
        "grouped_bootstrap_deltas": intervals,
        "bootstrap_samples": args.samples,
        "bootstrap_seed": args.seed,
        "embedding": embedding,
        "encoder": ENCODER_NAME,
        "seconds_for_bootstrap": round(time.perf_counter() - started, 3),
    }
    output = model_dir / "posthoc_metrics.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
