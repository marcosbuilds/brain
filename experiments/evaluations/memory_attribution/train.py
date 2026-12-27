"""Train and evaluate the compact MSC memory-attribution logistic head."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding
from braincore.paths import LOCAL_ROOT


ENCODER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def read_split(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def limit_pair_groups(rows: list[dict[str, Any]], maximum: int) -> list[dict[str, Any]]:
    if maximum <= 0:
        return rows
    by_conversation: dict[str, list[str]] = {}
    for row in rows:
        groups = by_conversation.setdefault(row["conversation_id"], [])
        if row["pair_group_id"] not in groups:
            groups.append(row["pair_group_id"])
    for groups in by_conversation.values():
        groups.sort()
    chosen: set[str] = set()
    depth = 0
    while len(chosen) < maximum:
        added = False
        for conversation_id in sorted(by_conversation):
            groups = by_conversation[conversation_id]
            if depth < len(groups):
                chosen.add(groups[depth])
                added = True
                if len(chosen) >= maximum:
                    break
        if not added:
            break
        depth += 1
    return [row for row in rows if row["pair_group_id"] in chosen]


def evidence_context(row: dict[str, Any]) -> str:
    prior = row["prior_history"]
    current = row["current_turn"]
    return f"Prior turns by this speaker: {prior}\nCurrent utterance: {current}"


def embed_unique(records: dict[str, list[dict[str, Any]]], cache_dir: Path | None,
                 batch_size: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    unique: dict[str, None] = {}
    for split_rows in records.values():
        for row in split_rows:
            unique.setdefault(evidence_context(row), None)
            unique.setdefault(row["candidate"], None)
    texts = list(unique)
    encoder = TextEmbedding(model_name=ENCODER_NAME,
                            cache_dir=str(cache_dir) if cache_dir else None,
                            threads=None)
    vectors: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset:offset + batch_size]
        embedded = encoder.embed(batch, batch_size=batch_size)
        for text, vector in zip(batch, embedded):
            array = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(array))
            vectors[text] = array / norm if norm > 0 else array
        if offset == 0 or (offset // batch_size) % 20 == 0:
            print(f"embedded {min(offset + len(batch), len(texts))}/{len(texts)} unique strings",
                  flush=True)
    return vectors, {"unique_texts": len(texts),
                     "seconds": round(time.perf_counter() - started, 3),
                     "dimension": int(next(iter(vectors.values())).shape[0]) if vectors else 0}


def pair_features(rows: list[dict[str, Any]], vectors: dict[str, np.ndarray]) -> np.ndarray:
    if not rows:
        return np.empty((0, 1), dtype=np.float32)
    dimension = vectors[evidence_context(rows[0])].size
    result = np.empty((len(rows), dimension * 4 + 1), dtype=np.float32)
    for index, row in enumerate(rows):
        history = vectors[evidence_context(row)]
        candidate = vectors[row["candidate"]]
        result[index, :dimension] = history
        result[index, dimension:2 * dimension] = candidate
        result[index, 2 * dimension:3 * dimension] = np.abs(history - candidate)
        result[index, 3 * dimension:4 * dimension] = history * candidate
        result[index, -1] = np.dot(history, candidate)
    return result


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def score(features: np.ndarray, mean: np.ndarray, scale: np.ndarray,
          weights: np.ndarray, bias: float, batch_size: int = 4096) -> np.ndarray:
    output = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), batch_size):
        stop = min(start + batch_size, len(features))
        standardized = (features[start:stop] - mean) / scale
        output[start:stop] = sigmoid(standardized @ weights + bias)
    return output


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(np.int64)
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    true_positive = tp[ends]
    false_positive = fp[ends]
    false_negative = int(labels.sum()) - true_positive
    f1_values = 2 * true_positive / np.maximum(2 * true_positive + false_positive + false_negative, 1)
    best_index = int(np.argmax(f1_values))
    return float(sorted_scores[ends[best_index]]), float(f1_values[best_index])


def auc_ap(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan"), float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores, sorted_labels = scores[order], labels[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    group_tp = np.add.reduceat(sorted_labels, np.r_[0, ends[:-1] + 1])
    cum_tp = np.cumsum(group_tp)
    cum_count = ends + 1
    precision = cum_tp / cum_count
    ap = float(np.sum(precision * group_tp) / positives)

    ascending = np.argsort(scores, kind="mergesort")
    ascending_scores, ascending_labels = scores[ascending], labels[ascending].astype(np.int64)
    starts = np.r_[0, np.flatnonzero(ascending_scores[:-1] != ascending_scores[1:]) + 1]
    group_sizes = np.diff(np.r_[starts, len(scores)])
    group_pos = np.add.reduceat(ascending_labels, starts)
    average_ranks = starts + 1 + (group_sizes - 1) / 2.0
    rank_sum = float(np.dot(average_ranks, group_pos))
    auc = (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc), ap


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & (labels == 1)))
    fp = int(np.count_nonzero(predicted & (labels == 0)))
    fn = int(np.count_nonzero(~predicted & (labels == 1)))
    tn = int(np.count_nonzero(~predicted & (labels == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    auc, ap = auc_ap(labels, scores)
    return {"threshold": float(threshold), "f1": float(f1), "precision": float(precision),
            "recall": float(recall), "accuracy": (tp + tn) / max(len(labels), 1),
            "auroc": auc, "auprc": ap}


def binary_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    predicted = predicted.astype(bool)
    tp = int(np.count_nonzero(predicted & (labels == 1)))
    fp = int(np.count_nonzero(predicted & (labels == 0)))
    fn = int(np.count_nonzero(~predicted & (labels == 1)))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def train_one(features: np.ndarray, labels: np.ndarray, valid_features: np.ndarray,
              valid_labels: np.ndarray, mean: np.ndarray, scale: np.ndarray,
              regularization: float, seed: int, max_epochs: int = 24,
              batch_size: int = 4096) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    weights = np.zeros(features.shape[1], dtype=np.float32)
    bias = 0.0
    first_moment = np.zeros_like(weights)
    second_moment = np.zeros_like(weights)
    first_bias, second_bias = 0.0, 0.0
    step = 0
    best: dict[str, Any] = {"f1": -1.0}
    stale_epochs = 0
    for epoch in range(max_epochs):
        order = rng.permutation(len(features))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            x = (features[ids] - mean) / scale
            y = labels[ids].astype(np.float32)
            probability = sigmoid(x @ weights + bias)
            error = probability - y
            grad_w = (x.T @ error) / len(ids) + regularization * weights
            grad_b = float(np.mean(error))
            step += 1
            first_moment = 0.9 * first_moment + 0.1 * grad_w
            second_moment = 0.999 * second_moment + 0.001 * (grad_w * grad_w)
            first_bias = 0.9 * first_bias + 0.1 * grad_b
            second_bias = 0.999 * second_bias + 0.001 * grad_b * grad_b
            weights -= 0.01 * (first_moment / (1 - 0.9 ** step)) / \
                (np.sqrt(second_moment / (1 - 0.999 ** step)) + 1e-8)
            bias -= 0.01 * (first_bias / (1 - 0.9 ** step)) / \
                (np.sqrt(second_bias / (1 - 0.999 ** step)) + 1e-8)
        valid_scores = score(valid_features, mean, scale, weights, bias)
        threshold, valid_f1 = best_f1_threshold(valid_labels, valid_scores)
        print(f"lambda={regularization:g} epoch={epoch + 1} valid_f1={valid_f1:.4f}", flush=True)
        if valid_f1 > best["f1"] + 1e-6:
            best = {"f1": valid_f1, "threshold": threshold, "weights": weights.copy(),
                    "bias": float(bias), "epoch": epoch + 1,
                    "valid_scores": valid_scores.copy()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 5:
                break
    return best


def grouped_bootstrap_delta(test_rows: list[dict[str, Any]], labels: np.ndarray,
                            base_pred: np.ndarray, model_pred: np.ndarray,
                            samples: int, seed: int) -> dict[str, float]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(test_rows):
        groups.setdefault(row["conversation_id"], []).append(index)
    names = list(groups)
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    observed = binary_f1(labels, model_pred) - binary_f1(labels, base_pred)
    for _ in range(samples):
        chosen = rng.choice(names, size=len(names), replace=True)
        indices = np.fromiter((index for name in chosen for index in groups[name]), dtype=np.int64)
        delta = binary_f1(labels[indices], model_pred[indices]) - \
            binary_f1(labels[indices], base_pred[indices])
        deltas.append(float(delta))
    lower, upper = np.percentile(deltas, [2.5, 97.5])
    return {"observed_f1_delta": float(observed), "ci95_low": float(lower),
            "ci95_high": float(upper), "groups": len(names), "bootstrap_samples": samples}


def export_head(weights: np.ndarray, bias: float, mean: np.ndarray, scale: np.ndarray,
                destination: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    linear_weights = (weights / scale).astype(np.float32).reshape(-1, 1)
    linear_bias = np.float32(bias - np.sum(mean.astype(np.float64) *
                                           weights.astype(np.float64) / scale.astype(np.float64)))
    nodes = [helper.make_node("MatMul", ["pair_features", "weight"], ["linear"]),
             helper.make_node("Add", ["linear", "bias"], ["logit"]),
             helper.make_node("Sigmoid", ["logit"], ["probability"])]
    graph = helper.make_graph(
        nodes, "MscMemoryAttributionHead",
        [helper.make_tensor_value_info("pair_features", TensorProto.FLOAT, [None, len(weights)])],
        [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [None, 1])],
        [numpy_helper.from_array(linear_weights, "weight"),
         numpy_helper.from_array(np.asarray([linear_bias], dtype=np.float32), "bias")])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    proto.ir_version = min(proto.ir_version, 10)
    proto.producer_name = "Brain Lab research experiment"
    for key, value in {"model_name": "msc_memory_attribution_experiment", "task": "same-speaker persona attribution on MSC",
                       "encoder": ENCODER_NAME,
                       "status": "experimental candidate; not a production integration"}.items():
        prop = proto.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.checker.check_model(proto)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(proto, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=LOCAL_ROOT / "data/memory-attribution/msc")
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "models/memory-attribution/exp-msc-v1")
    parser.add_argument("--encoder-cache", type=Path, default=LOCAL_ROOT / "runtime/fastembed-cache")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=26017)
    parser.add_argument("--smoke-pair-groups", type=int, default=0,
                        help="run a deterministic small pipeline check; 0 uses every pair")
    parser.add_argument("--train-pair-groups", type=int, default=0,
                        help="deterministically cap training pairs; 0 uses all training data")
    parser.add_argument("--valid-pair-groups", type=int, default=0,
                        help="deterministically cap validation pairs; 0 uses all validation data")
    parser.add_argument("--test-pair-groups", type=int, default=0,
                        help="deterministically cap the untouched test pairs; 0 uses all test data")
    args = parser.parse_args()
    data_dir, out_dir = args.data.resolve(), args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if not data_manifest.get("integrity_checks_passed") or any(data_manifest["raw_split_overlaps"].values()):
        raise SystemExit("Data manifest failed temporal/split integrity checks")
    train_valid = {name: read_split(data_dir / f"{name}.jsonl") for name in ("train", "valid")}
    train_limit = args.train_pair_groups or args.smoke_pair_groups
    valid_limit = args.valid_pair_groups or args.smoke_pair_groups
    train_valid["train"] = limit_pair_groups(train_valid["train"], train_limit)
    train_valid["valid"] = limit_pair_groups(train_valid["valid"], valid_limit)
    if any(not train_valid[name] for name in train_valid):
        raise SystemExit(f"Empty train/valid split: { {name: len(value) for name, value in train_valid.items()} }")
    vectors, train_valid_embed_stats = embed_unique(
        train_valid, args.encoder_cache.resolve(), args.batch_size)
    features = {name: pair_features(value, vectors) for name, value in train_valid.items()}
    labels = {name: np.asarray([item["label"] for item in train_valid[name]], dtype=np.int32)
              for name in train_valid}
    mean = np.mean(features["train"], axis=0, dtype=np.float64).astype(np.float32)
    scale = np.std(features["train"], axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    base_valid_scores = features["valid"][:, -1].astype(np.float32)
    base_threshold, base_val_f1 = best_f1_threshold(labels["valid"], base_valid_scores)

    candidates: list[tuple[float, float, dict[str, Any]]] = []
    for regularization in (0.0001, 0.001, 0.01):
        fitted = train_one(features["train"], labels["train"], features["valid"],
                           labels["valid"], mean, scale, regularization, args.seed)
        candidates.append((fitted["f1"], regularization, fitted))
    _, best_regularization, best = max(candidates, key=lambda item: (item[0], -item[1]))

    seed_fits: list[dict[str, Any]] = [{"seed": args.seed, **best}]
    for seed_offset in (1, 2):
        seed_value = args.seed + seed_offset
        fitted = train_one(features["train"], labels["train"], features["valid"],
                           labels["valid"], mean, scale, best_regularization,
                           seed_value)
        seed_fits.append({"seed": seed_value, **fitted})

    # The test split is intentionally opened only after model and thresholds are fixed.
    del vectors
    test_rows = read_split(data_dir / "test.jsonl")
    test_rows = limit_pair_groups(test_rows, args.test_pair_groups or args.smoke_pair_groups)
    test_vectors, test_embed_stats = embed_unique(
        {"test": test_rows}, args.encoder_cache.resolve(), args.batch_size)
    test_features = pair_features(test_rows, test_vectors)
    test_labels = np.asarray([item["label"] for item in test_rows], dtype=np.int32)
    base_test_scores = test_features[:, -1].astype(np.float32)
    base_test = metrics(test_labels, base_test_scores, base_threshold)

    seed_models: list[dict[str, Any]] = []
    for fitted in seed_fits:
        seed_value = fitted["seed"]
        test_scores = score(test_features, mean, scale, fitted["weights"], fitted["bias"])
        test_metrics = metrics(test_labels, test_scores, fitted["threshold"])
        bootstrap = grouped_bootstrap_delta(
            test_rows, test_labels, base_test_scores >= base_threshold,
            test_scores >= fitted["threshold"], args.bootstrap_samples, seed_value)
        seed_models.append({"seed": seed_value, "valid_f1": fitted["f1"],
                            "threshold": fitted["threshold"], "test": test_metrics,
                            "f1_delta_grouped_bootstrap": bootstrap,
                            "weights": fitted["weights"], "bias": fitted["bias"],
                            "epoch": fitted["epoch"]})
        print(f"seed={seed_value} test_f1={test_metrics['f1']:.4f} "
              f"baseline_f1={base_test['f1']:.4f} "
              f"delta_ci95=[{bootstrap['ci95_low']:.4f},{bootstrap['ci95_high']:.4f}]",
              flush=True)
    primary = seed_models[0]

    onnx_path = out_dir / "memory_attribution_head.onnx"
    export_head(primary["weights"], primary["bias"], mean, scale, onnx_path)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    sample = test_features[:min(512, len(test_features))]
    onnx_scores = session.run(["probability"], {"pair_features": sample})[0][:, 0]
    primary_scores = score(test_features, mean, scale, primary["weights"], primary["bias"])
    parity_max_abs = float(np.max(np.abs(onnx_scores - primary_scores[:len(sample)])))
    if parity_max_abs > 1e-5:
        raise SystemExit(f"ONNX parity failure: max abs error {parity_max_abs}")
    started = time.perf_counter()
    for _ in range(10):
        session.run(["probability"], {"pair_features": sample})
    head_latency_ms = 1000 * (time.perf_counter() - started) / (10 * len(sample))

    validation_noninferiority = all(item["valid_f1"] >= base_val_f1 - 0.01
                                    for item in seed_fits)
    gate_passed = (validation_noninferiority
                   and all(item["f1_delta_grouped_bootstrap"]["ci95_low"] > 0.0
                           and item["test"]["f1"] > base_test["f1"]
                           and item["test"]["auroc"] >= base_test["auroc"] - 0.01
                           for item in seed_models)
                   and parity_max_abs <= 1e-5
                   and data_manifest.get("integrity_checks_passed", False))
    artifact_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    report = {
        "model_name": "msc_memory_attribution_experiment",
        "task": "attribute a persona fact using prior same-speaker turns and the current utterance",
        "dataset": "Multi-Session Chat personasummary v0.1; official train/valid/test; sessions 2-3",
        "dataset_source": "https://parl.ai/projects/msc/",
        "sampling": {"smoke_pair_group_limit": args.smoke_pair_groups or None,
                     "train_pair_group_limit": train_limit or None,
                     "valid_pair_group_limit": valid_limit or None,
                     "test_pair_group_limit": args.test_pair_groups or args.smoke_pair_groups or None},
        "data_is_customer_data": False,
        "encoder": ENCODER_NAME,
        "encoder_training": "frozen; no fine-tuning",
        "trained_component": "standardized binary logistic-regression head trained with mini-batch Adam over pairwise embedding features",
        "training_regularization": best_regularization,
        "best_epoch": best["epoch"],
        "data_manifest": {"integrity_checks_passed": data_manifest["integrity_checks_passed"],
                           "raw_conversation_counts": data_manifest["raw_conversation_counts"],
                           "raw_split_overlaps": data_manifest["raw_split_overlaps"]},
        "rows": {
            "train": {"pairs": len(train_valid["train"]), "positive": int(labels["train"].sum()),
                      "negative": int(len(labels["train"]) - labels["train"].sum()),
                      "conversations": len({item['conversation_id'] for item in train_valid["train"]})},
            "valid": {"pairs": len(train_valid["valid"]), "positive": int(labels["valid"].sum()),
                      "negative": int(len(labels["valid"]) - labels["valid"].sum()),
                      "conversations": len({item['conversation_id'] for item in train_valid["valid"]})},
            "test": {"pairs": len(test_rows), "positive": int(test_labels.sum()),
                     "negative": int(len(test_labels) - test_labels.sum()),
                     "conversations": len({item['conversation_id'] for item in test_rows})},
        },
        "embedding": {"train_valid": train_valid_embed_stats, "test_after_selection": test_embed_stats},
        "baseline": {"name": "cosine similarity", "valid_f1": base_val_f1,
                     "test": base_test},
        "trained_model": {"selected_regularization": best_regularization,
                          "primary_valid_f1": primary["valid_f1"],
                          "seed_sweep": [{"seed": item["seed"], "valid_f1": item["valid_f1"],
                                          "test": item["test"],
                                          "f1_delta_grouped_bootstrap": item["f1_delta_grouped_bootstrap"]}
                                         for item in seed_models]},
        "onnx": {"file": onnx_path.name, "sha256": artifact_sha,
                 "size_bytes": onnx_path.stat().st_size,
                 "max_abs_probability_error": parity_max_abs,
                 "head_only_latency_ms_per_pair": head_latency_ms},
        "version_gate": {"passed": bool(gate_passed),
                         "version": "research-only-v1" if gate_passed else None,
                         "validation_noninferiority": {"passed": validation_noninferiority,
                                                       "baseline_f1": base_val_f1,
                                                       "minimum_seed_f1": min(item["valid_f1"] for item in seed_fits),
                                                       "allowed_f1_margin": 0.01},
                         "rule": "all three seeds beat cosine baseline on untouched test; each conversation-bootstrap 95% F1 lower bound > 0; validation F1 within 0.01 of baseline for every seed; AUROC not >0.01 below baseline; ONNX parity <=1e-5; temporal and split integrity checks pass"},
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "English research role-play, not production conversations or Brazilian Portuguese.",
            "The target is speaker/persona attribution; it does not validate extraction of arbitrary facts, answer quality, forgetting, privacy isolation, or agent orchestration.",
            "The encoder is frozen; only the compact decision head was trained.",
            "Latency measures the ONNX head only, not tokenization, encoder, database, or API agents.",
            "A version pass is an experimental alpha for this narrow task, not a stable production release.",
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
