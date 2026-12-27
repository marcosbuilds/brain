"""Export the deterministic candidate-selection stage to ONNX.

This graph has no learned weights. It applies the documented masked max,
ArgMax, TopK and top-1 margin operations after the multilingual encoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from braincore.paths import LOCAL_ROOT


def export(destination: Path) -> dict[str, object]:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    scores = helper.make_tensor_value_info("view_scores", TensorProto.FLOAT, ["N", "V"])
    mask = helper.make_tensor_value_info("view_mask", TensorProto.BOOL, ["N", "V"])
    limit = helper.make_tensor_value_info("limit", TensorProto.INT64, [1])
    ranked_scores = helper.make_tensor_value_info("ranked_scores", TensorProto.FLOAT, ["K"])
    ranked_indices = helper.make_tensor_value_info("ranked_indices", TensorProto.INT64, ["K"])
    candidate_scores = helper.make_tensor_value_info("candidate_scores", TensorProto.FLOAT, ["N"])
    best_view = helper.make_tensor_value_info("best_view_indices", TensorProto.INT64, ["N"])
    top_margin = helper.make_tensor_value_info("top1_margin", TensorProto.FLOAT, [])
    top_score = helper.make_tensor_value_info("top_score", TensorProto.FLOAT, [])

    invalid_score = numpy_helper.from_array(np.array(-1.0e9, dtype="float32"), "invalid_score")
    top2_k = numpy_helper.from_array(np.array([2], dtype="int64"), "top2_k")
    zero_i64 = numpy_helper.from_array(np.array(0, dtype="int64"), "zero_i64")
    one_i64 = numpy_helper.from_array(np.array(1, dtype="int64"), "one_i64")
    two_i64 = numpy_helper.from_array(np.array(2, dtype="int64"), "two_i64")
    zero_float = numpy_helper.from_array(np.array(0.0, dtype="float32"), "zero_float")
    axes_rows = numpy_helper.from_array(np.array([1], dtype="int64"), "axes_rows")
    nodes = [
        helper.make_node("Where", ["view_mask", "view_scores", "invalid_score"], ["masked_view_scores"]),
        helper.make_node("ReduceMax", ["masked_view_scores", "axes_rows"], ["candidate_scores"], keepdims=0),
        helper.make_node("ArgMax", ["masked_view_scores"], ["best_view_indices"], axis=1, keepdims=0, select_last_index=0),
        helper.make_node("TopK", ["candidate_scores", "limit"], ["ranked_scores", "ranked_indices"], axis=0, largest=1, sorted=1),
        helper.make_node("TopK", ["candidate_scores", "top2_k"], ["top2_scores", "top2_indices"], axis=0, largest=1, sorted=1),
        helper.make_node("Gather", ["top2_scores", "zero_i64"], ["top1"], axis=0),
        helper.make_node("Gather", ["top2_scores", "one_i64"], ["top2"], axis=0),
        helper.make_node("Sub", ["top1", "top2"], ["raw_margin"]),
        helper.make_node("Cast", ["view_mask"], ["mask_i64"], to=TensorProto.INT64),
        helper.make_node("ReduceSum", ["mask_i64", "axes_rows"], ["views_per_candidate"], keepdims=0),
        helper.make_node("Greater", ["views_per_candidate", "zero_i64"], ["candidate_valid_bool"]),
        helper.make_node("Cast", ["candidate_valid_bool"], ["candidate_valid_i64"], to=TensorProto.INT64),
        helper.make_node("ReduceSum", ["candidate_valid_i64"], ["valid_candidate_count"], keepdims=0),
        helper.make_node("GreaterOrEqual", ["valid_candidate_count", "two_i64"], ["has_margin_bool"]),
        helper.make_node("Where", ["has_margin_bool", "raw_margin", "zero_float"], ["top1_margin"]),
        helper.make_node("Gather", ["ranked_scores", "zero_i64"], ["top_score"], axis=0),
    ]
    graph = helper.make_graph(
        nodes,
        "braincore_candidate_selection_v1",
        [scores, mask, limit],
        [ranked_scores, ranked_indices, candidate_scores, best_view, top_margin, top_score],
        initializer=[invalid_score, top2_k, zero_i64, one_i64, two_i64, zero_float, axes_rows],
    )
    model = helper.make_model(
        graph,
        producer_name="brain-candidate-selection",
        producer_version="1",
        opset_imports=[helper.make_opsetid("", 18)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "models/candidate-ranking/candidate-selection.onnx")
    args = parser.parse_args()
    result = export(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
