"""Protocol and safety checks for the complex frontend comparison."""
from __future__ import annotations

from models.loran.evaluation.codex import complex_project as study
from models.loran.evaluation.codex.run import canonical, inventory, sha


def test_protocol_freezes_balanced_arms_and_real_checkpoint(tmp_path):
    root = tmp_path / "neutral-ui-01"
    protocol = study._protocol(root)

    assert protocol["repetitions"] == 2
    assert protocol["max_parallelism"] == 1
    assert len(protocol["schedule"]) == 6
    for rep in (1, 2):
        cells = [row for row in protocol["schedule"] if row["rep"] == rep]
        assert {row["arm"] for row in cells} == set(study.ARMS)
    assert protocol["provenance"]["model_sha256"] == sha(
        (study.WORKSPACE_ROOT / study.MODEL_RELATIVE).read_bytes()
    )
    assert protocol["loran_decision"]["strategy"] == "defensive_validation"
    assert protocol["loran_decision"]["frozen_before_any_build"] is True
    assert protocol["requires_final_answer_capture"] is True
    assert protocol["source_files"] == inventory(root / "baseline" / "frontend")
    assert protocol["provenance"]["source_sha256"] == sha(
        canonical(inventory(root / "baseline"))
    )
    assert protocol["provenance"]["scoring_sha256"] == sha(
        study.SCORING_PATH.read_bytes()
    )
    assert (root / "baseline" / "COMPLEX_PROJECT_SCORING.md").is_file()
    assert len({row["prompt_sha256"] for row in protocol["phase_prompts"]}) == 3


def test_scope_check_allows_product_files_and_rejects_other_changes(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "frontend").mkdir()
    (workspace / "frontend" / "app").mkdir()
    (workspace / "frontend" / "app" / "index.html").write_text("base", encoding="utf-8")
    before = inventory(workspace)

    page = workspace / "frontend" / "app" / "index.html"
    page.write_text("updated", encoding="utf-8")
    feature = workspace / "frontend" / "app" / "research-lab"
    feature.mkdir()
    (feature / "index.html").write_text("feature", encoding="utf-8")
    (workspace / "PRODUCT_PLAN.md").write_text("plan", encoding="utf-8")
    assert study._find_edits(before, workspace, allow_plan=True)["valid"] is True

    (workspace / "frontend" / "app.js").write_text("out of scope", encoding="utf-8")
    result = study._find_edits(before, workspace, allow_plan=True)
    assert result["valid"] is False
    assert result["forbidden_files"] == ["frontend/app.js"]


def test_usage_totals_preserve_missing_values_as_unknown():
    phases = [
        {"gateway_result": {"usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}},
        {"gateway_result": {"usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}}},
    ]
    assert study._sum_usage(phases) == {
        "input_tokens": 30,
        "cached_input_tokens": None,
        "output_tokens": 12,
        "total_tokens": 42,
    }


def test_cell_aggregator_writes_a_completed_record_without_live_cli(tmp_path, monkeypatch):
    root = tmp_path / "study"
    baseline = root / "baseline"
    (baseline / "frontend" / "app").mkdir(parents=True)
    (baseline / "frontend" / "app" / "index.html").write_text("base", encoding="utf-8")
    (baseline / "COMPLEX_PROJECT.md").write_text("brief", encoding="utf-8")
    (baseline / "COMPLEX_PROJECT_SCORING.md").write_text("rubric", encoding="utf-8")
    frozen = inventory(baseline)
    spec = {
        "loran_decision": {"strategy": "defensive_validation"},
        "provenance": {"source_sha256": sha(canonical(frozen))},
    }
    gateway_result = {
        "status": "completed", "wall_ms": 12, "cli_process_ms": 10,
        "sandbox_preflight_ms": 2, "usage": {"input_tokens": 4, "output_tokens": 2,
                                             "cached_input_tokens": 1, "total_tokens": 6},
        "event_telemetry": {"tool_started": {}, "tool_completed": {},
                            "quiet_interval_count_over_2s": 0,
                            "longest_between_event_interval_ms": 5},
    }

    def fake_phase(_work, _folder, phase, _prompt, _gap):
        return {"phase": phase["id"], "role": phase["role"],
                "gateway_result": gateway_result, "final_answer": "Done",
                "inter_phase_host_gap_from_previous_ms": None}

    monkeypatch.setattr(study, "_phase_result", fake_phase)
    record = study._execute_cell(root, spec, {"run_id": "build-01", "rep": 1, "arm": "pure"})

    assert record["execution_ok"] is True
    assert record["final_answer"] == "Done"
    assert record["usage"]["total_tokens"] == 6
    assert (root / "runs" / "build-01" / "record.json").is_file()
