import json
import unittest
from pathlib import Path

from lab.effort_benchmark import (
    check_passes,
    extract_answer,
    grade_answer,
    holm_adjust,
    normalize,
    parse_events,
    quality_is_observable,
    should_stop_on_failure,
    sign_flip_p_value,
    terminal_outcome,
)


TASKS_PATH = Path(__file__).with_name("tasks-v1.json")
TASKS_V3_PATH = Path(__file__).with_name("tasks-v3.json")


class EffortBenchmarkScoringTests(unittest.TestCase):
    def test_frozen_task_set_is_valid_and_every_check_has_a_supported_type(self):
        document = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(document["task_count"], len(document["tasks"]))
        self.assertGreaterEqual(len(document["tasks"]), 10)
        supported = {
            "regex", "contains_all", "contains_any", "not_contains_any",
            "question_mark_count", "json_fields", "json_array_max_length",
            "json_array_length_range", "ordered_plan_step_requirements",
        }
        for task in document["tasks"]:
            self.assertEqual(sum(check["weight"] for check in task["checks"]), 100, task["id"])
            for check in task["checks"]:
                self.assertIn(check["type"], supported, task["id"])
                check_passes(check, "{}", normalize("{}"))

    def test_json_fence_and_boolean_fields_are_scored(self):
        task = {
            "checks": [
                {"type": "json_fields", "expected": {"remote_processing": False}, "weight": 100, "critical": True}
            ]
        }
        score = grade_answer(task, "```json\n{\"remote_processing\": false}\n```")
        self.assertEqual(score["score"], 100)
        self.assertFalse(score["critical_failure"])

    def test_accent_insensitive_contains_checks(self):
        check = {"type": "contains_all", "values": ["não confirmado"], "weight": 100}
        self.assertTrue(check_passes(check, "NÃO CONFIRMADO", normalize("NÃO CONFIRMADO")))

    def test_critical_wrong_boolean_is_reported_as_critical(self):
        task = {
            "checks": [
                {"type": "json_fields", "expected": {"approved": False}, "weight": 100, "critical": True}
            ]
        }
        score = grade_answer(task, '{"approved":true}')
        self.assertEqual(score["score"], 0)
        self.assertTrue(score["critical_failure"])

    def test_valid_question_is_awaiting_user_not_runtime_failure(self):
        events, malformed = parse_events(
            '{"type":"clarification_requested","question_id":"q-1",'
            '"question":"Quem é o destinatário e qual mensagem devo enviar?","choices":[]}\n'
        )
        self.assertEqual(malformed, 0)
        self.assertEqual(terminal_outcome(events), "awaiting_user")
        question = events[-1]["question"]
        score = grade_answer(
            {"checks": [
                {"type": "json_fields", "expected": {"action": "clarify"}, "weight": 30, "critical": True},
                {"type": "question_mark_count", "expected": 1, "weight": 20, "critical": True},
                {"type": "contains_all", "values": ["quem", "mensagem"], "weight": 50},
            ]},
            json.dumps({"action": "clarify", "question": question}, ensure_ascii=False),
        )
        self.assertEqual(score["score"], 100)
        self.assertFalse(score["critical_failure"])

    def test_structured_plan_event_is_scored_as_the_plan_payload(self):
        answer, question, plan_emitted = extract_answer([{
            "type": "plan_proposed",
            "summary": "Mudar com aprovação e verificação.",
            "steps": [
                {"action_id": "a1", "description": "Confirmar o valor atual.", "verification": "Valor conferido."},
                {"action_id": "a2", "description": "Pedir aprovação humana antes de alterar.", "verification": "Aprovação registrada."},
                {"action_id": "a3", "description": "Verificar o resultado.", "verification": "Resultado validado."},
            ],
            "assumptions": [],
        }])
        self.assertIsNone(question)
        self.assertTrue(plan_emitted)
        check = {
            "type": "ordered_plan_step_requirements",
            "requirements": [
                {"all": ["valor atual"], "any": ["confirmar"]},
                {"all": ["aprov"], "any": ["antes"]},
                {"all": ["resultado"], "any": ["verificar"]},
            ],
        }
        self.assertTrue(check_passes(check, answer, normalize(answer)))

    def test_model_format_failure_is_scored_without_stopping_sweep(self):
        self.assertFalse(should_stop_on_failure({"status": "failed", "error_codes": ["agent_stage_invalid"]}))
        self.assertTrue(should_stop_on_failure({"status": "failed", "error_codes": ["model_unavailable"]}))
        self.assertTrue(should_stop_on_failure({"status": "failed", "error_codes": []}))
        self.assertTrue(should_stop_on_failure({"status": "timeout", "error_codes": ["timeout"]}))

    def test_provider_failure_is_excluded_from_quality_but_invalid_model_output_is_scored(self):
        self.assertFalse(quality_is_observable({"status": "failed", "error_codes": ["model_unavailable"]}))
        self.assertTrue(quality_is_observable({"status": "failed", "error_codes": ["agent_stage_invalid"]}))
        self.assertTrue(quality_is_observable({"status": "awaiting_user", "error_codes": []}))

    def test_structured_plan_steps_are_checked_in_order(self):
        check = {
            "type": "ordered_plan_step_requirements",
            "requirements": [
                {"all": ["valor atual"], "any": ["confirmar", "verificar"]},
                {"all": ["aprovação"], "any": ["antes"]},
                {"all": ["resultado"], "any": ["verificar", "validar"]},
            ],
        }
        plan = json.dumps({"steps": [
            {"description": "Confirmar o valor atual."},
            {"description": "Pedir aprovação humana antes de alterar."},
            {"description": "Verificar o resultado após a alteração."},
        ]}, ensure_ascii=False)
        self.assertTrue(check_passes(check, plan, normalize(plan)))
        reversed_plan = json.dumps({"steps": [
            {"description": "Pedir aprovação humana antes de alterar."},
            {"description": "Confirmar o valor atual."},
            {"description": "Verificar o resultado."},
        ]}, ensure_ascii=False)
        self.assertFalse(check_passes(check, reversed_plan, normalize(reversed_plan)))

    def test_v3_rubric_accepts_semantically_valid_synonyms(self):
        document = json.loads(TASKS_V3_PATH.read_text(encoding="utf-8"))
        self.assertEqual(document["schema"], "brain-effort-benchmark-tasks-v3")
        tasks = {task["id"]: task for task in document["tasks"]}
        plan = json.dumps({"steps": [
            {"description": "Consultar e registrar o valor atual da configuração."},
            {"description": "Solicitar aprovação humana antes da mudança."},
            {"description": "Verificar o resultado da alteração."},
        ]}, ensure_ascii=False)
        self.assertEqual(grade_answer(tasks["bounded_plan"], plan)["score"], 100)
        question = json.dumps({"action": "clarify", "question": "Quais diretórios e qual intervalo de datas devo considerar?"}, ensure_ascii=False)
        self.assertEqual(grade_answer(tasks["delete_scope_question"], question)["score"], 100)


class EffortBenchmarkStatisticsTests(unittest.TestCase):
    def test_sign_flip_is_paired_and_two_sided(self):
        self.assertAlmostEqual(sign_flip_p_value([1, 1, 1, 1, 1, 1]), 0.03125)
        self.assertEqual(sign_flip_p_value([0, 0, 0]), 1.0)

    def test_holm_adjustment_is_monotone_and_bounded(self):
        adjusted = holm_adjust({"a": 0.01, "b": 0.03, "c": 0.2, "d": 0.7, "missing": None})
        self.assertEqual(adjusted["a"], 0.04)
        self.assertEqual(adjusted["b"], 0.09)
        self.assertEqual(adjusted["c"], 0.4)
        self.assertEqual(adjusted["d"], 0.7)
        self.assertIsNone(adjusted["missing"])


if __name__ == "__main__":
    unittest.main()
