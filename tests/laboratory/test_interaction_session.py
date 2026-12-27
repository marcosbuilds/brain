import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lab.browser_agent import BrowserNavigationAgent
from lab.task_runtime import (
    TaskPlan, TaskRuntime, classify_interaction_request, interaction_phases_from_classification,
    validate_planner_interaction_contract, _request_evidence_spans, _validated_cycle_count,
)
from lab.terminal import BrainLabTerminal


def phase(identifier, actor, goal, criteria):
    return {
        "id": identifier,
        "actor": actor,
        "role": f"participant-{identifier}",
        "goal": goal,
        "completion_criteria": [criteria],
        "action_budget": 8,
    }


def snapshot(snapshot_id, revision, *, classes="base", selected=False):
    return {
        "status": "ok", "snapshot_id": snapshot_id, "state_revision": revision,
        "page": {"title": "Shared activity", "url": "https://example.test/"},
        "text": "Current actor: participant A",
        "elements": [
            {"id": 1, "region_id": "region-1", "tag": "button", "role": "gridcell",
             "text": "choice one", "classes": classes, "cursor": "pointer", "disabled": False,
             "selected": selected, "checked": False, "draggable": False},
            {"id": 2, "region_id": "region-1", "tag": "button", "role": "gridcell",
             "text": "choice two", "classes": "base", "cursor": "pointer", "disabled": False,
             "selected": False, "checked": False, "draggable": False},
            {"id": 3, "region_id": "region-2", "tag": "button", "role": "button",
             "text": "settings", "classes": "auxiliary", "cursor": "pointer", "disabled": False,
             "selected": False, "checked": False, "draggable": False},
        ],
        "surfaces": [],
        "regions": [
            {"id": "region-1", "role": "grid", "label": "Shared activity", "rect": {"x": 0, "y": 0, "width": 500, "height": 400}},
            {"id": "region-2", "role": "toolbar", "label": "Controls", "rect": {"x": 0, "y": 0, "width": 500, "height": 40}},
        ],
    }


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return {"content": json.dumps(self.responses.pop(0)), "tool_calls": []}


class CapturingAgentProvider:
    def __init__(self):
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {"content": "inspect the current choice list", "tool_calls": []}


class FakeToolProvider:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {"content": None, "tool_calls": [{
            "function": {
                "name": "classify_interaction_request",
                "arguments": json.dumps(self.payload),
            },
        }]}


class FakeBrowserTask:
    def __init__(self, changes):
        self.changes = list(changes)
        self.wait_calls = []

    def wait_for_change(self, snapshot_id, timeout_ms):
        self.wait_calls.append((snapshot_id, timeout_ms))
        return self.changes.pop(0)

    def cancel(self):
        return {"status": "cancelled"}


class IteratedInteractionBrowser:
    """Session-shaped browser fixture with a loading snapshot and live handoffs."""

    def __init__(self):
        self.target_id = None
        self.kept_open = False
        self.snapshot_id = 0
        self.revision = 0
        self.clicks = 0
        self.wait_calls = []
        self._wait_results = []

    def _snapshot(self, actor=None):
        self.snapshot_id += 1
        self.revision += 1
        value = snapshot(self.snapshot_id, f"live-r{self.revision}", classes="base grab")
        value["page"]["url"] = "https://example.test/"
        value["state"] = {"ready": "complete", "live": [] if actor is None else [
            {"role": "status", "text": f"{actor} acts"},
        ]}
        value["text"] = f"Current actor: {actor or 'unreported'}"
        self.snapshot_id = value["snapshot_id"]
        return value

    def open(self, url, visibility="background"):
        self.target_id = "session-fixture"
        return self._snapshot()

    def inspect(self):
        return self._snapshot("First participant")

    def click(self, snapshot_id, element_id):
        self.clicks += 1
        # The page reports the other role after an accepted direct action.
        self._wait_results.extend([
            self._snapshot("Second participant"),
            self._snapshot("First participant"),
        ])
        return self._snapshot("Second participant")

    def wait_for_change(self, snapshot_id, timeout_ms):
        self.wait_calls.append((snapshot_id, timeout_ms))
        if not self._wait_results:
            return {"status": "waiting", "snapshot_id": snapshot_id}
        return self._wait_results.pop(0)

    def cancel(self):
        return {"status": "cancelled"}


class RespondInteractionProvider:
    """Model fixture chooses observed tools; terminal owns actor transitions."""

    def __init__(self, assistant_actions=2):
        self.assistant_actions_remaining = assistant_actions
        self.opened = False
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        tools = kwargs.get("tools") if isinstance(kwargs.get("tools"), list) else []
        by_name = {item.get("function", {}).get("name"): item for item in tools
                   if isinstance(item, dict) and isinstance(item.get("function"), dict)}
        if "browser_open" in by_name and not self.opened:
            self.opened = True
            call = {"name": "browser_open", "arguments": {
                "url": "https://example.test/", "visibility": "background",
                "planned_effect": "Open the user-provided shared activity.",
            }}
        elif self.assistant_actions_remaining and "browser_click" in by_name:
            schema = by_name["browser_click"]["function"]["parameters"]["properties"]
            refs = schema["choice_ref"]["enum"]
            snapshot_ids = schema["snapshot_id"]["enum"]
            self.assistant_actions_remaining -= 1
            call = {"name": "browser_click", "arguments": {
                "snapshot_id": snapshot_ids[0], "choice_ref": refs[0],
                "planned_effect": "Make one direct choice in the assigned role.",
            }}
        else:
            return {"content": "Pause after two observed pairs.", "tool_calls": []}
        return {"content": None, "tool_calls": [{
            "id": f"model-call-{len(self.calls)}", "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
        }]}


class FakeRanker:
    def __init__(self):
        self.query = ""
        self.candidates = []

    def rank(self, query, candidates, *, mode, limit):
        self.query = query
        self.candidates = list(candidates)
        return {
            "status": "ok", "mode": mode, "model": "fake-local-model",
            "decision_graph": "fake-selection-graph",
            "selection": {"top1_margin": 0.2, "top_score": 0.8, "score_kind": "test"},
            "hits": [{"id": item.id, "score": 0.8 - index / 100, "matched_facet": "classes"}
                     for index, item in enumerate(reversed(self.candidates))][:limit],
        }


class FakeSkills:
    def load(self, areas):
        return None


class FakeCorrections:
    def active_context(self, platform, areas):
        return []


class FakeTeam:
    def prepare(self, owner, request, timestamp):
        return SimpleNamespace(prepared=SimpleNamespace(task_areas=[]))

    def complete(self, turn, adapter, transport):
        return transport([{"role": "user", "content": "run the planned task"}])


def satisfied(criterion, quote, snapshot_id, revision, source_index=1):
    return {
        "status": "satisfied",
        "evidence": [{"criterion": criterion, "source_index": source_index, "quote": quote}],
        "current_snapshot_id": snapshot_id,
        "current_state_revision": revision,
    }


class InteractionSessionTests(unittest.TestCase):
    def test_request_only_classifier_builds_roles_from_literal_spans(self):
        request = "Let's alternate turns. You take the first role; I take the other role until the activity ends."
        payload = {
            "kind": "alternating",
            "assistant_role": "first role", "assistant_role_quote": "You take the first role",
            "external_role": "other role", "external_role_quote": "I take the other role",
            "assistant_goal": "Perform one direct action for the assigned role",
            "assistant_completion": "The observed state shows the action and the other role active",
            "external_goal": "Wait for the other participant's direct action",
            "external_completion": "The observed state shows their action and the assistant role active",
            "end_condition": "the requested activity visibly ends",
            "clarification": "",
        }
        classification, status = classify_interaction_request(
            FakeProvider([payload]), request,
        )

        self.assertEqual(status, "ok")
        phases = interaction_phases_from_classification(classification)
        self.assertEqual(len(phases), 2)
        self.assertEqual([item["actor"] for item in phases], ["assistant", "external"])
        self.assertEqual(phases[0]["role_evidence"], "You take the first role")
        self.assertEqual(phases[1]["role_evidence"], "I take the other role")

    def test_finite_classifier_result_gets_one_independent_recheck(self):
        request = "You choose first; I choose next, and we keep taking turns until we finish."
        finite = {"kind": "finite", "requested_cycles": None, "clarification": ""}
        alternating = {
            "kind": "alternating", "requested_cycles": None,
            "assistant_role": "first", "assistant_role_quote": "You choose first",
            "external_role": "next", "external_role_quote": "I choose next",
            "assistant_goal": "Make the choice for the assigned role",
            "assistant_completion": "The observed state shows the assistant choice and external role active",
            "external_goal": "Wait for the external participant's choice",
            "external_completion": "The observed state shows the external choice and assistant role active",
            "end_condition": "the participants finish", "clarification": "",
        }
        provider = FakeProvider([finite, alternating])

        classification, status = classify_interaction_request(provider, request)

        self.assertEqual(status, "ok:rechecked_alternating")
        self.assertEqual(classification["kind"], "alternating")
        self.assertEqual(len(provider.calls), 2)

    def test_classifier_selects_literal_evidence_by_id(self):
        request = "You take the first role and I take the other role until the activity ends."
        spans = _request_evidence_spans(request)
        assistant_span = next(item for item in spans if "first role" in item["text"])
        external_span = next(item for item in spans if "other role" in item["text"] and item["id"] != assistant_span["id"])
        payload = {
            "kind": "alternating", "assistant_role": "first", "assistant_role_span_id": assistant_span["id"],
            "external_role": "other", "external_role_span_id": external_span["id"],
            "assistant_goal": "Take the assigned assistant action",
            "assistant_completion": "The observed state gives the other role control",
            "external_goal": "Wait for the other participant's action",
            "external_completion": "The observed state gives the assistant role control",
            "end_condition": "the activity ends", "requested_cycles": "", "clarification": "",
        }
        provider = FakeToolProvider(payload)

        classification, status = classify_interaction_request(provider, request)

        self.assertEqual(status, "ok")
        self.assertEqual(classification["assistant_role_quote"], assistant_span["text"])
        self.assertEqual(classification["external_role_quote"], external_span["text"])
        self.assertEqual(provider.calls[0][1]["tool_choice"]["function"]["name"], "classify_interaction_request")

    def test_planner_contract_is_accepted_only_with_literal_role_spans(self):
        request = "You take the first role and I take the other role."
        plan = TaskPlan(
            mode="task", requires_browser=True,
            interaction_phases=[
                {"id": "a", "actor": "assistant", "role": "first", "role_evidence": "You take the first role",
                 "goal": "take first turn", "completion_criteria": ["state changed"], "action_budget": 8},
                {"id": "e", "actor": "external", "role": "other", "role_evidence": "I take the other role",
                 "goal": "wait for other turn", "completion_criteria": ["state changed"], "action_budget": 8},
            ],
        )

        self.assertTrue(validate_planner_interaction_contract(plan, request))
        self.assertEqual(plan.interaction_classification_status, "planner_contract_validated")
        plan.interaction_phases[0]["role_evidence"] = "The page contains a board"
        self.assertFalse(validate_planner_interaction_contract(plan, request))

    def test_cycle_count_requires_a_generic_turn_unit_and_ignores_url_numbers(self):
        self.assertIsNone(_validated_cycle_count(5, "one game", "play one game together"))
        self.assertIsNone(_validated_cycle_count(4, "https://example.test/4/rounds", "open https://example.test/4/rounds"))
        self.assertIsNone(_validated_cycle_count(4, "four rounds", "we alternate for four rounds"))
        self.assertEqual(_validated_cycle_count(3, "3 turnos", "vamos alternar por 3 turnos"), 3)

    def test_classifier_cycle_count_requires_selected_literal_digit_span(self):
        request = "You take the first role and I take the other role for exactly 3 cycles."
        spans = _request_evidence_spans(request)
        cycle_span = next(item for item in spans if "3 cycles" in item["text"])
        assistant_span = next(item for item in spans if "first role" in item["text"])
        external_span = next(item for item in spans if "other role" in item["text"])
        payload = {
            "kind": "alternating", "assistant_role_span_id": assistant_span["id"],
            "external_role_span_id": external_span["id"], "assistant_goal": "take the first turn",
            "assistant_completion": "state changes", "external_goal": "wait for the other participant",
            "external_completion": "state changes", "end_condition": "the requested activity ends",
            "requested_cycles": "3", "requested_cycles_span_id": cycle_span["id"], "clarification": "",
        }
        classification, status = classify_interaction_request(FakeToolProvider(payload), request)
        self.assertEqual(status, "ok")
        self.assertEqual(classification["requested_cycles"], 3)

    def test_respond_pipeline_installs_pair_without_opening_browser(self):
        request = "You take the first role and I take the other; we alternate until the task is done."
        payload = {
            "kind": "alternating", "requested_cycles": None,
            "assistant_role": "first role", "assistant_role_quote": "You take the first role",
            "external_role": "other", "external_role_quote": "I take the other",
            "assistant_goal": "Take one action during the assigned role",
            "assistant_completion": "The observed transition gives the other role control",
            "external_goal": "Wait for the other participant's action",
            "external_completion": "The observed transition gives the assistant role control",
            "end_condition": "the task is done", "clarification": "",
        }
        provider = FakeProvider([payload])
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.provider = provider
        terminal.active_task_runtime = None
        terminal.history = []
        terminal.session_task_history = []
        terminal._semantic_context_instance = None
        terminal.semantic_context_status = "not_checked"
        terminal.semantic_context_model = None
        terminal.planner_status = "not_checked"
        terminal.interaction_classifier_status = "not_checked"
        terminal.platform = "web"
        terminal.skills = FakeSkills()
        terminal.corrections = FakeCorrections()
        terminal.team = FakeTeam()
        terminal.adapter = object()
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal._get_semantic_context = lambda: None
        terminal._available_browser_tools = lambda: []
        started = []
        delivered = []
        terminal._continue_model = lambda *args, **kwargs: (
            started.append(kwargs["task_runtime"]) or "simulated browser loop; no Chrome used"
        )
        terminal._deliver_answer = lambda req, answer: delivered.append(answer)
        planned = TaskPlan(
            mode="task", requires_browser=True, success_criteria=["the task is done"],
            steps=["Open the provided target", "perform the assigned turn"],
        )

        with patch("lab.terminal.plan_task", return_value=(planned, "ok")):
            terminal.respond(request)

        self.assertEqual(len(started), 1)
        task = started[0]
        self.assertEqual([phase["actor"] for phase in task.plan.interaction_phases], ["assistant", "external"])
        self.assertEqual(task.current_phase["actor"], "assistant")
        self.assertIsNone(task.plan.interaction_cycle_limit)
        self.assertEqual(terminal.interaction_classifier_status, "ok")
        self.assertEqual(len(delivered), 1)

    def test_respond_hydrates_live_actor_and_runs_two_pairs_without_out_of_role_gestures(self):
        request = (
            "You take the first role and I take the second role. We alternate until the activity ends. "
            "Use https://example.test/"
        )
        provider = RespondInteractionProvider(assistant_actions=2)
        class DelayedSignalBrowser(IteratedInteractionBrowser):
            waiting_for_initial_signal = True

            def inspect(self):
                return self._snapshot(None)

            def wait_for_change(self, snapshot_id, timeout_ms):
                if self.waiting_for_initial_signal and self.clicks == 0:
                    self.wait_calls.append((snapshot_id, timeout_ms))
                    self.waiting_for_initial_signal = False
                    return self._snapshot("First participant")
                return super().wait_for_change(snapshot_id, timeout_ms)

        browser_task = DelayedSignalBrowser()
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.provider = provider
        terminal.browser_task = browser_task
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.active_task_runtime = None
        terminal.history = []
        terminal.session_task_history = []
        terminal._semantic_context_instance = None
        terminal.semantic_context_status = "not_checked"
        terminal.semantic_context_model = None
        terminal.planner_status = "not_checked"
        terminal.interaction_classifier_status = "not_checked"
        terminal.platform = "web"
        terminal.skills = FakeSkills()
        terminal.corrections = FakeCorrections()
        terminal.team = FakeTeam()
        terminal.adapter = object()
        terminal._get_semantic_context = lambda: None
        delivered = []
        terminal._deliver_answer = lambda req, answer: delivered.append(answer)
        first = phase("assistant-role", "assistant", "make one direct choice", "control passes to the partner")
        first["role"] = "first participant"
        first["role_evidence"] = "You take the first role"
        second = phase("partner-role", "external", "wait for the partner choice", "control returns to the assistant")
        second["role"] = "second participant"
        second["role_evidence"] = "I take the second role"
        planned = TaskPlan(
            mode="task", requires_browser=True, interaction_classification="alternating",
            interaction_end_condition="the activity ends", success_criteria=["the activity ends"],
            interaction_phases=[first, second], destinations=["https://example.test/"],
            steps=[first["goal"], second["goal"]],
        )

        with patch("lab.terminal.plan_task", return_value=(planned, "ok")):
            terminal.respond(request)

        task = terminal.active_task_runtime
        self.assertIsNotNone(task)
        self.assertEqual(browser_task.clicks, 2)
        self.assertEqual(task.phase_index, 4)
        self.assertEqual(task.interaction_cycles_completed, 2)
        self.assertEqual([entry["to_actor"] for entry in task.phase_transition_history],
                         ["external", "assistant", "external", "assistant"])
        self.assertEqual(len(browser_task.wait_calls), 5)
        self.assertEqual(browser_task.wait_calls[0][1], 5_000)
        self.assertEqual(task.current_phase["actor"], "assistant")
        self.assertEqual(len(delivered), 1)

    def test_respond_times_out_passive_actor_hydration_without_calling_model_again(self):
        request = (
            "You take the first role and I take the second role. We alternate until the activity ends. "
            "Use https://example.test/"
        )
        provider = RespondInteractionProvider(assistant_actions=0)

        class NeverHydratesBrowser(IteratedInteractionBrowser):
            inspections = 0

            def inspect(self):
                self.inspections += 1
                return self._snapshot(None)

            def wait_for_change(self, snapshot_id, timeout_ms):
                self.wait_calls.append((snapshot_id, timeout_ms))
                return {"status": "waiting", "snapshot_id": snapshot_id}

        browser_task = NeverHydratesBrowser()
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.provider = provider
        terminal.browser_task = browser_task
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.active_task_runtime = None
        terminal.history = []
        terminal.session_task_history = []
        terminal._semantic_context_instance = None
        terminal.semantic_context_status = "not_checked"
        terminal.semantic_context_model = None
        terminal.planner_status = "not_checked"
        terminal.interaction_classifier_status = "not_checked"
        terminal.platform = "web"
        terminal.skills = FakeSkills()
        terminal.corrections = FakeCorrections()
        terminal.team = FakeTeam()
        terminal.adapter = object()
        terminal._get_semantic_context = lambda: None
        delivered = []
        terminal._deliver_answer = lambda req, answer: delivered.append(answer)
        first = phase("assistant-role", "assistant", "make one direct choice", "control passes to the partner")
        first["role"] = "first participant"
        first["role_evidence"] = "You take the first role"
        second = phase("partner-role", "external", "wait for the partner choice", "control returns to the assistant")
        second["role"] = "second participant"
        second["role_evidence"] = "I take the second role"
        planned = TaskPlan(
            mode="task", requires_browser=True, interaction_classification="alternating",
            interaction_end_condition="the activity ends", success_criteria=["the activity ends"],
            interaction_phases=[first, second], destinations=["https://example.test/"],
            steps=[first["goal"], second["goal"]],
        )
        clock_ticks = iter([0.0, 0.0, 5.0, 10.0, 15.0])

        with patch("lab.terminal.plan_task", return_value=(planned, "ok")), \
                patch("lab.terminal.time.monotonic", side_effect=lambda: next(clock_ticks)):
            terminal.respond(request)

        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(browser_task.clicks, 0)
        self.assertEqual(browser_task.inspections, 4)
        self.assertEqual(len(browser_task.wait_calls), 3)
        self.assertEqual(terminal.active_task_runtime.status, "blocked")
        self.assertIn("não consegui confirmar quem está com o controle", delivered[0].lower())

    def test_interaction_effect_is_rejected_if_live_actor_changes_after_model_snapshot(self):
        first = phase("assistant-role", "assistant", "make one direct choice", "control passes")
        first["role"] = "first participant"
        second = phase("partner-role", "external", "wait for the partner", "control returns")
        second["role"] = "second participant"
        task = TaskRuntime("alternate choices", TaskPlan(
            mode="task", interaction_phases=[first, second],
        ))
        current = snapshot(2, "r2")
        current["state"] = {"live": [{"role": "status", "text": "Second participant acts"}]}
        browser_task = IteratedInteractionBrowser()
        browser_task.target_id = "session-fixture"
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_task = browser_task
        terminal.browser_agent = BrowserNavigationAgent(object())
        messages = [{"role": "tool", "content": json.dumps(current)}]
        call = {"function": {"name": "browser_click", "arguments": "{}"}}

        result = terminal._execute_browser_call(call, task_runtime=task, messages=messages)

        self.assertEqual(result["reason"], "interaction_actor_not_confirmed_for_effect")
        self.assertEqual(browser_task.clicks, 0)

    def test_respond_pipeline_fails_closed_on_unclear_interaction(self):
        request = "Inspect the shared activity and act with me if the roles are unclear."
        provider = FakeProvider([{"kind": "unclear", "clarification": "Please clarify the roles."}])
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.provider = provider
        terminal.active_task_runtime = None
        terminal.history = []
        terminal.session_task_history = []
        terminal._semantic_context_instance = None
        terminal.semantic_context_status = "not_checked"
        terminal.semantic_context_model = None
        terminal.planner_status = "not_checked"
        terminal.interaction_classifier_status = "not_checked"
        terminal._get_semantic_context = lambda: None
        terminal._available_browser_tools = lambda: []
        delivered = []
        terminal._deliver_answer = lambda req, answer: delivered.append(answer)
        planned = TaskPlan(mode="task", requires_browser=True, success_criteria=["done"])

        with patch("lab.terminal.plan_task", return_value=(planned, "ok")):
            terminal.respond(request)

        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(delivered), 1)
        self.assertIn("clarify", delivered[0].lower())
        self.assertIsNone(terminal.active_task_runtime)

    def test_runtime_derives_scope_from_opaque_current_choice(self):
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        observed = snapshot(1, "r1")
        messages = [{"role": "tool", "content": json.dumps(observed)}]
        agent = BrowserNavigationAgent(object())
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        props = configured[0]["function"]["parameters"]["properties"]
        ref = props["choice_ref"]["enum"][0]

        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_agent = agent
        arguments = {"snapshot_id": 1, "choice_ref": ref}
        result = terminal._prepare_interaction_scope(
            "browser_click", arguments, ref, task, messages,
        )
        self.assertIsNone(result)
        self.assertEqual(task.active_scope["region_ids"], ["region-1"])
        self.assertEqual(arguments["element_id"], agent.resolve_interaction_choice("browser_click", ref, 1)["target_id"])

        toolbar_task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        toolbar_result = terminal._prepare_interaction_scope(
            "browser_click", {"snapshot_id": 1, "choice_ref": "forged"}, "forged", toolbar_task, messages,
        )
        self.assertEqual(toolbar_result["reason"], "interaction_choice_not_in_current_snapshot")

    def test_dynamic_scope_limits_next_action_to_observed_changed_targets(self):
        before = snapshot(1, "r1")
        after = snapshot(2, "r2", classes="base changed", selected=False)
        after["elements"][0]["cursor"] = "crosshair"
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        task.install_scope({
            "scope_id": "scope-1", "phase_id": "a", "actor": "assistant",
            "evidence": ["Current actor: participant A"], "region_ids": ["region-1"],
            "roles": ["gridcell"], "cursors": ["pointer"], "target_kind": "controls",
            "require_changed_after_action": True, "actions_taken": 1, "last_target_id": 2,
        }, before)
        messages = [{"role": "tool", "content": json.dumps(after)}]
        click_tool = {"type": "function", "function": {
            "name": "browser_click", "parameters": {"type": "object", "properties": {
                "snapshot_id": {"type": "integer"}, "element_id": {"type": "integer"},
                "planned_effect": {"type": "string"},
            }, "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False},
        }}
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=BrowserNavigationAgent(object()),
        )
        props = configured[0]["function"]["parameters"]["properties"]
        self.assertIn("choice_ref", props)
        self.assertNotIn("element_id", props)
        self.assertNotIn("interaction_scope", props)
        self.assertEqual(props["choice_ref"]["enum"], [
            configured[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"][0],
        ])

    def test_initial_interaction_enum_prefers_direct_grab_affordances(self):
        observed = snapshot(9, "r9")
        observed["elements"][0]["cursor"] = "pointer"
        observed["elements"][1]["cursor"] = "grab"
        observed["elements"][2].update({"cursor": "grab", "region_id": "region-2"})
        observed["elements"].append({
            "id": 4, "region_id": "region-1", "tag": "a", "role": "link",
            "href": "https://example.test/other", "text": "other destination",
            "cursor": "grab", "disabled": False,
        })
        observed["regions"][1]["role"] = "toolbar"
        messages = [{"role": "tool", "content": json.dumps(observed)}]
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        click_tool = {"type": "function", "function": {
            "name": "browser_click", "parameters": {"type": "object", "properties": {
                "snapshot_id": {"type": "integer"}, "element_id": {"type": "integer"},
                "planned_effect": {"type": "string"},
            }, "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False},
        }}

        agent = BrowserNavigationAgent(object())
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )

        props = configured[0]["function"]["parameters"]["properties"]
        refs = props["choice_ref"]["enum"]
        self.assertEqual(len(refs), 1)
        chosen = agent.resolve_interaction_choice("browser_click", refs[0], 9)
        self.assertEqual(chosen["target_id"], 2)
        self.assertEqual(chosen["region_id"], "region-1")
        self.assertNotIn("element_id", props)

    def test_snapshot27_partner_actor_control_is_filtered_and_callback_revalidated(self):
        # Projection of the recorded integration6 snapshot-27 click target:
        # element 4 was the observed grab control "preto torre, a8" in region-3.
        observed = {
            "status": "ok", "snapshot_id": 27, "state_revision": "recorded-r27",
            "page": {"title": "Shared activity", "url": "https://example.test/"},
            "state": {"ready": "complete", "live": [{"role": "status", "text": "Brancas jogam."}]},
            "elements": [
                {"id": 4, "region_id": "region-3", "tag": "button", "role": "",
                 "text": "preto torre, a8", "classes": "ConceptBoard_square__Twyfj",
                 "cursor": "grab", "disabled": False, "selected": False, "checked": False},
                {"id": 36, "region_id": "region-3", "tag": "button", "role": "",
                 "text": "branco peão, a4", "classes": "ConceptBoard_square__Twyfj",
                 "cursor": "grab", "disabled": False, "selected": False, "checked": False},
                {"id": 52, "region_id": "region-3", "tag": "button", "role": "",
                 "text": "shared option", "classes": "ConceptBoard_square__Twyfj",
                 "cursor": "grab", "disabled": False, "selected": False, "checked": False},
            ],
            "surfaces": [],
            "regions": [{"id": "region-3", "role": "grid", "label": "Shared activity"}],
        }
        first = phase("assistant", "assistant", "make one direct choice", "state changes")
        first["role"] = "brancas"
        first["role_evidence"] = "You are assigned to the brancas participant"
        second = phase("external", "external", "wait for the other participant", "control returns")
        second["role"] = "pretas"
        second["role_evidence"] = "The other participant is assigned to pretas"
        task = TaskRuntime("coordinate roles", TaskPlan(mode="task", interaction_phases=[first, second]))
        messages = [{"role": "tool", "content": json.dumps(observed)}]
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}
        agent = BrowserNavigationAgent(object())

        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        props = configured[0]["function"]["parameters"]["properties"]
        choices = agent.interaction_choices["browser_click"]
        self.assertEqual({item["target_id"] for item in choices.values()}, {36, 52})
        self.assertNotIn(4, {item["target_id"] for item in choices.values()})

        # Revalidation rejects a forged/stale mapping to the excluded real target.
        agent.interaction_choices["browser_click"]["recorded-partner-target"] = {
            "snapshot_id": 27, "kind": "element", "target_id": 4,
            "region_id": "region-3", "role": "", "cursor": "grab",
            "observed_revision": "recorded-r27",
        }
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_agent = agent
        result = terminal._prepare_interaction_scope(
            "browser_click", {"snapshot_id": 27, "choice_ref": "recorded-partner-target"},
            "recorded-partner-target", task, messages,
        )
        self.assertEqual(result["reason"], "interaction_choice_assigned_to_other_actor")

    def test_role_filter_preserves_neutral_choices_and_other_actor_continuations(self):
        first = phase("mira", "assistant", "choose one item", "the state changes")
        first["role"] = "Mira"
        first["role_evidence"] = "I am Mira, the first participant"
        second = phase("noah", "external", "wait for the other choice", "control returns")
        second["role"] = "Noah"
        second["role_evidence"] = "Noah is the other participant"
        task = TaskRuntime("coordinate roles", TaskPlan(mode="task", interaction_phases=[first, second]))
        before = snapshot(41, "r41")
        before["elements"] = [
            {"id": 10, "region_id": "region-1", "tag": "button", "role": "gridcell",
             "text": "Mira's list", "classes": "base", "cursor": "grab", "disabled": False},
            {"id": 11, "region_id": "region-1", "tag": "button", "role": "gridcell",
             "text": "Noah's list", "classes": "base", "cursor": "grab", "disabled": False},
            {"id": 12, "region_id": "region-1", "tag": "button", "role": "gridcell",
             "text": "Shared list", "classes": "base", "cursor": "grab", "disabled": False},
        ]
        messages = [{"role": "tool", "content": json.dumps(before)}]
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}
        agent = BrowserNavigationAgent(object())
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        self.assertEqual(
            {item["target_id"] for item in agent.interaction_choices["browser_click"].values()},
            {10, 12},
        )

        after = json.loads(json.dumps(before))
        after.update({"snapshot_id": 42, "state_revision": "r42"})
        after["elements"][1]["classes"] = "base changed"
        after["elements"][1]["cursor"] = "pointer"
        task.install_scope({
            "scope_id": "scope-mira", "phase_id": "mira", "actor": "assistant",
            "region_ids": ["region-1"], "roles": ["gridcell"], "cursors": ["grab"],
            "target_kind": "controls", "require_changed_after_action": True,
            "actions_taken": 1, "last_target_id": 10,
        }, before)
        messages.append({"role": "tool", "content": json.dumps(after)})
        continuation_configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        refs = continuation_configured[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"]
        continuation = agent.resolve_interaction_choice("browser_click", refs[0], 42)
        self.assertEqual(continuation["target_id"], 11)
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_agent = agent
        arguments = {"snapshot_id": 42, "choice_ref": refs[0]}
        self.assertIsNone(terminal._prepare_interaction_scope(
            "browser_click", arguments, refs[0], task, messages,
        ))
        self.assertEqual(arguments["element_id"], 11)

    def test_interaction_model_context_shows_only_opaque_focused_choices(self):
        provider = CapturingAgentProvider()
        agent = BrowserNavigationAgent(provider, target_ranking_mode="off")
        older = snapshot(1, "r1")
        latest = snapshot(2, "r2")
        messages = [
            {"role": "system", "content": "operator context"},
            {"role": "user", "content": "choose a direct option"},
            {"role": "tool", "content": json.dumps(older)},
            {"role": "tool", "content": json.dumps(latest)},
        ]
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}

        agent.chat(messages, [click_tool], "required", task_runtime=task)

        model_messages, kwargs = provider.calls[0]
        snapshot_views = [json.loads(item["content"]) for item in model_messages
                          if item.get("role") == "tool" and isinstance(item.get("content"), str)]
        prior_view, latest_view = snapshot_views
        schema = kwargs["tools"][0]["function"]["parameters"]["properties"]
        self.assertEqual(prior_view["elements"], [])
        self.assertEqual(len(latest_view["elements"]), 2)
        self.assertTrue(all("choice_ref" in item and "id" not in item for item in latest_view["elements"]))
        self.assertEqual({item["region_id"] for item in latest_view["elements"]}, {"region-1"})
        self.assertIn("choice_ref", schema)
        self.assertNotIn("element_id", schema)
        self.assertNotIn("interaction_scope", schema)
        self.assertEqual([tool["function"]["name"] for tool in kwargs["tools"]], ["browser_click"])
        self.assertEqual(json.loads(messages[3]["content"])["elements"][0]["id"], 1)

    def test_selected_source_does_not_advance_phase_when_turn_signal_is_unchanged(self):
        before = snapshot(1, "r1")
        before["state"] = {"live": [
            {"role": "", "text": "First participant"},
            {"role": "", "text": "Second participant"},
            {"role": "status", "text": "First participant acts"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        after = snapshot(2, "r2", classes="base selected", selected=True)
        after["state"] = json.loads(json.dumps(before["state"]))
        first = phase("a", "assistant", "first participant", "an action is observed")
        first["role"] = "first participant"
        second = phase("e", "external", "second participant", "the other action is observed")
        second["role"] = "second participant"
        task = TaskRuntime("coordinate turns", TaskPlan(mode="task", interaction_phases=[first, second]))
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.provider = object()
        terminal.browser_task = FakeBrowserTask([])
        task.phase_entry_revision = "r1"
        task.interaction_turn_signal = terminal._interaction_turn_signal(before)
        messages = [
            {"role": "tool", "content": json.dumps(before)},
            {"role": "tool", "content": json.dumps(after)},
        ]

        result = terminal._advance_interaction_phase(task, messages)

        self.assertEqual(result["status"], "not_advanced")
        self.assertEqual(task.phase_index, 0)
        self.assertEqual(task.phase_entry_revision, "r2")

    def test_objective_turn_signal_advances_pair_and_waits_without_evaluator(self):
        before = snapshot(2, "r2")
        before["state"] = {"live": [
            {"role": "", "text": "Second participant"},
            {"role": "", "text": "First participant"},
            {"role": "status", "text": "First participant acts"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        after = snapshot(3, "r3", classes="base moved")
        after["state"] = {"live": [
            {"role": "", "text": "Second participant"},
            {"role": "", "text": "First participant"},
            {"role": "status", "text": "Second participant acts"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        first = phase("a", "assistant", "first participant", "the turn passes")
        first["role"] = "first participant"
        second = phase("e", "external", "second participant", "the turn returns")
        second["role"] = "second participant"
        task = TaskRuntime("coordinate turns", TaskPlan(mode="task", interaction_phases=[first, second]))
        task.phase_entry_revision = "r2"
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        waiter = FakeBrowserTask([{"status": "unavailable", "reason": "test_stop"}])
        terminal.browser_task = waiter
        terminal.provider = object()
        messages = [
            {"role": "tool", "content": json.dumps(before)},
            {"role": "tool", "content": json.dumps(after)},
        ]
        task.interaction_turn_signal = terminal._interaction_turn_signal(before)

        with patch("lab.terminal.evaluate_success", side_effect=AssertionError("objective handoff used an evaluator")):
            result = terminal._advance_interaction_phase(task, messages)

        self.assertEqual(task.phase_index, 1)
        self.assertEqual(task.current_phase["actor"], "external")
        self.assertIsNone(task.active_scope)
        self.assertEqual(task.phase_actions_remaining, task.current_phase["action_budget"])
        self.assertEqual(waiter.wait_calls, [(3, 5_000)])
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(task.can_execute_tool("browser_click")[0])
        self.assertEqual(task.phase_transition_history[-1]["reason"], "observed_turn_signal_changed_to_next_role")
        self.assertEqual(task.phase_transition_history[-1]["state_revision"], "r3")
        self.assertEqual(task.phase_transition_history[-1]["cycle_count"], 0)

    def test_external_wait_resumes_assistant_only_after_role_signal_returns(self):
        external = snapshot(3, "r3")
        external["state"] = {"live": [
            {"role": "", "text": "Second participant"},
            {"role": "", "text": "First participant"},
            {"role": "status", "text": "Second participant acts"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        assistant = snapshot(4, "r4", classes="base partner change")
        assistant["state"] = {"live": [
            {"role": "", "text": "Second participant"},
            {"role": "", "text": "First participant"},
            {"role": "status", "text": "First participant acts"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        first = phase("a", "assistant", "first participant", "the turn passes")
        first["role"] = "first participant"
        second = phase("e", "external", "second participant", "the turn returns")
        second["role"] = "second participant"
        task = TaskRuntime("coordinate turns", TaskPlan(mode="task", interaction_phases=[first, second]))
        task.phase_index = 1
        task.phase_entry_revision = "r3"
        task.phase_wait_remaining_ms = 5_000
        task.interaction_turn_signal = BrainLabTerminal._interaction_turn_signal(external)
        waiter = FakeBrowserTask([assistant])
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_task = waiter
        terminal.provider = object()
        messages = [{"role": "tool", "content": json.dumps(external)}]

        with patch("lab.terminal.evaluate_success", side_effect=AssertionError("objective handoff used an evaluator")):
            result = terminal._advance_interaction_phase(task, messages)

        self.assertEqual(result["status"], "advanced")
        self.assertEqual(task.current_phase["actor"], "assistant")
        self.assertEqual(task.phase_index, 2)
        self.assertEqual(waiter.wait_calls, [(3, 5_000)])
        self.assertEqual(task.phase_transition_history[-1]["reason"], "observed_turn_signal_changed_to_next_role")
        self.assertEqual(task.phase_transition_history[-1]["cycle_count"], 1)
        self.assertIsNone(task.active_scope)
        self.assertEqual(task.phase_actions_remaining, first["action_budget"])

    def test_external_wait_ignores_transient_selection_until_actor_signal_changes(self):
        assistant_before = snapshot(2, "r2")
        assistant_before["state"] = {"live": [
            {"role": "status", "text": "First participant acts"},
            {"role": "", "text": "First participant"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        external = snapshot(3, "r3")
        external["state"] = {"live": [
            {"role": "status", "text": "Second participant acts"},
            {"role": "", "text": "First participant"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        selected = snapshot(4, "r4", classes="base partner-selection", selected=True)
        selected["state"] = json.loads(json.dumps(external["state"]))
        assistant = snapshot(5, "r5", classes="base partner-change")
        assistant["state"] = {"live": [
            {"role": "status", "text": "First participant acts"},
            {"role": "", "text": "First participant"},
            {"role": "", "text": "Both participants share this activity."},
        ]}
        first = phase("assistant", "assistant", "make a choice", "the turn passes")
        first["role"] = "first participant"
        second = phase("external", "external", "wait for partner", "the turn returns")
        second["role"] = "second participant"
        task = TaskRuntime("coordinate turns", TaskPlan(mode="task", interaction_phases=[first, second]))
        task.phase_entry_revision = "r2"
        task.phase_wait_remaining_ms = 10_000
        task.interaction_turn_signal = BrainLabTerminal._interaction_turn_signal(assistant_before)

        class TrackingWaiter(FakeBrowserTask):
            def __init__(self, changes, runtime):
                super().__init__(changes)
                self.runtime = runtime
                self.actor_checks = []

            def wait_for_change(self, snapshot_id, timeout_ms):
                self.actor_checks.append((self.runtime.current_phase["actor"],
                                          self.runtime.can_execute_tool("browser_click")[0]))
                return super().wait_for_change(snapshot_id, timeout_ms)

        waiter = TrackingWaiter([selected, assistant], task)
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_task = waiter
        terminal.provider = object()
        messages = [
            {"role": "tool", "content": json.dumps(assistant_before)},
            {"role": "tool", "content": json.dumps(external)},
        ]

        with patch("lab.terminal.evaluate_success", side_effect=AssertionError("observed turn delta used an evaluator")):
            result = terminal._advance_interaction_phase(task, messages)

        self.assertEqual(result["status"], "advanced")
        self.assertEqual(waiter.actor_checks, [("external", False), ("external", False)])
        self.assertEqual(task.phase_index, 2)
        self.assertEqual(task.interaction_cycles_completed, 1)
        self.assertEqual(task.phase_transition_history[-2]["state_revision"], "r3")
        self.assertEqual(task.phase_transition_history[-1]["state_revision"], "r5")
        self.assertTrue(all(item["reason"] == "observed_turn_signal_changed_to_next_role"
                            for item in task.phase_transition_history[-2:]))
        self.assertIsNone(task.active_scope)
        self.assertEqual(task.phase_actions_remaining, first["action_budget"])

    def test_interaction_scope_callback_accepts_current_enumerated_target(self):
        observed = snapshot(4, "r4")
        observed["elements"][0]["cursor"] = "grab"
        messages = [{"role": "tool", "content": json.dumps(observed)}]
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        agent = BrowserNavigationAgent(object())
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        ref = configured[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"][0]

        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_agent = agent
        arguments = {"snapshot_id": 4, "choice_ref": ref}
        result = terminal._prepare_interaction_scope(
            "browser_click", arguments, ref, task, messages,
        )

        self.assertIsNone(result)
        self.assertEqual(task.active_scope["region_ids"], ["region-1"])
        self.assertIsNone(task.active_scope["last_target_id"])
        self.assertEqual(arguments["element_id"], 1)

        BrainLabTerminal._commit_interaction_effect(
            task, messages, {"status": "blocked"}, "element", 1,
        )
        self.assertIsNone(task.active_scope["last_target_id"])
        BrainLabTerminal._commit_interaction_effect(
            task, messages, {"status": "ok", "state_revision": "r5"}, "element", 1,
        )
        self.assertEqual(task.active_scope["last_target_id"], 1)
        self.assertEqual(task.scope_baseline_snapshot["state_revision"], "r4")

    def test_choice_ref_effect_fingerprints_resolve_target_and_revision(self):
        observed = snapshot(8, "r8")
        messages = [{"role": "tool", "content": json.dumps(observed)}]
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        agent = BrowserNavigationAgent(object())
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        refs = configured[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"]
        self.assertEqual(len(refs), 2)
        calls = [
            {"function": {"name": "browser_click", "arguments": json.dumps({
                "snapshot_id": 8, "choice_ref": ref, "planned_effect": "apply the selected observed choice",
            })}}
            for ref in refs
        ]
        fingerprints = [BrainLabTerminal._effect_fingerprint(
            call, messages, choice_resolver=agent,
        ) for call in calls]
        self.assertTrue(all(isinstance(value, str) for value in fingerprints))
        self.assertNotEqual(fingerprints[0], fingerprints[1])

        self.assertEqual(
            fingerprints[0], BrainLabTerminal._effect_fingerprint(
                calls[0], messages, choice_resolver=agent,
            ),
        )
        next_observation = snapshot(9, "r9")
        next_messages = [*messages, {"role": "tool", "content": json.dumps(next_observation)}]
        configured_next = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], next_messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        next_ref = configured_next[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"][0]
        next_call = {"function": {"name": "browser_click", "arguments": json.dumps({
            "snapshot_id": 9, "choice_ref": next_ref, "planned_effect": "apply the selected observed choice",
        })}}
        repeated_target_fingerprint = BrainLabTerminal._effect_fingerprint(
            next_call, next_messages, choice_resolver=agent,
        )
        self.assertNotIn(repeated_target_fingerprint, fingerprints)

    def test_stale_point_restores_scope_and_fresh_dom_choices_use_fresh_observation(self):
        first = phase("first", "assistant", "make a direct choice", "state changes")
        first["role"] = "first participant"
        first["role_evidence"] = "You take the first participant role"
        second = phase("second", "external", "wait for the other participant", "control returns")
        second["role"] = "second participant"
        second["role_evidence"] = "I take the second participant role"
        task = TaskRuntime("coordinate roles", TaskPlan(
            mode="task", interaction_phases=[first, second],
        ))
        before = {
            "status": "ok", "snapshot_id": 15, "state_revision": "2d9cabb1b1f39472",
            "page": {"title": "Shared activity", "url": "https://example.test/"},
            "state": {"ready": "complete", "live": [
                {"role": "status", "text": "The first participant acts"},
            ]},
            "elements": [],
            "surfaces": [{"id": "surface-86", "region_id": "region-3",
                          "label": "observed visual target", "pointer": True,
                          "pointer_events": True, "disabled": False}],
            "regions": [{"id": "region-3", "role": "canvas", "label": "Shared activity"}],
        }
        point_tool = {"type": "function", "function": {"name": "browser_point", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "surface_id": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
            "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "surface_id", "x", "y", "planned_effect"],
            "additionalProperties": False,
        }}}
        click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
        }}}
        agent = BrowserNavigationAgent(object())
        messages = [{"role": "tool", "content": json.dumps(before)}]
        point_tools = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool, point_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        self.assertEqual([tool["function"]["name"] for tool in point_tools], ["browser_point"])
        point_ref = point_tools[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"][0]

        class PointBrowser(FakeBrowserTask):
            def __init__(self, result):
                super().__init__([])
                self.target_id = "session-fixture"
                self.result = result
                self.point_calls = []

            def point(self, snapshot_id, surface_id, x, y, end_x=None, end_y=None):
                self.point_calls.append((snapshot_id, surface_id, x, y, end_x, end_y))
                return self.result

        browser_task = PointBrowser({"status": "stale_snapshot", "reason": "surface_changed"})
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_task = browser_task
        terminal.browser_agent = agent
        stale_result = terminal._execute_browser_call({"function": {
            "name": "browser_point", "arguments": json.dumps({
                "snapshot_id": 15, "choice_ref": point_ref, "x": 0.5, "y": 0.5,
                "planned_effect": "use the currently observed visual target",
            }),
        }}, task_runtime=task, messages=messages)
        self.assertEqual(stale_result["reason"], "surface_changed")
        self.assertEqual(browser_task.point_calls, [(15, "surface-86", 0.5, 0.5, None, None)])
        self.assertIsNone(task.active_scope)
        self.assertIsNone(task.scope_baseline_snapshot)

        fresh = {
            "status": "ok", "snapshot_id": 16, "state_revision": "e1091a67a4366f45",
            "page": {"title": "Shared activity", "url": "https://example.test/"},
            "state": before["state"],
            "elements": [{"id": 52, "region_id": "region-3", "tag": "button", "role": "gridcell",
                          "text": "current direct choice", "classes": "base", "cursor": "grab",
                          "disabled": False, "selected": False, "checked": False}],
            "surfaces": [], "regions": before["regions"],
        }
        messages.append({"role": "tool", "content": json.dumps(fresh)})
        fresh_tools = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool, point_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        self.assertEqual([tool["function"]["name"] for tool in fresh_tools], ["browser_click"])
        self.assertIsNone(agent.resolve_interaction_choice("browser_point", point_ref, 15))
        self.assertIsNone(agent.resolve_interaction_choice("browser_point", point_ref, 16))
        click_ref = fresh_tools[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"][0]
        current_choice = agent.resolve_interaction_choice("browser_click", click_ref, 16)
        self.assertEqual(current_choice["target_id"], 52)
        self.assertEqual(current_choice["observed_revision"], fresh["state_revision"])

        stale_revision_ref = "old-observation-ref"
        agent.interaction_choices["browser_click"][stale_revision_ref] = {
            "snapshot_id": 16, "kind": "element", "target_id": 52, "region_id": "region-3",
            "role": "gridcell", "cursor": "grab", "observed_revision": before["state_revision"],
        }
        stale_arguments = {"snapshot_id": 16, "choice_ref": stale_revision_ref}
        self.assertEqual(terminal._prepare_interaction_scope(
            "browser_click", stale_arguments, stale_revision_ref, task, messages,
        )["reason"], "interaction_choice_not_in_current_snapshot")
        arguments = {"snapshot_id": 16, "choice_ref": click_ref}
        self.assertIsNone(terminal._prepare_interaction_scope(
            "browser_click", arguments, click_ref, task, messages,
        ))
        self.assertEqual(arguments["element_id"], 52)

    def test_uncertain_point_result_keeps_scope_without_retrying(self):
        observed = {
            "status": "ok", "snapshot_id": 71, "state_revision": "r71",
            "page": {"title": "Shared activity", "url": "https://example.test/"},
            "state": {"ready": "complete", "live": [{"role": "status", "text": "First role acts"}]},
            "elements": [],
            "surfaces": [{"id": "surface-1", "region_id": "region-1", "label": "visual target",
                          "pointer": True, "pointer_events": True, "disabled": False}],
            "regions": [{"id": "region-1", "role": "canvas", "label": "Shared activity"}],
        }
        first = phase("first", "assistant", "make one direct choice", "state changes")
        first["role"] = "first role"
        first["role_evidence"] = "You take the first role"
        second = phase("second", "external", "wait for the partner", "control returns")
        second["role"] = "second role"
        second["role_evidence"] = "I take the second role"
        task = TaskRuntime("coordinate roles", TaskPlan(mode="task", interaction_phases=[first, second]))
        agent = BrowserNavigationAgent(object())
        messages = [{"role": "tool", "content": json.dumps(observed)}]
        point_tool = {"type": "function", "function": {"name": "browser_point", "parameters": {
            "type": "object", "properties": {"snapshot_id": {"type": "integer"},
            "surface_id": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
            "planned_effect": {"type": "string"}},
            "required": ["snapshot_id", "surface_id", "x", "y", "planned_effect"],
            "additionalProperties": False,
        }}}
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [point_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
        )
        ref = configured[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"][0]
        browser_task = FakeBrowserTask([])
        browser_task.target_id = "session-fixture"
        browser_task.point = lambda *args: {"status": "waiting_for_approval", "approval_id": "approval-1"}
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_task = browser_task
        terminal.browser_agent = agent

        result = terminal._execute_browser_call({"function": {
            "name": "browser_point", "arguments": json.dumps({
                "snapshot_id": 71, "choice_ref": ref, "x": 0.5, "y": 0.5,
                "planned_effect": "use the observed visual target",
            }),
        }}, task_runtime=task, messages=messages)

        self.assertEqual(result["status"], "waiting_for_approval")
        self.assertEqual(task.active_scope["target_kind"], "surfaces")
        self.assertEqual(task.active_scope["actions_taken"], 0)

    def test_selection_without_follow_on_releases_untried_direct_choice_only(self):
        def run_case(reveal_follow_on):
            before = snapshot(1, "r1")
            before["state"] = {"live": [{"role": "status", "text": "First participant acts"}]}
            before["elements"] = before["elements"][:2]
            for item in before["elements"]:
                item.update({"cursor": "grab", "classes": "base", "role": "gridcell"})
            if reveal_follow_on:
                before["elements"].append({
                    "id": 3, "region_id": "region-1", "tag": "button", "role": "gridcell",
                    "text": "continuation choice", "classes": "base", "cursor": "default",
                    "disabled": True, "selected": False, "checked": False, "draggable": False,
                })
            after = json.loads(json.dumps(before))
            after.update({"snapshot_id": 2, "state_revision": "r2"})
            after["state"] = {"live": None}
            after["elements"][0].update({"classes": "base active", "selected": True})
            if reveal_follow_on:
                after["elements"][2].update({
                    "classes": "base available", "cursor": "pointer", "disabled": False,
                })
            first = phase("assistant", "assistant", "make a direct choice", "the state progresses")
            first["role"] = "first participant"
            second = phase("external", "external", "wait for the partner", "control returns")
            second["role"] = "second participant"
            task = TaskRuntime("alternate direct choices", TaskPlan(
                mode="task", interaction_phases=[first, second],
            ))
            task.interaction_turn_signal = BrainLabTerminal._interaction_turn_signal(before)
            task.phase_entry_revision = "r1"
            agent = BrowserNavigationAgent(object())
            click_tool = {"type": "function", "function": {"name": "browser_click", "parameters": {
                "type": "object", "properties": {"snapshot_id": {"type": "integer"},
                "element_id": {"type": "integer"}, "planned_effect": {"type": "string"}},
                "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False,
            }}}
            messages = [{"role": "tool", "content": json.dumps(before)}]
            configured = BrowserNavigationAgent.tools_for_latest_snapshot(
                [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
            )
            source_ref = next(ref for ref, choice in agent.interaction_choices["browser_click"].items()
                              if choice["target_id"] == 1)

            class SelectionBrowser(FakeBrowserTask):
                def click(self, snapshot_id, element_id):
                    self.click_target = element_id
                    return after

            browser_task = SelectionBrowser([])
            browser_task.target_id = "session-fixture"
            terminal = BrainLabTerminal.__new__(BrainLabTerminal)
            terminal.browser_task = browser_task
            terminal.browser_agent = agent
            call = {"function": {"name": "browser_click", "arguments": json.dumps({
                "snapshot_id": 1, "choice_ref": source_ref,
                "planned_effect": "apply one observed direct choice",
            })}}
            result = terminal._execute_browser_call(call, task_runtime=task, messages=messages)
            self.assertEqual(result["status"], "ok")
            messages.append({"role": "tool", "content": json.dumps(result)})
            configured_after = BrowserNavigationAgent.tools_for_latest_snapshot(
                [click_tool], messages, phase_scope=True, task_runtime=task, choice_sink=agent,
            )
            refs = configured_after[0]["function"]["parameters"]["properties"]["choice_ref"]["enum"]
            targets = [agent.resolve_interaction_choice("browser_click", ref, 2)["target_id"] for ref in refs]
            return task, terminal, messages, targets, refs

        task, terminal, messages, targets, refs = run_case(False)
        self.assertTrue(task.active_scope["alternate_source_recovery"])
        self.assertEqual(task.active_scope["attempted_source_ids"], [1])
        self.assertEqual(targets, [2])
        self.assertIsNone(terminal._interaction_actor_guard(task, messages))
        arguments = {"snapshot_id": 2, "choice_ref": refs[0]}
        self.assertIsNone(terminal._prepare_interaction_scope(
            "browser_click", arguments, refs[0], task, messages,
        ))
        self.assertEqual(arguments["element_id"], 2)

        task, _, _, targets, _ = run_case(True)
        self.assertNotIn("alternate_source_recovery", task.active_scope)
        self.assertEqual(targets, [3])

    def test_passive_wait_anchors_missing_snapshot_to_latest_observation(self):
        class WaitBrowser(FakeBrowserTask):
            snapshot_id = 7

            def wait_for_change(self, snapshot_id, timeout_ms):
                self.wait_calls.append((snapshot_id, timeout_ms))
                return snapshot(8, "r8")

        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.browser_task = WaitBrowser([])
        terminal.browser_agent = BrowserNavigationAgent(object())
        messages = [{"role": "tool", "content": json.dumps(snapshot(7, "r7"))}]
        call = {"function": {"name": "browser_wait_for_change", "arguments": json.dumps({
            "snapshot_id": None, "timeout_ms": None,
        })}}

        result = terminal._execute_browser_call(call, messages=messages)

        self.assertEqual(terminal.browser_task.wait_calls, [(7, 5_000)])
        self.assertEqual(result["snapshot_id"], 8)
        self.assertEqual(result["wait_anchor"], "latest_observed_snapshot")

    def test_ranker_is_injected_observable_and_receives_observed_classes(self):
        ranker = FakeRanker()
        agent = BrowserNavigationAgent(object(), target_ranker=ranker, target_ranking_mode="rerank")
        task = TaskRuntime("coordinate turns", TaskPlan(
            mode="task", interaction_phases=[phase("a", "assistant", "make one choice", "state changed")],
        ))
        messages = [{"role": "tool", "content": json.dumps(snapshot(1, "r1"))}]
        click_tool = {"type": "function", "function": {
            "name": "browser_click", "parameters": {"type": "object", "properties": {
                "snapshot_id": {"type": "integer"}, "element_id": {"type": "integer"},
                "planned_effect": {"type": "string"},
            }, "required": ["snapshot_id", "element_id", "planned_effect"], "additionalProperties": False},
        }}
        configured = BrowserNavigationAgent.tools_for_latest_snapshot(
            [click_tool], messages, phase_scope=True, goal="make one choice",
            target_ranker=ranker, ranking_mode="rerank", ranking_sink=agent, task_runtime=task, choice_sink=agent,
        )
        self.assertTrue(configured)
        self.assertEqual(agent.last_candidate_ranking["decision_graph"], "fake-selection-graph")
        self.assertTrue(any(candidate.facets.get("classes") == "base" for candidate in ranker.candidates))

    def test_external_phase_waits_locally_then_resumes_without_another_request(self):
        assistant_criterion = "assistant phase transition observed"
        external_criterion = "external phase transition observed"
        plan = TaskPlan(mode="task", interaction_cycle_limit=1, interaction_phases=[
            phase("assistant-1", "assistant", "perform one choice", assistant_criterion),
            phase("external-1", "external", "wait for partner choice", external_criterion),
        ])
        task = TaskRuntime("alternate choices", plan)
        task.phase_entry_revision = "r1"
        initial = snapshot(1, "r1")
        assistant_result = snapshot(2, "r2", classes="base chosen", selected=True)
        external_result = snapshot(3, "r3", classes="base partner-change", selected=False)
        provider = FakeProvider([
            satisfied(assistant_criterion, '"state_revision":"r2"', 2, "r2"),
            satisfied(external_criterion, '"state_revision":"r3"', 3, "r3", source_index=2),
        ])
        browser_task = FakeBrowserTask([{"status": "waiting", "snapshot_id": 2}, external_result])
        terminal = BrainLabTerminal.__new__(BrainLabTerminal)
        terminal.provider = provider
        terminal.browser_task = browser_task
        messages = [
            {"role": "tool", "content": json.dumps(initial)},
            {"role": "tool", "content": json.dumps(assistant_result)},
        ]

        result = terminal._advance_interaction_phase(task, messages)

        self.assertEqual(result["status"], "advanced")
        self.assertTrue(task.phases_complete)
        self.assertEqual(task.phase_transition_history[0]["phase_id"], "assistant-1")
        self.assertEqual(task.phase_transition_history[1]["phase_id"], "external-1")
        self.assertEqual(len(browser_task.wait_calls), 2)
        self.assertEqual(len(provider.calls), 2)
        self.assertTrue(any(message.get("tool_call_id", "").startswith("phase-wait") for message in messages))


if __name__ == "__main__":
    unittest.main()
