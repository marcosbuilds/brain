import contextlib
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from lab.browser_agent import BrowserNavigationAgent
from lab.task_runtime import (
    PLANNER_TOOL, PLANNER_TOOL_NAME, TaskPlan, TaskRuntime, evaluate_success, media_progress_observed, plan_task,
    wait_for_media_progress,
)
from lab.terminal import (
    BrainLabTerminal,
    LabStartupError,
    NVIDIAHostedProvider,
    resolve_lab_provider,
)


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice="auto"):
        self.calls.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        return self.responses.pop(0)


class LabProviderConfigurationTests(unittest.TestCase):
    def test_injected_provider_precedes_cli_configuration(self):
        provider = FakeProvider([])
        with patch.dict(os.environ, {}, clear=True):
            self.assertIs(resolve_lab_provider(provider), provider)

    def test_terminal_accepts_an_injected_provider_without_cli_secrets(self):
        provider = FakeProvider([])
        dependency_names = (
            "FastEmbedEncoder", "CognitiveGraph", "ConceptPerceiver", "BrainGate",
            "BrainTeam", "BrainModelAdapter", "MemoryAttributionRuntime",
            "SkillPackageLoader", "CorrectionLedger", "IsolatedChrome",
            "BrowserTaskSession", "BrowserNavigationAgent",
        )
        with patch.dict(os.environ, {}, clear=True), contextlib.ExitStack() as stack:
            for name in dependency_names:
                stack.enter_context(patch(f"lab.terminal.{name}"))
            stack.enter_context(patch("lab.terminal.UniversalMemory.from_manifest"))
            terminal = BrainLabTerminal(Path(__file__).resolve().parents[2], provider=provider)

        self.assertIs(terminal.provider, provider)

    def test_terminal_cli_fails_clearly_without_model_binding(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(LabStartupError, "BRAIN_MODEL_PROVIDER and BRAIN_MODEL_ID"):
                BrainLabTerminal()

    def test_cli_provider_requires_generic_model_binding(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(LabStartupError, "BRAIN_MODEL_PROVIDER and BRAIN_MODEL_ID"):
                resolve_lab_provider()

    def test_cli_provider_uses_generic_provider_setting(self):
        environment = {
            "BRAIN_MODEL_PROVIDER": "openai",
            "BRAIN_MODEL_ID": "unit-test-model",
            "BRAIN_MODEL_API_KEY": "unit-test-secret",
        }
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(LabStartupError, "inject another provider"):
                resolve_lab_provider()

    def test_cli_nvidia_provider_requires_generic_api_key(self):
        environment = {"BRAIN_MODEL_PROVIDER": "nvidia", "BRAIN_MODEL_ID": "unit-test-model"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(LabStartupError, "BRAIN_MODEL_API_KEY"):
                resolve_lab_provider()

    def test_nvidia_adapter_preserves_tool_request_and_response(self):
        seen = []
        response_payload = {"model": "unit-test-model", "choices": [{
            "finish_reason": "tool_calls",
            "message": {"content": "", "tool_calls": [{
                "id": "call-1", "type": "function", "function": {
                    "name": "browser_inspect", "arguments": "{}",
                },
            }]},
        }]}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _limit=-1):
                return json.dumps(response_payload).encode("utf-8")

        def urlopen(request, timeout):
            seen.append((request, timeout, json.loads(request.data)))
            return Response()

        provider = NVIDIAHostedProvider(
            "unit-test-model", "unit-test-secret", urlopen=urlopen,
        )
        tools = [{"type": "function", "function": {"name": "browser_inspect"}}]
        tool_choice = {"type": "function", "function": {"name": "browser_inspect"}}
        result = provider.chat(
            [{"role": "user", "content": "synthetic request"}],
            max_tokens=1_024, tools=tools, tool_choice=tool_choice,
        )

        self.assertTrue(seen[0][0].full_url.endswith("/chat/completions"))
        self.assertEqual(seen[0][1], 60.0)
        self.assertEqual(seen[0][2]["tools"], tools)
        self.assertEqual(seen[0][2]["tool_choice"], tool_choice)
        self.assertEqual(result["tool_calls"], response_payload["choices"][0]["message"]["tool_calls"])
        self.assertEqual(result["finish_reason"], "tool_calls")


class FakeBrowserTask:
    def __init__(self):
        self.state = "running"
        self.target_id = None
        self.kept_open = False
        self.page_revision = 0
        self.state_revision = "state-0"
        self.snapshot_id = 4
        self.finished = 0
        self.clicks = []
        self.inspect_result = {"status": "ok", "snapshot_id": 4, "state_revision": "state-0"}
        self.click_result = {"status": "ok", "snapshot_id": 4, "state_revision": "state-0"}

    def click(self, snapshot_id, element_id):
        self.clicks.append((snapshot_id, element_id))
        if isinstance(self.click_result.get("state_revision"), str):
            self.state_revision = self.click_result["state_revision"]
        return dict(self.click_result)

    def inspect(self):
        return dict(self.inspect_result)

    def finish(self, *, close_tab=False):
        self.finished += 1
        self.kept_open = not close_tab
        self.target_id = None if close_tab else self.target_id
        return {"status": "completed", "browser_session": "kept_open" if self.kept_open else "ended"}

    def cancel(self):
        return self.finish(close_tab=True)

    def type_text(self, snapshot_id, element_id, text):
        self.typed = (snapshot_id, element_id, text)
        return {"status": "ok", "snapshot_id": snapshot_id}


def tool_call(name, arguments=None, call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


class TaskRuntimeTests(unittest.TestCase):
    def test_passive_media_wait_covers_ad_to_content_transition_with_fake_clock(self):
        class Clock:
            now_ms = 0

            def monotonic(self):
                return self.now_ms / 1_000

            def advance(self, amount):
                self.now_ms += amount

        def snapshot(snapshot_id, current_time, *, paused, duration):
            return {
                "status": "ok", "snapshot_id": snapshot_id,
                "state_revision": f"state-{snapshot_id}",
                "page": {"title": "Selected media", "url": "https://media.example/item"},
                "elements": [], "surfaces": [],
                "media": [{
                    "id": 0, "kind": "video", "current_time": current_time,
                    "duration": duration, "paused": paused, "ended": False,
                    "muted": False, "volume": 1, "error": False,
                }],
            }

        clock = Clock()
        scripted = [snapshot(i, 0, paused=True, duration=50) for i in range(2, 9)]
        scripted.extend([
            snapshot(9, 0.9, paused=False, duration=2_441),
            snapshot(10, 6.2, paused=False, duration=2_441),
        ])

        class Browser:
            def __init__(self):
                self.snapshot_id = 1

            def wait_for_change(self, snapshot_id, *, timeout_ms):
                clock.advance(timeout_ms)
                if scripted:
                    result = scripted.pop(0)
                    self.snapshot_id = result["snapshot_id"]
                    return result
                return {"status": "waiting", "snapshot_id": self.snapshot_id}

        initial = snapshot(1, 0, paused=True, duration=50)
        waited = wait_for_media_progress(
            Browser(), [initial], timeout_ms=90_000, slice_ms=5_000,
            monotonic=clock.monotonic,
        )

        self.assertEqual(waited["status"], "progress_observed")
        self.assertEqual(waited["latest"]["media"][0]["current_time"], 6.2)
        self.assertEqual(waited["waited_ms"], 45_000)
        self.assertTrue(media_progress_observed([initial, *waited["observations"]]))

    def test_passive_media_wait_times_out_and_can_be_cancelled_with_fake_clock(self):
        class Clock:
            now_ms = 0

            def monotonic(self):
                return self.now_ms / 1_000

            def advance(self, amount):
                self.now_ms += amount

        initial = {
            "status": "ok", "snapshot_id": 1, "page": {"url": "https://media.example/item"},
            "media": [{"id": 0, "kind": "audio", "current_time": 0, "paused": True}],
        }

        class WaitingBrowser:
            def wait_for_change(self, snapshot_id, *, timeout_ms):
                clock.advance(timeout_ms)
                return {"status": "waiting", "snapshot_id": snapshot_id + 1,
                        "page": initial["page"], "elements": [], "surfaces": [], "media": initial["media"]}

        clock = Clock()
        timed_out = wait_for_media_progress(
            WaitingBrowser(), [initial], timeout_ms=10_000, slice_ms=5_000,
            monotonic=clock.monotonic,
        )
        self.assertEqual(timed_out["status"], "timed_out")
        self.assertEqual(timed_out["waited_ms"], 10_000)

        clock.now_ms = 0

        class CancelledBrowser:
            def wait_for_change(self, snapshot_id, *, timeout_ms):
                clock.advance(timeout_ms)
                return {"status": "cancelled", "reason": "user_cancelled"}

        cancelled = wait_for_media_progress(
            CancelledBrowser(), [initial], timeout_ms=10_000, slice_ms=5_000,
            monotonic=clock.monotonic,
        )
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(cancelled["reason"], "user_cancelled")

    def test_media_progress_requires_audible_unpaused_progress_on_same_page(self):
        def observation(current_time, *, paused=False, muted=False, advertisement_context=False,
                        url="https://media.example/item"):
            return {"status": "ok", "page": {"url": url}, "media": [{
                "id": 0, "kind": "audio", "current_time": current_time,
                "paused": paused, "ended": False, "error": False,
                "muted": muted, "volume": 1, "advertisement_context": advertisement_context,
            }]}

        paused = [observation(0, paused=True), observation(2, paused=False)]
        muted = [observation(0, muted=True), observation(2, muted=True)]
        advertisement = [observation(0, advertisement_context=True),
                         observation(2, advertisement_context=True)]
        preview_page_change = [observation(0), observation(2, url="https://media.example/results")]
        content = [observation(0), observation(2)]

        self.assertFalse(media_progress_observed(paused))
        self.assertFalse(media_progress_observed(muted))
        self.assertFalse(media_progress_observed(advertisement))
        self.assertFalse(media_progress_observed(preview_page_change))
        self.assertTrue(media_progress_observed(content))

    def test_pending_media_wait_requires_observed_link_navigation(self):
        terminal = object.__new__(BrainLabTerminal)
        task = TaskRuntime("play selected content", TaskPlan(
            mode="task", requires_browser=True, media_progress_required=True,
        ))
        before = {
            "status": "ok", "snapshot_id": 4,
            "page": {"title": "Results", "url": "https://media.example/results"},
            "elements": [{"id": 7, "tag": "a", "role": "link", "text": "Result", "href": "https://media.example/item"}],
            "surfaces": [],
        }
        after = {
            "status": "ok", "snapshot_id": 5,
            "page": {"title": "Selected item", "url": "https://media.example/item"},
            "elements": [], "surfaces": [],
            "media": [{"id": 0, "kind": "video", "current_time": 0, "paused": True}],
        }
        call = tool_call("browser_click", {"snapshot_id": 4, "element_id": 7}, "open-result")
        messages = [
            {"role": "tool", "content": json.dumps(before)},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "open-result", "content": json.dumps(after)},
        ]

        self.assertTrue(terminal._media_transition_pending(messages, task))

        preview_call = tool_call("browser_click", {"snapshot_id": 4, "element_id": 7}, "preview")
        preview = {**after, "page": before["page"]}
        preview_messages = [
            {"role": "tool", "content": json.dumps(before)},
            {"role": "assistant", "content": None, "tool_calls": [preview_call]},
            {"role": "tool", "tool_call_id": "preview", "content": json.dumps(preview)},
        ]
        self.assertFalse(terminal._media_transition_pending(preview_messages, task))

    def test_runtime_waits_after_selected_media_navigation_then_rechecks_new_state(self):
        terminal = object.__new__(BrainLabTerminal)
        provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call(
                "browser_click", {"snapshot_id": 4, "element_id": 7}, "select-media",
            )]},
            {"content": "Playback verified.", "tool_calls": []},
        ])
        terminal.provider = provider
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.target_id = "synthetic-target"
        terminal.browser_task.click_result = {
            "status": "ok", "snapshot_id": 5, "state_revision": "selected-paused",
            "page": {"title": "Selected media", "url": "https://media.example/item"},
            "elements": [], "surfaces": [],
            "media": [{"id": 0, "kind": "video", "current_time": 0, "paused": True,
                       "ended": False, "muted": False, "volume": 1, "error": False}],
        }
        wait_calls = []
        samples = [
            {"status": "ok", "snapshot_id": 6, "state_revision": "content-started",
             "page": {"title": "Selected media", "url": "https://media.example/item"},
             "elements": [], "surfaces": [],
             "media": [{"id": 0, "kind": "video", "current_time": 0.9, "paused": False,
                        "ended": False, "muted": False, "volume": 1, "error": False}]},
            {"status": "ok", "snapshot_id": 7, "state_revision": "content-advanced",
             "page": {"title": "Selected media", "url": "https://media.example/item"},
             "elements": [], "surfaces": [],
             "media": [{"id": 0, "kind": "video", "current_time": 6.2, "paused": False,
                        "ended": False, "muted": False, "volume": 1, "error": False}]},
        ]

        def wait_for_change(snapshot_id, *, timeout_ms):
            wait_calls.append((snapshot_id, timeout_ms))
            return samples.pop(0)

        terminal.browser_task.wait_for_change = wait_for_change
        finish_calls = []

        def finish(**_kwargs):
            finish_calls.append(True)
            terminal.browser_task.kept_open = True
            return {"status": "completed", "browser_session": "kept_open"}

        terminal.browser_task.finish = finish
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = None
        terminal.session_task_history = []
        task = TaskRuntime("play the selected item", TaskPlan(
            mode="task", requires_browser=True, media_progress_required=True,
            success_criteria=["the selected item is playing"],
        ))
        satisfied = {
            "status": "satisfied", "evidence": [{
                "criterion": "the selected item is playing", "source_index": 3,
                "quote": "content-advanced",
            }], "current_snapshot_id": 7, "current_state_revision": "content-advanced",
        }
        not_yet = {"status": "not_satisfied", "evidence": [], "reason": "media has not advanced"}
        messages = [{"role": "tool", "content": json.dumps({
            "status": "ok", "snapshot_id": 4,
            "page": {"title": "Results", "url": "https://media.example/results"},
            "elements": [{"id": 7, "tag": "a", "role": "link", "text": "Result",
                          "href": "https://media.example/item"}],
            "surfaces": [], "media": [],
        })}]

        with patch("lab.terminal.evaluate_success", side_effect=[not_yet, satisfied]) as evaluator:
            answer = terminal._continue_model(
                messages, "play the selected item", True, task_runtime=task,
            )

        self.assertEqual(answer, "Playback verified.")
        self.assertEqual(evaluator.call_count, 2)
        self.assertEqual(len(wait_calls), 2)
        self.assertEqual(len(finish_calls), 1)
        self.assertEqual([attempt["tool"] for attempt in task.attempts], ["browser_click", "browser_finish"])
        self.assertEqual(task.action_budget, 22)

    def test_search_field_uses_planned_object_and_purpose_query(self):
        terminal = object.__new__(BrainLabTerminal)
        terminal.browser_task = FakeBrowserTask()
        terminal.provider = FakeProvider([])
        terminal.browser_task.inspect_result = {
            "status": "ok", "snapshot_id": 4,
            "elements": [{
                "id": 2, "tag": "input", "role": "searchbox", "type": "search", "editable": True,
            }],
        }
        task = TaskRuntime("find useful audio", TaskPlan(
            mode="task", requires_browser=True, target_object="background music",
            context_of_use="listen while playing a strategy game",
            primary_search_query="background music for listening while playing a strategy game",
            search_queries=["background music for listening while playing a strategy game"],
        ))
        messages = [{"role": "tool", "content": json.dumps(terminal.browser_task.inspect_result)}]
        call = tool_call("browser_type", {
            "snapshot_id": 4, "element_id": 2, "text": "strategy game",
        })

        result = terminal._execute_browser_call(call, task_runtime=task, messages=messages)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            terminal.browser_task.typed,
            (4, 2, "background music for listening while playing a strategy game"),
        )

    def test_invalid_target_reobserves_without_spending_action_budget(self):
        terminal = object.__new__(BrainLabTerminal)
        provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 99}, "old")]},
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 5, "element_id": 2}, "fresh")]},
            {"content": "Observed the current result.", "tool_calls": []},
        ])
        terminal.provider = provider
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.click_result = {"status": "blocked", "reason": "element_id_not_in_latest_snapshot"}
        terminal.browser_task.inspect_result = {
            "status": "ok", "snapshot_id": 5, "state_revision": "fresh",
            "elements": [{"id": 2, "tag": "button", "role": "button", "text": "Continue"}],
            "surfaces": [],
        }
        executed = []

        def click(snapshot_id, element_id):
            executed.append((snapshot_id, element_id))
            if len(executed) == 1:
                return {"status": "blocked", "reason": "element_id_not_in_latest_snapshot"}
            return {"status": "ok", "snapshot_id": 5, "state_revision": "selected"}

        terminal.browser_task.click = click
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        task = TaskRuntime("select the current item", TaskPlan(mode="task", requires_browser=True))
        terminal.active_task_runtime = task
        terminal.session_task_history = []
        messages = [{"role": "tool", "content": json.dumps({
            "status": "ok", "snapshot_id": 4,
            "elements": [{"id": 1, "tag": "button", "role": "button", "text": "Continue"}],
            "surfaces": [],
        })}]

        answer = terminal._continue_model(messages, "select the current item", True, task_runtime=task)

        self.assertEqual(answer, "Observed the current result.")
        self.assertEqual(executed, [(4, 99), (5, 2)])
        self.assertEqual(len(task.attempts), 1)
        self.assertEqual(task.action_budget, 23)
        second_tools = provider.calls[1]["tools"]
        click_schema = next(tool for tool in second_tools if tool["function"]["name"] == "browser_click")
        self.assertEqual(click_schema["function"]["parameters"]["properties"]["snapshot_id"]["enum"], [5])
        self.assertEqual(click_schema["function"]["parameters"]["properties"]["element_id"]["enum"], [2])

    def test_semantic_planner_routes_natural_request_without_keyword_activation(self):
        payload = {
            "mode": "task", "intent": "compare current public sources and summarize the strongest option",
            "scope": ["collect evidence", "compare findings"], "requires_browser": True,
            "capabilities": ["research", "comparison"], "steps": ["inspect sources", "compare"],
            "success_criteria": ["at least two independent sources", "a supported recommendation"],
            "search_queries": ["recent independent comparisons", "methodology and limitations"],
            "preserve_literal_query": False, "clarification": "", "continue_active_task": False,
            "rationale": "The request asks for broad evidence gathering.",
        }
        provider = FakeProvider([{"content": json.dumps(payload)}])

        plan, status = plan_task(provider, "Qual opção aguenta melhor o uso diário?", [], None)

        self.assertEqual(status, "ok")
        self.assertTrue(plan.requires_browser)
        self.assertEqual(plan.search_queries[0], "recent independent comparisons")
        self.assertEqual(provider.calls[0]["tools"], [PLANNER_TOOL])
        self.assertEqual(provider.calls[0]["tool_choice"]["function"]["name"], PLANNER_TOOL_NAME)

    def test_planner_retries_research_classified_as_explanation(self):
        inconsistent = {
            "mode": "explanation", "intent": "compare public explanations", "scope": [],
            "requires_browser": True, "capabilities": ["research"], "steps": ["compare sources"],
            "success_criteria": ["public explanations are compared"], "search_queries": [],
            "preserve_literal_query": False, "clarification": "", "continue_active_task": False,
            "rationale": "The user asked to understand through public sources.",
        }
        corrected = {**inconsistent, "mode": "task"}
        provider = FakeProvider([
            {"content": json.dumps(inconsistent)},
            {"content": json.dumps(corrected)},
        ])

        plan, status = plan_task(provider, "Compare public explanations", [], None)

        self.assertEqual(status, "ok")
        self.assertEqual(plan.mode, "task")
        self.assertTrue(plan.requires_browser)
        self.assertEqual(len(provider.calls), 2)
        self.assertTrue(all(call["tools"] == [PLANNER_TOOL] for call in provider.calls))

    def test_planner_receives_capabilities_and_only_safe_active_task_context(self):
        payload = {
            "mode": "task", "intent": "continue the current work", "scope": [],
            "requires_browser": True, "capabilities": ["inspect"], "steps": ["inspect"],
            "success_criteria": ["the requested result is visible"], "search_queries": [],
            "preserve_literal_query": False, "clarification": "", "continue_active_task": True,
            "rationale": "The request continues the current work.",
        }
        provider = FakeProvider([{"content": json.dumps(payload)}])
        active = TaskRuntime("same task", TaskPlan(mode="task", intent="same task"))
        active.evidence.append({"status": "ok", "page": {"text": "PRIVATE_RAW_PAGE_TEXT"}})
        capabilities = [{"name": "browser_inspect", "description": "Read the current public page."}]
        retrieval = {"status": "ok", "scope": "session_only", "items": [
            {"id": "capability-browser_inspect", "content": "Read the current public page."},
        ]}

        plan, status = plan_task(provider, "continue", [], active, capabilities, retrieval)

        self.assertEqual(status, "ok")
        sent = provider.calls[0]["messages"][1]["content"]
        self.assertIn("browser_inspect", sent)
        self.assertIn("session_only", sent)
        self.assertNotIn("PRIVATE_RAW_PAGE_TEXT", sent)
        self.assertTrue(plan.continue_active_task)

    def test_bounded_planner_reasoning_falls_back_once_to_stable_route(self):
        payload = {
            "mode": "explanation", "intent": "explain a general concept", "scope": [],
            "requires_browser": False, "capabilities": [], "steps": [], "success_criteria": [],
            "search_queries": [], "preserve_literal_query": False, "clarification": "",
            "continue_active_task": False, "rationale": "The user asked for an explanation.",
        }

        class ReasoningProvider:
            supports_bounded_planning_reasoning = True
            planning_reasoning_status = "requested"

            def __init__(self):
                self.calls = []

            def chat(self, messages, tools=None, tool_choice="auto", **options):
                self.calls.append(options)
                if len(self.calls) == 1:
                    raise RuntimeError("optional parameter is unavailable")
                return {"content": json.dumps(payload), "finish_reason": "stop"}

        provider = ReasoningProvider()
        plan, status = plan_task(provider, "Explain this", [], None)

        self.assertEqual(status, "ok")
        self.assertEqual(plan.mode, "explanation")
        self.assertEqual(provider.planning_reasoning_status, "fallback_no_thinking")
        self.assertEqual(provider.calls[0]["max_tokens"], 2_048)
        self.assertEqual(provider.calls[0]["thinking_token_budget"], 512)
        self.assertTrue(provider.calls[0]["enable_thinking"])
        self.assertEqual(provider.calls[1]["max_tokens"], 1_536)
        self.assertFalse(provider.calls[1]["enable_thinking"])

    def test_planner_failure_never_authorizes_browser_execution(self):
        class UnavailablePlanner:
            supports_bounded_planning_reasoning = True
            planning_reasoning_status = "requested"

            def __init__(self):
                self.calls = []

            def chat(self, messages, tools=None, tool_choice="auto", **options):
                self.calls.append((tools, options))
                raise RuntimeError("synthetic transient provider failure")

        provider = UnavailablePlanner()

        plan, status = plan_task(provider, "open a public page", [], None, [
            {"name": "browser_open", "description": "Open a planned public root."},
        ])

        self.assertIsNone(plan)
        self.assertTrue(status.startswith("unavailable:"))
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[0][0], [PLANNER_TOOL])
        self.assertEqual(provider.calls[1][0], [PLANNER_TOOL])
        self.assertEqual(provider.planning_reasoning_status, "fallback_no_thinking")

    def test_nvidia_planning_reasoning_is_bounded_and_trace_is_not_returned(self):
        response_json = '{"mode":"explanation"}'

        class Client:
            def __init__(self):
                self.body = None

            def _request(self, path, *, method, body):
                self.body = body
                return {"model": "configured-model", "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "<think>private reasoning that must not escape</think>" + response_json,
                        "reasoning": "another private field",
                        "tool_calls": [],
                    },
                }]}

        provider = object.__new__(NVIDIAHostedProvider)
        provider.model_id = "configured-model"
        provider.client = Client()

        result = provider.chat(
            [{"role": "user", "content": "synthetic request"}], max_tokens=2_048,
            enable_thinking=True, thinking_token_budget=512,
        )

        self.assertEqual(result["content"], response_json)
        self.assertNotIn("private reasoning", json.dumps(result))
        self.assertEqual(provider.client.body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(provider.client.body["reasoning_budget"], 512)
        self.assertEqual(provider.client.body["max_tokens"], 2_048)

    def test_semantic_context_is_ranked_before_planning_and_reaches_general_answer(self):
        conversation_plan = {
            "mode": "explanation", "intent": "explain the general topic", "scope": [],
            "requires_browser": False, "capabilities": [], "steps": [], "success_criteria": [],
            "search_queries": [], "preserve_literal_query": False, "clarification": "",
            "continue_active_task": False, "rationale": "The user asked for an explanation.",
        }

        class Ranker:
            def rank(self, query, candidates, limit=5):
                self.query = query
                self.candidates = candidates
                return {"status": "ok", "model": "synthetic-ranker", "hits": [
                    {"id": "history-1", "score": 0.9},
                ]}

        class Team:
            def prepare(self, *_args):
                return type("Turn", (), {"prepared": type("Prepared", (), {"task_areas": []})()})()

            def complete(self, _turn, _adapter, transport):
                return transport([
                    {"role": "system", "content": "system prompt"},
                    {"role": "user", "content": "Explain a new subject"},
                ])

        provider = FakeProvider([
            {"content": json.dumps(conversation_plan)},
            {"content": "A concise synthetic explanation."},
        ])
        ranker = Ranker()
        terminal = object.__new__(BrainLabTerminal)
        terminal.active_task_runtime = None
        terminal.history = [{"role": "user", "content": "Earlier I asked about context continuity."}]
        terminal.session_task_history = []
        terminal._semantic_context_instance = ranker
        terminal.semantic_context_status = "not_checked"
        terminal.semantic_context_model = None
        terminal.provider = provider
        terminal.team = Team()
        terminal.adapter = object()
        terminal.skills = type("Skills", (), {"load": lambda *_args: None})()
        terminal.corrections = type("Corrections", (), {"active_context": lambda *_args: []})()
        terminal.platform = "web"
        terminal.planner_status = "not_checked"
        terminal._available_browser_tools = lambda: [{"type": "function", "function": {
            "name": "browser_inspect", "description": "Inspect the current browser page.",
        }}]
        terminal._get_semantic_context = lambda: ranker
        terminal._deliver_answer = lambda request, answer: None

        with contextlib.redirect_stdout(io.StringIO()):
            terminal.respond("Explain a new subject")

        planner_request = json.loads(provider.calls[0]["messages"][1]["content"])
        final_system = provider.calls[1]["messages"][0]["content"]
        self.assertEqual(planner_request["relevant_session_context"]["model"], "synthetic-ranker")
        self.assertIn("Earlier I asked about context continuity", planner_request["relevant_session_context"]["items"][0]["content"])
        self.assertIn('"model":"synthetic-ranker"', final_system)
        self.assertEqual(terminal.semantic_context_status, "ok")
        self.assertEqual(ranker.query, "Explain a new subject")

    def test_browser_agent_receives_literal_search_and_object_use_context(self):
        plan = TaskPlan(
            mode="task", intent="find the exact requested phrase", target_object="the requested music",
            requested_action="find and play", context_of_use="background listening during another activity",
            requires_browser=True, search_queries=["exactly requested phrase"], preserve_literal_query=True,
            primary_search_query="exactly requested phrase",
            decision_attributes=["steady low-interruption audio", "clear source and availability"],
            success_criteria=["media progress advances"], media_progress_required=True,
        )

        messages = BrowserNavigationAgent(FakeProvider([])).start_messages(
            "Find exactly requested phrase.", plan=plan,
            available_capabilities=[{"name": "browser_inspect", "description": "Inspect observed page controls."}],
        )
        context = json.loads(messages[0]["content"].split("\n\nPlano e contexto desta tarefa", 1)[1].split("\n", 1)[1])

        self.assertEqual(context["task_plan"]["search_queries"], ["exactly requested phrase"])
        self.assertTrue(context["task_plan"]["preserve_literal_query"])
        self.assertEqual(context["task_plan"]["target_object"], "the requested music")
        self.assertEqual(context["task_plan"]["context_of_use"], "background listening during another activity")
        self.assertEqual(context["task_plan"]["primary_search_query"], "exactly requested phrase")
        self.assertEqual(len(context["task_plan"]["decision_attributes"]), 2)
        self.assertIn("browser_inspect", messages[0]["content"])

    def test_subjective_research_plan_keeps_distinct_queries_and_primary_query(self):
        payload = {
            "mode": "task", "intent": "compare useful options for the stated context",
            "target_object": "a fictional object", "requested_action": "research and recommend",
            "context_of_use": "routine use in a constrained setting",
            "broad_research": True,
            "decision_attributes": ["durability evidence", "fit for routine use"],
            "scope": ["review independent evidence", "compare tradeoffs"],
            "requires_browser": True, "capabilities": ["research"], "steps": ["search attributes", "compare"],
            "success_criteria": ["two distinct evidence areas are compared", "recommendation is supported"],
            "search_queries": ["fictional object durability test methodology", "fictional object routine-use fit tradeoffs"],
            "primary_search_query": "fictional object durability test methodology",
            "destinations": ["https://example.test/"], "preserve_literal_query": False,
            "close_tab_requested": False, "close_tab_quote": "", "clarification": "",
            "continue_active_task": False, "rationale": "The request is subjective and context-dependent.",
        }

        plan = TaskPlan.from_payload(payload)

        self.assertIsNotNone(plan)
        self.assertEqual(plan.primary_search_query, plan.search_queries[0])
        self.assertNotEqual(plan.search_queries[0], plan.search_queries[1])
        self.assertEqual(plan.context_of_use, "routine use in a constrained setting")
        self.assertEqual(len(plan.decision_attributes), 2)

    def test_broad_research_plan_requires_distinct_queries_and_attributes(self):
        payload = {
            "mode": "task", "intent": "compare options", "target_object": "a fictional object",
            "requested_action": "research", "context_of_use": "routine use", "broad_research": True,
            "decision_attributes": ["a single aspect"], "requires_browser": True,
            "capabilities": ["research"], "steps": ["search"], "success_criteria": ["compare evidence"],
            "search_queries": ["fictional object comparison"], "primary_search_query": "fictional object comparison",
            "preserve_literal_query": False, "clarification": "", "continue_active_task": False,
            "rationale": "Broad comparison.",
        }

        plan, status = plan_task(
            FakeProvider([{"content": json.dumps(payload)}, {"content": json.dumps(payload)}]),
            "Compare fictional options for routine use", [], None,
        )

        self.assertIsNone(plan)
        self.assertEqual(status, "unavailable:incomplete_broad_research_strategy")

    def test_literal_search_query_must_be_copied_from_current_request(self):
        payload = {
            "mode": "task", "intent": "search an exact phrase", "scope": [],
            "requires_browser": True, "capabilities": [], "steps": [],
            "success_criteria": ["matching result is visible"],
            "search_queries": ["a changed paraphrase"], "primary_search_query": "a changed paraphrase",
            "preserve_literal_query": True, "clarification": "", "continue_active_task": False,
            "rationale": "The user asked for literal search.",
        }

        plan, status = plan_task(
            FakeProvider([{"content": json.dumps(payload)}, {"content": json.dumps(payload)}]),
            "search exactly: exact phrase requested", [], None,
        )

        self.assertIsNone(plan)
        self.assertEqual(status, "unavailable:literal_query_not_preserved")

    def test_browser_task_ignores_inconsistent_search_accessories_without_search_request(self):
        payload = {
            "mode": "task", "intent": "open the supplied destination and interact with its page",
            "requested_action": "inspect and interact", "requires_browser": True,
            "search_requested": False, "broad_research": True,
            "preserve_literal_query": True,
            "search_queries": ["a query not present in the request"],
            "primary_search_query": "a query not present in the request",
            "steps": ["open the supplied URL", "inspect the resulting page"],
            "success_criteria": ["the requested page state is observed"],
        }
        provider = FakeProvider([{"content": json.dumps(payload)}])

        plan, status = plan_task(
            provider,
            "Open https://example.test/path and inspect the page; do not search.",
            [], None,
        )

        self.assertEqual(status, "ok")
        self.assertTrue(plan.requires_browser)
        self.assertFalse(plan.search_requested)
        self.assertFalse(plan.broad_research)
        self.assertFalse(plan.preserve_literal_query)
        self.assertEqual(plan.search_queries, [])
        self.assertEqual(plan.primary_search_query, "")
        self.assertEqual(len(provider.calls), 1)

    def test_planner_accepts_one_structured_tool_call_and_keeps_search_literal(self):
        payload = {
            "mode": "task", "intent": "search the exact phrase", "requires_browser": True,
            "search_requested": True, "preserve_literal_query": True,
            "search_queries": ["north star public report"],
            "primary_search_query": "north star public report",
            "steps": ["search the requested phrase", "inspect the matching result"],
            "success_criteria": ["a matching result is visible"],
        }
        provider = FakeProvider([{
            "content": "", "finish_reason": "tool_calls",
            "tool_calls": [tool_call(PLANNER_TOOL_NAME, payload)],
        }])

        plan, status = plan_task(provider, "Find the exact phrase: north star public report", [], None)

        self.assertEqual(status, "ok")
        self.assertTrue(plan.search_requested)
        self.assertTrue(plan.preserve_literal_query)
        self.assertEqual(plan.primary_search_query, "north star public report")
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(provider.calls[0]["tools"], [PLANNER_TOOL])
        self.assertEqual(
            provider.calls[0]["tool_choice"],
            {"type": "function", "function": {"name": PLANNER_TOOL_NAME}},
        )

    def test_unscoped_cycle_accessory_is_ignored_but_phase_limit_stays_validated(self):
        payload = {
            "mode": "task", "intent": "inspect a supplied page", "requires_browser": True,
            "search_requested": False, "interaction_cycle_limit": "0",
        }

        unscoped = TaskPlan.from_payload(payload)

        self.assertIsNotNone(unscoped)
        self.assertIsNone(unscoped.interaction_cycle_limit)
        with_phases = {
            **payload,
            "interaction_phases": [
                {"id": "assistant", "actor": "assistant", "role": "operator", "role_evidence": "I will", "goal": "act", "completion_criteria": ["effect observed"], "action_budget": 2},
                {"id": "external", "actor": "external", "role": "partner", "role_evidence": "you will", "goal": "respond", "completion_criteria": ["reply observed"], "action_budget": 2},
            ],
        }
        self.assertIsNone(TaskPlan.from_payload(with_phases))

    def test_evaluator_rejects_unproven_or_invented_satisfaction(self):
        observation = {
            "status": "ok", "snapshot_id": 17, "state_revision": "revision-current",
            "page": {"text": "The requested result is visible."},
        }
        task = TaskRuntime("show result", TaskPlan(
            mode="task", success_criteria=["the requested result is visible"],
        ))

        no_evidence = evaluate_success(FakeProvider([{"content": json.dumps({
            "status": "satisfied", "evidence": [], "current_snapshot_id": 17,
            "current_state_revision": "revision-current",
        })}]), task, [observation])
        invented = evaluate_success(FakeProvider([{"content": json.dumps({
            "status": "satisfied", "evidence": [{
                "criterion": "the requested result is visible", "source_index": 0,
                "quote": "the result definitely loaded",
            }], "current_snapshot_id": 17, "current_state_revision": "revision-current",
        })}]), task, [observation])
        valid = evaluate_success(FakeProvider([{"content": json.dumps({
            "status": "satisfied", "evidence": [{
                "criterion": "the requested result is visible", "source_index": 0,
                "quote": "The requested result is visible.",
            }], "current_snapshot_id": 17, "current_state_revision": "revision-current",
        })}]), task, [observation])

        self.assertEqual(no_evidence["status"], "uncertain")
        self.assertEqual(invented["status"], "uncertain")
        self.assertEqual(valid["status"], "satisfied")

    def test_browser_open_requires_explicit_observed_or_planned_destination(self):
        deep_link = "https://example.test/item/created-by-model"
        task = TaskRuntime("browse safely", TaskPlan(mode="task", destinations=["https://example.test/"]))
        observed = [{"role": "tool", "content": json.dumps({
            "status": "ok", "links": [{"text": "Observed", "href": "https://other.test/real-item?session=secret#part"}],
        })}]

        self.assertFalse(BrainLabTerminal._browser_open_is_grounded(deep_link, task, []))
        self.assertTrue(BrainLabTerminal._browser_open_is_grounded("https://example.test/", task, []))
        self.assertTrue(BrainLabTerminal._browser_open_is_grounded("https://other.test/real-item", task, observed))
        self.assertEqual(
            BrainLabTerminal._sanitize_history_text("opened https://other.test/real-item?session=secret#part"),
            "opened https://other.test/real-item",
        )

    def test_click_and_point_activation_share_one_dom_effect_identity(self):
        snapshot = {
            "status": "ok", "snapshot_id": 8,
            "elements": [{
                "id": 2, "tag": "button", "role": "button", "text": "Rowan",
                "type": "", "autocomplete": "", "href": "", "editable": False,
                "rect": {"x": 20, "y": 30, "width": 100, "height": 40}, "classes": "candidate selected",
            }],
            "surfaces": [{
                "id": "surface-2", "node_index": 4, "tag": "button", "role": "button",
                "kind": "control", "label": "Rowan", "href": "",
                "rect": {"x": 20, "y": 30, "width": 100, "height": 40}, "classes": "candidate selected",
            }],
        }
        messages = [{"role": "tool", "content": json.dumps(snapshot)}]
        click = tool_call("browser_click", {"snapshot_id": 8, "element_id": 2})
        point = tool_call("browser_point", {"snapshot_id": 8, "surface_id": "surface-2", "x": 0.5, "y": 0.5})

        self.assertEqual(
            BrainLabTerminal._effect_fingerprint(click, messages),
            BrainLabTerminal._effect_fingerprint(point, messages),
        )

    def test_point_prefers_dom_click_but_keeps_canvas_points_and_drags(self):
        class PointBrowser(FakeBrowserTask):
            def __init__(self):
                super().__init__()
                self.points = []

            def point(self, *args):
                self.points.append(args)
                return {"status": "ok"}

        snapshot = {
            "status": "ok", "snapshot_id": 8,
            "elements": [{
                "id": 2, "tag": "button", "role": "button", "text": "Rowan", "href": "",
                "rect": {"x": 20, "y": 30, "width": 100, "height": 40}, "classes": "candidate",
            }],
            "surfaces": [
                {"id": "surface-2", "tag": "button", "role": "button", "kind": "control",
                 "label": "Rowan", "href": "", "rect": {"x": 20, "y": 30, "width": 100, "height": 40},
                 "classes": "candidate"},
                {"id": "surface-3", "tag": "canvas", "role": "", "kind": "canvas", "label": "",
                 "href": "", "rect": {"x": 200, "y": 30, "width": 400, "height": 300}, "classes": ""},
            ],
        }
        terminal = object.__new__(BrainLabTerminal)
        terminal.browser_task = PointBrowser()
        messages = [{"role": "tool", "content": json.dumps(snapshot)}]

        dom_point = terminal._execute_browser_call(tool_call(
            "browser_point", {"snapshot_id": 8, "surface_id": "surface-2", "x": 0.5, "y": 0.5},
        ), messages=messages)
        canvas_point = terminal._execute_browser_call(tool_call(
            "browser_point", {"snapshot_id": 8, "surface_id": "surface-3", "x": 0.25, "y": 0.5},
        ), messages=messages)
        canvas_drag = terminal._execute_browser_call(tool_call(
            "browser_point", {"snapshot_id": 8, "surface_id": "surface-2", "x": 0.2, "y": 0.5, "end_x": 0.8, "end_y": 0.5},
        ), messages=messages)

        self.assertEqual(dom_point["reason"], "observed_dom_control_has_browser_click_alternative")
        self.assertEqual(dom_point["element_id"], 2)
        self.assertEqual(canvas_point["status"], "ok")
        self.assertEqual(canvas_drag["status"], "ok")
        self.assertEqual(len(terminal.browser_task.points), 2)

    def test_distinct_canvas_points_have_distinct_effect_identities(self):
        messages = [{"role": "tool", "content": json.dumps({
            "status": "ok", "snapshot_id": 4, "elements": [],
            "surfaces": [{"id": "surface-canvas", "tag": "canvas", "kind": "canvas", "rect": {"x": 0, "y": 0, "width": 500, "height": 300}}],
        })}]
        first = tool_call("browser_point", {"snapshot_id": 4, "surface_id": "surface-canvas", "x": 0.2, "y": 0.4})
        second = tool_call("browser_point", {"snapshot_id": 4, "surface_id": "surface-canvas", "x": 0.8, "y": 0.4})

        self.assertNotEqual(
            BrainLabTerminal._effect_fingerprint(first, messages),
            BrainLabTerminal._effect_fingerprint(second, messages),
        )

    def test_interactive_task_forces_foreground_and_model_cannot_close_tab(self):
        class BrowserTask(FakeBrowserTask):
            def __init__(self):
                super().__init__()
                self.opened = []
                self.close_requests = []

            def open(self, url, *, visibility):
                self.opened.append((url, visibility))
                return {"status": "ok", "page": {"url": url}}

            def finish(self, *, close_tab=False):
                self.close_requests.append(close_tab)
                return super().finish(close_tab=close_tab)

        terminal = object.__new__(BrainLabTerminal)
        terminal.browser_task = BrowserTask()
        plan = TaskPlan(
            mode="task", requires_browser=True, interactive_with_user=True,
            destinations=["https://example.test/"],
        )
        task = TaskRuntime("collaborate in the page", plan)
        result = terminal._execute_browser_call(
            tool_call("browser_open", {"url": "https://example.test/", "visibility": "background"}),
            task_runtime=task, messages=[],
        )
        close = terminal._execute_browser_call(
            tool_call("browser_finish", {"close_tab": True}), task_runtime=task, messages=[],
        )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(terminal.browser_task.opened, [("https://example.test/", "foreground")])
        self.assertEqual(close["reason"], "close_tab_requires_explicit_user_request")
        self.assertEqual(terminal.browser_task.close_requests, [])

    def test_wait_request_is_sliced_to_browser_limit_and_rebases_snapshot(self):
        class WaitingBrowser(FakeBrowserTask):
            def __init__(self):
                super().__init__()
                self.wait_calls = []

            def wait_for_change(self, snapshot_id, timeout_ms=3_000):
                self.wait_calls.append((snapshot_id, timeout_ms))
                if len(self.wait_calls) == 1:
                    self.snapshot_id = 5
                    return {"status": "waiting", "snapshot_id": 5}
                return {"status": "ok", "snapshot_id": 5, "state_revision": "changed"}

        terminal = object.__new__(BrainLabTerminal)
        terminal.browser_task = WaitingBrowser()

        result = terminal._execute_browser_call(
            tool_call("browser_wait_for_change", {"snapshot_id": 4, "timeout_ms": 60_000}),
        )

        self.assertEqual(result["status"], "ok")
        self.assertEqual([call[0] for call in terminal.browser_task.wait_calls], [4, 5])
        self.assertTrue(all(1 <= call[1] <= 5_000 for call in terminal.browser_task.wait_calls))
        self.assertEqual(result["wait_rebased_from_snapshot_id"], 4)

    def test_fresh_explicit_task_has_fresh_effect_ledger(self):
        existing = TaskRuntime("prior task", TaskPlan(mode="task"))
        existing.confirmed_effects.add("browser_click:surface-control")
        fresh = TaskRuntime("new explicit task", TaskPlan(mode="task"))

        self.assertIn("browser_click:surface-control", existing.confirmed_effects)
        self.assertNotIn("browser_click:surface-control", fresh.confirmed_effects)

    def test_explanatory_turn_does_not_enable_browser(self):
        payload = {
            "mode": "explanation", "intent": "explain how the control works", "scope": [],
            "requires_browser": False, "capabilities": [], "steps": [], "success_criteria": [],
            "search_queries": [], "preserve_literal_query": False, "clarification": "",
            "continue_active_task": False, "rationale": "The user asked to explain only.",
        }
        plan, status = plan_task(FakeProvider([{"content": json.dumps(payload)}]), "Como isso funciona?", [], None)

        self.assertEqual(status, "ok")
        self.assertEqual(plan.mode, "explanation")
        self.assertFalse(plan.requires_browser)

    def test_semantic_rank_changes_context_delivered_to_browser_agent(self):
        class Ranker:
            def rank(self, query, candidates, limit=5):
                self.query = query
                self.candidates = candidates
                return {"status": "ok", "model": "synthetic-ranker", "hits": [{"id": "skill-research", "score": 0.99}]}

        task = TaskRuntime("compare options", TaskPlan(mode="task", requires_browser=True))
        ranker = Ranker()
        task._semantic_context = ranker
        context = task.context_for("compare current evidence", {"research": "Search and assess independent sources."})
        messages = BrowserNavigationAgent(FakeProvider([])).start_messages(
            "compare current evidence", plan=task.plan, semantic_context=context, task_summary=task.summary(),
        )

        self.assertEqual(context["items"][0]["id"], "skill-research")
        self.assertIn("Search and assess independent sources", messages[0]["content"])
        self.assertEqual(task.semantic_context_model, "synthetic-ranker")

    def test_session_history_is_available_to_retrieval_without_disk_state(self):
        task = TaskRuntime(
            "new task", TaskPlan(mode="task"),
            session_history=[{"goal": "earlier task", "result": "observed outcome"}],
        )

        class Ranker:
            def rank(self, _query, candidates, limit=5):
                self.candidates = candidates
                return {"status": "ok", "model": "fake", "hits": [{"id": "session-task-1", "score": 0.8}]}

        ranker = Ranker()
        task._semantic_context = ranker
        context = task.context_for("continue related work")

        self.assertIn("session-task-1", ranker.candidates)
        self.assertIn("observed outcome", context["items"][0]["content"])

    def test_missing_semantic_module_is_an_explicit_fallback(self):
        task = TaskRuntime("goal", TaskPlan(mode="task"))
        task.attempts.append({"tool": "browser_inspect", "outcome": {"status": "ok"}})
        task._semantic_context = type("UnavailableRanker", (), {
            "rank": lambda *_args, **_kwargs: {
                "status": "unavailable", "model": "synthetic-unavailable", "hits": [],
                "reason": "artifact_missing",
            },
        })()

        context = task.context_for("resume")

        self.assertEqual(context["status"], "unavailable")
        self.assertEqual(task.semantic_context_model, "synthetic-unavailable")

    def test_browser_finish_is_rejected_when_criteria_are_not_observed(self):
        task = TaskRuntime("complete the action", TaskPlan(
            mode="task", requires_browser=True, success_criteria=["the intended result is visible"],
        ))
        provider = FakeProvider([])
        terminal = object.__new__(BrainLabTerminal)
        terminal.provider = provider
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = task
        terminal.session_task_history = []

        terminal.provider.responses = [
            {"content": "", "tool_calls": [tool_call("browser_finish")]},
            {"content": json.dumps({"status": "not_satisfied", "evidence": [], "reason": "No result."})},
            {"content": "Still no verified result.", "tool_calls": []},
        ]
        answer = terminal._continue_model(
            [{"role": "system", "content": "operator"}], "complete the action", True,
            browser_used=True, task_runtime=task,
        )

        self.assertEqual(terminal.browser_task.finished, 0)
        self.assertEqual(answer, "Still no verified result.")
        self.assertEqual(task.attempts[0]["outcome"]["status"], "not_verified")

    def test_same_effect_is_blocked_only_in_the_same_observed_state(self):
        terminal = object.__new__(BrainLabTerminal)
        provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 9}, "one")]},
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 9}, "two")]},
            {"content": "Replanned.", "tool_calls": []},
        ])
        terminal.provider = provider
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.target_id = None
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = None
        terminal.session_task_history = []
        terminal._wait_and_reobserve = lambda trigger: {"trigger": trigger, "reobserved": {"status": "ok"}}

        answer = terminal._continue_model(
            [{"role": "system", "content": "operator"}], "new operation", True,
        )

        self.assertEqual(terminal.browser_task.clicks, [(4, 9)])
        self.assertEqual(answer, "Replanned.")

    def test_same_effect_is_allowed_after_observed_revision_changes(self):
        terminal = object.__new__(BrainLabTerminal)
        provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 9}, "one")]},
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 9}, "two")]},
            {"content": "Replanned.", "tool_calls": []},
        ])
        terminal.provider = provider
        terminal.browser_agent = BrowserNavigationAgent(provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.target_id = None
        terminal.browser_task.click_result = {"status": "ok", "state_revision": "state-1"}
        terminal.browser_task.state_revision = "state-0"
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = None
        terminal.session_task_history = []

        answer = terminal._continue_model(
            [{"role": "system", "content": "operator"}], "new operation", True,
        )

        self.assertEqual(len(terminal.browser_task.clicks), 2)
        self.assertEqual(answer, "Replanned.")

    def test_confirmed_effect_is_not_repeated_when_revision_changes(self):
        terminal = object.__new__(BrainLabTerminal)
        terminal.provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 9}, "one")]},
            {"content": json.dumps({"status": "not_satisfied", "evidence": [], "reason": "criterion remains"})},
            {"content": "", "tool_calls": [tool_call("browser_point", {"snapshot_id": 5, "surface_id": "surface-9", "x": 0.5, "y": 0.5}, "two")]},
            {"content": "Replanned after inspecting.", "tool_calls": []},
        ])
        terminal.browser_agent = BrowserNavigationAgent(terminal.provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.state_revision = "state-0"
        terminal.browser_task.click_result = {"status": "ok", "state_revision": "state-after-click"}
        terminal.browser_task.inspect_result = {"status": "ok", "snapshot_id": 5, "state_revision": "noisy-revision-change"}
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = TaskRuntime("perform one action", TaskPlan(
            mode="task", requires_browser=True, success_criteria=["Apply is selected"],
        ))
        terminal.session_task_history = []

        answer = terminal._continue_model(
            [{"role": "system", "content": "operator"},
             {"role": "tool", "content": json.dumps({
                 "status": "ok", "snapshot_id": 4,
                 "elements": [{"id": 9, "tag": "button", "role": "button", "text": "Apply", "href": "",
                               "rect": {"x": 10, "y": 10, "width": 80, "height": 30}, "classes": "selected"}],
                 "surfaces": [{"id": "surface-9", "tag": "button", "role": "button", "kind": "control",
                               "label": "Apply", "href": "", "rect": {"x": 10, "y": 10, "width": 80, "height": 30},
                               "classes": "selected"}],
             })}],
            "perform one action", True, task_runtime=terminal.active_task_runtime,
        )

        self.assertEqual(terminal.browser_task.clicks, [(4, 9)])
        self.assertIn("Replanned", answer)
        self.assertEqual(len(terminal.active_task_runtime.confirmed_effects), 1)

    def test_finite_success_is_verified_after_action_before_another_browser_call(self):
        action_result = {
            "status": "ok", "snapshot_id": 5, "state_revision": "revision-selected",
            "page": {"text": "Rowan is selected."},
            "elements": [{"id": index, "tag": "button", "text": f"synthetic control {index}",
                          "classes": "dense-grid-control"} for index in range(180)],
        }
        evaluation = {
            "status": "satisfied", "evidence": [{
                "criterion": "Rowan is selected", "source_index": 2,
                "quote": "Rowan is selected.",
            }], "current_snapshot_id": 5, "current_state_revision": "revision-selected",
        }
        terminal = object.__new__(BrainLabTerminal)
        terminal.provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call("browser_click", {"snapshot_id": 4, "element_id": 2})]},
            {"content": json.dumps(evaluation)},
        ])
        terminal.browser_agent = BrowserNavigationAgent(terminal.provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.click_result = action_result
        terminal.browser_task.target_id = "synthetic-target"
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = TaskRuntime("select a valid option", TaskPlan(
            mode="task", requires_browser=True, success_criteria=["Rowan is selected"],
        ))
        terminal.session_task_history = []
        terminal._compose_browser_answer = lambda *_args: "Verified completion."
        terminal._clear_active_browser_turn = lambda: None
        snapshot = {
            "status": "ok", "snapshot_id": 4, "state_revision": "revision-before",
            "elements": [{"id": 2, "tag": "button", "role": "button", "text": "Rowan", "href": "",
                          "rect": {"x": 20, "y": 30, "width": 100, "height": 40}, "classes": "candidate"}],
        }

        answer = terminal._continue_model(
            [{"role": "system", "content": "operator"}, {"role": "tool", "content": json.dumps(snapshot)}],
            "select a valid option", True, composer_messages=[{"role": "system", "content": "composer"}],
            task_runtime=terminal.active_task_runtime,
        )

        self.assertEqual(answer, "Verified completion.")
        self.assertEqual(len(terminal.provider.calls), 2)
        self.assertEqual(terminal.browser_task.clicks, [(4, 2)])
        self.assertEqual(terminal.browser_task.finished, 1)
        self.assertEqual(terminal.active_task_runtime.status, "completed")

    def test_finite_success_is_verified_on_fresh_inspection_after_action(self):
        observation = {
            "status": "ok", "snapshot_id": 5, "state_revision": "revision-selected",
            "page": {"text": "Rowan is selected."},
        }
        evaluation = {
            "status": "satisfied", "evidence": [{
                "criterion": "Rowan is selected", "source_index": 1,
                "quote": "Rowan is selected.",
            }], "current_snapshot_id": 5, "current_state_revision": "revision-selected",
        }
        terminal = object.__new__(BrainLabTerminal)
        terminal.provider = FakeProvider([
            {"content": "", "tool_calls": [tool_call("browser_inspect")]},
            {"content": json.dumps(evaluation)},
        ])
        terminal.browser_agent = BrowserNavigationAgent(terminal.provider)
        terminal.browser_task = FakeBrowserTask()
        terminal.browser_task.inspect_result = observation
        terminal.browser_task.target_id = "synthetic-target"
        terminal.pending_turn = None
        terminal.active_browser_messages = None
        terminal.active_browser_request = None
        terminal.active_browser_composer_messages = None
        terminal.active_task_runtime = TaskRuntime("select a valid option", TaskPlan(
            mode="task", requires_browser=True, success_criteria=["Rowan is selected"],
        ))
        terminal.session_task_history = []
        terminal._compose_browser_answer = lambda *_args: "Verified completion."
        terminal._clear_active_browser_turn = lambda: None
        earlier = {"status": "ok", "snapshot_id": 4, "state_revision": "revision-before"}

        answer = terminal._continue_model(
            [{"role": "system", "content": "operator"}, {"role": "tool", "content": json.dumps(earlier)}],
            "select a valid option", True, composer_messages=[{"role": "system", "content": "composer"}],
            task_runtime=terminal.active_task_runtime,
        )

        self.assertEqual(answer, "Verified completion.")
        self.assertEqual(len(terminal.provider.calls), 2)
        self.assertEqual(terminal.browser_task.finished, 1)
        self.assertEqual(terminal.active_task_runtime.status, "completed")

    def test_wait_for_change_snapshot_keeps_all_dense_controls(self):
        elements = [{"id": index, "role": "button", "text": f"move {index}"} for index in range(64)]
        snapshot = {"status": "ok", "snapshot_id": 12, "elements": elements, "surfaces": elements}
        handoff = BrowserNavigationAgent.handoff([
            {"role": "tool", "content": json.dumps(snapshot)},
        ])
        decoded = json.loads(handoff.split("\n", 1)[1])

        self.assertEqual(len(decoded[0]["elements"]), 64)
        self.assertEqual(len(decoded[0]["surfaces"]), 64)

    def test_old_dense_snapshot_compaction_preserves_every_observed_control_and_surface(self):
        snapshot = {
            "status": "ok", "snapshot_id": 12, "page": {"title": "Synthetic grid"},
            "elements": [{"id": index, "role": "button", "text": f"cell {index}"} for index in range(84)],
            "surfaces": [{"id": f"surface-{index}", "label": f"surface {index}"} for index in range(100)],
        }
        messages = [
            {"role": "tool", "content": json.dumps(snapshot)},
            {"role": "tool", "content": json.dumps({"status": "ok", "snapshot_id": 13, "elements": [], "surfaces": []})},
            {"role": "tool", "content": json.dumps({"status": "ok", "snapshot_id": 14, "elements": [], "surfaces": []})},
        ]

        BrowserNavigationAgent._compact_messages(messages)
        compacted = json.loads(messages[0]["content"])

        self.assertEqual(len(compacted["elements"]), 84)
        self.assertEqual(len(compacted["surfaces"]), 100)
        self.assertEqual(compacted["elements"][-1]["text"], "cell 83")
        self.assertEqual(compacted["surfaces"][-1]["label"], "surface 99")


if __name__ == "__main__":
    unittest.main()
