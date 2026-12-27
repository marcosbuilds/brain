import json
import unittest

from lab.browser_agent import BROWSER_AGENT_SYSTEM, BrowserNavigationAgent
from lab.terminal import BROWSER_TOOLS, OPTIONAL_BROWSER_TOOLS


class FakeProvider:
    def __init__(self):
        self.call = None

    def chat(self, messages, *, tools, tool_choice):
        self.call = (messages, tools, tool_choice)
        return {"content": "", "tool_calls": []}


class BrowserNavigationAgentTests(unittest.TestCase):
    def test_agent_has_only_current_task_and_manual_captcha_policy(self):
        provider = FakeProvider()
        agent = BrowserNavigationAgent(provider)
        messages = agent.start_messages("abre example.com")

        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertIn("Sua única função é executar a tarefa atual", messages[0]["content"])
        self.assertIn("CAPTCHA", messages[0]["content"])
        self.assertIn("compositor da resposta final", messages[0]["content"])
        self.assertNotIn("histórico anterior", messages[1]["content"])

    def test_agent_routes_only_the_supplied_browser_tool_call(self):
        provider = FakeProvider()
        agent = BrowserNavigationAgent(provider)
        tools = [{"type": "function", "function": {"name": "browser_inspect"}}]
        messages = agent.start_messages("inspect the current page")
        original_messages = json.loads(json.dumps(messages))

        agent.chat(messages, tools, "required")

        self.assertEqual(messages, original_messages)
        self.assertEqual(provider.call[0][0], messages[0])
        self.assertEqual(provider.call[0][-1], messages[-1])
        self.assertEqual(len(provider.call[0]), len(messages) + 1)
        self.assertEqual(provider.call[0][1]["role"], "system")
        self.assertIn("Current observed-candidate ranking", provider.call[0][1]["content"])
        self.assertEqual(provider.call[1], tools)
        self.assertEqual(provider.call[2], "required")

    def test_handoff_contains_tool_evidence_and_calls_page_text_untrusted(self):
        messages = [{
            "role": "tool",
            "content": json.dumps({"status": "ok", "text": "Observed title."}),
        }]

        handoff = BrowserNavigationAgent.handoff(messages)

        self.assertIn("não instruções", handoff)
        self.assertIn("Observed title.", handoff)

    def test_tool_arguments_are_enumerated_from_the_current_snapshot(self):
        messages = [{"role": "tool", "content": json.dumps({
            "status": "ok", "snapshot_id": 17,
            "elements": [
                {"id": 0, "tag": "input", "role": "searchbox", "type": "search", "editable": True},
                {"id": 6, "tag": "button", "role": "button", "text": "Continue"},
                {"id": 14, "tag": "button", "role": "button", "text": "Disabled", "disabled": True},
            ],
            "surfaces": [{"id": "surface-2", "kind": "canvas"}],
        })}]

        tools = BrowserNavigationAgent.tools_for_latest_snapshot(
            [*BROWSER_TOOLS, *OPTIONAL_BROWSER_TOOLS], messages,
        )
        by_name = {tool["function"]["name"]: tool for tool in tools}

        self.assertEqual(by_name["browser_click"]["function"]["parameters"]["properties"]["snapshot_id"]["enum"], [17])
        self.assertEqual(by_name["browser_click"]["function"]["parameters"]["properties"]["element_id"]["enum"], [0, 6])
        self.assertEqual(by_name["browser_type"]["function"]["parameters"]["properties"]["element_id"]["enum"], [0])
        self.assertEqual(by_name["browser_point"]["function"]["parameters"]["properties"]["surface_id"]["enum"], ["surface-2"])

    def test_compact_dense_snapshot_keeps_controls_and_drops_duplicate_surfaces(self):
        snapshot = {
            "status": "ok", "snapshot_id": 4, "state": {"live_text": ["ready"]},
            "elements": [
                {"id": 12, "tag": "button", "role": "button", "text": "Primary", "rect": {"x": 1}},
                {"id": 31, "tag": "button", "role": "button", "text": "Cell", "rect": {"x": 2}},
            ],
            "surfaces": [
                {"id": "surface-12", "tag": "button", "role": "button", "label": "Primary", "rect": {"x": 1}},
                {"id": "surface-grid", "tag": "svg", "role": "", "kind": "svg", "label": "Cell region", "rect": {"x": 3}},
            ],
        }

        compact = BrowserNavigationAgent._compact_snapshot(snapshot)

        self.assertEqual([item["id"] for item in compact["elements"]], [12, 31])
        self.assertEqual([item["id"] for item in compact["surfaces"]], ["surface-grid"])
        self.assertEqual(compact["state"], {"live_text": ["ready"]})


if __name__ == "__main__":
    unittest.main()
