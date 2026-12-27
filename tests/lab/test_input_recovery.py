from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

from lab.browser import (
    IsolatedChrome,
    IsolatedChromeError,
    INTERACTIVE_ELEMENT_LIMIT,
    INTERACTIVE_ELEMENT_SELECTOR,
)
from lab.browser_observation import OBSERVATION_EXPRESSION
from lab.browser_session import BrowserTaskSession


def search_page(*, x: int = 12) -> dict[str, object]:
    return {
        "title": "Public search",
        "url": "https://example.org/search",
        "text": "Public search page",
        "authRequired": False,
        "sensitiveField": False,
        "captchaRequired": False,
        "scrollState": {
            "window_y": 0, "window_height": 800, "document_height": 1_600,
            "container_top": None, "container_height": None, "container_total": None,
        },
        "mediaRevision": "",
        "elements": [{
            "id": 0, "tag": "input", "role": "searchbox", "text": "Search",
            "type": "search", "autocomplete": "off", "href": "", "disabled": False,
            "checked": False, "selected": False, "editable": True,
            "classes": "search-field", "rect": {"x": x, "y": 30, "width": 300, "height": 36},
        }],
    }


class SessionChrome:
    def __init__(self) -> None:
        self.current = search_page()
        self.typed: list[str] = []
        self.fail_typed = False
        self.fail_recovery_read_at: int | None = None
        self.reads = 0

    def open_url(self, _url: str, *, foreground: bool = False) -> str:
        return "target-search"

    def inspect_page(self, _target_id: str) -> dict[str, object]:
        self.reads += 1
        if self.reads == self.fail_recovery_read_at:
            raise IsolatedChromeError("temporary page observation failure")
        return copy.deepcopy(self.current)

    def focus(self, _target_id: str) -> None:
        return None

    def background(self, _target_id: str) -> None:
        return None

    def type_text(self, _target_id: str, _element_id: int, text: str, _signature: tuple[str, str, str]) -> None:
        self.typed.append(text)
        if self.fail_typed:
            raise IsolatedChromeError(
                f"private input value must never escape: {text}",
                diagnostic_code="input_content_unchanged",
            )


class InputRecoveryTests(unittest.TestCase):
    def test_inspection_and_action_share_the_same_dom_id_collector(self) -> None:
        chrome = IsolatedChrome(".")
        target = {"id": "target", "url": "https://example.org/search", "webSocketDebuggerUrl": "ws://127.0.0.1/devtools/page/test"}
        inspected: list[str] = []

        def inspect_request(_ws: str, _method: str, params: dict[str, object]) -> dict[str, object]:
            expression = str(params.get("expression", ""))
            inspected.append(expression)
            if len(inspected) == 1:
                return {"result": {"value": {
                    "title": "Public search", "url": "https://example.org/search",
                    "text": "Public search page", "elements": search_page()["elements"],
                    "scrollState": search_page()["scrollState"], "mediaRevision": "",
                }}}
            if len(inspected) == 2:
                return {"result": {"value": {
                    "elements": [{"id": 0, "tag": "button", "text": "different source"}],
                    "surfaces": [], "media": [], "links": [], "state": {}, "truncation": {}, "observation": {},
                }}}
            return {"result": {"value": {
                "x": 162, "y": 48, "tag": "input", "text": "Search", "href": "",
                "editable": True, "obscured": True,
            }}}

        with patch.object(chrome, "_page_target", return_value=target), patch.object(
            chrome, "_cdp_request", side_effect=inspect_request,
        ):
            snapshot = chrome.inspect_page("target")
            with self.assertRaises(IsolatedChromeError) as raised:
                chrome._input_element("target", 0, ("input", "Search", ""), click=True)

        inspect_expression, action_expression = inspected[0], inspected[-1]
        shared_js = chrome._interactive_elements_js()
        self.assertIn(shared_js, inspect_expression)
        self.assertIn(shared_js, action_expression)
        self.assertIn("const visible=", shared_js)
        self.assertIn("visible(video)", inspect_expression)
        self.assertIn("collectInteractiveElements()[0]", action_expression)
        self.assertEqual(snapshot["elements"][0]["text"], "Search")
        self.assertEqual(raised.exception.diagnostic_code, "typing_target_obscured")

    def test_action_locator_includes_shadow_controls_and_blocks_an_overlay(self) -> None:
        chrome = IsolatedChrome(".")
        target = {"id": "target", "url": "https://example.org/search", "webSocketDebuggerUrl": "ws://127.0.0.1/devtools/page/test"}
        expressions: list[str] = []
        point = {
            "x": 150, "y": 48, "tag": "input", "text": "Search", "href": "",
            "editable": True, "obscured": True,
        }

        def request(_ws: str, method: str, params: dict[str, object]) -> dict[str, object]:
            if method == "Runtime.evaluate":
                expressions.append(str(params.get("expression", "")))
                return {"result": {"value": point}}
            self.fail(f"unexpected input dispatch after an overlay: {method}")

        with patch.object(chrome, "_page_target", return_value=target), patch.object(
            chrome, "_cdp_request", side_effect=request,
        ):
            with self.assertRaises(IsolatedChromeError) as raised:
                chrome._input_element("target", 0, ("input", "Search", ""), click=True)

        expression = expressions[0]
        self.assertIn("collectInteractiveElements()[0]", expression)
        self.assertIn("host.shadowRoot", expression)
        self.assertIn("document.elementFromPoint", expression)
        self.assertEqual(raised.exception.diagnostic_code, "typing_target_obscured")

    def test_action_locator_reports_signature_changes_without_exposing_field_text(self) -> None:
        chrome = IsolatedChrome(".")
        target = {"id": "target", "url": "https://example.org/search", "webSocketDebuggerUrl": "ws://127.0.0.1/devtools/page/test"}
        with patch.object(chrome, "_page_target", return_value=target), patch.object(
            chrome, "_cdp_request", return_value={"result": {"value": {
                "x": 162, "y": 48, "tag": "input", "text": "Other field", "href": "",
                "editable": True, "obscured": False,
            }}},
        ):
            with self.assertRaises(IsolatedChromeError) as raised:
                chrome._input_element("target", 0, ("input", "Search", ""), click=True)

        self.assertEqual(raised.exception.diagnostic_code, "typing_target_signature_changed")
        self.assertNotIn("Other field", str(raised.exception))

    def test_dom_collector_is_bounded_and_uses_the_same_selector(self) -> None:
        chrome = IsolatedChrome(".")
        js = chrome._interactive_elements_js()

        self.assertIn(json.dumps(INTERACTIVE_ELEMENT_SELECTOR), js)
        self.assertIn(INTERACTIVE_ELEMENT_SELECTOR, OBSERVATION_EXPRESSION)
        self.assertIn('input:not([type=hidden])', js)
        self.assertIn('[role=checkbox]', js)
        self.assertIn("r.width>1&&r.height>1&&r.right>0&&r.bottom>0&&r.left<innerWidth&&r.top<innerHeight", js)
        self.assertIn("r.width > 1 && r.height > 1", OBSERVATION_EXPRESSION)
        self.assertIn("Number(s.opacity)>0", js)
        self.assertIn("Number(s.opacity) > 0", OBSERVATION_EXPRESSION)
        self.assertIn(f".slice(0,{INTERACTIVE_ELEMENT_LIMIT})", js)
        self.assertEqual(INTERACTIVE_ELEMENT_LIMIT, 180)

    def test_scroll_requires_a_fresh_snapshot_before_typing(self) -> None:
        chrome = SessionChrome()
        session = BrowserTaskSession(chrome)
        first = session.open("https://example.org/search")
        chrome.current = search_page(x=48)

        stale = session.type_text(first["snapshot_id"], 0, "query")

        self.assertEqual(stale["status"], "stale_snapshot")
        self.assertEqual(chrome.typed, [])

    def test_empty_cdp_insert_result_is_confirmed_by_local_field_state(self) -> None:
        chrome = IsolatedChrome(".")
        websocket_url = "ws://127.0.0.1/devtools/page/test"
        with patch.object(
            chrome, "_page_target", return_value={"webSocketDebuggerUrl": websocket_url},
        ), patch.object(chrome, "_input_element") as locate, patch.object(
            chrome, "_focused_editable_state", side_effect=[
                {"focused": True, "hash": 10},
                {"focused": True, "changed": True, "matched": True},
            ],
        ), patch.object(chrome, "_cdp_request", return_value={}) as cdp:
            chrome.type_text("target", 2, "public query", ("input", "Search", ""))

        locate.assert_called_once_with(
            "target", 2, ("input", "Search", ""), click=True, require_editable=True,
        )
        cdp.assert_called_once_with(websocket_url, "Input.insertText", {"text": "public query"})

    def test_decorative_cursor_failure_does_not_block_a_validated_text_gesture(self) -> None:
        chrome = IsolatedChrome(".")
        websocket_url = "ws://127.0.0.1/devtools/page/test"
        methods: list[str] = []

        def request(_ws: str, method: str, _params: dict[str, object]) -> dict[str, object]:
            methods.append(method)
            if method == "Runtime.evaluate" and methods.count(method) == 1:
                return {"result": {"value": {
                    "x": 162, "y": 48, "tag": "input", "text": "Search", "href": "",
                    "editable": True, "obscured": False,
                }}}
            if method == "Runtime.evaluate":
                return {"result": {}}
            return {}

        with patch.object(
            chrome, "_page_target", return_value={"webSocketDebuggerUrl": websocket_url},
        ), patch.object(chrome, "_focused_editable_state", side_effect=[
            {"focused": True, "hash": 10},
            {"focused": True, "changed": True, "matched": True},
        ]), patch.object(chrome, "_cdp_request", side_effect=request):
            chrome.type_text("target", 2, "public query", ("input", "Search", ""))

        self.assertEqual(methods.count("Input.dispatchMouseEvent"), 3)
        self.assertIn("Input.insertText", methods)
        self.assertFalse(chrome.ai_cursor_state("target")["visible"])

    def test_focus_observation_errors_get_a_safe_reason_without_the_input(self) -> None:
        chrome = IsolatedChrome(".")
        with patch.object(chrome, "_page_target", return_value={
            "webSocketDebuggerUrl": "ws://127.0.0.1/devtools/page/test",
        }), patch.object(chrome, "_input_element"), patch.object(
            chrome, "_focused_editable_state", side_effect=IsolatedChromeError("transport detail with private query"),
        ):
            with self.assertRaises(IsolatedChromeError) as raised:
                chrome.type_text("target", 0, "private query", ("input", "Search", ""))

        self.assertEqual(raised.exception.diagnostic_code, "focus_observation_failed")
        self.assertNotIn("private query", str(raised.exception))

    def test_uncertain_typing_returns_safe_diagnostic_and_remains_resumable(self) -> None:
        chrome = SessionChrome()
        chrome.fail_typed = True
        session = BrowserTaskSession(chrome)
        snapshot = session.open("https://example.org/search")

        result = session.type_text(snapshot["snapshot_id"], 0, "private query")

        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["typing_diagnostic"], "input_content_unchanged")
        self.assertFalse(result["typed_locally_confirmed"])
        self.assertFalse(result["action_retried"])
        self.assertEqual(chrome.typed, ["private query"])
        self.assertNotIn("private query", repr(result))
        self.assertEqual(session.resume()["status"], "ok")

    def test_uncertain_typing_survives_one_failed_recovery_read(self) -> None:
        chrome = SessionChrome()
        chrome.fail_typed = True
        session = BrowserTaskSession(chrome)
        snapshot = session.open("https://example.org/search")
        chrome.fail_recovery_read_at = chrome.reads + 2

        result = session.type_text(snapshot["snapshot_id"], 0, "private query")

        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "page_state_unavailable; action_not_retried")
        self.assertEqual(result["typing_diagnostic"], "input_content_unchanged")
        self.assertEqual(session.resume()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
