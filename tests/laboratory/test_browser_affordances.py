import copy
import shutil
import subprocess
import unittest

from lab.browser import IsolatedChrome
from lab.browser_observation import (
    OBSERVATION_EXPRESSION, normalize_observation, safe_aria_controls,
    safe_aria_value, safe_cursor_value,
)
from lab.browser_session import BrowserTaskSession


class BrowserAffordanceTests(unittest.TestCase):
    def test_cursor_and_aria_are_allowlisted_without_exposing_dom_ids(self):
        self.assertEqual(safe_cursor_value('url("data:image/svg+xml,secret"), grab'), "grab")
        self.assertEqual(safe_cursor_value("url(https://hidden.invalid/pointer.cur)"), None)
        self.assertEqual(safe_cursor_value("unexpected-value"), None)
        self.assertEqual(safe_aria_value("  dialog ", "aria_has_popup"), "dialog")
        self.assertEqual(safe_aria_value("/private/user@example.com", "aria_current"), None)
        self.assertEqual(safe_aria_controls([
            {"element_id": 9}, {"region_id": "region-2"}, {"dom_id": "account-name"},
        ], allowed_kinds=frozenset({"element_id", "region_id"})), [
            {"element_id": 9}, {"region_id": "region-2"},
        ])

    def test_observation_keeps_css_cursor_separate_from_pointer_events(self):
        raw = {
            "viewport": {"width": 800, "height": 600},
            "surfaces": [{
                "id": "surface-0", "nodeIndex": 3, "tag": "div", "role": "option", "kind": "control",
                "label": "Option A", "rect": {"x": 10, "y": 20, "width": 80, "height": 40},
                "cursor": "url(https://private.invalid/cursor), grab", "draggable": True,
                "pointer": True, "pointerEvents": False, "selected": True, "disabled": False,
                "ariaChecked": "mixed", "ariaCurrent": "step", "ariaExpanded": "true",
                "ariaPressed": "false", "ariaSelected": "true", "ariaDisabled": "false",
                "ariaHasPopup": "listbox", "ariaGrabbed": "true", "ariaDropeffect": "move",
                "ariaControls": [{"surface_id": "surface-1"}, {"dom_id": "raw-page-id"}],
            }],
            "media": [], "links": [], "selected": [],
            "state": {"ready": "complete", "busy": 0, "live": []},
            "truncation": {},
        }

        observed = normalize_observation(raw)["surfaces"][0]

        self.assertEqual(observed["cursor"], "grab")
        self.assertTrue(observed["draggable"])
        self.assertTrue(observed["pointer"])
        self.assertFalse(observed["pointer_events"])
        self.assertTrue(observed["selected"])
        self.assertEqual(observed["aria_checked"], "mixed")
        self.assertEqual(observed["aria_current"], "step")
        self.assertEqual(observed["aria_controls"], [{"surface_id": "surface-1"}])

    def test_session_preserves_safe_action_state_and_signature_changes(self):
        raw = {
            "title": "Example", "url": "https://example.com/", "text": "",
            "viewport": {"width": 800, "height": 600},
            "elements": [{
                "id": 0, "tag": "div", "role": "option", "text": "Option A", "href": "",
                "disabled": False, "checked": False, "selected": False, "editable": False,
                "classes": "choice is-draggable", "cursor": "url(data:image/png;base64,private), grabbing",
                "draggable": True, "pointerEvents": True, "ariaChecked": "mixed",
                "ariaCurrent": "step", "ariaExpanded": "false", "ariaPressed": "mixed",
                "ariaSelected": "true", "ariaDisabled": "false", "ariaHasPopup": "listbox",
                "ariaGrabbed": "true", "ariaDropeffect": "move",
                "ariaControls": [{"element_id": 1}, {"region_id": "region-1"}, {"dom_id": "private"}],
                "region_id": "region-1", "rect": {"x": 20, "y": 30, "width": 100, "height": 40},
            }, {
                "id": 1, "tag": "button", "role": "button", "text": "Options", "href": "",
                "disabled": False, "checked": False, "selected": False, "editable": False,
                "region_id": "region-1", "rect": {"x": 150, "y": 30, "width": 80, "height": 40},
            }],
            "regions": [{
                "id": "region-1", "parent_id": None, "tag": "main", "role": "main", "label": "",
                "rect": {"x": 0, "y": 0, "width": 780, "height": 580},
            }],
            "surfaces": [], "media": [], "links": [], "selected": [],
            "state": {"ready": "complete", "busy": 0, "live": []}, "truncation": {},
        }
        session = BrowserTaskSession(object())

        snapshot = session._snapshot(raw)
        element = snapshot["elements"][0]
        self.assertEqual(element["cursor"], "grabbing")
        self.assertTrue(element["draggable"])
        self.assertTrue(element["pointer_events"])
        self.assertEqual(element["aria_checked"], "mixed")
        self.assertEqual(element["aria_controls"], [{"element_id": 1}, {"region_id": "region-1"}])
        self.assertNotIn("private", repr(element))

        changed = dict(raw)
        changed["elements"] = [dict(raw["elements"][0], ariaExpanded="true"), raw["elements"][1]]
        previous_signature = session._observation_signature(snapshot)
        next_snapshot = session._snapshot(changed)
        self.assertNotEqual(previous_signature, session._observation_signature(next_snapshot))

    def test_fresh_click_revalidation_compares_sanitized_affordances(self):
        raw = {
            "title": "Example", "url": "https://example.com/", "text": "",
            "elements": [{
                "id": 0, "tag": "button", "role": "button", "text": "Open options", "href": "",
                "disabled": False, "checked": False, "selected": False, "editable": False,
                "classes": "choice", "cursor": "pointer", "draggable": False, "pointerEvents": True,
                "ariaChecked": "false", "ariaCurrent": "false", "ariaExpanded": "true",
                "ariaPressed": "false", "ariaSelected": "false", "ariaDisabled": "false",
                "ariaHasPopup": "menu", "ariaGrabbed": "false", "ariaDropeffect": "none",
                "ariaControls": [{"element_id": 1}],
            }, {
                "id": 1, "tag": "div", "role": "menu", "text": "", "href": "",
                "disabled": False, "checked": False, "selected": False, "editable": False,
            }],
            "regions": [], "surfaces": [], "media": [], "links": [], "selected": [],
            "state": {"ready": "complete", "busy": 0, "live": []}, "truncation": {},
        }

        class StaticChrome:
            def inspect_page(self, _target_id):
                return copy.deepcopy(raw)

        session = BrowserTaskSession(StaticChrome())
        session.target_id = "synthetic-target"
        session.state = "running"
        snapshot = session._snapshot(copy.deepcopy(raw))

        fresh = session._fresh_element(snapshot["snapshot_id"], 0)

        self.assertEqual(fresh["id"], 0)
        self.assertEqual(fresh["ariaControls"], [{"element_id": 1}])

    def test_collector_expressions_parse_without_chrome(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is unavailable for the local syntax check")

        chrome = IsolatedChrome(".")
        expressions: list[str] = []
        chrome._page_target = lambda _target: {
            "url": "https://example.com/", "webSocketDebuggerUrl": "ws://127.0.0.1/devtools",
        }

        def capture(_ws, _method, params):
            expression = params["expression"]
            expressions.append(expression)
            if expression == OBSERVATION_EXPRESSION:
                value = {
                    "viewport": {"width": 800, "height": 600}, "surfaces": [], "media": [], "links": [],
                    "selected": [], "truncation": {}, "state": {"ready": "complete", "busy": 0, "live": []},
                    "state_revision": "synthetic", "observation": {"status": "ok", "reason": ""},
                }
            else:
                value = {
                    "title": "Example", "url": "https://example.com/", "text": "", "elements": [],
                    "regions": [], "regionsTruncated": False, "visibleRegions": 0,
                }
            return {"result": {"value": value}}

        chrome._cdp_request = capture
        chrome.inspect_page("synthetic-target")

        pointer_chrome = IsolatedChrome(".")
        pointer_chrome._page_target = chrome._page_target
        pointer_chrome._render_ai_cursor = lambda *_args: False

        def capture_point(_ws, method, params):
            if method == "Runtime.evaluate":
                expressions.append(params["expression"])
                return {"result": {"value": {"ok": True, "start": {"x": 10, "y": 10}, "end": None}}}
            return {}

        pointer_chrome._cdp_request = capture_point
        pointer_chrome.point_surface("synthetic-target", {
            "id": "surface-0", "node_index": 0, "tag": "div", "role": "", "kind": "control",
            "label": "Draggable", "alt": "", "classes": "draggable", "cursor": "grab",
            "draggable": True, "pointer_events": True, "pointer": True, "href": "", "unsafe_link": False,
            "rect": {"x": 0, "y": 0, "width": 20, "height": 20}, "selected": False,
            "orientation": "", "position": {}, "visual_style": {}, "visual_revision": "",
            "aria_checked": None, "aria_current": None, "aria_expanded": None, "aria_pressed": None,
            "aria_selected": None, "aria_disabled": None, "aria_has_popup": None,
            "aria_grabbed": None, "aria_dropeffect": None, "aria_controls": None,
        }, 0.5, 0.5)

        for expression in [IsolatedChrome._interactive_elements_js(), *expressions]:
            checked = subprocess.run(
                [node, "--check", "-"], input=expression, text=True, capture_output=True, check=False,
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == "__main__":
    unittest.main()
