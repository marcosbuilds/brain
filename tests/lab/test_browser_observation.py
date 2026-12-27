from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from lab.browser import IsolatedChromeError
from lab.browser_observation import normalize_observation
from lab.browser_session import BrowserTaskSession


def visual_page(*, selected: bool = False) -> dict[str, object]:
    surfaces = []
    elements = []
    for index in range(64):
        classes = "cell selected" if selected and index == 12 else "cell"
        label = f"side pawn, {index}"
        rect = {"x": 20 + (index % 8) * 40, "y": 20 + (index // 8) * 40, "width": 40, "height": 40}
        surfaces.append({"id": f"surface-{index}", "nodeIndex": index, "tag": "button", "role": "gridcell",
                         "kind": "grid", "label": label, "alt": "", "classes": classes, "rect": rect,
                         "disabled": False, "sensitive": False, "selected": selected and index == 12,
                         "position": {"row": str(index // 8 + 1), "col": str(index % 8 + 1)}, "orientation": "", "pointer": True})
        elements.append({"id": index, "tag": "button", "role": "gridcell", "text": label, "type": "", "autocomplete": "",
                         "href": "", "disabled": False, "checked": False, "selected": selected and index == 12,
                         "editable": False, "rect": rect, "classes": classes})
    return {
        "title": "Local board", "url": "https://example.org/play", "text": "Select a piece",
        "authRequired": False, "sensitiveField": False, "captchaRequired": False,
        "scrollState": {"window_y": 0, "window_height": 800, "document_height": 800},
        "viewport": {"width": 800, "height": 800}, "elements": elements, "surfaces": surfaces,
        "links": [{"text": "Help", "href": "https://example.org/help?token=hidden#part", "rect": {"x": 5, "y": 5, "width": 40, "height": 20}},
                   {"text": "Private", "href": "http://127.0.0.1/admin", "rect": {"x": 50, "y": 5, "width": 40, "height": 20}}],
        "media": [{"id": 0, "kind": "video", "paused": False, "ended": False, "muted": True, "volume": 0,
                   "advertisementContext": True,
                   "currentTime": 4.25,
                   "duration": 20, "readyState": 4, "error": False, "width": 640, "height": 360}],
        "selected": [], "state": {"ready": "complete", "busy": 0, "scroll": {"x": 0, "y": 0, "height": 800, "viewport": 800}},
        "mediaRevision": "media-1", "aiCursor": {"visible": True, "x": 100, "y": 100},
    }


class FakeVisualChrome:
    def __init__(self) -> None:
        self.current = visual_page()
        self.points: list[tuple[object, ...]] = []
        self.closed: list[str] = []
        self.open_count = 0

    def open_url(self, url: str, *, foreground: bool = False) -> str:
        self.open_count += 1
        return f"visual-target-{self.open_count}"

    def inspect_page(self, _target_id: str) -> dict[str, object]:
        return copy.deepcopy(self.current)

    def point_surface(self, target_id: str, surface: dict[str, object], x: float, y: float,
                      end_x: float | None = None, end_y: float | None = None) -> None:
        self.points.append((target_id, surface["id"], x, y, end_x, end_y))
        self.current["text"] = "Visual selection changed"
        self.current["surfaces"][12]["selected"] = True
        self.current["surfaces"][12]["classes"] = "cell selected"

    def focus(self, _target_id: str) -> None:
        pass

    def background(self, _target_id: str) -> None:
        pass

    def close_target(self, target_id: str) -> None:
        self.closed.append(target_id)


class BrowserObservationTests(unittest.TestCase):
    def test_observation_covers_shadow_roots_and_searchbox_roles(self):
        from lab.browser_observation import OBSERVATION_EXPRESSION

        self.assertIn("host.shadowRoot", OBSERVATION_EXPRESSION)
        self.assertIn("focused!==document.body", OBSERVATION_EXPRESSION)
        self.assertIn("[role=searchbox]", OBSERVATION_EXPRESSION)
        self.assertIn("[role=combobox]", OBSERVATION_EXPRESSION)
        self.assertIn("const mediaCandidates=deepQuery('video,audio')", OBSERVATION_EXPRESSION)

    def test_keeps_all_grid_controls_and_filters_link_secrets_and_private_destinations(self):
        observed = normalize_observation(visual_page())
        self.assertEqual(len(observed["surfaces"]), 64)
        self.assertEqual(len(observed["links"]), 1)
        self.assertEqual(observed["links"][0]["href"], "https://example.org/help")
        self.assertNotIn("token=hidden", repr(observed))
        self.assertEqual(observed["media"][0]["current_time"], 4.25)
        self.assertTrue(observed["media"][0]["muted"])
        self.assertEqual(observed["media"][0]["volume"], 0)
        self.assertTrue(observed["media"][0]["advertisement_context"])

    def test_visual_selection_changes_revision_but_cursor_and_clock_noise_do_not(self):
        baseline = visual_page()
        baseline["text"] = "Select a piece at 08:45"
        first = normalize_observation(baseline)["state_revision"]
        cursor_only = copy.deepcopy(baseline)
        cursor_only["aiCursor"] = {"visible": True, "x": 500, "y": 300}
        cursor_only["text"] = "Select a piece at 12:30"
        self.assertEqual(normalize_observation(cursor_only)["state_revision"], first)
        selected_page = visual_page(selected=True)
        selected_page["text"] = baseline["text"]
        selected = normalize_observation(selected_page)["state_revision"]
        self.assertNotEqual(selected, first)

    def test_canvas_visual_digest_and_truncation_are_reported(self):
        raw = visual_page()
        raw["surfaces"] = [{"id": "surface-0", "nodeIndex": 0, "tag": "canvas", "role": "", "kind": "canvas",
                            "label": "", "alt": "", "classes": "", "rect": {"x": 0, "y": 0, "width": 400, "height": 400},
                            "visualRevision": "pixel-a", "position": {}, "orientation": ""}]
        raw["truncation"] = {"controls": True, "visible_controls": 240}
        first = normalize_observation(raw)
        self.assertEqual(first["observation"]["status"], "partial")
        self.assertTrue(first["truncation"]["controls"])
        raw["surfaces"][0]["visualRevision"] = "pixel-b"
        self.assertNotEqual(normalize_observation(raw)["state_revision"], first["state_revision"])

    def test_loading_document_is_partial_and_hidden_media_is_observed(self):
        raw = visual_page()
        raw["state"] = {"ready": "interactive", "busy": 0}
        raw["media"] = [{"id": 0, "kind": "audio", "paused": False, "ended": False,
                         "currentTime": 2.5, "duration": 10, "readyState": 4, "error": False}]
        observed = normalize_observation(raw)
        self.assertEqual(observed["observation"]["status"], "partial")
        self.assertEqual(observed["observation"]["reason"], "document_still_loading")
        self.assertEqual(observed["media"][0]["kind"], "audio")
        self.assertFalse(observed["media"][0]["paused"])

    def test_geometry_and_cursor_hover_do_not_count_as_semantic_progress(self):
        before = visual_page()
        after = copy.deepcopy(before)
        after["aiCursor"] = {"visible": True, "x": 300, "y": 300}
        for surface in after["surfaces"]:
            surface["rect"]["x"] += 3
            surface["hovered"] = True
            surface["visualStyle"] = {"background": "rgb(2, 2, 2)"}
        self.assertEqual(normalize_observation(before)["state_revision"], normalize_observation(after)["state_revision"])

    def test_wait_returns_fresh_semantic_snapshot_or_bounded_waiting_state(self):
        chrome = FakeVisualChrome()
        session = BrowserTaskSession(chrome)
        with patch("lab.browser_session.time.sleep", return_value=None):
            snapshot = session.open("https://example.org/play")
            waiting = session.wait_for_change(snapshot["snapshot_id"], 0)
        self.assertEqual(waiting["status"], "waiting")
        self.assertNotEqual(waiting["snapshot_id"], snapshot["snapshot_id"])
        invalid = session.wait_for_change(waiting["snapshot_id"], 5_001)
        self.assertEqual(invalid["status"], "blocked")

    def test_point_revalidates_surface_and_supports_a_validated_drag(self):
        chrome = FakeVisualChrome()
        session = BrowserTaskSession(chrome)
        with patch("lab.browser_session.time.sleep", return_value=None):
            snapshot = session.open("https://example.org/play")
            result = session.point(snapshot["snapshot_id"], "surface-12", .2, .4, .8, .6)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(chrome.points, [("visual-target-1", "surface-12", .2, .4, .8, .6)])

    def test_point_blocks_stale_surface_and_approval_like_action(self):
        chrome = FakeVisualChrome()
        session = BrowserTaskSession(chrome)
        snapshot = session.open("https://example.org/play")
        chrome.current["surfaces"][12]["classes"] = "cell moved"
        stale = session.point(snapshot["snapshot_id"], "surface-12", .5, .5)
        self.assertEqual(stale["status"], "stale_snapshot")
        self.assertEqual(chrome.points, [])

        chrome = FakeVisualChrome()
        chrome.current["surfaces"][0]["label"] = "Submit order"
        session = BrowserTaskSession(chrome)
        snapshot = session.open("https://example.org/play")
        blocked = session.point(snapshot["snapshot_id"], "surface-0", .5, .5)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(chrome.points, [])

    def test_open_waits_briefly_for_hydration_before_returning_sparse_controls(self):
        chrome = FakeVisualChrome()
        initial = visual_page()
        initial["elements"] = initial["elements"][:4]
        initial["state"] = {"ready": "loading", "busy": 1}
        reads = {"count": 0}

        def inspect(_target_id: str) -> dict[str, object]:
            reads["count"] += 1
            return copy.deepcopy(initial if reads["count"] == 1 else chrome.current)

        chrome.inspect_page = inspect
        with patch("lab.browser_session.time.sleep", return_value=None):
            snapshot = BrowserTaskSession(chrome).open("https://example.org/play")
        self.assertEqual(snapshot["status"], "ok")
        self.assertEqual(len(snapshot["elements"]), 64)
        self.assertEqual(reads["count"], 2)

    def test_cancel_closes_only_owned_tabs_and_interrupts_pending_wait(self):
        chrome = FakeVisualChrome()
        session = BrowserTaskSession(chrome)
        snapshot = session.open("https://example.org/first")
        first_target = session.target_id
        second = session.open("https://example.org/second")
        self.assertEqual(second["status"], "ok")
        self.assertNotEqual(first_target, session.target_id)
        self.assertEqual(chrome.closed, [first_target])
        with patch("lab.browser_session.time.sleep", side_effect=lambda _seconds: session.cancel()):
            result = session.wait_for_change(second["snapshot_id"], 500)
        self.assertEqual(result["status"], "cancelled")
        self.assertIn("visual-target-2", chrome.closed)

    def test_unknown_typing_result_gets_one_fresh_read_and_can_recover(self):
        chrome = FakeVisualChrome()
        field = {"id": 0, "tag": "input", "role": "textbox", "text": "Search", "type": "search",
                 "autocomplete": "", "href": "", "disabled": False, "checked": False, "selected": False,
                 "editable": True}
        chrome.current["elements"] = [field]
        chrome.type_text = lambda *_args: (_ for _ in ()).throw(IsolatedChromeError("unconfirmed"))
        session = BrowserTaskSession(chrome)
        snapshot = session.open("https://example.org/search")
        uncertain = session.type_text(snapshot["snapshot_id"], 0, "public query")
        self.assertEqual(uncertain["status"], "unknown")
        self.assertFalse(uncertain["action_retried"])
        recovered = session.inspect()
        self.assertEqual(recovered["status"], "ok")


if __name__ == "__main__":
    unittest.main()
