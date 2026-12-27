import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lab.browser import IsolatedChrome, IsolatedChromeError, validate_public_http_url
from lab.browser_session import BrowserTaskSession


def page(*, auth=False, captcha=False, elements=None, url="https://example.com/", scroll_state=None, media_revision=""):
    return {
        "title": "Example",
        "url": url,
        "text": "Public example page user@example.com",
        "authRequired": auth,
        "sensitiveField": auth,
        "captchaRequired": captcha,
        "scrollState": scroll_state or {
            "window_y": 0, "window_height": 800, "document_height": 1_600,
            "container_top": None, "container_height": None, "container_total": None,
        },
        "mediaRevision": media_revision,
        "aiCursor": {
            "id": "brain-lab-cursor", "owner": "Brain",
            "visible": False, "x": None, "y": None,
        },
        "elements": elements or [{
            "id": 0, "tag": "button", "role": "button", "text": "Continue",
            "type": "", "autocomplete": "", "href": "", "disabled": False,
            "editable": False,
        }],
    }


class FakeChrome:
    def __init__(self, current=None):
        self.current = current or page()
        self.focused = []
        self.closed = []
        self.clicks = []
        self.typed = []
        self.scrolls = []
        self.moves = []
        self.fail_click = False
        self.advance_on_click = False
        self.fail_focus = False
        self.pending_page_reads = 0
        self.advance_on_scroll = False

    def open_url(self, url, *, foreground=False):
        self.opened_url = url
        self.opened_foreground = foreground
        return "target-1"

    def inspect_page(self, _target_id):
        if self.pending_page_reads:
            self.pending_page_reads -= 1
            return page(url="about:blank")
        return copy.deepcopy(self.current)

    def focus(self, target_id):
        if self.fail_focus:
            raise IsolatedChromeError("simulated focus failure")
        self.focused.append(target_id)

    def click_element(self, target_id, element_id, expected_signature):
        if self.fail_click:
            raise IsolatedChromeError("simulated action timeout")
        self.clicks.append((target_id, element_id))
        if self.advance_on_click:
            self.current["text"] = "The page advanced after the button was clicked."

    def move_to_element(self, target_id, element_id, expected_signature):
        self.moves.append((target_id, element_id))
        self.current["aiCursor"] = {
            "id": "brain-lab-cursor", "owner": "Brain",
            "visible": True, "x": 220, "y": 140,
        }

    def type_text(self, target_id, element_id, text, expected_signature):
        self.typed.append((target_id, element_id, text))

    def scroll(self, target_id, direction, pixels):
        self.scrolls.append((target_id, direction, pixels))
        if self.advance_on_scroll:
            self.current["scrollState"]["window_y"] += pixels if direction == "down" else -pixels
            self.current["mediaRevision"] = str(int(self.current.get("mediaRevision") or "0") + 1)

    def close_target(self, target_id):
        self.closed.append(target_id)


class BrowserTaskSessionTests(unittest.TestCase):
    def setUp(self):
        self.sleep_patch = patch("lab.browser_session.time.sleep", return_value=None)
        self.sleep_patch.start()
        self.addCleanup(self.sleep_patch.stop)
        self.chrome = FakeChrome()
        self.session = BrowserTaskSession(self.chrome)

    def test_public_url_gate_blocks_local_and_non_http_schemes(self):
        with self.assertRaises(IsolatedChromeError):
            validate_public_http_url("http://127.0.0.1/admin")
        with self.assertRaises(IsolatedChromeError):
            validate_public_http_url("javascript:alert(1)")
        with self.assertRaises(IsolatedChromeError):
            validate_public_http_url("http://localhost/private")

    def test_chess_com_automation_is_blocked_by_site_terms(self):
        result = self.session.open("https://www.chess.com/play/computer")
        self.assertEqual(result, {
            "status": "blocked", "reason": "automated_access_prohibited_by_site_terms",
        })
        self.assertFalse(hasattr(self.chrome, "opened_url"))

    def test_password_page_focuses_chrome_without_returning_page_text(self):
        self.chrome.current = page(auth=True)
        result = self.session.open("https://example.com/login")
        self.assertEqual(result["status"], "waiting_for_user")
        self.assertNotIn("text", result)
        self.assertEqual(self.session.state, "waiting_for_user")
        self.assertEqual(self.chrome.focused, ["target-1"])

        still_waiting = self.session.resume()
        self.assertEqual(still_waiting["status"], "waiting_for_user")
        self.chrome.current = page(url="https://example.com/home")
        resumed = self.session.resume()
        self.assertEqual(resumed["status"], "ok")
        self.assertEqual(self.session.state, "running")

    def test_captcha_pauses_without_exposing_page_or_clicking(self):
        self.chrome.current = page(captcha=False)
        self.chrome.current["text"] = "Verify that you are human to continue."
        result = self.session.open("https://example.com/")
        self.assertEqual(result["status"], "waiting_for_user")
        self.assertEqual(result["reason"], "human_verification_requires_manual_action")
        self.assertNotIn("text", result)
        self.assertEqual(self.session.state, "waiting_for_user")
        self.assertEqual(self.chrome.clicks, [])
        self.assertEqual(self.chrome.focused, ["target-1"])

        self.chrome.current = page(captcha=False)
        resumed = self.session.resume()
        self.assertEqual(resumed["status"], "ok")
        self.assertEqual(self.session.state, "running")

    def test_captcha_control_is_not_clicked_even_when_page_marker_is_missing(self):
        self.chrome.current = page(captcha=False, elements=[{
            "id": 0, "tag": "button", "role": "checkbox", "text": "I am not a robot",
            "type": "", "autocomplete": "", "href": "", "disabled": False,
            "editable": False,
        }])
        snapshot = self.session.open("https://example.com/")
        result = self.session.click(snapshot["snapshot_id"], 0)

        self.assertEqual(result["status"], "waiting_for_user")
        self.assertEqual(result["reason"], "human_verification_requires_manual_action")
        self.assertEqual(self.chrome.clicks, [])

    def test_visibility_is_selected_per_open_request(self):
        result = self.session.open("https://example.com/", visibility="foreground")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(self.chrome.opened_foreground)
        second = BrowserTaskSession(self.chrome)
        result = second.open("https://example.com/")
        self.assertEqual(result["status"], "ok")
        self.assertFalse(self.chrome.opened_foreground)

    def test_invalid_visibility_never_starts_a_tab(self):
        result = self.session.open("https://example.com/", visibility="automatic")
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(hasattr(self.chrome, "opened_url"))

    def test_focus_failure_is_reported_without_losing_paused_session(self):
        self.chrome.current = page(auth=True)
        self.chrome.fail_focus = True
        result = self.session.open("https://example.com/login")
        self.assertEqual(result["status"], "waiting_for_user")
        self.assertEqual(result["browser_focus"], "focus_failed")
        self.assertEqual(self.session.state, "waiting_for_user")

    def test_page_query_and_common_private_values_are_not_returned(self):
        self.chrome.current = page(url="https://example.com/profile?token=secret")
        result = self.session.open("https://example.com/profile")
        self.assertEqual(result["page"]["url"], "https://example.com/profile")
        self.assertNotIn("user@example.com", result["text"])
        self.assertNotIn("token=secret", result["page"]["url"])

    def test_open_waits_for_initial_navigation_instead_of_accepting_blank_tab(self):
        self.chrome.pending_page_reads = 1
        result = self.session.open("https://example.com/")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["page"]["url"], "https://example.com/")
        self.assertEqual(self.chrome.pending_page_reads, 0)

    def test_stale_snapshot_cannot_click_a_changed_page(self):
        snapshot = self.session.open("https://example.com/")
        self.chrome.current = page(url="https://example.com/another")
        result = self.session.click(snapshot["snapshot_id"], 0)
        self.assertEqual(result["status"], "stale_snapshot")
        self.assertEqual(self.chrome.clicks, [])

    def test_ai_cursor_moves_to_accessible_element_without_clicking(self):
        snapshot = self.session.open("https://example.com/")
        moved = self.session.move_to(snapshot["snapshot_id"], 0)

        self.assertEqual(moved["status"], "ok")
        self.assertEqual(moved["ai_cursor"]["id"], "brain-lab-cursor")
        self.assertEqual(moved["ai_cursor"]["owner"], "Brain")
        self.assertTrue(moved["ai_cursor"]["visible"])
        self.assertEqual((moved["ai_cursor"]["x"], moved["ai_cursor"]["y"]), (220, 140))
        self.assertEqual(self.chrome.moves, [("target-1", 0)])
        self.assertEqual(self.chrome.clicks, [])

    def test_risky_action_waits_for_one_time_user_approval(self):
        self.chrome.current = page(elements=[{
            "id": 0, "tag": "button", "role": "button", "text": "Pay now",
            "type": "", "autocomplete": "", "href": "", "disabled": False,
            "editable": False,
        }])
        snapshot = self.session.open("https://example.com/")
        pending = self.session.click(snapshot["snapshot_id"], 0)
        self.assertEqual(pending["status"], "waiting_for_approval")
        self.assertEqual(self.chrome.clicks, [])
        self.assertEqual(self.session.approve("wrong-id")["status"], "blocked")
        self.chrome.advance_on_click = True
        completed = self.session.approve(str(pending["approval_id"]))
        self.assertEqual(completed["status"], "ok")
        self.assertEqual(self.chrome.clicks, [("target-1", 0)])

    def test_click_without_visible_progress_stops_before_another_click(self):
        snapshot = self.session.open("https://example.com/")
        result = self.session.click(snapshot["snapshot_id"], 0)
        self.assertEqual(result["status"], "no_progress")
        self.assertEqual(result["reason"], "no_visible_page_change_after_action; do_not_repeat")
        self.assertEqual(self.chrome.clicks, [("target-1", 0)])

    def test_scroll_position_or_video_change_counts_as_visible_progress(self):
        snapshot = self.session.open("https://example.com/")
        self.chrome.advance_on_scroll = True

        result = self.session.scroll(snapshot["snapshot_id"], "down", 500)

        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["page_revision"], snapshot["page_revision"])
        self.assertEqual(result["scroll_state"]["window_y"], 500)
        self.assertEqual(result["media_revision"], "1")

    def test_scroll_without_any_page_or_media_change_is_still_no_progress(self):
        snapshot = self.session.open("https://example.com/")

        result = self.session.scroll(snapshot["snapshot_id"], "down", 500)

        self.assertEqual(result["status"], "no_progress")
        self.assertEqual(self.chrome.scrolls, [("target-1", "down", 500)])

    def test_secret_input_is_never_filled_by_model(self):
        self.chrome.current = page(auth=False, elements=[{
            "id": 0, "tag": "input", "role": "", "text": "Password",
            "type": "password", "autocomplete": "current-password", "href": "",
            "disabled": False, "editable": True,
        }])
        self.chrome.current["sensitiveField"] = False
        snapshot = self.session.open("https://example.com/")
        self.assertEqual(snapshot["status"], "ok")
        result = self.session.type_text(snapshot.get("snapshot_id"), 0, "not-a-real-secret")
        self.assertEqual(result["status"], "waiting_for_user")
        self.assertEqual(self.chrome.typed, [])

    def test_user_provided_date_of_birth_field_is_fillable_for_the_current_task(self):
        self.chrome.current = page(auth=False, elements=[{
            "id": 0, "tag": "input", "role": "", "text": "Date of birth",
            "type": "date", "autocomplete": "bday", "href": "",
            "disabled": False, "editable": True,
        }])
        snapshot = self.session.open("https://example.com/")
        result = self.session.type_text(snapshot["snapshot_id"], 0, "2000-01-02")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(self.chrome.typed, [("target-1", 0, "2000-01-02")])
        self.assertNotIn("2000-01-02", repr(self.session.status()))

    def test_uncertain_click_is_not_retried_and_finish_closes_only_owned_tab(self):
        snapshot = self.session.open("https://example.com/")
        self.chrome.fail_click = True
        uncertain = self.session.click(snapshot["snapshot_id"], 0)
        self.assertEqual(uncertain["status"], "unknown")
        self.assertEqual(self.chrome.clicks, [])
        self.chrome.fail_click = False
        resumed = self.session.resume()
        self.assertEqual(resumed["status"], "ok")
        ended = self.session.finish(close_tab=True)
        self.assertEqual(ended["status"], "completed")
        self.assertEqual(self.chrome.closed, ["target-1"])

    def test_finish_keeps_a_completed_task_tab_open_by_default(self):
        self.session.open("https://example.com/")

        ended = self.session.finish()

        self.assertEqual(ended["status"], "completed")
        self.assertEqual(ended["browser_session"], "kept_open")
        self.assertTrue(self.session.kept_open)
        self.assertEqual(self.session.target_id, "target-1")
        self.assertEqual(self.chrome.closed, [])
        inspected = self.session.inspect()
        self.assertEqual(inspected["status"], "ok")
        self.assertTrue(self.session.kept_open)
        cancelled = self.session.cancel()
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(self.chrome.closed, ["target-1"])


class IsolatedChromeStartupTests(unittest.TestCase):
    def test_chrome_uses_its_default_new_tab_instead_of_forcing_about_blank(self):
        with tempfile.TemporaryDirectory() as root:
            chrome = IsolatedChrome(root)
            chrome.profile_dir.mkdir(parents=True)
            (chrome.profile_dir / "DevToolsActivePort").write_text("9222\n/devtools/browser/test\n")
            chrome._find_chrome = lambda: Path("chrome.exe")
            process = unittest.mock.Mock()
            process.poll.return_value = None
            with (
                patch("lab.browser.subprocess.Popen", return_value=process) as popen,
                patch.object(chrome, "_version", side_effect=[
                    None, {"Browser": "Chrome/test"}, {"Browser": "Chrome/test"},
                ]),
                patch.object(chrome, "background"),
                patch("lab.browser.time.sleep"),
            ):
                chrome.start(background=True)

            arguments = popen.call_args.args[0]
            self.assertIn("--new-window", arguments)
            self.assertNotIn("about:blank", arguments)
            self.assertNotIn("about:blank", arguments[-1])

    def test_requested_public_url_is_opened_directly_in_a_new_target(self):
        chrome = IsolatedChrome(".")
        with (
            patch.object(chrome, "start"),
            patch.object(chrome, "_browser_websocket_url", return_value="ws://127.0.0.1/devtools/browser/test"),
            patch.object(chrome, "_cdp_request", return_value={"targetId": "target-direct"}) as request,
            patch.object(chrome, "focus") as focus,
        ):
            target_id = chrome.open_url("https://example.com/chess", foreground=True)

        self.assertEqual(target_id, "target-direct")
        self.assertEqual(request.call_args.args[1], "Target.createTarget")
        self.assertEqual(request.call_args.args[2], {
            "url": "https://example.com/chess", "background": False,
        })
        focus.assert_called_once_with("target-direct")


if __name__ == "__main__":
    unittest.main()
