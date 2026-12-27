"""Typed browser task state and safety gates for the Brain lab."""
from __future__ import annotations

from dataclasses import dataclass
import re
import secrets
from threading import Event
import time
from typing import Any

from lab.browser import SEMANTIC_REGION_LIMIT, IsolatedChromeError, display_url, validate_public_http_url
from lab.browser_observation import (
    normalize_observation, safe_aria_controls, safe_aria_value, safe_cursor_value,
    safe_link_destination, surface_signature,
)


_APPROVAL_LABEL = re.compile(
    r"\b(?:buy|purchase|pay|order|checkout|submit|send|publish|post|delete|remove|transfer|invite|"
    r"comprar|pagar|pedido|enviar|publicar|postar|apagar|excluir|transferir|convidar|assinar)\b",
    re.IGNORECASE,
)
_SECRET_FIELD = re.compile(
    r"password|passwd|passcode|one.time.code|verification.code|otp|security.code|"
    r"card.number|cvv|cvc|captcha|recaptcha|hcaptcha|turnstile|senha|"
    r"código de verificação|codigo de verificacao",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_LONG_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_HUMAN_CHALLENGE_TEXT = re.compile(
    r"i am not a robot|i'm not a robot|verify (?:that )?you are human|"
    r"confirm you are human|complete (?:the )?security check|human verification|"
    r"não sou um robô|nao sou um robo|verificação humana|verificacao humana|"
    r"verificação de segurança|verificacao de seguranca",
    re.IGNORECASE,
)
_HUMAN_CHALLENGE_CONTROL = re.compile(
    r"captcha|recaptcha|hcaptcha|turnstile|not a robot|i am human|"
    r"verify.{0,30}human|human.{0,30}verification|não sou um robô|nao sou um robo",
    re.IGNORECASE,
)
_SAFE_TYPING_DIAGNOSTICS = frozenset({
    "typing_target_not_resolved",
    "typing_target_not_relocated",
    "typing_target_signature_changed",
    "typing_locator_evaluation_failed",
    "typing_page_target_unavailable",
    "typing_locator_request_failed",
    "typing_pointer_move_failed",
    "typing_pointer_press_failed",
    "typing_pointer_release_failed",
    "typing_target_not_editable",
    "typing_target_obscured",
    "focus_observation_failed",
    "focus_observation_invalid",
    "editable_focus_not_confirmed",
    "post_input_observation_failed",
    "post_input_focus_not_confirmed",
    "input_content_unchanged",
    "input_text_not_observed",
    "visibility_restore_unconfirmed",
})


@dataclass(frozen=True)
class PendingBrowserApproval:
    approval_id: str
    target_id: str
    snapshot_id: int
    element_id: int
    page_url: str
    element_signature: tuple[str, str, str]
    summary: str


class BrowserTaskSession:
    """Own one browser tab, its short-lived element map and pause transitions."""

    def __init__(self, chrome: Any) -> None:
        self.chrome = chrome
        self.state = "idle"
        self.target_id: str | None = None
        self._owned_target_ids: set[str] = set()
        self._cancel_event = Event()
        self._visibility = "background"
        self.snapshot_id = 0
        self.page_revision = 0
        self.kept_open = False
        self._page_url = ""
        self._last_observation_signature: tuple[object, ...] | None = None
        self._elements: dict[int, dict[str, object]] = {}
        self._surfaces: dict[str, dict[str, object]] = {}
        self.pending_approval: PendingBrowserApproval | None = None

    @property
    def active(self) -> bool:
        return self.state == "running" and self.target_id is not None and not self._cancel_event.is_set()

    def status(self) -> dict[str, object]:
        return {
            "state": self.state,
            "active": self.target_id is not None,
            "kept_open": self.kept_open,
            "page_revision": self.page_revision,
        }

    def open(self, url: str, *, visibility: str = "background") -> dict[str, object]:
        if not isinstance(visibility, str) or visibility not in {"background", "foreground"}:
            return {"status": "blocked", "reason": "invalid_browser_visibility"}
        if self.state in {"waiting_for_user", "waiting_for_approval"}:
            return {"status": self.state, "reason": "resolve_the_pending_step_first"}
        self._cancel_event.clear()
        try:
            address = validate_public_http_url(url)
        except IsolatedChromeError as exc:
            return {"status": "blocked", "reason": str(exc)}
        previous_targets = set(self._owned_target_ids)
        try:
            new_target_id = self.chrome.open_url(
                address, foreground=visibility == "foreground",
            )
        except IsolatedChromeError:
            return {"status": "blocked", "reason": "url_or_browser_rejected"}
        self.target_id = new_target_id
        self._visibility = visibility
        self._owned_target_ids.add(new_target_id)
        for previous_id in previous_targets:
            if previous_id == new_target_id:
                continue
            try:
                self.chrome.close_target(previous_id)
            except IsolatedChromeError:
                continue
            self._owned_target_ids.discard(previous_id)
        self.state = "running"
        self.kept_open = False
        self._elements.clear()
        self._page_url = ""
        self.page_revision = 0
        self._last_observation_signature = None
        deadline = time.monotonic() + 12.0
        hydration_deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                raw = self.chrome.inspect_page(self.target_id)
            except IsolatedChromeError:
                time.sleep(0.15)
                continue
            try:
                validate_public_http_url(str(raw.get("url", "")))
            except IsolatedChromeError:
                time.sleep(0.15)
                continue
            if self._requires_user(raw):
                return self._wait_for_user(raw)
            state = raw.get("state") if isinstance(raw.get("state"), dict) else {}
            raw_elements = raw.get("elements") if isinstance(raw.get("elements"), list) else []
            needs_hydration = isinstance(raw.get("state"), dict) and (
                len(raw_elements) < 5 or state.get("ready") not in {None, "complete"}
                or bool(state.get("busy"))
            )
            if needs_hydration and time.monotonic() < hydration_deadline:
                time.sleep(0.15)
                continue
            self.state = "running"
            return self._snapshot(raw)
        self.state = "unknown"
        return {"status": "unknown", "reason": "initial_navigation_unconfirmed; do_not_repeat_automatically"}

    def inspect(self) -> dict[str, object]:
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        if self.target_id is None:
            return {"status": "no_active_session"}
        if self.state == "waiting_for_approval":
            return {"status": "waiting_for_approval"}
        if self.state == "waiting_for_user":
            return {"status": "waiting_for_user"}
        try:
            raw = self.chrome.inspect_page(self.target_id)
        except IsolatedChromeError:
            if self._cancel_event.is_set():
                return {"status": "cancelled"}
            self.state = "unknown"
            return {"status": "unknown", "reason": "page_state_unavailable; do_not_repeat_actions"}
        if self._requires_user(raw):
            return self._wait_for_user(raw)
        self.state = "running"
        return self._snapshot(raw)

    def click(self, snapshot_id: object, element_id: object) -> dict[str, object]:
        element = self._fresh_element(snapshot_id, element_id)
        if isinstance(element, dict) and element.get("status"):
            return element
        assert isinstance(element, dict) and self.target_id is not None
        label = str(element.get("text", "")).strip()
        if _HUMAN_CHALLENGE_CONTROL.search(label):
            return self._wait_for_user_from_element(
                element, reason="human_verification_requires_manual_action",
            )
        if self._is_secret_element(element):
            return self._wait_for_user_from_element(element)
        if _APPROVAL_LABEL.search(label):
            return self._request_approval(int(snapshot_id), int(element_id), element, label)
        return self._perform_click(int(snapshot_id), int(element_id), element)

    def move_to(self, snapshot_id: object, element_id: object) -> dict[str, object]:
        element = self._fresh_element(snapshot_id, element_id)
        if isinstance(element, dict) and element.get("status"):
            return element
        assert isinstance(element, dict) and self.target_id is not None
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        if element.get("disabled"):
            return {"status": "blocked", "reason": "target_is_disabled"}
        if not self._focus_for_action():
            return {"status": "blocked", "reason": "browser_focus_unavailable"}
        try:
            self.chrome.move_to_element(
                self.target_id, int(element_id), self._signature(element),
            )
        except IsolatedChromeError:
            self._restore_background()
            if self._cancel_event.is_set():
                return {"status": "cancelled"}
            self.state = "unknown"
            return {"status": "unknown", "reason": "cursor_move_unconfirmed; do_not_repeat_automatically"}
        if not self._restore_background():
            return {"status": "unknown", "reason": "browser_visibility_restore_unconfirmed"}
        return self.inspect()

    def type_text(self, snapshot_id: object, element_id: object, text: object) -> dict[str, object]:
        element = self._fresh_element(snapshot_id, element_id)
        if isinstance(element, dict) and element.get("status"):
            return element
        assert isinstance(element, dict) and self.target_id is not None
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        if self._is_secret_element(element):
            return self._wait_for_user_from_element(element)
        if not element.get("editable"):
            return {"status": "blocked", "reason": "target_is_not_an_editable_field"}
        if not isinstance(text, str) or not text or len(text) > 2_000:
            return {"status": "blocked", "reason": "text_length_out_of_range"}
        if not self._focus_for_action():
            return {"status": "blocked", "reason": "browser_focus_unavailable"}
        try:
            self.chrome.type_text(
                self.target_id, int(element_id), text, self._signature(element),
            )
        except IsolatedChromeError as exc:
            self._restore_background()
            if self._cancel_event.is_set():
                return {"status": "cancelled"}
            diagnostic = getattr(exc, "diagnostic_code", None)
            if diagnostic not in _SAFE_TYPING_DIAGNOSTICS:
                diagnostic = "input_effect_unconfirmed"
            recovered = self._recover_after_uncertain_action(
                "typing_result_unconfirmed; do_not_repeat_automatically",
                diagnostic_code=diagnostic,
            )
            recovered["typed_locally_confirmed"] = False
            return recovered
        if not self._restore_background():
            recovered = self._recover_after_uncertain_action(
                "typing_result_unconfirmed; do_not_repeat_automatically",
                diagnostic_code="visibility_restore_unconfirmed",
            )
            recovered["typed_locally_confirmed"] = False
            return recovered
        result = self._after_action(expect_visible_change=False)
        result["typed_locally_confirmed"] = True
        return result

    def scroll(self, snapshot_id: object, direction: object, pixels: object) -> dict[str, object]:
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        validation = self._fresh_element(snapshot_id, None, require_element=False)
        if validation.get("status"):
            return validation
        if not isinstance(direction, str) or direction not in {"up", "down"}:
            return {"status": "blocked", "reason": "invalid_scroll_direction"}
        if isinstance(pixels, bool) or not isinstance(pixels, int) or not 80 <= pixels <= 1_000:
            return {"status": "blocked", "reason": "invalid_scroll_distance"}
        assert self.target_id is not None
        if not self._focus_for_action():
            return {"status": "blocked", "reason": "browser_focus_unavailable"}
        try:
            self.chrome.scroll(self.target_id, direction, pixels)
        except IsolatedChromeError:
            self._restore_background()
            if self._cancel_event.is_set():
                return {"status": "cancelled"}
            self.state = "unknown"
            return {"status": "unknown", "reason": "scroll_result_unconfirmed"}
        if not self._restore_background():
            return {"status": "unknown", "reason": "browser_visibility_restore_unconfirmed"}
        return self._after_action()

    def wait_for_change(self, snapshot_id: object, timeout_ms: object = 3_000) -> dict[str, object]:
        """Wait briefly for a semantic observation change without issuing actions."""
        if self._cancel_event.is_set():
            return {"status": "cancelled", "reason": "browser_wait_cancelled"}
        if self.target_id is None or self.state != "running":
            return {"status": self.state if self.target_id else "no_active_session"}
        if isinstance(snapshot_id, bool) or not isinstance(snapshot_id, int) or snapshot_id != self.snapshot_id:
            return {"status": "stale_snapshot", "reason": "inspect_before_waiting"}
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or not 0 <= timeout_ms <= 5_000:
            return {"status": "blocked", "reason": "wait_timeout_out_of_range"}
        baseline = self._last_observation_signature
        deadline = time.monotonic() + timeout_ms / 1_000
        while True:
            if self._cancel_event.is_set():
                return {"status": "cancelled", "reason": "browser_wait_cancelled"}
            result = self.inspect()
            if result.get("status") != "ok":
                return result
            if baseline is None or self._last_observation_signature != baseline:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                result["status"] = "waiting"
                result["reason"] = "no_semantic_change_observed"
                return result
            time.sleep(min(0.12, remaining))

    def point(
        self, snapshot_id: object, surface_id: object, x: object, y: object,
        end_x: object = None, end_y: object = None,
    ) -> dict[str, object]:
        """Click or drag at fractions within one validated visual surface."""
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        if self.target_id is None or self.state != "running":
            return {"status": self.state if self.target_id else "no_active_session"}
        if isinstance(snapshot_id, bool) or not isinstance(snapshot_id, int) or snapshot_id != self.snapshot_id:
            return {"status": "stale_snapshot", "reason": "inspect_before_acting"}
        if not isinstance(surface_id, str):
            return {"status": "blocked", "reason": "surface_id_must_be_text"}
        if (end_x is None) != (end_y is None):
            return {"status": "blocked", "reason": "drag_endpoints_must_be_paired"}
        coords = (x, y) if end_x is None else (x, y, end_x, end_y)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1 for value in coords):
            return {"status": "blocked", "reason": "point_coordinates_out_of_range"}
        old = self._surfaces.get(surface_id)
        if old is None:
            return {"status": "blocked", "reason": "surface_not_in_latest_snapshot"}
        try:
            raw = self.chrome.inspect_page(self.target_id)
        except IsolatedChromeError:
            self.state = "unknown"
            return {"status": "unknown", "reason": "page_state_unavailable; do_not_repeat_actions"}
        if self._requires_user(raw):
            return self._wait_for_user(raw)
        if display_url(str(raw.get("url", ""))) != self._page_url:
            return {"status": "stale_snapshot", "reason": "page_url_changed"}
        current = next((item for item in normalize_observation(raw)["surfaces"] if item.get("id") == surface_id), None)
        if not isinstance(current, dict) or surface_signature(current) != surface_signature(old):
            return {"status": "stale_snapshot", "reason": "surface_changed"}
        label = str(current.get("label", ""))
        if current.get("sensitive") or _SECRET_FIELD.search(label):
            return self._wait_for_user_from_element({"text": label}, reason="secret_or_verification_surface_requires_human")
        if current.get("disabled"):
            return {"status": "blocked", "reason": "surface_is_disabled"}
        if current.get("unsafe_link"):
            return {"status": "blocked", "reason": "link_destination_not_allowed"}
        if current.get("href"):
            try:
                validate_public_http_url(str(current["href"]))
            except IsolatedChromeError:
                return {"status": "blocked", "reason": "link_destination_not_allowed"}
        if _HUMAN_CHALLENGE_CONTROL.search(label):
            return self._wait_for_user_from_element({"text": label}, reason="human_verification_requires_manual_action")
        if _APPROVAL_LABEL.search(label):
            return {"status": "blocked", "reason": "spatial_action_requires_accessible_approval_control"}
        if not self._focus_for_action():
            return {"status": "blocked", "reason": "browser_focus_unavailable"}
        before = self._last_observation_signature
        try:
            self.chrome.point_surface(
                self.target_id, current, float(x), float(y),
                float(end_x) if end_x is not None else None,
                float(end_y) if end_y is not None else None,
            )
        except IsolatedChromeError as exc:
            self._restore_background()
            if self._cancel_event.is_set():
                return {"status": "cancelled"}
            reason = str(exc)
            if reason in {"surface_occluded", "drag_endpoint_occluded", "surface_changed", "surface_missing"}:
                return {"status": "blocked", "reason": reason}
            self.state = "unknown"
            return {"status": "unknown", "reason": "spatial_action_unconfirmed; do_not_repeat_automatically"}
        if not self._restore_background():
            return {"status": "unknown", "reason": "browser_visibility_restore_unconfirmed"}
        return self._after_action(before=before)

    def approve(self, approval_id: str) -> dict[str, object]:
        pending = self.pending_approval
        if pending is None or approval_id != pending.approval_id:
            return {"status": "blocked", "reason": "approval_id_not_current"}
        if self.target_id != pending.target_id:
            self.state = "unknown"
            return {"status": "unknown", "reason": "browser_target_changed"}
        try:
            raw = self.chrome.inspect_page(pending.target_id)
        except IsolatedChromeError:
            self.state = "unknown"
            return {"status": "unknown", "reason": "page_state_unavailable; action_not_retried"}
        if self._requires_user(raw):
            return self._wait_for_user(raw)
        current = self._element_by_id(raw, pending.element_id)
        if display_url(str(raw.get("url", ""))) != pending.page_url or self._signature(current) != pending.element_signature:
            self.pending_approval = None
            self.state = "unknown"
            return {"status": "blocked", "reason": "page_changed; inspect before another action"}
        self.pending_approval = None
        self.state = "running"
        return self._perform_click(pending.snapshot_id, pending.element_id, current)

    def resume(self) -> dict[str, object]:
        if self.state == "waiting_for_approval":
            return {"status": "waiting_for_approval"}
        if self.state not in {"waiting_for_user", "unknown", "running"}:
            return {"status": "no_paused_session"}
        if self.target_id is None:
            return {"status": "no_active_session"}
        try:
            raw = self.chrome.inspect_page(self.target_id)
        except IsolatedChromeError:
            self.state = "unknown"
            return {"status": "unknown", "reason": "page_state_unavailable; do_not_repeat_actions"}
        if self._requires_user(raw):
            return self._wait_for_user(raw)
        self.state = "running"
        return self._snapshot(raw)

    def finish(self, *, close_tab: bool = False) -> dict[str, object]:
        if not isinstance(close_tab, bool):
            return {"status": "blocked", "reason": "close_tab_must_be_boolean"}
        retained_target = self.target_id if not close_tab else None
        targets_to_close = set(self._owned_target_ids)
        if retained_target is not None:
            targets_to_close.discard(retained_target)
        failed_targets: set[str] = set()
        for target_id in targets_to_close:
            try:
                self.chrome.close_target(target_id)
            except IsolatedChromeError:
                failed_targets.add(target_id)
                continue
            self._owned_target_ids.discard(target_id)
        if close_tab and failed_targets:
            self.state = "unknown"
            return {"status": "unknown", "reason": "task_tabs_close_unconfirmed"}
        if not close_tab and failed_targets:
            self.state = "unknown"
            return {"status": "unknown", "reason": "older_task_tabs_close_unconfirmed"}
        if close_tab:
            self.target_id = None
        self.pending_approval = None
        self._elements.clear()
        self.kept_open = self.target_id is not None and self.target_id in self._owned_target_ids
        self.state = "running" if self.kept_open else "completed"
        return {
            "status": "completed",
            "browser_session": "ended" if close_tab else "kept_open" if self.kept_open else "none",
            "page": {"url": self._page_url} if self._page_url else {},
        }

    def cancel(self) -> dict[str, object]:
        self._cancel_event.set()
        result = self.finish(close_tab=True)
        if result.get("status") == "completed":
            self.state = "cancelled"
            return {"status": "cancelled", "browser_session": "ended"}
        return result

    def _perform_click(self, snapshot_id: int, element_id: int, element: dict[str, object]) -> dict[str, object]:
        assert self.target_id is not None
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        if element.get("unsafeLink"):
            return {"status": "blocked", "reason": "link_destination_not_allowed"}
        if element.get("href"):
            try:
                validate_public_http_url(str(element["href"]))
            except IsolatedChromeError:
                return {"status": "blocked", "reason": "link_destination_not_allowed"}
        if not self._focus_for_action():
            return {"status": "blocked", "reason": "browser_focus_unavailable"}
        before = self._last_observation_signature
        try:
            self.chrome.click_element(self.target_id, element_id, self._signature(element))
        except IsolatedChromeError:
            self._restore_background()
            if self._cancel_event.is_set():
                return {"status": "cancelled"}
            self.state = "unknown"
            return {"status": "unknown", "reason": "click_result_unconfirmed; do_not_repeat_automatically"}
        if not self._restore_background():
            return {"status": "unknown", "reason": "browser_visibility_restore_unconfirmed"}
        return self._after_action(before=before)

    def _after_action(
        self, *, before: tuple[object, ...] | None = None, expect_visible_change: bool = True,
    ) -> dict[str, object]:
        if before is None:
            before = self._last_observation_signature
        if expect_visible_change:
            result = self.wait_for_change(self.snapshot_id, 1_500)
        else:
            result = self.inspect()
        if (
            expect_visible_change and result.get("status") == "waiting" and before is not None
            and self._last_observation_signature == before
        ):
            result["status"] = "no_progress"
            result["reason"] = "no_visible_page_change_after_action; do_not_repeat"
        return result

    def _recover_after_uncertain_action(
        self, reason: str, diagnostic_code: str | None = None,
    ) -> dict[str, object]:
        """Perform one fresh read after an uncertain effect; never repeat it."""
        if self.target_id is None or self._cancel_event.is_set():
            result = {"status": "cancelled" if self._cancel_event.is_set() else "unknown", "reason": reason}
            if diagnostic_code is not None:
                result["typing_diagnostic"] = diagnostic_code
            return result
        try:
            raw = self.chrome.inspect_page(self.target_id)
        except IsolatedChromeError:
            self.state = "unknown"
            result = {"status": "unknown", "reason": "page_state_unavailable; action_not_retried"}
            if diagnostic_code is not None:
                result["typing_diagnostic"] = diagnostic_code
            return result
        if self._requires_user(raw):
            result = self._wait_for_user(raw)
            if diagnostic_code is not None:
                result["typing_diagnostic"] = diagnostic_code
            return result
        snapshot = self._snapshot(raw)
        self.state = "unknown"
        snapshot["status"] = "unknown"
        snapshot["reason"] = reason
        snapshot["action_retried"] = False
        if diagnostic_code is not None:
            snapshot["typing_diagnostic"] = diagnostic_code
        return snapshot

    def _fresh_element(
        self, snapshot_id: object, element_id: object, *, require_element: bool = True,
    ) -> dict[str, object]:
        if self._cancel_event.is_set():
            return {"status": "cancelled"}
        if self.target_id is None or self.state != "running":
            return {"status": self.state if self.target_id else "no_active_session"}
        if isinstance(snapshot_id, bool) or not isinstance(snapshot_id, int) or snapshot_id != self.snapshot_id:
            return {"status": "stale_snapshot", "reason": "inspect_before_acting"}
        if not require_element:
            try:
                raw = self.chrome.inspect_page(self.target_id)
            except IsolatedChromeError:
                self.state = "unknown"
                return {"status": "unknown", "reason": "page_state_unavailable; do_not_repeat_actions"}
            if self._requires_user(raw):
                return self._wait_for_user(raw)
            if display_url(str(raw.get("url", ""))) != self._page_url:
                return {"status": "stale_snapshot", "reason": "page_url_changed"}
            return {}
        if isinstance(element_id, bool) or not isinstance(element_id, int):
            return {"status": "blocked", "reason": "element_id_must_be_an_integer"}
        old = self._elements.get(element_id)
        if old is None:
            return {"status": "blocked", "reason": "element_id_not_in_latest_snapshot"}
        try:
            raw = self.chrome.inspect_page(self.target_id)
        except IsolatedChromeError:
            self.state = "unknown"
            return {"status": "unknown", "reason": "page_state_unavailable; do_not_repeat_actions"}
        if self._requires_user(raw):
            return self._wait_for_user(raw)
        if display_url(str(raw.get("url", ""))) != self._page_url:
            return {"status": "stale_snapshot", "reason": "page_url_changed"}
        current_raw = self._element_by_id(raw, element_id)
        current = self._safe_element(current_raw, self._valid_region_ids(raw.get("regions")))
        if current is None or self._element_observation_signature(current) != self._element_observation_signature(old):
            return {"status": "stale_snapshot", "reason": "element_changed"}
        return current_raw

    @classmethod
    def _valid_region_ids(cls, raw_regions: object) -> set[str]:
        if not isinstance(raw_regions, list):
            return set()
        valid: set[str] = set()
        for item in raw_regions[:SEMANTIC_REGION_LIMIT]:
            if not isinstance(item, dict):
                continue
            region_id = item.get("id")
            if (isinstance(region_id, str) and re.fullmatch(r"region-[1-9]\d{0,8}", region_id)
                    and cls._safe_rect(item.get("rect")) is not None):
                valid.add(region_id)
        return valid

    @classmethod
    def _safe_element(
        cls, item: object, region_ids: set[str],
    ) -> dict[str, object] | None:
        if not isinstance(item, dict) or isinstance(item.get("id"), bool) or not isinstance(item.get("id"), int):
            return None
        safe: dict[str, object] = {
            "id": item["id"],
            "tag": str(item.get("tag", ""))[:24],
            "role": str(item.get("role", ""))[:32],
            "text": cls._redact(str(item.get("text", "")))[:100],
            "type": str(item.get("type", ""))[:32].lower(),
            "autocomplete": str(item.get("autocomplete", ""))[:48].lower(),
            "href": safe_link_destination(item.get("href")),
            "unsafe_link": bool(item.get("unsafeLink")),
            "classes": cls._redact(str(item.get("classes", "")))[:120],
            "rect": cls._safe_rect(item.get("rect")),
            "disabled": bool(item.get("disabled")),
            "checked": bool(item.get("checked")),
            "selected": bool(item.get("selected")),
            "editable": bool(item.get("editable")),
            "cursor": safe_cursor_value(item.get("cursor")),
            "draggable": bool(item.get("draggable")),
            "pointer_events": bool(item.get("pointerEvents")),
        }
        for key, source in (
            ("aria_checked", "ariaChecked"), ("aria_current", "ariaCurrent"),
            ("aria_expanded", "ariaExpanded"), ("aria_pressed", "ariaPressed"),
            ("aria_selected", "ariaSelected"), ("aria_disabled", "ariaDisabled"),
            ("aria_has_popup", "ariaHasPopup"), ("aria_grabbed", "ariaGrabbed"),
            ("aria_dropeffect", "ariaDropeffect"),
        ):
            safe[key] = safe_aria_value(item.get(source), key)
        safe["aria_controls"] = safe_aria_controls(
            item.get("ariaControls"), allowed_kinds=frozenset({"element_id", "region_id"}),
        )
        region_id = item.get("region_id")
        if isinstance(region_id, str) and region_id in region_ids:
            safe["region_id"] = region_id
            safe["region_relation"] = "semantic_container"
        return safe

    def _snapshot(self, raw: dict[str, object]) -> dict[str, object]:
        self.snapshot_id += 1
        self._page_url = display_url(str(raw.get("url", "")))
        elements = raw.get("elements", [])
        raw_regions = raw.get("regions", [])
        safe_regions: list[dict[str, object]] = []
        region_ids: set[str] = set()
        valid_region_ids = self._valid_region_ids(raw_regions)
        if isinstance(raw_regions, list):
            for item in raw_regions[:SEMANTIC_REGION_LIMIT]:
                if not isinstance(item, dict):
                    continue
                region_id = item.get("id")
                if (not isinstance(region_id, str) or region_id not in valid_region_ids
                        or region_id in region_ids):
                    continue
                rect = self._safe_rect(item.get("rect"))
                if rect is None:
                    continue
                region_ids.add(region_id)
                safe_regions.append({
                    "id": region_id,
                    "parent_id": item.get("parent_id") if isinstance(item.get("parent_id"), str) else None,
                    "tag": str(item.get("tag", ""))[:24].lower(),
                    "role": str(item.get("role", ""))[:32].lower(),
                    "label": self._redact(str(item.get("label", "")))[:100],
                    "rect": rect,
                })
        for region in safe_regions:
            parent_id = region.get("parent_id")
            if parent_id not in region_ids or parent_id == region["id"]:
                region["parent_id"] = None
        safe_elements: list[dict[str, object]] = []
        self._elements = {}
        if isinstance(elements, list):
            for item in elements[:180]:
                safe = self._safe_element(item, region_ids)
                if safe is None:
                    continue
                self._elements[int(item["id"])] = safe
                safe_elements.append(safe)
        for region in safe_regions:
            region_id = region["id"]
            region["control_ids"] = [
                item["id"] for item in safe_elements if item.get("region_id") == region_id
            ]
            region["child_region_ids"] = [
                child["id"] for child in safe_regions if child.get("parent_id") == region_id
            ]
        snapshot = {
            "status": "ok",
            "snapshot_id": self.snapshot_id,
            "page_revision": self.page_revision,
            "page": {"title": self._redact(str(raw.get("title", "")))[:180], "url": self._page_url},
            "text": self._redact(str(raw.get("text", "")))[:1_600],
            "elements": safe_elements,
            "scroll_state": self._safe_scroll_state(raw.get("scrollState")),
            "media_revision": str(raw.get("mediaRevision", ""))[:32],
            "ai_cursor": raw.get("aiCursor", {
                "id": "brain-lab-cursor", "owner": "Brain", "visible": False,
                "x": None, "y": None,
            }),
        }
        observation = normalize_observation(raw)
        truncation = dict(observation["truncation"])
        regions_truncated = raw.get("regionsTruncated") is True
        truncation["regions"] = regions_truncated
        visible_regions = raw.get("visibleRegions")
        truncation["visible_regions"] = (
            max(0, min(100_000, visible_regions))
            if isinstance(visible_regions, int) and not isinstance(visible_regions, bool)
            else len(safe_regions)
        )
        observation_status = dict(observation["observation"])
        if regions_truncated:
            observation_status["status"] = "partial"
            if not observation_status.get("reason"):
                observation_status["reason"] = "semantic_regions_truncated"
        surfaces = observation["surfaces"]
        for surface in surfaces:
            if not isinstance(surface, dict):
                continue
            region_id = self._region_containing_rect(surface.get("rect"), safe_regions)
            if region_id is not None:
                surface["region_id"] = region_id
                surface["region_relation"] = "geometry_containment"
        snapshot.update({
            "surfaces": surfaces,
            "media": observation["media"],
            "links": observation["links"],
            "state": observation["state"],
            "selected": observation["selected"],
            "regions": safe_regions,
            "truncation": truncation,
            "observation": observation_status,
            "state_revision": observation["state_revision"],
        })
        self._surfaces = {
            str(item["id"]): item for item in surfaces if isinstance(item, dict)
        }
        signature = self._observation_signature(snapshot)
        if self._last_observation_signature is None or signature != self._last_observation_signature:
            self.page_revision += 1
        snapshot["page_revision"] = self.page_revision
        self._last_observation_signature = signature
        return snapshot

    @staticmethod
    def _safe_scroll_state(value: object) -> dict[str, int | None]:
        if not isinstance(value, dict):
            return {}
        result: dict[str, int | None] = {}
        for key in (
            "window_y", "window_height", "document_height",
            "container_top", "container_height", "container_total",
        ):
            item = value.get(key)
            result[key] = item if isinstance(item, int) and not isinstance(item, bool) else None
        return result

    @staticmethod
    def _observation_signature(snapshot: dict[str, object]) -> tuple[object, ...]:
        page_value = snapshot.get("page")
        page_value = page_value if isinstance(page_value, dict) else {}
        elements_value = snapshot.get("elements")
        element_signatures: tuple[tuple[object, ...], ...] = tuple(
            (
                item.get("tag"), item.get("role"), item.get("text"), item.get("href"),
                item.get("disabled"), item.get("checked"), item.get("selected"), item.get("editable"),
                item.get("classes"), item.get("region_id"), item.get("cursor"), item.get("draggable"),
                item.get("pointer_events"), item.get("aria_checked"), item.get("aria_current"),
                item.get("aria_expanded"), item.get("aria_pressed"), item.get("aria_selected"),
                item.get("aria_disabled"), item.get("aria_has_popup"), item.get("aria_grabbed"),
                item.get("aria_dropeffect"),
                tuple(tuple(sorted(ref.items())) for ref in (item.get("aria_controls") or []) if isinstance(ref, dict)),
            )
            for item in elements_value if isinstance(item, dict)
        ) if isinstance(elements_value, list) else ()
        regions_value = snapshot.get("regions")
        region_signatures: tuple[tuple[object, ...], ...] = tuple(
            (item.get("id"), item.get("parent_id"), item.get("tag"), item.get("role"), item.get("label"),
             tuple(item.get("control_ids", [])), tuple(item.get("child_region_ids", [])))
            for item in regions_value if isinstance(item, dict)
        ) if isinstance(regions_value, list) else ()
        surfaces_value = snapshot.get("surfaces")
        surface_region_signatures: tuple[tuple[object, ...], ...] = tuple(
            (item.get("id"), item.get("region_id"), item.get("region_relation"))
            for item in surfaces_value if isinstance(item, dict)
        ) if isinstance(surfaces_value, list) else ()
        truncation = snapshot.get("truncation")
        region_coverage = (
            truncation.get("regions"), truncation.get("visible_regions"),
        ) if isinstance(truncation, dict) else ()
        scroll_state = snapshot.get("scroll_state")
        scroll_signature = tuple(sorted(scroll_state.items())) if isinstance(scroll_state, dict) else ()
        return (
            page_value.get("url"), page_value.get("title"), snapshot.get("text"),
            element_signatures, region_signatures, surface_region_signatures, region_coverage, scroll_signature,
            snapshot.get("media_revision"),
            snapshot.get("state_revision"),
        )

    def _wait_for_user(self, raw: dict[str, object]) -> dict[str, object]:
        self.state = "waiting_for_user"
        self.pending_approval = None
        focused = self._focus_for_user()
        reason = (
            "human_verification_requires_manual_action"
            if self._captcha_required(raw) else "authentication_or_sensitive_field_detected"
        )
        return {
            "status": "waiting_for_user",
            "reason": reason,
            "browser_focus": "shown" if focused else "focus_failed",
            "page": {"title": self._redact(str(raw.get("title", "")))[:120], "url": display_url(str(raw.get("url", "")))},
        }

    def _wait_for_user_from_element(
        self, element: dict[str, object], *, reason: str = "secret_or_verification_field_requires_human",
    ) -> dict[str, object]:
        self.state = "waiting_for_user"
        focused = self._focus_for_user()
        label = str(element.get("text", ""))[:80]
        if reason == "secret_or_verification_field_requires_human" and _HUMAN_CHALLENGE_CONTROL.search(label):
            reason = "human_verification_requires_manual_action"
        return {
            "status": "waiting_for_user",
            "reason": reason,
            "browser_focus": "shown" if focused else "focus_failed",
            "field": label,
        }

    def _focus_for_user(self) -> bool:
        if self.target_id is None:
            return False
        try:
            self.chrome.focus(self.target_id)
        except IsolatedChromeError:
            return False
        self._visibility = "foreground"
        return True

    def _focus_for_action(self) -> bool:
        if self.target_id is None or self._cancel_event.is_set():
            return False
        if self._visibility == "foreground":
            return True
        try:
            self.chrome.focus(self.target_id)
        except IsolatedChromeError:
            return False
        return True

    def _restore_background(self) -> bool:
        if self.target_id is None or self._visibility != "background":
            return True
        background = getattr(self.chrome, "background", None)
        if not callable(background):
            return True
        try:
            background(self.target_id)
        except IsolatedChromeError:
            return False
        return True

    def _request_approval(
        self, snapshot_id: int, element_id: int, element: dict[str, object], label: str,
    ) -> dict[str, object]:
        assert self.target_id is not None
        approval_id = secrets.token_hex(4)
        summary = label or str(element.get("tag", "button"))
        self.pending_approval = PendingBrowserApproval(
            approval_id=approval_id,
            target_id=self.target_id,
            snapshot_id=snapshot_id,
            element_id=element_id,
            page_url=self._page_url,
            element_signature=self._signature(element),
            summary=summary[:120],
        )
        self.state = "waiting_for_approval"
        focused = self._focus_for_user()
        if focused:
            self._visibility = "foreground"
        return {
            "status": "waiting_for_approval",
            "approval_id": approval_id,
            "action": summary[:120],
            "page": self._page_url,
            "browser_focus": "shown" if focused else "focus_failed",
        }

    @staticmethod
    def _requires_user(raw: dict[str, object]) -> bool:
        return (
            bool(raw.get("authRequired")) or bool(raw.get("sensitiveField"))
            or BrowserTaskSession._captcha_required(raw)
        )

    @staticmethod
    def _captcha_required(raw: dict[str, object]) -> bool:
        return bool(raw.get("captchaRequired")) or _HUMAN_CHALLENGE_TEXT.search(
            str(raw.get("title", "")) + " " + str(raw.get("text", "")),
        ) is not None

    @staticmethod
    def _element_by_id(raw: dict[str, object], element_id: int) -> dict[str, object]:
        elements = raw.get("elements", [])
        if isinstance(elements, list):
            for item in elements:
                if isinstance(item, dict) and item.get("id") == element_id:
                    return item
        return {}

    @staticmethod
    def _signature(element: dict[str, object]) -> tuple[str, str, str]:
        return (
            str(element.get("tag", "")),
            str(element.get("text", "")),
            display_url(str(element.get("href", ""))) if element.get("href") else "",
        )

    @classmethod
    def _element_observation_signature(cls, element: dict[str, object]) -> tuple[object, ...]:
        rect = element.get("rect")
        rect_signature = tuple(sorted(rect.items())) if isinstance(rect, dict) else ()
        return (cls._signature(element), str(element.get("classes", "")), rect_signature,
                bool(element.get("disabled")), bool(element.get("checked")),
                bool(element.get("selected")), bool(element.get("editable")),
                bool(element.get("unsafe_link", element.get("unsafeLink"))),
                element.get("region_id"), element.get("cursor"),
                bool(element.get("draggable")), bool(element.get("pointer_events")),
                element.get("aria_checked"), element.get("aria_current"), element.get("aria_expanded"),
                element.get("aria_pressed"), element.get("aria_selected"), element.get("aria_disabled"),
                element.get("aria_has_popup"), element.get("aria_grabbed"), element.get("aria_dropeffect"),
                tuple(tuple(sorted(ref.items())) for ref in (element.get("aria_controls") or []) if isinstance(ref, dict)))

    @staticmethod
    def _safe_rect(value: object) -> dict[str, int] | None:
        if not isinstance(value, dict):
            return None
        safe: dict[str, int] = {}
        for key in ("x", "y", "width", "height"):
            item = value.get(key)
            if isinstance(item, bool) or not isinstance(item, int):
                return None
            safe[key] = max(-100_000, min(100_000, item))
        return safe

    @staticmethod
    def _region_containing_rect(
        rect: object, regions: list[dict[str, object]],
    ) -> str | None:
        if not isinstance(rect, dict):
            return None
        x, y = rect.get("x"), rect.get("y")
        width, height = rect.get("width"), rect.get("height")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (x, y, width, height)):
            return None
        center_x, center_y = x + width / 2, y + height / 2
        matches: list[tuple[int, str]] = []
        for region in regions:
            region_rect = region.get("rect")
            if not isinstance(region_rect, dict):
                continue
            rx, ry = region_rect.get("x"), region_rect.get("y")
            rw, rh = region_rect.get("width"), region_rect.get("height")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (rx, ry, rw, rh)):
                continue
            if rx <= center_x <= rx + rw and ry <= center_y <= ry + rh:
                matches.append((rw * rh, str(region["id"])))
        if not matches:
            return None
        smallest_area = min(area for area, _ in matches)
        closest = {region_id for area, region_id in matches if area == smallest_area}
        return next(iter(closest)) if len(closest) == 1 else None

    @staticmethod
    def _is_secret_element(element: dict[str, object]) -> bool:
        return (
            str(element.get("type", "")).lower() == "password"
            or _SECRET_FIELD.search(str(element.get("text", ""))) is not None
            or _SECRET_FIELD.search(str(element.get("autocomplete", ""))) is not None
        )

    @staticmethod
    def _redact(text: str) -> str:
        value = _EMAIL.sub("[email]", text)
        return _LONG_NUMBER.sub("[number]", value)
