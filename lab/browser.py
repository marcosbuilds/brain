"""A separate Chrome profile for local Brain experiments."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from websockets.asyncio.client import connect

from lab.browser_observation import ACTION_CURSOR_VALUES, CSS_CURSOR_VALUES, OBSERVATION_EXPRESSION


class IsolatedChromeError(RuntimeError):
    def __init__(self, message: str, *, diagnostic_code: str | None = None) -> None:
        super().__init__(message)
        self.diagnostic_code = diagnostic_code


INTERACTIVE_ELEMENT_SELECTOR = (
    'a,button,input:not([type=hidden]),textarea,select,[role=button],[role=link],'
    '[role=gridcell],[role=option],[role=textbox],[role=searchbox],[role=combobox],'
    '[role=checkbox],[role=radio],[role=tab],[tabindex]:not([tabindex="-1"]),[contenteditable=true]'
)
INTERACTIVE_ELEMENT_LIMIT = 180
SEMANTIC_REGION_SELECTOR = (
    "main,nav,aside,header,footer,section,article,form,fieldset,dialog,menu,"
    "[role=main],[role=navigation],[role=complementary],[role=banner],[role=contentinfo],"
    "[role=region],[role=toolbar],[role=menu],[role=menubar],[role=group],[role=dialog],"
    "[role=alertdialog],[role=listbox],[role=grid],[role=tree],[role=treegrid],[role=tablist],"
    "[role=radiogroup],[role=list]"
)
SEMANTIC_REGION_LIMIT = 120


def validate_public_http_url(value: str) -> str:
    if not isinstance(value, str) or len(value) > 4_000:
        raise IsolatedChromeError("URL must be a short HTTP(S) address")
    parsed = urlparse(value.strip())
    host = (parsed.hostname or "").rstrip(".").lower()
    if parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password:
        raise IsolatedChromeError("only absolute HTTP(S) URLs without embedded credentials are allowed")
    if host == "chess.com" or host.endswith(".chess.com"):
        raise IsolatedChromeError("automated_access_prohibited_by_site_terms")
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal")):
        raise IsolatedChromeError("local and internal destinations are blocked in the lab")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise IsolatedChromeError("private and reserved IP destinations are blocked in the lab")
    return value.strip()


def display_url(value: str) -> str:
    parsed = urlparse(value)
    return parsed._replace(query="", fragment="").geturl()


class IsolatedChrome:
    def __init__(self, workspace_root: str | Path, timeout_seconds: float = 25.0) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.profile_dir = self.workspace_root / "local" / "runtime" / "brain-lab" / "chrome-profile"
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._ai_cursor_positions: dict[str, tuple[int, int]] = {}
        self.executable: Path | None = None

    @staticmethod
    def _find_chrome() -> Path:
        candidates = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", ""))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        found = shutil.which("chrome.exe") or shutil.which("chrome")
        if found:
            return Path(found)
        raise IsolatedChromeError("Google Chrome is not installed in a known location")

    def start(self, background: bool = True, *, mute_audio: bool = False) -> dict[str, object]:
        if not isinstance(mute_audio, bool):
            raise IsolatedChromeError("mute_audio must be a boolean")
        if self.executable is None:
            self.executable = self._find_chrome()
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        port_file = self.profile_dir / "DevToolsActivePort"
        if port_file.is_file():
            self._read_port_file(port_file)
            if self._version() is not None:
                if background:
                    self.background()
                return self.status()

        args = [
            str(self.executable),
            f"--user-data-dir={self.profile_dir}",
            "--remote-debugging-port=0",
            "--remote-debugging-address=127.0.0.1",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-sync",
            *( ["--mute-audio"] if mute_audio else [] ),
            *( ["--start-minimized"] if background else [] ),
            "--new-window",
        ]
        creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        self._process = subprocess.Popen(
            args,
            cwd=str(self.executable.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        deadline = time.monotonic() + self.timeout_seconds
        last_error = "Chrome did not publish its local debugging endpoint"
        while time.monotonic() < deadline:
            try:
                if port_file.is_file():
                    self._read_port_file(port_file)
                    version = self._version()
                    if version is not None:
                        if background:
                            self.background()
                        return self.status()
            except (OSError, ValueError, IsolatedChromeError, URLError) as exc:
                last_error = str(exc)
            if self._process.poll() is not None:
                raise IsolatedChromeError(
                    f"isolated Chrome exited during startup (code {self._process.returncode})"
                )
            time.sleep(0.25)
        raise IsolatedChromeError(last_error)

    def _read_port_file(self, path: Path) -> None:
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
        port = int(first_line)
        if not 1 <= port <= 65535:
            raise IsolatedChromeError("Chrome published an invalid DevTools port")
        self._port = port

    def _version(self) -> dict[str, object] | None:
        if self._port is None:
            return None
        try:
            with urlopen(f"http://127.0.0.1:{self._port}/json/version", timeout=1.0) as response:
                payload = json.loads(response.read(64_000).decode("utf-8"))
        except (OSError, ValueError, URLError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or not str(payload.get("Browser", "")).startswith("Chrome/"):
            return None
        return payload

    def status(self) -> dict[str, object]:
        version = self._version()
        return {
            "connected": version is not None,
            "browser": version.get("Browser") if version else None,
            "port": self._port,
            "profile": str(self.profile_dir),
            "executable": str(self.executable) if self.executable is not None else None,
            "debug_address": "127.0.0.1",
        }

    def _targets(self) -> list[dict[str, object]]:
        if self._version() is None:
            self.start()
        assert self._port is not None
        with urlopen(f"http://127.0.0.1:{self._port}/json/list", timeout=3.0) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
        if not isinstance(payload, list):
            raise IsolatedChromeError("Chrome returned an invalid target list")
        return [item for item in payload if isinstance(item, dict) and item.get("type") == "page"]

    async def _cdp_request_async(
        self, websocket_url: str, method: str, params: dict[str, object] | None,
    ) -> dict[str, object]:
        async with connect(
            websocket_url, origin=None, open_timeout=4.0, close_timeout=1.0,
            max_size=4_000_000, ping_interval=None,
        ) as websocket:
            await websocket.send(json.dumps({"id": 1, "method": method, "params": params or {}}))
            while True:
                response = json.loads(await asyncio.wait_for(websocket.recv(), timeout=8.0))
                if isinstance(response, dict) and response.get("id") == 1:
                    if "error" in response:
                        raise IsolatedChromeError(f"Chrome DevTools rejected {method}")
                    result = response.get("result", {})
                    if not isinstance(result, dict):
                        raise IsolatedChromeError(f"Chrome DevTools returned an invalid {method} result")
                    return result

    def _cdp_request(
        self, websocket_url: str, method: str, params: dict[str, object] | None = None,
    ) -> dict[str, object]:
        try:
            return asyncio.run(self._cdp_request_async(websocket_url, method, params))
        except IsolatedChromeError:
            raise
        except Exception as exc:
            raise IsolatedChromeError(f"Chrome DevTools {method} failed: {type(exc).__name__}") from None

    def _browser_websocket_url(self) -> str:
        version = self._version()
        value = version.get("webSocketDebuggerUrl") if version else None
        if not isinstance(value, str) or not value.startswith("ws://127.0.0.1:"):
            raise IsolatedChromeError("Chrome DevTools browser endpoint is unavailable")
        return value

    def _page_target(self, target_id: str) -> dict[str, object]:
        target = next((item for item in self._targets() if item.get("id") == target_id), None)
        if target is None or not isinstance(target.get("webSocketDebuggerUrl"), str):
            raise IsolatedChromeError("browser target is unavailable")
        return target

    def open_url(self, url: str, *, foreground: bool = False) -> str:
        address = validate_public_http_url(url)
        self.start(background=True)
        result = self._cdp_request(
            self._browser_websocket_url(), "Target.createTarget", {
                "url": address, "background": not foreground,
            },
        )
        target_id = result.get("targetId")
        if not isinstance(target_id, str) or not target_id:
            raise IsolatedChromeError("Chrome did not create a page target")
        try:
            if foreground:
                self.focus(target_id)
            else:
                self.background(target_id)
        except IsolatedChromeError:
            try:
                self.close_target(target_id)
            except IsolatedChromeError:
                pass
            raise
        return target_id

    def open_default_tab(self, *, foreground: bool = True) -> None:
        """Show Chrome's normal New Tab page without creating a task-owned tab."""
        self.start(background=not foreground)
        targets = self._targets()
        target_id = next((
            str(item["id"]) for item in targets
            if isinstance(item.get("id"), str)
            and str(item.get("url", "")).startswith("chrome://newtab")
        ), None)
        if target_id is None:
            result = self._cdp_request(
                self._browser_websocket_url(), "Target.createTarget", {
                    "url": "chrome://newtab/", "background": not foreground,
                },
            )
            created = result.get("targetId")
            if not isinstance(created, str) or not created:
                raise IsolatedChromeError("Chrome did not create its default new tab")
            target_id = created
        if foreground:
            self.focus(target_id)
        else:
            self.background(target_id)

    def inspect_page(self, target_id: str) -> dict[str, object]:
        target = self._page_target(target_id)
        validate_public_http_url(str(target.get("url", "")))
        websocket_url = str(target["webSocketDebuggerUrl"])
        cursor = self._ai_cursor_positions.get(target_id)
        if cursor is not None:
            if not self._render_ai_cursor(websocket_url, *cursor):
                self._ai_cursor_positions.pop(target_id, None)
        expression = (
            r"""(() => {
          const short = (value, limit) => (value || '').replace(/\s+/g, ' ').trim().slice(0, limit);
          """
            + self._interactive_elements_js()
            + r"""
          const nodes = collectInteractiveElements();
          """
            + "const allRegionNodes = collectSemanticRegions(" + json.dumps(SEMANTIC_REGION_SELECTOR, ensure_ascii=True) + ");\n"
            + f"const regionNodes = allRegionNodes.slice(0,{SEMANTIC_REGION_LIMIT});\n"
            + r"""
          const regionCacheKey = Symbol.for('brain.browser.semantic_region_ids.v1');
          let regionCache = globalThis[regionCacheKey];
          if (!regionCache || !(regionCache.ids instanceof WeakMap) || !Number.isInteger(regionCache.next)) {
            regionCache = {ids: new WeakMap(), next: 0};
            try { Object.defineProperty(globalThis, regionCacheKey, {value: regionCache, configurable: true}); } catch (_) {}
          }
          const stableRegionId = el => {
            let id = regionCache.ids.get(el);
            if (!id) { id = 'region-' + (++regionCache.next); regionCache.ids.set(el, id); }
            return id;
          };
          const regionIdByNode = new Map(regionNodes.map(el => [el, stableRegionId(el)]));
          const composedParent = node => node && (node.parentElement || node.getRootNode?.().host || null);
          const nearestRegionId = node => {
            for (let current = node; current; current = composedParent(current)) {
              const id = regionIdByNode.get(current);
              if (id) return id;
            }
            return null;
          };
          const uniqueDomIdMap = (items, getTarget) => {
            const result = new Map();
            items.forEach((el, index) => {
              const domId = String(el.getAttribute('id') || '').trim();
              if (!domId || domId.length > 128) return;
              if (result.has(domId)) result.set(domId, null);
              else result.set(domId, getTarget(el, index));
            });
            return result;
          };
          const controlIdsByDomId = uniqueDomIdMap(nodes, (_el, id) => id);
          const regionIdsByDomId = uniqueDomIdMap(regionNodes, el => regionIdByNode.get(el));
          const safeAriaControls = el => {
            const raw = el.getAttribute('aria-controls');
            if (raw === null) return null;
            const refs = [];
            for (const token of raw.trim().split(/\s+/).filter(Boolean).slice(0, 8)) {
              const controlId = controlIdsByDomId.get(token), regionId = regionIdsByDomId.get(token);
              if (Number.isInteger(controlId)) refs.push({element_id: controlId});
              if (typeof regionId === 'string') refs.push({region_id: regionId});
            }
            return refs;
          };
          const ariaValue = (el, name, allowed) => {
            const raw = el.getAttribute(name);
            if (raw === null) return null;
            const value = raw.trim().toLowerCase();
            return allowed.includes(value) ? value : null;
          };
          const elements = nodes.map((el, id) => {
            const rawHref = el.href || '';
            let href = '';
            try { if (rawHref) { const u = new URL(rawHref, location.href); href = u.origin + u.pathname; } } catch (_) {}
            return {
              id,
              region_id: nearestRegionId(el),
              tag: el.tagName.toLowerCase(),
              role: short(el.getAttribute('role') || '', 32),
              text: short(el.getAttribute('aria-label') || el.innerText || el.textContent || el.getAttribute('placeholder') || el.title || '', 100),
              type: short(el.getAttribute('type') || '', 32).toLowerCase(),
              autocomplete: short(el.getAttribute('autocomplete') || '', 48).toLowerCase(),
              href,
              unsafeLink: Boolean(el.tagName === 'A' && !href),
              classes: short(typeof el.className === 'string' ? el.className : el.className?.baseVal || '', 120),
              rect: {x: Math.round(el.getBoundingClientRect().x), y: Math.round(el.getBoundingClientRect().y),
                     width: Math.round(el.getBoundingClientRect().width), height: Math.round(el.getBoundingClientRect().height)},
              disabled: Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true'),
              checked: Boolean(el.checked || el.getAttribute('aria-checked') === 'true'),
              selected: Boolean(el.selected || el.getAttribute('aria-selected') === 'true'
                || el.getAttribute('aria-pressed') === 'true'),
              editable: Boolean(el.isContentEditable || ['INPUT','TEXTAREA','SELECT'].includes(el.tagName)),
              cursor: safeCursor(el),
              draggable: Boolean(el.draggable || el.getAttribute('draggable') === 'true'),
              pointerEvents: getComputedStyle(el).pointerEvents !== 'none',
              ariaChecked: ariaValue(el, 'aria-checked', ['false','true','mixed']),
              ariaCurrent: ariaValue(el, 'aria-current', ['false','page','step','location','date','time','true']),
              ariaExpanded: ariaValue(el, 'aria-expanded', ['false','true']),
              ariaPressed: ariaValue(el, 'aria-pressed', ['false','true','mixed']),
              ariaSelected: ariaValue(el, 'aria-selected', ['false','true']),
              ariaDisabled: ariaValue(el, 'aria-disabled', ['false','true']),
              ariaHasPopup: ariaValue(el, 'aria-haspopup', ['false','true','menu','listbox','tree','grid','dialog']),
              ariaGrabbed: ariaValue(el, 'aria-grabbed', ['false','true']),
              ariaDropeffect: ariaValue(el, 'aria-dropeffect', ['none','copy','move','link','execute','popup']),
              ariaControls: safeAriaControls(el)
            };
          });
          const regions = regionNodes.map(el => {
            const rect = el.getBoundingClientRect();
            const id = regionIdByNode.get(el);
            let parent_id = null;
            for (let current = composedParent(el); current; current = composedParent(current)) {
              const parentId = regionIdByNode.get(current);
              if (parentId) { parent_id = parentId; break; }
            }
            const legend = el.tagName === 'FIELDSET' ? el.querySelector(':scope > legend') : null;
            return {
              id, parent_id,
              tag: el.tagName.toLowerCase(),
              role: short(el.getAttribute('role') || '', 32),
              label: short(el.getAttribute('aria-label') || el.title || (legend && (legend.innerText || legend.textContent)) || '', 100),
              rect: {x: Math.round(rect.x), y: Math.round(rect.y), width: Math.round(rect.width), height: Math.round(rect.height)},
              control_ids: elements.filter(item => item.region_id === id).map(item => item.id)
            };
          });
          const regionChildren = new Map(regions.map(region => [region.id, []]));
          for (const region of regions) if (region.parent_id && regionChildren.has(region.parent_id)) regionChildren.get(region.parent_id).push(region.id);
          for (const region of regions) region.child_region_ids = regionChildren.get(region.id) || [];
          const root = document.scrollingElement || document.documentElement;
          const hit = document.elementFromPoint(Math.round(innerWidth / 2), Math.round(innerHeight / 2));
          let scrollHost = hit;
          while (scrollHost && scrollHost !== document.body && scrollHost !== document.documentElement) {
            const style = getComputedStyle(scrollHost);
            if (scrollHost.scrollHeight > scrollHost.clientHeight + 2 && /auto|scroll|overlay/.test(style.overflowY)) break;
            scrollHost = scrollHost.parentElement;
          }
          if (!scrollHost || scrollHost === document.body || scrollHost === document.documentElement) scrollHost = null;
          const media = [...document.querySelectorAll('video')].find(video => visible(video) && !video.paused && video.readyState >= 2)
            || [...document.querySelectorAll('video')].find(visible);
          const mediaKey = media ? [media.currentSrc || '', media.poster || '', media.duration || 0].join('|') : '';
          let mediaRevision = 0;
          for (let index = 0; index < mediaKey.length; index++) mediaRevision = Math.imul(mediaRevision ^ mediaKey.charCodeAt(index), 16777619) >>> 0;
          const passwords = nodes.some(el => el.matches('input[type=password]') || /one-time-code|current-password|new-password/i.test(el.autocomplete || ''));
          const path = /^https?:/i.test(location.href) ? location.origin + location.pathname : location.href;
          const fullText = document.body ? (document.body.innerText || '').slice(0, 12000) : '';
          const bodyText = short(fullText, 1600);
          const continuationPrompt = /(?:sign|log)\s+in\s+to\s+continue|login required|autentica(?:r|ção)\s+para\s+continuar/i.test(bodyText);
          const humanChallenge = /(?:i am not a robot|i'm not a robot|verify (?:that )?you are human|confirm you are human|complete (?:the )?security check|human verification|não sou um robô|nao sou um robo|verificação humana|verificacao humana|verificação de segurança|verificacao de seguranca)/i.test(fullText + ' ' + document.title);
          const challengeElement = Boolean(document.querySelector(
            'iframe[src*="recaptcha"],iframe[src*="hcaptcha"],iframe[src*="challenges.cloudflare.com"],iframe[title*="captcha" i],.g-recaptcha,.h-captcha,.cf-turnstile,[data-sitekey],#challenge-running,#captcha'
          ));
          return {
            title: short(document.title, 180),
            url: path,
            text: bodyText,
            authRequired: passwords || /\/(?:login|signin|sign-in|oauth|authorize)(?:\/|$)/i.test(location.pathname) || continuationPrompt,
            sensitiveField: passwords,
            captchaRequired: humanChallenge || challengeElement,
            scrollState: {
              window_y: Math.round(window.scrollY || root.scrollTop || 0),
              window_height: Math.round(innerHeight || 0),
              document_height: Math.round(root.scrollHeight || 0),
              container_top: scrollHost ? Math.round(scrollHost.scrollTop || 0) : null,
              container_height: scrollHost ? Math.round(scrollHost.clientHeight || 0) : null,
              container_total: scrollHost ? Math.round(scrollHost.scrollHeight || 0) : null
            },
            mediaRevision: mediaKey ? String(mediaRevision) : '',
            elements,
            regions,
            regionsTruncated: allRegionNodes.length > """ + str(SEMANTIC_REGION_LIMIT) + r""",
            visibleRegions: allRegionNodes.length
          };
        })()"""
        )
        result = self._cdp_request(
            websocket_url, "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": False},
        )
        remote = result.get("result")
        value = remote.get("value") if isinstance(remote, dict) else None
        if not isinstance(value, dict):
            raise IsolatedChromeError("Chrome page inspection returned an invalid result")
        observed = self._cdp_request(
            websocket_url, "Runtime.evaluate",
            {"expression": OBSERVATION_EXPRESSION, "returnByValue": True, "awaitPromise": False},
        )
        observed_remote = observed.get("result")
        observed_value = observed_remote.get("value") if isinstance(observed_remote, dict) else None
        if isinstance(observed_value, dict):
            action_elements = value.get("elements")
            visual_items = [
                item for item in observed_value.get("surfaces", [])
                if isinstance(item, dict) and item.get("tag") in {"canvas", "svg"}
            ] if isinstance(observed_value.get("surfaces"), list) else []
            if visual_items:
                # A second local sample drops continuously animated pixels instead
                # of treating every frame as task progress.
                time.sleep(0.08)
                stable_result = self._cdp_request(
                    websocket_url, "Runtime.evaluate",
                    {"expression": OBSERVATION_EXPRESSION, "returnByValue": True, "awaitPromise": False},
                )
                stable_remote = stable_result.get("result")
                stable_value = stable_remote.get("value") if isinstance(stable_remote, dict) else None
                if isinstance(stable_value, dict):
                    first_visual = {
                        str(item.get("id")): str(item.get("visualRevision", ""))
                        for item in visual_items
                    }
                    stable_surfaces = stable_value.get("surfaces")
                    if isinstance(stable_surfaces, list):
                        for item in stable_surfaces:
                            if isinstance(item, dict) and item.get("tag") in {"canvas", "svg"}:
                                if first_visual.get(str(item.get("id"))) != str(item.get("visualRevision", "")):
                                    item["visualRevision"] = "unavailable"
                    observed_value = stable_value
            legacy_auth = bool(value.get("authRequired"))
            legacy_sensitive = bool(value.get("sensitiveField"))
            legacy_captcha = bool(value.get("captchaRequired"))
            legacy_scroll = value.get("scrollState")
            value.update(observed_value)
            if isinstance(action_elements, list):
                value["elements"] = action_elements
            value["authRequired"] = bool(value.get("authRequired")) or legacy_auth
            value["sensitiveField"] = bool(value.get("sensitiveField")) or legacy_sensitive
            value["captchaRequired"] = bool(value.get("captchaRequired")) or legacy_captcha
            if isinstance(legacy_scroll, dict):
                value["scrollState"] = legacy_scroll
        value["aiCursor"] = self.ai_cursor_state(target_id)
        return value

    def point_surface(
        self, target_id: str, surface: dict[str, object], x: float, y: float,
        end_x: float | None = None, end_y: float | None = None,
    ) -> None:
        """Click or drag within a freshly revalidated observed surface."""
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
                   for value in (x, y)):
            raise IsolatedChromeError("spatial point must be normalized to [0,1]")
        if (end_x is None) != (end_y is None):
            raise IsolatedChromeError("drag endpoints must be supplied together")
        if end_x is not None and not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
            for value in (end_x, end_y)
        ):
            raise IsolatedChromeError("spatial drag endpoint must be normalized to [0,1]")
        if surface.get("sensitive") or surface.get("disabled") or not surface.get("pointer", True):
            raise IsolatedChromeError("surface is sensitive, disabled, or not pointer interactive")
        node_index = surface.get("node_index")
        if isinstance(node_index, bool) or not isinstance(node_index, int) or not 0 <= node_index < 240:
            raise IsolatedChromeError("surface index is invalid")
        websocket_url = str(self._page_target(target_id)["webSocketDebuggerUrl"])
        args = {
            "nodeIndex": node_index,
            "expected": {"tag": surface.get("tag"), "role": surface.get("role"),
                         "kind": surface.get("kind"), "label": surface.get("label"),
                         "alt": surface.get("alt"), "classes": surface.get("classes"),
                         "cursor": surface.get("cursor"), "draggable": bool(surface.get("draggable")),
                         "pointerEvents": bool(surface.get("pointer_events")),
                         "ariaChecked": surface.get("aria_checked"), "ariaCurrent": surface.get("aria_current"),
                         "ariaExpanded": surface.get("aria_expanded"), "ariaPressed": surface.get("aria_pressed"),
                         "ariaSelected": surface.get("aria_selected"), "ariaDisabled": surface.get("aria_disabled"),
                         "ariaHasPopup": surface.get("aria_has_popup"), "ariaGrabbed": surface.get("aria_grabbed"),
                         "ariaDropeffect": surface.get("aria_dropeffect"),
                         "ariaControls": surface.get("aria_controls"),
                         "href": surface.get("href", ""), "unsafeLink": bool(surface.get("unsafe_link")),
                         "rect": surface.get("rect"), "selected": bool(surface.get("selected")),
                         "orientation": surface.get("orientation", ""),
                         "position": surface.get("position", {}),
                         "visualStyle": surface.get("visual_style", {}),
                         "visualRevision": surface.get("visual_revision", "")},
            "x": float(x), "y": float(y), "endX": float(end_x) if end_x is not None else None,
            "endY": float(end_y) if end_y is not None else None,
        }
        expression = (
            r"""(args => {
          const norm=v=>String(v||'').replace(/\s+/g,' ').trim().slice(0,120);
          const deepQuery=selector=>{const found=[],seen=new Set(),roots=[document];for(let i=0;i<roots.length;i++){const root=roots[i];for(const el of root.querySelectorAll(selector)){if(!seen.has(el)){seen.add(el);found.push(el)}}for(const host of root.querySelectorAll('*'))if(host.shadowRoot)roots.push(host.shadowRoot)}return found};
          const visible=el=>{const r=el.getBoundingClientRect(),s=getComputedStyle(el);return r.width>1&&r.height>1&&r.right>0&&r.bottom>0&&r.left<innerWidth&&r.top<innerHeight&&s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity)>0};
          const cursorKeyword=el=>{const value=String(getComputedStyle(el).cursor||'').split(',').pop().trim().toLowerCase();return ['auto','default','none','context-menu','help','pointer','progress','wait','cell','crosshair','text','vertical-text','alias','copy','move','no-drop','not-allowed','grab','grabbing','all-scroll','col-resize','row-resize','n-resize','e-resize','s-resize','w-resize','ne-resize','nw-resize','se-resize','sw-resize','ew-resize','ns-resize','nesw-resize','nwse-resize','zoom-in','zoom-out'].includes(value)?value:null};
          const actionCursors=""" + json.dumps(sorted(ACTION_CURSOR_VALUES), ensure_ascii=True) + r""";
          const rect=el=>{const r=el.getBoundingClientRect();return {x:Math.round(r.x),y:Math.round(r.y),width:Math.round(r.width),height:Math.round(r.height)}};
          const allBase=deepQuery('a,button,input:not([type=hidden]),textarea,select,[role],[tabindex]:not([tabindex="-1"]),[contenteditable=true],[draggable=true],canvas,svg,[aria-selected],[aria-checked],[data-row],[data-col],[data-x],[data-y],[class*="piece" i],[class*="cell" i],[class*="tile" i],[class*="board" i],[class*="grid" i]').filter(visible);
          const affordanceNodes=deepQuery('*').filter(node=>visible(node)&&actionCursors.includes(cursorKeyword(node)));
          const all=[...new Set([...allBase,...affordanceNodes])].slice(0,240);
          const el=all[args.nodeIndex]; if(!el)return {ok:false,reason:'surface_missing'};
          const r=rect(el),role=norm(el.getAttribute('role')),tag=el.tagName.toLowerCase();
          const label=norm(el.getAttribute('aria-label')||el.getAttribute('title')||el.alt||el.getAttribute('placeholder')||el.innerText||el.textContent||'');
          const classes=norm(typeof el.className==='string'?el.className:el.className?.baseVal||'');
          const kind=tag==='canvas'?'canvas':tag==='svg'?'svg':role==='grid'||role==='gridcell'?'grid':/piece|cell|tile/i.test(classes)?'visual-item':'control';
          const candidates=all.filter(node=>{const role=node.getAttribute('role')||'';return node.matches('canvas,svg,[role=grid],[role=gridcell],[role=option],[role=application],[aria-selected],[aria-checked],[data-row],[data-col],[data-x],[data-y],[class*="piece" i],[class*="cell" i],[class*="tile" i],[class*="board" i],[class*="grid" i]')||node.matches('a,button,[role=button],[role=link],[tabindex]:not([tabindex="-1"]),[contenteditable=true]')||actionCursors.includes(cursorKeyword(node))||role==='slider'||node.draggable}).slice(0,160);
          const surfaceIdByDomId=new Map();for(let id=0;id<candidates.length;id++){const domId=String(candidates[id].getAttribute('id')||'').trim();if(!domId||domId.length>128)continue;if(surfaceIdByDomId.has(domId))surfaceIdByDomId.set(domId,null);else surfaceIdByDomId.set(domId,'surface-'+id)}
          const safeAriaControls=node=>{const raw=node.getAttribute('aria-controls');if(raw===null)return null;const refs=[];for(const token of raw.trim().split(/\s+/).filter(Boolean).slice(0,8)){const id=surfaceIdByDomId.get(token);if(typeof id==='string')refs.push({surface_id:id})}return refs};
          const ariaValue=(node,name,allowed)=>{const raw=node.getAttribute(name);if(raw===null)return null;const value=raw.trim().toLowerCase();return allowed.includes(value)?value:null};
          const href=tag==='a'&&/^https?:$/i.test((()=>{try{return new URL(el.href,location.href).protocol}catch(_){return ''}})())?new URL(el.href,location.href).origin+new URL(el.href,location.href).pathname:'';
          const visualStyle=(()=>{const s=getComputedStyle(el);return {background:s.backgroundColor,color:s.color,border:s.borderTopColor,outline:s.outlineColor}})();
          const visualRevision=node=>{try{let data;if(node.tagName==='CANVAS'){if(!node.width||!node.height)return 'unavailable';const sample=document.createElement('canvas');sample.width=48;sample.height=48;const context=sample.getContext('2d',{willReadFrequently:true});if(!context)return 'unavailable';context.drawImage(node,0,0,48,48);data=context.getImageData(0,0,48,48).data}else if(node.tagName==='SVG')data=node.outerHTML;else return '';let hash=2166136261;if(typeof data==='string'){for(let i=0;i<data.length;i++)hash=Math.imul(hash^data.charCodeAt(i),16777619)>>>0}else{for(let i=0;i<data.length;i++)hash=Math.imul(hash^data[i],16777619)>>>0}return hash.toString(16).padStart(8,'0')}catch(_){return 'unavailable'}};
          const actual={tag,role,kind,label,alt:norm(el.getAttribute('alt'),100),classes,cursor:cursorKeyword(el),draggable:Boolean(el.draggable||el.getAttribute('draggable')==='true'),pointerEvents:getComputedStyle(el).pointerEvents!=='none',
            ariaChecked:ariaValue(el,'aria-checked',['false','true','mixed']),ariaCurrent:ariaValue(el,'aria-current',['false','page','step','location','date','time','true']),
            ariaExpanded:ariaValue(el,'aria-expanded',['false','true']),ariaPressed:ariaValue(el,'aria-pressed',['false','true','mixed']),ariaSelected:ariaValue(el,'aria-selected',['false','true']),
            ariaDisabled:ariaValue(el,'aria-disabled',['false','true']),ariaHasPopup:ariaValue(el,'aria-haspopup',['false','true','menu','listbox','tree','grid','dialog']),
            ariaGrabbed:ariaValue(el,'aria-grabbed',['false','true']),ariaDropeffect:ariaValue(el,'aria-dropeffect',['none','copy','move','link','execute','popup']),ariaControls:safeAriaControls(el),
            href,unsafeLink:Boolean(tag==='a'&&!href),rect:r,
            selected:Boolean(el.getAttribute('aria-selected')==='true'||el.getAttribute('aria-checked')==='true'||el.getAttribute('aria-pressed')==='true'||/(?:^|[\s_-])(selected|active|current|chosen|highlight)(?:$|[\s_-])/i.test(classes)),
            orientation:norm(el.getAttribute('aria-orientation')||el.getAttribute('data-orientation')||'',24),
            position:{row:norm(el.getAttribute('data-row')||el.getAttribute('aria-rowindex')||'',24),col:norm(el.getAttribute('data-col')||el.getAttribute('aria-colindex')||'',24),x:norm(el.getAttribute('data-x')||'',24),y:norm(el.getAttribute('data-y')||'',24)},visualStyle,visualRevision:visualRevision(el)};
          if(JSON.stringify(actual)!==JSON.stringify(args.expected))return {ok:false,reason:'surface_changed'};
          if(el.disabled||el.getAttribute('aria-disabled')==='true'||el.matches('input[type=password]')||/password|passwd|passcode|one.time.code|verification.code|otp|security.code|card.number|cvv|cvc|captcha|senha/i.test(label+' '+(el.getAttribute('autocomplete')||'')))return {ok:false,reason:'sensitive_or_disabled'};
          const px=(f)=>Math.max(0,Math.min(r.width-1,Math.round(f*(r.width-1))));
          const py=(f)=>Math.max(0,Math.min(r.height-1,Math.round(f*(r.height-1))));
          const point=(fx,fy)=>({x:r.x+px(fx),y:r.y+py(fy)}), start=point(args.x,args.y), end=args.endX===null?null:point(args.endX,args.endY);
          const hitDeep=(x,y)=>{let hit=document.elementFromPoint(x,y);while(hit&&hit.shadowRoot&&typeof hit.shadowRoot.elementFromPoint==='function'){const nested=hit.shadowRoot.elementFromPoint(x,y);if(!nested||nested===hit)break;hit=nested}return hit};
          const composedContains=(parent,node)=>{for(let current=node;current;current=current.parentElement||current.getRootNode?.().host||null)if(current===parent)return true;return false};
          const hit=hitDeep(start.x,start.y);
          if(!hit||!composedContains(el,hit))return {ok:false,reason:'surface_occluded'};
          if(end){const hitEnd=hitDeep(end.x,end.y);if(!hitEnd||!composedContains(el,hitEnd))return {ok:false,reason:'drag_endpoint_occluded'};}
          return {ok:true,start,end};
        })"""
        )
        checked = self._cdp_request(websocket_url, "Runtime.evaluate", {
            "expression": f"({expression})({json.dumps(args, separators=(',', ':'))})",
            "returnByValue": True,
            "awaitPromise": False,
        })
        remote = checked.get("result")
        result = remote.get("value") if isinstance(remote, dict) else None
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise IsolatedChromeError(str(result.get("reason", "surface validation failed")) if isinstance(result, dict) else "surface validation failed")
        start = result.get("start")
        end = result.get("end")
        if not isinstance(start, dict):
            raise IsolatedChromeError("surface point could not be resolved")
        self._render_ai_cursor(websocket_url, float(start["x"]), float(start["y"]))
        self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
            "type": "mouseMoved", "x": start["x"], "y": start["y"],
        })
        self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
            "type": "mousePressed", "x": start["x"], "y": start["y"], "button": "left", "clickCount": 1,
        })
        if isinstance(end, dict):
            self._render_ai_cursor(websocket_url, float(end["x"]), float(end["y"]))
            self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
                "type": "mouseMoved", "x": end["x"], "y": end["y"], "button": "left", "buttons": 1,
            })
            release = end
        else:
            release = start
        self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
            "type": "mouseReleased", "x": release["x"], "y": release["y"], "button": "left", "clickCount": 1,
        })

    def click_element(self, target_id: str, element_id: int, expected_signature: tuple[str, str, str]) -> None:
        self._input_element(target_id, element_id, expected_signature, click=True)

    def move_to_element(self, target_id: str, element_id: int, expected_signature: tuple[str, str, str]) -> None:
        self._input_element(target_id, element_id, expected_signature, click=False)

    def type_text(
        self, target_id: str, element_id: int, text: str,
        expected_signature: tuple[str, str, str],
    ) -> None:
        if not isinstance(text, str) or not text or len(text) > 2_000:
            raise IsolatedChromeError("typed text must contain 1 to 2000 characters")
        try:
            websocket_url = str(self._page_target(target_id)["webSocketDebuggerUrl"])
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "browser target was unavailable for typing", diagnostic_code="typing_page_target_unavailable",
            ) from None
        try:
            self._input_element(
                target_id, element_id, expected_signature, click=True, require_editable=True,
            )
        except IsolatedChromeError as exc:
            code = exc.diagnostic_code or "typing_target_not_resolved"
            raise IsolatedChromeError("typing target could not be safely resolved", diagnostic_code=code) from None
        try:
            before = self._focused_editable_state(websocket_url)
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "editable focus could not be observed", diagnostic_code="focus_observation_failed",
            ) from None
        if not before.get("focused") or not isinstance(before.get("hash"), int):
            raise IsolatedChromeError(
                "editable field focus could not be verified", diagnostic_code="editable_focus_not_confirmed",
            )
        input_error: IsolatedChromeError | None = None
        try:
            self._cdp_request(websocket_url, "Input.insertText", {"text": text})
        except IsolatedChromeError as exc:
            input_error = exc
        try:
            after = self._focused_editable_state(websocket_url, expected_text=text, previous_hash=before["hash"])
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "typed text could not be safely observed", diagnostic_code="post_input_observation_failed",
            ) from None
        if not after.get("focused"):
            raise IsolatedChromeError(
                "editable focus was lost after input", diagnostic_code="post_input_focus_not_confirmed",
            ) from input_error
        if not after.get("changed"):
            raise IsolatedChromeError(
                "editable content did not change", diagnostic_code="input_content_unchanged",
            ) from input_error
        if not after.get("matched"):
            raise IsolatedChromeError(
                "typed content was not locally observed", diagnostic_code="input_text_not_observed",
            ) from input_error

    def _focused_editable_state(
        self, websocket_url: str, *, expected_text: str | None = None,
        previous_hash: int | None = None,
    ) -> dict[str, object]:
        if expected_text is None:
            expression = r"""(() => {let e=document.activeElement;while(e&&e.shadowRoot&&e.shadowRoot.activeElement)e=e.shadowRoot.activeElement;if(!e||!e.matches('input,textarea,[contenteditable=true]'))return {focused:false};const v=String(e.value??e.innerText??e.textContent??'');let h=2166136261;for(let i=0;i<v.length;i++)h=Math.imul(h^v.charCodeAt(i),16777619)>>>0;return {focused:true,hash:h,length:v.length}})()"""
        else:
            expression = (
                "((q,b)=>{let e=document.activeElement;while(e&&e.shadowRoot&&e.shadowRoot.activeElement)e=e.shadowRoot.activeElement;if(!e||!e.matches('input,textarea,[contenteditable=true]'))return {focused:false};"
                "const v=String(e.value??e.innerText??e.textContent??'');let h=2166136261;"
                "for(let i=0;i<v.length;i++)h=Math.imul(h^v.charCodeAt(i),16777619)>>>0;"
                "return {focused:true,changed:h!==b,matched:v.includes(q),length:v.length}})"
                f"({json.dumps(expected_text, ensure_ascii=True)},{int(previous_hash or 0)})"
            )
        result = self._cdp_request(websocket_url, "Runtime.evaluate", {
                "expression": expression, "returnByValue": True, "awaitPromise": False,
            })
        remote = result.get("result")
        value = remote.get("value") if isinstance(remote, dict) else None
        if not isinstance(value, dict):
            raise IsolatedChromeError("focused field state was invalid", diagnostic_code="focus_observation_invalid")
        return value

    @staticmethod
    def _interactive_elements_js() -> str:
        selector = json.dumps(INTERACTIVE_ELEMENT_SELECTOR, ensure_ascii=True)
        cursor_values = json.dumps(sorted(CSS_CURSOR_VALUES), ensure_ascii=True)
        return (
            "const visible=el=>{const r=el.getBoundingClientRect(),s=getComputedStyle(el);"
            "return r.width>1&&r.height>1&&r.right>0&&r.bottom>0&&r.left<innerWidth&&r.top<innerHeight"
            "&&s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity)>0};"
            f"const cursorValues=new Set({cursor_values});"
            "const safeCursor=el=>{const value=String(getComputedStyle(el).cursor||'').split(',').pop().trim().toLowerCase();"
            "return cursorValues.has(value)?value:null};"
            "const deepQuery=selector=>{const roots=[document],seen=new Set(),found=[];"
            "for(let i=0;i<roots.length;i++){const root=roots[i];"
            "for(const el of root.querySelectorAll(selector)){if(!seen.has(el)){seen.add(el);found.push(el)}}"
            "for(const host of root.querySelectorAll('*'))if(host.shadowRoot)roots.push(host.shadowRoot)}"
            "return found};"
            "const collectInteractiveElements=()=>deepQuery(" + selector + ")"
            f".filter(visible).slice(0,{INTERACTIVE_ELEMENT_LIMIT});"
            "const collectSemanticRegions=selector=>deepQuery(selector).filter(visible);"
        )

    def _input_element(
        self, target_id: str, element_id: int,
        expected_signature: tuple[str, str, str],
        *, click: bool, require_editable: bool = False,
    ) -> None:
        if isinstance(element_id, bool) or not isinstance(element_id, int) or not 0 <= element_id < 180:
            raise IsolatedChromeError("browser element ID is invalid")
        try:
            websocket_url = str(self._page_target(target_id)["webSocketDebuggerUrl"])
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "browser target was unavailable for input", diagnostic_code="typing_page_target_unavailable",
            ) from None
        expression = (
            "(() => {"
            + self._interactive_elements_js()
            + f"const e=collectInteractiveElements()[{element_id}];"
            + "if(!e||e.disabled)return null;"
            + "const r=e.getBoundingClientRect(),hit=document.elementFromPoint(r.left+r.width/2,r.top+r.height/2);"
            + "const composedAncestor=(a,n)=>{for(let x=n;x;){if(x===a)return true;"
            + "const root=x.getRootNode&&x.getRootNode();x=x.parentElement||(root&&root.host)||null}return false};"
            + "const obscured=!hit||(!composedAncestor(hit,e)&&!composedAncestor(e,hit));"
            + "let href='';try{if(e.href){const u=new URL(e.href,location.href);href=u.origin+u.pathname}}catch(_){}"
            + "return {x:r.left+r.width/2,y:r.top+r.height/2,tag:e.tagName.toLowerCase(),"
            + "text:(e.getAttribute('aria-label')||e.getAttribute('title')||e.alt||e.getAttribute('placeholder')||e.innerText||e.textContent||'').replace(/\\s+/g,' ').trim().slice(0,100),"
            + "href,editable:Boolean(e.isContentEditable||['INPUT','TEXTAREA','SELECT'].includes(e.tagName)),obscured}})()"
        )
        try:
            result = self._cdp_request(
                websocket_url, "Runtime.evaluate",
                {"expression": expression, "returnByValue": True, "awaitPromise": False},
            )
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "browser element could not be resolved", diagnostic_code="typing_locator_request_failed",
            ) from None
        remote = result.get("result")
        point = remote.get("value") if isinstance(remote, dict) else None
        if not isinstance(point, dict) or not isinstance(point.get("x"), (int, float)) or not isinstance(point.get("y"), (int, float)):
            code = "typing_locator_evaluation_failed" if isinstance(result.get("exceptionDetails"), dict) else "typing_target_not_relocated"
            raise IsolatedChromeError("browser element is stale or unavailable", diagnostic_code=code)
        current_signature = (
            str(point.get("tag", "")),
            str(point.get("text", "")),
            display_url(str(point.get("href", ""))) if point.get("href") else "",
        )
        if current_signature != expected_signature:
            raise IsolatedChromeError(
                "browser element changed before input", diagnostic_code="typing_target_signature_changed",
            )
        if require_editable and not point.get("editable"):
            raise IsolatedChromeError(
                "browser element is no longer editable", diagnostic_code="typing_target_not_editable",
            )
        if point.get("obscured") is not False:
            raise IsolatedChromeError(
                "browser element is covered by another target", diagnostic_code="typing_target_obscured",
            )
        x, y = float(point["x"]), float(point["y"])
        if self._render_ai_cursor(websocket_url, x, y):
            self._ai_cursor_positions[target_id] = (max(0, round(x)), max(0, round(y)))
        else:
            self._ai_cursor_positions.pop(target_id, None)
        try:
            self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
                "type": "mouseMoved", "x": x, "y": y,
            })
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "browser pointer could not move to target", diagnostic_code="typing_pointer_move_failed",
            ) from None
        if not click:
            return
        try:
            self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
                "type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1,
            })
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "browser pointer press could not be confirmed", diagnostic_code="typing_pointer_press_failed",
            ) from None
        try:
            self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
                "type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1,
            })
        except IsolatedChromeError:
            raise IsolatedChromeError(
                "browser pointer release could not be confirmed", diagnostic_code="typing_pointer_release_failed",
            ) from None

    def _render_ai_cursor(self, websocket_url: str, x: float, y: float) -> bool:
        safe_x, safe_y = max(0, round(x)), max(0, round(y))
        expression = f"""(() => {{
          let host = document.getElementById('brain-lab-cursor');
          if (!host || !host.shadowRoot || host.getAttribute('data-brain-style') !== '4') {{
            if (host) host.remove();
            host = document.createElement('div');
            host.id = 'brain-lab-cursor';
            host.setAttribute('data-brain-owner', 'brain-lab');
            host.setAttribute('data-brain-style', '4');
            host.setAttribute('aria-hidden', 'true');
            const shadow = host.attachShadow({{mode: 'open'}});
            shadow.innerHTML = '<style>' +
              ':host{{position:fixed!important;left:0!important;top:0!important;width:1px!important;height:1px!important;z-index:2147483647!important;overflow:visible!important;pointer-events:none!important;transition:transform 150ms cubic-bezier(.2,.8,.2,1)!important;filter:drop-shadow(0 1px 2px #000a)}}' +
              'svg{{display:block;width:27px;height:30px;overflow:visible}}' +
              '</style><svg viewBox="0 0 44 49" aria-hidden="true"><path d="M4 3C2.8 2.2 1.8 3.8 2.4 6.2L10.4 40c1 4 4.8 5.2 6.8 1.3l5.9-11.5c1.3-2.5 3.5-3.4 6.2-3.6l10.8-.9c2.7-.2 2.9-3.2.4-4.8L4 3Z" fill="#000000" stroke="#ffffff" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></svg>';
            document.documentElement.appendChild(host);
          }}
          host.style.setProperty('transform', 'translate({safe_x}px, {safe_y}px)', 'important');
          return true;
        }})()"""
        try:
            result = self._cdp_request(
                websocket_url, "Runtime.evaluate",
                {"expression": expression, "returnByValue": True, "awaitPromise": False},
            )
        except IsolatedChromeError:
            return False
        remote = result.get("result")
        return isinstance(remote, dict) and remote.get("value") is True

    def ai_cursor_state(self, target_id: str) -> dict[str, object]:
        position = self._ai_cursor_positions.get(target_id)
        return {
            "id": "brain-lab-cursor",
            "owner": "Brain",
            "visible": position is not None,
            "x": position[0] if position is not None else None,
            "y": position[1] if position is not None else None,
        }

    def scroll(self, target_id: str, direction: str, pixels: int) -> None:
        if direction not in {"up", "down"} or isinstance(pixels, bool) or not isinstance(pixels, int) or not 80 <= pixels <= 1_000:
            raise IsolatedChromeError("scroll direction or distance is invalid")
        websocket_url = str(self._page_target(target_id)["webSocketDebuggerUrl"])
        self._cdp_request(websocket_url, "Input.dispatchMouseEvent", {
            "type": "mouseWheel", "x": 640, "y": 480,
            "deltaY": pixels if direction == "down" else -pixels,
            "deltaX": 0,
        })

    def set_window_state(
        self, state: str, target_id: str | None = None, *, activate: bool = True,
    ) -> None:
        if state not in {"normal", "minimized"}:
            raise IsolatedChromeError("unsupported Chrome window state")
        targets = self._targets()
        if target_id is None:
            target_id = next((str(item["id"]) for item in reversed(targets) if isinstance(item.get("id"), str)), None)
        if target_id is None:
            return
        browser_ws = self._browser_websocket_url()
        window = self._cdp_request(browser_ws, "Browser.getWindowForTarget", {"targetId": target_id})
        window_id = window.get("windowId")
        if not isinstance(window_id, int):
            raise IsolatedChromeError("Chrome window ID is unavailable")
        self._cdp_request(browser_ws, "Browser.setWindowBounds", {
            "windowId": window_id, "bounds": {"windowState": state},
        })
        if state == "normal" and activate:
            self._cdp_request(browser_ws, "Target.activateTarget", {"targetId": target_id})

    def focus(self, target_id: str) -> None:
        self.set_window_state("normal", target_id)

    def background(self, target_id: str | None = None) -> None:
        """Keep a rendered window behind the active app instead of minimizing it."""
        self.set_window_state("normal", target_id, activate=False)

    def close_target(self, target_id: str) -> None:
        self._cdp_request(self._browser_websocket_url(), "Target.closeTarget", {"targetId": target_id})
        self._ai_cursor_positions.pop(target_id, None)

    def page_target_ids(self) -> tuple[str, ...]:
        return tuple(
            str(item["id"]) for item in self._targets()
            if isinstance(item.get("id"), str)
        )

    def tabs(self) -> tuple[dict[str, str], ...]:
        if self._version() is None:
            self.start()
        assert self._port is not None
        with urlopen(f"http://127.0.0.1:{self._port}/json/list", timeout=2.0) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
        if not isinstance(payload, list):
            raise IsolatedChromeError("Chrome returned an invalid target list")
        return tuple(
            {"title": str(item.get("title", ""))[:200], "url": display_url(str(item.get("url", "")))[:2000]}
            for item in payload
            if isinstance(item, dict) and item.get("type") == "page"
        )


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
