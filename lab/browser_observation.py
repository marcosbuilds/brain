"""Bounded, privacy-aware semantic observations for the isolated browser lab."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from typing import Any
from urllib.parse import urlparse


MAX_SURFACES = 160
MAX_MEDIA = 20
MAX_LINKS = 80
CSS_CURSOR_VALUES = frozenset({
    "auto", "default", "none", "context-menu", "help", "pointer", "progress", "wait",
    "cell", "crosshair", "text", "vertical-text", "alias", "copy", "move", "no-drop",
    "not-allowed", "grab", "grabbing", "all-scroll", "col-resize", "row-resize",
    "n-resize", "e-resize", "s-resize", "w-resize", "ne-resize", "nw-resize",
    "se-resize", "sw-resize", "ew-resize", "ns-resize", "nesw-resize", "nwse-resize",
    "zoom-in", "zoom-out",
})
ACTION_CURSOR_VALUES = frozenset({
    "pointer", "copy", "alias", "move", "no-drop", "not-allowed", "grab", "grabbing",
    "all-scroll", "col-resize", "row-resize", "n-resize", "e-resize", "s-resize", "w-resize",
    "ne-resize", "nw-resize", "se-resize", "sw-resize", "ew-resize", "ns-resize",
    "nesw-resize", "nwse-resize", "zoom-in", "zoom-out",
})
SAFE_ARIA_VALUES = {
    "aria_checked": frozenset({"false", "true", "mixed"}),
    "aria_current": frozenset({"false", "page", "step", "location", "date", "time", "true"}),
    "aria_expanded": frozenset({"false", "true"}),
    "aria_pressed": frozenset({"false", "true", "mixed"}),
    "aria_selected": frozenset({"false", "true"}),
    "aria_disabled": frozenset({"false", "true"}),
    "aria_has_popup": frozenset({"false", "true", "menu", "listbox", "tree", "grid", "dialog"}),
    "aria_grabbed": frozenset({"false", "true"}),
    "aria_dropeffect": frozenset({"none", "copy", "move", "link", "execute", "popup"}),
}
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_LONG_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_VOLATILE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\b\d{4}-\d\d-\d\d[T ][\w:.+-]+\b")


def safe_cursor_value(value: object) -> str | None:
    """Keep only a CSS cursor keyword, stripping any URL cursor image."""
    if not isinstance(value, str):
        return None
    fallback = value.rsplit(",", 1)[-1].strip().casefold()
    return fallback if fallback in CSS_CURSOR_VALUES else None


def safe_aria_value(value: object, key: str) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    allowed = SAFE_ARIA_VALUES.get(key)
    return normalized if allowed is not None and normalized in allowed else None


def safe_aria_controls(value: object, *, allowed_kinds: frozenset[str]) -> list[dict[str, str | int]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        return []
    safe: list[dict[str, str | int]] = []
    seen: set[tuple[str, str | int]] = set()
    for ref in value[:8]:
        if not isinstance(ref, dict) or len(ref) != 1:
            continue
        key, target = next(iter(ref.items()))
        if key not in allowed_kinds:
            continue
        if key == "element_id":
            if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < 180:
                continue
        elif key == "surface_id":
            if not isinstance(target, str) or not re.fullmatch(r"surface-\d{1,3}", target):
                continue
        elif key == "region_id":
            if not isinstance(target, str) or not re.fullmatch(r"region-[1-9]\d{0,8}", target):
                continue
        marker = (key, target)
        if marker not in seen:
            seen.add(marker)
            safe.append({key: target})
    return safe


OBSERVATION_EXPRESSION = r"""(() => {
  const norm = (v, n=120) => String(v || '').replace(/\s+/g, ' ').trim().slice(0, n);
  const deepQuery = selector => {
    const found=[], seen=new Set(), roots=[document];
    for(let index=0;index<roots.length;index++){
      const root=roots[index];
      for(const el of root.querySelectorAll(selector)){if(!seen.has(el)){seen.add(el);found.push(el)}}
      for(const host of root.querySelectorAll('*'))if(host.shadowRoot)roots.push(host.shadowRoot);
    }
    return found;
  };
  const visible = el => {
    const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 1 && r.height > 1 && r.right > 0 && r.bottom > 0 && r.left < innerWidth && r.top < innerHeight
      && s.display !== 'none' && s.visibility !== 'hidden' && Number(s.opacity) > 0;
  };
  const cursorKeyword = el => {
    const value=String(getComputedStyle(el).cursor||'').split(',').pop().trim().toLowerCase();
    return ['auto','default','none','context-menu','help','pointer','progress','wait','cell','crosshair','text','vertical-text','alias','copy','move','no-drop','not-allowed','grab','grabbing','all-scroll','col-resize','row-resize','n-resize','e-resize','s-resize','w-resize','ne-resize','nw-resize','se-resize','sw-resize','ew-resize','ns-resize','nesw-resize','nwse-resize','zoom-in','zoom-out'].includes(value)?value:null;
  };
  const ariaValue = (el,name,allowed) => { const raw=el.getAttribute(name); if(raw===null)return null; const value=raw.trim().toLowerCase(); return allowed.includes(value)?value:null; };
  const safeUrl = value => {
    try { const u = new URL(value, location.href); return /^https?:$/.test(u.protocol) && !u.username && !u.password ? u.origin + u.pathname : ''; }
    catch (_) { return ''; }
  };
  const rect = el => { const r = el.getBoundingClientRect(); return {x:Math.round(r.x),y:Math.round(r.y),width:Math.round(r.width),height:Math.round(r.height)}; };
  const acc = el => norm(el.getAttribute('aria-label') || el.getAttribute('title') || el.alt || el.getAttribute('placeholder') || el.innerText || el.textContent || '', 120);
  const visualStyle = el => { const s=getComputedStyle(el); return {background:s.backgroundColor,color:s.color,border:s.borderTopColor,outline:s.outlineColor}; };
  const allBase = deepQuery('a,button,input:not([type=hidden]),textarea,select,[role],[tabindex]:not([tabindex="-1"]),[contenteditable=true],[draggable=true],canvas,svg,[aria-selected],[aria-checked],[data-row],[data-col],[data-x],[data-y],[class*="piece" i],[class*="cell" i],[class*="tile" i],[class*="board" i],[class*="grid" i]').filter(visible);
  const actionCursors=['pointer','copy','alias','move','no-drop','not-allowed','grab','grabbing','all-scroll','col-resize','row-resize','n-resize','e-resize','s-resize','w-resize','ne-resize','nw-resize','se-resize','sw-resize','ew-resize','ns-resize','nesw-resize','nwse-resize','zoom-in','zoom-out'];
  const affordanceNodes=deepQuery('*').filter(el=>visible(el)&&actionCursors.includes(cursorKeyword(el)));
  const all = [...new Set([...allBase,...affordanceNodes])];
  const controls = deepQuery('a,button,input:not([type=hidden]),textarea,select,[role=button],[role=link],[role=gridcell],[role=option],[role=textbox],[role=searchbox],[role=combobox],[role=checkbox],[role=radio],[role=tab],[tabindex]:not([tabindex="-1"]),[contenteditable=true]').filter(visible);
  const nodes = all.slice(0, 240);
  const visualRevision = el => {
    try {
      let data;
      if (el.tagName === 'CANVAS') {
        if (!el.width || !el.height) return 'unavailable';
        const sample=document.createElement('canvas'); sample.width=48; sample.height=48;
        const context=sample.getContext('2d',{willReadFrequently:true}); if(!context)return 'unavailable';
        context.drawImage(el,0,0,48,48); data=context.getImageData(0,0,48,48).data;
      } else if (el.tagName === 'SVG') data=el.outerHTML;
      else return '';
      let hash=2166136261;
      if (typeof data === 'string') { for(let i=0;i<data.length;i++) hash=Math.imul(hash^data.charCodeAt(i),16777619)>>>0; }
      else { for(let i=0;i<data.length;i++) hash=Math.imul(hash^data[i],16777619)>>>0; }
      return hash.toString(16).padStart(8,'0');
    } catch (_) { return 'unavailable'; }
  };
  const elementIdByDomId = new Map();
  for(let id=0;id<Math.min(controls.length,180);id++){const domId=String(controls[id].getAttribute('id')||'').trim();if(!domId||domId.length>128)continue;if(elementIdByDomId.has(domId))elementIdByDomId.set(domId,null);else elementIdByDomId.set(domId,id)}
  const safeElementAriaControls = el => {const raw=el.getAttribute('aria-controls');if(raw===null)return null;const refs=[];for(const token of raw.trim().split(/\s+/).filter(Boolean).slice(0,8)){const id=elementIdByDomId.get(token);if(Number.isInteger(id))refs.push({element_id:id})}return refs};
  const elements = controls.slice(0,180).map((el,id) => {
    const type = norm(el.getAttribute('type'),32).toLowerCase(), autocomplete = norm(el.getAttribute('autocomplete'),48).toLowerCase();
    return {id,tag:el.tagName.toLowerCase(),role:norm(el.getAttribute('role'),32),text:acc(el),type,autocomplete,
      href:el.tagName === 'A' ? safeUrl(el.href) : '', unsafeLink:Boolean(el.tagName==='A' && !safeUrl(el.href)), disabled:Boolean(el.disabled || el.getAttribute('aria-disabled')==='true'),
      checked:Boolean(el.checked || el.getAttribute('aria-checked')==='true'), selected:Boolean(el.selected || el.getAttribute('aria-selected')==='true' || el.getAttribute('aria-pressed')==='true' || /(?:^|[\s_-])(selected|active|current|chosen|highlight)(?:$|[\s_-])/i.test(typeof el.className==='string'?el.className:'')),
      editable:Boolean(el.isContentEditable || ['INPUT','TEXTAREA','SELECT'].includes(el.tagName)), rect:rect(el),
      classes:norm(typeof el.className==='string'?el.className:el.className?.baseVal||'',120),
      cursor:cursorKeyword(el), draggable:Boolean(el.draggable || el.getAttribute('draggable')==='true'), pointerEvents:getComputedStyle(el).pointerEvents!=='none',
      ariaChecked:ariaValue(el,'aria-checked',['false','true','mixed']), ariaCurrent:ariaValue(el,'aria-current',['false','page','step','location','date','time','true']),
      ariaExpanded:ariaValue(el,'aria-expanded',['false','true']), ariaPressed:ariaValue(el,'aria-pressed',['false','true','mixed']),
      ariaSelected:ariaValue(el,'aria-selected',['false','true']), ariaDisabled:ariaValue(el,'aria-disabled',['false','true']),
      ariaHasPopup:ariaValue(el,'aria-haspopup',['false','true','menu','listbox','tree','grid','dialog']),
      ariaGrabbed:ariaValue(el,'aria-grabbed',['false','true']), ariaDropeffect:ariaValue(el,'aria-dropeffect',['none','copy','move','link','execute','popup']),
      ariaControls:safeElementAriaControls(el),
      valueLength:el.matches('input,textarea') ? String(el.value || '').length : 0};
  });
  const candidatesAll = nodes.filter(el => {
    const role=el.getAttribute('role')||'';
    return el.matches('canvas,svg,[role=grid],[role=gridcell],[role=option],[role=application],[aria-selected],[aria-checked],[data-row],[data-col],[data-x],[data-y],[class*="piece" i],[class*="cell" i],[class*="tile" i],[class*="board" i],[class*="grid" i]')
      || el.matches('a,button,[role=button],[role=link],[tabindex]:not([tabindex="-1"]),[contenteditable=true]')
      || actionCursors.includes(cursorKeyword(el)) || role === 'slider' || el.draggable;
  });
  const candidates = candidatesAll.slice(0,160);
  const surfaceIdByDomId = new Map();
  for(let id=0;id<candidates.length;id++){const domId=String(candidates[id].getAttribute('id')||'').trim();if(!domId||domId.length>128)continue;if(surfaceIdByDomId.has(domId))surfaceIdByDomId.set(domId,null);else surfaceIdByDomId.set(domId,'surface-'+id)}
  const safeAriaControls = el => {const raw=el.getAttribute('aria-controls');if(raw===null)return null;const refs=[];for(const token of raw.trim().split(/\s+/).filter(Boolean).slice(0,8)){const id=surfaceIdByDomId.get(token);if(typeof id==='string')refs.push({surface_id:id})}return refs};
  const surfaces = candidates.map((el,id) => {
    const r=rect(el), role=norm(el.getAttribute('role'),32), tag=el.tagName.toLowerCase();
    const sensitive = el.matches('input[type=password],input[autocomplete*=password i],input[autocomplete*=one-time-code i]')
      || /password|passwd|passcode|one.time.code|verification.code|otp|security.code|card.number|cvv|cvc|captcha|senha/i.test((el.getAttribute('aria-label')||'')+' '+(el.getAttribute('autocomplete')||'')+' '+(el.getAttribute('name')||''));
    const kind = tag === 'canvas' ? 'canvas' : tag === 'svg' ? 'svg' : role === 'grid' || role === 'gridcell' ? 'grid' : /piece|cell|tile/i.test(el.className?.baseVal || el.className || '') ? 'visual-item' : 'control';
    return {id:'surface-'+id, nodeIndex:nodes.indexOf(el), tag, role, kind, label:acc(el), alt:norm(el.getAttribute('alt'),100), href:tag==='a'?safeUrl(el.href):'', unsafeLink:Boolean(tag==='a'&&!safeUrl(el.href)),
      classes:norm(typeof el.className==='string' ? el.className : el.className?.baseVal || '',120),
      rect:r, disabled:Boolean(el.disabled || el.getAttribute('aria-disabled')==='true'), sensitive,
      selected:Boolean(el.getAttribute('aria-selected')==='true' || el.getAttribute('aria-checked')==='true' || el.getAttribute('aria-pressed')==='true' || /(?:^|[\s_-])(selected|active|current|chosen|highlight)(?:$|[\s_-])/i.test(typeof el.className==='string'?el.className:el.className?.baseVal||'')),
      cursor:cursorKeyword(el), draggable:Boolean(el.draggable || el.getAttribute('draggable')==='true'),
      pointerEvents:getComputedStyle(el).pointerEvents!=='none', ariaChecked:ariaValue(el,'aria-checked',['false','true','mixed']),
      ariaCurrent:ariaValue(el,'aria-current',['false','page','step','location','date','time','true']),
      ariaExpanded:ariaValue(el,'aria-expanded',['false','true']), ariaPressed:ariaValue(el,'aria-pressed',['false','true','mixed']),
      ariaSelected:ariaValue(el,'aria-selected',['false','true']), ariaDisabled:ariaValue(el,'aria-disabled',['false','true']),
      ariaHasPopup:ariaValue(el,'aria-haspopup',['false','true','menu','listbox','tree','grid','dialog']),
      ariaGrabbed:ariaValue(el,'aria-grabbed',['false','true']), ariaDropeffect:ariaValue(el,'aria-dropeffect',['none','copy','move','link','execute','popup']),
      ariaControls:safeAriaControls(el),
      orientation:norm(el.getAttribute('aria-orientation') || el.getAttribute('data-orientation') || '',24),
      position:{row:norm(el.getAttribute('data-row')||el.getAttribute('aria-rowindex')||'',24),col:norm(el.getAttribute('data-col')||el.getAttribute('aria-colindex')||'',24),x:norm(el.getAttribute('data-x')||'',24),y:norm(el.getAttribute('data-y')||'',24)},
      hovered:el.matches(':hover'), animated:el.getAnimations().length>0,
      visualStyle:visualStyle(el), visualRevision:visualRevision(el), pointer:safePointer(el), pointerEvents:safePointer(el)};
    function safePointer(node){ return getComputedStyle(node).pointerEvents !== 'none'; }
  });
  const linkCandidates=deepQuery('a[href]').filter(visible);
  const links = linkCandidates.slice(0,80).map(el=>({text:acc(el),href:safeUrl(el.href),rect:rect(el)})).filter(x=>x.href);
  const mediaCandidates=deepQuery('video,audio');
  const media = mediaCandidates.slice(0,20).map((el,id)=>({id,kind:el.tagName.toLowerCase(),paused:Boolean(el.paused),ended:Boolean(el.ended),muted:Boolean(el.muted),volume:Number.isFinite(el.volume)?el.volume:1,advertisementContext:Boolean(el.closest('[role="advertisement"],[data-ad],[data-advertisement]')),currentTime:Number.isFinite(el.currentTime)?Math.round(el.currentTime*2)/2:0,duration:Number.isFinite(el.duration)?Math.round(el.duration*2)/2:null,readyState:el.readyState,error:Boolean(el.error),width:el.videoWidth||0,height:el.videoHeight||0}));
  let focused=document.activeElement;
  while(focused&&focused.shadowRoot&&focused.shadowRoot.activeElement)focused=focused.shadowRoot.activeElement;
  const root=document.scrollingElement||document.documentElement;
  const busy=deepQuery('[aria-busy="true"],[role=progressbar],progress').filter(visible).length;
  const selected=deepQuery('[aria-selected="true"],[aria-checked="true"],[aria-pressed="true"],option:checked,input:checked').filter(visible).slice(0,30).map(el=>({tag:el.tagName.toLowerCase(),role:norm(el.getAttribute('role'),24),label:acc(el),rect:rect(el)}));
  const live=deepQuery('[aria-live],[role=status],[role=alert]').filter(visible).slice(0,12).map(el=>({role:norm(el.getAttribute('role'),24),text:norm(el.innerText||el.textContent||'',160)}));
  return {viewport:{width:innerWidth,height:innerHeight,scale:devicePixelRatio||1},elements,
    surfaces,links,media,selected,
    truncation:{nodes:all.length>240,controls:controls.length>180,surfaces:candidatesAll.length>160,links:linkCandidates.length>80,media:mediaCandidates.length>20,visible_nodes:all.length,visible_controls:controls.length,visible_surfaces:candidatesAll.length,visible_links:linkCandidates.length,visible_media:mediaCandidates.filter(visible).length,observed_media:mediaCandidates.length},
    state:{ready:document.readyState,busy,focused:focused&&focused!==document.body&&focused!==document.documentElement&&visible(focused)?{tag:focused.tagName.toLowerCase(),role:norm(focused.getAttribute('role'),24),label:acc(focused)}:null,live,
      scroll:{x:Math.round(scrollX),y:Math.round(scrollY),height:root.scrollHeight,viewport:innerHeight}},
    authRequired:controls.some(el=>el.matches('input[type=password]')||/one-time-code|current-password|new-password/i.test(el.getAttribute('autocomplete')||''))
      || /\/(?:login|signin|sign-in|oauth|authorize)(?:\/|$)/i.test(location.pathname),
    sensitiveField:controls.some(el=>el.matches('input[type=password]')||/one-time-code|current-password|new-password/i.test(el.getAttribute('autocomplete')||'')),
    captchaRequired:deepQuery('iframe[src*="recaptcha"],iframe[src*="hcaptcha"],iframe[src*="challenges.cloudflare.com"],iframe[title*="captcha" i],.g-recaptcha,.h-captcha,.cf-turnstile,[data-sitekey],#challenge-running,#captcha').length>0,
    scrollState:{window_y:Math.round(scrollY||root.scrollTop||0),window_height:Math.round(innerHeight||0),document_height:Math.round(root.scrollHeight||0),container_top:null,container_height:null,container_total:null}};
})()"""


def _clean_text(value: object, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = _EMAIL.sub("[email]", text)
    text = _LONG_NUMBER.sub("[number]", text)
    return text[:limit]


def _safe_rect(value: object, viewport: dict[str, int]) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    result: dict[str, int] = {}
    for key in ("x", "y", "width", "height"):
        item = value.get(key)
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        result[key] = max(-100_000, min(100_000, round(item)))
    if result["width"] < 2 or result["height"] < 2:
        return None
    if result["x"] + result["width"] <= 0 or result["y"] + result["height"] <= 0:
        return None
    if result["x"] >= viewport["width"] or result["y"] >= viewport["height"]:
        return None
    return result


def _safe_link(value: object) -> str:
    if not isinstance(value, str) or len(value) > 4_000:
        return ""
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password:
        return ""
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        return ""
    return parsed._replace(query="", fragment="").geturl()


def safe_link_destination(value: object) -> str:
    """Expose only public HTTP(S) destinations without query or fragment data."""
    return _safe_link(value)


def normalize_observation(raw: dict[str, Any]) -> dict[str, Any]:
    """Return the additive compact public observation fields for a CDP result."""
    viewport_raw = raw.get("viewport")
    viewport = {
        key: max(1, min(20_000, int(viewport_raw.get(key, 1))))
        if isinstance(viewport_raw, dict) and isinstance(viewport_raw.get(key, 1), (int, float))
        else 1
        for key in ("width", "height")
    }
    surfaces: list[dict[str, Any]] = []
    raw_surfaces = raw.get("surfaces")
    if isinstance(raw_surfaces, list):
        for item in raw_surfaces[:MAX_SURFACES]:
            if not isinstance(item, dict):
                continue
            rect = _safe_rect(item.get("rect"), viewport)
            sid = item.get("id")
            node_index = item.get("nodeIndex")
            if not isinstance(sid, str) or not re.fullmatch(r"surface-\d{1,3}", sid):
                continue
            if isinstance(node_index, bool) or not isinstance(node_index, int) or not 0 <= node_index < 240 or rect is None:
                continue
            position = item.get("position") if isinstance(item.get("position"), dict) else {}
            surfaces.append({
                "id": sid, "node_index": node_index, "tag": _clean_text(item.get("tag"), 24),
                "role": _clean_text(item.get("role"), 32), "kind": _clean_text(item.get("kind"), 24),
                "label": _clean_text(item.get("label"), 120), "alt": _clean_text(item.get("alt"), 100),
                "classes": _clean_text(item.get("classes"), 120), "rect": rect,
                "href": _safe_link(item.get("href")), "unsafe_link": bool(item.get("unsafeLink")),
                "disabled": bool(item.get("disabled")), "sensitive": bool(item.get("sensitive")),
                "selected": bool(item.get("selected")), "orientation": _clean_text(item.get("orientation"), 24),
                "position": {k: _clean_text(position.get(k), 24) for k in ("row", "col", "x", "y")},
                "hovered": bool(item.get("hovered")), "animated": bool(item.get("animated")),
                "visual_style": {k: _clean_text((item.get("visualStyle") or {}).get(source), 32)
                                 for k, source in (("background", "background"), ("color", "color"), ("border", "border"), ("outline", "outline"))}
                                if isinstance(item.get("visualStyle"), dict) else {},
                "visual_revision": _clean_text(item.get("visualRevision"), 16),
                "pointer": bool(item.get("pointer", True)),
                "pointer_events": bool(item.get("pointerEvents", item.get("pointer", True))),
                "cursor": safe_cursor_value(item.get("cursor")),
                "draggable": bool(item.get("draggable")),
                **{key: safe_aria_value(item.get(source), key) for key, source in (
                    ("aria_checked", "ariaChecked"), ("aria_current", "ariaCurrent"),
                    ("aria_expanded", "ariaExpanded"), ("aria_pressed", "ariaPressed"),
                    ("aria_selected", "ariaSelected"), ("aria_disabled", "ariaDisabled"),
                    ("aria_has_popup", "ariaHasPopup"), ("aria_grabbed", "ariaGrabbed"),
                    ("aria_dropeffect", "ariaDropeffect"),
                )},
                "aria_controls": safe_aria_controls(
                    item.get("ariaControls"), allowed_kinds=frozenset({"surface_id"}),
                ),
            })
    media: list[dict[str, Any]] = []
    raw_media = raw.get("media")
    if isinstance(raw_media, list):
        for item in raw_media[:MAX_MEDIA]:
            if not isinstance(item, dict):
                continue
            index = item.get("id")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < MAX_MEDIA:
                continue
            def number(key: str, nullable: bool = False) -> int | float | None:
                value = item.get(key)
                if nullable and value is None:
                    return None
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return None if nullable else 0
                return max(0, min(10_000_000, round(value, 2)))
            media.append({"id": index, "kind": "video" if item.get("kind") == "video" else "audio",
                          "paused": bool(item.get("paused")), "ended": bool(item.get("ended")),
                          "muted": bool(item.get("muted")), "volume": number("volume"),
                          "advertisement_context": bool(item.get("advertisementContext")),
                          "current_time": number("currentTime"), "duration": number("duration", True),
                          "ready_state": int(number("readyState") or 0), "error": bool(item.get("error")),
                          "width": int(number("width") or 0), "height": int(number("height") or 0)})
    links: list[dict[str, Any]] = []
    raw_links = raw.get("links")
    if isinstance(raw_links, list):
        for item in raw_links[:MAX_LINKS]:
            if not isinstance(item, dict):
                continue
            href = _safe_link(item.get("href"))
            rect = _safe_rect(item.get("rect"), viewport)
            if href and rect:
                links.append({"text": _clean_text(item.get("text"), 120), "href": href, "rect": rect})
    selected = raw.get("selected") if isinstance(raw.get("selected"), list) else []
    selected_state = [{"tag": _clean_text(i.get("tag"), 24), "role": _clean_text(i.get("role"), 24),
                       "label": _clean_text(i.get("label"), 120), "rect": _safe_rect(i.get("rect"), viewport)}
                      for i in selected[:30] if isinstance(i, dict)]
    state = raw.get("state") if isinstance(raw.get("state"), dict) else {}
    live_items = state.get("live") if isinstance(state.get("live"), list) else []
    safe_state = {"ready": _clean_text(state.get("ready"), 16),
                  "busy": max(0, min(1000, int(state.get("busy", 0)))) if isinstance(state.get("busy", 0), int) and not isinstance(state.get("busy", 0), bool) else 0,
                  "focused": None, "live": [{"role": _clean_text(i.get("role"), 24), "text": _clean_text(i.get("text"), 160)}
                                             for i in live_items[:12] if isinstance(i, dict)], "scroll": {}}
    focus = state.get("focused")
    if isinstance(focus, dict):
        safe_state["focused"] = {"tag": _clean_text(focus.get("tag"), 24), "role": _clean_text(focus.get("role"), 24), "label": _clean_text(focus.get("label"), 120)}
    scroll = state.get("scroll")
    if isinstance(scroll, dict):
        safe_state["scroll"] = {k: max(0, min(10_000_000, int(scroll[k]))) for k in ("x", "y", "height", "viewport")
                                 if isinstance(scroll.get(k), int) and not isinstance(scroll.get(k), bool)}
    raw_truncation = raw.get("truncation") if isinstance(raw.get("truncation"), dict) else {}
    truncation = {key: bool(raw_truncation.get(key)) for key in ("nodes", "controls", "surfaces", "links", "media")}
    for key in ("visible_nodes", "visible_controls", "visible_surfaces", "visible_links", "visible_media", "observed_media"):
        value = raw_truncation.get(key)
        truncation[key] = max(0, min(100_000, value)) if isinstance(value, int) and not isinstance(value, bool) else 0
    capture_uncertain = any(item.get("visual_revision") == "unavailable" for item in surfaces)
    document_loading = state.get("ready") not in {None, "complete"}
    # Geometry and hover/animation colors are action metadata, not page progress.
    # Selection, labels, classes, scroll and stable canvas/SVG hashes remain semantic.
    semantic_surfaces = []
    for surface in surfaces:
        stable = {key: value for key, value in surface.items()
                  if key not in {"rect", "visual_style", "hovered", "animated"}}
        stable["visual_style"] = (
            surface.get("visual_style", {})
            if surface.get("selected") or (not surface.get("hovered") and not surface.get("animated"))
            else {}
        )
        semantic_surfaces.append(stable)
    semantic_links = [{key: value for key, value in link.items() if key != "rect"} for link in links]
    semantic_selected = [{key: value for key, value in item.items() if key != "rect"} for item in selected_state]
    # Volatile clocks are excluded; coarse media progress moves only every half second.
    semantic = {"surfaces": semantic_surfaces, "media": media, "links": semantic_links, "selected": semantic_selected,
                "truncation": truncation,
                "state": safe_state, "text": _VOLATILE.sub("[time]", _clean_text(raw.get("text"), 1600))}
    payload = json.dumps(semantic, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    revision = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    incomplete = any(truncation.get(key) for key in ("nodes", "controls", "surfaces", "links", "media"))
    reason = ("visual_capture_unavailable" if capture_uncertain else "visible_observation_truncated" if incomplete
              else "document_still_loading" if document_loading
              else "" if isinstance(raw.get("surfaces"), list) else "visual_surface_unavailable")
    return {"surfaces": surfaces, "media": media, "links": links, "selected": selected_state, "truncation": truncation,
            "state": safe_state, "state_revision": revision,
            "observation": {"status": "partial" if incomplete or capture_uncertain or document_loading or not isinstance(raw.get("surfaces"), list) else "ok",
                            "reason": reason,
                            "viewport": viewport}}


def surface_signature(surface: dict[str, Any]) -> tuple[Any, ...]:
    return (surface.get("id"), surface.get("node_index"), surface.get("tag"), surface.get("role"),
            surface.get("kind"), surface.get("label"), surface.get("alt"), surface.get("classes"),
            surface.get("href"), surface.get("unsafe_link"),
            surface.get("visual_revision"),
            tuple(sorted((surface.get("visual_style") or {}).items())),
            tuple(sorted((surface.get("rect") or {}).items())), surface.get("selected"),
            surface.get("orientation"), tuple(sorted((surface.get("position") or {}).items())), surface.get("disabled"),
            surface.get("sensitive"), surface.get("pointer"), surface.get("pointer_events"),
            surface.get("cursor"), surface.get("draggable"), surface.get("aria_checked"),
            surface.get("aria_current"), surface.get("aria_expanded"), surface.get("aria_pressed"),
            surface.get("aria_selected"), surface.get("aria_disabled"), surface.get("aria_has_popup"),
            surface.get("aria_grabbed"), surface.get("aria_dropeffect"),
            tuple(tuple(sorted(ref.items())) for ref in (surface.get("aria_controls") or []) if isinstance(ref, dict)))
