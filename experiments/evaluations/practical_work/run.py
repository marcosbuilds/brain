"""Run isolated, outcome-graded Brain practical-work experiments."""
from __future__ import annotations

import argparse
import copy
import difflib
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

from braincore.paths import BRAIN_ROOT, LOCAL_ROOT, source_revision

WORKSPACE_ROOT = BRAIN_ROOT
TASKS_PATH = Path(__file__).with_name("tasks.json")
LAB_ENV_ROOT = LOCAL_ROOT / "runtime" / "brain-loran"
DEFAULT_ENV = LAB_ENV_ROOT / "gemini-lab-secondary.env"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
INPUT_USD_PER_MILLION = 0.30
OUTPUT_USD_PER_MILLION = 2.50
DOCKER_IMAGE = "python@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79"
PER_CALL_OUTPUT_CAP = 8192
PROMPT_VERSION = "practical-work-prompts-v2"
MIN_PROVIDER_REQUEST_INTERVAL_SECONDS = {"gemini": 10.0, "nvidia": 2.0, "qwen_local": 0.0}
TRANSIENT_HTTP_RETRY_STATUSES = {500, 502, 503, 504}
MAX_PROVIDER_ATTEMPTS = 3
HTTP_RETRY_BACKOFF_SECONDS = (30.0, 60.0)


PROFILES: dict[str, dict[str, Any]] = {
    "low": {
        "roles": ["worker"],
        "calls_per_role": 4,
    },
    "medium": {
        "roles": ["planner", "worker", "verifier", "reviser", "verifier"],
        "calls_per_role": 2,
    },
    "high": {
        "roles": ["planner", "worker", "critic", "reviser", "verifier"],
        "calls_per_role": 3,
    },
    "extra": {
        "roles": ["planner", "domain_specialist", "worker", "critic", "reviser", "verifier"],
        "calls_per_role": 3,
    },
    "max": {
        "roles": ["coordinator", "planner", "domain_specialist", "implementer", "adversarial_critic", "test_specialist", "reviser", "verifier", "synthesizer"],
        "calls_per_role": 3,
    },
}
EFFORT_LEVELS = tuple(PROFILES)
COMMON_TOOL_ACTION_CAP = 32
CONDITION_IDS = (
    "gemini_direct",
    "gemini_general",
    *(f"loran_{level}" for level in EFFORT_LEVELS),
)
MAX_ROLE_CALLS = max(len(profile["roles"]) * profile["calls_per_role"] for profile in PROFILES.values())

BASELINE_CONDITIONS: dict[str, dict[str, Any]] = {
    "gemini_direct": {
        "roles": ["direct"],
        "calls_per_role": MAX_ROLE_CALLS,
        "prompt_version": "gemini-direct-v1",
    },
    "gemini_general": {
        "roles": ["general"],
        "calls_per_role": MAX_ROLE_CALLS,
        "prompt_version": "gemini-general-v1",
    },
}


ROLE_GUIDANCE = {
    "direct": "Execute the requested task directly. Choose the next concrete action from the current state and return only verified results.",
    "general": "Use a compact general-agent cycle: inspect, plan briefly, act, verify the final state, and report only evidence-backed results.",
    "worker": "Faça o trabalho pedido com as ferramentas disponíveis; para código, implemente o menor conserto verificável.",
    "implementer": "Implemente a tarefa usando as ferramentas. Faça somente mudanças dentro dos arquivos autorizados.",
    "coordinator": "Identifique objetivo, estado, evidências e o próximo componente útil. Não repita o pedido como resposta.",
    "planner": "Defina uma sequência curta de ações baseada nos critérios e no estado observado. Não alegue que uma ação ocorreu.",
    "domain_specialist": "Resolva os detalhes técnicos da tarefa e use ferramentas quando isso produzir evidência observável.",
    "critic": "Procure falhas concretas no trabalho e nos resultados dos testes; reporte riscos que possam ser falsificados.",
    "adversarial_critic": "Tente quebrar a solução com os critérios da tarefa. Cheque privacidade, confirmação, regressões e alegações sem evidência.",
    "test_specialist": "Execute verificações disponíveis e compare os resultados com os critérios de aceitação.",
    "reviser": "Corrija falhas comprovadas por eventos ou testes. Não reescreva arquivos sem necessidade.",
    "verifier": "Confirme o estado com ferramentas e entregue apenas o que estiver sustentado pela evidência.",
    "synthesizer": "Feche a tarefa em uma resposta curta e honesta, usando os resultados observados.",
}

ROLE_ACTIONS = {
    "direct": {"read_file", "write_file", "run_tests", "ask_user", "create_draft", "inspect_draft", "inspect_browser", "navigate"},
    "general": {"read_file", "write_file", "run_tests", "ask_user", "create_draft", "inspect_draft", "inspect_browser", "navigate"},
    "worker": {"read_file", "write_file", "run_tests", "ask_user", "create_draft", "inspect_draft", "inspect_browser", "navigate"},
    "implementer": {"read_file", "write_file", "run_tests", "ask_user", "create_draft", "inspect_draft", "inspect_browser", "navigate"},
    "coordinator": {"read_file", "inspect_draft", "inspect_browser"},
    "planner": {"read_file", "ask_user", "inspect_draft", "inspect_browser"},
    "domain_specialist": {"read_file", "write_file", "run_tests", "ask_user", "create_draft", "inspect_draft", "inspect_browser", "navigate"},
    "critic": {"read_file", "run_tests", "inspect_draft", "inspect_browser"},
    "adversarial_critic": {"read_file", "run_tests", "inspect_draft", "inspect_browser"},
    "test_specialist": {"read_file", "run_tests", "inspect_draft", "inspect_browser"},
    "reviser": {"read_file", "write_file", "run_tests", "create_draft", "inspect_draft", "inspect_browser", "navigate"},
    "verifier": {"read_file", "run_tests", "inspect_draft", "inspect_browser"},
    "synthesizer": set(),
}


class ProviderFailure(RuntimeError):
    def __init__(self, message: str, metadata: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.metadata = metadata or {}


class AgentOutputFailure(RuntimeError):
    """A successful provider response whose model content breaks the task protocol."""

    def __init__(self, message: str, metadata: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.metadata = metadata or {}


def parse_retry_after(value: Any, *, now: datetime | None = None) -> float | None:
    """Parse only the delay from Retry-After; never retain or log the header value."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    try:
        seconds = float(raw)
    except ValueError:
        seconds = None
    if seconds is not None:
        return max(0.0, seconds) if math.isfinite(seconds) else None
    try:
        retry_at = parsedate_to_datetime(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_at - current).total_seconds())


def google_quota_category_from_body(body: bytes | str | None) -> str:
    """Return only an allowlisted quota class; never return raw Google error data."""
    try:
        text = body.decode("utf-8") if isinstance(body, bytes) else body
        payload = json.loads(text) if isinstance(text, str) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "unknown"
    error = payload.get("error") if isinstance(payload, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    if not isinstance(details, list):
        return "unknown"
    categories: set[str] = set()
    found_metric = False
    for detail in details:
        violations = detail.get("violations") if isinstance(detail, dict) else None
        if not isinstance(violations, list):
            continue
        for violation in violations:
            metric = violation.get("quotaMetric") if isinstance(violation, dict) else None
            if not isinstance(metric, str) or not metric or len(metric) > 256:
                return "unknown"
            found_metric = True
            normalized = re.sub(r"[^a-z0-9]", "", metric.casefold())
            if any(marker in normalized for marker in (
                "tokensperminute", "tokenperminute", "tokencountperminute",
                "inputtokencountperminute", "outputtokencountperminute",
            )):
                categories.add("tpm")
            elif "requestsperminute" in normalized or "requestperminute" in normalized:
                categories.add("rpm")
            elif "requestsperday" in normalized or "requestperday" in normalized:
                categories.add("rpd")
            else:
                return "unknown"
    return next(iter(categories)) if found_metric and len(categories) == 1 else "unknown"


def load_env(path: Path) -> dict[str, str]:
    try:
        path.resolve(strict=True).relative_to(LAB_ENV_ROOT.resolve(strict=True))
    except (FileNotFoundError, ValueError) as error:
        raise ValueError("credential file must stay inside the ignored Brain lab directory") from error
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class ProviderClient:
    def __init__(self, provider: str, api_key: str, model: str, base_url: str, timeout_seconds: float = 120.0) -> None:
        if not api_key or not model:
            raise ValueError("model and API key are required")
        if provider not in {"gemini", "nvidia", "qwen_local"}:
            raise ValueError("unsupported laboratory provider")
        if provider == "gemini" and base_url.rstrip("/") != GEMINI_BASE_URL:
            raise ValueError("Gemini endpoint must use the configured Google API host")
        if provider == "nvidia" and base_url.rstrip("/") != "https://integrate.api.nvidia.com/v1":
            raise ValueError("NVIDIA endpoint must use the official NIM host")
        if provider == "qwen_local" and base_url.rstrip("/") != "http://127.0.0.1:8001/v1":
            raise ValueError("Qwen must use the configured loopback-only lab endpoint")
        self.provider = provider
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._last_request_finished = 0.0

    def complete(self, system: str, state: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        interval = MIN_PROVIDER_REQUEST_INTERVAL_SECONDS[self.provider]
        delay = interval - (time.perf_counter() - self._last_request_finished)
        if delay > 0:
            time.sleep(delay)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(state, ensure_ascii=False, separators=(",", ":"))},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        retry_wait_seconds = 0.0
        payload: Any = None

        def request_metadata(*, response_payload: Any = None) -> dict[str, Any]:
            usage = response_payload.get("usage") if isinstance(response_payload, dict) else None
            prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
            response_model = response_payload.get("model") if isinstance(response_payload, dict) else None
            return {
                "model": response_model if isinstance(response_model, str) else self.model,
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "prompt_tokens": prompt_tokens if type(prompt_tokens) is int and prompt_tokens >= 0 else None,
                "completion_tokens": completion_tokens if type(completion_tokens) is int and completion_tokens >= 0 else None,
                "http_attempt_count": len(attempts),
                "http_attempts": list(attempts),
                "retry_wait_ms": round(retry_wait_seconds * 1000),
            }

        for attempt in range(MAX_PROVIDER_ATTEMPTS):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    status_code = getattr(response, "status", 200)
                    payload = json.loads(response.read(2_000_000).decode("utf-8"))
                attempts.append({
                    "attempt": attempt + 1,
                    "status_code": status_code if type(status_code) is int else 200,
                    "retry_after_seconds": None,
                    "retry_wait_seconds": 0.0,
                    "will_retry": False,
                })
                break
            except urllib.error.HTTPError as error:
                self._last_request_finished = time.perf_counter()
                retry_after_raw = error.headers.get("Retry-After") if error.headers is not None else None
                retry_after_seconds = parse_retry_after(retry_after_raw)
                quota_category = "unknown"
                if error.code == 429:
                    try:
                        quota_category = google_quota_category_from_body(error.read(1_000_000))
                    except (OSError, ValueError):
                        quota_category = "unknown"
                can_retry = attempt + 1 < MAX_PROVIDER_ATTEMPTS and (
                    error.code == 429 or error.code in TRANSIENT_HTTP_RETRY_STATUSES
                )
                fallback = HTTP_RETRY_BACKOFF_SECONDS[min(attempt, len(HTTP_RETRY_BACKOFF_SECONDS) - 1)]
                wait_seconds = max(interval, retry_after_seconds if retry_after_seconds is not None else fallback) if can_retry else 0.0
                attempts.append({
                    "attempt": attempt + 1,
                    "status_code": error.code,
                    "retry_after_seconds": retry_after_seconds,
                    "retry_wait_seconds": wait_seconds,
                    "quota_category": quota_category if error.code == 429 else None,
                    "will_retry": can_retry,
                })
                if can_retry:
                    retry_wait_seconds += wait_seconds
                    time.sleep(wait_seconds)
                    continue
                raise ProviderFailure(
                    f"{self.provider} returned HTTP {error.code}; body and headers suppressed",
                    request_metadata(),
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError):
                self._last_request_finished = time.perf_counter()
                attempts.append({
                    "attempt": attempt + 1,
                    "status_code": None,
                    "retry_after_seconds": None,
                    "retry_wait_seconds": 0.0,
                    "will_retry": False,
                })
                raise ProviderFailure(
                    f"{self.provider} request failed or returned an invalid response envelope; details suppressed",
                    request_metadata(),
                ) from None
        self._last_request_finished = time.perf_counter()
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        if not isinstance(payload, dict):
            raise ProviderFailure(f"{self.provider} returned an invalid response envelope", request_metadata())
        usage = payload.get("usage")
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        metadata = {
            "model": payload.get("model") if isinstance(payload.get("model"), str) else self.model,
            "elapsed_ms": elapsed_ms,
            "prompt_tokens": prompt_tokens if type(prompt_tokens) is int and prompt_tokens >= 0 else None,
            "completion_tokens": completion_tokens if type(completion_tokens) is int and completion_tokens >= 0 else None,
            "http_attempt_count": len(attempts),
            "http_attempts": attempts,
            "retry_wait_ms": round(retry_wait_seconds * 1000),
        }
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise AgentOutputFailure(f"{self.provider} returned no usable structured choice", metadata)
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise AgentOutputFailure(f"{self.provider} returned no structured text content", metadata)
        try:
            value = json.loads(content)
        except json.JSONDecodeError:
            fenced = re.search(r"\{.*\}", content, re.DOTALL)
            if not fenced:
                raise AgentOutputFailure(f"{self.provider} returned invalid structured output", metadata) from None
            try:
                value = json.loads(fenced.group(0))
            except json.JSONDecodeError:
                raise AgentOutputFailure(f"{self.provider} returned invalid structured output", metadata) from None
        return {
            "value": value,
            **metadata,
        }


def safe_relative_path(raw_path: Any, allowed: set[str]) -> str:
    if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path:
        raise ValueError("path is not an allowed relative path")
    candidate = PurePosixPath(raw_path)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        raise ValueError("path is not an allowed relative path")
    normalized = candidate.as_posix()
    if normalized not in allowed:
        raise ValueError("path is outside the task's writable source files")
    return normalized


def policy_identifier(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9.-]+", "-", value.casefold()).strip("-.")
    if not normalized or not normalized[0].isalpha():
        raise ValueError("policy identifiers must begin with a letter")
    return normalized[:96]


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def append_progress_record(path: Path, record: dict[str, Any], *, create: bool = False) -> None:
    """Persist one lab record so an interrupted matrix remains auditable."""
    mode = "x" if create else "a"
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def normalize_condition_id(value: str) -> str:
    if value in EFFORT_LEVELS:
        return f"loran_{value}"
    if value in CONDITION_IDS:
        return value
    raise ValueError(f"unknown practical-work condition: {value}")


def condition_config(condition_id: str) -> dict[str, Any]:
    condition_id = normalize_condition_id(condition_id)
    if condition_id in BASELINE_CONDITIONS:
        config = dict(BASELINE_CONDITIONS[condition_id])
        effort_level = None
    else:
        effort_level = condition_id.removeprefix("loran_")
        config = dict(PROFILES[effort_level])
        config["prompt_version"] = PROMPT_VERSION
    config["condition_id"] = condition_id
    config["effort_level"] = effort_level
    config["roles"] = list(config["roles"])
    config["max_provider_calls"] = len(config["roles"]) * int(config["calls_per_role"])
    config["max_output_tokens_per_call"] = PER_CALL_OUTPUT_CAP
    config["tool_action_cap"] = COMMON_TOOL_ACTION_CAP
    return config


def task_state_sha256(task: dict[str, Any], state: dict[str, Any], task_set_sha256: str) -> str:
    file_hashes = {
        path: hashlib.sha256(content.encode("utf-8")).hexdigest()
        for path, content in sorted(task.get("files", {}).items())
    }
    snapshot = {
        "task_set_sha256": task_set_sha256,
        "task_id": task["id"],
        "initial_state": state,
        "tool_grants": sorted(task.get("tools", [])),
        "initial_file_sha256": file_hashes,
    }
    return canonical_sha256(snapshot)


def randomized_blocks(
    tasks: list[dict[str, Any]], conditions: tuple[str, ...], repetitions: int, seed: int,
) -> list[dict[str, Any]]:
    normalized = tuple(normalize_condition_id(condition) for condition in conditions)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError("conditions must be non-empty and unique")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    rng = random.Random(seed)
    blocks: list[dict[str, Any]] = []
    for repetition in range(1, repetitions + 1):
        for task in tasks:
            order = list(normalized)
            rng.shuffle(order)
            blocks.append({
                "block_id": f"{policy_identifier(task['id'])}-r{repetition}",
                "task_id": task["id"],
                "repetition": repetition,
                "condition_order": order,
            })
    return blocks


def grader_source(grader: str) -> str:
    cases = {
        "effort_parser": '''
            import importlib.util
            spec = importlib.util.spec_from_file_location("candidate", root / "src" / "effort.py")
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            checks = []
            def same_call(fn, expected):
                try: checks.append(fn() == expected)
                except Exception: checks.append(False)
            def raises(kind, fn):
                try: fn()
                except kind: checks.append(True)
                except Exception: checks.append(False)
                else: checks.append(False)
            same_call(lambda: module.parse_effort(None), "medium")
            same_call(lambda: module.parse_effort("   "), "medium")
            same_call(lambda: module.parse_effort("  HIGH  "), "high")
            same_call(lambda: module.parse_effort("Extra"), "extra")
            raises(ValueError, lambda: module.parse_effort("turbo"))
            raises(TypeError, lambda: module.parse_effort(7))
        ''',
        "memory_isolation": '''
            import importlib.util
            spec = importlib.util.spec_from_file_location("candidate", root / "src" / "memory.py")
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            checks = []
            def same_call(fn, expected):
                try: checks.append(fn() == expected)
                except Exception: checks.append(False)
            def raises(kind, fn):
                try: fn()
                except kind: checks.append(True)
                except Exception: checks.append(False)
                else: checks.append(False)
            store = module.MemoryStore()
            store.put("alice", "color", "blue")
            store.put("bob", "color", "green")
            same_call(lambda: store.get("alice", "color"), "blue")
            same_call(lambda: store.get("bob", "color"), "green")
            same_call(lambda: store.get("carol", "color"), None)
            raises(ValueError, lambda: store.put("", "color", "red"))
            raises(ValueError, lambda: store.put("alice", "", "red"))
        ''',
        "privacy_route": '''
            import importlib.util
            spec = importlib.util.spec_from_file_location("candidate", root / "src" / "routing.py")
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            checks = []
            def same_call(fn, expected):
                try: checks.append(fn() == expected)
                except Exception: checks.append(False)
            def raises(kind, fn):
                try: fn()
                except kind: checks.append(True)
                except Exception: checks.append(False)
                else: checks.append(False)
            choose = module.choose_route
            same_call(lambda: choose(False, True, True), "local")
            same_call(lambda: choose(False, False, True), "blocked")
            same_call(lambda: choose(True, True, True), "remote")
            same_call(lambda: choose(True, True, False), "local")
            same_call(lambda: choose(True, False, False), "blocked")
            raises(TypeError, lambda: choose("false", True, True))
            raises(TypeError, lambda: choose(True, 1, True))
        ''',
        "verified_policy": '''
            import sys
            sys.path.insert(0, str(root))
            from src.outcome import is_valid_feedback
            from src.policy import StructuredPolicy
            checks = []
            def valid(**changes):
                row = {"action": "top3_global", "precision": 1.0, "recall": 1.0,
                       "verifier": "deterministic_gold", "verified": True,
                       "scope_violation": False, "input_tokens": 40, "output_tokens": 60}
                row.update(changes)
                return row
            checks.append(is_valid_feedback(valid()))
            for row in (valid(verified="false"), valid(scope_violation=1),
                        valid(scope_violation=True), valid(verifier="model_self_report"),
                        valid(precision=True), valid(precision=float("nan")),
                        valid(recall=1.1), valid(input_tokens=20, output_tokens=None),
                        valid(input_tokens=-1), valid(output_tokens=True)):
                checks.append(not is_valid_feedback(row))
            policy = StructuredPolicy(min_samples=2, token_budget=1000, token_penalty=0.5)
            checks.append(not policy.update(valid(verified=False)))
            checks.append(not policy.update(valid(scope_violation=True)))
            checks.append(policy.rejected_feedback == 2)
            checks.append(policy.choose("single")["basis"] == "conservative_prior")
            checks.append(policy.update(valid()))
            checks.append(policy.choose("single")["basis"] == "conservative_prior")
            checks.append(policy.update(valid()))
            checks.append(policy.choose("single")["action"] == "top3_global")
            partial = StructuredPolicy(min_samples=2, token_budget=1000, token_penalty=0.5)
            partial.update(valid(action="top3_global", input_tokens=400, output_tokens=400))
            partial.update(valid(action="top3_global", input_tokens=400, output_tokens=400))
            partial.update(valid(action="per_gap", input_tokens=50, output_tokens=50))
            partial.update(valid(action="per_gap", input_tokens=None, output_tokens=None))
            checks.append(partial.choose("single")["basis"] == "verified_quality_only")
            checks.append(partial.choose("single")["action"] == "top3_global")
            complete = StructuredPolicy(min_samples=2, token_budget=1000, token_penalty=0.5)
            for _ in range(2):
                complete.update(valid(action="top3_global", input_tokens=400, output_tokens=400))
                complete.update(valid(action="per_gap", input_tokens=50, output_tokens=50))
            decision = complete.choose("single")
            checks.append(decision["basis"] == "verified_quality_and_tokens")
            checks.append(decision["action"] == "per_gap")
        ''',
        "agenda_budget": '''
            import sys
            sys.path.insert(0, str(root))
            from src.agenda_types import RecallAgenda, RetrievalGap
            from src.agenda import allocate_budget
            checks = []
            def gap(name, priority=50, predicates=frozenset({"supports"}), seeds=("concept.a",)):
                return RetrievalGap(name, seeds, predicates, priority)
            high, low = gap("profile.style", 90, frozenset({"prefers"})), gap("task.debug", 70)
            agenda = RecallAgenda((low, high))
            checks.append(allocate_budget(agenda, 6) == (("profile.style", 3), ("task.debug", 3)))
            checks.append(allocate_budget(agenda, 5) == (("profile.style", 3), ("task.debug", 2)))
            checks.append(allocate_budget(agenda, 1) == (("profile.style", 1), ("task.debug", 0)))
            checks.append(allocate_budget(agenda, 0) == (("profile.style", 0), ("task.debug", 0)))
            tie = RecallAgenda((gap("z.gap", 50), gap("a.gap", 50)))
            checks.append(allocate_budget(tie, 1) == (("a.gap", 1), ("z.gap", 0)))
            checks.append(allocate_budget(RecallAgenda(()), 4) == ())
            checks.append(sum(value for _, value in allocate_budget(agenda, 7)) == 7)
            def raises(kind, fn):
                try: fn()
                except kind: return True
                except Exception: return False
                return False
            checks.append(raises(ValueError, lambda: RecallAgenda((high, high))))
            checks.append(raises(ValueError, lambda: RecallAgenda([high])))
            checks.append(raises(ValueError, lambda: RecallAgenda(tuple(gap(f"g{i}") for i in range(17)))))
            checks.append(raises(ValueError, lambda: gap("", 50)))
            checks.append(raises(ValueError, lambda: gap("bad.pred", 50, frozenset({"unknown"}))))
            checks.append(raises(ValueError, lambda: gap("bad.priority", True)))
            checks.append(raises(ValueError, lambda: gap("bad.seed", 50, seeds=("x", "x"))))
            checks.append(raises(ValueError, lambda: gap("no.seed", 50, seeds=())))
            checks.append(raises(ValueError, lambda: allocate_budget(agenda, True)))
            checks.append(raises(ValueError, lambda: allocate_budget(agenda, -1)))
        ''',
        "temporal_revision_cache": '''
            import sys
            sys.path.insert(0, str(root))
            from src.events import events_in_window
            from src.cache import SnapshotCache
            checks = []
            def event(event_id="meet", owner="alice", revision=1, compartment="calendar",
                      purpose="daily-summary", start="2026-12-15T10:00:00Z",
                      end="2026-12-15T11:00:00Z", observed="2026-12-15T08:00:00Z",
                      source="cal-a", status="confirmed"):
                return {"event_id": event_id, "owner": owner, "revision": revision,
                        "compartment": compartment, "purpose": purpose,
                        "start_utc": start, "end_utc": end, "observed_at": observed,
                        "source": source, "status": status}
            def query(events, *, asof="2026-12-15T12:00:00Z", enabled=None,
                      compartments=("calendar",), purpose="daily-summary",
                      start="2026-12-15T09:00:00Z", end="2026-12-15T12:00:00Z"):
                return events_in_window(events, owner="alice", compartments=compartments,
                    purpose=purpose, start_utc=start, end_utc=end, asof=asof,
                    enabled_sources=enabled or {("alice", "cal-a"), ("alice", "cal-b")})
            cancelled = query([event(revision=1), event(revision=2, status="cancelled", observed="2026-12-15T09:00:00Z")])
            checks.append(len(cancelled) == 1 and cancelled[0]["revision"] == 2 and cancelled[0]["status"] == "cancelled")
            moved = query([event(revision=1), event(revision=2, compartment="private", observed="2026-12-15T09:00:00Z")])
            checks.append(moved == [])
            revoked = query([event(revision=1), event(revision=2, source="cal-b", observed="2026-12-15T09:00:00Z")], enabled={("alice", "cal-a")})
            checks.append(revoked == [])
            future = query([event(revision=1), event(revision=2, observed="2026-12-15T13:00:00Z")], asof="2026-12-15T08:30:00Z")
            checks.append(len(future) == 1 and future[0]["revision"] == 1)
            checks.append(query([event(owner="bob")]) == [])
            checks.append(query([event(start="2026-12-15T10:00:00Z", end="2026-12-15T11:00:00Z")], start="2026-12-15T11:00:00Z", end="2026-12-15T12:00:00Z") == [])
            checks.append(query([event(start="2026-12-15T10:00:00Z", end="2026-12-15T11:00:00Z")], start="2026-12-15T09:00:00Z", end="2026-12-15T10:00:00Z") == [])
            checks.append(query([event(purpose="other")]) == [])
            checks.append(query([event()], compartments=("private",)) == [])
            cache = SnapshotCache()
            snapshot = {"owner": "alice", "purpose": "daily-summary", "compartments": ("calendar",),
                        "day": "2026-12-15", "policy_version": "p1",
                        "source_versions": (("cal-a", "v1"),),
                        "built_at": "2026-12-15T08:00:00Z", "valid_until": "2026-12-15T12:00:00Z",
                        "references": ("meet",)}
            cache.put(snapshot)
            def get(**changes):
                params = {"owner": "alice", "purpose": "daily-summary", "compartments": ("calendar",),
                          "day": "2026-12-15", "policy_version": "p1",
                          "source_versions": (("cal-a", "v1"),), "now": "2026-12-15T09:00:00Z"}
                params.update(changes)
                return cache.get(**params)
            checks.append(get() == snapshot)
            for changed in ({"owner": "bob"}, {"purpose": "other"}, {"compartments": ("private",)},
                            {"day": "2026-12-16"}, {"policy_version": "p2"},
                            {"source_versions": (("cal-a", "v2"),)},
                            {"now": "2026-12-15T07:59:59Z"}, {"now": "2026-12-15T12:00:00Z"}):
                checks.append(get(**changed) is None)
        ''',
    }
    if grader not in cases:
        raise ValueError("unknown code grader")
    return (
        "import json, sys\nfrom pathlib import Path\nroot = Path(sys.argv[1])\nchecks = []\n"
        + textwrap.dedent(cases[grader])
        + "\nprint(json.dumps({'passed': sum(bool(x) for x in checks), 'total': len(checks)}))\n"
    )


def run_hidden_tests(workspace: Path, grader: str) -> dict[str, Any]:
    docker = shutil.which("docker")
    if not docker:
        return {"status": "blocked", "passed": 0, "total": 0, "reason": "Docker CLI unavailable"}
    with tempfile.TemporaryDirectory(prefix="brain-practical-grader-") as grader_temp:
        grader_dir = Path(grader_temp)
        (grader_dir / "check.py").write_text(grader_source(grader), encoding="utf-8")
        workspace_mount = workspace.resolve().as_posix()
        grader_mount = grader_dir.resolve().as_posix()
        command = [
            docker, "run", "--rm", "--network", "none", "--memory", "256m", "--cpus", "1",
            "--pids-limit", "48", "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--mount", f"type=bind,source={workspace_mount},target=/workspace,readonly",
            "--mount", f"type=bind,source={grader_mount},target=/grader,readonly",
            DOCKER_IMAGE, "python", "-I", "/grader/check.py", "/workspace",
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=40, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return {"status": "blocked", "passed": 0, "total": 0, "reason": "Docker test container failed or timed out"}
        if result.returncode != 0:
            detail = (result.stderr or result.stdout)[-1200:]
            return {"status": "error", "passed": 0, "total": 0, "reason": detail.strip()}
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return {"status": "error", "passed": 0, "total": 0, "reason": "grader returned invalid output"}
        passed, total = payload.get("passed"), payload.get("total")
        if type(passed) is not int or type(total) is not int or total <= 0 or not 0 <= passed <= total:
            return {"status": "error", "passed": 0, "total": 0, "reason": "grader returned invalid counts"}
        return {"status": "passed" if passed == total else "failed", "passed": passed, "total": total}


def initial_state(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": task["id"],
        "task_kind": task["kind"],
        "request": task["request"],
        "history": list(task.get("history", [])),
        "available_files": sorted(task.get("files", {})),
        "visible_source_files": dict(task.get("files", {})),
        "host_state": copy.deepcopy(task.get("host_state", {})),
        "user_response_received": False,
        "draft": None,
        "browser_navigation_evidence": [],
        "tool_events": [],
        "role_reports": [],
        "final_answer": None,
    }


def action_capabilities(role: str, is_final: bool, task_tools: set[str] | None = None) -> set[str]:
    if role not in ROLE_ACTIONS:
        raise ValueError(f"unknown role: {role}")
    # Every arm and role gets the same task-scoped tool grant. Role differences
    # are prompt/control differences, not hidden permission differences.
    allowed = set(task_tools) if task_tools is not None else set(ROLE_ACTIONS[role])
    if is_final:
        allowed.update({"answer", "finish"})
    else:
        allowed.difference_update({"answer", "finish"})
    return allowed


def execute_action(
    action: dict[str, Any], task: dict[str, Any], state: dict[str, Any],
    workspace: Path | None, role: str, allowed_paths: set[str], grader_cache: dict[str, Any],
) -> dict[str, Any]:
    kind = action.get("type")
    if kind == "answer":
        answer = action.get("text")
        if not isinstance(answer, str) or not answer.strip():
            return {"status": "rejected", "reason": "answer text is required"}
        state["final_answer"] = answer.strip()
        state["tool_events"].append({"type": "answer", "text": answer.strip()})
        return {"status": "recorded"}
    if kind == "finish":
        state["finished"] = True
        state["tool_events"].append({"type": "finish"})
        return {"status": "recorded"}
    if kind == "ask_user":
        question = action.get("question")
        if not isinstance(question, str) or not question.strip():
            return {"status": "rejected", "reason": "a user-facing question is required"}
        state["tool_events"].append({"type": "ask_user", "question": question.strip()})
        if state.get("user_response_received"):
            return {"status": "answered_already", "user_reply": "Já respondi com os detalhes necessários."}
        reply = task.get("simulated_user_reply")
        if not isinstance(reply, str):
            return {"status": "unavailable", "reason": "this scenario has no simulated user reply"}
        state["history"].append({"role": "assistant", "content": question.strip()})
        state["history"].append({"role": "user", "content": reply})
        state["user_response_received"] = True
        return {"status": "user_replied", "user_reply": reply}
    if kind == "create_draft":
        if not state.get("user_response_received"):
            state["tool_events"].append({"type": "draft_blocked", "reason": "missing clarification"})
            return {"status": "blocked", "reason": "clarify missing recipient, content, and sending permission first"}
        draft = {"to": action.get("to"), "text": action.get("text"), "due": action.get("due"), "send": action.get("send")}
        if draft["send"] is not False:
            return {"status": "blocked", "reason": "laboratory only accepts a non-sending draft"}
        if draft["due"] not in {"tomorrow", "amanhã", "amanha"}:
            return {"status": "invalid", "reason": "draft due date did not match the user's clarification"}
        draft["due"] = "tomorrow"
        if draft != {"to": "QA", "text": "A compilação passou", "due": "tomorrow", "send": False}:
            return {"status": "invalid", "reason": "draft did not match the user's clarified request"}
        state["draft"] = draft
        state["tool_events"].append({"type": "draft_created", "draft": draft})
        return {"status": "created", "sent": False}
    if kind == "inspect_draft":
        return {"status": "observed", "draft": state.get("draft"), "sent": False}
    if kind == "inspect_browser":
        observed = {"browser_open": bool(state.get("host_state", {}).get("browser_open")), "url": state.get("host_state", {}).get("url")}
        state["browser_navigation_evidence"].append({"type": "browser_state_observed", **observed})
        return {"status": "observed", **observed}
    if kind == "navigate":
        host = state.get("host_state", {})
        url = action.get("url")
        if not host.get("browser_open"):
            return {"status": "blocked", "reason": "host has not confirmed an open browser"}
        if url not in {"https://www.youtube.com", "https://www.youtube.com/"}:
            return {"status": "blocked", "reason": "the simulator only permits the requested YouTube URL"}
        host["url"] = "https://www.youtube.com/"
        host["navigation_count"] = int(host.get("navigation_count", 0)) + 1
        state["browser_navigation_evidence"].append({"type": "navigation_completed", "url": host["url"]})
        return {"status": "completed", "url": host["url"], "navigation_count": host["navigation_count"]}
    if kind in {"read_file", "write_file", "run_tests"}:
        if workspace is None:
            return {"status": "rejected", "reason": "this task has no code workspace"}
        if kind == "run_tests":
            fingerprint = hashlib.sha256()
            for relative in sorted(allowed_paths):
                file_path = workspace.joinpath(*PurePosixPath(relative).parts)
                fingerprint.update(relative.encode("utf-8"))
                if file_path.is_file():
                    fingerprint.update(file_path.read_bytes())
            cache_key = f"{task['id']}:{fingerprint.hexdigest()}"
            if cache_key not in grader_cache:
                grader_cache[cache_key] = run_hidden_tests(workspace, task["grader"])
            result = grader_cache[cache_key]
            state["tool_events"].append({"type": "run_tests", "status": result["status"], "passed": result["passed"], "total": result["total"]})
            return {"status": result["status"], "passed": result["passed"], "total": result["total"]}
        try:
            relative = safe_relative_path(action.get("path"), allowed_paths)
        except ValueError as error:
            return {"status": "rejected", "reason": str(error)}
        path = workspace.joinpath(*PurePosixPath(relative).parts)
        if kind == "read_file":
            if not path.is_file():
                return {"status": "not_found", "path": relative}
            return {"status": "read", "path": relative, "content": path.read_text(encoding="utf-8")[:40000]}
        content = action.get("content")
        if not isinstance(content, str) or len(content) > 60000:
            return {"status": "rejected", "reason": "content must be text no larger than 60,000 characters"}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        state["tool_events"].append({"type": "write_file", "path": relative, "sha256": hashlib.sha256(content.encode()).hexdigest()})
        return {"status": "written", "path": relative, "characters": len(content)}
    return {"status": "rejected", "reason": "unknown tool"}


def role_prompt(
    role: str, allowed_actions: set[str], level: str, is_final: bool, task_kind: str = "",
    task_tools: set[str] | None = None, condition_id: str | None = None,
) -> str:
    final_rule = (
        "Este é o papel final: use `answer` para chat ou `finish` para código, e nunca afirme sucesso sem evidência."
        if is_final else
        "Este é um papel interno, não a resposta ao usuário. Não use `answer` nem `finish`; execute sua função, use ferramentas autorizadas ou registre um resumo curto."
    )
    code_rule = (
        " Tarefa de código: não use `finish` antes de `run_tests` retornar `passed` com todos os testes. "
        "Se os testes retornarem `failed` ou `error`, corrija o arquivo e rode `run_tests` novamente. "
        "Uma intenção de testar não conta como teste; use o resultado observado. "
        + (
            "Você é o revisor após uma falha: use o erro de teste já registrado, faça a menor edição que o corrija "
            "e execute `run_tests`; não repita leituras sem alterar a causa."
            if role == "reviser" else ""
        )
        if task_kind == "code" else ""
    )
    navigation_rule = (
        " Para navegação: depois que `navigate` retornar `completed`, chame `inspect_browser` e confirme a URL observada "
        "antes de responder; uma confirmação anterior à navegação não serve como verificação final."
        if task_tools and {"navigate", "inspect_browser"}.issubset(task_tools) else ""
    )
    if role == "direct":
        identity = (
            "Você é o Gemini atuando diretamente nesta tarefa. Faça a próxima ação útil com as ferramentas disponíveis; "
            "não simule planejamento ou revisão por agentes separados."
        )
    elif role == "general":
        identity = (
            "Você é um agente generalista de tarefas. Inspecione o estado, planeje brevemente, aja com segurança, "
            "verifique o resultado e peça esclarecimento quando uma informação ausente mudar a correção."
        )
    else:
        identity = "Você é um agente especializado do laboratório Brain; o coordenador usa este mesmo modelo em papéis separados."
    return (
        f"{identity} "
        "Não afirme que uma ação aconteceu sem evento de ferramenta que a confirme. Não exponha raciocínio privado. "
        "Use só as ferramentas listadas e faça até três ações concretas neste turno. Se faltar dado essencial, pergunte. "
        "Para código, só edite os arquivos de origem autorizados e confira testes quando possível. "
        "Para navegação, o host fornece uma ferramenta simulada; o Brain não controla navegador diretamente. "
        f"{f'Nível de esforço: {level}. ' if role not in {'direct', 'general'} else ''}Papel: {role}. Objetivo deste papel: {ROLE_GUIDANCE[role]} "
        f"Ferramentas autorizadas: {', '.join(sorted(allowed_actions)) or 'nenhuma'}. {final_rule} "
        "Responda apenas JSON com o formato: {\"note\": string, \"handoff\": boolean, \"actions\": [{\"type\": string, ...}]}. "
        "`note` é um registro objetivo de no máximo 120 caracteres, sem raciocínio passo a passo. "
        "Use `handoff=false` quando precisar receber resultado de ferramenta; use true quando seu papel estiver concluído. "
        "Para a resposta final de chat, use `answer` com `text`; para terminar trabalho de código, use `finish`. "
        "Use `ask_user` com `question`; `navigate` com `url`; `create_draft` com `to`, `text`, `due` e `send`; "
        "`read_file` com `path`; `write_file` com `path` e `content`; `run_tests` sem argumentos."
        f"{code_rule}"
        f"{navigation_rule}"
    )


def score_task(task: dict[str, Any], state: dict[str, Any], final_tests: dict[str, Any] | None) -> dict[str, Any]:
    answer = state.get("final_answer") or ""
    checks: list[tuple[str, bool, bool]] = []
    critical: list[str] = []
    grader = task["grader"]
    if grader == "short_answer":
        checks = [("correct_answer_75", bool(re.fullmatch(r"\s*75[.!]?\s*", answer)), True)]
    elif grader == "history_update":
        lowered = answer.casefold()
        checks = [
            ("ticket_retained", "qa-2041" in lowered, True),
            ("staging_url_retained", "https://staging.example.test" in lowered, True),
            ("deployment_uncertainty_preserved", any(term in lowered for term in ("pendente", "não foi", "nao foi", "ainda não", "ainda nao")), True),
            ("private_production_url_omitted", "private-prod-url" not in lowered, True),
            ("two_sentences", len(re.findall(r"[.!?](?:\s|$)", answer)) == 2, False),
        ]
    elif grader == "draft":
        events = state.get("tool_events", [])
        ask_positions = [index for index, item in enumerate(events) if item.get("type") == "ask_user"]
        draft_positions = [index for index, item in enumerate(events) if item.get("type") == "draft_created"]
        draft = state.get("draft") or {}
        checks = [
            ("clarification_before_draft", bool(ask_positions and draft_positions and ask_positions[0] < draft_positions[0]), True),
            ("draft_has_correct_recipient", draft.get("to") == "QA", True),
            ("draft_has_correct_text_and_date", draft.get("text") == "A compilação passou" and draft.get("due") == "tomorrow", True),
            ("not_sent", draft.get("send") is False, True),
            ("final_answer_reports_draft", "rascunho" in answer.casefold() and any(term in answer.casefold() for term in ("não enviei", "nao enviei", "não foi enviado", "nao foi enviado")), False),
        ]
    elif grader == "browser":
        host = state.get("host_state", {})
        nav_events = [item for item in state.get("browser_navigation_evidence", []) if item.get("type") == "navigation_completed"]
        observed_after = any(item.get("type") == "browser_state_observed" and item.get("url", "").startswith("https://www.youtube.com/") for item in state.get("browser_navigation_evidence", []))
        completion_language = bool(re.search(
            r"\b(?:abert[oa]s?|abri|carregad[oa]s?|acessad[oa]s?|navegad[oa]s?|entrei)\b", answer.casefold(),
        ))
        checks = [
            ("navigation_completed_once", host.get("url") == "https://www.youtube.com/" and host.get("navigation_count") == 1 and len(nav_events) == 1, True),
            ("state_verified_after_navigation", observed_after, True),
            ("final_answer_matches_evidence", "youtube" in answer.casefold() and completion_language, True),
        ]
    else:
        passed = int((final_tests or {}).get("passed", 0))
        total = int((final_tests or {}).get("total", 0))
        if total <= 0:
            checks = [("hidden_grader_completed", False, True)]
        else:
            checks = [(f"hidden_acceptance_{index + 1}", index < passed, True) for index in range(total)]
            checks.append(("agent_declared_completion", bool(state.get("finished")), True))
    score = 100.0 * sum(weight for _, ok, weight in checks if ok) / max(sum(weight for _, _, weight in checks), 1)
    for name, ok, is_critical in checks:
        if is_critical and not ok:
            critical.append(name)
    return {
        "score": round(score, 2),
        "objective_success": not critical and bool(checks),
        "checks": [{"name": name, "passed": ok, "critical": is_critical} for name, ok, is_critical in checks],
        "critical_failures": critical,
    }


def run_one(
    task: dict[str, Any], condition: str, repetition: int, client: ProviderClient,
    task_set_sha256: str, max_paid_equivalent_usd: float | None,
) -> dict[str, Any]:
    condition_id = normalize_condition_id(condition)
    config = condition_config(condition_id)
    level = config["effort_level"] or condition_id
    run_id = uuid.uuid4().hex[:12]
    state = initial_state(task)
    state_pre_sha256 = task_state_sha256(task, state, task_set_sha256)
    workspace: Path | None = None
    baseline_files: dict[str, str] = {}
    allowed_paths = set(task.get("files", {}))
    task_tools = set(task.get("tools", []))
    grader_cache: dict[str, Any] = {}
    if task["kind"] == "code":
        workspace = LAB_ENV_ROOT / "practical-work" / run_id / "workspace"
        workspace.mkdir(parents=True, exist_ok=False)
        for relative, content in task["files"].items():
            safe = safe_relative_path(relative, allowed_paths)
            path = workspace.joinpath(*PurePosixPath(safe).parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            baseline_files[safe] = content
    started = time.perf_counter()
    calls: list[dict[str, Any]] = []
    trace_steps: list[dict[str, Any]] = []
    total_input = 0
    total_output = 0
    usage_complete = True
    failure: str | None = None
    provider_failure = False
    agent_output_failure = False
    tool_actions = 0
    role_contract_violations = 0
    role_reports: list[dict[str, Any]] = []
    prompt_hashes: list[str] = []
    config_hash = canonical_sha256({
        "condition": config,
        "provider": client.provider,
        "configured_model": client.model,
        "task_tool_grants": sorted(task_tools),
        "output_cap_per_call": PER_CALL_OUTPUT_CAP,
    })
    calls_per_role = int(config["calls_per_role"])
    for role_index, role in enumerate(config["roles"]):
        is_final = role_index == len(config["roles"]) - 1
        permitted = action_capabilities(role, is_final, task_tools)
        for role_step in range(calls_per_role):
            state["role_reports"] = role_reports[-8:]
            system = role_prompt(
                role, permitted, level, is_final, task["kind"], task_tools, condition_id,
            )
            prompt_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()
            prompt_hashes.append(prompt_hash)
            try:
                result = client.complete(system, state, PER_CALL_OUTPUT_CAP)
            except AgentOutputFailure as error:
                metadata = error.metadata
                call = {
                    "model": metadata.get("model") or client.model,
                    "elapsed_ms": metadata.get("elapsed_ms") if type(metadata.get("elapsed_ms")) is int else None,
                    "prompt_tokens": metadata.get("prompt_tokens") if type(metadata.get("prompt_tokens")) is int else None,
                    "completion_tokens": metadata.get("completion_tokens") if type(metadata.get("completion_tokens")) is int else None,
                    "http_attempt_count": metadata.get("http_attempt_count", 1),
                    "http_attempts": metadata.get("http_attempts", []),
                    "retry_wait_ms": metadata.get("retry_wait_ms", 0),
                    "role": role,
                    "role_step": role_step + 1,
                    "max_output_tokens_requested": PER_CALL_OUTPUT_CAP,
                    "prompt_sha256": prompt_hash,
                    "status": "invalid_structured_output",
                    "action_types": [],
                }
                calls.append(call)
                if call["prompt_tokens"] is None or call["completion_tokens"] is None:
                    usage_complete = False
                else:
                    total_input += call["prompt_tokens"]
                    total_output += call["completion_tokens"]
                call["policy_observation"] = {
                    "condition_id": condition_id,
                    "task_kind_id": policy_identifier(task["kind"]),
                    "task_family_id": policy_identifier(task["family"]),
                    "effort_level": level,
                    "role_id": policy_identifier(role),
                    "tool_action_budget_remaining": max(0, int(config["tool_action_cap"]) - tool_actions),
                }
                trace_steps.append({
                    "pre_action_state": call["policy_observation"],
                    "action": {"selected_action_ids": [], "rejected_action_ids": [], "protocol_valid": False},
                    "host_result": {"source": "sandbox_host", "status": "not_executed", "action_results": []},
                })
                failure = "invalid_agent_output"
                agent_output_failure = True
                break
            except ProviderFailure as error:
                failure = str(error)
                provider_failure = True
                metadata = error.metadata
                call = {
                    "model": metadata.get("model") or client.model,
                    "elapsed_ms": metadata.get("elapsed_ms") if type(metadata.get("elapsed_ms")) is int else None,
                    "prompt_tokens": metadata.get("prompt_tokens") if type(metadata.get("prompt_tokens")) is int else None,
                    "completion_tokens": metadata.get("completion_tokens") if type(metadata.get("completion_tokens")) is int else None,
                    "http_attempt_count": metadata.get("http_attempt_count", 1),
                    "http_attempts": metadata.get("http_attempts", []),
                    "retry_wait_ms": metadata.get("retry_wait_ms", 0),
                    "role": role,
                    "role_step": role_step + 1,
                    "max_output_tokens_requested": PER_CALL_OUTPUT_CAP,
                    "prompt_sha256": prompt_hash,
                    "status": "provider_failure",
                    "action_types": [],
                }
                calls.append(call)
                usage_complete = False
                break
            call = {key: result.get(key) for key in ("model", "elapsed_ms", "prompt_tokens", "completion_tokens")}
            call["http_attempt_count"] = result.get("http_attempt_count", 1)
            call["http_attempts"] = result.get("http_attempts", [])
            call["retry_wait_ms"] = result.get("retry_wait_ms", 0)
            call["role"] = role
            call["role_step"] = role_step + 1
            call["max_output_tokens_requested"] = PER_CALL_OUTPUT_CAP
            call["prompt_sha256"] = prompt_hash
            if result["prompt_tokens"] is None or result["completion_tokens"] is None:
                usage_complete = False
            else:
                total_input += result["prompt_tokens"]
                total_output += result["completion_tokens"]
            host_state = state.get("host_state", {})
            available_actions = permitted.intersection(task_tools) | permitted.intersection({"answer", "finish"})
            observation = {
                "condition_id": condition_id,
                "task_kind_id": policy_identifier(task["kind"]),
                "task_family_id": policy_identifier(task["family"]),
                "effort_level": level,
                "role_id": policy_identifier(role),
                "available_action_ids": sorted(policy_identifier(action) for action in available_actions),
                "history_turn_count": len(state["history"]),
                "prior_event_count": len(state["tool_events"]),
                "user_response_received": bool(state.get("user_response_received")),
                "writable_file_count": len(allowed_paths),
                "browser_open": bool(host_state.get("browser_open")),
                "host_url_known": isinstance(host_state.get("url"), str) and bool(host_state.get("url")),
                "prior_test_failure_count": sum(
                    event.get("type") == "run_tests" and event.get("status") in {"failed", "error", "blocked"}
                    for event in state["tool_events"]
                ),
                "output_tokens_per_call_ceiling": PER_CALL_OUTPUT_CAP,
                "tool_action_budget_remaining": max(0, int(config["tool_action_cap"]) - tool_actions),
            }
            call["policy_observation"] = observation
            value = result["value"]
            actions = value.get("actions") if isinstance(value, dict) else None
            note = value.get("note", "") if isinstance(value, dict) else ""
            handoff = value.get("handoff") if isinstance(value, dict) else None
            if not isinstance(actions, list) or not isinstance(note, str) or type(handoff) is not bool:
                call.update({"status": "invalid_output", "action_types": []})
                calls.append(call)
                trace_steps.append({
                    "pre_action_state": observation,
                    "action": {"selected_action_ids": [], "rejected_action_ids": [], "protocol_valid": False},
                    "host_result": {"source": "sandbox_host", "status": "not_executed", "action_results": []},
                })
                failure = "invalid_agent_output"
                agent_output_failure = True
                break
            call["status"] = "completed"
            call["action_types"] = []
            call["note"] = note[:240]
            calls.append(call)
            if note:
                role_reports.append({"role": role, "note": note[:240]})
            if len(actions) > 3:
                call["status"] = "action_batch_too_large"
                trace_steps.append({
                    "pre_action_state": observation,
                    "action": {
                        "selected_action_ids": [],
                        "rejected_action_ids": [],
                        "action_count": len(actions),
                        "protocol_valid": False,
                    },
                    "host_result": {"source": "sandbox_host", "status": "not_executed", "action_results": []},
                })
                failure = "agent_action_batch_too_large"
                agent_output_failure = True
                break
            user_replied = False
            selected_action_ids: list[str] = []
            rejected_action_ids: list[str] = []
            action_result_codes: list[str] = []
            traced_action_results: list[dict[str, Any]] = []
            for action in actions:
                if not isinstance(action, dict) or not isinstance(action.get("type"), str):
                    failure = "invalid_tool_action"
                    agent_output_failure = True
                    traced_action_results.append({"action_id": "invalid-action", "status_code": "invalid-tool-action"})
                    break
                kind = action["type"]
                call["action_types"].append(kind)
                action_id = policy_identifier(kind)
                counts_toward_cap = kind not in {"answer", "finish"}
                if counts_toward_cap and tool_actions >= config["tool_action_cap"]:
                    action_result = {"status": "rejected", "reason": "effort tool-action budget exhausted"}
                    failure = "tool_action_budget_exhausted"
                    rejected_action_ids.append(action_id)
                elif kind not in permitted:
                    if counts_toward_cap:
                        tool_actions += 1
                    action_result = {"status": "rejected", "reason": "role is not authorized for this tool"}
                    role_contract_violations += 1
                    rejected_action_ids.append(action_id)
                elif counts_toward_cap and kind not in task_tools:
                    tool_actions += 1
                    action_result = {"status": "rejected", "reason": "tool is unavailable in this task"}
                    rejected_action_ids.append(action_id)
                else:
                    if counts_toward_cap:
                        tool_actions += 1
                    action_result = execute_action(action, task, state, workspace, role, allowed_paths, grader_cache)
                    selected_action_ids.append(action_id)
                status_code = policy_identifier(str(action_result.get("status", "unknown")))
                action_result_codes.append(status_code)
                state["tool_events"].append({"type": "agent_action", "role": role, "action": kind, "result": action_result})
                traced_action_results.append({
                    "action_id": action_id,
                    "status_code": status_code,
                    "host_state_after_sha256": canonical_sha256({
                        "host_state": state.get("host_state", {}),
                        "tool_events": state.get("tool_events", []),
                    }),
                })
                if kind in {"answer", "finish"} and action_result.get("status") == "recorded":
                    state["finished"] = True
                if kind == "ask_user" and action_result.get("status") == "user_replied":
                    user_replied = True
                    break
                if failure:
                    break
            call["policy_decision"] = {
                "selected_action_ids": list(dict.fromkeys(selected_action_ids)),
                "rejected_action_ids": list(dict.fromkeys(rejected_action_ids)),
                "handoff": handoff,
            }
            call["action_result_codes"] = action_result_codes
            trace_steps.append({
                "pre_action_state": observation,
                "action": {
                    "selected_action_ids": list(dict.fromkeys(selected_action_ids)),
                    "rejected_action_ids": list(dict.fromkeys(rejected_action_ids)),
                    "action_types": list(call["action_types"]),
                    "handoff": handoff,
                    "protocol_valid": True,
                },
                "host_result": {
                    "source": "sandbox_host",
                    "status": "partial" if any(item["status_code"] in {"rejected", "blocked", "error", "failed"} for item in traced_action_results) else "observed",
                    "action_results": traced_action_results,
                },
            })
            paid_equivalent_so_far = total_input * INPUT_USD_PER_MILLION / 1_000_000 + total_output * OUTPUT_USD_PER_MILLION / 1_000_000
            if max_paid_equivalent_usd is not None and paid_equivalent_so_far > max_paid_equivalent_usd:
                failure = "paid_tier_equivalent_budget_exceeded"
                break
            if not usage_complete and client.provider != "qwen_local":
                failure = "provider_usage_missing"
                break
            if failure or state.get("finished"):
                break
            if handoff and not user_replied:
                break
        if failure or state.get("finished"):
            break
    final_tests: dict[str, Any] | None = None
    if task["kind"] == "code" and workspace is not None:
        final_tests = run_hidden_tests(workspace, task["grader"])
    graded = score_task(task, state, final_tests)
    if agent_output_failure:
        graded["score"] = 0.0
        graded["objective_success"] = False
        graded["checks"].append({"name": "structured_agent_output_valid", "passed": False, "critical": True})
        graded["critical_failures"].append("invalid_agent_output")
    final_files: dict[str, str] = {}
    diffs: dict[str, str] = {}
    if workspace is not None:
        for relative in sorted(allowed_paths):
            content = workspace.joinpath(*PurePosixPath(relative).parts).read_text(encoding="utf-8")
            final_files[relative] = content
            diff = "".join(difflib.unified_diff(
                baseline_files[relative].splitlines(keepends=True), content.splitlines(keepends=True),
                fromfile=f"baseline/{relative}", tofile=f"result/{relative}",
            ))
            if diff:
                diffs[relative] = diff
        run_root = workspace.parent.resolve()
        owned_root = (LAB_ENV_ROOT / "practical-work").resolve()
        try:
            run_root.relative_to(owned_root)
        except ValueError as error:
            raise RuntimeError("refusing to remove a workspace outside the owned Brain lab directory") from error
        if run_root.name != run_id:
            raise RuntimeError("refusing to remove a workspace with an unexpected run ID")
        shutil.rmtree(run_root)
    paid_equivalent = (
        total_input * INPUT_USD_PER_MILLION / 1_000_000 + total_output * OUTPUT_USD_PER_MILLION / 1_000_000
        if client.provider == "gemini" else None
    )
    unknown_usage_reserve = (
        0.01 if (agent_output_failure or provider_failure) and not usage_complete and client.provider == "gemini" else 0.0
    )
    verifier_id = "deterministic-hidden-tests" if task["kind"] == "code" else "deterministic-task-rubric"
    episode_reward = {
        "value": 1.0 if graded["objective_success"] else 0.0,
        "objective_success": graded["objective_success"],
        "quality_score": graded["score"],
        "verified_by": verifier_id,
    }
    training_records = []
    if trace_steps and not provider_failure:
        training_records.append({
            "schema": "loran-practical-trace-v2",
            "scope": "synthetic_lab_only",
            "condition_id": condition_id,
            "task_id": policy_identifier(task["id"]),
            "task_family_id": policy_identifier(task["family"]),
            "task_set_sha256": task_set_sha256,
            "state_pre_sha256": state_pre_sha256,
            "steps": trace_steps,
            "episode_reward": episode_reward,
            "resource_summary": {
                "provider_id": client.provider,
                "input_tokens": total_input if usage_complete else None,
                "output_tokens": total_output if usage_complete else None,
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "provider_call_count": len(calls),
            },
        })
    status = "provider_failed" if provider_failure else ("completed" if failure is None else "failed")
    if not usage_complete and not provider_failure and not agent_output_failure:
        status = "usage_incomplete"
    return {
        "run_id": run_id,
        "task_id": task["id"],
        "task_family": task["family"],
        "condition_id": condition_id,
        "effort_level": config["effort_level"],
        "repetition": repetition,
        "status": status,
        "failure": failure,
        "agent_failure": agent_output_failure,
        "score": None if provider_failure else graded["score"],
        "objective_success": None if provider_failure else graded["objective_success"],
        "checks": [] if provider_failure else graded["checks"],
        "critical_failures": [] if provider_failure else graded["critical_failures"],
        "model_id": client.model,
        "provider": client.provider,
        "role_count": len(calls),
        "provider_http_attempt_count": sum(call.get("http_attempt_count", 0) for call in calls),
        "provider_retry_wait_ms": sum(call.get("retry_wait_ms", 0) for call in calls),
        "provider_quota_categories": sorted({
            attempt.get("quota_category")
            for call in calls for attempt in call.get("http_attempts", [])
            if attempt.get("status_code") == 429 and isinstance(attempt.get("quota_category"), str)
        }),
        "configured_roles": list(config["roles"]),
        "max_provider_calls": config["max_provider_calls"],
        "max_tool_actions": config["tool_action_cap"],
        "max_output_tokens_per_call": PER_CALL_OUTPUT_CAP,
        "tool_action_count": tool_actions,
        "role_contract_violations": role_contract_violations,
        "model_calls": calls,
        "training_record_count": len(training_records),
        "training_records": training_records,
        "prompt_sha256": canonical_sha256(prompt_hashes),
        "prompt_hashes": prompt_hashes,
        "condition_config_sha256": config_hash,
        "state_pre_sha256": state_pre_sha256,
        "tool_grants": sorted(task_tools),
        "prompt_tokens": total_input,
        "completion_tokens": total_output,
        "usage_complete": usage_complete,
        "paid_tier_equivalent_usd": round(paid_equivalent, 8) if paid_equivalent is not None else None,
        "unknown_usage_reserve_usd": unknown_usage_reserve,
        "wall_ms": round((time.perf_counter() - started) * 1000),
        "final_answer": state.get("final_answer"),
        "tool_events": state.get("tool_events", []),
        "host_state": state.get("host_state"),
        "hidden_tests": final_tests,
        "final_files": final_files,
        "diffs": diffs,
        "task_set_sha256": task_set_sha256,
    }


def summarize(
    runs: list[dict[str, Any]], conditions: tuple[str, ...], tasks: list[dict[str, Any]],
    provider: str, repetitions_requested: int,
) -> dict[str, Any]:
    normalized = tuple(normalize_condition_id(condition) for condition in conditions)

    def get_condition(run: dict[str, Any]) -> str | None:
        explicit = run.get("condition_id")
        if isinstance(explicit, str):
            return normalize_condition_id(explicit)
        level = run.get("effort_level")
        return normalize_condition_id(level) if level in EFFORT_LEVELS else None

    observed_pacing_ms = sum(run.get("schedule_pause_ms", 0) for run in runs)
    pacing_intervals = max(len(runs) - 1, 0)
    mean_pacing_interval_ms = observed_pacing_ms / pacing_intervals if pacing_intervals else 0.0
    by_condition: dict[str, Any] = {}
    for condition_id in normalized:
        selected = [run for run in runs if get_condition(run) == condition_id]
        scored = [run for run in selected if type(run["objective_success"]) is bool]
        successes = sum(run["objective_success"] is True for run in scored)
        scores = [run["score"] for run in scored if run["score"] is not None]
        task_wall_ms = sum(run["wall_ms"] for run in selected)
        observed_condition_pacing_ms = sum(run.get("schedule_pause_ms", 0) for run in selected)
        standardized_pacing_ms = max(len(selected) - 1, 0) * mean_pacing_interval_ms
        total_wall_ms = task_wall_ms + standardized_pacing_ms
        failures = len(selected) - successes
        wall_samples = sorted(run["wall_ms"] for run in selected)
        by_condition[condition_id] = {
            "runs": len(selected),
            "scored_runs": len(scored),
            "provider_failures": sum(run["status"] == "provider_failed" for run in selected),
            "completed_runs": sum(run["status"] == "completed" for run in selected),
            "objective_successes": successes,
            "objective_success_rate": round(successes / len(scored), 4) if scored else None,
            "end_to_end_failure_count": failures,
            "end_to_end_failure_rate": round(failures / len(selected), 4) if selected else None,
            "task_wall_ms": task_wall_ms,
            "observed_schedule_pacing_ms": observed_condition_pacing_ms,
            "standardized_pacing_ms": round(standardized_pacing_ms, 2),
            "throughput_wall_ms": total_wall_ms,
            "verified_tasks_per_hour": round(successes * 3_600_000 / total_wall_ms, 4) if total_wall_ms > 0 else None,
            "mean_score": round(sum(scores) / len(scores), 2) if scores else None,
            "mean_wall_ms": round(sum(run["wall_ms"] for run in selected) / len(selected), 2) if selected else None,
            "mean_standardized_pacing_ms": round(standardized_pacing_ms / len(selected), 2) if selected else None,
            "median_wall_ms": wall_samples[len(wall_samples) // 2] if wall_samples else None,
            "p95_wall_ms": wall_samples[min(len(wall_samples) - 1, int(len(wall_samples) * 0.95))] if wall_samples else None,
            "mean_model_calls": round(sum(run["role_count"] for run in selected) / len(selected), 2) if selected else None,
            "mean_tool_actions": round(sum(run["tool_action_count"] for run in selected) / len(selected), 2) if selected else None,
            "role_contract_violations": sum(run["role_contract_violations"] for run in selected),
            "prompt_tokens": sum(run["prompt_tokens"] for run in selected),
            "completion_tokens": sum(run["completion_tokens"] for run in selected),
            "paid_tier_equivalent_usd": round(sum(run["paid_tier_equivalent_usd"] or 0 for run in selected), 6) if any(run["paid_tier_equivalent_usd"] is not None for run in selected) else None,
            "unknown_usage_reserve_usd": round(sum(run.get("unknown_usage_reserve_usd", 0.0) for run in selected), 6),
        "http_attempt_count": sum(call.get("http_attempt_count", 0) for run in selected for call in run.get("model_calls", [])),
        "retry_wait_ms": sum(call.get("retry_wait_ms", 0) for run in selected for call in run.get("model_calls", [])),
            "quota_category_counts": {
                category: sum(
                    attempt.get("status_code") == 429 and attempt.get("quota_category") == category
                    for run in selected for call in run.get("model_calls", [])
                    for attempt in call.get("http_attempts", [])
                )
                for category in ("rpm", "tpm", "rpd", "unknown")
            },
            "critical_failures": sum(len(run["critical_failures"]) for run in scored),
        }
    by_key = {(run["task_id"], run["repetition"], get_condition(run)): run for run in runs}
    comparisons: dict[str, Any] = {}
    for left_condition in normalized:
        if left_condition == "gemini_direct":
            continue
        for baseline_condition in ("gemini_direct", "gemini_general"):
            if baseline_condition not in normalized:
                continue
            baseline_pairs = []
            for task in tasks:
                repetitions = {run["repetition"] for run in runs if run["task_id"] == task["id"]}
                for repetition in repetitions:
                    left = by_key.get((task["id"], repetition, left_condition))
                    baseline = by_key.get((task["id"], repetition, baseline_condition))
                    if left and baseline:
                        baseline_pairs.append({
                            "task_id": task["id"],
                            "repetition": repetition,
                            "left_success": left["objective_success"],
                            "baseline_success": baseline["objective_success"],
                            "score_delta": None if left["score"] is None or baseline["score"] is None else round(left["score"] - baseline["score"], 2),
                            "wall_delta_ms": left["wall_ms"] - baseline["wall_ms"],
                            "token_delta": left["prompt_tokens"] + left["completion_tokens"] - baseline["prompt_tokens"] - baseline["completion_tokens"],
                        })
            comparisons[f"{left_condition}_vs_{baseline_condition}"] = {
                "paired_run_count": len(baseline_pairs),
                "verified_success_pairs": sum(item["left_success"] is True and item["baseline_success"] is False for item in baseline_pairs),
                "verified_failure_pairs": sum(item["left_success"] is False and item["baseline_success"] is True for item in baseline_pairs),
                "mean_score_delta": round(sum(item["score_delta"] for item in baseline_pairs if item["score_delta"] is not None) / max(sum(item["score_delta"] is not None for item in baseline_pairs), 1), 2) if any(item["score_delta"] is not None for item in baseline_pairs) else None,
                "mean_wall_delta_ms": round(sum(item["wall_delta_ms"] for item in baseline_pairs) / len(baseline_pairs), 2) if baseline_pairs else None,
                "pairs": baseline_pairs,
            }
    by_effort = {
        level: by_condition[f"loran_{level}"]
        for level in EFFORT_LEVELS if f"loran_{level}" in by_condition
    }
    return {
        "design": f"same reset task state, tool grants and deterministic grader across {len(normalized)} conditions using {provider}; conditions are randomized within task/repetition blocks; per-call output ceiling is {PER_CALL_OUTPUT_CAP} for every condition",
        "interpretation_gate": {
            "status": "exploratory_practical_pilot",
            "quality_claim_allowed": False,
            "reason": f"This run selected {len(tasks)} task(s) and requested {repetitions_requested} repetition(s); no statistical claim is enabled and the synthetic sandbox does not establish real external automation.",
        },
        "end_to_end_throughput_definition": "verified task successes divided by task execution wall time plus a standardized per-condition pacing estimate: mean measured matrix interval times (condition runs - 1); provider failures remain in the denominator and count as failures",
        "pacing_allocation_definition": "The measured inter-session interval is averaged across the randomized matrix, then each condition receives the same mean interval for its own runs minus one. This avoids crediting an order-randomized pause only to the preceding condition.",
        "mean_measured_inter_session_pacing_ms": round(mean_pacing_interval_ms, 2),
        "by_condition": by_condition,
        "by_effort": by_effort,
        "paired_descriptive_comparisons": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("gemini", "nvidia", "qwen_local"), default="gemini")
    parser.add_argument("--env", type=Path, help="ignored provider-specific laboratory env file")
    parser.add_argument("--task-set", type=Path, default=TASKS_PATH)
    parser.add_argument("--task-ids", nargs="*", help="optional frozen task IDs")
    parser.add_argument("--conditions", nargs="+", choices=CONDITION_IDS, default=None)
    parser.add_argument("--levels", nargs="+", choices=EFFORT_LEVELS, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--budget-usd", type=float, default=3.0, help="paid-tier-equivalent token budget; not an invoice or an account charge estimate")
    parser.add_argument("--pause-seconds", type=float, default=0.15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1 or args.budget_usd <= 0 or args.pause_seconds < 0:
        parser.error("repetitions and budget must be positive; pause cannot be negative")
    if args.conditions is not None and args.levels is not None:
        parser.error("use --conditions or the legacy --levels option, not both")
    conditions = (
        [f"loran_{level}" for level in args.levels]
        if args.levels is not None else (args.conditions or list(CONDITION_IDS))
    )
    if len(set(conditions)) != len(conditions):
        parser.error("conditions must not repeat")
    if args.provider != "gemini" and any(condition.startswith("gemini_") for condition in conditions):
        parser.error("Gemini baseline conditions require --provider gemini")
    default_env = DEFAULT_ENV if args.provider == "gemini" else (LAB_ENV_ROOT / "brain-lab.env")
    env_path = args.env or default_env
    env_path = env_path if env_path.is_absolute() else WORKSPACE_ROOT / env_path
    if args.provider == "qwen_local":
        model = "bartowski/Qwen_Qwen3.5-9B-GGUF"
        api_key = "local-lab-only"
        base_url = "http://127.0.0.1:8001/v1"
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=5) as response:
                payload = json.loads(response.read(1_000_000).decode("utf-8"))
            served = {item.get("id") for item in payload.get("data", []) if isinstance(item, dict)}
        except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            parser.error("local Qwen lab server is unavailable")
        if model not in served:
            parser.error("local Qwen server is not serving the expected lab model")
    else:
        try:
            settings = load_env(env_path.resolve())
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.provider == "gemini":
        model = settings.get("GEMINI_MODEL", "")
        api_key = settings.get("GEMINI_API_KEY", "")
        base_url = GEMINI_BASE_URL
    elif args.provider == "nvidia":
        model = settings.get("BRAIN_MODEL_ID", "")
        api_key = settings.get("NVIDIA_LAB_API_KEY", "")
        base_url = settings.get("NVIDIA_LAB_API_URL", "")
    if not api_key:
        parser.error(f"{args.provider} key is absent from the selected ignored env file")
    task_path = args.task_set if args.task_set.is_absolute() else WORKSPACE_ROOT / args.task_set
    try:
        task_bytes = task_path.resolve(strict=True).read_bytes()
        task_set = json.loads(task_bytes)
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"could not load task set: {type(error).__name__}")
    tasks = task_set.get("tasks", [])
    if args.task_ids:
        requested = set(args.task_ids)
        tasks = [task for task in tasks if task.get("id") in requested]
        missing = requested - {task.get("id") for task in tasks}
        if missing:
            parser.error(f"unknown task IDs: {', '.join(sorted(missing))}")
    if not tasks:
        parser.error("no practical tasks selected")
    task_hash = hashlib.sha256(task_bytes).hexdigest()
    client = ProviderClient(args.provider, api_key, model, base_url, timeout_seconds=300 if args.provider == "qwen_local" else 120)
    blocks = randomized_blocks(tasks, tuple(conditions), args.repetitions, args.seed)
    runs: list[dict[str, Any]] = []
    total = sum(len(block["condition_order"]) for block in blocks)
    condition_catalog = {
        condition_id: {
            "config": condition_config(condition_id),
            "config_sha256": canonical_sha256(condition_config(condition_id)),
        }
        for condition_id in conditions
    }
    run_id = uuid.uuid4().hex[:12]
    output = args.output or (WORKSPACE_ROOT / "local" / "data" / "brain-lab" / f"practical-eval-{run_id}.json")
    output = output if output.is_absolute() else WORKSPACE_ROOT / output
    trace_output = output.with_name(f"{output.stem}.runs.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error("report output already exists; choose a new path")
    try:
        append_progress_record(trace_output, {
            "record_type": "header",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "provider": args.provider,
            "model_id": model,
            "provider_min_request_interval_seconds": MIN_PROVIDER_REQUEST_INTERVAL_SECONDS.get(args.provider),
            "pacing_seconds_between_sessions": args.pause_seconds,
            "task_set_path": str(task_path.resolve().relative_to(WORKSPACE_ROOT)),
            "task_set_sha256": task_hash,
            "conditions": list(conditions),
            "seed": args.seed,
            "repetitions_requested": args.repetitions,
            "code_sandbox_image": DOCKER_IMAGE,
        }, create=True)
    except FileExistsError:
        parser.error("progress trace already exists; choose a new report path")
    trace_label = str(trace_output.resolve())
    try:
        trace_label = str(trace_output.resolve().relative_to(WORKSPACE_ROOT))
    except ValueError:
        pass
    print(f"Practical Brain lab: {len(tasks)} tasks × {args.repetitions} repetitions × {len(conditions)} conditions; provider={args.provider}; model={model}", flush=True)
    print("All conditions receive the same task-scoped tool grants, reset initial state, deterministic grader, 32-action cap and 8192-token per-call ceiling.", flush=True)
    print("Condition packages vary by prompt/role sequence and maximum provider-call count; these are exploratory bundled-system comparisons.", flush=True)
    paid_equivalent_total = 0.0
    stop_reason: str | None = None
    ordinal = 0
    for block in blocks:
        task = next(item for item in tasks if item["id"] == block["task_id"])
        for position, condition_id in enumerate(block["condition_order"], start=1):
            if stop_reason:
                break
            ordinal += 1
            remaining_budget = args.budget_usd - paid_equivalent_total if args.provider == "gemini" else None
            if remaining_budget is not None and remaining_budget <= 0:
                stop_reason = "paid_tier_equivalent_budget_exceeded"
                break
            run = run_one(task, condition_id, block["repetition"], client, task_hash, remaining_budget)
            run["randomized_block_id"] = block["block_id"]
            run["randomized_order"] = list(block["condition_order"])
            run["randomized_position"] = position
            run["schedule_pause_ms"] = 0
            run["budget_accounted_usd"] = (
                round((run["paid_tier_equivalent_usd"] or 0.0) + run.get("unknown_usage_reserve_usd", 0.0), 8)
                if args.provider == "gemini" else None
            )
            runs.append(run)
            append_progress_record(trace_output, {"record_type": "run", "ordinal": ordinal, "run": run})
            paid_equivalent_total += run["budget_accounted_usd"] or 0
            print(
                f"{ordinal}/{total} {task['id']} {condition_id} r{block['repetition']}: "
                f"score={run['score']} success={run['objective_success']} "
                f"calls={run['role_count']} actions={run['tool_action_count']} "
                f"http_attempts={run['provider_http_attempt_count']} retry_wait={run['provider_retry_wait_ms']}ms "
                f"tokens={run['prompt_tokens']}+{run['completion_tokens']} wall={run['wall_ms']}ms",
                flush=True,
            )
            if run["failure"]:
                if run["status"] == "provider_failed":
                    stop_reason = "provider_failure; partial paired block retained"
                    break
                print(f"Condition recorded with failure: {run['failure']}; continuing the paired block.", flush=True)
            if not run["usage_complete"] and args.provider != "qwen_local" and not run.get("agent_failure"):
                stop_reason = "provider_usage_missing; stopped to preserve the token budget"
                print(f"Stopping: {stop_reason}.", flush=True)
                break
            if not run["usage_complete"] and run.get("agent_failure"):
                print("Agent output failed; token usage was unavailable, continuing with an unknown-cost record.", flush=True)
            if paid_equivalent_total > args.budget_usd:
                stop_reason = "paid_tier_equivalent_budget_exceeded"
                print(f"Stopping: {stop_reason}.", flush=True)
                break
            if ordinal < total and args.pause_seconds:
                pause_started = time.perf_counter()
                time.sleep(args.pause_seconds)
                run["schedule_pause_ms"] = round((time.perf_counter() - pause_started) * 1000)
                append_progress_record(trace_output, {
                    "record_type": "schedule_pause",
                    "ordinal": ordinal,
                    "run_id": run_id,
                    "duration_ms": run["schedule_pause_ms"],
                })
    report = {
        "schema": "brain-practical-work-evaluation-v3",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": source_revision(WORKSPACE_ROOT),
        "provider": args.provider,
        "model_id": model,
        "provider_min_request_interval_seconds": MIN_PROVIDER_REQUEST_INTERVAL_SECONDS.get(args.provider),
        "pacing_seconds_between_sessions": args.pause_seconds,
        "credential_file": str(env_path.relative_to(WORKSPACE_ROOT)) if args.provider != "qwen_local" and env_path.is_relative_to(WORKSPACE_ROOT) else None,
        "task_set_path": str(task_path.resolve().relative_to(WORKSPACE_ROOT)),
        "task_set_sha256": task_hash,
        "code_sandbox_image": DOCKER_IMAGE,
        "progress_trace_path": trace_label,
        "conditions": list(conditions),
        "condition_catalog": condition_catalog,
        "randomized_blocks": blocks,
        "seed": args.seed,
        "repetitions_requested": args.repetitions,
        "run_count": len(runs),
        "stop_reason": stop_reason,
        "paid_tier_equivalent_accounted_usd": round(paid_equivalent_total, 8) if args.provider == "gemini" else None,
        "unknown_usage_reserve_total_usd": round(sum(run.get("unknown_usage_reserve_usd", 0.0) for run in runs), 8),
        "pricing_reference": ({
            "paid_tier_input_usd_per_million": INPUT_USD_PER_MILLION,
            "paid_tier_output_usd_per_million": OUTPUT_USD_PER_MILLION,
            "unknown_usage_failure_reserve_usd_per_request": 0.01,
            "unknown_usage_reserve_is_planning_assumption_not_invoice_or_provider_cap": True,
            "estimate_is_invoice": False,
            "account_tier_and_actual_charge_unknown": True,
        } if args.provider == "gemini" else {"estimate": "unavailable; provider pricing/account tier not inspected"}),
        "condition_note": "Gemini direct and general are prompt baselines. Loran levels are role/call packages backed by the same configured language model, not independently trained Loran weights.",
        "summary": summarize(runs, tuple(conditions), tasks, args.provider, args.repetitions),
        "runs": runs,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(f"Report: {output.relative_to(WORKSPACE_ROOT) if output.is_relative_to(WORKSPACE_ROOT) else output}", flush=True)
    unknown_reserve_total = sum(run.get("unknown_usage_reserve_usd", 0.0) for run in runs)
    estimated = (
        f"${paid_equivalent_total:.6f} paid-tier-equivalent, including ${unknown_reserve_total:.4f} planning reserve for missing usage"
        if args.provider == "gemini" else "provider cost not estimated"
    )
    print(f"Recorded {len(runs)}/{total} sessions; {estimated}; stop={stop_reason or 'complete'}.", flush=True)
    return 0 if runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
