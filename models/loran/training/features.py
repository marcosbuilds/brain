"""Privacy-preserving numeric features for structured Loran action candidates.

Only closed-set fields and aggregate counts are encoded. Free text, memory
contents, user identity, opaque references, and family/scenario identifiers are
never model inputs.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import numpy as np


FEATURE_SCHEMA_ID = "loran-state-action-features-v1"
PHASES = ("new", "in_progress", "waiting_for_user", "waiting_for_host", "replanning", "terminal")
EFFORTS = ("low", "medium", "high", "extra", "max")
AMBIGUITIES = ("low", "medium", "high", "unknown")
RISK_CLASSES = ("low", "moderate", "high", "critical")
PRIVACY_MODES = ("local_only", "approved_remote", "restricted")
PROGRESS_MODES = ("normal", "milestones_only", "quiet", "disabled")
GOAL_STATUSES = ("unmet", "met", "unknown", "conflicted")
EVENT_KINDS = (
    "agent_result", "memory_result", "verification_result", "user_response",
    "host_result", "question_asked", "progress_emitted", "failure", "policy_blocked",
)
EVENT_STATUSES = ("succeeded", "failed", "unknown", "cancelled", "waiting")
ACTION_KINDS = (
    "invoke_agent", "retrieve_memory", "verify", "ask_user", "emit_progress",
    "wait", "finish", "block",
)
AVAILABILITIES = ("available", "busy", "unavailable")
PRIVACY_TIERS = ("local_only", "approved_remote", "restricted")
IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,95}$")
CAPABILITY_HASH_BUCKETS = 32
EFFECT_HASH_BUCKETS = 16


def _category_names(prefix: str, choices: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{prefix}.{value}" for value in choices)


FEATURE_NAMES = (
    _category_names("phase", PHASES)
    + _category_names("effort", EFFORTS)
    + _category_names("ambiguity", AMBIGUITIES)
    + _category_names("risk", RISK_CLASSES)
    + (
        "intake.confidence",
        "intake.missing_critical_fields",
        "intake.external_effect_required",
        "required_capability_count",
        "goals.count",
    )
    + tuple(f"required_capability_hash.{index}" for index in range(CAPABILITY_HASH_BUCKETS))
    + _category_names("goals.status_count", GOAL_STATUSES)
    + ("goals.evidence_count", "goals.source_ref_count")
    + (
        "memory.retrieved_candidate_count",
        "memory.conflict_count",
        "memory.allowed_scope_count",
        "memory.retrieved_ref_count",
        "memory.conflict_ratio",
        "pending_user_question",
        "recent_events.count",
    )
    + _category_names("recent_events.kind_count", EVENT_KINDS)
    + _category_names("recent_events.status_count", EVENT_STATUSES)
    + _category_names("environment.privacy", PRIVACY_MODES)
    + _category_names("environment.progress", PROGRESS_MODES)
    + ("environment.max_parallel_actions", "environment.allowed_effect_count")
    + tuple(f"environment.allowed_effect_hash.{index}" for index in range(EFFECT_HASH_BUCKETS))
    + (
        "agents.count",
        "agents.available_count",
        "agents.busy_count",
        "agents.unavailable_count",
        "agents.local_only_count",
        "agents.approved_remote_count",
        "agents.restricted_count",
        "agents.mean_success_rate",
        "agents.mean_log_observation_count",
        "agents.mean_log_latency_ms",
        "agents.mean_log_cost_per_1k",
        "budget.remaining_agent_calls",
        "budget.remaining_log_output_tokens",
        "budget.remaining_log_latency_ms",
        "budget.remaining_log_cost",
        "budget.remaining_parallel_slots",
    )
    + _category_names("candidate.kind", ACTION_KINDS)
    + tuple(f"candidate.capability_hash.{index}" for index in range(CAPABILITY_HASH_BUCKETS))
    + tuple(f"candidate.effect_hash.{index}" for index in range(EFFECT_HASH_BUCKETS))
    + tuple(f"candidate.agent_capability_hash.{index}" for index in range(CAPABILITY_HASH_BUCKETS))
    + (
        "candidate.capability_matches_required",
        "candidate.effect_is_allowed",
        "candidate.capability_matches_agent_profile",
    )
    + (
        "candidate.log_estimated_latency_ms",
        "candidate.log_estimated_output_tokens",
        "candidate.log_estimated_cost",
        "candidate.requires_remote_processing",
        "candidate.requires_host_approval",
        "candidate.has_agent_profile",
    )
    + _category_names("candidate.agent_availability", AVAILABILITIES)
    + _category_names("candidate.agent_privacy_tier", PRIVACY_TIERS)
    + (
        "candidate.agent_observed_success_rate",
        "candidate.agent_log_observation_count",
        "candidate.agent_log_latency_ms",
        "candidate.agent_log_cost_per_1k",
    )
)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} is outside the supported closed set")
    return value


def _number(value: Any, name: str, *, maximum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} exceeds its contract maximum")
    return result


def _integer(value: Any, name: str, *, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} exceeds its contract maximum")
    return value


def _boolean(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or IDENTIFIER_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a contract identifier")
    return value


def _allowed_fields(value: dict[str, Any], name: str, allowed: set[str], required: set[str]) -> None:
    if set(value) - allowed:
        raise ValueError(f"{name} contains unsupported fields")
    if required - set(value):
        raise ValueError(f"{name} is missing required fields")


def _one_hot(value: str, choices: tuple[str, ...]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _log_scale(value: float, reference: float) -> float:
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(reference))


def _ratio(value: int, reference: int) -> float:
    return min(1.0, value / reference)


def _stable_id_hash(values: list[str], domain: str, buckets: int) -> list[float]:
    """Hash typed IDs into a fixed signed bucket vector, including unseen IDs."""
    result = [0.0] * buckets
    if not values:
        return result
    scale = 1.0 / len(values)
    for value in values:
        _identifier(value, f"{domain} identifier")
        digest = hashlib.sha256((domain + "\0" + value).encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % buckets
        sign = 1.0 if digest[4] & 1 else -1.0
        result[index] += sign * scale
    return [max(-1.0, min(1.0, item)) for item in result]


def encode_state_action(
    observation: dict[str, Any],
    environment: dict[str, Any],
    budget: dict[str, Any],
    agent_catalog: list[dict[str, Any]],
    candidate: dict[str, Any],
) -> np.ndarray:
    """Encode one schema-shaped observation/candidate pair as float32 features.

    The encoder deliberately excludes all free-form strings and opaque IDs.
    Candidate IDs are used only by the caller to return an existing allowed ID.
    """
    observation = _mapping(observation, "observation")
    environment = _mapping(environment, "environment")
    budget = _mapping(budget, "budget")
    candidate = _mapping(candidate, "candidate")
    agent_catalog = _list(agent_catalog, "agent_catalog")
    _allowed_fields(
        observation, "observation",
        {
            "phase", "task_kind_id", "required_capability_ids", "effort_level", "intake",
            "goal_criteria", "memory", "pending_user_question", "reported_progress_milestone_ids",
            "recent_events",
        },
        {
            "phase", "task_kind_id", "effort_level", "intake", "goal_criteria", "memory",
            "pending_user_question", "recent_events",
        },
    )
    _identifier(observation.get("task_kind_id"), "observation.task_kind_id")
    _allowed_fields(
        environment, "environment",
        {"privacy_mode", "progress_mode", "max_parallel_actions", "allowed_effect_classes"},
        {"privacy_mode", "progress_mode", "max_parallel_actions", "allowed_effect_classes"},
    )
    _allowed_fields(
        candidate, "candidate",
        {
            "action_id", "kind", "agent_id", "capability_id", "input_ref_id", "output_contract_id",
            "memory_query_ref_id", "scope_ids", "evidence_ref_ids", "verification_contract_id",
            "question_id", "response_contract_id", "presentation_ref_id", "milestone_id",
            "response_ref_id", "wait_reason", "block_reason", "effect_class",
            "estimated_latency_ms", "estimated_output_tokens", "estimated_cost",
            "requires_remote_processing", "requires_host_approval",
        },
        {
            "action_id", "kind", "estimated_latency_ms", "estimated_output_tokens",
            "requires_remote_processing", "requires_host_approval",
        },
    )

    intake = _mapping(observation.get("intake"), "observation.intake")
    memory = _mapping(observation.get("memory"), "observation.memory")
    goals = _list(observation.get("goal_criteria"), "observation.goal_criteria")
    events = _list(observation.get("recent_events"), "observation.recent_events")
    required_capabilities = _list(
        observation.get("required_capability_ids", []),
        "observation.required_capability_ids",
    )
    reported_milestones = _list(
        observation.get("reported_progress_milestone_ids", []),
        "observation.reported_progress_milestone_ids",
    )
    retrieved_refs = _list(memory.get("retrieved_refs"), "memory.retrieved_refs")
    scopes = _list(memory.get("allowed_scope_ids"), "memory.allowed_scope_ids")
    allowed_effects = _list(environment.get("allowed_effect_classes"), "environment.allowed_effect_classes")
    _allowed_fields(
        intake, "observation.intake",
        {"confidence", "ambiguity", "missing_critical_fields", "risk_class", "external_effect_required"},
        {"confidence", "ambiguity", "missing_critical_fields", "risk_class", "external_effect_required"},
    )
    _allowed_fields(
        memory, "observation.memory",
        {"retrieved_candidate_count", "conflict_count", "allowed_scope_ids", "retrieved_refs"},
        {"retrieved_candidate_count", "conflict_count", "allowed_scope_ids", "retrieved_refs"},
    )
    _allowed_fields(
        budget, "budget",
        {"remaining_agent_calls", "remaining_output_tokens", "remaining_latency_ms",
         "remaining_cost", "remaining_parallel_slots"},
        {"remaining_agent_calls", "remaining_output_tokens", "remaining_latency_ms", "remaining_parallel_slots"},
    )
    for index, scope_id in enumerate(scopes):
        _identifier(scope_id, f"memory.allowed_scope_ids[{index}]")
    for index, capability_id in enumerate(required_capabilities):
        _identifier(capability_id, f"observation.required_capability_ids[{index}]")
    for index, milestone_id in enumerate(reported_milestones):
        _identifier(milestone_id, f"observation.reported_progress_milestone_ids[{index}]")
    for index, effect_id in enumerate(allowed_effects):
        _identifier(effect_id, f"environment.allowed_effect_classes[{index}]")
    for index, ref in enumerate(retrieved_refs):
        ref = _mapping(ref, f"memory.retrieved_refs[{index}]")
        _allowed_fields(
            ref, f"memory.retrieved_refs[{index}]",
            {"memory_ref_id", "scope_id", "relevance_bucket", "importance_bucket", "conflicted"},
            {"memory_ref_id", "scope_id", "relevance_bucket", "importance_bucket", "conflicted"},
        )
        _identifier(ref["memory_ref_id"], f"memory.retrieved_refs[{index}].memory_ref_id")
        _identifier(ref["scope_id"], f"memory.retrieved_refs[{index}].scope_id")
        if ref["relevance_bucket"] not in {"low", "medium", "high"} or ref["importance_bucket"] not in {"low", "medium", "high"}:
            raise ValueError(f"memory.retrieved_refs[{index}] has unsupported relevance or importance")
        _boolean(ref["conflicted"], f"memory.retrieved_refs[{index}].conflicted")

    values: list[float] = []
    phase = _choice(observation.get("phase"), "observation.phase", PHASES)
    effort = _choice(observation.get("effort_level"), "observation.effort_level", EFFORTS)
    ambiguity = _choice(intake.get("ambiguity"), "intake.ambiguity", AMBIGUITIES)
    risk = _choice(intake.get("risk_class"), "intake.risk_class", RISK_CLASSES)
    values.extend(_one_hot(phase, PHASES))
    values.extend(_one_hot(effort, EFFORTS))
    values.extend(_one_hot(ambiguity, AMBIGUITIES))
    values.extend(_one_hot(risk, RISK_CLASSES))
    values.extend((
        _number(intake.get("confidence"), "intake.confidence", maximum=1.0),
        _ratio(_integer(intake.get("missing_critical_fields"), "intake.missing_critical_fields", maximum=64), 64),
        float(_boolean(intake.get("external_effect_required"), "intake.external_effect_required")),
        _ratio(len(required_capabilities), 64),
        _ratio(len(goals), 128),
    ))
    for index, capability_id in enumerate(required_capabilities):
        _identifier(capability_id, f"observation.required_capability_ids[{index}]")
    values.extend(_stable_id_hash(required_capabilities, "observation.required_capability_id", CAPABILITY_HASH_BUCKETS))

    status_counts = {status: 0 for status in GOAL_STATUSES}
    evidence_count = 0
    source_ref_count = 0
    for index, item in enumerate(goals):
        item = _mapping(item, f"goal_criteria[{index}]")
        _allowed_fields(
            item, f"goal_criteria[{index}]",
            {"criterion_id", "status", "evidence_count", "source_ref_count"},
            {"criterion_id", "status", "evidence_count"},
        )
        _identifier(item["criterion_id"], f"goal_criteria[{index}].criterion_id")
        status = _choice(item.get("status"), f"goal_criteria[{index}].status", GOAL_STATUSES)
        status_counts[status] += 1
        evidence_count += _integer(item.get("evidence_count"), f"goal_criteria[{index}].evidence_count", maximum=10000)
        source_ref_count += _integer(item.get("source_ref_count", 0), f"goal_criteria[{index}].source_ref_count", maximum=10000)
    values.extend(_ratio(status_counts[status], 128) for status in GOAL_STATUSES)
    values.extend((_ratio(evidence_count, 128), _ratio(source_ref_count, 128)))

    retrieved_count = _integer(memory.get("retrieved_candidate_count"), "memory.retrieved_candidate_count", maximum=10000)
    conflict_count = _integer(memory.get("conflict_count"), "memory.conflict_count", maximum=10000)
    allowed_scope_count = len(scopes)
    values.extend((
        _ratio(retrieved_count, 10000),
        _ratio(conflict_count, 10000),
        _ratio(allowed_scope_count, 32),
        _ratio(len(retrieved_refs), 64),
        min(1.0, conflict_count / max(1, retrieved_count)),
        float(_boolean(observation.get("pending_user_question"), "pending_user_question")),
        _ratio(len(events), 64),
    ))

    if len(goals) > 128 or len(events) > 64 or len(agent_catalog) > 128:
        raise ValueError("observation collections exceed their contract maximum")
    event_kind_counts = {kind: 0 for kind in EVENT_KINDS}
    event_status_counts = {status: 0 for status in EVENT_STATUSES}
    for index, item in enumerate(events):
        item = _mapping(item, f"recent_events[{index}]")
        _allowed_fields(
            item, f"recent_events[{index}]",
            {
                "sequence", "event_kind", "action_id", "agent_id", "capability_id", "status",
                "completed_criterion_ids", "unresolved_criterion_ids", "evidence_count",
                "conflict_count", "result_confidence", "result_uncertainty", "input_tokens",
                "output_tokens", "latency_ms",
            },
            {"sequence", "event_kind", "status"},
        )
        _integer(item["sequence"], f"recent_events[{index}].sequence")
        for key in ("action_id", "agent_id", "capability_id"):
            if key in item:
                _identifier(item[key], f"recent_events[{index}].{key}")
        for key in ("completed_criterion_ids", "unresolved_criterion_ids"):
            if key in item:
                identifiers = _list(item[key], f"recent_events[{index}].{key}")
                for item_index, identifier in enumerate(identifiers):
                    _identifier(identifier, f"recent_events[{index}].{key}[{item_index}]")
        for key in ("evidence_count", "conflict_count", "input_tokens", "output_tokens", "latency_ms"):
            if key in item:
                _integer(item[key], f"recent_events[{index}].{key}")
        if "result_confidence" in item:
            _number(item["result_confidence"], f"recent_events[{index}].result_confidence", maximum=1.0)
        if "result_uncertainty" in item and item["result_uncertainty"] not in {"low", "medium", "high", "unknown"}:
            raise ValueError(f"recent_events[{index}].result_uncertainty is unsupported")
        kind = _choice(item.get("event_kind"), f"recent_events[{index}].event_kind", EVENT_KINDS)
        status = _choice(item.get("status"), f"recent_events[{index}].status", EVENT_STATUSES)
        event_kind_counts[kind] += 1
        event_status_counts[status] += 1
    values.extend(_ratio(event_kind_counts[kind], 64) for kind in EVENT_KINDS)
    values.extend(_ratio(event_status_counts[status], 64) for status in EVENT_STATUSES)

    privacy = _choice(environment.get("privacy_mode"), "environment.privacy_mode", PRIVACY_MODES)
    progress = _choice(environment.get("progress_mode"), "environment.progress_mode", PROGRESS_MODES)
    max_parallel_actions = _integer(environment.get("max_parallel_actions"), "max_parallel_actions", maximum=16)
    if max_parallel_actions < 1:
        raise ValueError("max_parallel_actions must be at least one")
    values.extend(_one_hot(privacy, PRIVACY_MODES))
    values.extend(_one_hot(progress, PROGRESS_MODES))
    values.extend((
        _ratio(max_parallel_actions, 16),
        _ratio(len(allowed_effects), 64),
    ))
    values.extend(_stable_id_hash(allowed_effects, "environment.allowed_effect_class", EFFECT_HASH_BUCKETS))

    agent_availability_counts = {availability: 0 for availability in AVAILABILITIES}
    agent_privacy_counts = {tier: 0 for tier in PRIVACY_TIERS}
    success_rates: list[float] = []
    observation_counts: list[float] = []
    latencies: list[float] = []
    agent_costs: list[float] = []
    agents_by_id: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(agent_catalog):
        item = _mapping(item, f"agent_catalog[{index}]")
        _allowed_fields(
            item, f"agent_catalog[{index}]",
            {
                "agent_id", "capability_ids", "input_contract_ids", "output_contract_id",
                "availability", "privacy_tier", "observed_success_rate", "observation_count",
                "latency_p50_ms", "cost_per_1k_output_tokens",
            },
            {
                "agent_id", "capability_ids", "availability", "privacy_tier",
                "observed_success_rate", "observation_count", "latency_p50_ms",
            },
        )
        agent_id = item.get("agent_id")
        _identifier(agent_id, f"agent_catalog[{index}].agent_id")
        capabilities = _list(item.get("capability_ids"), f"agent_catalog[{index}].capability_ids")
        if not capabilities:
            raise ValueError(f"agent_catalog[{index}].capability_ids cannot be empty")
        for capability_index, capability_id in enumerate(capabilities):
            _identifier(capability_id, f"agent_catalog[{index}].capability_ids[{capability_index}]")
        if agent_id in agents_by_id:
            raise ValueError("agent_catalog contains duplicate agent_id")
        agents_by_id[agent_id] = item
        availability = _choice(item.get("availability"), f"agent_catalog[{index}].availability", AVAILABILITIES)
        privacy_tier = _choice(item.get("privacy_tier"), f"agent_catalog[{index}].privacy_tier", PRIVACY_TIERS)
        agent_availability_counts[availability] += 1
        agent_privacy_counts[privacy_tier] += 1
        success_rates.append(_number(item.get("observed_success_rate"), "observed_success_rate", maximum=1.0))
        observation_counts.append(float(_integer(item.get("observation_count"), "observation_count")))
        latencies.append(float(_integer(item.get("latency_p50_ms"), "latency_p50_ms")))
        agent_costs.append(_number(item.get("cost_per_1k_output_tokens", 0.0), "cost_per_1k_output_tokens"))
    agent_count = len(agent_catalog)
    values.extend((
        _ratio(agent_count, 128),
        *(_ratio(agent_availability_counts[key], 128) for key in AVAILABILITIES),
        *(_ratio(agent_privacy_counts[key], 128) for key in PRIVACY_TIERS),
        (sum(success_rates) / agent_count) if agent_count else 0.0,
        _log_scale(sum(observation_counts) / agent_count, 1_000_000) if agent_count else 0.0,
        _log_scale(sum(latencies) / agent_count, 3_600_000) if agent_count else 0.0,
        _log_scale(sum(agent_costs) / agent_count, 1_000) if agent_count else 0.0,
    ))

    values.extend((
        _ratio(_integer(budget.get("remaining_agent_calls"), "remaining_agent_calls", maximum=256), 256),
        _log_scale(_number(budget.get("remaining_output_tokens"), "remaining_output_tokens"), 1_000_000),
        _log_scale(_number(budget.get("remaining_latency_ms"), "remaining_latency_ms"), 3_600_000),
        _log_scale(_number(budget.get("remaining_cost", 0.0), "remaining_cost"), 1_000),
        _ratio(_integer(budget.get("remaining_parallel_slots"), "remaining_parallel_slots", maximum=16), 16),
    ))

    action_id = candidate.get("action_id")
    _identifier(action_id, "candidate.action_id")
    kind = _choice(candidate.get("kind"), "candidate.kind", ACTION_KINDS)
    required_by_kind = {
        "invoke_agent": ("agent_id", "capability_id", "input_ref_id", "output_contract_id"),
        "retrieve_memory": ("memory_query_ref_id", "scope_ids"),
        "verify": ("evidence_ref_ids", "verification_contract_id"),
        "ask_user": ("question_id", "response_contract_id", "presentation_ref_id"),
        "emit_progress": ("milestone_id", "presentation_ref_id"),
        "wait": ("wait_reason",),
        "finish": ("response_ref_id",),
        "block": ("block_reason",),
    }
    if any(key not in candidate for key in required_by_kind[kind]):
        raise ValueError(f"candidate.{kind} is missing contract-required fields")
    for key in (
        "agent_id", "capability_id", "input_ref_id", "output_contract_id", "memory_query_ref_id",
        "verification_contract_id", "question_id", "response_contract_id", "presentation_ref_id",
        "milestone_id", "response_ref_id", "effect_class",
    ):
        if key in candidate:
            _identifier(candidate[key], f"candidate.{key}")
    for key in ("scope_ids", "evidence_ref_ids"):
        if key in candidate:
            identifiers = _list(candidate[key], f"candidate.{key}")
            if key == "scope_ids" and not identifiers:
                raise ValueError("candidate.scope_ids cannot be empty")
            for index, identifier in enumerate(identifiers):
                _identifier(identifier, f"candidate.{key}[{index}]")
    if "wait_reason" in candidate and candidate["wait_reason"] not in {
        "agent_busy", "host_event_pending", "user_response_pending", "provider_retry",
    }:
        raise ValueError("candidate.wait_reason is unsupported")
    if "block_reason" in candidate and candidate["block_reason"] not in {
        "policy_blocked", "no_safe_capability", "invalid_state",
    }:
        raise ValueError("candidate.block_reason is unsupported")
    values.extend(_one_hot(kind, ACTION_KINDS))
    candidate_agent_id = candidate.get("agent_id")
    profile = agents_by_id.get(candidate_agent_id) if isinstance(candidate_agent_id, str) else None
    profile = profile or {}
    candidate_capability = candidate.get("capability_id")
    candidate_capabilities = [candidate_capability] if isinstance(candidate_capability, str) else []
    effect_class = candidate.get("effect_class")
    effect_classes = [effect_class] if isinstance(effect_class, str) else []
    profile_capabilities = _list(profile.get("capability_ids", []), "candidate agent capability_ids") if profile else []
    values.extend(_stable_id_hash(candidate_capabilities, "candidate.capability_id", CAPABILITY_HASH_BUCKETS))
    values.extend(_stable_id_hash(effect_classes, "candidate.effect_class", EFFECT_HASH_BUCKETS))
    values.extend(_stable_id_hash(profile_capabilities, "agent.capability_ids", CAPABILITY_HASH_BUCKETS))
    candidate_capability_match = bool(candidate_capability and candidate_capability in required_capabilities)
    candidate_effect_match = bool(effect_class and effect_class in allowed_effects)
    profile_capability_match = bool(candidate_capability and candidate_capability in profile_capabilities)
    values.extend((
        float(candidate_capability_match),
        float(candidate_effect_match),
        float(profile_capability_match),
    ))
    profile_availability = profile.get("availability")
    profile_privacy = profile.get("privacy_tier")
    if profile:
        profile_availability = _choice(profile_availability, "candidate agent availability", AVAILABILITIES)
        profile_privacy = _choice(profile_privacy, "candidate agent privacy tier", PRIVACY_TIERS)
    values.extend((
        _log_scale(float(_integer(candidate.get("estimated_latency_ms"), "estimated_latency_ms")), 3_600_000),
        _log_scale(float(_integer(candidate.get("estimated_output_tokens"), "estimated_output_tokens")), 1_000_000),
        _log_scale(_number(candidate.get("estimated_cost", 0.0), "estimated_cost"), 1_000),
        float(_boolean(candidate.get("requires_remote_processing"), "requires_remote_processing")),
        float(_boolean(candidate.get("requires_host_approval"), "requires_host_approval")),
        float(bool(profile)),
        *(_one_hot(profile_availability, AVAILABILITIES) if profile else [0.0] * len(AVAILABILITIES)),
        *(_one_hot(profile_privacy, PRIVACY_TIERS) if profile else [0.0] * len(PRIVACY_TIERS)),
        _number(profile.get("observed_success_rate", 0.0), "candidate agent observed_success_rate", maximum=1.0),
        _log_scale(float(_integer(profile.get("observation_count", 0), "candidate agent observation_count")), 1_000_000),
        _log_scale(float(_integer(profile.get("latency_p50_ms", 0), "candidate agent latency_p50_ms")), 3_600_000),
        _log_scale(_number(profile.get("cost_per_1k_output_tokens", 0.0), "candidate agent cost_per_1k_output_tokens"), 1_000),
    ))

    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 1 or result.size != len(FEATURE_NAMES) or not np.isfinite(result).all():
        raise AssertionError("feature encoder emitted an invalid vector")
    return result
