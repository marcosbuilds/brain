"""Bounded solution planning from structured context, without hidden reasoning traces."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .clock import instant


_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")
_REUSABLE_ACTIONS = frozenset({"memory_read", "external_model", "file_read", "file_write"})


@dataclass(frozen=True)
class KnownSlot:
    id: str
    evidence_ref: str

    def __post_init__(self):
        if not _ID.fullmatch(self.id) or not _ID.fullmatch(self.evidence_ref):
            raise ValueError("known slots require opaque IDs and evidence references")


@dataclass(frozen=True)
class RequiredSlot:
    id: str
    essential: bool

    def __post_init__(self):
        if not _ID.fullmatch(self.id) or type(self.essential) is not bool:
            raise ValueError("invalid required slot")


@dataclass(frozen=True)
class PermissionGrant:
    owner: str
    action: str
    resource: str
    purpose: str
    granted_at: str
    expires_at: str | None = None

    def __post_init__(self):
        for field in (self.owner, self.action, self.resource, self.purpose):
            if not _ID.fullmatch(field):
                raise ValueError("permission grants require exact opaque scope fields")
        object.__setattr__(self, "granted_at", instant(self.granted_at))
        if self.expires_at is not None:
            object.__setattr__(self, "expires_at", instant(self.expires_at))
            if self.expires_at <= self.granted_at:
                raise ValueError("permission grant expiry must follow its grant time")

    def matches(self, *, owner: str, action: str, resource: str, purpose: str, at: str) -> bool:
        now = instant(at)
        return (
            action in _REUSABLE_ACTIONS
            and self.owner == owner and self.action == action
            and self.resource == resource and self.purpose == purpose
            and self.granted_at <= now
            and (self.expires_at is None or now < self.expires_at)
        )


@dataclass(frozen=True)
class SessionLedger:
    known_slots: tuple[KnownSlot, ...] = ()
    required_slots: tuple[RequiredSlot, ...] = ()
    previously_asked: tuple[str, ...] = ()
    grants: tuple[PermissionGrant, ...] = ()

    def __post_init__(self):
        if any(type(items) is not tuple for items in (
            self.known_slots, self.required_slots, self.previously_asked, self.grants,
        )):
            raise ValueError("session ledger collections must be immutable tuples")
        if (any(not isinstance(item, KnownSlot) for item in self.known_slots)
                or any(not isinstance(item, RequiredSlot) for item in self.required_slots)
                or any(not isinstance(item, PermissionGrant) for item in self.grants)):
            raise ValueError("session ledger contains an invalid record type")
        if any(not isinstance(item, str) for item in self.previously_asked):
            raise ValueError("previous question IDs must be strings")
        if len({item.id for item in self.known_slots}) != len(self.known_slots):
            raise ValueError("known slot IDs must be unique")
        if len({item.id for item in self.required_slots}) != len(self.required_slots):
            raise ValueError("required slot IDs must be unique")
        if any(not _ID.fullmatch(item) for item in self.previously_asked):
            raise ValueError("previous question IDs must be opaque")


@dataclass(frozen=True)
class SolutionPlan:
    task_areas: tuple[str, ...]
    known_evidence: tuple[tuple[str, str], ...]
    unresolved_slots: tuple[str, ...]
    essential_unknown_slot: str | None
    authorization_reused: bool
    planned_checks: tuple[str, ...]

    def to_dict(self):
        return {
            "goal_areas": list(self.task_areas),
            "known_evidence": [list(item) for item in self.known_evidence],
            "unresolved_slots": list(self.unresolved_slots),
            "essential_unknown_slot": self.essential_unknown_slot,
            "exact_scope_grant_reused": self.authorization_reused,
            "planned_checks": list(self.planned_checks),
        }


def plan_solution(*, owner: str, task_areas: tuple[str, ...], at: str,
                  ledger: SessionLedger = SessionLedger(),
                  requested_action: str | None = None, resource: str | None = None,
                  purpose: str | None = None) -> SolutionPlan:
    """Resolve known facts, one missing essential slot, and exact-scope grants."""
    timestamp = instant(at)
    known = {slot.id: slot.evidence_ref for slot in ledger.known_slots}
    unresolved = tuple(sorted(slot.id for slot in ledger.required_slots if slot.id not in known))
    unknown = next((slot.id for slot in ledger.required_slots
                if slot.essential and slot.id in unresolved
                and slot.id not in ledger.previously_asked), None)
    grant_reused = False
    if requested_action and resource and purpose:
        grant_reused = any(grant.matches(
            owner=owner, action=requested_action, resource=resource,
            purpose=purpose, at=timestamp,
        ) for grant in ledger.grants)
    return SolutionPlan(
        tuple(sorted(set(task_areas))), tuple(sorted(known.items())), unresolved,
        unknown, grant_reused,
        ("owner_scope", "evidence_support", "task_completion", "authorization_scope"),
    )
