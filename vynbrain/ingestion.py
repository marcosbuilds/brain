"""Typed, provenance-bearing conversation ingestion candidates.

The parser currently wraps the conservative non-generative cue extractor. It
does not claim broad entity/event coverage and never promotes candidates into
confirmed personal facts.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

from .clock import instant
from .perception import RuleCueExtractor, TurnPerception


PARSER_VERSION = "rule-cues-v1"
_OWNER = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")


@dataclass(frozen=True)
class SourceProvenance:
    owner: str
    source_id: str
    observed_at: str
    content_hash: str
    parser_version: str
    evidence_ref: str


@dataclass(frozen=True)
class IngestionCandidate:
    kind: str
    subject: str
    predicate: str
    object: str
    confidence: float
    evidence_ref: str
    status: str = "candidate"


@dataclass(frozen=True)
class IngestionBatch:
    provenance: SourceProvenance
    candidates: tuple[IngestionCandidate, ...]
    perception: TurnPerception


class ConversationIngestor:
    """Convert one transient user message into typed candidates and a source hash."""

    def __init__(self, extractor: RuleCueExtractor | None = None) -> None:
        self.extractor = extractor or RuleCueExtractor()

    def ingest(self, owner: str, text: str, observed_at: str) -> IngestionBatch:
        if not isinstance(owner, str) or not _OWNER.fullmatch(owner):
            raise ValueError("owner must be an opaque identifier")
        if not isinstance(text, str) or not text.strip() or len(text) > 100_000:
            raise ValueError("message must be non-empty text up to 100,000 characters")
        timestamp = instant(observed_at)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        message_fingerprint = hashlib.sha256(
            f"{owner}|{timestamp}|{content_hash}|{PARSER_VERSION}".encode("utf-8")
        ).hexdigest()[:24]
        evidence_ref = f"src.turn.{message_fingerprint}"
        provenance = SourceProvenance(
            owner=owner,
            source_id=f"message.{message_fingerprint}",
            observed_at=timestamp,
            content_hash=content_hash,
            parser_version=PARSER_VERSION,
            evidence_ref=evidence_ref,
        )
        perception = self.extractor.perceive(text, role="user")
        candidates = [
            IngestionCandidate(
                "profile", signal.concept_id, signal.predicate, signal.value_id,
                signal.confidence, evidence_ref,
            )
            for signal in perception.profile_signals
        ]
        candidates.extend(
            IngestionCandidate("turn_state", "user.current_state", "in_state", state,
                               0.82, evidence_ref, status="ephemeral")
            for state in perception.current_states
        )
        candidates.extend(
            IngestionCandidate("task_intent", "user.current_task", "about", task,
                               0.75, evidence_ref, status="turn_local")
            for task in perception.task_areas
        )
        return IngestionBatch(provenance, tuple(candidates), perception)
