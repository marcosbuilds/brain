"""Versioned universal response policy, kept outside the identity graph."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


BEHAVIOR_SCHEMA = "brain-behavior-policy-v1"
_COMPONENT_IDS = frozenset({
    "answer_first", "evidence_over_rhetoric", "specificity", "adaptive_structure",
    "nonformulaic_prose", "honest_uncertainty", "no_redundant_questions",
    "scoped_permission_reuse", "owner_bound_style_learning",
})


@dataclass(frozen=True)
class BehaviorComponent:
    id: str
    rule: str
    evidence: tuple[str, ...]


class BehaviorPolicy:
    """Immutable, source-linked behavior components loaded from a reviewed manifest."""

    def __init__(self, path: str | Path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("behavior policy manifest cannot be read") from exc
        if (not isinstance(data, dict) or data.get("schema") != BEHAVIOR_SCHEMA
                or type(data.get("version")) is not int or data["version"] < 1):
            raise ValueError("unsupported behavior policy manifest")
        components = []
        for item in data.get("components", []):
            if (not isinstance(item, dict) or set(item) != {"id", "rule", "evidence"}
                    or item["id"] not in _COMPONENT_IDS or not isinstance(item["rule"], str)
                    or not item["rule"].strip() or not isinstance(item["evidence"], list)
                    or any(not isinstance(ref, str) or not ref.strip() for ref in item["evidence"])):
                raise ValueError("invalid behavior component")
            components.append(BehaviorComponent(item["id"], item["rule"], tuple(item["evidence"])))
        if {item.id for item in components} != _COMPONENT_IDS or len(components) != len(_COMPONENT_IDS):
            raise ValueError("behavior manifest must define the complete reviewed component set")
        self.version = data["version"]
        self.components = tuple(components)

    @classmethod
    def workspace_default(cls) -> "BehaviorPolicy":
        path = Path(__file__).resolve().parents[1] / "data" / "universal" / "behavior-v1.json"
        return cls(path)

    def to_context(self) -> str:
        payload = {
            "namespace": "universal_behavior_policy_read_only",
            "version": self.version,
            "components": [{"id": item.id, "rule": item.rule} for item in self.components],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
