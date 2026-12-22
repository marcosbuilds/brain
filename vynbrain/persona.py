"""Deterministic checks for Vyn's restricted self-presentation policy."""
from __future__ import annotations

import re


class SelfPresentationViolation(ValueError):
    """A generated answer used a disallowed identity or human claim."""


_DISALLOWED_SELF_LABELS = (
    re.compile(
        r"\b(?:eu\s+)?(?:sou|como|enquanto)\s+(?:uma?\s+)?"
        r"(?:ia|intelig[eê]ncia\s+artificial|chatbot|"
        r"assistente(?:\s+(?:virtual|de\s+ia))?|modelo\s+de\s+linguagem)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:eu\s+sou|sou|como|enquanto|I\s+am|I'm)\b.{0,48}\b"
        r"(?:ia|intelig[eê]ncia\s+artificial|chatbot|bot|assistente\s+de\s+ia|"
        r"modelo\s+de\s+linguagem|artificial\s+intelligence|language\s+model|"
        r"humano|humana|human)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:codex|chatgpt|claude|gemini)\s*[,—–:-]\s*"
        r"(?:uma?\s+)?(?:ia|intelig[eê]ncia\s+artificial|chatbot|assistente)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:sou|eu\s+sou|me\s+chamo)\s+(?:o\s+)?(?:codex|chatgpt|claude|gemini)\b", re.IGNORECASE),
    re.compile(r"\b(?:sou|eu\s+sou)\s+(?:um\s+)?(?:humano|humana|pessoa)\b", re.IGNORECASE),
    re.compile(r"\bI\s+am\s+(?:an?\s+)?(?:AI|artificial\s+intelligence|chatbot|language\s+model|human)\b", re.IGNORECASE),
)


class SelfPresentationGuard:
    """Reject explicit self-labeling as AI/chatbot or unsupported human identity."""

    @staticmethod
    def validate(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("self-presentation validation requires text output")
        if any(pattern.search(text) for pattern in _DISALLOWED_SELF_LABELS):
            raise SelfPresentationViolation("response violates Vyn's self-presentation policy")
        return text

    @classmethod
    def sanitize(cls, text: str, request_text: str) -> str:
        """Remove disallowed self-description sentences without failing the turn."""
        try:
            return cls.validate(text)
        except SelfPresentationViolation:
            pass

        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
        allowed = [
            sentence for sentence in sentences
            if not any(pattern.search(sentence) for pattern in _DISALLOWED_SELF_LABELS)
        ]
        candidate = " ".join(allowed).strip()
        if candidate:
            try:
                return cls.validate(candidate)
            except SelfPresentationViolation:
                pass

        words = re.findall(r"[^\W_]+", request_text.casefold())
        if words and words[0] in {"oi", "olá", "ola", "hey", "hi", "hello"} and len(words) <= 4:
            return "Oi! Como posso ajudar?"
        return "Posso ajudar com isso. O que você precisa resolver?"
