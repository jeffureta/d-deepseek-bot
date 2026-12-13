"""Strict DeepSeek model policy enforcement and deterministic Groq model ranking."""

from __future__ import annotations

import re
from typing import Any

from dctl import CostPolicyBlockedError

_PARAM_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)b\b", re.IGNORECASE)
_FALLBACK_REASONING_MARKERS = ("qwen3", "gpt-oss", "reasoning", "r1")


class GroqModelGuard:
    """Enforces DeepSeek-only models on Groq by default, with opt-in reasoning fallback."""

    @staticmethod
    def is_deepseek_model(model_id: str) -> bool:
        return "deepseek" in (model_id or "").strip().lower()

    @staticmethod
    def is_fallback_reasoning_model(model_id: str) -> bool:
        mid = (model_id or "").strip().lower()
        return any(marker in mid for marker in _FALLBACK_REASONING_MARKERS)

    @classmethod
    def validate_model_id(
        cls, model_id: str, *, allow_fallback_reasoning: bool = False
    ) -> str:
        """Validate that model_id is a DeepSeek model (or Groq reasoning model if opted in)."""
        cleaned = (model_id or "").strip()
        if not cleaned:
            raise CostPolicyBlockedError(
                "Blocked empty model ID: only DeepSeek models are permitted by default.",
                details={"model": cleaned, "allow_fallback_reasoning": allow_fallback_reasoning},
            )
        if cls.is_deepseek_model(cleaned):
            return cleaned
        if allow_fallback_reasoning and cls.is_fallback_reasoning_model(cleaned):
            return cleaned
        raise CostPolicyBlockedError(
            f"Blocked model '{cleaned}': only DeepSeek models are permitted on Groq "
            "(use --fallback-groq-reasoning for other Groq reasoning models).",
            details={"model": cleaned, "allow_fallback_reasoning": allow_fallback_reasoning},
        )

    @staticmethod
    def _rank_key(entry: dict[str, Any]) -> tuple[int, int, str]:
        mid = str(entry.get("id", "")).lower()
        size_match = _PARAM_SIZE_RE.search(mid)
        param_size = int(float(size_match.group(1))) if size_match else 0
        ctx = int(entry.get("context_window") or entry.get("context_length") or 0)
        return (-param_size, -ctx, mid)

    @classmethod
    def rank_deepseek_models(cls, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to active DeepSeek models on Groq and rank deterministically."""
        valid = [
            m
            for m in models
            if m.get("active", True) is not False and cls.is_deepseek_model(str(m.get("id", "")))
        ]
        return sorted(valid, key=cls._rank_key)

    @classmethod
    def rank_fallback_reasoning_models(cls, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to active non-DeepSeek Groq reasoning models and rank deterministically."""
        valid = [
            m
            for m in models
            if m.get("active", True) is not False
            and not cls.is_deepseek_model(str(m.get("id", "")))
            and cls.is_fallback_reasoning_model(str(m.get("id", "")))
        ]
        return sorted(valid, key=cls._rank_key)
