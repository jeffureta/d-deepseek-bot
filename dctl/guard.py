"""Strict $0 DeepSeek :free policy enforcement and deterministic model ranking."""

from __future__ import annotations

import re
from typing import Any

from dctl import CostPolicyBlockedError

FREE_ROUTER_MODEL = "openrouter/free"
_ALLOWED_PREFIXES = ("deepseek/", "tngtech/deepseek-")
_PRICING_FIELDS = ("prompt", "completion", "request", "image")
_VERSION_RE = re.compile(r"v(\d+(?:\.\d+)?)", re.IGNORECASE)


class ZeroCostGuard:
    """Enforces that only $0 DeepSeek (:free) models (or opt-in openrouter/free) are used."""

    @staticmethod
    def validate_model_id(model_id: str, *, allow_free_router: bool = False) -> str:
        """Validate that model_id is a DeepSeek :free model (or openrouter/free if opted in)."""
        cleaned = (model_id or "").strip()
        if cleaned == FREE_ROUTER_MODEL and allow_free_router:
            return cleaned
        if not cleaned.startswith(_ALLOWED_PREFIXES) or not cleaned.endswith(":free"):
            raise CostPolicyBlockedError(
                f"Blocked model '{cleaned}': only 'deepseek/*:free' or 'tngtech/deepseek-*:free' "
                "models are permitted (use --fallback-free-router for openrouter/free).",
                details={"model": cleaned, "allow_free_router": allow_free_router},
            )
        return cleaned

    @staticmethod
    def validate_pricing(pricing: dict[str, Any] | None) -> None:
        """Verify all pricing fields in an OpenRouter model entry are zero."""
        if not pricing:
            return
        for field in _PRICING_FIELDS:
            if field not in pricing or pricing[field] is None:
                continue
            try:
                cost = float(pricing[field])
            except (TypeError, ValueError) as exc:
                raise CostPolicyBlockedError(
                    f"Blocked model with unparseable '{field}' pricing: {pricing[field]!r}",
                    details={"field": field, "value": pricing[field]},
                ) from exc
            if cost != 0.0:
                raise CostPolicyBlockedError(
                    f"Blocked non-zero '{field}' pricing ({cost}); strictly $0 only.",
                    details={"field": field, "cost": cost},
                )

    @classmethod
    def rank_deepseek_free_models(cls, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to valid DeepSeek :free models and rank by capability tier."""
        valid: list[dict[str, Any]] = []
        for entry in models:
            model_id = str(entry.get("id", ""))
            try:
                cls.validate_model_id(model_id, allow_free_router=False)
                cls.validate_pricing(entry.get("pricing"))
            except CostPolicyBlockedError:
                continue
            valid.append(entry)

        def _sort_key(entry: dict[str, Any]) -> tuple[int, int, float, int, str]:
            mid = str(entry.get("id", "")).lower()
            provider_tier = 0 if mid.startswith("deepseek/") else 1
            is_r1 = 1 if "r1" in mid else 0
            ver_match = _VERSION_RE.search(mid)
            version_num = float(ver_match.group(1)) if ver_match else (3.5 if is_r1 else 0.0)
            ctx = int(entry.get("context_length") or 0)
            return (provider_tier, -int(version_num >= 4.0), -version_num, -ctx, mid)

        return sorted(valid, key=_sort_key)
