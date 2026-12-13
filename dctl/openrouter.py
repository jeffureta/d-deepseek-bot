"""OpenRouter API client with 15m catalog cache, ZeroCostGuard, and model rotation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dctl import (
    AuthMissingError,
    CostPolicyBlockedError,
    ModelUnavailableError,
    NetworkError,
    RateLimitedError,
)
from dctl.config import get_catalog_cache_path
from dctl.guard import FREE_ROUTER_MODEL, ZeroCostGuard
from dctl.reasoning import extract_reasoning_and_answer
from dctl.web_lookup import SearchResult, format_grounding_context

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = (
    "You are D, a crisp reasoning and technical/coding assistant. "
    "Lead with a direct, accurate answer or solution, followed by concise steps, "
    "code, or trade-offs only when helpful. Cite provided web URLs inline when using web grounding."
)


class OpenRouterClient:
    """Strictly $0 OpenRouter client for DeepSeek :free models."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        cache_path: Path | None = None,
        ttl_seconds: int = 900,
        timeout: float = 45.0,
        opener: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.cache_path = cache_path or get_catalog_cache_path()
        self.ttl_seconds = ttl_seconds
        self.timeout = timeout
        self._opener = opener or urlopen
        self._sleep = sleep_fn

    def _request_json(
        self,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        req_headers = {
            "Accept": "application/json",
            "HTTP-Referer": "https://github.com/jeffureta/d-deepseek-bot",
            "X-Title": "D (dctl)",
        }
        if headers:
            req_headers.update(headers)
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req_headers["Content-Type"] = "application/json"

        req = Request(url, data=data, headers=req_headers, method="POST" if data else "GET")
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in (402, 403):
                raise CostPolicyBlockedError(
                    f"OpenRouter rejected request (HTTP {exc.code}): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            if exc.code == 429:
                raise RateLimitedError(
                    f"OpenRouter rate limit (HTTP 429): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            if exc.code in (404, 503):
                raise ModelUnavailableError(
                    f"OpenRouter model unavailable (HTTP {exc.code}): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            raise NetworkError(
                f"OpenRouter HTTP {exc.code}: {body or exc.reason}",
                details={"status": exc.code},
            ) from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise NetworkError(f"OpenRouter network error: {exc}") from exc

    def fetch_catalog(self, *, refresh: bool = False) -> tuple[list[dict[str, Any]], bool]:
        """Fetch OpenRouter model catalog with local 15m TTL cache."""
        now = time.time()
        if not refresh and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                fetched_at = float(cached.get("fetched_at", 0))
                if now - fetched_at < self.ttl_seconds and isinstance(cached.get("data"), list):
                    return cached["data"], True
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

        data = self._request_json(OPENROUTER_MODELS_URL)
        models = data.get("data", [])
        if not isinstance(models, list):
            models = []

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps({"fetched_at": now, "data": models}),
            encoding="utf-8",
        )
        return models, False

    def list_deepseek_free_models(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        models, _ = self.fetch_catalog(refresh=refresh)
        return ZeroCostGuard.rank_deepseek_free_models(models)

    def resolve_candidates(
        self,
        *,
        explicit_model: str | None = None,
        allow_free_router: bool = False,
        refresh: bool = False,
    ) -> list[str]:
        """Resolve validated $0 candidate model IDs, failing closed by default."""
        if explicit_model:
            validated = ZeroCostGuard.validate_model_id(
                explicit_model, allow_free_router=allow_free_router
            )
            return [validated]

        ranked = self.list_deepseek_free_models(refresh=refresh)
        if ranked:
            return [str(m["id"]) for m in ranked]

        if allow_free_router:
            return [FREE_ROUTER_MODEL]

        raise ModelUnavailableError(
            "No live 'deepseek/*:free' or 'tngtech/deepseek-*:free' model is currently listed on "
            "OpenRouter. Pass --fallback-free-router to opt into $0 'openrouter/free', or use --mock.",
            details={"allow_free_router": False},
        )

    def chat_completion(
        self,
        prompt: str,
        *,
        explicit_model: str | None = None,
        allow_free_router: bool = False,
        history: list[dict[str, Any]] | None = None,
        web_results: list[SearchResult] | None = None,
        mock: bool = False,
    ) -> dict[str, Any]:
        """Execute a $0 chat completion with DeepSeek reasoning extraction."""
        if mock:
            return {
                "answer": f"[MOCK] Direct technical answer for: {prompt}",
                "reasoning": f"[MOCK] Analyzed '{prompt}' offline with zero network or token cost.",
                "model": explicit_model or "deepseek/deepseek-r1:free",
                "mock": True,
                "used_free_router_fallback": False,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        if not self.api_key:
            raise AuthMissingError(
                "OpenRouter API key not found. Set OPENROUTER_API_KEY or run 'dctl auth set'."
            )

        candidates = self.resolve_candidates(
            explicit_model=explicit_model, allow_free_router=allow_free_router
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if web_results:
            grounding = format_grounding_context(web_results)
            if grounding:
                messages.append({"role": "system", "content": grounding})
        for turn in history or []:
            role = str(turn.get("role", "user"))
            content = str(turn.get("content", ""))
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})

        last_rate_err: RateLimitedError | None = None
        last_unavail_err: ModelUnavailableError | None = None

        for model_id in candidates:
            for attempt in range(2):
                try:
                    resp = self._request_json(
                        OPENROUTER_CHAT_URL,
                        payload={"model": model_id, "messages": messages},
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                    choices = resp.get("choices") or []
                    msg = choices[0].get("message", {}) if choices else {}
                    parsed = extract_reasoning_and_answer(
                        msg.get("content"),
                        reasoning_field=msg.get("reasoning") or msg.get("reasoning_content"),
                    )
                    used_model = str(resp.get("model") or model_id)
                    return {
                        "answer": parsed.answer,
                        "reasoning": parsed.reasoning,
                        "model": used_model,
                        "mock": False,
                        "used_free_router_fallback": model_id == FREE_ROUTER_MODEL,
                        "usage": resp.get("usage") or {},
                    }
                except RateLimitedError as exc:
                    last_rate_err = exc
                    if attempt == 0:
                        self._sleep(0.5)
                        continue
                    break
                except ModelUnavailableError as exc:
                    last_unavail_err = exc
                    break

        if last_rate_err is not None:
            raise last_rate_err
        if last_unavail_err is not None:
            raise last_unavail_err
        raise ModelUnavailableError("No candidate models succeeded.")
