"""Groq API client with 15m catalog cache, GroqModelGuard, and model rotation."""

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
from dctl.guard import GroqModelGuard
from dctl.reasoning import extract_reasoning_and_answer
from dctl.web_lookup import SearchResult, format_grounding_context

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MOCK_MODEL = "deepseek-r1-distill-llama-70b"

SYSTEM_PROMPT = (
    "You are D, a crisp reasoning and technical/coding assistant. "
    "Lead with a direct, accurate answer or solution, followed by concise steps, "
    "code, or trade-offs only when helpful. Cite provided web URLs inline when using web grounding."
)


class GroqClient:
    """Groq OpenAI-compatible client for DeepSeek reasoning models."""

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
            "User-Agent": "dctl/2.0.0",
        }
        if self.api_key:
            req_headers["Authorization"] = f"Bearer {self.api_key}"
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
            if exc.code == 401:
                raise AuthMissingError(
                    f"Groq authentication failed (HTTP 401): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            if exc.code in (402, 403):
                raise CostPolicyBlockedError(
                    f"Groq rejected request (HTTP {exc.code}): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            if exc.code == 429:
                raise RateLimitedError(
                    f"Groq rate limit (HTTP 429): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            if exc.code in (404, 503):
                raise ModelUnavailableError(
                    f"Groq model unavailable (HTTP {exc.code}): {body or exc.reason}",
                    details={"status": exc.code},
                ) from exc
            raise NetworkError(
                f"Groq HTTP {exc.code}: {body or exc.reason}",
                details={"status": exc.code},
            ) from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise NetworkError(f"Groq network error: {exc}") from exc

    def fetch_catalog(self, *, refresh: bool = False) -> tuple[list[dict[str, Any]], bool]:
        """Fetch Groq model catalog with local 15m TTL cache."""
        now = time.time()
        if not refresh and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                fetched_at = float(cached.get("fetched_at", 0))
                if now - fetched_at < self.ttl_seconds and isinstance(cached.get("data"), list):
                    return cached["data"], True
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

        if not self.api_key:
            raise AuthMissingError(
                "Groq API key not found. Set GROQ_API_KEY or run 'dctl auth set'."
            )

        data = self._request_json(GROQ_MODELS_URL)
        models = data.get("data", [])
        if not isinstance(models, list):
            models = []

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps({"fetched_at": now, "data": models}),
            encoding="utf-8",
        )
        return models, False

    def list_deepseek_models(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        models, _ = self.fetch_catalog(refresh=refresh)
        return GroqModelGuard.rank_deepseek_models(models)

    def list_fallback_reasoning_models(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        models, _ = self.fetch_catalog(refresh=refresh)
        return GroqModelGuard.rank_fallback_reasoning_models(models)

    def resolve_candidates(
        self,
        *,
        explicit_model: str | None = None,
        allow_fallback_reasoning: bool = False,
        refresh: bool = False,
    ) -> list[str]:
        """Resolve validated Groq candidate model IDs, failing closed by default."""
        if explicit_model:
            validated = GroqModelGuard.validate_model_id(
                explicit_model, allow_fallback_reasoning=allow_fallback_reasoning
            )
            return [validated]

        ranked = self.list_deepseek_models(refresh=refresh)
        if ranked:
            return [str(m["id"]) for m in ranked]

        if allow_fallback_reasoning:
            fallback = self.list_fallback_reasoning_models(refresh=refresh)
            if fallback:
                return [str(m["id"]) for m in fallback]

        raise ModelUnavailableError(
            "No live DeepSeek model is currently listed on Groq. "
            "Pass --fallback-groq-reasoning to opt into other Groq reasoning models, or use --mock.",
            details={"allow_fallback_reasoning": allow_fallback_reasoning},
        )

    def chat_completion(
        self,
        prompt: str,
        *,
        explicit_model: str | None = None,
        allow_fallback_reasoning: bool = False,
        history: list[dict[str, Any]] | None = None,
        web_results: list[SearchResult] | None = None,
        mock: bool = False,
    ) -> dict[str, Any]:
        """Execute a Groq chat completion with DeepSeek reasoning extraction."""
        if mock:
            return {
                "answer": f"[MOCK] Direct technical answer for: {prompt}",
                "reasoning": f"[MOCK] Analyzed '{prompt}' offline with zero network or token cost.",
                "model": explicit_model or DEFAULT_MOCK_MODEL,
                "provider": "groq",
                "mock": True,
                "used_fallback_reasoning": False,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        if not self.api_key:
            raise AuthMissingError(
                "Groq API key not found. Set GROQ_API_KEY or run 'dctl auth set'."
            )

        candidates = self.resolve_candidates(
            explicit_model=explicit_model,
            allow_fallback_reasoning=allow_fallback_reasoning,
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
                        GROQ_CHAT_URL,
                        payload={"model": model_id, "messages": messages},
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
                        "provider": "groq",
                        "mock": False,
                        "used_fallback_reasoning": not GroqModelGuard.is_deepseek_model(model_id),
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
