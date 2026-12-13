"""Tests for dctl.openrouter (catalog cache, fail-closed policy, rotation, mock)."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from dctl import (
    AuthMissingError,
    CostPolicyBlockedError,
    ModelUnavailableError,
    RateLimitedError,
)
from dctl.openrouter import OpenRouterClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _http_error(code: int, body: str = "") -> HTTPError:
    return HTTPError(
        url="https://openrouter.ai/api/v1/chat/completions",
        code=code,
        msg=f"HTTP {code}",
        hdrs=None,
        fp=io.BytesIO(body.encode("utf-8")),
    )


class TestOpenRouterClient(unittest.TestCase):
    def test_mock_mode_is_offline_and_deterministic(self) -> None:
        client = OpenRouterClient(api_key=None)
        res = client.chat_completion("Explain binary search", mock=True)
        self.assertTrue(res["mock"])
        self.assertEqual(res["model"], "deepseek/deepseek-r1:free")
        self.assertIn("binary search", res["answer"].lower())
        self.assertIsNotNone(res["reasoning"])

    def test_catalog_cache_hit_and_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "catalog_cache.json"
            calls = 0

            def opener(req, timeout=45.0):
                nonlocal calls
                calls += 1
                return _FakeHTTPResponse(
                    {
                        "data": [
                            {
                                "id": "deepseek/deepseek-r1:free",
                                "context_length": 163840,
                                "pricing": {"prompt": "0", "completion": "0"},
                            }
                        ]
                    }
                )

            client = OpenRouterClient(api_key="sk-test", cache_path=cache_path, opener=opener)
            models1, from_cache1 = client.fetch_catalog()
            self.assertFalse(from_cache1)
            self.assertEqual(len(models1), 1)
            self.assertEqual(calls, 1)

            models2, from_cache2 = client.fetch_catalog()
            self.assertTrue(from_cache2)
            self.assertEqual(len(models2), 1)
            self.assertEqual(calls, 1)

    def test_fail_closed_when_no_deepseek_free_and_opt_in_router(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "catalog_cache.json"
            opener = lambda req, timeout=45.0: _FakeHTTPResponse(
                {"data": [{"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}}]}
            )
            client = OpenRouterClient(api_key="sk-test", cache_path=cache_path, opener=opener)

            with self.assertRaises(ModelUnavailableError):
                client.resolve_candidates(allow_free_router=False)

            candidates = client.resolve_candidates(allow_free_router=True)
            self.assertEqual(candidates, ["openrouter/free"])

    def test_chat_completion_requires_key_when_not_mock(self) -> None:
        client = OpenRouterClient(api_key=None)
        with self.assertRaises(AuthMissingError):
            client.chat_completion("hi", mock=False)

    def test_402_maps_to_cost_policy_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "catalog_cache.json"

            def opener(req, timeout=45.0):
                if "/models" in req.full_url:
                    return _FakeHTTPResponse(
                        {"data": [{"id": "deepseek/deepseek-r1:free", "pricing": {"prompt": "0"}}]}
                    )
                raise _http_error(402, "insufficient credits")

            client = OpenRouterClient(
                api_key="sk-test", cache_path=cache_path, opener=opener, sleep_fn=lambda _: None
            )
            with self.assertRaises(CostPolicyBlockedError):
                client.chat_completion("hi")

    def test_429_rotates_and_raises_rate_limited_when_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "catalog_cache.json"
            attempted_models: list[str] = []

            def opener(req, timeout=45.0):
                if "/models" in req.full_url:
                    return _FakeHTTPResponse(
                        {
                            "data": [
                                {"id": "deepseek/deepseek-r1:free", "pricing": {"prompt": "0"}},
                                {"id": "tngtech/deepseek-r1t2-chimera:free", "pricing": {"prompt": "0"}},
                            ]
                        }
                    )
                body = json.loads(req.data.decode("utf-8"))
                attempted_models.append(body["model"])
                raise _http_error(429, "rate limited")

            client = OpenRouterClient(
                api_key="sk-test", cache_path=cache_path, opener=opener, sleep_fn=lambda _: None
            )
            with self.assertRaises(RateLimitedError):
                client.chat_completion("hi")
            self.assertIn("deepseek/deepseek-r1:free", attempted_models)
            self.assertIn("tngtech/deepseek-r1t2-chimera:free", attempted_models)

    def test_chat_completion_extracts_reasoning_and_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "catalog_cache.json"

            def opener(req, timeout=45.0):
                if "/models" in req.full_url:
                    return _FakeHTTPResponse(
                        {"data": [{"id": "deepseek/deepseek-r1:free", "pricing": {"prompt": "0"}}]}
                    )
                return _FakeHTTPResponse(
                    {
                        "model": "deepseek/deepseek-r1:free",
                        "choices": [
                            {
                                "message": {
                                    "content": "<think>Check base case.</think>\nUse binary search.",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                )

            client = OpenRouterClient(api_key="sk-test", cache_path=cache_path, opener=opener)
            res = client.chat_completion("Explain binary search")
            self.assertEqual(res["answer"], "Use binary search.")
            self.assertEqual(res["reasoning"], "Check base case.")
            self.assertEqual(res["model"], "deepseek/deepseek-r1:free")


if __name__ == "__main__":
    unittest.main()
