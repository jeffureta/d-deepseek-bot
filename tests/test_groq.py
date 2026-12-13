"""Offline mocked tests for dctl.groq (GroqClient)."""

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
from dctl.groq import GroqClient


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _http_err(code: int, body: str = "err") -> HTTPError:
    return HTTPError(
        url="https://api.groq.com/openai/v1/chat/completions",
        code=code,
        msg="err",
        hdrs={},  # type: ignore[arg-type]
        fp=io.BytesIO(body.encode("utf-8")),
    )


class TestGroqClient(unittest.TestCase):
    def test_mock_mode_never_calls_network(self) -> None:
        def boom(*args: object, **kwargs: object) -> None:
            raise AssertionError("network must not be called in --mock mode")

        client = GroqClient(opener=boom)
        res = client.chat_completion("Explain BFS", mock=True)
        self.assertTrue(res["mock"])
        self.assertEqual(res["provider"], "groq")
        self.assertEqual(res["model"], "deepseek-r1-distill-llama-70b")
        self.assertIn("[MOCK]", res["answer"])

    def test_catalog_cache_ttl_hit_and_auth_header(self) -> None:
        calls = {"count": 0, "auth": None}

        def opener(req, timeout=45.0):  # type: ignore[no-untyped-def]
            calls["count"] += 1
            calls["auth"] = req.get_header("Authorization")
            return _FakeResp(
                {
                    "data": [
                        {
                            "id": "deepseek-r1-distill-llama-70b",
                            "active": True,
                            "context_window": 131072,
                        }
                    ]
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "groq_catalog_cache.json"
            client = GroqClient(api_key="gsk_test", cache_path=cache, ttl_seconds=900, opener=opener)

            models1, cached1 = client.fetch_catalog()
            self.assertFalse(cached1)
            self.assertEqual(len(models1), 1)
            self.assertEqual(calls["auth"], "Bearer gsk_test")

            models2, cached2 = client.fetch_catalog()
            self.assertTrue(cached2)
            self.assertEqual(len(models2), 1)
            self.assertEqual(calls["count"], 1)

    def test_resolve_candidates_fails_closed_when_no_deepseek_live(self) -> None:
        def opener(req, timeout=45.0):  # type: ignore[no-untyped-def]
            return _FakeResp(
                {"data": [{"id": "qwen/qwen3-32b", "active": True, "context_window": 131072}]}
            )

        with tempfile.TemporaryDirectory() as tmp:
            client = GroqClient(
                api_key="gsk_test", cache_path=Path(tmp) / "c.json", opener=opener
            )
            with self.assertRaises(ModelUnavailableError):
                client.resolve_candidates()

            candidates = client.resolve_candidates(allow_fallback_reasoning=True)
            self.assertEqual(candidates, ["qwen/qwen3-32b"])

    def test_chat_completion_extracts_think_and_rotates_on_429(self) -> None:
        seen_models: list[str] = []

        def opener(req, timeout=45.0):  # type: ignore[no-untyped-def]
            if req.full_url.endswith("/models"):
                return _FakeResp(
                    {
                        "data": [
                            {
                                "id": "deepseek-r1-distill-llama-70b",
                                "active": True,
                                "context_window": 131072,
                            },
                            {
                                "id": "deepseek-r1-distill-qwen-32b",
                                "active": True,
                                "context_window": 131072,
                            },
                        ]
                    }
                )
            payload = json.loads(req.data.decode("utf-8"))
            seen_models.append(payload["model"])
            if payload["model"] == "deepseek-r1-distill-llama-70b":
                raise _http_err(429, "rate limit")
            return _FakeResp(
                {
                    "model": "deepseek-r1-distill-qwen-32b",
                    "choices": [
                        {
                            "message": {
                                "content": "<think>check steps</think>\nFinal answer: 42"
                            }
                        }
                    ],
                    "usage": {"total_tokens": 12},
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            client = GroqClient(
                api_key="gsk_test",
                cache_path=Path(tmp) / "c.json",
                opener=opener,
                sleep_fn=lambda _: None,
            )
            res = client.chat_completion("What is the answer?")
            self.assertEqual(res["answer"], "Final answer: 42")
            self.assertEqual(res["reasoning"], "check steps")
            self.assertEqual(res["model"], "deepseek-r1-distill-qwen-32b")
            self.assertEqual(res["provider"], "groq")
            self.assertFalse(res["used_fallback_reasoning"])
            self.assertEqual(
                seen_models,
                [
                    "deepseek-r1-distill-llama-70b",
                    "deepseek-r1-distill-llama-70b",
                    "deepseek-r1-distill-qwen-32b",
                ],
            )

    def test_http_401_maps_to_auth_missing_and_403_to_cost_policy_blocked(self) -> None:
        for code, exc_cls in ((401, AuthMissingError), (403, CostPolicyBlockedError)):
            with self.subTest(code=code):
                def opener(req, timeout=45.0, _code=code):  # type: ignore[no-untyped-def]
                    raise _http_err(_code, "denied")

                with tempfile.TemporaryDirectory() as tmp:
                    client = GroqClient(
                        api_key="gsk_test", cache_path=Path(tmp) / "c.json", opener=opener
                    )
                    with self.assertRaises(exc_cls):
                        client.chat_completion(
                            "hi", explicit_model="deepseek-r1-distill-llama-70b"
                        )

    def test_429_exhausted_raises_rate_limited(self) -> None:
        def opener(req, timeout=45.0):  # type: ignore[no-untyped-def]
            raise _http_err(429, "too many requests")

        with tempfile.TemporaryDirectory() as tmp:
            client = GroqClient(
                api_key="gsk_test",
                cache_path=Path(tmp) / "c.json",
                opener=opener,
                sleep_fn=lambda _: None,
            )
            with self.assertRaises(RateLimitedError):
                client.chat_completion("hi", explicit_model="deepseek-r1-distill-llama-70b")


if __name__ == "__main__":
    unittest.main()
