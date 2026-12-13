"""Tests for dctl.guard (GroqModelGuard)."""

import unittest

from dctl import CostPolicyBlockedError
from dctl.guard import GroqModelGuard


class TestGroqModelGuard(unittest.TestCase):
    def test_allows_deepseek_models_on_groq(self) -> None:
        self.assertEqual(
            GroqModelGuard.validate_model_id("deepseek-r1-distill-llama-70b"),
            "deepseek-r1-distill-llama-70b",
        )
        self.assertEqual(
            GroqModelGuard.validate_model_id("  deepseek-r1-distill-qwen-32b  "),
            "deepseek-r1-distill-qwen-32b",
        )

    def test_blocks_non_deepseek_models_by_default(self) -> None:
        for bad in (
            "",
            "   ",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "openai/gpt-oss-120b",
            "whisper-large-v3",
        ):
            with self.subTest(model=bad):
                with self.assertRaises(CostPolicyBlockedError):
                    GroqModelGuard.validate_model_id(bad)

    def test_fallback_reasoning_models_allowed_when_opted_in(self) -> None:
        for model in ("qwen/qwen3-32b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
            with self.subTest(model=model):
                self.assertEqual(
                    GroqModelGuard.validate_model_id(model, allow_fallback_reasoning=True),
                    model,
                )
        with self.assertRaises(CostPolicyBlockedError):
            GroqModelGuard.validate_model_id("whisper-large-v3", allow_fallback_reasoning=True)

    def test_rank_deepseek_models_deterministic(self) -> None:
        models = [
            {"id": "deepseek-r1-distill-qwen-32b", "active": True, "context_window": 131072},
            {"id": "deepseek-r1-distill-llama-8b", "active": True, "context_window": 131072},
            {"id": "deepseek-r1-distill-llama-70b", "active": True, "context_window": 131072},
            {"id": "deepseek-r1-distill-old", "active": False, "context_window": 131072},
            {"id": "llama-3.3-70b-versatile", "active": True, "context_window": 131072},
        ]
        ranked = GroqModelGuard.rank_deepseek_models(models)
        self.assertEqual(
            [m["id"] for m in ranked],
            [
                "deepseek-r1-distill-llama-70b",
                "deepseek-r1-distill-qwen-32b",
                "deepseek-r1-distill-llama-8b",
            ],
        )

    def test_rank_fallback_reasoning_models(self) -> None:
        models = [
            {"id": "deepseek-r1-distill-llama-70b", "active": True, "context_window": 131072},
            {"id": "openai/gpt-oss-20b", "active": True, "context_window": 131072},
            {"id": "openai/gpt-oss-120b", "active": True, "context_window": 131072},
            {"id": "qwen/qwen3-32b", "active": True, "context_window": 131072},
            {"id": "whisper-large-v3", "active": True, "context_window": 448},
        ]
        ranked = GroqModelGuard.rank_fallback_reasoning_models(models)
        self.assertEqual(
            [m["id"] for m in ranked],
            ["openai/gpt-oss-120b", "qwen/qwen3-32b", "openai/gpt-oss-20b"],
        )


if __name__ == "__main__":
    unittest.main()
