"""Tests for dctl.guard (ZeroCostGuard)."""

import unittest

from dctl import CostPolicyBlockedError
from dctl.guard import FREE_ROUTER_MODEL, ZeroCostGuard


class TestZeroCostGuard(unittest.TestCase):
    def test_allows_deepseek_free_models(self) -> None:
        self.assertEqual(
            ZeroCostGuard.validate_model_id("deepseek/deepseek-r1:free"),
            "deepseek/deepseek-r1:free",
        )
        self.assertEqual(
            ZeroCostGuard.validate_model_id("  tngtech/deepseek-r1t2-chimera:free  "),
            "tngtech/deepseek-r1t2-chimera:free",
        )

    def test_blocks_paid_and_other_provider_models(self) -> None:
        for bad in (
            "",
            "   ",
            "deepseek/deepseek-v3.2",
            "deepseek/deepseek-r1-0528",
            "google/gemma-4-31b-it:free",
            "meta/muse-ember-1.1:free",
            "openai/gpt-4o",
        ):
            with self.subTest(model=bad):
                with self.assertRaises(CostPolicyBlockedError):
                    ZeroCostGuard.validate_model_id(bad)

    def test_free_router_blocked_by_default_and_allowed_when_opted_in(self) -> None:
        with self.assertRaises(CostPolicyBlockedError):
            ZeroCostGuard.validate_model_id(FREE_ROUTER_MODEL)
        self.assertEqual(
            ZeroCostGuard.validate_model_id(FREE_ROUTER_MODEL, allow_free_router=True),
            FREE_ROUTER_MODEL,
        )

    def test_validate_pricing_allows_zero_and_blocks_nonzero_or_invalid(self) -> None:
        ZeroCostGuard.validate_pricing({"prompt": "0", "completion": 0, "request": "0.0"})
        ZeroCostGuard.validate_pricing(None)

        for bad_pricing in (
            {"prompt": "0.0001", "completion": "0"},
            {"prompt": "0", "completion": 0.5},
            {"request": "0.01"},
            {"image": "invalid"},
        ):
            with self.subTest(pricing=bad_pricing):
                with self.assertRaises(CostPolicyBlockedError):
                    ZeroCostGuard.validate_pricing(bad_pricing)

    def test_rank_deepseek_free_models_deterministic(self) -> None:
        models = [
            {
                "id": "tngtech/deepseek-r1t2-chimera:free",
                "context_length": 163840,
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "deepseek/deepseek-v3-0324:free",
                "context_length": 163840,
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "deepseek/deepseek-r1:free",
                "context_length": 163840,
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "deepseek/deepseek-v4-flash:free",
                "context_length": 262144,
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "deepseek/deepseek-v3.2",  # paid -> excluded
                "context_length": 163840,
                "pricing": {"prompt": "0.27", "completion": "1.1"},
            },
            {
                "id": "google/gemma-4-31b-it:free",  # non-deepseek -> excluded
                "context_length": 131072,
                "pricing": {"prompt": "0", "completion": "0"},
            },
        ]
        ranked = ZeroCostGuard.rank_deepseek_free_models(models)
        ranked_ids = [m["id"] for m in ranked]
        self.assertEqual(
            ranked_ids,
            [
                "deepseek/deepseek-v4-flash:free",
                "deepseek/deepseek-r1:free",
                "deepseek/deepseek-v3-0324:free",
                "tngtech/deepseek-r1t2-chimera:free",
            ],
        )


if __name__ == "__main__":
    unittest.main()
