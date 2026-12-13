"""Tests for dctl.reasoning (DeepSeek <think> and reasoning field extraction)."""

import unittest

from dctl.reasoning import ParsedResponse, extract_reasoning_and_answer


class TestReasoningParser(unittest.TestCase):
    def test_plain_answer_without_reasoning(self) -> None:
        parsed = extract_reasoning_and_answer("  Use binary search: O(log n).  ")
        self.assertEqual(parsed, ParsedResponse(answer="Use binary search: O(log n).", reasoning=None))

    def test_extracts_inline_think_block(self) -> None:
        raw = "<think>\nCheck edge cases: empty array.\n</think>\nBinary search runs in O(log n)."
        parsed = extract_reasoning_and_answer(raw)
        self.assertEqual(parsed.answer, "Binary search runs in O(log n).")
        self.assertEqual(parsed.reasoning, "Check edge cases: empty array.")

    def test_extracts_multiple_think_blocks_and_structured_field(self) -> None:
        raw = "<think>Step 1</think>Answer part 1.<think>Step 2</think>\nAnswer part 2."
        parsed = extract_reasoning_and_answer(raw, reasoning_field="Structured trace")
        self.assertEqual(parsed.answer, "Answer part 1.\nAnswer part 2.")
        self.assertEqual(parsed.reasoning, "Structured trace\n\nStep 1\n\nStep 2")

    def test_deduplicates_identical_reasoning_field_and_think_block(self) -> None:
        raw = "<think>Same trace</think>\nFinal answer."
        parsed = extract_reasoning_and_answer(raw, reasoning_field="Same trace")
        self.assertEqual(parsed.answer, "Final answer.")
        self.assertEqual(parsed.reasoning, "Same trace")

    def test_handles_empty_and_none_content(self) -> None:
        self.assertEqual(extract_reasoning_and_answer(None), ParsedResponse(answer="", reasoning=None))
        self.assertEqual(extract_reasoning_and_answer(""), ParsedResponse(answer="", reasoning=None))


if __name__ == "__main__":
    unittest.main()
