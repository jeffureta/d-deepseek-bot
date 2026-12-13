"""Tests for dctl.web_lookup ($0 Wikipedia & DuckDuckGo grounding)."""

import json
import unittest
from urllib.error import URLError

from dctl.web_lookup import (
    SearchResult,
    format_grounding_context,
    search_duckduckgo,
    search_wikipedia,
    web_search,
)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestWebLookup(unittest.TestCase):
    def test_search_wikipedia_parses_results(self) -> None:
        payload = {
            "query": {
                "search": [
                    {
                        "title": "Binary search",
                        "snippet": "In computer science, <span>binary search</span> finds a target.",
                        "pageid": 4966,
                    }
                ]
            }
        }
        results = search_wikipedia("binary search", opener=lambda req, timeout=6.0: _FakeResponse(payload))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Binary search")
        self.assertIn("binary search finds a target.", results[0].snippet)
        self.assertEqual(results[0].source, "wikipedia")
        self.assertIn("en.wikipedia.org/?curid=4966", results[0].url)

    def test_search_duckduckgo_parses_abstract_and_topics(self) -> None:
        payload = {
            "Heading": "Python",
            "AbstractText": "Python is a high-level programming language.",
            "AbstractURL": "https://en.wikipedia.org/wiki/Python",
            "RelatedTopics": [
                {"Text": "CPython - Reference implementation", "FirstURL": "https://duckduckgo.com/CPython"}
            ],
        }
        results = search_duckduckgo("python", opener=lambda req, timeout=6.0: _FakeResponse(payload))
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].source, "duckduckgo")
        self.assertEqual(results[0].url, "https://en.wikipedia.org/wiki/Python")

    def test_web_search_deduplicates_and_degrades_gracefully(self) -> None:
        def flaky_opener(req, timeout=6.0):
            url = req.full_url
            if "wikipedia.org" in url:
                raise URLError("offline")
            return _FakeResponse(
                {
                    "Heading": "DeepSeek",
                    "AbstractText": "DeepSeek is an AI research lab.",
                    "AbstractURL": "https://example.com/deepseek",
                    "RelatedTopics": [],
                }
            )

        results = web_search("deepseek", opener=flaky_opener)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "DeepSeek")

    def test_format_grounding_context(self) -> None:
        ctx = format_grounding_context(
            [SearchResult(title="T", snippet="S", url="https://example.com", source="wikipedia")]
        )
        self.assertIn("[wikipedia] T", ctx)
        self.assertIn("https://example.com", ctx)
        self.assertEqual(format_grounding_context([]), "")


if __name__ == "__main__":
    unittest.main()
