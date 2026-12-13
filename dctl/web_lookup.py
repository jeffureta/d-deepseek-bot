"""Strictly $0 web lookup via Wikipedia REST/Action API and DuckDuckGo Instant Answer."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

_TAG_RE = re.compile(r"<[^>]+>")
_USER_AGENT = "dctl/0.1.0 (https://github.com/jeffureta/d-deepseek-bot)"


@dataclass(frozen=True)
class SearchResult:
    title: str
    snippet: str
    url: str
    source: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _fetch_json(url: str, *, timeout: float, opener: Callable[..., Any] | None) -> dict[str, Any]:
    req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    open_fn = opener or urlopen
    with open_fn(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_wikipedia(
    query: str,
    *,
    limit: int = 3,
    timeout: float = 6.0,
    opener: Callable[..., Any] | None = None,
) -> list[SearchResult]:
    q = quote_plus(query.strip())
    url = (
        f"https://en.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={q}&srlimit={limit}&format=json&utf8=1"
    )
    data = _fetch_json(url, timeout=timeout, opener=opener)
    items = data.get("query", {}).get("search", [])
    results: list[SearchResult] = []
    for item in items:
        title = str(item.get("title", "")).strip()
        snippet = _TAG_RE.sub("", str(item.get("snippet", ""))).strip()
        pageid = item.get("pageid")
        if title and pageid:
            results.append(
                SearchResult(
                    title=title,
                    snippet=snippet,
                    url=f"https://en.wikipedia.org/?curid={pageid}",
                    source="wikipedia",
                )
            )
    return results


def search_duckduckgo(
    query: str,
    *,
    limit: int = 3,
    timeout: float = 6.0,
    opener: Callable[..., Any] | None = None,
) -> list[SearchResult]:
    q = quote_plus(query.strip())
    url = f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
    data = _fetch_json(url, timeout=timeout, opener=opener)
    results: list[SearchResult] = []
    abstract = str(data.get("AbstractText", "")).strip()
    abstract_url = str(data.get("AbstractURL", "")).strip()
    heading = str(data.get("Heading", "")).strip() or query.strip()
    if abstract and abstract_url:
        results.append(
            SearchResult(title=heading, snippet=abstract, url=abstract_url, source="duckduckgo")
        )
    for topic in data.get("RelatedTopics", []):
        if len(results) >= limit:
            break
        if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
            text = str(topic["Text"]).strip()
            results.append(
                SearchResult(
                    title=text.split(" - ", 1)[0][:80],
                    snippet=text,
                    url=str(topic["FirstURL"]).strip(),
                    source="duckduckgo",
                )
            )
    return results[:limit]


def web_search(
    query: str,
    *,
    limit: int = 5,
    timeout: float = 6.0,
    opener: Callable[..., Any] | None = None,
) -> list[SearchResult]:
    """Query Wikipedia and DuckDuckGo, deduplicating by URL and degrading gracefully."""
    combined: list[SearchResult] = []
    for fn in (search_wikipedia, search_duckduckgo):
        try:
            combined.extend(fn(query, limit=limit, timeout=timeout, opener=opener))
        except Exception:
            continue

    seen: set[str] = set()
    deduped: list[SearchResult] = []
    for item in combined:
        if item.url and item.url not in seen:
            seen.add(item.url)
            deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def format_grounding_context(results: list[SearchResult]) -> str:
    """Format search results into a concise cited grounding block."""
    if not results:
        return ""
    lines = ["Web grounding sources (cite URLs inline when used):"]
    for idx, res in enumerate(results, start=1):
        lines.append(f"{idx}. [{res.source}] {res.title}: {res.snippet} ({res.url})")
    return "\n".join(lines)
