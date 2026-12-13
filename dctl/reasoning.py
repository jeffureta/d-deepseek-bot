"""DeepSeek <think> block and structured reasoning field parser."""

from __future__ import annotations

import re
from dataclasses import dataclass

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ParsedResponse:
    """Separated final answer and optional reasoning trace."""

    answer: str
    reasoning: str | None = None


def extract_reasoning_and_answer(
    content: str | None,
    reasoning_field: str | None = None,
) -> ParsedResponse:
    """Extract inline <think> blocks and structured reasoning from a completion."""
    raw = content or ""
    think_parts = [m.group(1).strip() for m in _THINK_RE.finditer(raw) if m.group(1).strip()]
    answer = _THINK_RE.sub("", raw).strip()
    answer = re.sub(r"\n{3,}", "\n\n", answer)

    traces: list[str] = []
    if reasoning_field and reasoning_field.strip():
        traces.append(reasoning_field.strip())
    for part in think_parts:
        if part not in traces:
            traces.append(part)

    reasoning = "\n\n".join(traces) if traces else None
    return ParsedResponse(answer=answer, reasoning=reasoning)
