# D (`dctl`) v2.0.0 Architecture

1. **CLI (`dctl/cli.py`):** Stdlib `argparse` entrypoint (`auth`, `doctor`, `models`, `ask`, `search`, `history`) with `--json` structured output and deterministic exit codes (`0`-`6`).
2. **Groq Client (`dctl/groq.py`):** Stdlib `urllib.request` client for `https://api.groq.com/openai/v1/models` and `/chat/completions`, `15m` catalog TTL cache (`data/groq_catalog_cache.json`), bounded `429` retry, and candidate rotation.
3. **Model Guard (`dctl/guard.py`):** `GroqModelGuard` enforces DeepSeek-only models by default and supports opt-in `--fallback-groq-reasoning` for other Groq reasoning models.
4. **Reasoning Parser (`dctl/reasoning.py`):** Separates `<think>...</think>` and `reasoning`/`reasoning_content` fields from final answers.
5. **Session Store (`dctl/store.py`):** SQLite WAL (`data/d.db`) storing bounded recent turns per `--session`.
6. **Web Lookup (`dctl/web_lookup.py`):** `$0` Wikipedia Action API + DuckDuckGo Instant Answer grounding.
