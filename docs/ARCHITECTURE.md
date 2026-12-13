# Architecture: `dctl` (`d-deepseek-bot`)

- **Runtime:** Stdlib-only Python `>=3.11` (zero third-party runtime dependencies) for low memory footprint on Apple Silicon (M1 8GB RAM).
- **Modules:**
  - `dctl/__init__.py`: Version & structured `DError` hierarchy with deterministic exit codes `1`–`6`.
  - `dctl/guard.py`: `ZeroCostGuard` enforcing `deepseek/*:free`, `tngtech/deepseek-*:free`, opt-in `openrouter/free`, and `$0` pricing validation.
  - `dctl/config.py`: Atomic `0600` key storage and env → `dctl` → `gctl` → `metactl` key resolution.
  - `dctl/reasoning.py`: Extracts `<think>...</think>` and structured `reasoning` fields.
  - `dctl/store.py`: SQLite WAL (`data/d.db`) bounded session memory.
  - `dctl/web_lookup.py`: `$0` Wikipedia + DuckDuckGo Instant Answer grounding.
  - `dctl/openrouter.py`: 15m TTL catalog cache (`data/catalog_cache.json`), fail-closed candidate resolution, `429`/`404`/`503` rotation, and offline `--mock`.
  - `dctl/cli.py`: `dctl` CLI with consistent `--json` envelopes.
