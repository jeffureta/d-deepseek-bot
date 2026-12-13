# D (`d-deepseek-bot`)

Strictly **$0 cost-free** reasoning & technical/coding OpenMausBot backed by DeepSeek's `:free` models on **OpenRouter** (`deepseek/*:free`, `tngtech/deepseek-*:free`) and a stdlib-only Python CLI (`dctl`), engineered for Apple Silicon Macs (M1 8GB RAM).

## Strictly $0 DeepSeek `:free` Architecture
- **`ZeroCostGuard`:** Hard-blocks any OpenRouter model that does not match `deepseek/*:free` or `tngtech/deepseek-*:free`, or reports non-zero pricing (exit code `2`, `COST_POLICY_BLOCKED`).
- **Fail-Closed by Default + Opt-In `$0` Router Fallback:** If no DeepSeek `:free` model is currently live on OpenRouter, `dctl` fails closed with `MODEL_UNAVAILABLE` (exit code `5`). Pass `--fallback-free-router` to explicitly opt into `$0` `openrouter/free`.
- **DeepSeek `<think>` & Reasoning Parser:** Cleanly separates `<think>...</think>` and structured `reasoning` fields from the final answer (`--show-reasoning` for text output, always included in `--json`).
- **Dynamic Catalog Discovery:** Fetches OpenRouter's public catalog with a `15m` local TTL cache (`data/catalog_cache.json`) and ranks DeepSeek `:free` models deterministically.
- **Resilient Free-Tier Handling:** Bounded backoff on `429`, automatic rotation across other DeepSeek `:free` models on `429`/`404`/`503`, `COST_POLICY_BLOCKED` (`2`) on `402`/`403`.
- **Optional `$0` Web Lookup:** Wikipedia Action API + DuckDuckGo Instant Answer (`--web`) with cited URLs.
- **Local Session Memory:** Lightweight SQLite WAL (`data/d.db`) for bounded recent turn context.
- **API Key Resolution:** `OPENROUTER_API_KEY` env var → `$HOME/.config/dctl/openrouter.key` → read-only fallback `$HOME/.config/gctl/openrouter.key` → `$HOME/.config/metactl/openrouter.key`.

## Quickstart
```bash
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .
.venv/bin/dctl auth set       # stores key at $HOME/.config/dctl/openrouter.key (chmod 600)
.venv/bin/dctl doctor --json
.venv/bin/dctl models --json
.venv/bin/dctl ask "Explain O(log n) binary search" --mock --json
```

## Exit Codes
| Code | Constant | Meaning |
| :--- | :--- | :--- |
| `1` | `ERROR` | Generic runtime / usage error |
| `2` | `COST_POLICY_BLOCKED` | Non-free model, non-zero pricing, or `402`/`403` |
| `3` | `AUTH_MISSING` | No OpenRouter API key found |
| `4` | `RATE_LIMITED` | Free-tier `429` exhausted across candidates |
| `5` | `MODEL_UNAVAILABLE` | No live DeepSeek `:free` model (and `--fallback-free-router` not set) |
| `6` | `NETWORK_ERROR` | Timeout, DNS, TLS, or upstream `5xx` |

## Automated Tests (Offline & Mocked)
```bash
python3 -m unittest discover -s tests -v
.venv/bin/dctl ask "Explain O(log n) binary search" --mock --json
```
