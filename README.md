# D (`d-deepseek-bot` v2.0.0)

Reasoning & technical/coding OpenMausBot backed by **DeepSeek** models on **Groq API** (`https://api.groq.com/openai/v1`) and a stdlib-only Python CLI (`dctl`), engineered for Apple Silicon Macs (M1 8GB RAM).

## v2.0.0 Groq + DeepSeek Architecture
- **`GroqModelGuard`:** Enforces DeepSeek-only models on Groq by default (exit code `2`, `COST_POLICY_BLOCKED`).
- **Fail-Closed by Default + Opt-In Reasoning Fallback:** If no DeepSeek model is currently live on Groq, `dctl` fails closed with `MODEL_UNAVAILABLE` (exit code `5`). Pass `--fallback-groq-reasoning` to explicitly opt into other Groq reasoning models (e.g. `qwen/qwen3-32b`, `openai/gpt-oss-120b`).
- **DeepSeek `<think>` & Reasoning Parser:** Cleanly separates `<think>...</think>` and structured `reasoning` fields from the final answer (`--show-reasoning` for text output, always included in `--json`).
- **Dynamic Catalog Discovery:** Fetches Groq's `/openai/v1/models` catalog with a `15m` local TTL cache (`data/groq_catalog_cache.json`) and ranks active DeepSeek models deterministically.
- **Resilient Rate-Limit Handling:** Bounded backoff on `429`, automatic rotation across other active DeepSeek models on `429`/`404`/`503`, `AUTH_MISSING` (`3`) on `401`, `COST_POLICY_BLOCKED` (`2`) on `402`/`403`.
- **Optional `$0` Web Lookup:** Wikipedia Action API + DuckDuckGo Instant Answer (`--web`) with cited URLs.
- **Local Session Memory:** Lightweight SQLite WAL (`data/d.db`) for bounded recent turn context.
- **API Key Resolution:** `GROQ_API_KEY` env var → `$HOME/.config/dctl/groq.key` (`0600`).

## Quickstart
```bash
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation --no-deps -e .
.venv/bin/dctl auth set       # stores key at $HOME/.config/dctl/groq.key (chmod 600)
.venv/bin/dctl doctor --json
.venv/bin/dctl models --json
.venv/bin/dctl ask "Explain O(log n) binary search" --mock --json
```

## Exit Codes
| Code | Constant | Meaning |
| :--- | :--- | :--- |
| `1` | `ERROR` | Generic runtime / usage error |
| `2` | `COST_POLICY_BLOCKED` | Non-DeepSeek model (without `--fallback-groq-reasoning`) or `402`/`403` |
| `3` | `AUTH_MISSING` | No Groq API key found or HTTP `401` |
| `4` | `RATE_LIMITED` | `429` exhausted across candidates |
| `5` | `MODEL_UNAVAILABLE` | No live DeepSeek model on Groq (and `--fallback-groq-reasoning` not set) |
| `6` | `NETWORK_ERROR` | Timeout, DNS, TLS, or upstream `5xx` |

## Automated Tests (Offline & Mocked)
```bash
python3 -m unittest discover -s tests -v
.venv/bin/dctl ask "Explain O(log n) binary search" --mock --json
```
