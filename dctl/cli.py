"""CLI entrypoint for dctl (OpenMausBot D)."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from dctl import AuthMissingError, DError, __version__
from dctl.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_KEY_PATH,
    FALLBACK_KEY_PATHS,
    check_key_permissions,
    clear_api_key,
    get_catalog_cache_path,
    get_db_path,
    resolve_api_key,
    save_api_key,
)
from dctl.groq import GroqClient
from dctl.store import SessionStore
from dctl.web_lookup import web_search


def _emit_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, indent=2))


def _emit_error(exc: DError, *, as_json: bool) -> int:
    if as_json:
        _emit_json(
            {
                "ok": False,
                "error": {"code": exc.code, "message": exc.message, "details": exc.details},
            }
        )
    else:
        print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)
    return exc.exit_code


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    common.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        prog="dctl",
        description="DeepSeek via Groq API Reasoning & Technical Bot CLI.",
    )
    parser.add_argument("--version", action="version", version=f"dctl {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # auth
    auth_p = sub.add_parser("auth", help="Manage Groq API key.")
    auth_sub = auth_p.add_subparsers(dest="auth_cmd", required=True)
    auth_set = auth_sub.add_parser("set", parents=[common], help="Store Groq API key.")
    auth_set.add_argument("--stdin", action="store_true", help="Read key from stdin.")
    auth_sub.add_parser("status", parents=[common], help="Check API key resolution & permissions.")
    auth_sub.add_parser("clear", parents=[common], help="Remove stored dctl API key.")

    # doctor
    sub.add_parser("doctor", parents=[common], help="Run environment and policy diagnostics.")

    # models
    models_p = sub.add_parser("models", parents=[common], help="List ranked DeepSeek models on Groq.")
    models_p.add_argument("--refresh", action="store_true", help="Bypass 15m catalog cache.")

    # ask
    ask_p = sub.add_parser("ask", parents=[common], help="Ask D a reasoning or technical question.")
    ask_p.add_argument("prompt", help="Prompt to send.")
    ask_p.add_argument("--model", default=None, help="Explicit DeepSeek model ID on Groq.")
    ask_p.add_argument("--session", default=None, help="Session ID for SQLite WAL memory.")
    ask_p.add_argument("--web", action="store_true", help="Attach $0 Wikipedia/DDG web grounding.")
    ask_p.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Include DeepSeek <think> / reasoning trace in text output.",
    )
    ask_p.add_argument(
        "--fallback-groq-reasoning",
        action="store_true",
        help="Opt into other Groq reasoning models if no DeepSeek model is live.",
    )
    ask_p.add_argument("--mock", action="store_true", help="Run offline deterministic mock.")

    # search
    search_p = sub.add_parser("search", parents=[common], help="Run $0 Wikipedia/DDG search.")
    search_p.add_argument("query", help="Search query.")

    # history
    hist_p = sub.add_parser("history", parents=[common], help="Inspect or clear session history.")
    hist_p.add_argument("--session", default=None, help="Session ID.")
    hist_p.add_argument("--clear", action="store_true", help="Clear turns for --session.")

    return parser


def _handle_auth(args: argparse.Namespace) -> int:
    if args.auth_cmd == "set":
        raw = sys.stdin.read() if args.stdin else getpass.getpass("Groq API key: ")
        path = save_api_key(raw, key_path=DEFAULT_KEY_PATH)
        if args.json:
            _emit_json({"ok": True, "key_path": str(path), "permissions_0600": True})
        else:
            print(f"Saved Groq API key to {path} (0600).")
        return 0

    if args.auth_cmd == "clear":
        removed = clear_api_key(DEFAULT_KEY_PATH)
        if args.json:
            _emit_json({"ok": True, "removed": removed, "key_path": str(DEFAULT_KEY_PATH)})
        else:
            print("Removed stored key." if removed else "No stored key found.")
        return 0

    # status
    try:
        _, source = resolve_api_key(key_path=DEFAULT_KEY_PATH, fallback_paths=FALLBACK_KEY_PATHS)
        configured = True
    except AuthMissingError:
        source = None
        configured = False

    perms_ok = check_key_permissions(DEFAULT_KEY_PATH)
    if args.json:
        _emit_json(
            {
                "ok": True,
                "configured": configured,
                "key_source": source,
                "primary_key_0600": perms_ok,
            }
        )
    else:
        print(f"Configured: {configured} (source={source}, primary_0600={perms_ok})")
    return 0


def _handle_doctor(args: argparse.Namespace) -> int:
    try:
        api_key, key_source = resolve_api_key(
            key_path=DEFAULT_KEY_PATH, fallback_paths=FALLBACK_KEY_PATHS
        )
    except AuthMissingError:
        api_key = None
        key_source = None

    cache_path = get_catalog_cache_path(args.data_dir)
    db_path = get_db_path(args.data_dir)
    client = GroqClient(api_key=api_key, cache_path=cache_path)

    live_deepseek_count: int | None = None
    catalog_error: str | None = None
    try:
        live_deepseek_count = len(client.list_deepseek_models(refresh=False))
    except DError as exc:
        catalog_error = exc.message

    payload = {
        "ok": True,
        "version": __version__,
        "provider": "groq",
        "python": sys.version.split()[0],
        "key_configured": key_source is not None,
        "key_source": key_source,
        "primary_key_0600": check_key_permissions(DEFAULT_KEY_PATH),
        "db_path": str(db_path),
        "catalog_cache_path": str(cache_path),
        "live_deepseek_count": live_deepseek_count,
        "catalog_error": catalog_error,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(f"dctl {__version__} (groq) | python {payload['python']} | key={key_source}")
        print(f"DeepSeek models on Groq: {live_deepseek_count} (error={catalog_error})")
    return 0


def _handle_models(args: argparse.Namespace) -> int:
    api_key, _ = resolve_api_key(key_path=DEFAULT_KEY_PATH, fallback_paths=FALLBACK_KEY_PATHS)
    client = GroqClient(api_key=api_key, cache_path=get_catalog_cache_path(args.data_dir))
    models = client.list_deepseek_models(refresh=args.refresh)
    if args.json:
        _emit_json(
            {
                "ok": True,
                "provider": "groq",
                "count": len(models),
                "models": [
                    {
                        "id": m.get("id"),
                        "context_window": m.get("context_window") or m.get("context_length"),
                    }
                    for m in models
                ],
                "fallback_groq_reasoning_available": True,
            }
        )
    else:
        if not models:
            print(
                "No active DeepSeek models found on Groq. "
                "Use --fallback-groq-reasoning for other Groq reasoning models."
            )
        for m in models:
            ctx = m.get("context_window") or m.get("context_length")
            print(f"{m.get('id')} (ctx={ctx})")
    return 0


def _handle_ask(args: argparse.Namespace) -> int:
    store = SessionStore(get_db_path(args.data_dir)) if args.session else None
    history = store.get_recent_turns(args.session, limit=10) if store and args.session else None
    web_results = web_search(args.prompt) if args.web else None

    if args.mock:
        api_key = None
    else:
        api_key, _ = resolve_api_key(
            key_path=DEFAULT_KEY_PATH, fallback_paths=FALLBACK_KEY_PATHS
        )

    client = GroqClient(
        api_key=api_key,
        cache_path=get_catalog_cache_path(args.data_dir),
    )
    result = client.chat_completion(
        args.prompt,
        explicit_model=args.model,
        allow_fallback_reasoning=args.fallback_groq_reasoning,
        history=history,
        web_results=web_results,
        mock=args.mock,
    )

    if store and args.session:
        store.append_turn(args.session, "user", args.prompt)
        store.append_turn(
            args.session,
            "assistant",
            result["answer"],
            reasoning=result["reasoning"],
            model=result["model"],
        )

    if args.json:
        _emit_json(
            {
                "ok": True,
                **result,
                "sources": [r.to_dict() for r in (web_results or [])],
            }
        )
    else:
        if args.show_reasoning and result.get("reasoning"):
            print(f"Reasoning:\n{result['reasoning']}\n")
        print(result["answer"])
    return 0


def _handle_search(args: argparse.Namespace) -> int:
    results = web_search(args.query)
    if args.json:
        _emit_json({"ok": True, "query": args.query, "results": [r.to_dict() for r in results]})
    else:
        for r in results:
            print(f"[{r.source}] {r.title}: {r.snippet} ({r.url})")
    return 0


def _handle_history(args: argparse.Namespace) -> int:
    store = SessionStore(get_db_path(args.data_dir))
    if args.clear:
        if not args.session:
            raise DError("--session is required with --clear")
        deleted = store.clear_session(args.session)
        if args.json:
            _emit_json({"ok": True, "session": args.session, "deleted": deleted})
        else:
            print(f"Cleared {deleted} turns from session '{args.session}'.")
        return 0

    if args.session:
        turns = store.get_recent_turns(args.session, limit=50)
        if args.json:
            _emit_json({"ok": True, "session": args.session, "turns": turns})
        else:
            for t in turns:
                print(f"[{t['role']}] {t['content']}")
        return 0

    sessions = store.list_sessions()
    if args.json:
        _emit_json({"ok": True, "sessions": sessions})
    else:
        for s in sessions:
            print(f"{s['session_id']}: {s['turn_count']} turns (last={s['last_updated']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))

    try:
        if args.command == "auth":
            return _handle_auth(args)
        if args.command == "doctor":
            return _handle_doctor(args)
        if args.command == "models":
            return _handle_models(args)
        if args.command == "ask":
            return _handle_ask(args)
        if args.command == "search":
            return _handle_search(args)
        if args.command == "history":
            return _handle_history(args)
        raise DError(f"Unknown command: {args.command}")
    except DError as exc:
        return _emit_error(exc, as_json=as_json)


if __name__ == "__main__":
    sys.exit(main())
