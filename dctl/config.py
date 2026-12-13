"""Credential and workspace path configuration for dctl."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from dctl import AuthMissingError

DEFAULT_KEY_PATH = Path.home() / ".config" / "dctl" / "openrouter.key"
FALLBACK_KEY_PATHS = (
    Path.home() / ".config" / "gctl" / "openrouter.key",
    Path.home() / ".config" / "metactl" / "openrouter.key",
)
DEFAULT_DATA_DIR = Path.cwd() / "data"


def get_db_path(data_dir: Path | None = None) -> Path:
    base = data_dir or DEFAULT_DATA_DIR
    return base / "d.db"


def get_catalog_cache_path(data_dir: Path | None = None) -> Path:
    base = data_dir or DEFAULT_DATA_DIR
    return base / "catalog_cache.json"


def check_key_permissions(key_path: Path | None = None) -> bool:
    """Return True if key_path exists and has 0600 permissions."""
    path = key_path or DEFAULT_KEY_PATH
    if not path.exists():
        return False
    return stat.S_IMODE(path.stat().st_mode) == 0o600


def save_api_key(api_key: str, key_path: Path | None = None) -> Path:
    """Atomically write OpenRouter API key with 0600 permissions."""
    cleaned = api_key.strip()
    if not cleaned:
        raise AuthMissingError("API key cannot be empty.")
    path = key_path or DEFAULT_KEY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(cleaned + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o600)
    tmp_path.replace(path)
    return path


def clear_api_key(key_path: Path | None = None) -> bool:
    """Remove stored OpenRouter API key if it exists."""
    path = key_path or DEFAULT_KEY_PATH
    if path.exists():
        path.unlink()
        return True
    return False


def resolve_api_key(
    key_path: Path | None = None,
    fallback_paths: tuple[Path, ...] | None = None,
) -> tuple[str, str]:
    """Resolve OpenRouter API key and return (key, source_description)."""
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key, "env:OPENROUTER_API_KEY"

    path = key_path or DEFAULT_KEY_PATH
    if path.exists():
        file_key = path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key, str(path)

    fallbacks = FALLBACK_KEY_PATHS if fallback_paths is None else fallback_paths
    for fb_path in fallbacks:
        if fb_path.exists():
            fb_key = fb_path.read_text(encoding="utf-8").strip()
            if fb_key:
                return fb_key, f"fallback:{fb_path}"

    raise AuthMissingError(
        "OpenRouter API key not found. Set OPENROUTER_API_KEY or run 'dctl auth set'."
    )


def load_api_key(
    key_path: Path | None = None,
    fallback_paths: tuple[Path, ...] | None = None,
) -> str:
    """Load OpenRouter API key from env var, primary key path, or sibling fallback."""
    key, _ = resolve_api_key(key_path=key_path, fallback_paths=fallback_paths)
    return key
