"""Tests for dctl.config (Groq key management and workspace paths)."""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dctl import AuthMissingError
from dctl.config import (
    DEFAULT_KEY_PATH,
    FALLBACK_KEY_PATHS,
    check_key_permissions,
    clear_api_key,
    get_catalog_cache_path,
    get_db_path,
    load_api_key,
    resolve_api_key,
    save_api_key,
)


class TestConfig(unittest.TestCase):
    def test_default_paths(self) -> None:
        self.assertEqual(DEFAULT_KEY_PATH.name, "groq.key")
        self.assertEqual(FALLBACK_KEY_PATHS, ())
        base = Path("/tmp/dctl_test_data")
        self.assertEqual(get_db_path(base), base / "d.db")
        self.assertEqual(get_catalog_cache_path(base), base / "groq_catalog_cache.json")

    def test_save_and_clear_api_key_sets_0600(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "nested" / "groq.key"
            saved = save_api_key("  gsk_test_123  ", key_path=key_path)
            self.assertEqual(saved, key_path)
            self.assertEqual(key_path.read_text(encoding="utf-8"), "gsk_test_123\n")
            self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
            self.assertTrue(check_key_permissions(key_path))

            self.assertTrue(clear_api_key(key_path))
            self.assertFalse(key_path.exists())
            self.assertFalse(clear_api_key(key_path))

    def test_save_empty_key_raises_auth_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AuthMissingError):
                save_api_key("   ", key_path=Path(tmp) / "groq.key")

    def test_resolve_api_key_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "dctl" / "groq.key"
            fb1 = Path(tmp) / "alt" / "groq.key"
            fb1.parent.mkdir(parents=True)
            fb1.write_text("gsk-fb\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {}, clear=True):
                key, src = resolve_api_key(key_path=primary, fallback_paths=(fb1,))
                self.assertEqual(key, "gsk-fb")
                self.assertEqual(src, f"fallback:{fb1}")

                save_api_key("gsk-primary", key_path=primary)
                key, src = resolve_api_key(key_path=primary, fallback_paths=(fb1,))
                self.assertEqual(key, "gsk-primary")
                self.assertEqual(src, str(primary))

            with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk-env"}, clear=True):
                self.assertEqual(load_api_key(key_path=primary, fallback_paths=(fb1,)), "gsk-env")

    def test_resolve_api_key_missing_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "missing.key"
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(AuthMissingError) as ctx:
                    resolve_api_key(key_path=primary, fallback_paths=())
                self.assertIn("GROQ_API_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
