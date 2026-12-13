"""Tests for dctl.config (key management and workspace paths)."""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dctl import AuthMissingError
from dctl.config import (
    check_key_permissions,
    clear_api_key,
    get_catalog_cache_path,
    get_db_path,
    load_api_key,
    resolve_api_key,
    save_api_key,
)


class TestConfig(unittest.TestCase):
    def test_data_paths(self) -> None:
        base = Path("/tmp/dctl_test_data")
        self.assertEqual(get_db_path(base), base / "d.db")
        self.assertEqual(get_catalog_cache_path(base), base / "catalog_cache.json")

    def test_save_and_clear_api_key_sets_0600(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "nested" / "openrouter.key"
            saved = save_api_key("  sk-or-test-123  ", key_path=key_path)
            self.assertEqual(saved, key_path)
            self.assertEqual(key_path.read_text(encoding="utf-8"), "sk-or-test-123\n")
            self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
            self.assertTrue(check_key_permissions(key_path))

            self.assertTrue(clear_api_key(key_path))
            self.assertFalse(key_path.exists())
            self.assertFalse(clear_api_key(key_path))

    def test_save_empty_key_raises_auth_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AuthMissingError):
                save_api_key("   ", key_path=Path(tmp) / "openrouter.key")

    def test_resolve_api_key_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "dctl" / "openrouter.key"
            fb1 = Path(tmp) / "gctl" / "openrouter.key"
            fb2 = Path(tmp) / "metactl" / "openrouter.key"
            fb2.parent.mkdir(parents=True)
            fb2.write_text("sk-meta\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {}, clear=True):
                key, src = resolve_api_key(key_path=primary, fallback_paths=(fb1, fb2))
                self.assertEqual(key, "sk-meta")
                self.assertEqual(src, f"fallback:{fb2}")

                fb1.parent.mkdir(parents=True)
                fb1.write_text("sk-g\n", encoding="utf-8")
                key, src = resolve_api_key(key_path=primary, fallback_paths=(fb1, fb2))
                self.assertEqual(key, "sk-g")
                self.assertEqual(src, f"fallback:{fb1}")

                save_api_key("sk-d", key_path=primary)
                key, src = resolve_api_key(key_path=primary, fallback_paths=(fb1, fb2))
                self.assertEqual(key, "sk-d")
                self.assertEqual(src, str(primary))

            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-env"}, clear=True):
                self.assertEqual(load_api_key(key_path=primary, fallback_paths=(fb1, fb2)), "sk-env")

    def test_resolve_api_key_missing_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            primary = Path(tmp) / "missing.key"
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(AuthMissingError):
                    resolve_api_key(key_path=primary, fallback_paths=())


if __name__ == "__main__":
    unittest.main()
