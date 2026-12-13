"""Tests for dctl.store (SQLite WAL session memory)."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from dctl.store import SessionStore


class TestSessionStore(unittest.TestCase):
    def test_wal_mode_and_bounded_recent_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "d.db"
            store = SessionStore(db_path)

            with sqlite3.connect(db_path) as conn:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(mode.lower(), "wal")

            for i in range(5):
                store.append_turn("s1", "user", f"q{i}")
                store.append_turn("s1", "assistant", f"a{i}", reasoning=f"r{i}", model="deepseek/deepseek-r1:free")

            recent = store.get_recent_turns("s1", limit=4)
            self.assertEqual([t["content"] for t in recent], ["q3", "a3", "q4", "a4"])
            self.assertEqual(recent[-1]["reasoning"], "r4")
            self.assertEqual(recent[-1]["model"], "deepseek/deepseek-r1:free")

    def test_list_and_clear_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp) / "d.db")
            store.append_turn("alpha", "user", "hi")
            store.append_turn("beta", "user", "hello")
            store.append_turn("beta", "assistant", "world")

            sessions = store.list_sessions()
            by_id = {s["session_id"]: s for s in sessions}
            self.assertEqual(by_id["alpha"]["turn_count"], 1)
            self.assertEqual(by_id["beta"]["turn_count"], 2)

            deleted = store.clear_session("beta")
            self.assertEqual(deleted, 2)
            self.assertEqual(store.get_recent_turns("beta"), [])
            self.assertEqual(len(store.list_sessions()), 1)


if __name__ == "__main__":
    unittest.main()
