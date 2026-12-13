"""Tests for dctl.cli (subcommands, JSON envelope, exit codes, session persistence)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from dctl.cli import main


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
        buf = io.StringIO()
        with mock.patch.dict(os.environ, env or {}, clear=True):
            with redirect_stdout(buf):
                code = main(argv)
        return code, buf.getvalue()

    def test_ask_mock_json_and_show_reasoning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self._run_cli(
                ["ask", "Explain binary search", "--mock", "--json", "--data-dir", tmp]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["mock"])
            self.assertEqual(payload["provider"], "groq")
            self.assertEqual(payload["model"], "deepseek-r1-distill-llama-70b")
            self.assertIn("binary search", payload["answer"].lower())
            self.assertIn("reasoning", payload)

            code_txt, out_txt = self._run_cli(
                ["ask", "Explain binary search", "--mock", "--show-reasoning", "--data-dir", tmp]
            )
            self.assertEqual(code_txt, 0)
            self.assertIn("Reasoning:", out_txt)

    def test_ask_blocked_non_deepseek_model_returns_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self._run_cli(
                [
                    "ask",
                    "hi",
                    "--model",
                    "llama-3.3-70b-versatile",
                    "--json",
                    "--data-dir",
                    tmp,
                ],
                env={"GROQ_API_KEY": "gsk-test"},
            )
            self.assertEqual(code, 2)
            payload = json.loads(out)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error"]["code"], "COST_POLICY_BLOCKED")

    def test_ask_missing_key_returns_exit_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_key = Path(tmp) / "missing.key"
            with mock.patch("dctl.cli.DEFAULT_KEY_PATH", missing_key), mock.patch(
                "dctl.cli.FALLBACK_KEY_PATHS", ()
            ):
                code, out = self._run_cli(["ask", "hi", "--json", "--data-dir", tmp])
            self.assertEqual(code, 3)
            payload = json.loads(out)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error"]["code"], "AUTH_MISSING")

    def test_history_persists_and_clears_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _ = self._run_cli(
                ["ask", "First question", "--mock", "--session", "s1", "--data-dir", tmp]
            )
            self.assertEqual(code, 0)

            code, out = self._run_cli(["history", "--session", "s1", "--json", "--data-dir", tmp])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(len(payload["turns"]), 2)

            code, out = self._run_cli(
                ["history", "--session", "s1", "--clear", "--json", "--data-dir", tmp]
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["deleted"], 2)

    def test_doctor_json_reports_status_without_failing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self._run_cli(
                ["doctor", "--json", "--data-dir", tmp],
                env={"GROQ_API_KEY": "gsk-test"},
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["provider"], "groq")
            self.assertEqual(payload["key_source"], "env:GROQ_API_KEY")


if __name__ == "__main__":
    unittest.main()
