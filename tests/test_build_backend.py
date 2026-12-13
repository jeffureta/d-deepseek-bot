import hashlib
import base64
import tempfile
import unittest
import zipfile
from pathlib import Path


class TestBuildBackend(unittest.TestCase):
    def test_get_requires_returns_empty(self):
        import _build_backend

        self.assertEqual(_build_backend.get_requires_for_build_wheel(), [])
        self.assertEqual(_build_backend.get_requires_for_build_editable(), [])

    def test_prepare_metadata_for_build_editable(self):
        import _build_backend

        with tempfile.TemporaryDirectory() as tmpdir:
            dist_info_name = _build_backend.prepare_metadata_for_build_editable(tmpdir)
            self.assertEqual(dist_info_name, "d_deepseek_bot-0.1.0.dist-info")

            dist_info = Path(tmpdir) / dist_info_name
            self.assertTrue((dist_info / "METADATA").is_file())
            self.assertTrue((dist_info / "WHEEL").is_file())
            self.assertTrue((dist_info / "entry_points.txt").is_file())

            metadata = (dist_info / "METADATA").read_text(encoding="utf-8")
            self.assertIn("Name: d-deepseek-bot", metadata)
            self.assertIn("Version: 0.1.0", metadata)

            entry_points = (dist_info / "entry_points.txt").read_text(encoding="utf-8")
            self.assertIn("[console_scripts]", entry_points)
            self.assertIn("dctl = dctl.cli:main", entry_points)

    def test_build_editable_creates_valid_wheel_with_pth_and_record(self):
        import _build_backend

        with tempfile.TemporaryDirectory() as tmpdir:
            wheel_name = _build_backend.build_editable(tmpdir)
            self.assertEqual(wheel_name, "d_deepseek_bot-0.1.0-py3-none-any.whl")

            wheel_path = Path(tmpdir) / wheel_name
            self.assertTrue(wheel_path.is_file())

            with zipfile.ZipFile(wheel_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("d_deepseek_bot.pth", names)
                self.assertIn("d_deepseek_bot-0.1.0.dist-info/METADATA", names)
                self.assertIn("d_deepseek_bot-0.1.0.dist-info/WHEEL", names)
                self.assertIn("d_deepseek_bot-0.1.0.dist-info/entry_points.txt", names)
                self.assertIn("d_deepseek_bot-0.1.0.dist-info/RECORD", names)

                pth_content = zf.read("d_deepseek_bot.pth").decode("utf-8").strip()
                self.assertEqual(Path(pth_content).resolve(), Path.cwd().resolve())

                # Verify RECORD SHA-256 digests
                record_lines = (
                    zf.read("d_deepseek_bot-0.1.0.dist-info/RECORD")
                    .decode("utf-8")
                    .strip()
                    .splitlines()
                )
                for line in record_lines:
                    arcname, digest, size = line.split(",")
                    if arcname == "d_deepseek_bot-0.1.0.dist-info/RECORD":
                        self.assertEqual(digest, "")
                        self.assertEqual(size, "")
                    else:
                        data = zf.read(arcname)
                        expected_hash = (
                            base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                            .rstrip(b"=")
                            .decode("ascii")
                        )
                        self.assertEqual(digest, f"sha256={expected_hash}")
                        self.assertEqual(int(size), len(data))

    def test_build_wheel_packages_dctl_modules(self):
        import _build_backend

        with tempfile.TemporaryDirectory() as tmpdir:
            wheel_name = _build_backend.build_wheel(tmpdir)
            self.assertEqual(wheel_name, "d_deepseek_bot-0.1.0-py3-none-any.whl")

            wheel_path = Path(tmpdir) / wheel_name
            self.assertTrue(wheel_path.is_file())

            with zipfile.ZipFile(wheel_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("dctl/__init__.py", names)
                self.assertIn("dctl/cli.py", names)
                self.assertIn("d_deepseek_bot-0.1.0.dist-info/RECORD", names)


if __name__ == "__main__":
    unittest.main()
