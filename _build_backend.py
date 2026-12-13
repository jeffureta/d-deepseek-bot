"""Zero-dependency stdlib-only PEP 517 / PEP 660 build backend."""

from __future__ import annotations

import base64
import hashlib
import tomllib
import zipfile
from pathlib import Path


def _load_project_meta(root: Path | None = None) -> dict:
    base = root or Path.cwd()
    with (base / "pyproject.toml").open("rb") as f:
        data = tomllib.load(f)
    return data["project"]


def _normalize_name(name: str) -> str:
    return name.replace("-", "_")


def _dist_info_dir(meta: dict) -> str:
    return f"{_normalize_name(meta['name'])}-{meta['version']}.dist-info"


def _wheel_filename(meta: dict) -> str:
    return f"{_normalize_name(meta['name'])}-{meta['version']}-py3-none-any.whl"


def _render_metadata(meta: dict) -> str:
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['version']}",
    ]
    if desc := meta.get("description"):
        lines.append(f"Summary: {desc}")
    if req_py := meta.get("requires-python"):
        lines.append(f"Requires-Python: {req_py}")
    return "\n".join(lines) + "\n"


def _render_wheel_meta() -> str:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: _build_backend\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )


def _render_entry_points(meta: dict) -> str:
    scripts = meta.get("scripts", {})
    if not scripts:
        return ""
    lines = ["[console_scripts]"]
    for cmd, target in scripts.items():
        lines.append(f"{cmd} = {target}")
    return "\n".join(lines) + "\n"


def _record_entry(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def _write_wheel_archive(wheel_path: Path, meta: dict, files: list[tuple[str, bytes]]) -> None:
    dist_info = _dist_info_dir(meta)
    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in files:
            zf.writestr(arcname, data)
            records.append(_record_entry(arcname, data))

        meta_files = [
            (f"{dist_info}/METADATA", _render_metadata(meta).encode("utf-8")),
            (f"{dist_info}/WHEEL", _render_wheel_meta().encode("utf-8")),
        ]
        if entry_points := _render_entry_points(meta):
            meta_files.append((f"{dist_info}/entry_points.txt", entry_points.encode("utf-8")))

        for arcname, data in meta_files:
            zf.writestr(arcname, data)
            records.append(_record_entry(arcname, data))

        record_arcname = f"{dist_info}/RECORD"
        records.append(f"{record_arcname},,")
        zf.writestr(record_arcname, ("\n".join(records) + "\n").encode("utf-8"))


def get_requires_for_build_wheel(config_settings=None) -> list[str]:
    return []


def get_requires_for_build_editable(config_settings=None) -> list[str]:
    return []


def prepare_metadata_for_build_wheel(metadata_directory: str, config_settings=None) -> str:
    meta = _load_project_meta()
    dist_info = _dist_info_dir(meta)
    out_dir = Path(metadata_directory) / dist_info
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "METADATA").write_text(_render_metadata(meta), encoding="utf-8")
    (out_dir / "WHEEL").write_text(_render_wheel_meta(), encoding="utf-8")
    if entry_points := _render_entry_points(meta):
        (out_dir / "entry_points.txt").write_text(entry_points, encoding="utf-8")
    return dist_info


def prepare_metadata_for_build_editable(metadata_directory: str, config_settings=None) -> str:
    return prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_wheel(wheel_directory: str, config_settings=None, metadata_directory=None) -> str:
    root = Path.cwd()
    meta = _load_project_meta(root)
    wheel_name = _wheel_filename(meta)
    pkg_dir = root / "dctl"
    files = [
        (p.relative_to(root).as_posix(), p.read_bytes())
        for p in sorted(pkg_dir.rglob("*.py"))
    ]
    _write_wheel_archive(Path(wheel_directory) / wheel_name, meta, files)
    return wheel_name


def build_editable(wheel_directory: str, config_settings=None, metadata_directory=None) -> str:
    root = Path.cwd()
    meta = _load_project_meta(root)
    wheel_name = _wheel_filename(meta)
    pth_name = f"{_normalize_name(meta['name'])}.pth"
    files = [(pth_name, (str(root.resolve()) + "\n").encode("utf-8"))]
    _write_wheel_archive(Path(wheel_directory) / wheel_name, meta, files)
    return wheel_name
