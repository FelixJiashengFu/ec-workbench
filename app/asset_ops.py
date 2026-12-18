"""Pure-stdlib asset lifecycle primitives with atomic rollback guarantees.

Extracted from ``app/server.py``. Raises framework-agnostic ``AssetOpError``
carrying ``(status_code, detail)`` so callers (such as FastAPI endpoints) can
translate it to HTTP responses without coupling filesystem operations to
FastAPI.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .system_probes import safe_filename


class AssetOpError(Exception):
    """Framework-agnostic error for asset validation and atomic file operations."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def validate_asset_stem(raw: str, *, kind: str, strip_suffixes: tuple[str, ...] = ()) -> str:
    text = (raw or "").strip()
    if not text or "/" in text or "\\" in text or ".." in text or "\x00" in text or text.startswith("."):
        raise AssetOpError(status_code=400, detail=f"非法的{kind}名称")
    for suffix in strip_suffixes:
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    cleaned = safe_filename(text, default="")
    if not cleaned or cleaned.startswith(".") or ".." in cleaned:
        raise AssetOpError(status_code=400, detail=f"非法的{kind}名称")
    return cleaned


def ensure_contained(path: Path, base_dir: Path, *, kind: str) -> Path:
    resolved_base = base_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(resolved_base) or resolved == resolved_base:
        raise AssetOpError(status_code=400, detail=f"非法的{kind}路径")
    return resolved


def atomic_rename_paths(pairs: list[tuple[Path, Path]]) -> None:
    moved: list[tuple[Path, Path]] = []
    try:
        for src, dst in pairs:
            src.rename(dst)
            moved.append((src, dst))
    except OSError as exc:
        for orig_src, moved_dst in reversed(moved):
            try:
                moved_dst.rename(orig_src)
            except OSError:
                pass
        raise AssetOpError(status_code=500, detail=f"文件重命名失败，已回滚：{exc}") from exc


def atomic_delete_paths(paths: list[Path], parent_dir: Path) -> list[str]:
    staging = parent_dir / f".deleting_{uuid.uuid4().hex[:10]}"
    staging.mkdir(parents=True, exist_ok=True)
    moved: list[tuple[Path, Path]] = []
    try:
        for src in paths:
            staged = staging / src.name
            src.rename(staged)
            moved.append((src, staged))
    except OSError as exc:
        for orig_src, staged in reversed(moved):
            try:
                staged.rename(orig_src)
            except OSError:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise AssetOpError(status_code=500, detail=f"文件删除失败，已回滚：{exc}") from exc

    deleted_names: list[str] = []
    for orig_src, staged in moved:
        try:
            staged.unlink()
            deleted_names.append(orig_src.name)
        except OSError:
            deleted_names.append(orig_src.name)
    shutil.rmtree(staging, ignore_errors=True)
    return deleted_names


def list_orphaned_model_files(models_dir: Path) -> list[dict[str, Any]]:
    """Return ``.joblib.sig`` and ``.meta.json`` files in ``models_dir`` without a matching ``.joblib``."""
    if not models_dir.is_dir():
        return []
    joblib_stems: set[str] = set()
    candidates: list[tuple[str, str, str, os.stat_result]] = []
    try:
        with os.scandir(models_dir) as it:
            for entry in it:
                name = entry.name
                if name.startswith("._"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                if name.endswith(".joblib"):
                    joblib_stems.add(name[: -len(".joblib")])
                elif name.endswith(".joblib.sig"):
                    candidates.append((name, name[: -len(".joblib.sig")], "orphaned_sig", st))
                elif name.endswith(".meta.json"):
                    candidates.append((name, name[: -len(".meta.json")], "orphaned_meta", st))
    except OSError:
        return []

    orphans = [
        {
            "name": name,
            "stem": stem,
            "kind": kind,
            "size_kb": round(st.st_size / 1024, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "mtime_epoch": st.st_mtime,
        }
        for name, stem, kind, st in candidates
        if stem and stem not in joblib_stems
    ]
    orphans.sort(key=lambda item: item["mtime_epoch"], reverse=True)
    return orphans
