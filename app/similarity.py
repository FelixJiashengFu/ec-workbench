"""Embedding-library search, clustering and diversity picking for ZAO 工作台.

Every ``/api/encode`` run leaves a ``<prefix>_<stamp>.npy`` matrix next to a
``<prefix>_<stamp>.csv`` index in ``outputs/``. This module treats such a pair
as a reusable **embedding library** and implements the three things the
workbench does with one: nearest-neighbour retrieval (virtual screening),
k-means clustering of the chemical space, and MaxMin diversity picking.

Like ``app/egmof_bridge.py``, module scope stays on the standard library so the
doctor and the bare-Python CI lane can import it without numpy installed; the
numeric helpers import numpy lazily on first use.
"""

from __future__ import annotations

import ast
import csv
import io
import itertools
import json
import math
import os
import re
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

try:
    from .csv_safety import sanitize_csv_row, unsanitize_csv_cell
except ImportError:
    from csv_safety import sanitize_csv_row, unsanitize_csv_cell

# A library larger than this is rejected rather than silently truncated: the
# cosine/k-means passes are O(n·d) per iteration and the browser would choke on
# the response long before the server does.
MAX_LIBRARY_ROWS = 200_000
# Full pairwise silhouette is O(n²); above this it is reported as unavailable.
SILHOUETTE_MAX_ROWS = 1_500
EMBEDDING_COLUMN_RE = re.compile(r"^zao\d+$")


class LibraryError(RuntimeError):
    """Raised when a library pair is missing, malformed or too large."""


# ---------------------------------------------------------------------------
# Discovery & loading (standard library only)
# ---------------------------------------------------------------------------


def _count_csv_rows(csv_path: Path) -> int:
    """Data rows in a library CSV, counted without parsing the 2,048 columns."""
    with csv_path.open("rb") as handle:
        total = sum(buf.count(b"\n") for buf in iter(lambda: handle.read(1 << 20), b""))
        handle.seek(0, 2)
        size = handle.tell()
    if size == 0:
        return 0
    with csv_path.open("rb") as handle:
        handle.seek(max(size - 1, 0))
        if handle.read(1) not in (b"\n", b""):
            total += 1  # last line has no trailing newline
    return max(total - 1, 0)  # minus the header


def read_library_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            return [cell.strip() for cell in row]
    return []


def header_dim(header: list[str]) -> int:
    """Embedding width implied by a CSV header (``name,smiles,zao0,zao1,...``)."""
    return sum(1 for cell in header if EMBEDDING_COLUMN_RE.match(cell))


def npy_shape(npy_path: Path) -> tuple[int, ...] | None:
    """Array shape from a ``.npy`` header, read without numpy (format v1–v3)."""
    try:
        with npy_path.open("rb") as handle:
            if handle.read(6) != b"\x93NUMPY":
                return None
            major = handle.read(2)[0]
            size_fmt = "<H" if major == 1 else "<I"
            (header_len,) = struct.unpack(size_fmt, handle.read(struct.calcsize(size_fmt)))
            header = ast.literal_eval(handle.read(header_len).decode("latin1"))
        shape = header.get("shape") if isinstance(header, dict) else None
        return tuple(int(x) for x in shape) if isinstance(shape, tuple) else None
    except (OSError, ValueError, SyntaxError, struct.error, IndexError):
        return None


def find_index_csv(npy_path: Path) -> tuple[Path | None, str | None]:
    """Locate the molecule index for a matrix.

    Two layouts are accepted:

    * ``<stem>.csv`` written by ``/api/encode`` — ``name,smiles,zao0,zao1,…``;
    * ``<stem>_index.csv`` written by ``examples/stream_encode_library.py`` —
      ``index,name,smiles,ok`` (the vectors live only in the ``.npy``).
    """
    same = npy_path.with_suffix(".csv")
    if same.is_file():
        return same, "embedding_csv"
    side = npy_path.with_name(f"{npy_path.stem}_index.csv")
    if side.is_file():
        return side, "index_csv"
    return None, None


_DESCRIBE_CACHE_LOCK = threading.Lock()
_DESCRIBE_CACHE: OrderedDict[Path, tuple[tuple[Any, ...], dict[str, Any]]] = OrderedDict()
_DESCRIBE_CACHE_MAX_ENTRIES = 512
_NON_LIBRARY_CSV_CACHE: OrderedDict[tuple[Path, int, int], bool] = OrderedDict()
_NON_LIBRARY_CSV_CACHE_MAX_ENTRIES = 4096
_NON_LIBRARY_OUTPUT_CSV_PREFIXES = (
    "pred_",
    "cluster_",
    "search_",
    "scaffold_",
    "egmof_",
)


def _describe_cache_get(cache_key: Path, cache_sig: tuple[Any, ...]) -> dict[str, Any] | None:
    with _DESCRIBE_CACHE_LOCK:
        cached = _DESCRIBE_CACHE.get(cache_key)
        if cached is not None and cached[0] == cache_sig:
            _DESCRIBE_CACHE.move_to_end(cache_key)
            return dict(cached[1])
    return None


def _describe_cache_set(cache_key: Path, cache_sig: tuple[Any, ...], info: dict[str, Any]) -> None:
    with _DESCRIBE_CACHE_LOCK:
        _DESCRIBE_CACHE[cache_key] = (cache_sig, dict(info))
        _DESCRIBE_CACHE.move_to_end(cache_key)
        while len(_DESCRIBE_CACHE) > _DESCRIBE_CACHE_MAX_ENTRIES:
            _DESCRIBE_CACHE.popitem(last=False)


def clear_library_description_cache() -> None:
    """Clear cached ``describe_library`` and negative non-library CSV metadata."""
    with _DESCRIBE_CACHE_LOCK:
        _DESCRIBE_CACHE.clear()
        _NON_LIBRARY_CSV_CACHE.clear()


def describe_library(npy_path: Path) -> dict[str, Any]:
    """Metadata for one ``.npy`` matrix and its molecule index CSV."""
    csv_path, layout = find_index_csv(npy_path)
    stat = npy_path.stat()
    csv_sig: tuple[Any, ...] = (None, None, None, None)
    if csv_path is not None:
        try:
            csv_stat = csv_path.stat()
            csv_sig = (str(csv_path), layout, csv_stat.st_mtime_ns, csv_stat.st_size)
        except OSError:
            csv_path, layout = None, None
    cache_key = npy_path.resolve()
    cache_sig = (stat.st_mtime_ns, stat.st_size, csv_sig)
    cached_info = _describe_cache_get(cache_key, cache_sig)
    if cached_info is not None:
        return cached_info

    info: dict[str, Any] = {
        "stem": npy_path.stem,
        "npy_name": npy_path.name,
        "csv_name": csv_path.name if csv_path else None,
        "layout": layout,
        "size_kb": round(stat.st_size / 1024, 1),
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
        "mtime_epoch": stat.st_mtime,
        "n_molecules": None,
        "dim": None,
        "usable": False,
        "health": "unpaired_npy" if csv_path is None else "invalid",
        "reason": "缺少同名 .csv 或 _index.csv 索引（名称与 SMILES），无法回溯分子",
    }
    if csv_path is None:
        _describe_cache_set(cache_key, cache_sig, info)
        return info

    header = read_library_header(csv_path)
    rows = _count_csv_rows(csv_path)
    shape = npy_shape(npy_path)
    if layout == "embedding_csv":
        dim = header_dim(header)
        info.update({"n_molecules": rows, "dim": dim or None})
        if len(header) < 2 or header[0] != "name" or header[1] != "smiles":
            info["reason"] = "CSV 表头不是 name,smiles,zao0…，可能不是编码输出"
            _describe_cache_set(cache_key, cache_sig, info)
            return info
        if dim == 0:
            info["reason"] = "CSV 中没有 zao* 向量列"
            _describe_cache_set(cache_key, cache_sig, info)
            return info
    else:
        dim = shape[1] if shape and len(shape) == 2 else 0
        info.update({"n_molecules": rows, "dim": dim or None})
        if "name" not in header or "smiles" not in header:
            info["reason"] = "_index.csv 缺少 name / smiles 列"
            _describe_cache_set(cache_key, cache_sig, info)
            return info
        if not dim:
            info["reason"] = ".npy 不是二维矩阵"
            _describe_cache_set(cache_key, cache_sig, info)
            return info
    if rows == 0:
        info["reason"] = "CSV 中没有数据行"
    elif shape and shape[0] != rows:
        info["reason"] = f".npy 有 {shape[0]} 行，索引有 {rows} 行，两者不匹配"
    else:
        info.update({"usable": True, "health": "healthy", "reason": "可用"})
    _describe_cache_set(cache_key, cache_sig, info)
    return info


def describe_orphaned_library_csv(
    csv_path: Path,
    *,
    _stat: os.stat_result | None = None,
    _resolved_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return metadata if ``csv_path`` looks like a library index CSV whose ``.npy`` is missing."""
    name = csv_path.name
    if name.startswith("._") or not name.endswith(".csv"):
        return None
    if name.endswith("_index.csv"):
        stem = name[: -len("_index.csv")]
        layout = "index_csv"
    else:
        stem = csv_path.stem
        layout = "embedding_csv"
    if not stem:
        return None

    if _stat is None:
        try:
            stat = csv_path.stat()
        except OSError:
            return None
    else:
        stat = _stat

    cache_key = _resolved_path if _resolved_path is not None else csv_path.resolve()
    cache_sig = ("orphan_csv", layout, stat.st_mtime_ns, stat.st_size)
    neg_key = (cache_key, stat.st_mtime_ns, stat.st_size)
    with _DESCRIBE_CACHE_LOCK:
        if neg_key in _NON_LIBRARY_CSV_CACHE:
            _NON_LIBRARY_CSV_CACHE.move_to_end(neg_key)
            return None
        cached = _DESCRIBE_CACHE.get(cache_key)
        if cached is not None and cached[0] == cache_sig:
            _DESCRIBE_CACHE.move_to_end(cache_key)
            return dict(cached[1])

    try:
        header = read_library_header(csv_path)
    except (OSError, UnicodeDecodeError, csv.Error):
        header = []

    is_lib_csv = False
    dim: int | None = None
    if layout == "index_csv":
        is_lib_csv = "name" in header and "smiles" in header
    else:
        d = header_dim(header)
        if len(header) >= 2 and header[0] == "name" and header[1] == "smiles" and d > 0:
            is_lib_csv = True
            dim = d

    if not is_lib_csv:
        with _DESCRIBE_CACHE_LOCK:
            _DESCRIBE_CACHE.pop(cache_key, None)
            _NON_LIBRARY_CSV_CACHE[neg_key] = True
            _NON_LIBRARY_CSV_CACHE.move_to_end(neg_key)
            while len(_NON_LIBRARY_CSV_CACHE) > _NON_LIBRARY_CSV_CACHE_MAX_ENTRIES:
                _NON_LIBRARY_CSV_CACHE.popitem(last=False)
        return None

    try:
        rows = _count_csv_rows(csv_path)
    except OSError:
        rows = None

    info: dict[str, Any] = {
        "stem": stem,
        "npy_name": None,
        "csv_name": name,
        "layout": layout,
        "size_kb": round(stat.st_size / 1024, 1),
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
        "mtime_epoch": stat.st_mtime,
        "n_molecules": rows,
        "dim": dim,
        "usable": False,
        "health": "orphaned_csv",
        "reason": f"缺少配套的 {stem}.npy 向量文件（孤立索引 CSV）",
    }
    _describe_cache_set(cache_key, cache_sig, info)
    return info


def discover_orphaned_library_csvs(outputs_dir: Path) -> list[dict[str, Any]]:
    """Detect library ``.csv`` / ``_index.csv`` files in ``outputs/`` without a matching ``.npy``."""
    if not outputs_dir.is_dir():
        return []
    resolved_dir = outputs_dir.resolve()
    npy_stems: set[str] = set()
    csv_candidates: list[tuple[str, Path, os.stat_result | None, Path | None]] = []
    try:
        with os.scandir(outputs_dir) as it:
            for entry in it:
                name = entry.name
                if name.startswith("._"):
                    continue
                if name.endswith(".npy"):
                    try:
                        if entry.is_file():
                            npy_stems.add(name[:-4])
                    except OSError:
                        continue
                elif name.endswith(".csv"):
                    if name.startswith(_NON_LIBRARY_OUTPUT_CSV_PREFIXES):
                        continue
                    try:
                        if not entry.is_file():
                            continue
                        is_link = entry.is_symlink()
                        st = entry.stat(follow_symlinks=True)
                    except OSError:
                        continue
                    resolved_path = None if is_link else (resolved_dir / name)
                    csv_candidates.append((name, Path(entry.path), st, resolved_path))
    except OSError:
        return []

    orphans: list[dict[str, Any]] = []
    for name, p, st, resolved_path in csv_candidates:
        stem = name[: -len("_index.csv")] if name.endswith("_index.csv") else name[:-4]
        if stem in npy_stems:
            continue
        desc = describe_orphaned_library_csv(p, _stat=st, _resolved_path=resolved_path)
        if desc:
            orphans.append(desc)
    orphans.sort(key=lambda item: item.get("mtime_epoch", 0), reverse=True)
    return orphans


def _library_sort_key(item: dict[str, Any]) -> tuple[int, float]:
    """Rank usable libraries first, then unpaired/invalid .npy files, then orphaned CSVs."""
    if item.get("usable"):
        tier = 0
    elif item.get("health") == "orphaned_csv":
        tier = 2
    else:
        tier = 1
    return (tier, -float(item.get("mtime_epoch") or 0.0))


def discover_libraries(
    outputs_dir: Path,
    limit: int = 60,
    *,
    include_orphans: bool = True,
) -> list[dict[str, Any]]:
    """All embedding libraries (and optional orphaned library CSVs) in ``outputs/``, usable first then newest first."""
    if limit <= 0 or not outputs_dir.is_dir():
        return []
    npy_entries: list[tuple[float, Path]] = []
    try:
        with os.scandir(outputs_dir) as it:
            for entry in it:
                name = entry.name
                if name.startswith("._") or not name.endswith(".npy"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    mtime = entry.stat().st_mtime
                except OSError:
                    continue
                npy_entries.append((mtime, Path(entry.path)))
    except OSError:
        return []
    npy_entries.sort(key=lambda pair: pair[0], reverse=True)

    items: list[dict[str, Any]] = []
    usable_count = 0
    for _mtime, p in npy_entries:
        info = describe_library(p)
        items.append(info)
        if info.get("usable"):
            usable_count += 1
            if usable_count >= limit:
                break
    if include_orphans and usable_count < limit:
        orphans = discover_orphaned_library_csvs(outputs_dir)
        if orphans:
            items.extend(orphans)
    items.sort(key=_library_sort_key)
    return items[:limit]


def resolve_library(outputs_dir: Path, stem: str) -> tuple[Path, Path]:
    """Validate ``stem`` and return its ``(npy_path, csv_path)`` inside ``outputs/``."""
    if not stem or "/" in stem or "\\" in stem or ".." in stem:
        raise LibraryError("库名称不合法")
    npy_path = (outputs_dir / f"{stem}.npy").resolve()
    if outputs_dir.resolve() not in npy_path.parents:
        raise LibraryError("库名称不合法")
    if not npy_path.is_file():
        raise LibraryError(f"找不到向量文件 {stem}.npy")
    csv_path, _layout = find_index_csv(npy_path)
    if csv_path is None:
        raise LibraryError(f"找不到索引文件 {stem}.csv 或 {stem}_index.csv")
    return npy_path, csv_path.resolve()


def read_library_index_with_ok(csv_path: Path) -> tuple[list[str], list[str], list[bool] | None]:
    """Names, SMILES, and optional ``ok`` flags from a library CSV, skipping vector columns."""
    names: list[str] = []
    smiles: list[str] = []
    with csv_path.open("rb", buffering=1 << 20) as handle:
        header_line = handle.readline()
        if not header_line:
            raise LibraryError("索引 CSV 为空")
        header = next(csv.reader([header_line.decode("utf-8")]), None)
        if header is None:
            raise LibraryError("索引 CSV 为空")
        cols = [c.strip() for c in header]
        try:
            i_name, i_smi = cols.index("name"), cols.index("smiles")
        except ValueError as exc:
            raise LibraryError("索引 CSV 缺少 name / smiles 列") from exc
        i_ok = cols.index("ok") if "ok" in cols else None
        ok_flags: list[bool] | None = [] if i_ok is not None else None

        need = max(i_name, i_smi, i_ok if i_ok is not None else -1) + 1
        for raw_line in handle:
            if raw_line in (b"", b"\n", b"\r\n", b"\r"):
                continue
            pos = -1
            for _ in range(need):
                pos = raw_line.find(b",", pos + 1)
                if pos == -1:
                    break
            prefix = raw_line[:pos] if pos != -1 else raw_line.rstrip(b"\r\n")
            if b'"' not in prefix:
                row = prefix.decode("utf-8").split(",")
            else:
                lines = itertools.chain(
                    (raw_line.decode("utf-8"),),
                    (line.decode("utf-8") for line in handle),
                )
                row = next(csv.reader(lines), [])
                if not row:
                    continue
            names.append(unsanitize_csv_cell(row[i_name]) if len(row) > i_name else "")
            smiles.append(unsanitize_csv_cell(row[i_smi]) if len(row) > i_smi else "")
            if ok_flags is not None and i_ok is not None:
                raw_ok = row[i_ok].strip().lower() if len(row) > i_ok else ""
                if raw_ok in ("1", "true"):
                    ok_flags.append(True)
                elif raw_ok in ("0", "false"):
                    ok_flags.append(False)
                else:
                    ok_flags = None
    return names, smiles, ok_flags


def read_library_index(csv_path: Path) -> tuple[list[str], list[str]]:
    """Names and SMILES from a library CSV (either layout), skipping vector columns."""
    names, smiles, _ = read_library_index_with_ok(csv_path)
    return names, smiles


# ---------------------------------------------------------------------------
# Numeric helpers (numpy imported lazily)
# ---------------------------------------------------------------------------


def load_matrix(npy_path: Path):
    """Load an embedding matrix as float32, rejecting anything not 2-D."""
    import numpy as np

    mat = np.load(npy_path, allow_pickle=False)
    if mat.ndim != 2:
        raise LibraryError(f"{npy_path.name} 不是二维矩阵（shape={mat.shape}）")
    if mat.shape[0] > MAX_LIBRARY_ROWS:
        raise LibraryError(f"库过大（{mat.shape[0]} 行 > {MAX_LIBRARY_ROWS} 行上限）")
    return np.ascontiguousarray(mat, dtype=np.float32)


def valid_row_mask(mat):
    """Rows that actually carry an embedding (failed molecules are all-NaN)."""
    import numpy as np

    return ~np.isnan(mat).any(axis=1)


def finite_row_mask(mat):
    """Rows whose embedding values are all finite (excludes NaN and Inf)."""
    import numpy as np

    if hasattr(np, "isfinite"):
        return np.isfinite(mat).all(axis=1)
    return valid_row_mask(mat)


def build_library_smiles_lookup(
    lib_smiles: list[str],
    valid_mask: Any,
) -> tuple[dict[str, int], set[str]]:
    """Build ``(valid_lookup, all_seen)`` for repeated SMILES matching against a library."""
    valid_lookup: dict[str, int] = {}
    all_seen: set[str] = set()
    for idx, raw_smi in enumerate(lib_smiles):
        smi = raw_smi.strip() if isinstance(raw_smi, str) else ""
        if not smi:
            continue
        all_seen.add(smi)
        if bool(valid_mask[idx]) and smi not in valid_lookup:
            valid_lookup[smi] = idx
    return valid_lookup, all_seen


def match_library_smiles(
    lib_smiles: list[str],
    valid_mask: Any,
    query_smiles: list[str],
    *,
    lookup: tuple[dict[str, int], set[str]] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Match ``query_smiles`` against a library's index and validity mask without loading vectors."""
    total = len(query_smiles)
    if cancel_event is not None and cancel_event.is_set():
        return {
            "matched": 0,
            "total": total,
            "unmatched": total,
            "invalid_hits": 0,
            "matched_indices": {},
            "unmatched_smiles": [],
        }

    if lookup is None:
        valid_lookup, all_seen = build_library_smiles_lookup(lib_smiles, valid_mask)
    else:
        valid_lookup, all_seen = lookup

    matched_indices: dict[str, int] = {}
    unmatched_smiles: list[str] = []
    unmatched_seen: set[str] = set()
    matched_count = 0
    invalid_hits = 0

    for idx, raw_q in enumerate(query_smiles):
        if cancel_event is not None and (idx & 31) == 0 and cancel_event.is_set():
            break
        q = raw_q.strip() if isinstance(raw_q, str) else ""
        row_idx = valid_lookup.get(q) if q else None
        if row_idx is not None:
            matched_count += 1
            matched_indices[raw_q] = row_idx
            if q != raw_q and q not in matched_indices:
                matched_indices[q] = row_idx
        else:
            if q and q in all_seen:
                invalid_hits += 1
            key = q or raw_q
            if key not in unmatched_seen:
                unmatched_seen.add(key)
                unmatched_smiles.append(raw_q)

    return {
        "matched": matched_count,
        "total": total,
        "unmatched": total - matched_count,
        "invalid_hits": invalid_hits,
        "matched_indices": matched_indices,
        "unmatched_smiles": unmatched_smiles,
    }


def _has_any_finite_row_chunked(matrix: Any, chunk_rows: int = 4096) -> bool:
    """Return True as soon as any row in a 2-D array/memmap is all-finite."""
    import numpy as np

    n_rows = int(matrix.shape[0])
    if n_rows == 0:
        return False
    chunk_size = max(int(chunk_rows), 1)
    has_isfinite = hasattr(np, "isfinite")
    # Probe a small leading slice first so normal libraries exit immediately
    # without paging in a full 4,096-row chunk.
    probe = min(64, n_rows, chunk_size)
    start = 0
    step = probe
    while start < n_rows:
        end = min(start + step, n_rows)
        chunk = matrix[start:end]
        if has_isfinite:
            if bool(np.isfinite(chunk).all(axis=1).any()):
                return True
        elif bool((~np.isnan(chunk).any(axis=1)).any()):
            return True
        start = end
        step = chunk_size
    return False


def load_raw_library_embeddings_from_paths(
    npy_path: Path,
    csv_path: Path,
    query_smiles: list[str],
    *,
    stem: str | None = None,
    lib_smiles: Sequence[str] | None = None,
    valid_mask: Any = None,
) -> dict[str, Any]:
    """Load raw unnormalized embeddings for ``query_smiles`` from an explicit ``.npy`` + CSV pair.

    Uses memory-mapped reads so memory usage scales with matched query rows
    rather than total library size. Never L2-normalizes vectors. Rows
    containing NaN or non-finite values are excluded from the matched map so
    callers can fall back cleanly to fresh encoding.
    """
    import numpy as np

    label = stem or npy_path.stem
    if lib_smiles is None:
        _names, resolved_smiles, ok_flags = read_library_index_with_ok(csv_path)
        resolved_mask: Any = ok_flags if valid_mask is None else valid_mask
    else:
        resolved_smiles = lib_smiles
        resolved_mask = valid_mask

    matrix = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    try:
        if matrix.ndim != 2:
            raise LibraryError(f"{npy_path.name} 不是二维矩阵（shape={matrix.shape}）")
        n_rows = int(matrix.shape[0])
        dim = int(matrix.shape[1])
        if n_rows > MAX_LIBRARY_ROWS:
            raise LibraryError(f"库过大（{n_rows} 行 > {MAX_LIBRARY_ROWS} 行上限）")
        if n_rows != len(resolved_smiles):
            raise LibraryError(
                f"{label}: .npy 有 {n_rows} 行，.csv 有 {len(resolved_smiles)} 行，两者不匹配"
            )
        if resolved_mask is not None and len(resolved_mask) != n_rows:
            raise LibraryError(
                f"{label}: valid_mask 有 {len(resolved_mask)} 行，.npy 有 {n_rows} 行，两者不匹配"
            )

        query_set: set[str] = set()
        for raw_q in query_smiles:
            q = raw_q.strip() if isinstance(raw_q, str) else ""
            if q:
                query_set.add(q)

        seen_in_lib: set[str] = set()
        candidates: dict[str, list[int]] = {}
        if query_set:
            for idx, raw_smi in enumerate(resolved_smiles):
                smi = raw_smi.strip() if isinstance(raw_smi, str) else ""
                if not smi or smi not in query_set:
                    continue
                seen_in_lib.add(smi)
                if resolved_mask is None or bool(resolved_mask[idx]):
                    candidates.setdefault(smi, []).append(idx)

        has_isfinite = hasattr(np, "isfinite")
        resolved_vectors: dict[str, Any] = {}
        invalid_checked_rows: set[int] = set()
        for smi, row_indices in candidates.items():
            for row_idx in row_indices:
                vec = np.array(matrix[row_idx], dtype=np.float32, copy=True)
                is_finite = (
                    bool(np.isfinite(vec).all())
                    if has_isfinite
                    else bool((~np.isnan(vec)).all())
                )
                if is_finite:
                    resolved_vectors[smi] = vec
                    break
                invalid_checked_rows.add(row_idx)

        embeddings: dict[str, Any] = {}
        unmatched_smiles: list[str] = []
        unmatched_seen: set[str] = set()
        matched_count = 0
        invalid_hits = 0

        for raw_q in query_smiles:
            q = raw_q.strip() if isinstance(raw_q, str) else ""
            vec = resolved_vectors.get(q) if q else None
            if vec is not None:
                matched_count += 1
                if raw_q not in embeddings:
                    embeddings[raw_q] = vec.copy() if hasattr(vec, "copy") else list(vec)
                if q != raw_q and q not in embeddings:
                    embeddings[q] = vec.copy() if hasattr(vec, "copy") else list(vec)
            else:
                if q and q in seen_in_lib:
                    invalid_hits += 1
                key = q or raw_q
                if key not in unmatched_seen:
                    unmatched_seen.add(key)
                    unmatched_smiles.append(raw_q)

        if matched_count == 0 and not _has_any_finite_row_chunked(matrix):
            raise LibraryError(f"{label}: 没有成功编码的分子（全部为 NaN）")

        if resolved_mask is not None:
            base_valid = (
                int(resolved_mask.sum())
                if hasattr(resolved_mask, "sum")
                else sum(1 for v in resolved_mask if v)
            )
            valid_count = max(0, base_valid - len(invalid_checked_rows))
        else:
            valid_count = max(0, n_rows - len(invalid_checked_rows))

        total = len(query_smiles)
        return {
            "stem": label,
            "dim": dim,
            "library_rows": n_rows,
            "library_valid_rows": valid_count,
            "matched": matched_count,
            "total": total,
            "unmatched": total - matched_count,
            "invalid_hits": invalid_hits,
            "unmatched_smiles": unmatched_smiles,
            "embeddings": embeddings,
        }
    finally:
        mm = getattr(matrix, "_mmap", None)
        if mm is not None:
            mm.close()


def load_raw_library_embeddings(
    outputs_dir: Path,
    stem: str,
    query_smiles: list[str],
    *,
    lib_smiles: Sequence[str] | None = None,
    valid_mask: Any = None,
) -> dict[str, Any]:
    """Resolve ``outputs/<stem>.npy`` and return raw unnormalized embeddings for matched SMILES."""
    npy_path, csv_path = resolve_library(outputs_dir, stem)
    return load_raw_library_embeddings_from_paths(
        npy_path,
        csv_path,
        query_smiles,
        stem=stem,
        lib_smiles=lib_smiles,
        valid_mask=valid_mask,
    )


def valid_row_mask_chunked(npy_path: Path, chunk_rows: int = 4096):
    """Compute row validity from a ``.npy`` matrix in bounded mmap chunks."""
    import numpy as np

    chunk_size = max(int(chunk_rows), 1)
    mat = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    try:
        if mat.ndim != 2:
            raise LibraryError(f"{npy_path.name} 不是二维矩阵（shape={mat.shape}）")
        n_rows = int(mat.shape[0])
        if n_rows > MAX_LIBRARY_ROWS:
            raise LibraryError(f"库过大（{n_rows} 行 > {MAX_LIBRARY_ROWS} 行上限）")
        mask = np.empty(n_rows, dtype=bool)
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            mask[start:end] = ~np.isnan(mat[start:end]).any(axis=1)
        return mask
    finally:
        mm = getattr(mat, "_mmap", None)
        if mm is not None:
            mm.close()


def normalize_rows(mat):
    """L2-normalise each row; zero rows stay zero instead of becoming NaN."""
    import numpy as np

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms > 1e-12, norms, 1.0)


def cosine_scores(query, unit_mat):
    """Cosine similarity of one vector against an already row-normalised matrix."""
    import numpy as np

    q = np.asarray(query, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise LibraryError("查询向量为零向量，无法计算余弦相似度")
    return np.clip(unit_mat @ (q / norm), -1.0, 1.0)


def batch_top_k_cosine(
    queries,
    unit_mat,
    k: int,
    chunk_rows: int = 16_384,
    on_chunk: Callable[[int, int], None] | None = None,
):
    """Exact top-``k`` cosine retrieval for a batch of queries via chunked SGEMM.

    Normalises each row of ``queries`` (raising :class:`LibraryError` on any
    zero-norm query vector), scans ``unit_mat`` in row chunks of at most
    ``chunk_rows`` using level-3 BLAS SGEMM (``Q_unit @ chunk.T``), clips
    scores to ``[-1.0, 1.0]`` in ``float32``, and merges the running top-``k``
    candidates per query with exact :func:`top_k_indices` tie-breaking
    (descending ``float32`` score, ascending library row index).

    Returns ``(indices, scores)`` with shapes ``(n_queries, k_eff)`` and dtypes
    ``(int64, float32)``, where ``k_eff = min(max(int(k), 0), unit_mat.shape[0])``.
    If ``on_chunk`` is provided, it is invoked as ``on_chunk(done_rows, total_rows)``
    after each chunk so callers can check cancellation and advance progress.
    """
    import numpy as np

    q_mat = np.asarray(queries, dtype=np.float32)
    if q_mat.ndim != 2:
        raise LibraryError(f"查询矩阵必须为二维（shape={q_mat.shape}）")
    u_mat = np.asarray(unit_mat, dtype=np.float32)
    if u_mat.ndim != 2:
        raise LibraryError(f"库矩阵必须为二维（shape={u_mat.shape}）")

    n_queries, q_dim = int(q_mat.shape[0]), int(q_mat.shape[1])
    n_rows, u_dim = int(u_mat.shape[0]), int(u_mat.shape[1])
    if q_dim != u_dim:
        raise LibraryError(f"查询向量维度不匹配（{q_dim} != {u_dim}）")

    if n_queries == 0:
        return np.empty((0, 0), dtype=np.int64), np.empty((0, 0), dtype=np.float32)

    norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
    if bool(np.any(norms <= 1e-12)):
        raise LibraryError("查询向量为零向量，无法计算余弦相似度")
    q_unit = (q_mat / norms).astype(np.float32, copy=False)

    k_eff = min(max(int(k), 0), n_rows)
    if k_eff == 0:
        return np.empty((n_queries, 0), dtype=np.int64), np.empty((n_queries, 0), dtype=np.float32)

    chunk_size = max(int(chunk_rows), 1)
    best_idx: list[Any] = [None] * n_queries
    best_scores: list[Any] = [None] * n_queries
    f32_lo = np.float32(-1.0)
    f32_hi = np.float32(1.0)

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = u_mat[start:end]
        chunk_len = end - start
        take = min(k_eff, chunk_len)

        chunk_scores = q_unit @ chunk.T
        np.clip(chunk_scores, f32_lo, f32_hi, out=chunk_scores)

        for q in range(n_queries):
            row_scores = chunk_scores[q]
            if take < chunk_len:
                neg = -row_scores
                part = np.argpartition(neg, take - 1)
                thresh = row_scores[part[take - 1]]
                if not np.isnan(thresh):
                    above = np.flatnonzero(row_scores > thresh)
                    rem = take - int(above.size)
                    if rem > 0:
                        eq = np.flatnonzero(row_scores == thresh)[:rem]
                        cand_local = np.concatenate((above, eq)) if above.size else eq
                    else:
                        cand_local = above
                else:
                    cand_local = np.argsort(neg, kind="stable")[:take]
            else:
                cand_local = np.arange(chunk_len, dtype=np.int64)

            cand_idx = cand_local.astype(np.int64, copy=False) + start
            cand_sc = row_scores[cand_local]

            if best_idx[q] is None:
                comb_idx = cand_idx
                comb_sc = cand_sc
            else:
                comb_idx = np.concatenate((best_idx[q], cand_idx))
                comb_sc = np.concatenate((best_scores[q], cand_sc))

            order = np.lexsort((comb_idx, -comb_sc))[:k_eff]
            best_idx[q] = comb_idx[order]
            best_scores[q] = comb_sc[order]

        if on_chunk is not None:
            on_chunk(end, n_rows)

    return np.vstack(best_idx), np.vstack(best_scores)


def top_k_indices(scores, k: int, exclude: set[int] | None = None) -> list[int]:
    """Indices of the ``k`` highest scores, descending, skipping ``exclude``."""
    import numpy as np

    exclude = exclude or set()
    k = max(int(k), 0)
    arr = np.asarray(scores, dtype=np.float32)
    n = int(arr.size)
    if k == 0 or n == 0:
        return []

    valid_exclude = {i for i in exclude if 0 <= i < n}
    need = min(n, k + len(valid_exclude))
    neg = -arr

    if need < n:
        part = np.argpartition(neg, need - 1)
        thresh = arr[part[need - 1]]
        if not np.isnan(thresh):
            picked: list[int] = []
            above = np.flatnonzero(arr > thresh)
            if above.size:
                above_order = above[np.argsort(neg[above], kind="stable")]
                for idx in above_order:
                    i = int(idx)
                    if i in valid_exclude:
                        continue
                    picked.append(i)
                    if len(picked) >= k:
                        return picked
            for idx in np.flatnonzero(arr == thresh):
                i = int(idx)
                if i in valid_exclude:
                    continue
                picked.append(i)
                if len(picked) >= k:
                    break
            return picked

    order = np.argsort(neg, kind="stable")
    picked = []
    for idx in order:
        i = int(idx)
        if i in valid_exclude:
            continue
        picked.append(i)
        if len(picked) >= k:
            break
    return picked


def _orthonormalize_columns(mat):
    """In-place twice-reorthogonalised Modified Gram-Schmidt (low scratch).

    Avoids the ~8x internal LAPACK copy buffer that ``np.linalg.qr`` allocates
    on tall-skinny matrices such as ``(50_000, 10)``.
    """
    import numpy as np

    ncols = int(mat.shape[1])
    for j in range(ncols):
        col = mat[:, j]
        for _ in range(2):
            if j > 0:
                prev = mat[:, :j]
                col -= prev @ (prev.T @ col)
        norm = float(np.linalg.norm(col))
        if norm > 1e-12:
            col /= norm
        else:
            col[:] = 0.0
    return mat


def pca_2d(mat) -> tuple[list[list[float]], list[float]]:
    """Two leading principal components plus their explained-variance ratios.

    Uses exact thin SVD when ``min(n, d) <= 12`` and deterministic pure-NumPy
    randomized SVD (Halko-Martinsson-Tropp subspace iteration with ``l=10``,
    ``q=2`` power iterations, fixed seed ``0``) for larger matrices so high-
    dimensional libraries stay fast and memory-safe.
    """
    import numpy as np

    arr = np.asarray(mat)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float32, copy=False)

    n = int(arr.shape[0])
    if n == 0:
        return [], [0.0, 0.0]
    if n == 1:
        return [[0.0, 0.0]], [1.0, 0.0]

    d = int(arr.shape[1])
    mean = arr.mean(axis=0, keepdims=True, dtype=np.float64).astype(arr.dtype)
    centered = arr - mean

    total_var = float(np.einsum("ij,ij->", centered, centered, dtype=np.float64))
    if total_var <= 1e-12:
        total_var = 1.0

    if min(n, d) <= 12:
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(2, int(vt.shape[0]))
        coords = centered @ vt[:k].T
    else:
        l_subspace = 10
        rng = np.random.default_rng(0)
        omega = rng.standard_normal((d, l_subspace), dtype=centered.dtype)
        q_mat = _orthonormalize_columns(centered @ omega)
        for _ in range(2):
            z_mat = _orthonormalize_columns(centered.T @ q_mat)
            del q_mat
            q_mat = _orthonormalize_columns(centered @ z_mat)
        b_mat = q_mat.T @ centered
        u_b, s, vt = np.linalg.svd(b_mat, full_matrices=False)
        k = min(2, int(vt.shape[0]))
        coords = q_mat @ (u_b[:, :k] * s[:k])

    for j in range(k):
        if s[j] > 0:
            row = vt[j]
            if row.size and row[int(np.argmax(np.abs(row)))] < 0:
                coords[:, j] = -coords[:, j]

    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((n, 2 - coords.shape[1]), dtype=centered.dtype)])

    var = s[:k].astype(np.float64) ** 2
    ratio = [float(var[i] / total_var) if i < len(var) else 0.0 for i in range(2)]
    return coords.tolist(), ratio


# ---------------------------------------------------------------------------
# k-means (k-means++ seeding, Lloyd iterations) on L2-normalised rows
# ---------------------------------------------------------------------------


def _kmeans_plus_plus(mat, k: int, rng, sq_norms=None):
    import numpy as np

    n = mat.shape[0]
    if sq_norms is None:
        sq_norms = np.einsum("ij,ij->i", mat, mat)
    two = np.float32(2.0)
    zero = np.float32(0.0)
    centers = np.empty((k, mat.shape[1]), dtype=np.float32)
    centers[0] = mat[rng.integers(n)]
    closest = sq_norms - two * (mat @ centers[0]) + np.float32(np.dot(centers[0], centers[0]))
    np.maximum(closest, zero, out=closest)
    for j in range(1, k):
        total = float(closest.sum())
        if total <= 1e-12:
            centers[j] = mat[rng.integers(n)]
        else:
            centers[j] = mat[int(rng.choice(n, p=closest / total))]
        if j + 1 < k:
            cj = centers[j]
            dist_j = sq_norms - two * (mat @ cj) + np.float32(np.dot(cj, cj))
            np.maximum(dist_j, zero, out=dist_j)
            np.minimum(closest, dist_j, out=closest)
    return centers


def _lloyd(mat, centers, max_iter: int, sq_norms=None):
    import numpy as np

    n, d = int(mat.shape[0]), int(mat.shape[1])
    k = int(centers.shape[0])
    labels = np.zeros(n, dtype=np.int32)
    if sq_norms is None:
        sq_norms = np.einsum("ij,ij->i", mat, mat)
    neg_two = np.float32(-2.0)
    zero = np.float32(0.0)
    one = np.float32(1.0)
    chunk_size = min(n, 2048)
    one_hot = np.empty((chunk_size, k), dtype=centers.dtype)
    chunk_rows = np.arange(chunk_size, dtype=np.intp)
    rel_dist = None
    converged = False

    for _ in range(max_iter):
        # ||x-c||² = ||x||² - 2x·c + ||c||²; omit ||x||² during argmin.
        rel_dist = mat @ centers.T
        rel_dist *= neg_two
        rel_dist += np.einsum("ij,ij->i", centers, centers)[None, :]
        new_labels = np.argmin(rel_dist, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            converged = True
            break
        labels = new_labels
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros((k, d), dtype=centers.dtype)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            size = end - start
            oh = one_hot[:size]
            oh.fill(zero)
            oh[chunk_rows[:size], labels[start:end]] = one
            sums += oh.T @ mat[start:end]
        non_empty = counts > 0
        centers[non_empty] = sums[non_empty] / counts[non_empty, None].astype(centers.dtype)

    if not converged or rel_dist is None:
        rel_dist = mat @ centers.T
        rel_dist *= neg_two
        rel_dist += np.einsum("ij,ij->i", centers, centers)[None, :]
    inertia = float(np.maximum(np.min(rel_dist, axis=1) + sq_norms, zero).sum())
    return labels, centers, inertia


def kmeans(mat, k: int, seed: int = 0, n_init: int = 4, max_iter: int = 80):
    """Spherical-ish k-means: Lloyd on L2-normalised rows, best of ``n_init`` seeds.

    Returns ``(labels, centers, inertia)``. ``k`` is clamped to the row count.
    """
    import numpy as np

    n = int(mat.shape[0])
    if n == 0:
        raise LibraryError("没有可用于聚类的分子")
    k = max(1, min(int(k), n))
    sq_norms = np.einsum("ij,ij->i", mat, mat)
    best: tuple[Any, Any, float] | None = None
    for attempt in range(max(1, int(n_init))):
        rng = np.random.default_rng(seed + attempt)
        centers = _kmeans_plus_plus(mat, k, rng, sq_norms=sq_norms)
        labels, centers, inertia = _lloyd(mat, centers, max_iter, sq_norms=sq_norms)
        if best is None or inertia < best[2]:
            best = (labels, centers, inertia)
    return best  # type: ignore[return-value]


def silhouette_cosine(mat, labels) -> float | None:
    """Mean silhouette over cosine distance, or ``None`` when it is not defined."""
    import numpy as np

    if mat.ndim != 2:
        return None
    n = int(mat.shape[0])
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1 or labels_arr.shape[0] != n:
        return None
    uniq, inv, counts = np.unique(labels_arr, return_inverse=True, return_counts=True)
    if n > SILHOUETTE_MAX_ROWS or uniq.size < 2 or n <= uniq.size:
        return None

    dist = np.clip(1.0 - (mat @ mat.T), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    one_hot = np.zeros((n, uniq.size), dtype=np.float64)
    rows = np.arange(n)
    one_hot[rows, inv] = 1.0

    cluster_sums = dist @ one_hot
    cluster_means = cluster_sums / counts[None, :]
    cluster_means[rows, inv] = np.inf
    b = cluster_means.min(axis=1)

    own_counts = counts[inv] - 1
    own_sums = cluster_sums[rows, inv]
    a = np.divide(own_sums, own_counts, out=np.zeros(n, dtype=np.float64), where=own_counts > 0)

    denom = np.maximum(a, b)
    scores = np.zeros(n, dtype=np.float64)
    valid = (own_counts > 0) & (denom > 1e-12)
    np.divide(b - a, denom, out=scores, where=valid)
    return float(scores.mean())


def cluster_representatives(mat, labels, centers) -> dict[int, int]:
    """For each cluster, the row index closest to its centroid."""
    import numpy as np

    sq_norms = np.einsum("ij,ij->i", mat, mat)
    sims = mat @ centers.T
    two = np.float32(2.0)
    reps: dict[int, int] = {}
    for j in range(centers.shape[0]):
        members = np.flatnonzero(labels == j)
        if members.size == 0:
            continue
        d = sq_norms[members] - two * sims[members, j]
        reps[j] = int(members[int(np.argmin(d))])
    return reps


# ---------------------------------------------------------------------------
# MaxMin diversity picking
# ---------------------------------------------------------------------------


def maxmin_pick(mat, n_pick: int, seed_index: int | None = None) -> list[int]:
    """Greedy MaxMin selection on cosine distance (Kennard-Stone / RDKit style).

    Each step adds the molecule whose nearest already-picked neighbour is the
    furthest away, so the result spans the space instead of clustering in it.
    ``mat`` must be L2-normalised. Picking starts from ``seed_index`` when given,
    otherwise from the molecule furthest from the centroid (deterministic).
    """
    import numpy as np

    n = int(mat.shape[0])
    n_pick = max(1, min(int(n_pick), n))
    if n == 0:
        raise LibraryError("没有可用于挑选的分子")

    if seed_index is None:
        centroid = mat.mean(axis=0)
        sq_norms = np.einsum("ij,ij->i", mat, mat)
        first = int(np.argmax(sq_norms - np.float32(2.0) * (mat @ centroid)))
    else:
        first = int(seed_index) % n

    picked = [first]
    neg_one = np.float32(-1.0)
    pos_one = np.float32(1.0)
    sentinel = np.float32(2.0)

    max_sim = mat @ mat[first]
    np.clip(max_sim, neg_one, pos_one, out=max_sim)
    max_sim[first] = sentinel
    while len(picked) < n_pick:
        nxt = int(np.argmin(max_sim))
        if max_sim[nxt] > pos_one:
            break
        picked.append(nxt)
        if len(picked) >= n_pick:
            break
        sim = mat @ mat[nxt]
        np.clip(sim, neg_one, pos_one, out=sim)
        np.maximum(max_sim, sim, out=max_sim)
        max_sim[nxt] = sentinel
    return picked


def pick_spread(mat, picked: list[int]) -> dict[str, float]:
    """Min / mean pairwise cosine distance inside a picked set (higher = more diverse)."""
    import numpy as np

    if len(picked) < 2:
        return {"min_distance": 0.0, "mean_distance": 0.0}
    sub = mat[np.asarray(picked, dtype=np.int64)]
    dist = np.clip(1.0 - (sub @ sub.T), 0.0, 2.0)
    iu = np.triu_indices(len(picked), k=1)
    vals = dist[iu]
    return {"min_distance": float(vals.min()), "mean_distance": float(vals.mean())}


# ---------------------------------------------------------------------------
# Shared formatting
# ---------------------------------------------------------------------------


def round_or_none(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else round(num, digits)


def write_rows_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(sanitize_csv_row(header))
        writer.writerows(sanitize_csv_row(row) for row in rows)


def write_embeddings_csv(
    path: Path | str,
    names: Iterable[Any],
    smiles: Iterable[Any],
    matrix: Any,
) -> None:
    """Write ``name,smiles,zao0,...`` embedding CSV using row-batched formatting.

    Produces output byte-for-byte identical to ``csv.writer`` with
    ``sanitize_csv_row([nm, smi])`` and ``"" if isnan(v) else f"{float(v):.9g}"``,
    while avoiding per-scalar Python loops on NumPy matrices.
    """
    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    ndarray_type = getattr(np, "ndarray", None) if np is not None else None
    is_ndarray = (
        isinstance(ndarray_type, type)
        and isinstance(matrix, ndarray_type)
        and hasattr(matrix, "ndim")
        and hasattr(matrix, "shape")
        and hasattr(matrix, "tolist")
        and callable(getattr(np, "isnan", None))
    )

    out_path = Path(path)
    prefix_buf = io.StringIO()
    prefix_writer = csv.writer(prefix_buf, lineterminator="")
    fmt_val = "{:.9g}".format

    if is_ndarray:
        if matrix.ndim != 2:
            raise ValueError(f"Expected 2D embedding matrix, got shape {matrix.shape}")
        dim = int(matrix.shape[1])
        header = (
            "name,smiles\r\n"
            if dim == 0
            else "name,smiles," + ",".join(f"zao{i}" for i in range(dim)) + "\r\n"
        )
        with out_path.open("w", encoding="utf-8", newline="", buffering=1 << 20) as handle:
            write = handle.write
            write(header)
            if dim == 0:
                for nm, smi, _ in zip(names, smiles, matrix, strict=True):
                    prefix_buf.seek(0)
                    prefix_buf.truncate(0)
                    prefix_writer.writerow(sanitize_csv_row([nm, smi]))
                    write(prefix_buf.getvalue())
                    write("\r\n")
                return

            nan_mask = np.isnan(matrix)
            all_nan = nan_mask.all(axis=1).tolist()
            any_nan = nan_mask.any(axis=1).tolist()
            empty_tail = "," * dim + "\r\n"
            row_fmt = "," + ",".join(["%.9g"] * dim) + "\r\n"

            for nm, smi, row, is_all_nan, is_any_nan in zip(
                names, smiles, matrix, all_nan, any_nan, strict=True
            ):
                prefix_buf.seek(0)
                prefix_buf.truncate(0)
                prefix_writer.writerow(sanitize_csv_row([nm, smi]))
                write(prefix_buf.getvalue())
                if is_all_nan:
                    write(empty_tail)
                elif not is_any_nan:
                    write(row_fmt % tuple(row.tolist()))
                else:
                    vals = row.tolist()
                    write(",")
                    write(",".join("" if math.isnan(v) else fmt_val(v) for v in vals))
                    write("\r\n")
        return

    rows = matrix if isinstance(matrix, Sequence) else list(matrix)
    shape = getattr(matrix, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2:
        dim = int(shape[1])
    elif rows:
        dim = len(rows[0])
    else:
        dim = 0

    header = (
        "name,smiles\r\n"
        if dim == 0
        else "name,smiles," + ",".join(f"zao{i}" for i in range(dim)) + "\r\n"
    )
    with out_path.open("w", encoding="utf-8", newline="", buffering=1 << 20) as handle:
        write = handle.write
        write(header)
        if dim == 0:
            for nm, smi, row in zip(names, smiles, rows, strict=True):
                if len(row) != 0:
                    raise ValueError(f"Expected 0 columns in embedding row, got {len(row)}")
                prefix_buf.seek(0)
                prefix_buf.truncate(0)
                prefix_writer.writerow(sanitize_csv_row([nm, smi]))
                write(prefix_buf.getvalue())
                write("\r\n")
            return

        empty_tail = "," * dim + "\r\n"
        row_fmt = "," + ",".join(["%.9g"] * dim) + "\r\n"
        for nm, smi, row in zip(names, smiles, rows, strict=True):
            vals = [float(v) for v in row]
            if len(vals) != dim:
                raise ValueError(f"Expected {dim} columns in embedding row, got {len(vals)}")
            prefix_buf.seek(0)
            prefix_buf.truncate(0)
            prefix_writer.writerow(sanitize_csv_row([nm, smi]))
            write(prefix_buf.getvalue())
            nan_flags = [math.isnan(v) for v in vals]
            if all(nan_flags):
                write(empty_tail)
            elif not any(nan_flags):
                write(row_fmt % tuple(vals))
            else:
                write(",")
                write(
                    ",".join(
                        "" if is_nan else fmt_val(v)
                        for v, is_nan in zip(vals, nan_flags, strict=True)
                    )
                )
                write("\r\n")


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
