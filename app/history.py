"""Durable run history for the workbench.

In-memory ``_jobs`` entries vanish when the server restarts, so every finished
task also writes one small JSON record under ``jobs/history/``. A record keeps
what you need to recognise a run later — kind, engine, parameters, headline
metrics, the files it produced — and deliberately not the payload itself
(embedding matrices and logs already live in ``outputs/`` and ``jobs/``).

Standard library only: importable without numpy, torch or RDKit.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_RECORD_CACHE_LOCK = threading.Lock()
_RECORD_CACHE: dict[str, tuple[tuple[int, int, int, int], dict[str, Any] | None]] = {}
_RECORD_CACHE_MAX_ENTRIES = 1024
_JSON_SCALAR_TYPES = frozenset((str, int, float, bool, type(None)))


def _clone_json_value(value: Any) -> Any:
    """Clone decoded JSON containers while reusing immutable scalars."""
    value_type = type(value)
    if value_type is dict:
        return {
            k: v if type(v) in _JSON_SCALAR_TYPES else _clone_json_value(v)
            for k, v in value.items()
        }
    if value_type is list:
        return [
            item if type(item) in _JSON_SCALAR_TYPES else _clone_json_value(item)
            for item in value
        ]
    if isinstance(value, dict):
        return {k: _clone_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_json_value(item) for item in value]
    return value


def _resolved_dir_prefix(hist: Path) -> str:
    resolved = str(hist.resolve())
    return resolved if resolved.endswith(os.sep) else f"{resolved}{os.sep}"


def _cache_key(
    path: Path | str,
    resolved_prefix: str | None = None,
    name: str | None = None,
) -> str:
    if resolved_prefix is not None:
        if name is None:
            name = path.name if isinstance(path, Path) else os.path.basename(path)
        return os.path.normcase(resolved_prefix + name)
    path_obj = path if isinstance(path, Path) else Path(path)
    return os.path.normcase(str(path_obj.resolve()))


def clear_record_cache() -> None:
    """Clear all cached history JSON records."""
    with _RECORD_CACHE_LOCK:
        _RECORD_CACHE.clear()


def _evict_record_cache(
    path: Path | str,
    *,
    resolved_prefix: str | None = None,
    name: str | None = None,
    cache_key: str | None = None,
) -> None:
    key = cache_key if cache_key is not None else _cache_key(path, resolved_prefix, name)
    with _RECORD_CACHE_LOCK:
        _RECORD_CACHE.pop(key, None)

HISTORY_DIRNAME = "history"
DEFAULT_KEEP = 300
MAX_INLINE_REPLAY_ROWS = 500
MAX_LOG_LINES = 500
MAX_LOG_BYTES = 128 * 1024
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

_BULK_REPLAY_KEYS = ("smiles", "names", "y", "mof_names", "targets")


def compact_replay(replay: dict[str, Any]) -> dict[str, Any]:
    """Keep replay payloads compact by capping inline molecule/MOF arrays.

    Batches up to ``MAX_INLINE_REPLAY_ROWS`` are stored inline so History can
    restore them immediately. Larger batches omit the inline sequences and
    rely on ``source_csv`` (when available) plus ``truncated`` / ``total_rows``.
    """
    out: dict[str, Any] = {}
    bulk_max = 0
    for key in _BULK_REPLAY_KEYS:
        val = replay.get(key)
        if isinstance(val, list):
            bulk_max = max(bulk_max, len(val))

    truncated = bulk_max > MAX_INLINE_REPLAY_ROWS
    for key, val in replay.items():
        if val is None:
            continue
        if truncated and key in _BULK_REPLAY_KEYS and isinstance(val, list):
            continue
        out[key] = val

    if truncated:
        out["truncated"] = True
        out["total_rows"] = bulk_max
    return out

KIND_LABELS = {
    "encode": "分子编码",
    "train": "模型训练",
    "predict": "性质预测",
    "scaffold": "骨架划分",
    "search": "相似性检索",
    "cluster": "聚类与挑选",
    "egmof_generate": "MOF 生成",
    "egmof_cif": "CIF 构建",
    "quantum": "波函数分析",
}


def history_dir(jobs_dir: Path) -> Path:
    path = jobs_dir / HISTORY_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_path(hist_dir: Path, job_id: str) -> Path:
    if not JOB_ID_RE.fullmatch(job_id or ""):
        raise ValueError(f"非法的任务 ID: {job_id!r}")
    return hist_dir / f"{job_id}.json"


def _result_sidecar_path(hist_dir: Path, job_id: str) -> Path:
    if not JOB_ID_RE.fullmatch(job_id or ""):
        raise ValueError(f"非法的任务 ID: {job_id!r}")
    return hist_dir / f"{job_id}.result.json"


def save_result_sidecar(jobs_dir: Path, job_id: str, result: dict[str, Any]) -> Path:
    """Atomically store a lightweight JSON result sidecar for reopening charts/tables."""
    hist = history_dir(jobs_dir)
    path = _result_sidecar_path(hist, job_id)
    fd, name = tempfile.mkstemp(dir=hist, prefix=f".{path.stem}-", suffix=".json.tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_result_sidecar(jobs_dir: Path, job_id: str) -> dict[str, Any] | None:
    """Load a saved result sidecar if present and valid."""
    hist = history_dir(jobs_dir)
    path = _result_sidecar_path(hist, job_id)
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None


def _unlink_result_sidecar(hist: Path, job_id: str) -> None:
    if not JOB_ID_RE.fullmatch(job_id or ""):
        return
    try:
        _result_sidecar_path(hist, job_id).unlink(missing_ok=True)
    except OSError:
        pass


def _log_sidecar_path(hist_dir: Path, job_id: str) -> Path:
    if not JOB_ID_RE.fullmatch(job_id or ""):
        raise ValueError(f"非法的任务 ID: {job_id!r}")
    return hist_dir / f"{job_id}.log.txt"


def bound_log_lines(
    lines: list[str] | tuple[str, ...],
    *,
    max_lines: int = MAX_LOG_LINES,
    max_bytes: int = MAX_LOG_BYTES,
) -> tuple[list[str], bool]:
    """Bound execution log lines to ``max_lines`` and ``max_bytes`` (UTF-8), preserving the tail."""
    line_cap = max(int(max_lines), 1)
    byte_cap = max(int(max_bytes), 1)

    flat: list[str] = []
    for entry in lines:
        text = str(entry).replace("\r\n", "\n").replace("\r", "\n")
        flat.extend(text.split("\n"))
    if not flat:
        return [], False

    total_bytes = sum(len(line.encode("utf-8")) for line in flat) + max(len(flat) - 1, 0)
    if len(flat) <= line_cap and total_bytes <= byte_cap:
        return flat, False

    def _fit_utf8(text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        raw = text.encode("utf-8")
        if len(raw) <= budget:
            return text
        return raw[:budget].decode("utf-8", errors="ignore")

    def _fit_utf8_tail(text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        raw = text.encode("utf-8")
        if len(raw) <= budget:
            return text
        return raw[-budget:].decode("utf-8", errors="ignore")

    if line_cap == 1:
        notice = _fit_utf8(f"[... truncated {len(flat)} log lines (limit: 1 line / {byte_cap} bytes) ...]", byte_cap)
        return ([notice] if notice else []), True

    placeholder_notice = f"[... truncated {len(flat)} earlier log lines (limit: {line_cap} lines / {byte_cap} bytes) ...]"
    placeholder_bytes = len(placeholder_notice.encode("utf-8"))
    if placeholder_bytes >= byte_cap:
        notice = _fit_utf8(placeholder_notice, byte_cap)
        return ([notice] if notice else []), True

    kept_reversed: list[str] = []
    used_bytes = placeholder_bytes
    max_tail_lines = line_cap - 1
    for line in reversed(flat):
        if len(kept_reversed) >= max_tail_lines:
            break
        line_bytes = len(line.encode("utf-8"))
        needed = 1 + line_bytes
        if used_bytes + needed <= byte_cap:
            kept_reversed.append(line)
            used_bytes += needed
        elif not kept_reversed:
            rem = byte_cap - used_bytes - 1
            if rem > 0:
                kept_reversed.append(_fit_utf8_tail(line, rem))
            break
        else:
            break

    kept = list(reversed(kept_reversed))
    omitted = max(len(flat) - len(kept), 0)
    if omitted > 0:
        notice = f"[... truncated {omitted} earlier log lines (limit: {line_cap} lines / {byte_cap} bytes) ...]"
    else:
        notice = f"[... truncated log output to fit {byte_cap} bytes limit ...]"
    if len(notice.encode("utf-8")) > placeholder_bytes:
        notice = _fit_utf8(notice, placeholder_bytes)
    return [notice, *kept], True


def save_log_sidecar(
    jobs_dir: Path,
    job_id: str,
    lines: list[str] | tuple[str, ...],
    *,
    max_lines: int = MAX_LOG_LINES,
    max_bytes: int = MAX_LOG_BYTES,
) -> Path:
    """Atomically store bounded timestamped execution logs for one job."""
    hist = history_dir(jobs_dir)
    path = _log_sidecar_path(hist, job_id)
    bounded, _truncated = bound_log_lines(lines, max_lines=max_lines, max_bytes=max_bytes)
    payload = "\n".join(bounded)
    fd, name = tempfile.mkstemp(dir=hist, prefix=f".{path.stem}-", suffix=".log.tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_log_sidecar(jobs_dir: Path, job_id: str) -> list[str] | None:
    """Load saved execution log lines if present and readable."""
    hist = history_dir(jobs_dir)
    path = _log_sidecar_path(hist, job_id)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        return text.splitlines()
    except (UnicodeDecodeError, OSError):
        return None


def _unlink_log_sidecar(hist: Path, job_id: str) -> None:
    if not JOB_ID_RE.fullmatch(job_id or ""):
        return
    try:
        _log_sidecar_path(hist, job_id).unlink(missing_ok=True)
    except OSError:
        pass


def _clean_provenance_str(value: Any, max_len: int = 160) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


def _clean_chain_step(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        step = int(value)
    except (TypeError, ValueError):
        return None
    return step if step >= 0 else None


def build_record(
    job_id: str,
    kind: str,
    status: str,
    *,
    engine: str = "local",
    params: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    outputs: list[dict[str, str]] | None = None,
    replay: dict[str, Any] | None = None,
    error: str | None = None,
    has_logs: bool = False,
    log_lines: int = 0,
    started_at: float | None = None,
    finished_at: float | None = None,
    chain_id: str | None = None,
    recipe_id: str | None = None,
    chain_step: int | None = None,
    parent_job_id: str | None = None,
    session_id: str | None = None,
    session_name: str | None = None,
) -> dict[str, Any]:
    """Assemble one history record. ``params`` and ``summary`` stay small and JSON-safe."""
    finished = finished_at if finished_at is not None else time.time()
    duration = None
    if started_at is not None:
        duration = round(max(finished - started_at, 0.0), 2)
    rec: dict[str, Any] = {
        "job_id": job_id,
        "kind": kind,
        "kind_label": KIND_LABELS.get(kind, kind),
        "status": status,
        "engine": engine,
        "params": params or {},
        "summary": summary or {},
        "outputs": outputs or [],
        "error": error,
        "has_logs": bool(has_logs),
        "log_lines": max(int(log_lines), 0),
        "started_at": round(started_at, 3) if started_at is not None else None,
        "finished_at": round(finished, 3),
        "finished_text": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished)),
        "duration_sec": duration,
    }
    clean_chain_id = _clean_provenance_str(chain_id, 128)
    clean_recipe_id = _clean_provenance_str(recipe_id, 128)
    clean_chain_step = _clean_chain_step(chain_step)
    clean_parent_job_id = _clean_provenance_str(parent_job_id, 64)
    clean_session_id = _clean_provenance_str(session_id, 128)
    clean_session_name = _clean_provenance_str(session_name, 160)
    if clean_chain_id is not None:
        rec["chain_id"] = clean_chain_id
    if clean_recipe_id is not None:
        rec["recipe_id"] = clean_recipe_id
    if clean_chain_step is not None:
        rec["chain_step"] = clean_chain_step
    if clean_parent_job_id is not None:
        rec["parent_job_id"] = clean_parent_job_id
    if clean_session_id is not None:
        rec["session_id"] = clean_session_id
    if clean_session_name is not None:
        rec["session_name"] = clean_session_name
    if replay is not None:
        rec["replay"] = compact_replay(replay)
    return rec


def save_record(jobs_dir: Path, record: dict[str, Any]) -> Path:
    """Atomically replace one record and prune the oldest ones."""
    hist = history_dir(jobs_dir)
    path = _record_path(hist, str(record.get("job_id", "")))
    fd, name = tempfile.mkstemp(dir=hist, prefix=f".{path.stem}-", suffix=".json.tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    _evict_record_cache(path, resolved_prefix=_resolved_dir_prefix(hist), name=path.name)
    prune_records(jobs_dir)
    return path


def _is_history_json_name(name: str) -> bool:
    norm = os.path.normcase(name)
    return (
        norm.endswith(".json")
        and not norm.endswith(".result.json")
        and not norm.endswith(".log.txt")
        and not name.startswith("._")
    )


def _iter_search_fragments(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, int, float, bool)):
        return [str(value)]
    if isinstance(value, dict):
        parts: list[str] = []
        for k, v in value.items():
            parts.append(str(k))
            parts.extend(_iter_search_fragments(v))
        return parts
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            parts.extend(_iter_search_fragments(item))
        return parts
    return [str(value)]


def _matches_query(rec: dict[str, Any], query: str | None) -> bool:
    if not query:
        return True
    tokens = [tok for tok in str(query).strip().lower().split() if tok]
    if not tokens:
        return True
    fields = [
        rec.get("job_id"),
        rec.get("kind"),
        rec.get("kind_label"),
        rec.get("status"),
        rec.get("engine"),
        rec.get("error"),
        rec.get("finished_text"),
        rec.get("chain_id"),
        rec.get("recipe_id"),
        rec.get("parent_job_id"),
        rec.get("session_id"),
        rec.get("session_name"),
        rec.get("params"),
        rec.get("summary"),
        rec.get("outputs"),
    ]
    haystack = " ".join(_iter_search_fragments(fields)).lower()
    return all(tok in haystack for tok in tokens)


def _history_files(hist: Path) -> list[Path]:
    """Return history JSON files, skipping macOS ExFAT AppleDouble (``._*``) files."""
    files: list[Path] = []
    with os.scandir(hist) as it:
        for entry in it:
            if _is_history_json_name(entry.name):
                files.append(Path(entry.path))
    return files


def _read_record_cached(
    path: Path | str,
    st: os.stat_result | None = None,
    *,
    resolved_prefix: str | None = None,
    name: str | None = None,
    copy: bool = True,
) -> dict[str, Any] | None:
    key = _cache_key(path, resolved_prefix, name)
    if st is None:
        try:
            st = path.stat() if isinstance(path, Path) else os.stat(path)
        except OSError:
            _evict_record_cache(path, cache_key=key)
            return None
    sig = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
    with _RECORD_CACHE_LOCK:
        cached = _RECORD_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        data = cached[1]
        if data is None:
            return None
        return _clone_json_value(data) if copy else data
    try:
        path_obj = path if isinstance(path, Path) else Path(path)
        parsed = json.loads(path_obj.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        data = parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        data = None
    with _RECORD_CACHE_LOCK:
        if len(_RECORD_CACHE) >= _RECORD_CACHE_MAX_ENTRIES:
            _RECORD_CACHE.clear()
        _RECORD_CACHE[key] = (sig, data)
    if data is None:
        return None
    return _clone_json_value(data) if copy else data


def _sorted_history_entries(
    hist: Path,
    resolved_prefix: str | None = None,
) -> list[tuple[str, str, os.stat_result]]:
    entries: list[tuple[str, str, os.stat_result]] = []
    with os.scandir(hist) as it:
        for entry in it:
            name = entry.name
            if not _is_history_json_name(name):
                continue
            try:
                # The cache signature needs the file ID, which DirEntry.stat omits on Windows.
                st = os.stat(entry.path)
            except OSError:
                _evict_record_cache(entry.path, resolved_prefix=resolved_prefix, name=name)
                continue
            entries.append((name, entry.path, st))
    entries.sort(key=lambda item: (item[2].st_mtime_ns, item[0]), reverse=True)
    return entries


def _iter_valid_records(
    hist: Path,
    resolved_prefix: str,
    max_valid: int,
) -> list[dict[str, Any]]:
    """Read up to ``max_valid`` newest valid records without cloning."""
    if max_valid <= 0:
        return []
    records: list[dict[str, Any]] = []
    for name, entry_path, st in _sorted_history_entries(hist, resolved_prefix):
        data = _read_record_cached(
            entry_path,
            st,
            resolved_prefix=resolved_prefix,
            name=name,
            copy=False,
        )
        if data is None:
            continue
        records.append(data)
        if len(records) >= max_valid:
            break
    return records


def load_record(jobs_dir: Path, job_id: str) -> dict[str, Any] | None:
    hist = history_dir(jobs_dir)
    resolved_prefix = _resolved_dir_prefix(hist)
    path = _record_path(hist, job_id)
    if not path.is_file():
        _evict_record_cache(path, resolved_prefix=resolved_prefix, name=path.name)
        return None
    return _read_record_cached(path, resolved_prefix=resolved_prefix, name=path.name)


def list_records(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
    *,
    offset: int = 0,
    q: str | None = None,
    chain_id: str | None = None,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    """Records newest first, optionally filtered by kind, status, provenance, and keyword query."""
    hist = history_dir(jobs_dir)
    cap = max(int(limit), 0)
    skip = max(int(offset), 0)
    if cap == 0:
        return []
    chain_filter = _clean_provenance_str(chain_id, 128)
    session_filter = _clean_provenance_str(session_id, 128)
    resolved_prefix = _resolved_dir_prefix(hist)
    out: list[dict[str, Any]] = []
    matched = 0
    for name, entry_path, st in _sorted_history_entries(hist, resolved_prefix):
        data = _read_record_cached(
            entry_path,
            st,
            resolved_prefix=resolved_prefix,
            name=name,
            copy=False,
        )
        if data is None:
            continue
        if kind and data.get("kind") != kind:
            continue
        if status and data.get("status") != status:
            continue
        if chain_filter and data.get("chain_id") != chain_filter:
            continue
        if session_filter and data.get("session_id") != session_filter:
            continue
        if q and not _matches_query(data, q):
            continue
        if matched < skip:
            matched += 1
            continue
        matched += 1
        out.append(_clone_json_value(data))
        if len(out) >= cap:
            break
    return out


def delete_record(jobs_dir: Path, job_id: str) -> bool:
    hist = history_dir(jobs_dir)
    resolved_prefix = _resolved_dir_prefix(hist)
    path = _record_path(hist, job_id)
    try:
        path.unlink()
    except (FileNotFoundError, IsADirectoryError):
        _evict_record_cache(path, resolved_prefix=resolved_prefix, name=path.name)
        _unlink_result_sidecar(hist, job_id)
        _unlink_log_sidecar(hist, job_id)
        return False
    _evict_record_cache(path, resolved_prefix=resolved_prefix, name=path.name)
    _unlink_result_sidecar(hist, job_id)
    _unlink_log_sidecar(hist, job_id)
    return True


def clear_records(jobs_dir: Path) -> int:
    hist = history_dir(jobs_dir)
    resolved_prefix = _resolved_dir_prefix(hist)
    removed = 0
    for path in _history_files(hist):
        try:
            path.unlink()
            _evict_record_cache(path, resolved_prefix=resolved_prefix, name=path.name)
            _unlink_result_sidecar(hist, path.stem)
            _unlink_log_sidecar(hist, path.stem)
            removed += 1
        except OSError:
            continue
    # Clean up any orphaned result or log sidecar files as well.
    with os.scandir(hist) as it:
        for entry in it:
            if os.path.normcase(entry.name).endswith((".result.json", ".log.txt")):
                try:
                    os.unlink(entry.path)
                except OSError:
                    continue
    return removed


def prune_records(jobs_dir: Path, keep: int = DEFAULT_KEEP) -> int:
    """Drop the oldest records beyond ``keep``. Returns how many were removed."""
    hist = history_dir(jobs_dir)
    keep_count = max(int(keep), 0)
    json_entries: list[os.DirEntry[str]] = []
    with os.scandir(hist) as it:
        for entry in it:
            if _is_history_json_name(entry.name):
                json_entries.append(entry)
    if len(json_entries) <= keep_count:
        return 0

    resolved_prefix = _resolved_dir_prefix(hist)
    entries: list[tuple[str, str, os.stat_result]] = []
    for entry in json_entries:
        name = entry.name
        try:
            st = entry.stat()
        except OSError:
            _evict_record_cache(entry.path, resolved_prefix=resolved_prefix, name=name)
            continue
        entries.append((name, entry.path, st))
    entries.sort(key=lambda item: (item[2].st_mtime_ns, item[0]), reverse=True)
    removed = 0
    for name, entry_path, _st in entries[keep_count:]:
        try:
            os.unlink(entry_path)
            _evict_record_cache(entry_path, resolved_prefix=resolved_prefix, name=name)
            stem = Path(name).stem
            _unlink_result_sidecar(hist, stem)
            _unlink_log_sidecar(hist, stem)
            removed += 1
        except OSError:
            continue
    return removed


def compute_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts by kind and status across a list of history records."""
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    total_sec = 0.0
    for rec in records:
        kind = rec.get("kind")
        status = rec.get("status")
        kind = kind if isinstance(kind, str) else "?"
        status = status if isinstance(status, str) else "?"
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_status[status] = by_status.get(status, 0) + 1
        duration = rec.get("duration_sec")
        if isinstance(duration, (int, float)) and math.isfinite(duration):
            total_sec += duration
    return {
        "total": len(records),
        "by_kind": by_kind,
        "by_status": by_status,
        "total_runtime_sec": round(total_sec, 1),
    }


_compute_stats = compute_stats


def stats(jobs_dir: Path) -> dict[str, Any]:
    """Counts by kind and status across the whole history."""
    hist = history_dir(jobs_dir)
    resolved_prefix = _resolved_dir_prefix(hist)
    return compute_stats(_iter_valid_records(hist, resolved_prefix, DEFAULT_KEEP))


def _record_has_replay(record: dict[str, Any]) -> bool:
    replay = record.get("replay")
    return isinstance(replay, dict) and bool(replay)


def _project_record(record: dict[str, Any], *, include_replay: bool = True) -> dict[str, Any]:
    """Clone a cached record, optionally omitting ``replay`` and adding ``has_replay``."""
    if include_replay:
        return _clone_json_value(record)
    projected: dict[str, Any] = {}
    for key, value in record.items():
        if key == "replay":
            continue
        projected[key] = value if type(value) in _JSON_SCALAR_TYPES else _clone_json_value(value)
    if record.get("kind") == "quantum":
        replay = record.get("replay")
        if isinstance(replay, dict):
            params = projected.get("params")
            if not isinstance(params, dict):
                params = {}
                projected["params"] = params
            for field in ("name", "smiles"):
                if not params.get(field):
                    val = replay.get(field)
                    if isinstance(val, str) and val:
                        params[field] = val
    projected["has_replay"] = _record_has_replay(record)
    return projected


def _record_batch_id(rec: dict[str, Any]) -> str:
    params = rec.get("params")
    if isinstance(params, dict):
        bid = params.get("batch_id")
        if bid is not None:
            text = str(bid).strip()
            if text:
                return text
    return ""


def compute_batch_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count retained history records per non-empty ``params.batch_id``."""
    counts: dict[str, int] = {}
    for rec in records:
        bid = _record_batch_id(rec)
        if bid:
            counts[bid] = counts.get(bid, 0) + 1
    return counts


def query_records_with_stats(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
    *,
    offset: int = 0,
    q: str | None = None,
    batch_id: str | None = None,
    chain_id: str | None = None,
    session_id: str | None = None,
    include_replay: bool = True,
    include_batch_counts: bool = False,
) -> (
    tuple[list[dict[str, Any]], dict[str, Any], int]
    | tuple[list[dict[str, Any]], dict[str, Any], int, dict[str, int]]
):
    """Scan history once to return paginated filtered records, overall stats, and matched count.

    When ``include_batch_counts=True``, also returns a 4th item mapping each
    retained ``params.batch_id`` (up to ``DEFAULT_KEEP``) to its global count.
    """
    hist = history_dir(jobs_dir)
    resolved_prefix = _resolved_dir_prefix(hist)
    cap = max(int(limit), 0)
    skip = max(int(offset), 0)
    target_batch = batch_id.strip() if isinstance(batch_id, str) and batch_id.strip() else None
    chain_filter = _clean_provenance_str(chain_id, 128)
    session_filter = _clean_provenance_str(session_id, 128)
    all_records = _iter_valid_records(hist, resolved_prefix, max(DEFAULT_KEEP, skip + cap))
    retained = all_records[:DEFAULT_KEEP]
    summary = compute_stats(retained)
    batch_counts = compute_batch_counts(retained) if include_batch_counts else None
    matched: list[dict[str, Any]] = []
    for rec in all_records:
        if kind and rec.get("kind") != kind:
            continue
        if status and rec.get("status") != status:
            continue
        if target_batch and _record_batch_id(rec) != target_batch:
            continue
        if chain_filter and rec.get("chain_id") != chain_filter:
            continue
        if session_filter and rec.get("session_id") != session_filter:
            continue
        if q and not _matches_query(rec, q):
            continue
        matched.append(rec)
    total_matched = len(matched)
    if cap == 0 or skip >= total_matched:
        page: list[dict[str, Any]] = []
    else:
        page = [
            _project_record(rec, include_replay=include_replay)
            for rec in matched[skip : skip + cap]
        ]
    if include_batch_counts:
        return page, summary, total_matched, batch_counts or {}
    return page, summary, total_matched


def list_records_with_stats(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
    *,
    offset: int = 0,
    q: str | None = None,
    chain_id: str | None = None,
    session_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan history once to return both filtered records and overall stats."""
    records, summary, _total_matched = query_records_with_stats(
        jobs_dir,
        limit=limit,
        kind=kind,
        status=status,
        offset=offset,
        q=q,
        chain_id=chain_id,
        session_id=session_id,
    )
    return records, summary


def rename_output_references(
    jobs_dir: Path,
    *,
    folder: str,
    renames: dict[str, str],
) -> int:
    """Update matching ``outputs`` filenames across stored history records after an in-app rename.

    Returns the number of history records updated.
    """
    if not renames:
        return 0
    hist = history_dir(jobs_dir)
    resolved_prefix = _resolved_dir_prefix(hist)
    updated = 0
    for path in _history_files(hist):
        rec = _read_record_cached(path, resolved_prefix=resolved_prefix, name=path.name, copy=True)
        if rec is None:
            continue
        outputs = rec.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            continue
        changed = False
        for item in outputs:
            if not isinstance(item, dict):
                continue
            if item.get("folder") == folder and item.get("name") in renames:
                item["name"] = renames[item["name"]]
                changed = True
        if not changed:
            continue
        fd, tmp_name = tempfile.mkstemp(dir=hist, prefix=f".{path.stem}-", suffix=".json.tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(rec, stream, ensure_ascii=False, indent=2)
            tmp.replace(path)
        except OSError:
            continue
        finally:
            tmp.unlink(missing_ok=True)
        _evict_record_cache(path, resolved_prefix=resolved_prefix, name=path.name)
        updated += 1
    return updated
