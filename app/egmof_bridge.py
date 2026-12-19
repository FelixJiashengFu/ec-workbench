"""Bridge between ZAO Molecular Workbench and the standalone EGMOF / egmof-rs engine.

This module intentionally uses Python standard-library imports at module scope so
unit tests and environment doctors can import it without ``torch``, ``rdkit``,
or ``selfies`` installed. Chemistry helpers import ``rdkit`` and ``selfies``
lazily on demand.
"""

from __future__ import annotations

import csv
import functools
import importlib.util
import inspect
import io
import itertools
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "data" / "egmof_organic_bbs.json"
CONFIG_FILENAME = "egmof_config.json"

REQUIRED_ONNX_FILES: tuple[str, ...] = (
    "metadata.json",
    "prop2desc_unet.onnx",
    "desc2mof_encoder.onnx",
    "desc2mof_decoder.onnx",
    "mof2desc_encoder.onnx",
)
OPTIONAL_ONNX_FILES: tuple[str, ...] = ("rf_model.onnx",)

CONFIG_KEYS: tuple[str, ...] = ("egmof_rs_bin", "models_dir", "egmof_repo_dir", "egmof_python_bin")
MAX_CONFIG_PATH_LEN = 4096
DEFAULT_SUBPROCESS_TIMEOUT_SEC = 1800
DEFAULT_MAX_SVG_RENDER = 36
ALLOWED_EGMOF_RS_NAMES: frozenset[str] = frozenset({"egmof-rs", "egmof-rs.exe"})
_PYTHON_BIN_NAME_RE = re.compile(r"^python(?:3(?:\.\d+)?)?(?:\.exe)?$")
EGMOF_BUILDER_RELPATH = Path("src") / "egmof" / "builder" / "build_MOFs.py"

CAPPING_MODES: tuple[str, ...] = ("auto", "h", "cooh", "ch3")

# How a metal node / metal edge bonds to organic building blocks, derived from
# the PORMAKE library by ``scripts/build_egmof_bb_catalog.py`` (catalog v2).
# Only ``carboxylate`` nodes make the ``-COOH`` cap the real ligand precursor.
METAL_LINK_LABELS: dict[str, str] = {
    "carboxylate": "羧酸根碳",
    "azolate": "唑环碳（四唑/三唑）",
    "carbon": "芳基/卟啉碳",
    "nitrogen": "氮原子",
    "metal": "金属原子",
    "mixed": "多种原子（混合）",
    "other": "其他原子",
    "unknown": "未知",
}

# Curated H2-uptake MOF examples (target ~25 g/L) mixing known EGMOF organic
# building blocks and novel de novo SELFIES linkers built strictly from EGMOF's
# 30-token SELFIES alphabet.
DEMO_EGMOF_MOFS: list[dict[str, Any]] = [
    {"filename": "pcu+N101+E1", "wmse": 0.1421, "pred_value": 24.85},
    {"filename": "pcu+N102+E10", "wmse": 0.1684, "pred_value": 25.12},
    {"filename": "tbo+N10+N100+E0", "wmse": 0.1842, "pred_value": 25.44},
    {"filename": "fcu+N107+E104", "wmse": 0.1915, "pred_value": 24.64},
    {"filename": "fcu+N114+E107", "wmse": 0.2150, "pred_value": 25.38},
    {"filename": "bcu+N103+E110", "wmse": 0.2283, "pred_value": 23.95},
    {"filename": "sra+N100+E111", "wmse": 0.2440, "pred_value": 24.18},
    {"filename": "pts+N1+N109+E0", "wmse": 0.2612, "pred_value": 26.02},
    {"filename": "pts+N3+N112+E1", "wmse": 0.2695, "pred_value": 24.91},
    {
        "filename": "pcu+N105+[Lr][C][=C][C][=C][Branch1][C][Lr][C][=C][Ring1][#Branch1][F]",
        "wmse": 0.2731,
        "pred_value": 25.67,
    },
    {
        "filename": "fcu+N118+[Lr][C][=C][C][=C][Branch1][N][C][=C][C][=C][Branch1][C][Lr][N][=C][Ring1][#Branch1][C][=N][Ring1][=N]",
        "wmse": 0.2894,
        "pred_value": 24.41,
    },
    {
        "filename": "tbo+[Lr][C][=N][C][Branch1][C][Lr][=N][C][Branch1][C][Lr][=N][Ring1][Branch2]+N113+E0",
        "wmse": 0.3120,
        "pred_value": 25.91,
    },
]


@functools.lru_cache(maxsize=4)
def _load_bb_catalog_cached(resolved_path: str) -> dict[str, Any]:
    path = Path(resolved_path)
    if not path.is_file():
        return {
            "schema_version": 1,
            "source": "missing",
            "metal_nodes": set(),
            "metal_edges": set(),
            "metal_links": {},
            "organic_bbs": {},
        }
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": raw.get("schema_version", 1),
        "source": raw.get("source", ""),
        "metal_nodes": set(raw.get("metal_nodes", [])),
        "metal_edges": set(raw.get("metal_edges", [])),
        "metal_links": dict(raw.get("metal_links", {})),
        "organic_bbs": dict(raw.get("organic_bbs", {})),
    }


def load_bb_catalog(catalog_path: Path | None = None) -> dict[str, Any]:
    """Load and cache the bundled EGMOF metal/organic building-block catalog."""
    target = (catalog_path or DEFAULT_CATALOG_PATH).resolve()
    return _load_bb_catalog_cached(str(target))


def load_egmof_config(workspace_dir: Path) -> dict[str, str]:
    """Read optional user-configured EGMOF paths from ``egmof_config.json``."""
    cfg_path = workspace_dir / CONFIG_FILENAME
    defaults = {
        "egmof_rs_bin": "",
        "models_dir": "",
        "egmof_repo_dir": "",
        "egmof_python_bin": "",
    }
    if not cfg_path.is_file():
        return defaults
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    if not isinstance(raw, dict):
        return defaults
    for key in defaults:
        val = raw.get(key)
        if isinstance(val, str):
            defaults[key] = val.strip()
    return defaults


def save_egmof_config(workspace_dir: Path, cfg: dict[str, str]) -> dict[str, str]:
    """Persist user-configured EGMOF paths to ``egmof_config.json``.

    Callers that accept paths from the UI should run :func:`validate_egmof_config` first.
    """
    clean = {key: str(cfg.get(key, "") or "").strip() for key in CONFIG_KEYS}
    cfg_path = workspace_dir / CONFIG_FILENAME
    cfg_path.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return clean


def _candidate_repo_dirs(workspace_dir: Path, configured_repo: str) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()

    def add(p: Path | str | None) -> None:
        if not p:
            return
        path = Path(p).expanduser()
        key = str(path)
        if key not in seen:
            seen.add(key)
            candidates.append(path)

    add(configured_repo)
    add(os.environ.get("EGMOF_REPO_DIR"))
    add(workspace_dir.parent / "EGMOF")
    add(Path.home() / "EGMOF")
    return candidates


def _is_within_dir(child: Path, parent: Path) -> bool:
    """Return True when ``child`` resolves inside ``parent`` (prevents symlink escapes)."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def _is_allowed_executable_name(name: str, key: str) -> bool:
    """Check whether a binary basename is allowlisted for ``egmof_rs_bin`` or ``egmof_python_bin``."""
    if not name:
        return False
    candidate = name.lower() if os.name == "nt" else name
    if key == "egmof_rs_bin":
        return candidate in ALLOWED_EGMOF_RS_NAMES
    if key == "egmof_python_bin":
        return bool(_PYTHON_BIN_NAME_RE.fullmatch(candidate))
    return False


def _validate_egmof_repo_dir(raw_path: str | Path) -> Path | None:
    """Return resolved ``egmof_repo_dir`` if it contains a non-escaping ``build_MOFs.py``."""
    try:
        repo = Path(raw_path).expanduser()
    except (TypeError, ValueError):
        return None
    if not repo.is_dir():
        return None
    builder = repo / EGMOF_BUILDER_RELPATH
    if not builder.is_file():
        return None
    if not _is_within_dir(builder, repo):
        return None
    return repo.resolve()


def _missing_model_files(models_dir: Path) -> list[str]:
    """Return required ONNX filenames missing from ``models_dir`` or escaping it via symlink."""
    if not models_dir.is_dir():
        return list(REQUIRED_ONNX_FILES)
    missing: list[str] = []
    for fname in REQUIRED_ONNX_FILES:
        candidate = models_dir / fname
        if not candidate.is_file() or not _is_within_dir(candidate, models_dir):
            missing.append(fname)
    return missing


def _resolve_executable(
    raw_path: str,
    key: str | None = None,
    *,
    require_executable: bool = True,
) -> Path | None:
    if not raw_path or "\x00" in raw_path or len(raw_path) > MAX_CONFIG_PATH_LEN:
        return None
    val = raw_path.strip()
    if not val:
        return None
    expanded = Path(val).expanduser()
    if key is not None and not _is_allowed_executable_name(expanded.name, key):
        return None

    candidate: Path | None = None
    if expanded.is_file():
        candidate = expanded
    else:
        which_hit = shutil.which(val)
        if which_hit:
            candidate = Path(which_hit)
    if candidate is None:
        return None

    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_file():
        return None
    if key is not None and not _is_allowed_executable_name(resolved.name, key):
        return None
    if require_executable and os.name != "nt" and not os.access(resolved, os.X_OK):
        return None
    if key == "egmof_python_bin":
        # Validate the target but invoke the original interpreter path so Python
        # finds pyvenv.cfg beside the virtual environment's bin directory.
        return candidate.absolute()
    return resolved


def validate_egmof_config(cfg: dict[str, Any]) -> dict[str, str]:
    """Check user-supplied EGMOF paths before they are saved and later executed.

    Empty values are allowed (they mean "auto-detect"). Executables must match the
    allowlisted basenames (both input and resolved symlink target), resolve to an
    existing file (or command on ``PATH``), and on POSIX be executable. Directories
    must exist and contain the expected EGMOF repository / ONNX model files.

    Error messages intentionally avoid echoing resolved filesystem paths or symlink
    targets.

    Returns:
        Mapping of config key to a human-readable error; empty when everything is valid.
    """
    errors: dict[str, str] = {}
    for key in CONFIG_KEYS:
        raw = cfg.get(key, "")
        if raw is None:
            continue
        if not isinstance(raw, str):
            errors[key] = "必须是字符串路径"
            continue
        val = raw.strip()
        if not val:
            continue
        if "\x00" in val or len(val) > MAX_CONFIG_PATH_LEN:
            errors[key] = "路径包含非法字符或过长"
            continue
        if key in ("egmof_rs_bin", "egmof_python_bin"):
            expanded = Path(val).expanduser()
            if not _is_allowed_executable_name(expanded.name, key):
                if key == "egmof_rs_bin":
                    errors[key] = "仅允许配置 egmof-rs 可执行文件（egmof-rs 或 egmof-rs.exe）"
                else:
                    errors[key] = "仅允许配置 Python 解释器（python、python3、python3.x 或 python.exe）"
                continue
            resolved = _resolve_executable(val, key=key, require_executable=False)
            if resolved is None:
                # Distinguish non-existent file vs symlink pointing to a disallowed target
                raw_found = _resolve_executable(val, key=None, require_executable=False)
                if raw_found is not None:
                    errors[key] = "符号链接目标不在允许的可执行文件白名单中"
                else:
                    errors[key] = "找不到允许的可执行文件"
            elif os.name != "nt" and not os.access(resolved, os.X_OK):
                errors[key] = "文件没有可执行权限"
        elif key == "egmof_repo_dir":
            repo_dir = Path(val).expanduser()
            if not repo_dir.is_dir():
                errors[key] = "目录不存在"
            elif _validate_egmof_repo_dir(repo_dir) is None:
                errors[key] = "目录缺少有效的 src/egmof/builder/build_MOFs.py"
        elif key == "models_dir":
            mdir = Path(val).expanduser()
            if not mdir.is_dir():
                errors[key] = "目录不存在"
            elif _missing_model_files(mdir):
                errors[key] = "模型目录缺少必需的 EGMOF ONNX 模型文件或 metadata.json"
    return errors


class ProcessCancelled(RuntimeError):
    """Raised by :func:`run_streaming_process` when its cancel event is set."""


def _process_group_kwargs() -> dict[str, Any]:
    """Popen kwargs that put the child in its own process group so the whole tree can be killed."""
    if platform.system() == "Windows":
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_process_tree(proc: subprocess.Popen) -> None:
    """Forcefully stop ``proc`` and everything it spawned (xtb, pormake workers, ...)."""
    if proc.poll() is not None:
        return
    if platform.system() == "Windows":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            pass  # fall through to proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # already gone, or not our group: fall through to proc.kill()
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass  # exited between poll() and kill()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass  # a zombie we cannot reap; nothing more to do


def run_streaming_process(
    cmd: list[str],
    *,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    on_line: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    poll_interval: float = 0.2,
) -> int:
    """Run ``cmd``, stream its merged stdout/stderr line by line, and enforce a real deadline.

    Output is read on a helper thread, so a child that hangs without printing (or a
    grandchild that keeps the pipe open) can no longer block the caller. On timeout,
    cancellation or any exception in the caller the whole process tree is killed.

    Returns:
        The child's exit code.

    Raises:
        TimeoutError: The process ran longer than ``timeout_sec``.
        ProcessCancelled: ``cancel_event`` was set while the process was running.
    """
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_process_group_kwargs(),
    )

    def pump() -> None:
        assert proc.stdout is not None
        with proc.stdout:
            for line in proc.stdout:
                clean = line.rstrip()
                if clean and on_line is not None:
                    on_line(clean)

    reader = threading.Thread(target=pump, name="egmof-subprocess-reader", daemon=True)
    reader.start()
    deadline = time.monotonic() + float(timeout_sec)
    try:
        while True:
            try:
                return_code = proc.wait(timeout=poll_interval)
                break
            except subprocess.TimeoutExpired:
                pass  # still running: check cancellation and the deadline below
            if cancel_event is not None and cancel_event.is_set():
                kill_process_tree(proc)
                raise ProcessCancelled("任务已被用户取消，子进程已终止")
            if time.monotonic() > deadline:
                kill_process_tree(proc)
                raise TimeoutError(f"子进程运行超过 {timeout_sec:g} 秒仍未结束，已强制终止")
    except BaseException:
        kill_process_tree(proc)
        raise
    finally:
        reader.join(timeout=5)
    return return_code


def _probe_binary_version(binary_path: Path) -> str | None:
    validated = _resolve_executable(str(binary_path), key="egmof_rs_bin", require_executable=True)
    if validated is None:
        return None
    creationflags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    try:
        res = subprocess.run(
            [str(validated), "--version"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=creationflags,
        )
        if res.returncode == 0:
            out = (res.stdout or res.stderr or "").strip().splitlines()
            return out[0].strip() if out else "ok"
    except Exception:
        return None
    return None


def detect_egmof_environment(
    workspace_dir: Path,
    config: dict[str, str] | None = None,
    probe_binary: bool = True,
) -> dict[str, Any]:
    """Discover ``egmof-rs`` binary, ONNX models directory, and optional CIF builder."""
    saved = load_egmof_config(workspace_dir)
    if config:
        for k, v in config.items():
            if k in saved and isinstance(v, str):
                saved[k] = v.strip()

    system = platform.system()
    exe_name = "egmof-rs.exe" if system == "Windows" else "egmof-rs"
    repo_candidates = _candidate_repo_dirs(workspace_dir, saved["egmof_repo_dir"])

    # 1. Resolve egmof-rs binary
    binary_candidates: list[str] = []
    if saved["egmof_rs_bin"]:
        binary_candidates.append(saved["egmof_rs_bin"])
    if os.environ.get("EGMOF_RS_BIN"):
        binary_candidates.append(os.environ["EGMOF_RS_BIN"])
    for repo in repo_candidates:
        binary_candidates.append(str(repo / "egmof-rs" / "target" / "release" / exe_name))
        binary_candidates.append(str(repo / "egmof-rs" / "target" / "debug" / exe_name))
    binary_candidates.append(exe_name)

    binary_path: Path | None = None
    for cand in binary_candidates:
        resolved = _resolve_executable(cand, key="egmof_rs_bin", require_executable=True)
        if resolved is not None:
            binary_path = resolved
            break

    binary_version = _probe_binary_version(binary_path) if (binary_path and probe_binary) else None

    # 2. Resolve models directory containing ONNX graphs + metadata.json
    model_dir_candidates: list[Path] = []
    if saved["models_dir"]:
        model_dir_candidates.append(Path(saved["models_dir"]).expanduser())
    if os.environ.get("EGMOF_MODELS_DIR"):
        model_dir_candidates.append(Path(os.environ["EGMOF_MODELS_DIR"]).expanduser())
    model_dir_candidates.append(workspace_dir / "egmof_models")
    for repo in repo_candidates:
        model_dir_candidates.append(repo / "egmof-rs" / "models")

    models_dir: Path | None = None
    best_missing: list[str] = list(REQUIRED_ONNX_FILES)
    for mdir in model_dir_candidates:
        if not mdir.is_dir():
            continue
        missing = _missing_model_files(mdir)
        if not missing:
            models_dir = mdir.resolve()
            best_missing = []
            break
        if models_dir is None or len(missing) < len(best_missing):
            models_dir = mdir.resolve()
            best_missing = missing

    has_rf_model = bool(
        models_dir
        and (models_dir / OPTIONAL_ONNX_FILES[0]).is_file()
        and _is_within_dir(models_dir / OPTIONAL_ONNX_FILES[0], models_dir)
    )
    models_ready = bool(models_dir and not best_missing)

    # 3. Resolve optional isolated Python repo + env for 3D .cif assembly
    egmof_repo_dir: Path | None = None
    for repo in repo_candidates:
        validated_repo = _validate_egmof_repo_dir(repo)
        if validated_repo is not None:
            egmof_repo_dir = validated_repo
            break

    python_candidates: list[str] = []
    if saved["egmof_python_bin"]:
        python_candidates.append(saved["egmof_python_bin"])
    if os.environ.get("EGMOF_PYTHON_BIN"):
        python_candidates.append(os.environ["EGMOF_PYTHON_BIN"])
    if egmof_repo_dir is not None:
        if system == "Windows":
            python_candidates.append(str(egmof_repo_dir / ".venv" / "Scripts" / "python.exe"))
        else:
            python_candidates.append(str(egmof_repo_dir / ".venv" / "bin" / "python"))

    egmof_python_bin: Path | None = None
    for cand in python_candidates:
        resolved = _resolve_executable(cand, key="egmof_python_bin", require_executable=True)
        if resolved is not None:
            egmof_python_bin = resolved
            break

    cif_builder_ready = bool(egmof_repo_dir and egmof_python_bin)
    catalog = load_bb_catalog()
    selfies_installed = importlib.util.find_spec("selfies") is not None
    available_devices = ["auto", "dml", "cpu"] if system == "Windows" else ["auto", "cpu"]

    return {
        "config": saved,
        "binary_found": binary_path is not None,
        "binary_path": str(binary_path) if binary_path else None,
        "binary_version": binary_version,
        "models_ready": models_ready,
        "models_dir": str(models_dir) if models_dir else None,
        "missing_model_files": best_missing,
        "has_rf_model": has_rf_model,
        "egmof_repo_dir": str(egmof_repo_dir) if egmof_repo_dir else None,
        "egmof_python_bin": str(egmof_python_bin) if egmof_python_bin else None,
        "cif_builder_ready": cif_builder_ready,
        "selfies_installed": selfies_installed,
        "catalog_organic_count": len(catalog["organic_bbs"]),
        "available_devices": available_devices,
        "default_device": "dml" if system == "Windows" else "cpu",
    }


def build_egmof_rs_command(
    binary_path: str | Path,
    models_dir: str | Path,
    output_csv: str | Path,
    *,
    target: float = 25.0,
    num_samples: int = 64,
    sampler: str = "ddim",
    steps: int = 50,
    topk: int = 5,
    temperature: float = 1.0,
    max_len: int = 64,
    wmse_target: float = 0.5,
    device: str = "auto",
    seed: int = 42,
) -> list[str]:
    """Construct the ``egmof-rs generate`` argument vector."""
    if sampler not in ("ddpm", "ddim"):
        raise ValueError(f"Unsupported sampler: {sampler}")
    if device not in ("auto", "cpu", "dml"):
        raise ValueError(f"Unsupported device: {device}")
    return [
        str(binary_path),
        "generate",
        "--models-dir",
        str(models_dir),
        "--target",
        str(target),
        "--num-samples",
        str(int(num_samples)),
        "--sampler",
        sampler,
        "--steps",
        str(int(steps)),
        "--topk",
        str(int(topk)),
        "--temperature",
        str(temperature),
        "--max-len",
        str(int(max_len)),
        "--wmse-target",
        str(wmse_target),
        "--device",
        device,
        "--seed",
        str(int(seed)),
        "--output",
        str(output_csv),
    ]


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        parsed = float(s)
    except ValueError:
        return None
    if parsed != parsed:  # NaN
        return None
    return parsed


def parse_egmof_csv(
    csv_path_or_text: Path | str,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Parse ``egmof-rs`` CSV output (``filename,wmse,pred_value``) or plain MOF lines."""
    if max_rows is not None and max_rows <= 0:
        return []

    def _iter_nonempty_lines():
        if isinstance(csv_path_or_text, Path):
            with csv_path_or_text.open("r", encoding="utf-8-sig", errors="replace") as fh:
                for raw in fh:
                    ln = raw.strip()
                    if ln and not ln.startswith("#"):
                        yield ln
        else:
            for raw in io.StringIO(csv_path_or_text):
                ln = raw.strip()
                if ln and not ln.startswith("#"):
                    yield ln

    line_iter = _iter_nonempty_lines()
    try:
        first_line = next(line_iter, None)
        if first_line is None:
            return []

        header_tokens = [tok.strip().lower() for tok in first_line.split(",")]
        rows: list[dict[str, Any]] = []
        if "filename" in header_tokens or "mof" in header_tokens or "name" in header_tokens:
            reader = csv.DictReader(itertools.chain([first_line], line_iter))
            fields = list(reader.fieldnames or [])
            fn_col = next(
                (c for c in fields if c.strip().lower() in ("filename", "mof", "mof_name", "name")),
                fields[0],
            )
            wmse_col = next((c for c in fields if c.strip().lower() == "wmse"), None)
            pred_col = next(
                (c for c in fields if c.strip().lower() in ("pred_value", "prediction", "pred")),
                None,
            )
            for rec in reader:
                fname = str(rec.get(fn_col, "") or "").strip()
                if not fname:
                    continue
                rows.append(
                    {
                        "filename": fname,
                        "wmse": _parse_optional_float(rec.get(wmse_col)) if wmse_col else None,
                        "pred_value": _parse_optional_float(rec.get(pred_col)) if pred_col else None,
                    }
                )
                if max_rows is not None and len(rows) >= max_rows:
                    break
            return rows

        for line in itertools.chain([first_line], line_iter):
            if "," in line:
                parts = [p.strip() for p in line.split(",")]
                fname = parts[0]
                if not fname:
                    continue
                rows.append(
                    {
                        "filename": fname,
                        "wmse": _parse_optional_float(parts[1]) if len(parts) > 1 else None,
                        "pred_value": _parse_optional_float(parts[2]) if len(parts) > 2 else None,
                    }
                )
            else:
                rows.append({"filename": line, "wmse": None, "pred_value": None})
            if max_rows is not None and len(rows) >= max_rows:
                break
        return rows
    finally:
        line_iter.close()


def parse_egmof_stdout_metrics(stdout_text: str) -> dict[str, Any]:
    """Extract timing and hit-rate metrics printed by ``egmof-rs generate``."""
    metrics: dict[str, Any] = {}
    patterns: list[tuple[str, str, Callable[[re.Match[str]], Any]]] = [
        ("model_load_sec", r"\[TIME\]\s*Model loading\s*:\s*([0-9.]+)\s*s", lambda m: float(m.group(1))),
        ("prop2desc_sec", r"Prop2Desc\s*\([^)]*\)\s*:\s*([0-9.]+)\s*s", lambda m: float(m.group(1))),
        ("desc2mof_sec", r"Desc2MOF\s*\([^)]*\)\s*:\s*([0-9.]+)\s*s", lambda m: float(m.group(1))),
        ("mof2desc_sec", r"MOF2Desc\s*\([^)]*\)\s*:\s*([0-9.]+)\s*s", lambda m: float(m.group(1))),
        ("total_gen_sec", r"Total Generation Time\s*:\s*([0-9.]+)\s*s", lambda m: float(m.group(1))),
        (
            "passed_summary",
            r"Passed WMSE < [^:]+:\s*(\d+)\s*/\s*(\d+)\s*\(([0-9.]+)%\)",
            lambda m: {
                "passed": int(m.group(1)),
                "total": int(m.group(2)),
                "pass_rate_pct": float(m.group(3)),
            },
        ),
        (
            "pred_summary",
            r"mean=([\-0-9.]+)\s*[^,]*,\s*std=([0-9.]+)\s*[^,]*,\s*hit_rate[^\n]*=([0-9.]+)%",
            lambda m: {
                "pred_mean": float(m.group(1)),
                "pred_std": float(m.group(2)),
                "hit_rate_pct": float(m.group(3)),
            },
        ),
    ]
    for key, pat, parser in patterns:
        match = re.search(pat, stdout_text)
        if not match:
            continue
        val = parser(match)
        if isinstance(val, dict):
            metrics.update(val)
        else:
            metrics[key] = val
    return metrics


def _split_mof_tokens(name: str) -> list[str]:
    """Split a MOF name on ``+`` outside SELFIES ``[...]`` brackets."""
    clean = name.strip()
    if clean.lower().endswith(".cif"):
        clean = clean[:-4]
    tokens: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in clean:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "+" and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                tokens.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        tokens.append(tail)
    return tokens


@functools.lru_cache(maxsize=1)
def _load_selfies() -> Any:
    if importlib.util.find_spec("selfies") is None:
        raise RuntimeError("缺少 selfies 库，请运行 `uv pip install selfies>=2.2.0` 后重试")
    import selfies as sf

    return sf


@functools.lru_cache(maxsize=1)
def _load_rdkit_chem() -> Any:
    if importlib.util.find_spec("rdkit") is None:
        raise RuntimeError("缺少 RDKit 库，无法对有机配体封端")
    from rdkit import Chem

    return Chem


def decode_selfies_to_smiles_lr(selfies_str: str) -> str:
    """Decode a SELFIES string (with ``[Lr]`` attachment markers) to SMILES."""
    sf = _load_selfies()

    decoded = sf.decoder(selfies_str)
    if not decoded:
        raise ValueError(f"无法将 SELFIES 解码为 SMILES: {selfies_str}")
    return decoded


def cap_lr_smiles(smiles_lr: str, mode: str = "auto") -> dict[str, Any]:
    """Replace ``[Lr]`` attachment points on an organic linker with chemical caps.

    Modes:
    - ``auto``: ``[Lr]`` bonded to carbon (C, atomic number 6) becomes ``-COOH``
      (typical carboxylate coordination), while ``[Lr]`` bonded to heteroatoms
      (e.g. N/O/S) becomes ``-H``.

      This mirrors PORMAKE assembly: a connection point sits about half a bond
      length from its atom, and for carboxylate metal nodes the carboxylate
      carbon belongs to the node. So ``O=C([Lr])c1ccccc1`` legitimately caps
      to a glyoxylic acid. Whether the metal node really is a carboxylate is
      not visible here; :func:`extract_organic_linkers` reports that as
      ``cap_confidence``.
    - ``h``: all ``[Lr]`` become ``-H``.
    - ``cooh``: all ``[Lr]`` become ``-COOH``.
    - ``ch3``: all ``[Lr]`` become ``-CH3``.
    """
    if mode not in CAPPING_MODES:
        raise ValueError(f"Unsupported capping mode '{mode}', expected one of {CAPPING_MODES}")
    Chem = _load_rdkit_chem()

    mol = Chem.MolFromSmiles(smiles_lr)
    if mol is None:
        raise ValueError(f"RDKit 无法解析配体 SMILES: {smiles_lr}")

    rw = Chem.RWMol(mol)
    lr_indices = [atom.GetIdx() for atom in rw.GetAtoms() if atom.GetAtomicNum() == 103]
    if not lr_indices:
        raise ValueError(f"配体中未找到 [Lr] 连接位点: {smiles_lr}")

    cap_counts = {"cooh": 0, "h": 0, "ch3": 0}
    for idx in lr_indices:
        atom = rw.GetAtomWithIdx(idx)
        neighbors = list(atom.GetNeighbors())
        neighbor_z = neighbors[0].GetAtomicNum() if neighbors else 0
        effective = ("cooh" if neighbor_z == 6 else "h") if mode == "auto" else mode

        atom.SetFormalCharge(0)
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)
        if effective == "h":
            atom.SetAtomicNum(1)
            cap_counts["h"] += 1
        elif effective == "ch3":
            atom.SetAtomicNum(6)
            cap_counts["ch3"] += 1
        elif effective == "cooh":
            atom.SetAtomicNum(6)
            o_double = rw.AddAtom(Chem.Atom(8))
            o_single = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(idx, o_double, Chem.BondType.DOUBLE)
            rw.AddBond(idx, o_single, Chem.BondType.SINGLE)
            cap_counts["cooh"] += 1

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    out = Chem.RemoveHs(out)
    canonical = Chem.MolToSmiles(out, canonical=True)

    cap_labels = []
    if cap_counts["cooh"]:
        cap_labels.append(f"{cap_counts['cooh']}× -COOH")
    if cap_counts["h"]:
        cap_labels.append(f"{cap_counts['h']}× -H")
    if cap_counts["ch3"]:
        cap_labels.append(f"{cap_counts['ch3']}× -CH3")

    return {
        "smiles_lr": smiles_lr,
        "capped_smiles": canonical,
        "cn": len(lr_indices),
        "mode": mode,
        "caps_applied": ", ".join(cap_labels),
    }


def parse_mof_name(mof_name: str, catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    """Decompose an EGMOF sequence string into topology, metal SBUs, and organic linkers."""
    cat = catalog or load_bb_catalog()
    tokens = _split_mof_tokens(mof_name)
    if not tokens:
        return {
            "filename": mof_name,
            "topology": "",
            "metal_sbus": [],
            "direct_edges": [],
            "metal_link_classes": [],
            "organic_components": [],
            "unknown_components": [],
        }

    topology = tokens[0]
    metal_sbus: list[str] = []
    direct_edges: list[str] = []
    organic_components: list[dict[str, Any]] = []
    unknown_components: list[dict[str, str]] = []

    metal_nodes = cat["metal_nodes"]
    metal_edges = cat["metal_edges"]
    organic_bbs = cat["organic_bbs"]

    for tok in tokens[1:]:
        if tok == "E0":
            direct_edges.append(tok)
        elif tok in metal_nodes or tok in metal_edges:
            metal_sbus.append(tok)
        elif tok in organic_bbs:
            bb = organic_bbs[tok]
            source_kind = "known_edge" if bb["kind"] == "edge" else "known_node"
            organic_components.append(
                {
                    "token": tok,
                    "source_kind": source_kind,
                    "cn": int(bb["cn"]),
                    "selfies": str(bb["selfies"]),
                    "smiles_lr": str(bb["smiles_lr"]),
                }
            )
        elif "[" in tok and "]" in tok:
            cn = tok.count("[Lr]")
            if cn == 0:
                unknown_components.append({"token": tok, "reason": "SELFIES 缺少 [Lr] 连接位点"})
            else:
                organic_components.append(
                    {
                        "token": tok,
                        "source_kind": "novel_edge" if cn == 2 else "novel_node",
                        "cn": int(cn),
                        "selfies": tok,
                        "smiles_lr": None,
                    }
                )
        else:
            unknown_components.append({"token": tok, "reason": "未识别的构筑单元"})

    metal_links = cat.get("metal_links") or {}
    return {
        "filename": mof_name.strip(),
        "topology": topology,
        "metal_sbus": metal_sbus,
        "direct_edges": direct_edges,
        "metal_link_classes": sorted({metal_links.get(sbu, "unknown") for sbu in metal_sbus}),
        "organic_components": organic_components,
        "unknown_components": unknown_components,
    }


def _normalize_mof_rows(mof_rows: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in mof_rows:
        if isinstance(row, str):
            fname = row.strip()
            if fname:
                normalized.append({"filename": fname, "wmse": None, "pred_value": None})
        elif isinstance(row, dict):
            fname = str(row.get("filename", "") or "").strip()
            if fname:
                normalized.append(
                    {
                        "filename": fname,
                        "wmse": _parse_optional_float(row.get("wmse")),
                        "pred_value": _parse_optional_float(row.get("pred_value")),
                    }
                )
    return normalized


def assess_cap_confidence(
    caps_applied: str,
    capping_mode: str,
    link_class_sets: list[list[str]],
) -> tuple[str | None, str | None]:
    """Judge whether a ``-COOH``-capped linker is the real precursor of its parent MOFs.

    Args:
        caps_applied: Human-readable cap summary from :func:`cap_lr_smiles`.
        capping_mode: The capping mode that was used.
        link_class_sets: For every parent MOF, the sorted metal-link classes of its
            metal SBUs (``parse_mof_name(...)["metal_link_classes"]``).

    Returns:
        ``(confidence, note)``. ``confidence`` is ``None`` when no ``-COOH`` cap was
        applied or the mode was forced by the user (``h`` / ``ch3``); ``high`` when at
        least one parent MOF uses only carboxylate metal nodes; ``low`` when every
        parent uses a non-carboxylate or mixed connection; ``unknown`` otherwise.
    """
    if capping_mode not in ("auto", "cooh") or "COOH" not in (caps_applied or ""):
        return None, None
    known_sets = [classes for classes in link_class_sets if classes and "unknown" not in classes]
    if any(classes == ["carboxylate"] for classes in known_sets):
        return "high", None
    if not known_sets:
        return "unknown", "母体 MOF 的金属节点连接方式未知，-COOH 封端按羧酸根节点假设处理"
    labels = sorted({METAL_LINK_LABELS.get(c, c) for classes in known_sets for c in classes})
    return (
        "low",
        f"母体 MOF 的金属节点经{'、'.join(labels)}连接（非纯羧酸根），-COOH 封端只是近似，真实前驱体可能不同",
    )


def _source_rank_key(src: dict[str, Any]) -> tuple[int, float, str]:
    wmse = src.get("wmse")
    return (1 if wmse is None else 0, float(wmse) if wmse is not None else 0.0, src.get("filename", ""))


def _svg_keyword(fn: Callable[..., Any]) -> str | None:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    for name in ("render_svg", "include_svg"):
        if name in params and params[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
        ):
            return name
    return "render_svg" if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()) else None


def extract_organic_linkers(
    mof_rows: list[Any],
    *,
    capping_mode: str = "auto",
    deduplicate: bool = True,
    catalog: dict[str, Any] | None = None,
    cap_fn: Callable[[str, str], dict[str, Any]] | None = None,
    decode_fn: Callable[[str], str] | None = None,
    inspect_fn: Callable[..., dict[str, Any]] | None = None,
    max_svg_render: int | None = DEFAULT_MAX_SVG_RENDER,
) -> dict[str, Any]:
    """Extract, cap, deduplicate, and optionally ZAO-inspect organic linkers from MOFs."""
    if capping_mode not in CAPPING_MODES:
        raise ValueError(f"Unsupported capping mode: {capping_mode}")

    cat = catalog or load_bb_catalog()
    cap_impl = cap_fn or cap_lr_smiles
    decode_impl = decode_fn or decode_selfies_to_smiles_lr
    normalized_rows = _normalize_mof_rows(mof_rows)

    novel_edge_idx = 0
    novel_node_idx = 0
    novel_id_by_selfies: dict[str, str] = {}

    mof_records: list[dict[str, Any]] = []
    linker_groups: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []
    errors: list[dict[str, str]] = []
    decode_cache: dict[str, tuple[bool, Any]] = {}
    cap_cache: dict[tuple[str, str], tuple[bool, Any]] = {}

    for mof_idx, row in enumerate(normalized_rows):
        parsed = parse_mof_name(row["filename"], catalog=cat)
        mof_organic_labels: list[str] = []

        for comp_idx, comp in enumerate(parsed["organic_components"]):
            if comp["source_kind"].startswith("known_"):
                linker_id = comp["token"]
            else:
                selfies_key = comp["selfies"]
                if selfies_key not in novel_id_by_selfies:
                    if comp["cn"] == 2:
                        novel_edge_idx += 1
                        novel_id_by_selfies[selfies_key] = f"Novel_E{novel_edge_idx}"
                    else:
                        novel_node_idx += 1
                        novel_id_by_selfies[selfies_key] = f"Novel_N{novel_node_idx}"
                linker_id = novel_id_by_selfies[selfies_key]
            mof_organic_labels.append(linker_id)

            try:
                smiles_lr = comp["smiles_lr"]
                if not smiles_lr:
                    selfies_str = comp["selfies"]
                    cached_decode = decode_cache.get(selfies_str)
                    if cached_decode is None:
                        try:
                            smiles_lr = decode_impl(selfies_str)
                        except Exception as exc:
                            decode_cache[selfies_str] = (False, exc)
                            raise
                        decode_cache[selfies_str] = (True, smiles_lr)
                    else:
                        ok, payload = cached_decode
                        if not ok:
                            raise payload
                        smiles_lr = payload

                cap_key = (smiles_lr, capping_mode)
                cached_cap = cap_cache.get(cap_key)
                if cached_cap is None:
                    try:
                        capped = cap_impl(smiles_lr, capping_mode)
                    except Exception as exc:
                        cap_cache[cap_key] = (False, exc)
                        raise
                    cap_cache[cap_key] = (True, capped)
                else:
                    ok, payload = cached_cap
                    if not ok:
                        raise payload
                    capped = payload
            except Exception as exc:
                errors.append({"filename": row["filename"], "token": linker_id, "error": str(exc)})
                continue

            capped_smiles = capped["capped_smiles"]
            group_key = capped_smiles if deduplicate else f"{mof_idx}:{comp_idx}:{capped_smiles}"

            if group_key not in linker_groups:
                ordered_keys.append(group_key)
                linker_groups[group_key] = {
                    "linker_id": linker_id,
                    "source_kind": comp["source_kind"],
                    "is_novel": comp["source_kind"].startswith("novel_"),
                    "cn": int(capped.get("cn", comp["cn"])),
                    "caps_applied": capped.get("caps_applied", ""),
                    "selfies": comp["selfies"],
                    "smiles_lr": smiles_lr,
                    "capped_smiles": capped_smiles,
                    "_mof_map": {},
                    "_link_classes": {},
                }
            else:
                # Prefer known BB ID over novel alias if both cap to the same canonical molecule
                existing = linker_groups[group_key]
                if existing["is_novel"] and not comp["source_kind"].startswith("novel_"):
                    existing["linker_id"] = linker_id
                    existing["source_kind"] = comp["source_kind"]
                    existing["is_novel"] = False

            linker_groups[group_key]["_mof_map"][row["filename"]] = {
                "filename": row["filename"],
                "wmse": row["wmse"],
                "pred_value": row["pred_value"],
                "metal_link_classes": parsed["metal_link_classes"],
            }
            linker_groups[group_key]["_link_classes"][row["filename"]] = parsed["metal_link_classes"]

        mof_records.append(
            {
                "index": mof_idx,
                "filename": row["filename"],
                "wmse": row["wmse"],
                "pred_value": row["pred_value"],
                "topology": parsed["topology"],
                "metal_sbus": parsed["metal_sbus"],
                "direct_edges": parsed["direct_edges"],
                "metal_link_classes": parsed["metal_link_classes"],
                "organic_labels": mof_organic_labels,
                "unknown_components": parsed["unknown_components"],
            }
        )

    linkers: list[dict[str, Any]] = []
    known_count = 0
    novel_count = 0
    zao_eligible_count = 0
    low_confidence_count = 0
    svg_preview_limit = max_svg_render
    svg_preview_count = 0
    inspect_cache: dict[str, dict[str, Any]] = {}
    svg_keyword = (
        _svg_keyword(inspect_fn) if inspect_fn else None
    )

    for idx, key in enumerate(ordered_keys):
        grp = linker_groups[key]
        sources = sorted(grp.pop("_mof_map").values(), key=_source_rank_key)
        link_class_sets = list(grp.pop("_link_classes").values())
        grp["cap_confidence"], grp["cap_note"] = assess_cap_confidence(
            grp["caps_applied"], capping_mode, link_class_sets
        )
        if grp["cap_confidence"] == "low":
            low_confidence_count += 1
        wmses = [s["wmse"] for s in sources if s["wmse"] is not None]
        preds = [s["pred_value"] for s in sources if s["pred_value"] is not None]

        grp["index"] = idx
        grp["mof_count"] = len(sources)
        grp["source_mofs"] = sources
        grp["best_wmse"] = min(wmses) if wmses else None
        grp["best_pred_value"] = sources[0]["pred_value"] if sources else None
        grp["mean_pred_value"] = round(sum(preds) / len(preds), 4) if preds else None

        if inspect_fn is not None:
            want_svg = svg_preview_limit is None or idx < svg_preview_limit
            capped_smi = grp["capped_smiles"]
            cached_inspection = inspect_cache.get(capped_smi)
            if cached_inspection is None:
                if svg_keyword:
                    cached_inspection = inspect_fn(capped_smi, grp["linker_id"], **{svg_keyword: want_svg})
                else:
                    cached_inspection = inspect_fn(capped_smi, grp["linker_id"])
                inspect_cache[capped_smi] = cached_inspection
            inspection = dict(cached_inspection)
            if "name" in inspection:
                inspection["name"] = grp["linker_id"]
            if not want_svg and "svg" in inspection:
                inspection["svg"] = None
            grp["inspection"] = inspection
            if inspection.get("eligible"):
                zao_eligible_count += 1
            if inspection.get("svg"):
                svg_preview_count += 1
        else:
            grp["inspection"] = None

        if grp["is_novel"]:
            novel_count += 1
        else:
            known_count += 1
        linkers.append(grp)

    summary: dict[str, Any] = {
        "total_mofs": len(normalized_rows),
        "unique_linkers": len(linkers),
        "known_linkers": known_count,
        "novel_linkers": novel_count,
        "zao_eligible_count": zao_eligible_count,
        "low_confidence_count": low_confidence_count,
        "error_count": len(errors),
    }
    if svg_preview_limit is not None:
        summary["svg_preview_limit"] = svg_preview_limit
        summary["svg_preview_count"] = svg_preview_count

    return {
        "capping_mode": capping_mode,
        "deduplicate": deduplicate,
        "summary": summary,
        "mofs": mof_records,
        "linkers": linkers,
        "errors": errors,
    }


def build_cif_subprocess_script() -> str:
    """Return an isolated Python script executed in the EGMOF virtualenv to build ``.cif`` files."""
    return r'''
import json
import sys
from pathlib import Path

import pormake as pm
from egmof.builder.build_MOFs import name_to_mof
from egmof.builder.make_bbs import make_bb


def split_tokens(name: str) -> list[str]:
    clean = name[:-4] if name.lower().endswith(".cif") else name
    out, cur, depth = [], [], 0
    for ch in clean:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "+" and depth == 0:
            s = "".join(cur).strip()
            if s:
                out.append(s)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def main() -> int:
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_dir = Path(req["out_dir"])
    bb_dir = Path(req["new_bb_dir"])
    opt_engine = req.get("opt_engine", "mmff")
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_dir.mkdir(parents=True, exist_ok=True)

    db = pm.Database()
    results = []
    bb_cache: dict[str, tuple[bool, str]] = {}
    for idx, mof_name in enumerate(req["mof_names"]):
        tokens = split_tokens(mof_name)
        if len(tokens) < 2:
            results.append({"filename": mof_name, "ok": False, "error": "Invalid MOF token format"})
            continue
        resolved = [tokens[0]]
        failed_bb = None
        for tok in tokens[1:]:
            if "[" in tok and "]" in tok:
                cached = bb_cache.get(tok)
                if cached is None:
                    ok, bb_name = make_bb(tok, str(bb_dir), engine=opt_engine)
                    bb_cache[tok] = (ok, bb_name)
                else:
                    ok, bb_name = cached
                if not ok:
                    failed_bb = tok
                    break
                resolved.append(bb_name)
            else:
                resolved.append(tok)
        if failed_bb is not None:
            results.append({"filename": mof_name, "ok": False, "error": f"Failed to build BB: {failed_bb}"})
            continue
        resolved_name = "+".join(resolved)
        try:
            mof = name_to_mof(resolved_name, db=db, new_bb_dir=str(bb_dir))
            if isinstance(mof, str):
                results.append({"filename": mof_name, "ok": False, "error": f"Skipped: {mof}"})
                continue
            safe_stem = "".join(ch if ch.isalnum() or ch in ("+", "-", "_") else "_" for ch in resolved_name)[:120]
            cif_path = out_dir / f"{idx + 1:03d}_{safe_stem}.cif"
            mof.write_cif(str(cif_path))
            print(f"[OK] {mof_name} -> {cif_path.name}", flush=True)
            results.append({"filename": mof_name, "ok": True, "cif_file": cif_path.name, "resolved": resolved_name})
        except Exception as exc:
            print(f"[FAIL] {mof_name} -> {exc}", flush=True)
            results.append({"filename": mof_name, "ok": False, "error": str(exc)})
    Path(req["result_json"]).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''.lstrip()


def run_isolated_cif_build(
    egmof_python_bin: str | Path,
    egmof_repo_dir: str | Path,
    mof_names: list[str],
    zip_output_path: Path,
    *,
    opt_engine: str = "mmff",
    log_cb: Callable[[str], None] | None = None,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run ``pormake`` / ``build_MOFs`` in an isolated EGMOF Python subprocess and zip ``.cif`` files."""
    if not mof_names:
        raise ValueError("请至少选择一个待组装的 MOF")
    if opt_engine not in ("mmff", "uff", "xtb"):
        raise ValueError(f"Unsupported optimization engine: {opt_engine}")

    validated_python = _resolve_executable(str(egmof_python_bin), key="egmof_python_bin", require_executable=True)
    if validated_python is None:
        raise ValueError("无效的 EGMOF Python 解释器路径")
    validated_repo = _validate_egmof_repo_dir(egmof_repo_dir)
    if validated_repo is None:
        raise ValueError("无效的 EGMOF 仓库目录（缺少 src/egmof/builder/build_MOFs.py）")

    with tempfile.TemporaryDirectory(prefix="egmof_cif_") as tmp_str:
        tmp_dir = Path(tmp_str)
        script_path = tmp_dir / "build_cifs_runner.py"
        req_path = tmp_dir / "request.json"
        res_path = tmp_dir / "result.json"
        cifs_dir = tmp_dir / "cifs"
        new_bb_dir = tmp_dir / "new_bbs"

        script_path.write_text(build_cif_subprocess_script(), encoding="utf-8")
        req_path.write_text(
            json.dumps(
                {
                    "mof_names": mof_names,
                    "out_dir": str(cifs_dir),
                    "new_bb_dir": str(new_bb_dir),
                    "result_json": str(res_path),
                    "opt_engine": opt_engine,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        src_path = str(validated_repo / "src")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
        env["PYTHONIOENCODING"] = "utf-8"

        rc = run_streaming_process(
            [str(validated_python), str(script_path), str(req_path)],
            timeout_sec=timeout_sec,
            on_line=log_cb,
            cancel_event=cancel_event,
            cwd=validated_repo,
            env=env,
        )
        if rc != 0:
            raise RuntimeError(f"EGMOF CIF 组装进程异常退出 (exit={rc})")
        if not res_path.is_file():
            raise RuntimeError("CIF 组装进程未生成结果清单")

        items = json.loads(res_path.read_text(encoding="utf-8"))
        cif_files = sorted(cifs_dir.glob("*.cif"))
        if not cif_files:
            raise RuntimeError("没有任何 MOF 成功生成 .cif 文件（请检查拓扑与构筑单元兼容度或 xtb/pormake 环境）")

        zip_output_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for cif in cif_files:
                zf.write(cif, arcname=cif.name)

    ok_count = sum(1 for item in items if item.get("ok"))
    return {
        "ok": True,
        "requested_count": len(mof_names),
        "success_count": ok_count,
        "zip_filename": zip_output_path.name,
        "items": items,
    }
