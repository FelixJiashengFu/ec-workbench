"""FastAPI backend for ZAO 分子工作台 with local and WSL2 engines."""

from __future__ import annotations

from array import array
import asyncio
import contextlib
import csv
import ctypes
import gc
import html
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import uuid
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import zao as zao_pkg
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
try:
    from starlette.middleware.gzip import GZipMiddleware
except ImportError:  # pragma: no cover - bare-Python test stubs without starlette
    GZipMiddleware = None
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover - minimal test stub or older sklearn
    StratifiedGroupKFold = None
from zao import ZAOClassifier, ZAORegressor, ZAOTransformer, scaffold_groups
from zao.predictors.estimator import default_features
from zao.preprocess.standardize import standardize_smiles

from . import __version__ as workbench_version
from . import catalog
from . import history as job_history
from . import quantum
from . import similarity as sim
from .advisor import (
    _clean_target_value,
    _compute_applicability_features,
    assess_predict_applicability,
    audit_dataset,
    build_hardware_profile,
    build_regression_quantile_bins,
    compute_scaffold_split_diagnostics,
    infer_csv_target_profiles,
    infer_target_profile,
    rank_models_for_query,
    stratified_scaffold_train_test_split,
)
from .csv_safety import sanitize_csv_cell, sanitize_csv_row, unsanitize_csv_cell
from .decimer import router as decimer_router
from .egmof_bridge import (
    DEFAULT_MAX_SVG_RENDER,
    CAPPING_MODES,
    DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    DEMO_EGMOF_MOFS,
    ProcessCancelled,
    build_egmof_rs_command,
    detect_egmof_environment,
    extract_organic_linkers,
    kill_process_tree,
    parse_egmof_csv,
    parse_egmof_stdout_metrics,
    run_isolated_cif_build,
    run_streaming_process,
    save_egmof_config,
    validate_egmof_config,
)
from .hf_cache import check_weights, resolve_hf_hub_dir
from .holdout import build_multi_predict_outputs, build_predict_outputs, compute_classification_summary
from .validation import validate_holdout
from .jobqueue import FifoJobLock, QueueFullError
from .local_guard import (
    ALLOW_REMOTE_EGMOF_CONFIG_ENV,
    ALLOW_REMOTE_HOST_CONTROL_ENV,
    LocalOnlyGuard,
    is_egmof_http_config_allowed,
    is_host_control_allowed,
)
from .studio import router as studio_router
from .train_cache import (
    fit_with_optional_groups,
    predict_with_cached_features,
    serialize_scaffold_groups,
)
from .model_io import (
    ModelIntegrityError,
    load_verified_model,
    resolve_key_path,
    save_signed_model,
    signature_path_for,
    verify_model_signature,
)
from .precomputed_zao import PrecomputedZAOTransformer, replace_transformer_instances
from .asset_ops import (
    AssetOpError,
    atomic_delete_paths as _asset_atomic_delete_paths,
    atomic_rename_paths as _asset_atomic_rename_paths,
    ensure_contained as _asset_ensure_contained,
    list_orphaned_model_files as _list_orphaned_model_files,
    validate_asset_stem as _asset_validate_asset_stem,
)
from .presets import ENCODE_PRESETS, SCAFFOLD_PRESET, TRAIN_DEMO_ESOL
from .schemas import (
    ClusterMembersExportRequest,
    ClusterRequest,
    CompoundLookup,
    EgmofBuildCifRequest,
    EgmofConfigRequest,
    EgmofExtractRequest,
    EgmofGenerateRequest,
    EncodeRequest,
    HoldoutValidationRequest,
    InspectRequest,
    LibraryMatchRequest,
    MAX_BATCH_SEARCH_QUERIES,
    MAX_EGMOF_CIF_MOFS,
    MAX_EGMOF_MOFS,
    MAX_EGMOF_NAME_LEN,
    MAX_EGMOF_SVG_RENDER,
    MAX_SCREENING_MODELS,
    MAX_SMILES_PER_REQUEST,
    ModelMatchRequest,
    MultiPredictRequest,
    OpenFolderRequest,
    PredictRequest,
    PreflightRequest,
    QuantumRequest,
    RenameAssetRequest,
    ScaffoldRequest,
    SearchRequest,
    TrainRequest,
    VALID_SCAFFOLD_TYPES,
    VALID_SCORING_BY_TASK_TYPE,
    validate_train_scoring,
)
from .system_probes import (
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    TTLCache as _TTLCache,
    _SVG_LEADING_TITLE_RE,
    _SVG_OPEN_RE,
    annotate_svg_label,
    env_positive_int as _env_positive_int,
    get_ram_info_linux as _get_ram_info_linux,
    get_ram_info_macos as _get_ram_info_macos,
    get_ram_info_windows as _get_ram_info_windows,
    safe_filename,
    to_wsl_path,
)

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
MODELS_DIR = WORKSPACE_DIR / "models"
JOBS_DIR = WORKSPACE_DIR / "jobs"
LOGS_DIR = WORKSPACE_DIR / "logs"

for _d in (OUTPUTS_DIR, MODELS_DIR, JOBS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ZAO 分子工作台", version=workbench_version)
if GZipMiddleware is not None:
    app.add_middleware(GZipMiddleware, minimum_size=1024)
# Loopback-only API: refuse DNS-rebinding hosts and cross-site writes (see app/local_guard.py).
# Registered after GZipMiddleware so LocalOnlyGuard executes outermost (LIFO).
app.add_middleware(LocalOnlyGuard)
app.include_router(decimer_router)
app.include_router(studio_router)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")



UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB
MAX_UPLOAD_BYTES = _env_positive_int("ZAO_MAX_UPLOAD_BYTES", 50 * 1024 * 1024)  # 50 MiB
MAX_BATCH_SEARCH_SVG_RENDER = _env_positive_int("ZAO_MAX_BATCH_SEARCH_SVG_RENDER", 36)
MAX_QUEUE_SIZE = _env_positive_int("ZAO_MAX_QUEUE_SIZE", 32)
MAX_RETAINED_JOBS = _env_positive_int("ZAO_MAX_RETAINED_JOBS", 50)
MAX_HISTORY_LOG_LINES = _env_positive_int("ZAO_MAX_HISTORY_LOG_LINES", job_history.MAX_LOG_LINES)
MAX_HISTORY_LOG_BYTES = _env_positive_int("ZAO_MAX_HISTORY_LOG_BYTES", job_history.MAX_LOG_BYTES)
LOCAL_PREDICT_CHUNK_SIZE = 256
_TERMINAL_JOB_STATUSES = frozenset({"done", "error", "cancelled"})

# One heavy task at a time, handed out in submission order and introspectable
# through GET /api/queue (see app/jobqueue.py).
_job_lock = FifoJobLock(max_queue_size=MAX_QUEUE_SIZE)
_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
_jobs_lock = threading.Lock()
_LIBRARY_CACHE_MAX_ENTRIES = 4
_LIBRARY_INDEX_CACHE_MAX_ENTRIES = 16
_CLUSTER_INDEX_CACHE_MAX_ENTRIES = 16
# Cache of loaded embedding libraries: stem -> {stamp, names, smiles, valid_idx, valid_mask, unit, dim}.
_library_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
_library_cache_lock = threading.Lock()
# Lightweight metadata-only LRU cache for browsing/matching: stem -> {stamp, names, smiles, valid_idx, valid_mask, dim, [smiles_lookup]}.
_library_index_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
_library_index_cache_lock = threading.Lock()
# Per-file byte-offset index LRU cache for outputs/cluster_*.csv: resolved path -> {stamp, clusters: {cid: array('Q')}}.
_cluster_index_cache: OrderedDict[Path, dict[str, Any]] = OrderedDict()
_cluster_index_cache_lock = threading.Lock()
# Per-stem single-flight locks to deduplicate concurrent disk loads while releasing global cache locks.
_library_inflight_locks_guard = threading.Lock()
_library_inflight_locks: dict[tuple[str, str], tuple[threading.Lock, int]] = {}
# Active job cancellation events, FIFO tickets, and history metadata.
_cancel_events: dict[str, threading.Event] = {}
_job_tickets: dict[str, Any] = {}
_job_meta: dict[str, dict[str, Any]] = {}
_win_transformer: ZAOTransformer | None = None
_win_transformer_key: tuple[str, str] | None = None
_VERIFIED_MODEL_CACHE_MAX_ENTRIES = 2
_verified_model_cache: OrderedDict[
    tuple[str, tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]],
    Any,
] = OrderedDict()
_verified_model_cache_lock = threading.Lock()
_wsl_status_cache: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Built-in presets & demo datasets
# ---------------------------------------------------------------------------

# ENCODE_PRESETS, TRAIN_DEMO_ESOL, and SCAFFOLD_PRESET are defined in app/presets.py and re-exported above.


# ---------------------------------------------------------------------------
# Helpers: Hardware telemetry, WSL2 routing, SVG rendering, safety
# ---------------------------------------------------------------------------


def _probe_ram_info() -> dict[str, float]:
    try:
        if IS_WINDOWS:
            return _get_ram_info_windows()
        if IS_MACOS:
            return _get_ram_info_macos()
        return _get_ram_info_linux()
    except Exception:
        return {"total_gb": 0.0, "avail_gb": 0.0, "used_percent": 0.0}


def get_ram_info(force: bool = False) -> dict[str, float]:
    res = _system_probe_cache.get_or_set(("ram_info",), RAM_INFO_TTL_SEC, _probe_ram_info, force=force)
    return dict(res)


RAM_INFO_TTL_SEC = 2.0
GPU_INFO_TTL_SEC = 5.0
HF_WEIGHTS_TTL_SEC = 60.0
EGMOF_ENV_TTL_SEC = 30.0

_system_probe_cache = _TTLCache()
_recent_files_cache_lock = threading.Lock()
_recent_files_cache: dict[tuple[Path, int], tuple[tuple[Any, ...], list[dict[str, Any]]]] = {}
_saved_models_cache_lock = threading.Lock()
_saved_models_cache: dict[Path, tuple[tuple[Any, ...], list[dict[str, Any]]]] = {}
_model_meta_cache: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def invalidate_egmof_environment_cache() -> None:
    _system_probe_cache.invalidate_prefix("egmof_env")


def invalidate_system_caches() -> None:
    _system_probe_cache.invalidate(("gpu_info",))
    _system_probe_cache.invalidate(("ram_info",))
    _system_probe_cache.invalidate_prefix("hf_weights")
    with _recent_files_cache_lock:
        _recent_files_cache.clear()
    with _saved_models_cache_lock:
        _saved_models_cache.clear()
    with _library_index_cache_lock:
        _library_index_cache.clear()
    with _cluster_index_cache_lock:
        _cluster_index_cache.clear()


def _probe_gpu_info() -> dict[str, Any]:
    creationflags = subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,temperature.gpu,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            creationflags=creationflags,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "available": True,
            "name": first[0].strip(),
            "vram_used_mib": round(float(first[1].strip())),
            "vram_total_mib": round(float(first[2].strip())),
            "vram_free_mib": round(float(first[3].strip())),
            "temp_c": round(float(first[4].strip())),
            "util_percent": round(float(first[5].strip())),
            "driver": first[6].strip(),
        }
    except Exception:
        # Check for MPS on macOS when NVIDIA telemetry is unavailable.
        if IS_MACOS and torch.backends.mps.is_available():
            return {"available": False, "apple_mps": True}
        return {"available": False}


def get_gpu_info(force: bool = False) -> dict[str, Any]:
    res = _system_probe_cache.get_or_set(("gpu_info",), GPU_INFO_TTL_SEC, _probe_gpu_info, force=force)
    return dict(res)


def check_wsl_status(force: bool = False) -> dict[str, Any]:
    global _wsl_status_cache
    if _wsl_status_cache is not None and not force:
        return _wsl_status_cache
    if not IS_WINDOWS:
        # WSL2 只存在于 Windows；macOS / Linux 上直接报告不可用，前端会自动回退到本机引擎。
        _wsl_status_cache = {"available": False, "error": "WSL2 仅支持 Windows 系统"}
        return _wsl_status_cache
    try:
        cmd = (
            "~/zao-workspace/.venv/bin/python -c "
            "\"import importlib.metadata as m, shutil, subprocess; "
            "nv = m.version('nvmolkit'); zv = m.version('zao'); "
            "gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).returncode == 0 if shutil.which('nvidia-smi') else False; "
            "print(gpu, nv, zv)\""
        )
        res = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", cmd],
            capture_output=True,
            text=True,
            timeout=25,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            parts = res.stdout.strip().splitlines()[-1].split()
            _wsl_status_cache = {
                "available": parts[0] == "True",
                "nvmolkit": parts[1] if len(parts) > 1 else "ok",
                "zao": parts[2] if len(parts) > 2 else "0.1.0",
            }
        else:
            _wsl_status_cache = {"available": False, "error": res.stderr.strip()[:200]}
    except Exception as exc:
        _wsl_status_cache = {"available": False, "error": str(exc)}
    return _wsl_status_cache


def check_hf_weights_cached(force: bool = False) -> bool:
    hub_dir = resolve_hf_hub_dir()
    return bool(
        _system_probe_cache.get_or_set(
            ("hf_weights", str(hub_dir)),
            HF_WEIGHTS_TTL_SEC,
            lambda: check_weights(hub_dir),
            force=force,
        )
    )


def get_egmof_environment(probe_binary: bool = False, force: bool = False) -> dict[str, Any]:
    ws_resolved = WORKSPACE_DIR.resolve()
    cfg_path = ws_resolved / "egmof_config.json"
    try:
        cfg_st = cfg_path.stat()
        cfg_sig: tuple[int, int] | None = (cfg_st.st_mtime_ns, cfg_st.st_size)
    except OSError:
        cfg_sig = None
    key = ("egmof_env", str(ws_resolved), bool(probe_binary), cfg_sig)
    res = _system_probe_cache.get_or_set(
        key,
        EGMOF_ENV_TTL_SEC,
        lambda: detect_egmof_environment(WORKSPACE_DIR, probe_binary=probe_binary),
        force=force,
    )
    return dict(res)


def _file_stat_key(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _verified_model_cache_key(
    model_path: Path,
) -> tuple[str, tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    try:
        resolved = model_path.resolve()
        return (
            str(resolved),
            _file_stat_key(model_path),
            _file_stat_key(signature_path_for(model_path)),
            _file_stat_key(resolve_key_path()),
        )
    except OSError:
        return None


def _clear_verified_model_cache() -> None:
    with _verified_model_cache_lock:
        _verified_model_cache.clear()


def _evict_verified_model_cache(model_path: Path | str) -> None:
    target = str(Path(model_path).resolve())
    with _verified_model_cache_lock:
        stale_keys = [k for k in _verified_model_cache if k[0] == target]
        for k in stale_keys:
            _verified_model_cache.pop(k, None)


def _get_cached_verified_model(model_path: Path | str) -> Any:
    path = Path(model_path)
    cache_key = _verified_model_cache_key(path)
    if cache_key is None:
        return load_verified_model(path)
    with _verified_model_cache_lock:
        if cache_key in _verified_model_cache:
            _verified_model_cache.move_to_end(cache_key)
            return _verified_model_cache[cache_key]
    est = load_verified_model(path)
    post_key = _verified_model_cache_key(path)
    if post_key == cache_key:
        with _verified_model_cache_lock:
            stale_keys = [k for k in _verified_model_cache if k[0] == cache_key[0] and k != cache_key]
            for stale in stale_keys:
                _verified_model_cache.pop(stale, None)
            _verified_model_cache[cache_key] = est
            _verified_model_cache.move_to_end(cache_key)
            while len(_verified_model_cache) > _VERIFIED_MODEL_CACHE_MAX_ENTRIES:
                _verified_model_cache.popitem(last=False)
    return est


def unload_windows_model() -> bool:
    global _win_transformer, _win_transformer_key
    was_loaded = _win_transformer is not None
    _win_transformer = None
    _win_transformer_key = None
    _clear_verified_model_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif IS_MACOS and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return was_loaded


def _pick_local_device() -> str:
    """Best inference device for the local (non-WSL2) engine on this OS."""
    if torch.cuda.is_available():
        return "cuda"
    if IS_MACOS and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_windows_transformer(num_conformers: int, batch_size: int, chunk_size: int, n_jobs: int) -> ZAOTransformer:
    global _win_transformer, _win_transformer_key
    device = _pick_local_device()
    conformer_backend = "cpu"
    key = (device, conformer_backend)
    if _win_transformer is None or _win_transformer_key != key:
        unload_windows_model()
        _win_transformer = ZAOTransformer(
            device=device,
            conformer_backend=conformer_backend,
            num_conformers=num_conformers,
            batch_size=batch_size,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
        )
        _win_transformer_key = key
    else:
        _win_transformer.num_conformers = num_conformers
        _win_transformer.batch_size = batch_size
        _win_transformer.chunk_size = chunk_size
        _win_transformer.n_jobs = n_jobs
    return _win_transformer


# annotate_svg_label is defined in app/system_probes.py and re-exported above.


def mol_to_svg(mol: Chem.Mol, width: int = 190, height: int = 125, label: str | None = None) -> str:
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return annotate_svg_label(drawer.GetDrawingText(), label=label)


def inspect_single_molecule(smi: str, name: str, render_svg: bool = True) -> dict[str, Any]:
    raw_mol = Chem.MolFromSmiles(smi)
    if raw_mol is None:
        return {
            "name": name,
            "smiles": smi,
            "canonical_smiles": None,
            "eligible": False,
            "reason": "SMILES 无法解析",
            "mw": None,
            "atoms_with_h": None,
            "formula": None,
            "svg": None,
        }

    svg = mol_to_svg(raw_mol, label=name or smi) if render_svg else None
    mw_raw = Descriptors.MolWt(raw_mol)
    formula = rdMolDescriptors.CalcMolFormula(raw_mol)
    std = standardize_smiles(smi)
    if std is None:
        reason = "分子量不在 (100, 1000) Da" if not (100.0 < mw_raw < 1000.0) else "分子标准化未通过"
        return {
            "name": name,
            "smiles": smi,
            "canonical_smiles": Chem.MolToSmiles(raw_mol),
            "eligible": False,
            "reason": reason,
            "mw": round(mw_raw, 2),
            "atoms_with_h": Chem.AddHs(raw_mol).GetNumAtoms(),
            "formula": formula,
            "svg": svg,
        }

    std_mol = Chem.AddHs(Chem.MolFromSmiles(std))
    n_atoms = std_mol.GetNumAtoms()
    mw = Descriptors.MolWt(std_mol)
    if n_atoms > 100:
        eligible = False
        reason = f"含氢原子数 {n_atoms} > 100"
    elif AllChem.MMFFGetMoleculeProperties(std_mol) is None:
        eligible = False
        reason = "缺少 MMFF94 力场参数"
    else:
        eligible = True
        reason = "可编码"

    return {
        "name": name,
        "smiles": smi,
        "canonical_smiles": std,
        "eligible": eligible,
        "reason": reason,
        "mw": round(mw, 2),
        "atoms_with_h": n_atoms,
        "formula": formula,
        "svg": svg,
    }


def compute_pca_2d(valid_emb: np.ndarray) -> tuple[list[list[float]], list[float]]:
    return sim.pca_2d(valid_emb)


def compute_cosine_matrix(valid_emb: np.ndarray) -> list[list[float]]:
    if valid_emb.shape[0] == 0:
        return []
    norms = np.linalg.norm(valid_emb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = valid_emb / norms
    return np.clip(unit @ unit.T, -1.0, 1.0).tolist()


def list_recent_files(folder: Path, limit: int = 25) -> list[dict[str, Any]]:
    resolved = folder.resolve()
    try:
        dir_mtime_ns = folder.stat().st_mtime_ns
    except OSError:
        return []
    entries: list[tuple[str, os.stat_result]] = []
    try:
        with os.scandir(folder) as it:
            for entry in it:
                name = entry.name
                if name.startswith("._") or name.endswith(".meta.json") or name.endswith(".sig"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                entries.append((name, st))
    except OSError:
        return []

    entries.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)
    top = entries[:limit]
    sig = (dir_mtime_ns, tuple((name, st.st_mtime_ns, st.st_size) for name, st in top))
    cache_key = (resolved, limit)
    with _recent_files_cache_lock:
        cached = _recent_files_cache.get(cache_key)
        if cached is not None and cached[0] == sig:
            return [dict(item) for item in cached[1]]

    items = [
        {
            "name": name,
            "size_kb": round(st.st_size / 1024, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        }
        for name, st in top
    ]
    with _recent_files_cache_lock:
        _recent_files_cache[cache_key] = (sig, [dict(item) for item in items])
    return items


def _read_model_meta_cached(meta_path: Path, meta_st: os.stat_result | None) -> dict[str, Any]:
    if meta_st is None:
        return {}
    key = meta_path.resolve()
    with _saved_models_cache_lock:
        cached = _model_meta_cache.get(key)
        if cached is not None and cached[0] == meta_st.st_mtime_ns and cached[1] == meta_st.st_size:
            return cached[2]
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = parsed if isinstance(parsed, dict) else {}
    except Exception:
        meta = {}
    with _saved_models_cache_lock:
        if len(_model_meta_cache) >= 512:
            _model_meta_cache.clear()
        _model_meta_cache[key] = (meta_st.st_mtime_ns, meta_st.st_size, meta)
    return meta


def _check_model_signature_status(model_path: Path, sig_st: os.stat_result | None) -> str:
    if sig_st is None:
        return "missing_sig"
    try:
        verify_model_signature(model_path)
        return "valid"
    except (ModelIntegrityError, FileNotFoundError, OSError):
        return "invalid_sig"


def list_orphaned_model_files() -> list[dict[str, Any]]:
    """Return ``.joblib.sig`` and ``.meta.json`` files in ``models/`` without a matching ``.joblib``."""
    return _list_orphaned_model_files(MODELS_DIR)


def list_saved_models() -> list[dict[str, Any]]:
    resolved_dir = MODELS_DIR.resolve()
    try:
        dir_mtime_ns = MODELS_DIR.stat().st_mtime_ns
    except OSError:
        return []

    try:
        key_st = resolve_key_path().stat()
        key_sig: tuple[int, int] | None = (key_st.st_mtime_ns, key_st.st_size)
    except OSError:
        key_sig = None

    raw_entries: list[tuple[Path, os.stat_result, Path, os.stat_result | None, os.stat_result | None]] = []
    try:
        with os.scandir(MODELS_DIR) as it:
            for entry in it:
                name = entry.name
                if name.startswith("._") or not name.endswith(".joblib"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                p = Path(entry.path)
                meta_path = p.with_suffix(".meta.json")
                try:
                    meta_st: os.stat_result | None = meta_path.stat()
                except OSError:
                    meta_st = None
                sig_path = signature_path_for(p)
                try:
                    sig_st: os.stat_result | None = sig_path.stat()
                except OSError:
                    sig_st = None
                raw_entries.append((p, st, meta_path, meta_st, sig_st))
    except OSError:
        return []

    raw_entries.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)
    sig = (
        dir_mtime_ns,
        key_sig,
        tuple(
            (
                p.name,
                st.st_mtime_ns,
                st.st_size,
                meta_st.st_mtime_ns if meta_st else None,
                meta_st.st_size if meta_st else None,
                sig_st.st_mtime_ns if sig_st else None,
                sig_st.st_size if sig_st else None,
            )
            for p, st, _mp, meta_st, sig_st in raw_entries
        ),
    )
    with _saved_models_cache_lock:
        cached = _saved_models_cache.get(resolved_dir)
        if cached is not None and cached[0] == sig:
            return [dict(item) for item in cached[1]]

    models = []
    for p, st, meta_path, meta_st, sig_st in raw_entries:
        meta = _read_model_meta_cached(meta_path, meta_st)
        sig_status = _check_model_signature_status(p, sig_st)
        warnings: list[str] = []
        if sig_status == "missing_sig":
            warnings.append("missing_sig")
        elif sig_status == "invalid_sig":
            warnings.append("invalid_sig")
        if meta_st is None:
            warnings.append("missing_meta")
        models.append(
            {
                "name": p.stem,
                "filename": p.name,
                "size_kb": round(st.st_size / 1024, 1),
                "engine": meta.get("engine", "windows"),
                "task_type": meta.get("task_type", "regression"),
                "n_samples": meta.get("n_samples"),
                "cv_scores": meta.get("cv_scores", {}),
                "blocks": meta.get("blocks", {}),
                "metrics": meta.get("metrics", {}),
                "scoring": meta.get("scoring"),
                "mw_min": meta.get("mw_min"),
                "mw_max": meta.get("mw_max"),
                "atom_count_max": meta.get("atom_count_max"),
                "generic_scaffold_count": meta.get("generic_scaffold_count"),
                "job_id": meta.get("job_id"),
                "library_stem": meta.get("library_stem"),
                "source_dataset": meta.get("source_dataset"),
                "signature_status": sig_status,
                "has_sig": sig_st is not None,
                "has_meta": meta_st is not None,
                "bundle_warnings": warnings,
                "created_at": meta.get(
                    "created_at",
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                ),
            }
        )
    with _saved_models_cache_lock:
        _saved_models_cache[resolved_dir] = (sig, [dict(item) for item in models])
    return models


def _compute_training_domain_meta(
    smiles: Sequence[str],
    groups: Sequence[Any],
    scoring: str | None = None,
    *,
    max_scaffolds: int = 2000,
) -> dict[str, Any]:
    """Compute chemical-space bounds for a trained model's .meta.json."""
    mws: list[float] = []
    max_atoms: int | None = None
    seen_smiles: set[str] = set()
    for raw in smiles:
        smi = (raw or "").strip() if isinstance(raw, str) else ""
        if not smi or smi in seen_smiles:
            continue
        seen_smiles.add(smi)
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mw = float(Descriptors.MolWt(mol))
            mws.append(mw)
            atoms_h = int(mol.GetNumAtoms() + sum(atom.GetTotalNumHs() for atom in mol.GetAtoms()))
            if max_atoms is None or atoms_h > max_atoms:
                max_atoms = atoms_h
        except Exception:
            continue

    # Reuse the generic scaffold partition validated before queueing.
    unique_scaffolds = sorted({str(g) for g in groups if g is not None and str(g) != ""})

    return {
        "scoring": scoring or "auto",
        "mw_min": round(min(mws), 1) if mws else None,
        "mw_max": round(max(mws), 1) if mws else None,
        "atom_count_max": max_atoms,
        "generic_scaffold_count": len(unique_scaffolds),
        "training_scaffolds": unique_scaffolds[:max_scaffolds],
    }


def _append_job_log_lines(job_id: str, lines: list[str]) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["logs"].extend(lines)


def append_job_log(job_id: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    _append_job_log_lines(job_id, [f"[{ts}] {msg}"])


def _discard_job_outputs(job_id: str, *paths: Path) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            append_job_log(job_id, f"无法清理 {path.name}：{exc}")


def summarize_result(kind: str, result: dict[str, Any] | None) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Headline numbers and produced files for one finished job, by kind."""
    res = result or {}
    outputs: list[dict[str, str]] = []
    seen_outputs: set[tuple[str, str]] = set()
    for folder, key in (
        ("outputs", "output_npy_name"),
        ("outputs", "output_csv_name"),
        ("outputs", "output_cif_name"),
        ("outputs", "mof_csv_name"),
        ("outputs", "output_linkers_csv_name"),
        ("outputs", "zip_filename"),
        ("models", "model_filename"),
    ):
        name = res.get(key)
        if name:
            entry = (folder, str(name))
            if entry not in seen_outputs:
                seen_outputs.add(entry)
                outputs.append({"folder": folder, "name": str(name)})

    if kind == "encode":
        summary = {
            "有效分子": f"{res.get('valid_count', '-')} / {res.get('total_count', '-')}",
            "向量维度": res.get("dim"),
            "耗时": f"{res.get('elapsed_sec', '-')} s",
            "峰值显存": f"{res.get('peak_vram_mib', 0)} MiB",
        }
    elif kind == "quantum":
        summary = {}
        for key in (
            "name", "smiles", "model", "method", "basis", "electrons", "energy",
            "homo_ev", "lumo_ev", "gap_ev", "s2", "cycles", "convergence", "max_cycle",
        ):
            if key in res and res[key] not in (None, ""):
                val = res[key]
                if key in ("homo_ev", "lumo_ev", "gap_ev"):
                    val = sim.round_or_none(val, 4)
                summary[key] = val
        mult = res.get("multiplicity")
        s2_val = res.get("s2")
        if (
            isinstance(mult, int)
            and not isinstance(mult, bool)
            and mult > 1
            and isinstance(s2_val, (int, float))
            and not isinstance(s2_val, bool)
        ):
            expected_s2 = (mult * mult - 1) / 4.0
            s2_dev = abs(float(s2_val) - expected_s2)
            summary["s2_expected"] = round(expected_s2, 4)
            summary["s2_deviation"] = round(s2_dev, 4)
            if s2_dev > 0.1:
                summary["spin_contaminated"] = True
        cycles_val = res.get("cycles")
        if isinstance(cycles_val, int) and not isinstance(cycles_val, bool) and cycles_val >= 40:
            summary["slow_convergence"] = True
    elif kind == "train":
        metrics = res.get("metrics") or res.get("cv_scores") or {}
        summary = {"任务类型": res.get("task_type"), "样本数": res.get("n_samples")}
        for key, value in list(metrics.items())[:4]:
            summary[str(key)] = sim.round_or_none(value)
    elif kind == "predict":
        summary = {"预测分子": res.get("count"), "模型": res.get("model_name")}
        if res.get("n_evaluated") is not None:
            summary["n_evaluated"] = res.get("n_evaluated")
        metrics = res.get("metrics")
        if isinstance(metrics, dict):
            for key in ("r2", "rmse", "mae", "accuracy", "f1_weighted"):
                if key in metrics:
                    summary[key] = sim.round_or_none(metrics.get(key))
    elif kind == "scaffold":
        summary = {
            "分子数": res.get("total") if res.get("total") is not None else res.get("total_molecules"),
            "骨架数": res.get("n_scaffolds") if res.get("n_scaffolds") is not None else res.get("unique_scaffolds"),
            "划分": res.get("mode") or res.get("split_mode"),
        }
    elif kind == "search":
        summary = {
            "查询": res.get("query_label"),
            "库": res.get("library"),
            "命中": res.get("returned"),
            "最高相似度": sim.round_or_none(res.get("top_score")),
        }
    elif kind == "cluster":
        summary = {
            "库": res.get("library"),
            "分子数": res.get("n_molecules"),
            "簇数": res.get("k"),
            "轮廓系数": sim.round_or_none(res.get("silhouette")),
            "挑选": res.get("n_picked"),
        }
    elif kind == "egmof_generate":
        ext_summary = res.get("summary") if isinstance(res.get("summary"), dict) else {}
        mof_count = res.get("mofs_count")
        if mof_count is None:
            mof_count = ext_summary.get("total_mofs")
        if mof_count is None:
            mof_count = res.get("MOF 数")
        if mof_count is None and isinstance(res.get("mofs"), list):
            mof_count = len(res["mofs"])
        unique_linkers = ext_summary.get("unique_linkers")
        if unique_linkers is None:
            unique_linkers = res.get("独特配体")
        if unique_linkers is None and isinstance(res.get("linkers"), list):
            unique_linkers = len(res["linkers"])
        zao_eligible = ext_summary.get("zao_eligible_count")
        if zao_eligible is None:
            zao_eligible = res.get("通过 ZAO 校验")
        summary = {
            "MOF 数": mof_count,
            "独特配体": unique_linkers,
            "通过 ZAO 校验": zao_eligible,
        }
    elif kind == "egmof_cif":
        success_count = res.get("success_count")
        requested_count = res.get("requested_count")
        if success_count is not None and requested_count is not None:
            success_text = f"{success_count} / {requested_count}"
        else:
            success_text = res.get("成功")
        summary = {
            "成功": success_text,
        }
    else:
        summary = {k: v for k, v in res.items() if isinstance(v, (int, float, str)) and k != "ok"}
        summary = dict(list(summary.items())[:6])
    return {k: v for k, v in summary.items() if v not in (None, "")}, outputs


def _extract_provenance(req: Any) -> dict[str, Any]:
    """Extract optional workflow-chain and session provenance fields from a request model."""
    return {
        "chain_id": getattr(req, "chain_id", None),
        "recipe_id": getattr(req, "recipe_id", None),
        "chain_step": getattr(req, "chain_step", None),
        "parent_job_id": getattr(req, "parent_job_id", None),
        "session_id": getattr(req, "session_id", None),
        "session_name": getattr(req, "session_name", None),
    }


def record_history(
    job_id: str,
    kind: str,
    status: str,
    *,
    engine: str = "local",
    params: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    replay: dict[str, Any] | None = None,
    error: str | None = None,
    started_at: float | None = None,
    chain_id: str | None = None,
    recipe_id: str | None = None,
    chain_step: int | None = None,
    parent_job_id: str | None = None,
    session_id: str | None = None,
    session_name: str | None = None,
) -> None:
    """Persist one finished job. History is a convenience, so disk errors stay silent."""
    try:
        summary, outputs = summarize_result(kind, result)
        with _jobs_lock:
            job = _jobs.get(job_id)
            log_snapshot = list(job.get("logs") or []) if job is not None else []
            meta_prov = (_job_meta.get(job_id) or {}).get("provenance") or {}
        if chain_id is None:
            chain_id = meta_prov.get("chain_id")
        if recipe_id is None:
            recipe_id = meta_prov.get("recipe_id")
        if chain_step is None:
            chain_step = meta_prov.get("chain_step")
        if parent_job_id is None:
            parent_job_id = meta_prov.get("parent_job_id")
        if session_id is None:
            session_id = meta_prov.get("session_id")
        if session_name is None:
            session_name = meta_prov.get("session_name")
        has_logs = False
        log_lines = 0
        if status in _TERMINAL_JOB_STATUSES and log_snapshot:
            try:
                bounded_logs, _truncated = job_history.bound_log_lines(
                    log_snapshot,
                    max_lines=MAX_HISTORY_LOG_LINES,
                    max_bytes=MAX_HISTORY_LOG_BYTES,
                )
                if bounded_logs:
                    job_history.save_log_sidecar(
                        JOBS_DIR,
                        job_id,
                        bounded_logs,
                        max_lines=MAX_HISTORY_LOG_LINES,
                        max_bytes=MAX_HISTORY_LOG_BYTES,
                    )
                    has_logs = True
                    log_lines = len(bounded_logs)
            except Exception:  # pragma: no cover - log sidecar failure must not block history
                has_logs = False
                log_lines = 0
        job_history.save_record(
            JOBS_DIR,
            job_history.build_record(
                job_id,
                kind,
                status,
                engine=engine,
                params=params or {},
                summary=summary,
                outputs=outputs,
                replay=replay,
                error=error,
                has_logs=has_logs,
                log_lines=log_lines,
                started_at=started_at,
                chain_id=chain_id,
                recipe_id=recipe_id,
                chain_step=chain_step,
                parent_job_id=parent_job_id,
                session_id=session_id,
                session_name=session_name,
            ),
        )
        if status == "done" and isinstance(result, dict):
            job_history.save_result_sidecar(JOBS_DIR, job_id, result)
    except Exception:  # pragma: no cover - history must never break a job
        pass
    invalidate_system_caches()


@contextlib.contextmanager
def _acquire_library_inflight_lock(key: tuple[str, str]):
    """Serialize concurrent cold loads for the same ``(kind, stem)`` without holding global cache locks."""
    with _library_inflight_locks_guard:
        lock, waiters = _library_inflight_locks.get(key, (None, 0))
        if lock is None:
            lock = threading.Lock()
        _library_inflight_locks[key] = (lock, waiters + 1)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _library_inflight_locks_guard:
            cur_lock, waiters = _library_inflight_locks.get(key, (None, 0))
            if cur_lock is lock:
                if waiters <= 1:
                    _library_inflight_locks.pop(key, None)
                else:
                    _library_inflight_locks[key] = (lock, waiters - 1)


def _valid_indices_from_mask(mask: Any) -> list[int]:
    if hasattr(mask, "dtype") and hasattr(np, "flatnonzero"):
        return np.flatnonzero(mask).tolist()
    return [i for i, ok in enumerate(mask) if ok]


def _put_library_index_cache(stem: str, entry: dict[str, Any]) -> None:
    with _library_index_cache_lock:
        _library_index_cache[stem] = entry
        _library_index_cache.move_to_end(stem)
        while len(_library_index_cache) > _LIBRARY_INDEX_CACHE_MAX_ENTRIES:
            _library_index_cache.popitem(last=False)


def _library_stamp(*paths: Path) -> tuple[tuple[Path, int, int, int, int], ...]:
    """Identify both files independently, including replacements with preserved mtimes."""
    stamps = []
    for path in paths:
        st = path.stat()
        stamps.append((path, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(stamps)


def _lookup_library_index_cached(stem: str, stamp: tuple) -> dict[str, Any] | None:
    with _library_index_cache_lock:
        cached = _library_index_cache.get(stem)
        if cached and cached["stamp"] == stamp:
            _library_index_cache.move_to_end(stem)
            return cached
    with _library_cache_lock:
        full = _library_cache.get(stem)
        if full and full["stamp"] == stamp:
            _library_cache.move_to_end(stem)
            meta: dict[str, Any] | None = {
                "stem": stem,
                "stamp": stamp,
                "names": full["names"],
                "smiles": full["smiles"],
                "valid_idx": full["valid_idx"],
                "valid_mask": full["valid_mask"],
                "dim": full["dim"],
            }
        else:
            meta = None
    if meta is not None:
        _put_library_index_cache(stem, meta)
    return meta


def get_library_index(stem: str) -> dict[str, Any]:
    """Load (and LRU-cache) lightweight library metadata without allocating full matrices."""
    npy_path, csv_path = sim.resolve_library(OUTPUTS_DIR, stem)
    stamp = _library_stamp(npy_path, csv_path)
    cached = _lookup_library_index_cached(stem, stamp)
    if cached is not None:
        return cached

    with _acquire_library_inflight_lock(("index", stem)):
        stamp = _library_stamp(npy_path, csv_path)
        cached = _lookup_library_index_cached(stem, stamp)
        if cached is not None:
            return cached

        names, smiles, ok_flags = sim.read_library_index_with_ok(csv_path)
        shape = sim.npy_shape(npy_path)
        dim = 0
        if shape is not None:
            if len(shape) != 2:
                raise sim.LibraryError(f"{npy_path.name} 不是二维矩阵（shape={shape}）")
            if shape[0] > sim.MAX_LIBRARY_ROWS:
                raise sim.LibraryError(f"库过大（{shape[0]} 行 > {sim.MAX_LIBRARY_ROWS} 行上限）")
            if shape[0] != len(names):
                raise sim.LibraryError(
                    f"{stem}: .npy 有 {shape[0]} 行，.csv 有 {len(names)} 行，两者不匹配"
                )
            dim = int(shape[1])

        if ok_flags is not None and shape is not None:
            mask: Any = ok_flags
            valid_idx = [i for i, ok in enumerate(ok_flags) if ok]
        else:
            mask = sim.valid_row_mask_chunked(npy_path)
            if len(mask) != len(names):
                raise sim.LibraryError(
                    f"{stem}: .npy 有 {len(mask)} 行，.csv 有 {len(names)} 行，两者不匹配"
                )
            valid_idx = _valid_indices_from_mask(mask)

        if not valid_idx:
            raise sim.LibraryError(f"{stem}: 没有成功编码的分子（全部为 NaN）")

        entry = {
            "stem": stem,
            "stamp": stamp,
            "names": names,
            "smiles": smiles,
            "valid_idx": valid_idx,
            "valid_mask": mask,
            "dim": dim,
        }
        _put_library_index_cache(stem, entry)
        return entry


def get_library(stem: str) -> dict[str, Any]:
    """Load (and LRU-cache) one embedding library, dropping all-NaN failed rows."""
    npy_path, csv_path = sim.resolve_library(OUTPUTS_DIR, stem)
    stamp = _library_stamp(npy_path, csv_path)
    with _library_cache_lock:
        cached = _library_cache.get(stem)
        if cached and cached["stamp"] == stamp:
            _library_cache.move_to_end(stem)
            return cached

    with _acquire_library_inflight_lock(("full", stem)):
        stamp = _library_stamp(npy_path, csv_path)
        with _library_cache_lock:
            cached = _library_cache.get(stem)
            if cached and cached["stamp"] == stamp:
                _library_cache.move_to_end(stem)
                return cached

        names: list[str] | None = None
        smiles: list[str] | None = None
        with _library_index_cache_lock:
            idx_cached = _library_index_cache.get(stem)
            if idx_cached and idx_cached["stamp"] == stamp:
                _library_index_cache.move_to_end(stem)
                names = idx_cached["names"]
                smiles = idx_cached["smiles"]
        if names is None or smiles is None:
            names, smiles = sim.read_library_index(csv_path)

        matrix = sim.load_matrix(npy_path)
        if matrix.shape[0] != len(names):
            raise sim.LibraryError(
                f"{stem}: .npy 有 {matrix.shape[0]} 行，.csv 有 {len(names)} 行，两者不匹配"
            )
        mask = sim.valid_row_mask(matrix)
        valid_idx = _valid_indices_from_mask(mask)
        if not valid_idx:
            raise sim.LibraryError(f"{stem}: 没有成功编码的分子（全部为 NaN）")
        entry = {
            "stem": stem,
            "stamp": stamp,
            "names": names,
            "smiles": smiles,
            "valid_idx": valid_idx,
            "valid_mask": mask,
            "unit": sim.normalize_rows(matrix[mask]),
            "dim": int(matrix.shape[1]),
        }
        with _library_cache_lock:
            _library_cache[stem] = entry
            _library_cache.move_to_end(stem)
            while len(_library_cache) > _LIBRARY_CACHE_MAX_ENTRIES:
                _library_cache.popitem(last=False)
        return entry


def _render_library_hit_svg(smiles: str, name: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return mol_to_svg(mol, 170, 110, label=name) if mol is not None else None


def library_hit(entry: dict[str, Any], row: int, score: float, rank: int, with_svg: bool) -> dict[str, Any]:
    """One search/cluster row rendered for the UI."""
    orig = entry["valid_idx"][row]
    smi = entry["smiles"][orig]
    hit: dict[str, Any] = {
        "rank": rank,
        "index": orig,
        "name": entry["names"][orig] or f"Mol_{orig + 1}",
        "smiles": smi,
        "score": sim.round_or_none(score, 5),
    }
    if with_svg:
        hit["svg"] = _render_library_hit_svg(smi, hit["name"])
    return hit


WSL_PROGRESS_PREFIX = "@@ZAO_PROGRESS "


def _process_wsl_log_lines(job_id: str, lines: list[str]) -> None:
    """Parse structured progress markers from WSL2 worker logs and append plain log lines."""
    plain_lines: list[str] = []
    for line in lines:
        if line.startswith(WSL_PROGRESS_PREFIX):
            raw = line[len(WSL_PROGRESS_PREFIX):].strip()
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict) and isinstance(payload.get("phase"), str) and payload["phase"]:
                    current = int(payload.get("current", 0))
                    total = int(payload.get("total", 0))
                    pct_raw = payload.get("percent")
                    pct = float(pct_raw) if pct_raw is not None else None
                    _set_job_progress(job_id, payload["phase"], current, total, pct)
                    continue
            except Exception:
                pass
        plain_lines.append(line)
    if plain_lines:
        _append_job_log_lines(job_id, plain_lines)


def _read_wsl_progress_log(job_id: str, path: Path, offset: int, *, final: bool = False) -> int:
    """Consume appended lines once, keeping an unfinished UTF-8 line for the next poll."""
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
    except FileNotFoundError:
        return offset
    end = len(data) if final else data.rfind(b"\n") + 1
    if end:
        _process_wsl_log_lines(job_id, data[:end].decode("utf-8", errors="replace").splitlines())
    return offset + end


def _is_cif_completion_line(line: str) -> bool:
    """Return True if a CIF builder log line signals completion of one MOF."""
    stripped = line.lstrip()
    return stripped.startswith("[OK]") or stripped.startswith("[FAIL]")


def run_wsl_job(
    job_id: str,
    req_payload: dict[str, Any],
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Unload the local model, run the WSL2 worker, and stream its progress log."""
    if not IS_WINDOWS:
        raise RuntimeError("WSL2 引擎仅支持 Windows 系统，请切换到本机引擎")
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessCancelled("WSL2 计算任务已取消")
    if unload_windows_model():
        append_job_log(job_id, "已卸载本机模型并清理 GPU 缓存，为 WSL2 腾出显存")

    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    req_file = job_dir / "request.json"
    log_file = job_dir / "progress.log"
    res_file = job_dir / "result.json"

    req_file.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")

    worker_wsl = to_wsl_path(Path(__file__).resolve().parent / "wsl_worker.py")
    job_dir_wsl = to_wsl_path(job_dir)
    cmd = [
        "wsl",
        "-d",
        "Ubuntu",
        "--",
        "bash",
        "-lc",
        f"~/zao-workspace/.venv/bin/python '{worker_wsl}' --job-dir '{job_dir_wsl}'",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    log_offset = 0
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            kill_process_tree(proc)
            raise ProcessCancelled("WSL2 计算任务已取消")
        log_offset = _read_wsl_progress_log(job_id, log_file, log_offset)
        time.sleep(0.35)

    if cancel_event is not None and cancel_event.is_set():
        raise ProcessCancelled("WSL2 计算任务已取消")

    stdout_rest = proc.stdout.read() if proc.stdout else ""
    _read_wsl_progress_log(job_id, log_file, log_offset, final=True)

    if res_file.exists():
        data = json.loads(res_file.read_text(encoding="utf-8"))
        if data.get("ok"):
            return data
        raise RuntimeError(data.get("error", "WSL2 计算任务失败"))

    raise RuntimeError(f"WSL2 计算进程异常退出 (code={proc.returncode}): {stdout_rest[-400:]}")


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


# Request schemas and validation constants are defined in app/schemas.py and re-exported above.


def _output_stamp(job_id: str | None = None) -> str:
    """Timestamp plus a unique suffix, so two requests in the same second never share a file."""
    return f"{time.strftime('%Y%m%d_%H%M%S')}_{job_id or uuid.uuid4().hex[:10]}"


async def _read_upload_limited(
    file: UploadFile,
    max_bytes: int | None = None,
    chunk_size: int = UPLOAD_CHUNK_BYTES,
) -> bytes:
    """Read an UploadFile in fixed chunks and abort with HTTP 413 as soon as max_bytes is exceeded."""
    limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        read_size = min(chunk_size, limit - total + 1)
        chunk = await file.read(read_size)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            if limit >= 1024 * 1024:
                limit_label = f"{limit / (1024 * 1024):g} MB"
            else:
                limit_label = f"{limit} bytes"
            raise HTTPException(
                status_code=413,
                detail=f"上传文件超过大小上限（{limit_label}）",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _prune_finished_jobs_locked() -> None:
    """Evict oldest finished jobs beyond MAX_RETAINED_JOBS; never evict queued/running jobs."""
    finished_ids = [
        jid for jid, rec in _jobs.items() if rec.get("status") in _TERMINAL_JOB_STATUSES
    ]
    excess = len(finished_ids) - MAX_RETAINED_JOBS
    if excess > 0:
        for old_id in finished_ids[:excess]:
            _jobs.pop(old_id, None)
            _cancel_events.pop(old_id, None)
            _job_tickets.pop(old_id, None)
            _job_meta.pop(old_id, None)


def _create_job(kind: str) -> str:
    job_id = uuid.uuid4().hex[:10]
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "label": kind,
            "status": "queued",
            "logs": [],
            "result": None,
            "error": None,
            "progress": {
                "phase": "queued",
                "current": 0,
                "total": 0,
                "percent": 0.0,
            },
        }
    return job_id


def _new_cancellable_job(kind: str) -> tuple[str, threading.Event]:
    job_id = uuid.uuid4().hex[:10]
    event = threading.Event()
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "label": kind,
            "status": "queued",
            "logs": [],
            "result": None,
            "error": None,
            "progress": {
                "phase": "queued",
                "current": 0,
                "total": 0,
                "percent": 0.0,
            },
        }
        _cancel_events[job_id] = event
    return job_id, event


def _register_cancellable_job(
    kind: str,
    *,
    label: str = "",
    engine: str = "local",
    params: dict[str, Any] | None = None,
    replay: dict[str, Any] | None = None,
    queue: bool = True,
    before_register_locked: Any = None,
) -> tuple[str, threading.Event, Any]:
    """Register a cancellable job, enforcing queue / active job capacity with HTTP 429."""
    job_id = uuid.uuid4().hex[:10]
    display_label = label or kind
    event = threading.Event()
    ticket = None
    limit = _job_lock.max_queue_size
    resolved_params = dict(params or {})
    resolved_replay = replay
    with _jobs_lock:
        if before_register_locked is not None:
            overrides = before_register_locked()
            if isinstance(overrides, dict):
                if overrides.get("label"):
                    display_label = str(overrides["label"])
                if isinstance(overrides.get("params"), dict):
                    resolved_params = dict(overrides["params"])
                if "replay" in overrides:
                    resolved_replay = overrides["replay"]
        if limit is not None:
            active = sum(
                1 for rec in _jobs.values() if rec.get("status") not in _TERMINAL_JOB_STATUSES
            )
            if active >= limit:
                raise HTTPException(
                    status_code=429,
                    detail=f"任务队列已满（上限 {limit}），请等待当前任务完成后重试",
                )
        if queue:
            try:
                ticket = _job_lock.submit(job_id, kind, display_label)
            except QueueFullError as exc:
                raise HTTPException(
                    status_code=429,
                    detail=f"任务队列已满（上限 {limit}），请等待当前任务完成后重试",
                ) from exc
        _jobs[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "label": display_label,
            "status": "queued",
            "logs": [],
            "result": None,
            "error": None,
            "progress": {
                "phase": "queued",
                "current": 0,
                "total": 0,
                "percent": 0.0,
            },
        }
        _cancel_events[job_id] = event
        _job_tickets[job_id] = ticket
        _job_meta[job_id] = {
            "kind": kind,
            "engine": engine,
            "params": resolved_params,
            "replay": resolved_replay,
            "history_recorded": False,
        }
    return job_id, event, ticket


def _set_job_running(job_id: str) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["status"] = "running"


def _set_job_progress(
    job_id: str,
    phase: str,
    current: int = 0,
    total: int = 0,
    percent: float | None = None,
) -> None:
    if percent is not None:
        pct = round(max(0.0, min(100.0, float(percent))), 1)
    elif total > 0:
        pct = round(max(0.0, min(100.0, 100.0 * current / total)), 1)
    else:
        pct = 0.0
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None and job["status"] not in _TERMINAL_JOB_STATUSES:
            job["progress"] = {
                "phase": phase,
                "current": int(current),
                "total": int(total),
                "percent": pct,
            }


def _check_cancelled(cancel_event: threading.Event, message: str = "任务已取消") -> None:
    if cancel_event.is_set():
        raise ProcessCancelled(message)


def _begin_running_job(job_id: str, cancel_event: threading.Event, ticket: Any) -> bool:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return False
        if (ticket is not None and getattr(ticket, "dropped", False)) or cancel_event.is_set() or job["status"] == "cancelled":
            _cancel_events.pop(job_id, None)
            _job_tickets.pop(job_id, None)
            return False
        job["status"] = "running"
        prog = job.get("progress")
        if isinstance(prog, dict) and prog.get("phase") == "queued":
            prog["phase"] = "starting"
        return True


def _finish_job(
    job_id: str,
    status: str,
    *,
    result: Any = None,
    error: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error
            if diagnostics is not None:
                job["diagnostics"] = diagnostics
            job["status"] = status
            _jobs.move_to_end(job_id)
        _cancel_events.pop(job_id, None)
        _job_tickets.pop(job_id, None)
        meta = _job_meta.get(job_id)
        if meta is not None:
            meta["history_recorded"] = True
        _prune_finished_jobs_locked()


def _mark_job_cancelled(job_id: str, reason: str = "任务已取消") -> None:
    _finish_job(job_id, "cancelled", error=reason)


def _finish_cancelled_job(
    job_id: str,
    reason: str = "任务已取消",
    *,
    started_at: float | None = None,
) -> None:
    record_args: dict[str, Any] | None = None
    with _jobs_lock:
        meta = _job_meta.get(job_id)
        if meta is not None and not meta["history_recorded"]:
            meta["history_recorded"] = True
            record_args = {
                "kind": meta["kind"],
                "engine": meta["engine"],
                "params": meta["params"],
                "replay": meta.get("replay"),
            }
    if record_args is not None:
        record_history(
            job_id,
            record_args["kind"],
            "cancelled",
            engine=record_args["engine"],
            params=record_args["params"],
            replay=record_args["replay"],
            error=reason,
            started_at=started_at,
        )
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["status"] = "cancelled"
            job["error"] = reason
            job["progress"] = {**job["progress"], "phase": "cancelled"}
            _jobs.move_to_end(job_id)
        _cancel_events.pop(job_id, None)
        _job_tickets.pop(job_id, None)
        _prune_finished_jobs_locked()


def _cleanup_job_handles(job_id: str) -> None:
    with _jobs_lock:
        _cancel_events.pop(job_id, None)
        _job_tickets.pop(job_id, None)
        meta = _job_meta.get(job_id)
        if meta is not None:
            meta["history_recorded"] = True


def _start_job_worker(job_id: str, worker: Callable[[], None]) -> None:
    """Return capacity to the queue when the OS cannot start a worker thread."""
    try:
        threading.Thread(target=worker, daemon=True).start()
    except RuntimeError as exc:
        with _jobs_lock:
            ticket = _job_tickets.pop(job_id, None)
            if ticket is not None:
                _job_lock.drop(ticket)
            _jobs.pop(job_id, None)
            _cancel_events.pop(job_id, None)
            _job_meta.pop(job_id, None)
        raise HTTPException(
            status_code=503,
            detail="无法启动任务线程，请稍后重试",
        ) from exc


def _job_public_payload(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        ticket = _job_tickets.get(job_id)
        status = job["status"]
        cancellable = job_id in _cancel_events and status in ("queued", "running", "cancelling")
        progress = dict(job.get("progress") or {"phase": status, "current": 0, "total": 0, "percent": 0.0})
        snapshot = dict(job)
        snapshot["logs"] = job["logs"].copy()
        queue_pos = _job_lock.position(ticket) if ticket is not None and status == "queued" else 0
    return {
        **snapshot,
        "queue_position": queue_pos,
        "cancellable": cancellable,
        "progress": progress,
    }


def _write_egmof_linkers_csv(linkers: list[dict[str, Any]], csv_path: Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "linker_id",
                "source_kind",
                "cn",
                "caps_applied",
                "capped_smiles",
                "cap_confidence",
                "mof_count",
                "best_wmse",
                "best_pred_value",
                "zao_eligible",
                "zao_reason",
                "mw",
                "source_mofs",
            ]
        )
        for item in linkers:
            insp = item.get("inspection") or {}
            src_names = "; ".join(s.get("filename", "") for s in item.get("source_mofs", []))
            writer.writerow(
                sanitize_csv_row(
                    [
                        item.get("linker_id", ""),
                        item.get("source_kind", ""),
                        item.get("cn", ""),
                        item.get("caps_applied", ""),
                        item.get("capped_smiles", ""),
                        item.get("cap_confidence") or "",
                        item.get("mof_count", 0),
                        "" if item.get("best_wmse") is None else f"{item['best_wmse']:.6f}",
                        "" if item.get("best_pred_value") is None else f"{item['best_pred_value']:.6f}",
                        insp.get("eligible", ""),
                        insp.get("reason", ""),
                        "" if insp.get("mw") is None else insp.get("mw"),
                        src_names,
                    ]
                )
            )


def _trim_egmof_payload(
    extracted: dict[str, Any], *, svg_preview_limit: int = MAX_EGMOF_SVG_RENDER
) -> dict[str, Any]:
    """Trim EGMOF JSON payload after full CSV export: keep top source_mofs[:1] and SVG cap metadata."""
    svg_count = 0
    for item in extracted.get("linkers", []):
        sources = item.get("source_mofs")
        if isinstance(sources, list) and len(sources) > 1:
            item["source_mofs"] = sources[:1]
        insp = item.get("inspection")
        if isinstance(insp, dict) and insp.get("svg"):
            svg_count += 1
    summary = extracted.setdefault("summary", {})
    summary["svg_preview_limit"] = svg_preview_limit
    summary["svg_preview_count"] = svg_count
    return extracted


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


_index_html_cache_lock = threading.Lock()
_index_html_cache: tuple[Path, int, int, str] | None = None


@app.get("/", response_class=HTMLResponse)
def read_index():
    global _index_html_cache
    index_path = (STATIC_DIR / "index.html").resolve()
    st = index_path.stat()
    with _index_html_cache_lock:
        if (
            _index_html_cache is not None
            and _index_html_cache[0] == index_path
            and _index_html_cache[1] == st.st_mtime_ns
            and _index_html_cache[2] == st.st_size
        ):
            return _index_html_cache[3]
    text = index_path.read_text(encoding="utf-8")
    with _index_html_cache_lock:
        _index_html_cache = (index_path, st.st_mtime_ns, st.st_size, text)
    return text


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(str(Path(__file__).resolve().parent / "zao.ico"))


@app.get("/api/health")
def health():
    return {"status": "ok", "pid": os.getpid()}


@app.get("/api/system/telemetry")
def system_telemetry():
    return {
        "gpu": get_gpu_info(),
        "ram": get_ram_info(),
        "windows": {
            "model_loaded": _win_transformer is not None and getattr(_win_transformer, "_model", None) is not None,
        },
    }


@app.get("/api/system")
def system_status(refresh_wsl: bool = False):
    gpu = get_gpu_info()
    ram = get_ram_info()
    wsl2 = check_wsl_status(force=refresh_wsl)
    return {
        "workbench_version": workbench_version,
        "platform": platform.system(),
        "gpu": gpu,
        "ram": ram,
        "hardware_profile": build_hardware_profile(gpu, ram, wsl2),
        "windows": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "zao": zao_pkg.__version__,
            "model_loaded": _win_transformer is not None and getattr(_win_transformer, "_model", None) is not None,
            "weights_cached": check_hf_weights_cached(),
        },
        "wsl2": wsl2,
        "egmof": get_egmof_environment(probe_binary=False),
        "outputs": list_recent_files(OUTPUTS_DIR),
        "models": list_saved_models(),
    }


@app.get("/api/presets")
def get_presets():
    return {
        "encode_presets": ENCODE_PRESETS,
        "train_demo_esol": TRAIN_DEMO_ESOL,
        "scaffold_preset": SCAFFOLD_PRESET,
    }


@app.post("/api/inspect")
def inspect_molecules(req: InspectRequest):
    names = req.names or []
    limited = [(smi, names[i] if i < len(names) else f"Mol_{i + 1}") for i, smi in enumerate(req.smiles[:36])]
    items = [inspect_single_molecule(smi.strip(), nm) for smi, nm in limited if smi.strip()]
    return {
        "total_received": len(req.smiles),
        "inspected": len(items),
        "items": items,
    }


DISCONNECT_POLL_INTERVAL_SEC = 0.03


async def _run_with_disconnect_cancel(
    request: Request | None,
    fn: Callable[[threading.Event], Any],
    *,
    poll_interval: float = DISCONNECT_POLL_INTERVAL_SEC,
) -> Any:
    """Run blocking ``fn(cancel_event)`` in a worker thread while watching ``request.is_disconnected()``."""
    cancel_event = threading.Event()
    if request is None:
        return await asyncio.to_thread(fn, cancel_event)

    try:
        if await request.is_disconnected():
            cancel_event.set()
    except Exception:
        pass

    async def _watch_disconnect() -> None:
        while not cancel_event.is_set():
            try:
                if await request.is_disconnected():
                    cancel_event.set()
                    return
            except Exception:
                return
            await asyncio.sleep(poll_interval)

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        return await asyncio.to_thread(fn, cancel_event)
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    finally:
        cancel_event.set()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


def _preflight_audit_sync(
    req: PreflightRequest,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    need_groups = bool(req.include_groups or req.model_name)
    result = audit_dataset(
        req.smiles,
        names=req.names,
        targets=req.y,
        mode=req.mode,
        max_rows=None if req.full_audit else req.max_rows,
        max_seconds=None if req.full_audit else 4.0,
        include_groups=need_groups,
        include_indices=req.include_indices,
        scaffolds=("generic", "murcko") if req.scaffolds is None else req.scaffolds,
        cancel_event=cancel_event,
    )
    if cancel_event is not None and cancel_event.is_set():
        return result
    if req.y is not None:
        result["target_profile"] = infer_target_profile(req.y)
    if req.model_name:
        model_stem = safe_filename(req.model_name, "")
        meta: dict[str, Any] | None = None
        if model_stem:
            meta_path = MODELS_DIR / f"{model_stem}.meta.json"
            try:
                meta_st = meta_path.stat()
            except OSError:
                meta_st = None
            if meta_st is not None:
                meta = _read_model_meta_cached(meta_path, meta_st)
        result["applicability"] = assess_predict_applicability(
            result,
            model_meta=meta,
            query_scaffolds=result.get("gen_groups"),
        )
    if not req.include_groups:
        if not req.include_indices:
            result.pop("dedup_indices", None)
            result.pop("ineligible_indices", None)
            result.pop("rdkit_invalid_indices", None)
            result.pop("removal_preview", None)
            result.pop("duplicate_preview", None)
        for key in ("dedup_parents", "gen_groups", "mur_groups"):
            result.pop(key, None)
    return result


@app.post("/api/preflight")
async def preflight_audit(req: PreflightRequest, request: Request = None):
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少提供一个 SMILES")
    return await _run_with_disconnect_cancel(
        request,
        lambda cancel_event: _preflight_audit_sync(req, cancel_event),
    )


def _parse_csv_payload(raw_bytes: bytes, filename: str) -> dict[str, Any]:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise HTTPException(status_code=400, detail="上传文件为空")

    fname = filename.lower()
    if fname.endswith(".smi"):
        rows = []
        for idx, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            smi = parts[0]
            nm = parts[1] if len(parts) > 1 else f"Mol_{idx + 1}"
            rows.append({"name": nm, "smiles": smi})
        return {
            "columns": ["name", "smiles"],
            "row_count": len(rows),
            "smiles_col": "smiles",
            "target_candidates": [],
            "target_profiles": {},
            "rows": rows,
        }

    reader = csv.DictReader(io.StringIO(text.lstrip("\r\n"), newline=""), strict=True)
    try:
        columns = [name.strip() for name in (reader.fieldnames or [])]
        if not columns or not all(columns) or len(set(columns)) != len(columns):
            raise HTTPException(status_code=400, detail="CSV 表头必须使用非空且互不重复的列名")
        reader.fieldnames = columns
        rows = []
        for row in reader:
            if None in row:
                raise HTTPException(status_code=400, detail=f"CSV 第 {reader.line_num} 行的字段数超过表头列数")
            rows.append(dict(row))
    except csv.Error as exc:
        raise HTTPException(status_code=400, detail=f"CSV 第 {reader.line_num} 行解析失败：{exc}") from exc

    smiles_col = next(
        (c for c in columns if c.lower() in ("smiles", "smi", "canonical_smiles", "mol")),
        columns[0],
    )
    target_candidates = [c for c in columns if c != smiles_col]
    target_profiles = infer_csv_target_profiles(rows, target_candidates)
    return {
        "columns": columns,
        "row_count": len(rows),
        "smiles_col": smiles_col,
        "target_candidates": target_candidates,
        "target_profiles": target_profiles,
        "rows": rows,
    }


@app.post("/api/parse-csv")
async def parse_csv(file: UploadFile = File(...)):
    raw_bytes = await _read_upload_limited(file)
    return await asyncio.to_thread(_parse_csv_payload, raw_bytes, file.filename or "")


@app.post("/api/encode")
def start_encode(req: EncodeRequest):
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")
    if req.engine not in ("windows", "wsl2"):
        raise HTTPException(status_code=400, detail="engine 必须为 windows 或 wsl2")
    if req.engine == "wsl2" and not IS_WINDOWS:
        raise HTTPException(status_code=400, detail="WSL2 引擎仅支持 Windows 系统，请使用本机引擎")

    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    prefix = safe_filename(req.save_prefix, "zao_embeddings")
    params = {
        "分子数": len(req.smiles),
        "构象数": req.num_conformers,
        "batch_size": req.batch_size,
        "n_jobs": req.n_jobs,
        "前缀": prefix,
    }
    replay = {
        "engine": req.engine,
        "smiles": req.smiles,
        "names": names,
        "num_conformers": req.num_conformers,
        "batch_size": req.batch_size,
        "chunk_size": req.chunk_size,
        "n_jobs": req.n_jobs,
        "save_prefix": prefix,
    }
    job_id, cancel_event, ticket = _register_cancellable_job(
        "encode",
        label=f"编码 {len(req.smiles)} 个分子",
        engine=req.engine,
        replay=replay,
        params=params,
        queue=True,
    )

    ts = _output_stamp(job_id)
    npy_path = OUTPUTS_DIR / f"{prefix}_{ts}.npy"
    csv_path = OUTPUTS_DIR / f"{prefix}_{ts}.csv"

    def worker():
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel_event, ticket):
                return
            started = time.time()
            try:
                if req.engine == "wsl2":
                    _set_job_progress(job_id, "running_wsl", 0, len(req.smiles), 0.0)
                    res = run_wsl_job(
                        job_id,
                        {
                            "task": "encode",
                            "smiles": req.smiles,
                            "names": names,
                            "num_conformers": req.num_conformers,
                            "batch_size": req.batch_size,
                            "chunk_size": req.chunk_size,
                            "n_jobs": req.n_jobs,
                            "output_npy": to_wsl_path(npy_path),
                            "output_csv": to_wsl_path(csv_path),
                        },
                        cancel_event=cancel_event,
                    )
                    _set_job_progress(job_id, "done", len(req.smiles), len(req.smiles), 100.0)
                else:
                    total = len(req.smiles)
                    step = max(1, min(req.chunk_size, max(req.batch_size * 4, 256)))
                    n_chunks = (total + step - 1) // step
                    append_job_log(
                        job_id,
                        f"本机引擎开始编码，共 {total} 个分子 "
                        f"（RDKit CPU 构象与本机推理，batch_size={req.batch_size}，分 {n_chunks} 批）",
                    )
                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "loading_model", 0, total, 0.0)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    tf = get_windows_transformer(req.num_conformers, req.batch_size, req.chunk_size, req.n_jobs)
                    chunks = []
                    for chunk_idx, start in enumerate(range(0, total, step), start=1):
                        _check_cancelled(cancel_event)
                        end = min(start + step, total)
                        _set_job_progress(job_id, "encoding", start, total)
                        chunk_X = tf.transform(req.smiles[start:end])
                        chunks.append(chunk_X)
                        _set_job_progress(job_id, "encoding", end, total)
                        append_job_log(job_id, f"批次 {chunk_idx}/{n_chunks} 完成：已编码 {end}/{total} 个分子")
                        _check_cancelled(cancel_event)
                    X = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
                    elapsed = time.perf_counter() - t0
                    peak_vram = (
                        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                    )

                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "saving", total, total, 98.0)
                    np.save(npy_path, X)
                    sim.write_embeddings_csv(csv_path, names, req.smiles, X)

                    valid_mask = ~np.isnan(X[:, 0])
                    valid_indices = [int(i) for i in np.flatnonzero(valid_mask)]
                    failed_indices = [int(i) for i in np.flatnonzero(~valid_mask)]
                    norms = [None if np.isnan(row[0]) else float(np.linalg.norm(row)) for row in X]
                    previews = [
                        [] if np.isnan(row[0]) else [round(float(v), 5) for v in row[:4]]
                        for row in X
                    ]
                    valid_emb = X[valid_mask]
                    pca_coords_valid, pca_ratio = compute_pca_2d(valid_emb)
                    pca_points = [
                        {
                            "index": orig_idx,
                            "name": names[orig_idx],
                            "smiles": req.smiles[orig_idx],
                            "x": pca_coords_valid[idx_in_valid][0],
                            "y": pca_coords_valid[idx_in_valid][1],
                            "norm": norms[orig_idx],
                        }
                        for idx_in_valid, orig_idx in enumerate(valid_indices)
                    ]
                    sim_limit = min(len(valid_indices), 60)
                    res = {
                        "ok": True,
                        "engine": "windows",
                        "conformer_backend": "cpu",
                        "total_count": total,
                        "valid_count": len(valid_indices),
                        "failed_indices": failed_indices,
                        "dim": int(X.shape[1]),
                        "elapsed_sec": round(elapsed, 2),
                        "peak_vram_mib": round(peak_vram, 1),
                        "output_npy_name": npy_path.name,
                        "output_csv_name": csv_path.name,
                        "rows": [
                            {
                                "index": i,
                                "name": names[i],
                                "smiles": req.smiles[i],
                                "ok": bool(valid_mask[i]),
                                "norm": None if norms[i] is None else round(norms[i], 4),
                                "preview": previews[i],
                            }
                            for i in range(total)
                        ],
                        "pca": {"points": pca_points, "explained_ratio": [round(r, 4) for r in pca_ratio]},
                        "cosine": {
                            "names": [names[i] for i in valid_indices[:sim_limit]],
                            "matrix": compute_cosine_matrix(valid_emb[:sim_limit]),
                        },
                    }
                    _set_job_progress(job_id, "done", total, total, 100.0)
                    append_job_log(
                        job_id,
                        f"编码完成：成功 {len(valid_indices)}/{total}，耗时 {elapsed:.2f}s，峰值显存 {peak_vram:.1f} MiB",
                    )

                record_history(
                    job_id,
                    "encode",
                    "done",
                    engine=req.engine,
                    params=params,
                    result=res,
                    replay={**replay, "source_csv": res.get("output_csv_name")},
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "done", result=res)
            except ProcessCancelled as exc:
                _discard_job_outputs(job_id, npy_path, csv_path)
                append_job_log(job_id, str(exc))
                _finish_cancelled_job(job_id, str(exc), started_at=started)
            except Exception as exc:
                _discard_job_outputs(job_id, npy_path, csv_path)
                append_job_log(job_id, f"任务失败：{exc}")
                record_history(
                    job_id,
                    "encode",
                    "error",
                    engine=req.engine,
                    params={"分子数": len(req.smiles), "前缀": prefix},
                    replay=replay,
                    error=str(exc),
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "error", error=str(exc))

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


_VERSION_SUFFIX_RE = re.compile(r"^(.*)_v(\d+)$")


def _model_stem_exists_on_disk(stem: str) -> bool:
    model_path = MODELS_DIR / f"{stem}.joblib"
    return (
        model_path.exists()
        or (MODELS_DIR / f"{stem}.meta.json").exists()
        or signature_path_for(model_path).exists()
    )


def _active_train_model_stems_locked() -> set[str]:
    stems: set[str] = set()
    for job_id, job in _jobs.items():
        if job.get("status") in _TERMINAL_JOB_STATUSES:
            continue
        meta = _job_meta.get(job_id) or {}
        if meta.get("kind") != "train":
            continue
        params = meta.get("params") or {}
        replay = meta.get("replay") or {}
        for candidate in (params.get("模型"), params.get("model_name"), replay.get("model_name")):
            if isinstance(candidate, str) and candidate.strip():
                stems.add(candidate.strip())
    return stems


def _next_versioned_model_stem(requested_stem: str, taken: set[str]) -> str:
    match = _VERSION_SUFFIX_RE.match(requested_stem)
    if match and match.group(1):
        base = match.group(1)
        version = max(2, int(match.group(2)) + 1)
    else:
        base = requested_stem
        version = 2
    while True:
        candidate = f"{base}_v{version}"
        if candidate not in taken and not _model_stem_exists_on_disk(candidate):
            return candidate
        version += 1


def _read_existing_model_conflict_meta(stem: str, *, active_job: bool = False) -> dict[str, Any]:
    meta_info: dict[str, Any] = {
        "name": stem,
        "active_job": active_job,
    }
    model_path = MODELS_DIR / f"{stem}.joblib"
    if model_path.exists():
        try:
            st = model_path.stat()
            meta_info["size_kb"] = round(st.st_size / 1024, 1)
            meta_info["mtime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
        except OSError:
            pass
    meta_path = MODELS_DIR / f"{stem}.meta.json"
    if meta_path.exists():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in ("task_type", "n_samples", "created_at", "source_dataset", "engine"):
                    if key in raw and raw[key] is not None:
                        meta_info[key] = raw[key]
        except Exception:
            pass
    return meta_info


def _resolve_train_model_stem_locked(requested_stem: str, on_conflict: str) -> str:
    """Resolve train model_stem against MODELS_DIR + active train jobs while holding _jobs_lock."""
    active_stems = _active_train_model_stems_locked()
    is_active = requested_stem in active_stems
    exists_on_disk = _model_stem_exists_on_disk(requested_stem)
    has_conflict = is_active or exists_on_disk

    if on_conflict == "overwrite":
        return requested_stem
    if on_conflict == "fail":
        if has_conflict:
            suggested = _next_versioned_model_stem(requested_stem, active_stems)
            existing_meta = _read_existing_model_conflict_meta(requested_stem, active_job=is_active)
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "model_name_conflict",
                    "message": f"模型「{requested_stem}」已存在，请改用「{suggested}」或选择覆盖保存",
                    "model_name": requested_stem,
                    "suggested_model_name": suggested,
                    "existing_model": existing_meta,
                },
            )
        return requested_stem
    return _next_versioned_model_stem(requested_stem, active_stems) if has_conflict else requested_stem


@app.post("/api/train")
def start_train(req: TrainRequest):
    if len(req.smiles) < req.cv or len(req.smiles) != len(req.y):
        raise HTTPException(status_code=400, detail="SMILES 与标签数量不匹配，或样本数少于交叉验证折数")
    if req.task_type not in ("regression", "classification"):
        raise HTTPException(status_code=400, detail="task_type 必须为 regression 或 classification")
    scoring_arg = req.validated_scoring()
    if req.engine == "wsl2" and not IS_WINDOWS:
        raise HTTPException(status_code=400, detail="WSL2 引擎仅支持 Windows 系统，请使用本机引擎")

    # Check scaffold diversity before starting training.
    try:
        groups = scaffold_groups(req.smiles)
        n_unique_scaffolds = len(set(groups))
        if n_unique_scaffolds < req.cv:
            raise HTTPException(
                status_code=400,
                detail=f"数据集仅包含 {n_unique_scaffolds} 种独特分子骨架，不足以做 {req.cv} 折骨架划分（请降低 cv 至 ≤ {n_unique_scaffolds}）",
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"存在无法解析的 SMILES：{exc}") from exc

    groups_list = serialize_scaffold_groups(groups)
    library_stem = (req.library or "").strip() or None
    library_paths: tuple[Path, Path] | None = None
    if library_stem:
        try:
            library_paths = sim.resolve_library(OUTPUTS_DIR, library_stem)
        except sim.LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    requested_stem = safe_filename(req.model_name, f"zao_{req.task_type}")
    source_dataset = (req.source_dataset or "").strip()[:256] or None

    params = {
        "模型": requested_stem,
        "任务": req.task_type,
        "样本数": len(req.smiles),
        "n_trials": req.n_trials,
        "cv": req.cv,
    }
    if library_stem:
        params["表征库"] = library_stem
    if source_dataset:
        params["数据集"] = source_dataset
    replay = {
        "engine": req.engine,
        "smiles": req.smiles,
        "y": req.y,
        "task_type": req.task_type,
        "model_name": requested_stem,
        "n_trials": req.n_trials,
        "cv": req.cv,
        "scoring": scoring_arg,
        "search_blocks": req.search_blocks,
        "use_zao": req.use_zao,
        "use_mordred": req.use_mordred,
        "num_conformers": req.num_conformers,
        "batch_size": req.batch_size,
        "chunk_size": req.chunk_size,
        "n_jobs": req.n_jobs,
        "library": library_stem,
        **({"source_dataset": source_dataset} if source_dataset else {}),
    }
    resolved_box: dict[str, str] = {}

    def _resolve_stem_locked() -> dict[str, Any]:
        stem = _resolve_train_model_stem_locked(requested_stem, req.on_conflict)
        resolved_box["stem"] = stem
        params["模型"] = stem
        replay["model_name"] = stem
        return {"label": f"训练 {stem}", "params": params, "replay": replay}

    job_id, cancel_event, ticket = _register_cancellable_job(
        "train",
        label=f"训练 {requested_stem}",
        engine=req.engine,
        replay=replay,
        params=params,
        queue=True,
        before_register_locked=_resolve_stem_locked,
    )
    model_stem = resolved_box["stem"]
    conflict_resolved = model_stem != requested_stem
    if conflict_resolved:
        append_job_log(job_id, f"模型名称「{requested_stem}」已存在，已自动顺延保存为「{model_stem}」")

    model_path = MODELS_DIR / f"{model_stem}.joblib"
    meta_path = MODELS_DIR / f"{model_stem}.meta.json"

    staging_dir = MODELS_DIR / ".pending" / job_id
    staged_model = staging_dir / model_path.name
    staged_meta = staging_dir / meta_path.name

    def worker():
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel_event, ticket):
                return
            started = time.time()
            try:
                if len(req.smiles) > job_history.MAX_INLINE_REPLAY_ROWS:
                    train_csv_name = f"train_input_{model_stem}_{job_id}.csv"
                    train_csv_path = OUTPUTS_DIR / train_csv_name
                    try:
                        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                        with train_csv_path.open("w", encoding="utf-8", newline="") as stream:
                            writer = csv.writer(stream)
                            writer.writerow(["smiles", "target"])
                            for smi, target_val in zip(req.smiles, req.y, strict=True):
                                writer.writerow(sanitize_csv_row((smi, target_val)))
                        replay["source_csv"] = train_csv_name
                    except (OSError, csv.Error) as exc:
                        append_job_log(job_id, f"无法保存历史训练输入：{exc}")

                if req.engine == "wsl2":
                    _set_job_progress(job_id, "running_wsl", 0, 4, 10.0)
                    wsl_payload: dict[str, Any] = {
                        "task": "train",
                        "groups": groups_list,
                        "smiles": req.smiles,
                        "y": req.y,
                        "task_type": req.task_type,
                        "n_trials": req.n_trials,
                        "cv": req.cv,
                        "scoring": scoring_arg,
                        "search_blocks": req.search_blocks,
                        "use_zao": req.use_zao,
                        "use_mordred": req.use_mordred,
                        "num_conformers": req.num_conformers,
                        "batch_size": req.batch_size,
                        "chunk_size": req.chunk_size,
                        "n_jobs": req.n_jobs,
                        "model_path": to_wsl_path(staged_model),
                    }
                    if library_stem and library_paths is not None:
                        wsl_payload["library"] = library_stem
                        wsl_payload["library_npy"] = to_wsl_path(library_paths[0])
                        wsl_payload["library_csv"] = to_wsl_path(library_paths[1])
                    res = run_wsl_job(
                        job_id,
                        wsl_payload,
                        cancel_event=cancel_event,
                    )
                    res["model_name"] = model_stem
                    _set_job_progress(job_id, "saving", 3, 4, 90.0)
                else:
                    append_job_log(
                        job_id,
                        f"本机引擎开始训练 {req.task_type} 模型，共 {len(req.smiles)} 个样本，"
                        f"n_trials={req.n_trials}, cv={req.cv}, use_zao={req.use_zao}, use_mordred={req.use_mordred}",
                    )
                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "preparing", 0, 4, 5.0)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    library_matched: int | None = None
                    if req.use_zao:
                        embedding_lookup: dict[str, Any] = {}
                        emb_dim = 2048
                        if library_stem:
                            lib_meta = get_library_index(library_stem)
                            lib_info = sim.load_raw_library_embeddings(
                                OUTPUTS_DIR,
                                library_stem,
                                req.smiles,
                                lib_smiles=lib_meta["smiles"],
                                valid_mask=lib_meta.get("valid_mask"),
                            )
                            embedding_lookup.update(lib_info["embeddings"])
                            emb_dim = int(lib_info["dim"])
                            library_matched = int(lib_info["matched"])
                            unmatched = list(lib_info["unmatched_smiles"])
                            msg = f"已从表征库 {library_stem} 复用 {lib_info['matched']}/{lib_info['total']} 个分子向量"
                            if lib_info["invalid_hits"]:
                                msg += f"（{lib_info['invalid_hits']} 条库内无效/NaN 向量将回退重新编码）"
                            append_job_log(job_id, msg)
                        else:
                            unmatched = []
                            seen_smi: set[str] = set()
                            for smi in req.smiles:
                                key = smi.strip() if isinstance(smi, str) else smi
                                if key not in seen_smi:
                                    seen_smi.add(key)
                                    unmatched.append(smi)

                        if unmatched:
                            n_to_encode = len(unmatched)
                            step = max(1, min(req.chunk_size, max(req.batch_size, 16), 64))
                            n_chunks = (n_to_encode + step - 1) // step
                            _check_cancelled(cancel_event)
                            _set_job_progress(job_id, "loading_model", 0, n_to_encode, 8.0)
                            tf = get_windows_transformer(req.num_conformers, req.batch_size, req.chunk_size, req.n_jobs)
                            append_job_log(
                                job_id,
                                f"阶段 1/4：分块提取 ZAO 4D 表征，共 {n_to_encode} 个待编码分子（分 {n_chunks} 批，可随时取消）",
                            )
                            for chunk_idx, start in enumerate(range(0, n_to_encode, step), start=1):
                                _check_cancelled(cancel_event)
                                end = min(start + step, n_to_encode)
                                batch = unmatched[start:end]
                                _set_job_progress(
                                    job_id,
                                    "encoding",
                                    start,
                                    n_to_encode,
                                    10.0 + 35.0 * start / n_to_encode,
                                )
                                chunk_X = tf.transform(batch)
                                if hasattr(chunk_X, "shape") and len(chunk_X.shape) == 2:
                                    emb_dim = int(chunk_X.shape[1])
                                for smi, row in zip(batch, chunk_X, strict=True):
                                    embedding_lookup[smi] = row
                                    if isinstance(smi, str):
                                        stripped = smi.strip()
                                        if stripped != smi:
                                            embedding_lookup[stripped] = row
                                _set_job_progress(
                                    job_id,
                                    "encoding",
                                    end,
                                    n_to_encode,
                                    10.0 + 35.0 * end / n_to_encode,
                                )
                                append_job_log(
                                    job_id,
                                    f"编码批次 {chunk_idx}/{n_chunks} 完成：已编码 {end}/{n_to_encode} 个分子",
                                )
                                _check_cancelled(cancel_event)
                        else:
                            _set_job_progress(job_id, "encoding", len(req.smiles), len(req.smiles), 45.0)
                            append_job_log(job_id, "全部训练分子均命中已保存表征库，跳过 3D 构象编码")

                        zao_arg: Any = PrecomputedZAOTransformer(embeddings=embedding_lookup, dim=emb_dim)
                    else:
                        zao_arg = False

                    features = default_features(zao=zao_arg, mordred=req.use_mordred, n_jobs=req.n_jobs)
                    cls = ZAOClassifier if req.task_type == "classification" else ZAORegressor
                    cache_dir = staging_dir / "feature_cache"
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    est = cls(
                        features=features,
                        n_trials=req.n_trials,
                        cv=req.cv,
                        scoring=scoring_arg,
                        search_blocks=req.search_blocks,
                        n_jobs=req.n_jobs,
                        cache_dir=str(cache_dir),
                    )
                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "fitting", 1, 4, 50.0)
                    append_job_log(job_id, "阶段 2/4：执行骨架交叉验证与 Optuna 调参…")
                    y_arr = [float(v) for v in req.y] if req.task_type == "regression" else list(req.y)
                    fit_with_optional_groups(est, req.smiles, y_arr, groups_list)
                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "evaluating", 2, 4, 80.0)
                    append_job_log(job_id, "阶段 3/4：评估训练集拟合指标（复用已计算表征）…")
                    pred = predict_with_cached_features(est, req.smiles)
                    est.cache_dir = None
                    elapsed = time.perf_counter() - t0
                    peak_vram = (
                        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                    )

                    _check_cancelled(cancel_event)
                    if req.use_zao:
                        replace_transformer_instances(
                            est,
                            lambda obj: isinstance(obj, PrecomputedZAOTransformer),
                            lambda _obj: ZAOTransformer(
                                device=_pick_local_device(),
                                conformer_backend="cpu",
                                num_conformers=req.num_conformers,
                                batch_size=req.batch_size,
                                chunk_size=req.chunk_size,
                                n_jobs=req.n_jobs,
                            ),
                        )
                    _set_job_progress(job_id, "saving", 3, 4, 90.0)
                    append_job_log(job_id, "阶段 4/4：保存模型与评估摘要…")
                    save_signed_model(est, staged_model)
                    cv_scores = {
                        name: round(float(learner.best_score_), 4)
                        for name, learner in zip(
                            [n for n, _ in est.model_.estimators], est.model_.estimators_, strict=True
                        )
                    }
                    valid_pairs = [
                        (y_arr[i], pred[i])
                        for i in range(len(req.smiles))
                        if pred[i] is not None and not (isinstance(pred[i], float) and math.isnan(pred[i]))
                    ]
                    metrics = {}
                    parity = []
                    classification_summary = None
                    if req.task_type == "regression" and valid_pairs:
                        yt = np.array([a for a, _ in valid_pairs], dtype=float)
                        yp = np.array([b for _, b in valid_pairs], dtype=float)
                        metrics = {
                            "r2": round(float(r2_score(yt, yp)), 4),
                            "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
                            "mae": round(float(mean_absolute_error(yt, yp)), 4),
                        }
                        parity = [
                            {"smiles": req.smiles[i], "actual": float(y_arr[i]), "predicted": float(pred[i])}
                            for i in range(len(req.smiles))
                            if pred[i] is not None and not (isinstance(pred[i], float) and math.isnan(pred[i]))
                        ]
                    elif req.task_type == "classification" and valid_pairs:
                        yt = [a for a, _ in valid_pairs]
                        yp = [b for _, b in valid_pairs]
                        metrics = {
                            "accuracy": round(float(accuracy_score(yt, yp)), 4),
                            "f1_weighted": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
                        }
                        classification_summary = compute_classification_summary(yt, yp)

                    res = {
                        "ok": True,
                        "engine": "windows",
                        "task_type": req.task_type,
                        "model_name": model_stem,
                        "n_samples": len(req.smiles),
                        "cv_scores": cv_scores,
                        "blocks": est.blocks_,
                        "metrics": metrics,
                        "parity": parity,
                        "elapsed_sec": round(elapsed, 2),
                        "peak_vram_mib": round(peak_vram, 1),
                        **({"classification_summary": classification_summary} if classification_summary is not None else {}),
                        **({"library": library_stem, "library_matched": library_matched} if library_stem else {}),
                    }
                    append_job_log(job_id, f"训练完成：耗时 {elapsed:.2f}s，CV={cv_scores}，已保存至 {model_path.name}")

                _check_cancelled(cancel_event)
                domain_meta = _compute_training_domain_meta(req.smiles, groups_list, scoring=req.scoring)
                meta = {
                    "engine": res["engine"],
                    "task_type": res["task_type"],
                    "n_samples": res["n_samples"],
                    "cv_scores": res["cv_scores"],
                    "blocks": res["blocks"],
                    "metrics": res["metrics"],
                    "job_id": job_id,
                    "library_stem": library_stem,
                    "source_dataset": source_dataset,
                    **domain_meta,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                staged_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                _check_cancelled(cancel_event)
                staged_model.replace(model_path)
                signature_path_for(staged_model).replace(signature_path_for(model_path))
                staged_meta.replace(meta_path)
                _evict_verified_model_cache(model_path)
                _set_job_progress(job_id, "done", 4, 4, 100.0)
                record_history(
                    job_id,
                    "train",
                    "done",
                    engine=req.engine,
                    params=params,
                    result={**res, "model_filename": model_path.name},
                    replay=replay,
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "done", result=res)
            except ProcessCancelled as exc:
                append_job_log(job_id, str(exc))
                _finish_cancelled_job(job_id, str(exc), started_at=started)
            except Exception as exc:
                append_job_log(job_id, f"训练失败：{exc}")
                record_history(
                    job_id,
                    "train",
                    "error",
                    engine=req.engine,
                    params={"模型": model_stem, "任务": req.task_type, "样本数": len(req.smiles)},
                    replay=replay,
                    error=str(exc),
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "error", error=str(exc))

            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)

    _start_job_worker(job_id, worker)
    return {
        "job_id": job_id,
        "model_name": model_stem,
        "requested_model_name": requested_stem,
        "conflict_resolved": conflict_resolved,
    }


@app.post("/api/holdout/validate")
def audit_holdout(req: HoldoutValidationRequest):
    """Audit user-provided tables locally, without reading models or writing data."""
    try:
        return validate_holdout(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
def start_predict(req: PredictRequest):
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")
    model_stem = safe_filename(req.model_name, "")
    model_path = MODELS_DIR / f"{model_stem}.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"未找到模型：{model_stem}")

    meta_path = model_path.with_suffix(".meta.json")
    engine = "windows"
    task_type: str | None = None
    domain_meta: dict[str, Any] | None = None
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            engine = meta.get("engine", "windows")
            raw_task = meta.get("task_type")
            if raw_task in ("regression", "classification"):
                task_type = raw_task
            if isinstance(meta, dict):
                dm = {
                    k: meta[k]
                    for k in ("training_scaffolds", "mw_min", "mw_max")
                    if k in meta and meta[k] is not None
                }
                if dm:
                    domain_meta = dm
        except Exception:
            engine = "windows"

    if req.targets is not None and len(req.targets) != len(req.smiles):
        raise HTTPException(status_code=400, detail="targets 长度必须与 smiles 一致")
    library_stem = (req.library or "").strip() or None
    library_paths: tuple[Path, Path] | None = None
    if library_stem:
        try:
            library_paths = sim.resolve_library(OUTPUTS_DIR, library_stem)
        except sim.LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    target_col = (req.target_col or "").strip() or ("target" if req.targets is not None else None)
    params: dict[str, Any] = {"模型": model_stem, "分子数": len(req.smiles)}
    if target_col:
        params["验证标签"] = target_col
    if library_stem:
        params["表征库"] = library_stem
    replay: dict[str, Any] = {
        "model_name": model_stem,
        "smiles": req.smiles,
        "names": names,
        "library": library_stem,
    }
    if req.targets is not None:
        replay["targets"] = req.targets
        replay["target_col"] = target_col
    job_id, cancel_event, ticket = _register_cancellable_job(
        "predict",
        label=f"预测 {len(req.smiles)} 个分子",
        engine=engine,
        replay=replay,
        params=params,
        queue=True,
    )

    ts = _output_stamp(job_id)
    out_csv = OUTPUTS_DIR / f"pred_{model_stem}_{ts}.csv"

    def worker():
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel_event, ticket):
                return
            started = time.time()
            try:
                if engine == "wsl2":
                    _set_job_progress(job_id, "running_wsl", 0, len(req.smiles), 0.0)
                    wsl_payload: dict[str, Any] = {
                        "task": "predict",
                        "smiles": req.smiles,
                        "names": names,
                        "model_path": to_wsl_path(model_path),
                        "output_csv": to_wsl_path(out_csv),
                    }
                    if req.targets is not None:
                        wsl_payload["targets"] = req.targets
                        wsl_payload["target_col"] = target_col
                        wsl_payload["task_type"] = task_type
                    if domain_meta is not None:
                        wsl_payload["model_meta"] = domain_meta
                    if library_stem and library_paths is not None:
                        wsl_payload["library"] = library_stem
                        wsl_payload["library_npy"] = to_wsl_path(library_paths[0])
                        wsl_payload["library_csv"] = to_wsl_path(library_paths[1])
                    res = run_wsl_job(
                        job_id,
                        wsl_payload,
                        cancel_event=cancel_event,
                    )
                    _set_job_progress(job_id, "done", len(req.smiles), len(req.smiles), 100.0)
                else:
                    total = len(req.smiles)
                    step = LOCAL_PREDICT_CHUNK_SIZE
                    n_chunks = (total + step - 1) // step
                    append_job_log(
                        job_id,
                        f"本机引擎开始预测，模型={model_stem}，分子数={total}（分 {n_chunks} 批）",
                    )
                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "loading_model", 0, total, 0.0)
                    t0 = time.perf_counter()
                    # Installing a lookup mutates the estimator. Never share it with other jobs.
                    est = load_verified_model(model_path) if library_stem else _get_cached_verified_model(model_path)
                    library_matched: int | None = None
                    if library_stem:
                        lib_meta = get_library_index(library_stem)
                        lib_info = sim.load_raw_library_embeddings(
                            OUTPUTS_DIR,
                            library_stem,
                            req.smiles,
                            lib_smiles=lib_meta["smiles"],
                            valid_mask=lib_meta.get("valid_mask"),
                        )
                        library_matched = int(lib_info["matched"])
                        msg = f"已从表征库 {library_stem} 复用 {lib_info['matched']}/{lib_info['total']} 个分子向量"
                        if lib_info["invalid_hits"]:
                            msg += f"（{lib_info['invalid_hits']} 条库内无效/NaN 向量将回退重新编码）"
                        append_job_log(job_id, msg)
                        if lib_info["embeddings"]:
                            replace_transformer_instances(
                                est,
                                lambda obj: isinstance(obj, ZAOTransformer)
                                and not isinstance(obj, PrecomputedZAOTransformer),
                                lambda orig: PrecomputedZAOTransformer(
                                    embeddings=lib_info["embeddings"],
                                    dim=int(lib_info["dim"]),
                                    fallback=orig,
                                ),
                            )
                    pred: list[Any] = []
                    for chunk_idx, start in enumerate(range(0, total, step), start=1):
                        _check_cancelled(cancel_event)
                        end = min(start + step, total)
                        _set_job_progress(job_id, "predicting", start, total)
                        chunk_pred = est.predict(req.smiles[start:end])
                        pred.extend(list(chunk_pred))
                        _set_job_progress(job_id, "predicting", end, total)
                        append_job_log(job_id, f"批次 {chunk_idx}/{n_chunks} 完成：已预测 {end}/{total} 个分子")
                        _check_cancelled(cancel_event)
                    elapsed = time.perf_counter() - t0

                    _check_cancelled(cancel_event)
                    _set_job_progress(job_id, "saving", total, total, 98.0)
                    out = build_predict_outputs(
                        names,
                        req.smiles,
                        pred,
                        out_csv,
                        targets=req.targets,
                        target_col=target_col,
                        task_type=task_type,
                        model_meta=domain_meta,
                    )

                    res = {
                        "ok": True,
                        "engine": "windows",
                        "elapsed_sec": round(elapsed, 2),
                        "output_csv_name": out_csv.name,
                        "rows": out["rows"],
                        **({"library": library_stem, "library_matched": library_matched} if library_stem else {}),
                    }
                    if req.targets is not None:
                        res["target_col"] = out["target_col"]
                        res["task_type"] = out["task_type"]
                        res["n_evaluated"] = out["n_evaluated"]
                        res["metrics"] = out["metrics"]
                        if "classification_summary" in out:
                            res["classification_summary"] = out["classification_summary"]
                    _set_job_progress(job_id, "done", total, total, 100.0)
                    append_job_log(job_id, f"预测完成：耗时 {elapsed:.2f}s，已导出 {out_csv.name}")

                record_history(
                    job_id,
                    "predict",
                    "done",
                    engine=engine,
                    params=params,
                    result={**res, "count": len(req.smiles), "model_name": model_stem},
                    replay={**replay, "source_csv": res.get("output_csv_name")},
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "done", result=res)
            except ProcessCancelled as exc:
                _discard_job_outputs(job_id, out_csv)
                append_job_log(job_id, str(exc))
                _finish_cancelled_job(job_id, str(exc), started_at=started)
            except Exception as exc:
                _discard_job_outputs(job_id, out_csv)
                append_job_log(job_id, f"预测失败：{exc}")
                record_history(
                    job_id,
                    "predict",
                    "error",
                    engine=engine,
                    params=params,
                    replay=replay,
                    error=str(exc),
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "error", error=str(exc))

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


def _extract_chunk_probabilities(est: Any, chunk_smiles: list[str]) -> list[float | None] | None:
    """Best-effort extraction of positive-class (binary) or max-class probabilities."""
    predict_proba = getattr(est, "predict_proba", None)
    if not callable(predict_proba):
        return None
    try:
        proba = predict_proba(chunk_smiles)
    except Exception:
        return None
    if proba is None:
        return None
    out: list[float | None] = []
    try:
        for row in proba:
            vals = [float(v) for v in row]
            if not vals:
                out.append(None)
            elif len(vals) == 2:
                val = vals[1]
                out.append(val if math.isfinite(val) else None)
            else:
                val = max(vals)
                out.append(val if math.isfinite(val) else None)
    except Exception:
        return None
    return out


@app.post("/api/predict/batch")
def start_multi_predict(req: MultiPredictRequest):
    """Run multiple saved QSAR models in one cancellable screening job with shared embeddings."""
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")

    deduped_stems: list[str] = []
    seen_stems: set[str] = set()
    for raw_name in req.model_names:
        stem = safe_filename(raw_name, "")
        if stem and stem not in seen_stems:
            seen_stems.add(stem)
            deduped_stems.append(stem)

    if not deduped_stems:
        raise HTTPException(status_code=400, detail="请至少选择一个有效模型")
    if len(deduped_stems) > MAX_SCREENING_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"单次批量筛选最多支持 {MAX_SCREENING_MODELS} 个模型（当前选择 {len(deduped_stems)} 个）",
        )

    existing_count = sum(1 for stem in deduped_stems if (MODELS_DIR / f"{stem}.joblib").exists())
    if existing_count == 0:
        raise HTTPException(status_code=404, detail=f"未找到任何所选模型：{', '.join(deduped_stems)}")

    library_stem = (req.library or "").strip() or None
    library_paths: tuple[Path, Path] | None = None
    if library_stem:
        try:
            library_paths = sim.resolve_library(OUTPUTS_DIR, library_stem)
        except sim.LibraryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    params: dict[str, Any] = {
        "模型": ", ".join(deduped_stems),
        "模型数": len(deduped_stems),
        "分子数": len(req.smiles),
    }
    if library_stem:
        params["表征库"] = library_stem
    replay: dict[str, Any] = {
        "mode": "multi",
        "model_names": deduped_stems,
        "smiles": req.smiles,
        "names": names,
        "library": library_stem,
    }
    job_id, cancel_event, ticket = _register_cancellable_job(
        "predict",
        label=f"多模型筛选 ({len(deduped_stems)} 模型 × {len(req.smiles)} 分子)",
        engine="windows",
        replay=replay,
        params=params,
        queue=True,
    )

    ts = _output_stamp(job_id)
    out_csv = OUTPUTS_DIR / f"screen_{len(deduped_stems)}models_{ts}.csv"

    def worker():
        temp_wsl_csvs: list[Path] = []
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel_event, ticket):
                return
            started = time.time()
            try:
                t_all = time.perf_counter()
                total_mols = len(req.smiles)
                n_models = len(deduped_stems)
                step = LOCAL_PREDICT_CHUNK_SIZE
                total_units = max(1, n_models * total_mols)

                append_job_log(
                    job_id,
                    f"开始多模型批量筛选：{n_models} 个模型 × {total_mols} 个分子（{', '.join(deduped_stems)}）",
                )
                _check_cancelled(cancel_event)
                _set_job_progress(job_id, "preparing", 0, total_units, 0.0)

                shared_embeddings: dict[str, Any] = {}
                shared_dim = 2048
                library_matched: int | None = None
                if library_stem:
                    lib_meta = get_library_index(library_stem)
                    lib_info = sim.load_raw_library_embeddings(
                        OUTPUTS_DIR,
                        library_stem,
                        req.smiles,
                        lib_smiles=lib_meta["smiles"],
                        valid_mask=lib_meta.get("valid_mask"),
                    )
                    library_matched = int(lib_info["matched"])
                    shared_dim = int(lib_info.get("dim") or 2048)
                    if lib_info.get("embeddings"):
                        shared_embeddings.update(lib_info["embeddings"])
                    msg = f"已从表征库 {library_stem} 一次性加载 {lib_info['matched']}/{lib_info['total']} 个共享分子向量，将跨模型复用"
                    if lib_info["invalid_hits"]:
                        msg += f"（{lib_info['invalid_hits']} 条库内无效/NaN 向量将回退重新编码）"
                    append_job_log(job_id, msg)

                completed_results: list[dict[str, Any]] = []
                failed_models: list[dict[str, str]] = []
                engines_used: set[str] = set()

                for model_idx, m_stem in enumerate(deduped_stems):
                    _check_cancelled(cancel_event)
                    base_units = model_idx * total_mols
                    pct_start = round((base_units / total_units) * 95.0, 1)
                    _set_job_progress(
                        job_id,
                        f"model {model_idx + 1}/{n_models}: {m_stem}",
                        base_units,
                        total_units,
                        pct_start,
                    )

                    model_path = MODELS_DIR / f"{m_stem}.joblib"
                    if not model_path.exists():
                        err_msg = f"未找到模型文件：{m_stem}.joblib"
                        append_job_log(job_id, f"[{model_idx + 1}/{n_models}] 跳过 {m_stem}：{err_msg}")
                        failed_models.append({"name": m_stem, "error": err_msg})
                        continue

                    meta_path = model_path.with_suffix(".meta.json")
                    m_engine = "windows"
                    m_task_type: str | None = None
                    domain_meta: dict[str, Any] | None = None
                    if meta_path.exists():
                        try:
                            meta = json.loads(meta_path.read_text(encoding="utf-8"))
                            m_engine = meta.get("engine", "windows")
                            raw_task = meta.get("task_type")
                            if raw_task in ("regression", "classification"):
                                m_task_type = raw_task
                            if isinstance(meta, dict):
                                dm = {
                                    k: meta[k]
                                    for k in ("training_scaffolds", "mw_min", "mw_max")
                                    if k in meta and meta[k] is not None
                                }
                                if dm:
                                    domain_meta = dm
                        except Exception:
                            m_engine = "windows"

                    t_model = time.perf_counter()
                    try:
                        if m_engine == "wsl2":
                            engines_used.add("wsl2")
                            tmp_csv = OUTPUTS_DIR / f".screen_tmp_{job_id}_{m_stem}.csv"
                            temp_wsl_csvs.append(tmp_csv)
                            append_job_log(job_id, f"[{model_idx + 1}/{n_models}] 使用 WSL2 引擎运行模型 {m_stem}")
                            wsl_payload: dict[str, Any] = {
                                "task": "predict",
                                "smiles": req.smiles,
                                "names": names,
                                "model_path": to_wsl_path(model_path),
                                "output_csv": to_wsl_path(tmp_csv),
                            }
                            if domain_meta is not None:
                                wsl_payload["model_meta"] = domain_meta
                            if library_stem and library_paths is not None:
                                wsl_payload["library"] = library_stem
                                wsl_payload["library_npy"] = to_wsl_path(library_paths[0])
                                wsl_payload["library_csv"] = to_wsl_path(library_paths[1])
                            wsl_res = run_wsl_job(job_id, wsl_payload, cancel_event=cancel_event)
                            wsl_rows = wsl_res.get("rows") or []
                            preds = [r.get("prediction") for r in wsl_rows]
                            app_rows = (
                                [
                                    {
                                        "applicability": r.get("applicability", "unknown"),
                                        "novel_scaffold": bool(r.get("novel_scaffold", False)),
                                    }
                                    for r in wsl_rows
                                ]
                                if wsl_rows and any("applicability" in r for r in wsl_rows)
                                else None
                            )
                            m_elapsed = time.perf_counter() - t_model
                            completed_results.append(
                                {
                                    "name": m_stem,
                                    "preds": preds,
                                    "probabilities": None,
                                    "task_type": m_task_type or "regression",
                                    "engine": "wsl2",
                                    "model_meta": domain_meta,
                                    "applicability": app_rows,
                                    "elapsed_sec": m_elapsed,
                                }
                            )
                            append_job_log(job_id, f"[{model_idx + 1}/{n_models}] {m_stem} 完成（{m_elapsed:.2f}s）")
                        else:
                            engines_used.add("windows")
                            append_job_log(job_id, f"[{model_idx + 1}/{n_models}] 本机引擎加载模型 {m_stem}")
                            # Keep an isolated estimator instance per model (mutation guard).
                            est = load_verified_model(model_path)
                            replace_transformer_instances(
                                est,
                                lambda obj: isinstance(obj, ZAOTransformer)
                                and not isinstance(obj, PrecomputedZAOTransformer),
                                lambda orig: PrecomputedZAOTransformer(
                                    embeddings=shared_embeddings,
                                    dim=shared_dim,
                                    fallback=orig,
                                    cache_fallback=True,
                                ),
                            )
                            preds: list[Any] = []
                            probs: list[float | None] = []
                            can_proba = m_task_type == "classification" or callable(getattr(est, "predict_proba", None))
                            has_any_proba = False
                            for start in range(0, total_mols, step):
                                _check_cancelled(cancel_event)
                                end = min(start + step, total_mols)
                                chunk = req.smiles[start:end]
                                chunk_pred = est.predict(chunk)
                                preds.extend(list(chunk_pred))
                                if can_proba:
                                    chunk_probs = _extract_chunk_probabilities(est, chunk)
                                    if chunk_probs is not None:
                                        probs.extend(chunk_probs)
                                        has_any_proba = True
                                    else:
                                        can_proba = False
                                done_units = base_units + end
                                pct = round((done_units / total_units) * 95.0, 1)
                                _set_job_progress(
                                    job_id,
                                    f"model {model_idx + 1}/{n_models}: {m_stem}",
                                    done_units,
                                    total_units,
                                    pct,
                                )
                                _check_cancelled(cancel_event)
                            m_elapsed = time.perf_counter() - t_model
                            completed_results.append(
                                {
                                    "name": m_stem,
                                    "preds": preds,
                                    "probabilities": probs if has_any_proba and len(probs) == total_mols else None,
                                    "task_type": m_task_type or ("classification" if has_any_proba else "regression"),
                                    "engine": "windows",
                                    "model_meta": domain_meta,
                                    "elapsed_sec": m_elapsed,
                                }
                            )
                            append_job_log(job_id, f"[{model_idx + 1}/{n_models}] {m_stem} 完成（{m_elapsed:.2f}s）")
                    except ProcessCancelled:
                        raise
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        append_job_log(job_id, f"[{model_idx + 1}/{n_models}] {m_stem} 失败并已隔离：{err_msg}")
                        failed_models.append({"name": m_stem, "error": err_msg})

                _check_cancelled(cancel_event)
                if not completed_results:
                    summary_err = "; ".join(f"{f['name']}: {f['error']}" for f in failed_models) or "所有模型均执行失败"
                    raise RuntimeError(f"批量筛选失败，没有任何模型成功完成：{summary_err}")

                _set_job_progress(job_id, "saving", total_units, total_units, 98.0)
                merged = build_multi_predict_outputs(names, req.smiles, completed_results, out_csv)
                total_elapsed = time.perf_counter() - t_all
                engine_label = "mixed" if len(engines_used) > 1 else (next(iter(engines_used)) if engines_used else "windows")

                all_model_summaries = list(merged["models"]) + [
                    {
                        "name": f["name"],
                        "status": "error",
                        "error": f["error"],
                    }
                    for f in failed_models
                ]
                res: dict[str, Any] = {
                    "ok": True,
                    "mode": "multi",
                    "engine": engine_label,
                    "elapsed_sec": round(total_elapsed, 2),
                    "output_csv_name": out_csv.name,
                    "models": all_model_summaries,
                    "completed_models": [m["name"] for m in merged["models"]],
                    "failed_models": failed_models,
                    "rows": merged["rows"],
                    "headers": merged["headers"],
                    **({"library": library_stem, "library_matched": library_matched} if library_stem else {}),
                }
                _set_job_progress(job_id, "done", total_units, total_units, 100.0)
                append_job_log(
                    job_id,
                    f"批量筛选完成：{len(completed_results)}/{n_models} 个模型成功，耗时 {total_elapsed:.2f}s，已导出 {out_csv.name}",
                )
                record_history(
                    job_id,
                    "predict",
                    "done",
                    engine=engine_label,
                    params=params,
                    result={
                        **res,
                        "count": len(req.smiles),
                        "model_name": ", ".join(res["completed_models"]),
                    },
                    replay={**replay, "source_csv": out_csv.name},
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "done", result=res)
            except ProcessCancelled as exc:
                _discard_job_outputs(job_id, out_csv, *temp_wsl_csvs)
                append_job_log(job_id, str(exc))
                _finish_cancelled_job(job_id, str(exc), started_at=started)
            except Exception as exc:
                _discard_job_outputs(job_id, out_csv, *temp_wsl_csvs)
                append_job_log(job_id, f"批量筛选失败：{exc}")
                record_history(
                    job_id,
                    "predict",
                    "error",
                    engine="windows",
                    params=params,
                    replay=replay,
                    error=str(exc),
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "error", error=str(exc))
            finally:
                for tmp in temp_wsl_csvs:
                    with contextlib.suppress(OSError):
                        if tmp.exists():
                            tmp.unlink()

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    payload = _job_public_payload(job_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return payload


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    record_args: dict[str, Any] | None = None
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        status = job["status"]
        if status in _TERMINAL_JOB_STATUSES:
            return {"ok": True, "status": status}
        event = _cancel_events.get(job_id)
        if event is None:
            raise HTTPException(status_code=409, detail="该类型任务不支持取消")
        event.set()
        if status == "queued":
            ticket = _job_tickets.pop(job_id, None)
            if ticket is not None:
                _job_lock.drop(ticket)
            job["logs"].append(f"[{time.strftime('%H:%M:%S')}] 任务在排队时被取消")
            job["status"] = "cancelled"
            job["error"] = "任务在排队时被取消"
            job["progress"] = {"phase": "cancelled", "current": 0, "total": 0, "percent": 0.0}
            _jobs.move_to_end(job_id)
            _cancel_events.pop(job_id, None)
            meta = _job_meta.get(job_id)
            if meta is not None and not meta["history_recorded"]:
                meta["history_recorded"] = True
                record_args = {
                    "kind": meta["kind"],
                    "engine": meta["engine"],
                    "params": meta["params"],
                    "replay": meta.get("replay"),
                }
            _prune_finished_jobs_locked()
            final_status = "cancelled"
        else:
            if status != "cancelling":
                job["status"] = "cancelling"
                job["logs"].append(f"[{time.strftime('%H:%M:%S')}] 已请求取消，等待当前步骤安全停止…")
            final_status = job["status"]
    if record_args is not None:
        record_history(
            job_id,
            record_args["kind"],
            "cancelled",
            engine=record_args["engine"],
            params=record_args["params"],
            replay=record_args["replay"],
            error="任务在排队时被取消",
            started_at=None,
        )
    return {"ok": True, "status": final_status}


@app.post("/api/scaffold")
def split_scaffolds(req: ScaffoldRequest):
    started = time.time()
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")
    if req.scaffold_type not in VALID_SCAFFOLD_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的骨架类型：{req.scaffold_type}（仅支持 generic 或 murcko）",
        )
    if req.split_mode not in ("kfold", "shuffle", "train_test"):
        raise HTTPException(status_code=400, detail="split_mode 必须为 kfold 或 shuffle")
    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    has_targets = req.targets is not None
    if has_targets and len(req.targets) != len(req.smiles):
        raise HTTPException(
            status_code=400,
            detail=f"targets 长度 ({len(req.targets)}) 与 smiles 长度 ({len(req.smiles)}) 不一致",
        )
    target_col_name = (req.target_col or "").strip() or "target"

    try:
        groups = scaffold_groups(req.smiles, scaffold=req.scaffold_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"SMILES 解析失败：{exc}") from exc

    scaffolds, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    sorted_scaffolds = [(str(scaffolds[i]), int(counts[i])) for i in order]

    n_unique = len(sorted_scaffolds)
    assignments = [""] * len(req.smiles)
    split_seed = 42 if req.seed is None else req.seed
    stratified = False
    strategy = "group_kfold" if req.split_mode == "kfold" else "group_shuffle"
    stratification_status = "unstratified"
    stratification_note: str | None = None

    if req.split_mode == "kfold":
        if n_unique < req.n_splits:
            raise HTTPException(
                status_code=400,
                detail=f"独特骨架数 ({n_unique}) 少于折数 ({req.n_splits})，请减少折数",
            )
        if req.stratify_targets:
            if not has_targets:
                stratification_status = "fallback_no_targets"
                stratification_note = "Target column was not provided; fell back to unstratified GroupKFold."
            elif StratifiedGroupKFold is None:
                stratification_status = "fallback_unavailable"
                stratification_note = "StratifiedGroupKFold is unavailable; fell back to unstratified GroupKFold."
            else:
                profile = infer_target_profile(req.targets, column=target_col_name)
                y_strat: list[str] | None = None
                cand_strategy = "stratified_group_kfold"
                if profile["inferred_task"] == "classification":
                    cleaned = [_clean_target_value(v) for v in req.targets]
                    unique_classes = {c for c in cleaned if c is not None}
                    if not unique_classes:
                        stratification_status = "fallback_unlabeled"
                        stratification_note = "No labeled target values found; fell back to unstratified GroupKFold."
                    elif len(unique_classes) < 2:
                        stratification_status = "fallback_insufficient_classes"
                        stratification_note = "Fewer than two unique target classes; fell back to unstratified GroupKFold."
                    else:
                        y_strat = [c if c is not None else "__unlabeled__" for c in cleaned]
                        cand_strategy = "stratified_group_kfold"
                else:
                    labeled_count = int(profile.get("non_empty_count") or 0)
                    if labeled_count == 0:
                        stratification_status = "fallback_unlabeled"
                        stratification_note = "No finite numeric target values found; fell back to unstratified GroupKFold."
                    else:
                        labeled_groups = {
                            str(g)
                            for g, raw_t in zip(groups, req.targets, strict=True)
                            if _clean_target_value(raw_t) is not None
                        }
                        n_bins = min(5, max(2, len(labeled_groups) // max(2, req.n_splits)))
                        bin_labels, unique_bins = build_regression_quantile_bins(req.targets, n_bins=n_bins)
                        if unique_bins < 2:
                            stratification_status = "fallback_insufficient_bins"
                            stratification_note = (
                                "Fewer than two unique numeric target bins; fell back to unstratified GroupKFold."
                            )
                        else:
                            y_strat = [b if b is not None else "__unlabeled__" for b in bin_labels]
                            cand_strategy = "quantile_stratified_group_kfold"

                if y_strat is not None:
                    try:
                        splitter = StratifiedGroupKFold(
                            n_splits=req.n_splits, shuffle=True, random_state=split_seed
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            fold_splits = [test_idx for _, test_idx in splitter.split(req.smiles, y_strat, groups=groups)]
                        if len(fold_splits) == req.n_splits and all(len(t_idx) > 0 for t_idx in fold_splits):
                            for fold_idx, test_idx in enumerate(fold_splits):
                                for idx in test_idx:
                                    assignments[idx] = f"Fold {fold_idx + 1}"
                            stratified = True
                            strategy = cand_strategy
                            stratification_status = "applied"
                        else:
                            stratification_status = "fallback_degenerate_folds"
                            stratification_note = (
                                "StratifiedGroupKFold produced an empty fold; fell back to unstratified GroupKFold."
                            )
                    except ValueError:
                        stratification_status = "fallback_degenerate_folds"
                        stratification_note = (
                            "Target distribution could not be stratified across the requested folds; "
                            "fell back to unstratified GroupKFold."
                        )

        if not stratified:
            splitter = GroupKFold(n_splits=req.n_splits)
            for fold_idx, (_, test_idx) in enumerate(splitter.split(req.smiles, groups=groups)):
                for idx in test_idx:
                    assignments[idx] = f"Fold {fold_idx + 1}"
    else:
        if n_unique < 2:
            raise HTTPException(status_code=400, detail="独特骨架数少于 2，无法划分训练/测试集")
        if req.stratify_targets:
            if not has_targets:
                stratification_status = "fallback_no_targets"
                stratification_note = "Target column was not provided; fell back to unstratified GroupShuffleSplit."
            else:
                strat_res = stratified_scaffold_train_test_split(
                    groups,
                    req.targets,
                    test_size=req.test_size,
                    seed=split_seed,
                    column=target_col_name,
                )
                if strat_res["applied"] and strat_res["assignments"] is not None:
                    assignments = strat_res["assignments"]
                    stratified = True
                    strategy = strat_res["strategy"]
                    stratification_status = "applied"
                else:
                    stratification_status = strat_res["status"]
                    stratification_note = strat_res["note"]

        if not stratified:
            splitter = GroupShuffleSplit(n_splits=1, test_size=req.test_size, random_state=split_seed)
            try:
                train_idx, test_idx = next(splitter.split(req.smiles, groups=groups))
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"测试集比例 {req.test_size:g} 无法划分 {n_unique} 个独特骨架，请降低测试集比例",
                ) from exc
            for idx in train_idx:
                assignments[idx] = "Train"
            for idx in test_idx:
                assignments[idx] = "Test"

    top_scaffolds = []
    for scaf, cnt in sorted_scaffolds[:16]:
        if scaf == "":
            svg = None
            label = "无环分子 (Acyclic)"
        else:
            m = Chem.MolFromSmiles(scaf)
            svg = mol_to_svg(m, width=170, height=110, label=scaf) if m is not None else None
            label = scaf
        top_scaffolds.append({"scaffold": scaf, "label": label, "count": cnt, "svg": svg})

    job_id = uuid.uuid4().hex[:10]
    ts = _output_stamp(job_id)
    safe_scaffold = safe_filename(req.scaffold_type, "generic")
    out_csv = OUTPUTS_DIR / f"scaffold_{safe_scaffold}_{ts}.csv"
    if not out_csv.resolve().is_relative_to(OUTPUTS_DIR.resolve()):
        raise HTTPException(status_code=400, detail="非法输出路径")
    fields = ["name", "smiles", "scaffold", "split"]
    if has_targets:
        fields.append(f"{target_col_name}_target" if target_col_name.casefold() in fields else target_col_name)
    csv_header = sanitize_csv_row(fields)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        for i, (nm, smi, scaf, split_val) in enumerate(zip(names, req.smiles, groups, assignments, strict=True)):
            row = [nm, smi, str(scaf), split_val]
            if has_targets:
                row.append(req.targets[i])
            writer.writerow(sanitize_csv_row(row))

    max_cluster_pct = round(100.0 * sorted_scaffolds[0][1] / len(req.smiles), 1)
    rows = []
    for i in range(len(req.smiles)):
        row_obj = {
            "index": i,
            "name": names[i],
            "smiles": req.smiles[i],
            "scaffold": str(groups[i]) if groups[i] else "(Acyclic)",
            "split": assignments[i],
        }
        if has_targets:
            row_obj["target"] = req.targets[i]
        rows.append(row_obj)

    res = {
        "total_molecules": len(req.smiles),
        "unique_scaffolds": n_unique,
        "max_cluster_count": sorted_scaffolds[0][1],
        "max_cluster_pct": max_cluster_pct,
        "output_csv_name": out_csv.name,
        "top_scaffolds": top_scaffolds,
        "rows": rows,
    }
    warnings_cleared = True
    if has_targets:
        res["target_col"] = target_col_name
        diagnostics = compute_scaffold_split_diagnostics(assignments, req.targets, column=target_col_name)
        res["target_profile"] = diagnostics["target_profile"]
        res["split_stats"] = diagnostics["split_stats"]
        res["warnings"] = diagnostics["warnings"]
        warnings_cleared = len(diagnostics["warnings"]) == 0
        if stratified and not warnings_cleared:
            stratification_status = "applied_with_residual_warnings"
            stratification_note = (
                "Selected the lowest-penalty feasible scaffold partition; "
                "full balance is impossible without breaking scaffold isolation."
            )
    res["split_mode"] = req.split_mode
    res["stratified"] = stratified
    res["strategy"] = strategy
    res["warnings_cleared"] = warnings_cleared
    res["stratification_status"] = stratification_status
    res["stratification_note"] = stratification_note
    record_history(
        job_id,
        "scaffold",
        "done",
        engine="local",
        params={
            "分子数": len(req.smiles),
            "骨架类型": req.scaffold_type,
            "划分方式": req.split_mode,
            "参数": req.n_splits if req.split_mode == "kfold" else req.test_size,
            **({"随机种子": split_seed} if req.split_mode != "kfold" or req.stratify_targets else {}),
            **({"目标分层": True} if req.stratify_targets else {}),
        },
        result=res,
        replay={
            "smiles": req.smiles,
            "names": names,
            "scaffold_type": req.scaffold_type,
            **({"targets": req.targets, "target_col": target_col_name, "csv_target_col": csv_header[-1]} if has_targets else {}),
            "split_mode": req.split_mode,
            "n_splits": req.n_splits,
            "test_size": req.test_size,
            "stratify_targets": req.stratify_targets,
            **({"seed": split_seed} if req.split_mode != "kfold" or req.stratify_targets else {}),
            "source_csv": out_csv.name,
        },
        started_at=started,
        **_extract_provenance(req),
    )
    return res


# ---------------------------------------------------------------------------
# Embedding libraries: similarity search & chemical-space clustering
# ---------------------------------------------------------------------------


BEST_MATCH_MAX_LIBRARIES = 30
BEST_MATCH_BUDGET_SEC = 1.5


def _match_library_entry(
    stem: str,
    entry: dict[str, Any],
    query_smiles: list[str],
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Match ``query_smiles`` against a cached library index entry, lazily caching its SMILES lookup."""
    if cancel_event is not None and cancel_event.is_set():
        total = len(query_smiles)
        return {
            "matched": 0,
            "total": total,
            "unmatched": total,
            "invalid_hits": 0,
            "matched_indices": {},
            "unmatched_smiles": [],
        }
    lookup = entry.get("smiles_lookup")
    if lookup is None:
        with _acquire_library_inflight_lock(("smiles_lookup", stem)):
            if cancel_event is not None and cancel_event.is_set():
                total = len(query_smiles)
                return {
                    "matched": 0,
                    "total": total,
                    "unmatched": total,
                    "invalid_hits": 0,
                    "matched_indices": {},
                    "unmatched_smiles": [],
                }
            lookup = entry.get("smiles_lookup")
            if lookup is None:
                valid_mask = entry.get("valid_mask")
                if valid_mask is None:
                    ok_set = set(entry["valid_idx"])
                    valid_mask = [i in ok_set for i in range(len(entry["smiles"]))]
                lookup = sim.build_library_smiles_lookup(entry["smiles"], valid_mask)
                with _library_index_cache_lock:
                    entry["smiles_lookup"] = lookup
    return sim.match_library_smiles(
        entry["smiles"],
        entry.get("valid_mask"),
        query_smiles,
        lookup=lookup,
        cancel_event=cancel_event,
    )


@app.get("/api/libraries")
def list_libraries():
    """Encoded libraries (``<stem>.npy`` + ``<stem>.csv`` pairs) available in outputs/."""
    items = sim.discover_libraries(OUTPUTS_DIR)
    return {
        "libraries": items,
        "usable_count": sum(1 for it in items if it["usable"]),
        "outputs_dir": str(OUTPUTS_DIR),
    }


def _best_match_library_sync(
    req: LibraryMatchRequest,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    total = len(req.smiles)
    if cancel_event is not None and cancel_event.is_set():
        return {
            "best": None,
            "library": None,
            "matched": 0,
            "total": total,
            "unmatched": total,
            "invalid_hits": 0,
            "coverage": 0.0,
            "dim": None,
            "scanned": 0,
            "truncated": True,
        }

    discovered = sim.discover_libraries(
        OUTPUTS_DIR,
        limit=max(60, BEST_MATCH_MAX_LIBRARIES * 2),
        include_orphans=False,
    )
    usable = [lib for lib in discovered if lib.get("usable")]
    truncated = len(usable) > BEST_MATCH_MAX_LIBRARIES
    candidates = usable[:BEST_MATCH_MAX_LIBRARIES]

    deadline = time.monotonic() + BEST_MATCH_BUDGET_SEC
    best: dict[str, Any] | None = None
    scanned = 0

    for lib in candidates:
        if cancel_event is not None and cancel_event.is_set():
            truncated = True
            break
        if scanned > 0 and time.monotonic() >= deadline:
            truncated = True
            break
        stem = str(lib["stem"])
        try:
            entry = get_library_index(stem)
        except (sim.LibraryError, OSError, ValueError):
            continue
        if cancel_event is not None and cancel_event.is_set():
            truncated = True
            break
        info = _match_library_entry(stem, entry, req.smiles, cancel_event=cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            truncated = True
            break
        scanned += 1
        matched = int(info["matched"])
        if matched <= 0:
            continue
        if best is None or matched > best["matched"]:
            coverage = matched / total if total > 0 else 0.0
            best = {
                "library": stem,
                "matched": matched,
                "total": total,
                "unmatched": int(info["unmatched"]),
                "invalid_hits": int(info["invalid_hits"]),
                "coverage": round(coverage, 6),
                "dim": entry.get("dim") or lib.get("dim") or 2048,
                "n_molecules": lib.get("n_molecules"),
                "mtime": lib.get("mtime"),
            }
            if matched >= total:
                break

    if best is None:
        return {
            "best": None,
            "library": None,
            "matched": 0,
            "total": total,
            "unmatched": total,
            "invalid_hits": 0,
            "coverage": 0.0,
            "dim": None,
            "scanned": scanned,
            "truncated": truncated,
        }

    return {
        "best": best,
        "library": best["library"],
        "matched": best["matched"],
        "total": best["total"],
        "unmatched": best["unmatched"],
        "invalid_hits": best["invalid_hits"],
        "coverage": best["coverage"],
        "dim": best["dim"],
        "scanned": scanned,
        "truncated": truncated,
    }


@app.post("/api/libraries/best-match")
async def best_match_library(req: LibraryMatchRequest, request: Request = None):
    """Scan usable saved libraries using cached SMILES indexes to find the highest-coverage match."""
    total = len(req.smiles)
    if total == 0:
        return {
            "best": None,
            "library": None,
            "matched": 0,
            "total": 0,
            "unmatched": 0,
            "invalid_hits": 0,
            "coverage": 0.0,
            "dim": None,
            "scanned": 0,
            "truncated": False,
        }
    return await _run_with_disconnect_cancel(
        request,
        lambda cancel_event: _best_match_library_sync(req, cancel_event),
    )


def _best_match_models_sync(
    req: ModelMatchRequest,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Rank all saved QSAR models against query SMILES using cached ``.meta.json`` only."""
    saved = list_saved_models()
    if not saved or not req.smiles:
        return {
            "best": None,
            "models": [],
            "recommended_models": [],
            "has_better_recommendation": False,
            "current_model": req.current_model,
            "total_models": len(saved),
            "ranked_count": 0,
            "unranked_count": len(saved),
            "evaluated_rows": 0,
            "truncated": False,
        }

    if cancel_event is not None and cancel_event.is_set():
        return {
            "best": None,
            "models": [],
            "recommended_models": [],
            "has_better_recommendation": False,
            "current_model": req.current_model,
            "total_models": len(saved),
            "ranked_count": 0,
            "unranked_count": len(saved),
            "evaluated_rows": 0,
            "truncated": True,
        }

    preflight = audit_dataset(
        req.smiles,
        mode="zao",
        max_rows=req.max_rows,
        max_seconds=min(3.0, BEST_MATCH_BUDGET_SEC * 2.0),
        include_groups=True,
        include_indices=False,
        scaffolds=("generic",),
        cancel_event=cancel_event,
    )
    if cancel_event is not None and cancel_event.is_set():
        return {
            "best": None,
            "models": [],
            "recommended_models": [],
            "has_better_recommendation": False,
            "current_model": req.current_model,
            "total_models": len(saved),
            "ranked_count": 0,
            "unranked_count": len(saved),
            "evaluated_rows": int(preflight.get("evaluated_rows") or 0),
            "truncated": True,
        }

    eval_smiles = req.smiles[: int(preflight.get("evaluated_rows") or len(req.smiles))]
    cleaned = [(s or "").strip() if isinstance(s, str) else "" for s in eval_smiles]
    unique_smiles = list(dict.fromkeys(s for s in cleaned if s))
    mw_by_smiles, _ = _compute_applicability_features(
        unique_smiles,
        need_mw=True,
        need_scaffold=False,
    )
    query_mws = [mw_by_smiles.get(s) if s else None for s in cleaned] if mw_by_smiles else None

    models_with_meta: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for item in saved:
        stem = str(item.get("name") or "")
        meta: dict[str, Any] | None = None
        if stem:
            meta_path = MODELS_DIR / f"{stem}.meta.json"
            try:
                meta_st = meta_path.stat()
            except OSError:
                meta_st = None
            if meta_st is not None:
                meta = _read_model_meta_cached(meta_path, meta_st)
        models_with_meta.append((item, meta))

    ranked = rank_models_for_query(
        preflight,
        models_with_meta,
        query_scaffolds=preflight.get("gen_groups"),
        query_mws=query_mws,
        current_model=req.current_model,
    )
    ranked["truncated"] = bool(preflight.get("sampled"))
    return ranked


@app.post("/api/models/best-match")
async def best_match_models(req: ModelMatchRequest, request: Request = None):
    """Score and rank all saved QSAR models against query SMILES using cached ``.meta.json`` only."""
    if not req.smiles:
        return {
            "best": None,
            "models": [],
            "recommended_models": [],
            "has_better_recommendation": False,
            "current_model": req.current_model,
            "total_models": 0,
            "ranked_count": 0,
            "unranked_count": 0,
            "evaluated_rows": 0,
            "truncated": False,
        }
    return await _run_with_disconnect_cancel(
        request,
        lambda cancel_event: _best_match_models_sync(req, cancel_event),
    )


def _match_library_sync(
    stem: str,
    req: LibraryMatchRequest,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        total = len(req.smiles)
        return {
            "library": stem,
            "matched": 0,
            "total": total,
            "unmatched": total,
            "invalid_hits": 0,
            "dim": 2048,
        }
    try:
        entry = get_library_index(stem)
    except sim.LibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if cancel_event is not None and cancel_event.is_set():
        total = len(req.smiles)
        return {
            "library": stem,
            "matched": 0,
            "total": total,
            "unmatched": total,
            "invalid_hits": 0,
            "dim": entry.get("dim") or 2048,
        }
    info = _match_library_entry(stem, entry, req.smiles, cancel_event=cancel_event)
    return {
        "library": stem,
        "matched": info["matched"],
        "total": info["total"],
        "unmatched": info["unmatched"],
        "invalid_hits": info["invalid_hits"],
        "dim": entry.get("dim") or 2048,
    }


@app.post("/api/libraries/{stem}/match")
async def match_library(stem: str, req: LibraryMatchRequest, request: Request = None):
    """Count how many input SMILES match valid rows in a saved embedding library."""
    return await _run_with_disconnect_cancel(
        request,
        lambda cancel_event: _match_library_sync(stem, req, cancel_event),
    )


@app.get("/api/libraries/{stem}/molecules")
def library_molecules(
    stem: str,
    q: str = "",
    offset: int = 0,
    limit: int = 200,
    include_smiles: bool = False,
):
    """Paged, filterable rows in a library, flagging rows whose encoding failed."""
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset 不能为负数")
    if limit <= 0:
        raise HTTPException(status_code=400, detail="limit 必须大于 0")
    limit = min(limit, 1000)

    try:
        entry = get_library_index(stem)
    except sim.LibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    names = entry["names"]
    smiles = entry["smiles"]
    total = len(names)
    valid_mask = entry.get("valid_mask")
    ok_set = None if valid_mask is not None else set(entry["valid_idx"])
    q_norm = q.strip().lower()

    molecules: list[dict[str, Any]] = []
    if not q_norm:
        filtered_total = total
        end = min(offset + limit, total)
        for i in range(offset, end):
            item: dict[str, Any] = {
                "index": i,
                "name": names[i] or f"Mol_{i + 1}",
                "ok": bool(valid_mask[i]) if valid_mask is not None else (i in ok_set),
            }
            if include_smiles:
                item["smiles"] = smiles[i]
            molecules.append(item)
    else:
        filtered_total = 0
        window_end = offset + limit
        for i, raw_name in enumerate(names):
            display_name = raw_name or f"Mol_{i + 1}"
            if q_norm in display_name.lower() or q_norm in f"#{i + 1}":
                if offset <= filtered_total < window_end:
                    item = {
                        "index": i,
                        "name": display_name,
                        "ok": bool(valid_mask[i]) if valid_mask is not None else (i in ok_set),
                    }
                    if include_smiles:
                        item["smiles"] = smiles[i]
                    molecules.append(item)
                filtered_total += 1

    return {
        "library": stem,
        "molecules": molecules,
        "total": total,
        "filtered_total": filtered_total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(molecules) < filtered_total,
    }



@app.post("/api/studio/lookup")
def lookup_compound(req: CompoundLookup, request: Request):
    if not is_host_control_allowed(request.headers.get("host", ""),
                                   client_host=request.client.host if request.client else None):
        raise HTTPException(403, "Only a local workbench can request an external lookup.")
    if request.headers.getlist("x-zao-lookup") != [req.source]:
        raise HTTPException(403, "Confirm the selected compound database.")
    try:
        return {"molecules": catalog.lookup(req.source, req.query)}
    except catalog.LookupError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@app.get("/api/studio/neighbors")
def studio_neighbors(library: str, index: int, limit: int = 50):
    """Use the existing library's normalised vectors, never an implicit new encoding."""
    if index < 0 or not 1 <= limit <= 199:
        raise HTTPException(400, "Expected a library row and 1–199 neighbors.")
    try:
        entry = get_library(library)
        anchor = entry["valid_idx"].index(index)
        scores = sim.cosine_scores(entry["unit"][anchor], entry["unit"])
        picked = [anchor, *sim.top_k_indices(scores, limit, {anchor})]
    except sim.LibraryError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, "This row has no valid ZAO embedding.") from exc
    rows = []
    for row in picked:
        i = entry["valid_idx"][row]
        rows.append({"index": i, "name": entry["names"][i], "smiles": entry["smiles"][i],
                     "cosine": float(scores[row])})
    return {"library": library, "valid_count": len(entry["valid_idx"]), "molecules": rows}


@app.post("/api/search")
def start_search(req: SearchRequest):
    batch_pairs: list[tuple[str, str]] = []
    if req.query_smiles_list is not None:
        if len(req.query_smiles_list) > MAX_BATCH_SEARCH_QUERIES:
            raise HTTPException(
                status_code=400,
                detail=f"单次批量检索最多支持 {MAX_BATCH_SEARCH_QUERIES} 个查询分子",
            )
        raw_names = req.query_names if req.query_names and len(req.query_names) == len(req.query_smiles_list) else None
        for idx, raw_smi in enumerate(req.query_smiles_list):
            smi = raw_smi.strip() if isinstance(raw_smi, str) else ""
            if not smi:
                continue
            nm = (raw_names[idx].strip() if raw_names and raw_names[idx] else "") or f"Query_{len(batch_pairs) + 1}"
            batch_pairs.append((smi, nm))
        if not batch_pairs:
            raise HTTPException(status_code=400, detail="请至少提供一个有效的查询 SMILES")

    is_batch = len(batch_pairs) > 0
    if not is_batch and req.query_smiles is None and req.query_index is None:
        raise HTTPException(status_code=400, detail="请提供查询 SMILES 或库内分子序号")
    try:
        meta = get_library_index(req.library)
    except sim.LibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    needs_model = is_batch or bool(req.query_smiles and req.query_smiles.strip())
    prechecked_query: dict[str, Any] | None = None
    if needs_model and not is_batch:
        smi = req.query_smiles.strip()
        prechecked_query = inspect_single_molecule(smi, "查询分子")
        if not prechecked_query["eligible"]:
            raise HTTPException(status_code=400, detail=f"查询分子无法编码：{prechecked_query['reason']}")
    elif not is_batch:
        if req.query_index is None or not (0 <= req.query_index < len(meta["names"])):
            raise HTTPException(status_code=400, detail="库内分子序号超出范围")

    params = {
        "库": req.library,
        "Top-K": req.top_k,
        "查询": f"批量 {len(batch_pairs)} 个分子" if is_batch else ("新分子" if needs_model else f"库内 #{req.query_index}"),
    }
    # Only a brand-new query molecule needs the shared model, so an in-library
    # lookup stays instant even while a long encode job holds the queue.
    if is_batch:
        replay = {
            "library": req.library,
            "query_mode": "batch",
            "query_smiles_list": [s for s, _ in batch_pairs],
            "query_names": [n for _, n in batch_pairs],
            "top_k": req.top_k,
            "min_score": req.min_score,
            "exclude_self": req.exclude_self,
            "num_conformers": req.num_conformers,
            "batch_size": req.batch_size,
            "n_jobs": req.n_jobs,
        }
    else:
        replay = {
            "library": req.library,
            "query_mode": "new" if needs_model else "library",
            "query_smiles": req.query_smiles.strip() if needs_model else None,
            "query_index": req.query_index if not needs_model else None,
            "top_k": req.top_k,
            "min_score": req.min_score,
            "exclude_self": req.exclude_self,
            "num_conformers": req.num_conformers,
            "batch_size": req.batch_size,
            "n_jobs": req.n_jobs,
        }
    job_label = (
        f"批量检索 {len(batch_pairs)} 个分子"
        if is_batch
        else ("检索（需编码查询分子）" if needs_model else f"检索 {req.library}")
    )
    job_id, cancel_event, ticket = _register_cancellable_job(
        "search",
        label=job_label,
        engine="local",
        replay=replay,
        params=params,
        queue=needs_model,
    )

    def run_batch(entry: dict[str, Any]) -> dict[str, Any]:
        unit = entry["unit"]
        total_q = len(batch_pairs)
        _check_cancelled(cancel_event)
        _set_job_progress(job_id, "encoding_query", 0, total_q, 15.0)

        inspected: list[dict[str, Any]] = []
        eligible_count = 0
        unique_smiles: list[str] = []
        unique_pos_by_smiles: dict[str, int] = {}
        unique_pos_by_qidx: dict[int, int] = {}
        for q_idx, (q_smi, q_name) in enumerate(batch_pairs):
            check = inspect_single_molecule(q_smi, q_name, render_svg=req.render_svg)
            inspected.append(check)
            if check["eligible"]:
                eligible_count += 1
                u_pos = unique_pos_by_smiles.get(q_smi)
                if u_pos is None:
                    u_pos = len(unique_smiles)
                    unique_pos_by_smiles[q_smi] = u_pos
                    unique_smiles.append(q_smi)
                unique_pos_by_qidx[q_idx] = u_pos

        if not unique_smiles:
            raise RuntimeError("批量查询中没有可编码的有效分子")

        _check_cancelled(cancel_event)
        if len(unique_smiles) < eligible_count:
            append_job_log(
                job_id,
                f"单批编码 {len(unique_smiles)}/{total_q} 个唯一查询分子（去重前 {eligible_count} 个有效，{req.num_conformers} 构象）…",
            )
        else:
            append_job_log(
                job_id,
                f"单批编码 {len(unique_smiles)}/{total_q} 个查询分子（{req.num_conformers} 构象）…",
            )
        tf = get_windows_transformer(req.num_conformers, req.batch_size, 200, req.n_jobs)
        vecs = tf.transform(unique_smiles)

        _check_cancelled(cancel_event)
        valid_unique_positions: list[int] = []
        valid_unique_vecs: list[Any] = []
        for u_pos in range(len(unique_smiles)):
            vec = vecs[u_pos]
            if not np.isnan(vec).any():
                valid_unique_positions.append(u_pos)
                valid_unique_vecs.append(vec)

        if not valid_unique_positions:
            raise RuntimeError("所有查询分子编码均失败（返回 NaN）")

        n_lib_rows = int(unit.shape[0])
        _set_job_progress(job_id, "scoring", 0, n_lib_rows, 65.0)

        def _on_scoring_chunk(done_rows: int, total_rows: int) -> None:
            _check_cancelled(cancel_event)
            frac = (done_rows / total_rows) if total_rows > 0 else 1.0
            _set_job_progress(job_id, "scoring", done_rows, total_rows, 65.0 + 30.0 * frac)

        query_mat = np.asarray(valid_unique_vecs, dtype=np.float32)
        top_indices, top_scores = sim.batch_top_k_cosine(
            query_mat,
            unit,
            req.top_k,
            on_chunk=_on_scoring_chunk,
        )
        valid_row_by_upos = {u_pos: row_i for row_i, u_pos in enumerate(valid_unique_positions)}

        queries_out: list[dict[str, Any]] = []
        csv_rows: list[list[Any]] = []
        total_hits = 0
        overall_top: float | None = None
        valid_encoded = 0

        for q_idx, (q_smi, q_name) in enumerate(batch_pairs):
            _check_cancelled(cancel_event)
            check = inspected[q_idx]
            label = q_name or check.get("canonical_smiles") or q_smi
            if q_idx not in unique_pos_by_qidx:
                queries_out.append(
                    {
                        "query_index": q_idx,
                        "query_name": q_name,
                        "query_smiles": q_smi,
                        "query_label": label,
                        "query_svg": check.get("svg"),
                        "ok": False,
                        "error": check.get("reason") or "查询分子无法编码",
                        "returned": 0,
                        "top_score": None,
                        "hits": [],
                    }
                )
                continue

            u_pos = unique_pos_by_qidx[q_idx]
            res_row = valid_row_by_upos.get(u_pos)
            if res_row is None:
                queries_out.append(
                    {
                        "query_index": q_idx,
                        "query_name": q_name,
                        "query_smiles": q_smi,
                        "query_label": label,
                        "query_svg": check.get("svg"),
                        "ok": False,
                        "error": "查询分子编码失败（返回 NaN）",
                        "returned": 0,
                        "top_score": None,
                        "hits": [],
                    }
                )
                continue

            valid_encoded += 1
            rows = top_indices[res_row]
            scores = top_scores[res_row]
            q_hits = []
            for row_idx, raw_score in zip(rows, scores, strict=True):
                score = float(raw_score)
                if score < req.min_score:
                    break
                hit = library_hit(entry, int(row_idx), score, len(q_hits) + 1, False)
                q_hits.append(hit)
                csv_rows.append(
                    [
                        q_idx + 1,
                        q_name,
                        q_smi,
                        hit["rank"],
                        hit["name"],
                        hit["smiles"],
                        hit["score"],
                        hit["index"],
                    ]
                )
            total_hits += len(q_hits)
            q_top = q_hits[0]["score"] if q_hits else None
            if q_top is not None and (overall_top is None or q_top > overall_top):
                overall_top = q_top
            queries_out.append(
                {
                    "query_index": q_idx,
                    "query_name": q_name,
                    "query_smiles": q_smi,
                    "query_label": label,
                    "query_svg": check.get("svg"),
                    "ok": True,
                    "error": None,
                    "returned": len(q_hits),
                    "top_score": q_top,
                    "hits": q_hits,
                }
            )

        if valid_encoded == 0:
            raise RuntimeError("所有查询分子编码均失败（返回 NaN）")

        _check_cancelled(cancel_event)
        svg_cap = MAX_BATCH_SEARCH_SVG_RENDER
        svg_by_index: dict[str, str] = {}
        if req.render_svg and svg_cap > 0:
            attempted_indices: set[str] = set()
            max_hits = max((len(q["hits"]) for q in queries_out), default=0)
            for rank_idx in range(max_hits):
                _check_cancelled(cancel_event)
                if len(svg_by_index) >= svg_cap:
                    break
                for q in queries_out:
                    q_hits = q["hits"]
                    if rank_idx >= len(q_hits):
                        continue
                    hit = q_hits[rank_idx]
                    idx_key = str(hit["index"])
                    if idx_key in attempted_indices:
                        continue
                    attempted_indices.add(idx_key)
                    svg = _render_library_hit_svg(hit["smiles"], hit["name"])
                    if svg is not None:
                        svg_by_index[idx_key] = svg
                        if len(svg_by_index) >= svg_cap:
                            break

        _check_cancelled(cancel_event)
        csv_name = None
        if req.save_csv and csv_rows:
            out_csv = OUTPUTS_DIR / f"search_batch_{safe_filename(req.library)}_{_output_stamp(job_id)}.csv"
            sim.write_rows_csv(
                out_csv,
                ["query_index", "query_name", "query_smiles", "rank", "name", "smiles", "cosine_similarity", "library_index"],
                csv_rows,
            )
            csv_name = out_csv.name

        _set_job_progress(job_id, "done", total_q, total_q, 100.0)
        append_job_log(
            job_id,
            f"批量检索完成：{total_q} 个查询共 {total_hits} 条命中（库中 {len(entry['valid_idx'])} 个可用分子）",
        )
        return {
            "ok": True,
            "batch": True,
            "library": req.library,
            "library_size": len(entry["valid_idx"]),
            "query_is_new": True,
            "query_count": total_q,
            "returned": total_hits,
            "top_score": overall_top,
            "queries": queries_out,
            "svg_by_index": svg_by_index,
            "svg_rendered_count": len(svg_by_index),
            "svg_cap": svg_cap,
            "output_csv_name": csv_name,
        }

    def run() -> dict[str, Any]:
        _check_cancelled(cancel_event)
        entry = get_library(req.library)
        _check_cancelled(cancel_event)
        if is_batch:
            return run_batch(entry)
        unit = entry["unit"]
        exclude: set[int] = set()
        if needs_model:
            _check_cancelled(cancel_event)
            _set_job_progress(job_id, "encoding_query", 0, 2, 20.0)
            smi = req.query_smiles.strip()
            check = prechecked_query or inspect_single_molecule(smi, "查询分子")
            if not check["eligible"]:
                raise RuntimeError(f"查询分子无法编码：{check['reason']}")
            append_job_log(job_id, f"编码查询分子（{req.num_conformers} 构象）…")
            tf = get_windows_transformer(req.num_conformers, req.batch_size, 200, req.n_jobs)
            vec = tf.transform([smi])[0]
            if np.isnan(vec).any():
                raise RuntimeError("查询分子编码失败（返回 NaN）")
            query_label = check["canonical_smiles"] or smi
            query_svg = check["svg"]
        else:
            q_idx = int(req.query_index)
            if not (0 <= q_idx < len(entry["names"])):
                raise RuntimeError("库内分子序号超出范围")
            row = entry["valid_idx"].index(q_idx) if q_idx in entry["valid_idx"] else None
            if row is None:
                raise RuntimeError("该分子在编码时失败，没有可用向量")
            vec = unit[row]
            query_label = entry["names"][q_idx] or f"Mol_{q_idx + 1}"
            query_smi = entry["smiles"][q_idx]
            mol = Chem.MolFromSmiles(query_smi) if query_smi else None
            query_svg = mol_to_svg(mol, 170, 110, label=query_label) if mol is not None else None
            if req.exclude_self:
                exclude.add(row)

        _check_cancelled(cancel_event)
        _set_job_progress(job_id, "scoring", 1, 2, 70.0)
        scores = sim.cosine_scores(vec, unit)
        rows = sim.top_k_indices(scores, req.top_k, exclude)
        hits = []
        for row_idx in rows:
            score = float(scores[row_idx])
            if score < req.min_score:
                break  # rows are sorted by score, so nothing after this qualifies
            hits.append(library_hit(entry, row_idx, score, len(hits) + 1, req.render_svg))

        _check_cancelled(cancel_event)
        csv_name = None
        if req.save_csv and hits:
            out_csv = OUTPUTS_DIR / f"search_{safe_filename(req.library)}_{_output_stamp(job_id)}.csv"
            sim.write_rows_csv(
                out_csv,
                ["rank", "name", "smiles", "cosine_similarity", "library_index"],
                [[h["rank"], h["name"], h["smiles"], h["score"], h["index"]] for h in hits],
            )
            csv_name = out_csv.name

        _set_job_progress(job_id, "done", 2, 2, 100.0)
        append_job_log(job_id, f"检索完成：{len(hits)} 条命中（库中 {len(entry['valid_idx'])} 个可用分子）")
        return {
            "ok": True,
            "library": req.library,
            "library_size": len(entry["valid_idx"]),
            "query_label": query_label,
            "query_svg": query_svg,
            "query_is_new": needs_model,
            "returned": len(hits),
            "top_score": hits[0]["score"] if hits else None,
            "hits": hits,
            "output_csv_name": csv_name,
        }

    def worker():
        started = time.time()
        try:
            if ticket is not None:
                with _job_lock(ticket):
                    if not _begin_running_job(job_id, cancel_event, ticket):
                        return
                    started = time.time()
                    res = run()
            else:
                if not _begin_running_job(job_id, cancel_event, None):
                    return
                started = time.time()
                res = run()
            record_history(job_id, "search", "done", params=params, result=res, replay=replay, started_at=started, **_extract_provenance(req))
            _finish_job(job_id, "done", result=res)
        except ProcessCancelled as exc:
            append_job_log(job_id, str(exc))
            _finish_cancelled_job(job_id, str(exc), started_at=started)
        except Exception as exc:
            append_job_log(job_id, f"检索失败：{exc}")
            record_history(job_id, "search", "error", params=params, replay=replay, error=str(exc), started_at=started, **_extract_provenance(req))
            _finish_job(job_id, "error", error=str(exc))

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


@app.post("/api/cluster")
def start_cluster(req: ClusterRequest):
    try:
        meta = get_library_index(req.library)
    except sim.LibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if len(meta["valid_idx"]) < req.k:
        raise HTTPException(
            status_code=400,
            detail=f"库内只有 {len(meta['valid_idx'])} 个可用分子，少于簇数 k={req.k}",
        )
    if req.max_molecules < req.k:
        raise HTTPException(
            status_code=400,
            detail=f"抽样上限 {req.max_molecules} 少于簇数 k={req.k}，请提高抽样上限或减少簇数",
        )

    params = {"库": req.library, "k": req.k, "挑选": req.pick_count, "seed": req.seed}
    replay = {
        "library": req.library,
        "k": req.k,
        "pick_count": req.pick_count,
        "seed": req.seed,
        "max_molecules": req.max_molecules,
        "n_init": req.n_init,
    }
    job_id, cancel_event, _ = _register_cancellable_job(
        "cluster",
        label=f"聚类 {req.library} (k={req.k})",
        engine="local",
        replay=replay,
        params=params,
        queue=False,
    )

    def worker():
        # Clustering is CPU-only numpy on vectors that already exist, so it does
        # not take the model queue and stays usable while an encode job runs.
        if not _begin_running_job(job_id, cancel_event, None):
            return
        started = time.time()
        try:
            _check_cancelled(cancel_event)
            _set_job_progress(job_id, "clustering", 0, 4, 15.0)
            entry = get_library(req.library)
            _check_cancelled(cancel_event)
            if len(entry["valid_idx"]) < req.k:
                raise sim.LibraryError(
                    f"库内只有 {len(entry['valid_idx'])} 个可用分子，少于簇数 k={req.k}"
                )
            unit = entry["unit"]
            n_total = unit.shape[0]
            rng = np.random.default_rng(req.seed)
            if n_total > req.max_molecules:
                sample_rows = np.sort(rng.choice(n_total, size=req.max_molecules, replace=False))
                append_job_log(job_id, f"库内 {n_total} 个分子超过上限，随机抽样 {req.max_molecules} 个参与聚类")
            else:
                sample_rows = np.arange(n_total)
            mat = unit[sample_rows]

            append_job_log(job_id, f"k-means++ 聚类：k={req.k}，重启 {req.n_init} 次…")
            labels, centers, inertia = sim.kmeans(mat, req.k, seed=req.seed, n_init=req.n_init)
            _check_cancelled(cancel_event)
            _set_job_progress(job_id, "evaluating", 1, 4, 50.0)
            silhouette = sim.silhouette_cosine(mat, labels)
            reps = sim.cluster_representatives(mat, labels, centers)

            coords, ratio = sim.pca_2d(mat)
            clusters = []
            for cid in range(centers.shape[0]):
                members = np.flatnonzero(labels == cid)
                if members.size == 0:
                    continue
                rep_local = reps.get(cid)
                rep = (
                    library_hit(entry, int(sample_rows[rep_local]), float(mat[rep_local] @ centers[cid]), cid + 1, req.render_svg)
                    if rep_local is not None
                    else None
                )
                clusters.append(
                    {
                        "id": cid,
                        "size": int(members.size),
                        "share": round(float(members.size) / mat.shape[0], 4),
                        "mean_similarity": sim.round_or_none(float(np.mean(mat[members] @ centers[cid]))),
                        "representative": rep,
                    }
                )
            clusters.sort(key=lambda c: -c["size"])

            _check_cancelled(cancel_event)
            _set_job_progress(job_id, "picking", 2, 4, 75.0)
            append_job_log(job_id, f"MaxMin 多样性挑选 {req.pick_count} 个代表分子…")
            picked_local = sim.maxmin_pick(mat, req.pick_count)
            spread = sim.pick_spread(mat, picked_local)
            picked = [
                {
                    **library_hit(entry, int(sample_rows[row]), 1.0, rank, req.render_svg and rank <= 24),
                    "cluster": int(labels[row]),
                }
                for rank, row in enumerate(picked_local, start=1)
            ]

            picked_set = {int(r) for r in picked_local}
            rep_set = {int(r) for r in reps.values() if r is not None}

            point_limit = 3000
            step = max(1, mat.shape[0] // point_limit)
            if step == 1:
                point_indices = range(mat.shape[0])
            else:
                base_indices = set(range(0, mat.shape[0], step))
                point_indices = sorted(base_indices | rep_set | picked_set)
            points = []
            for i in point_indices:
                lib_idx = int(entry["valid_idx"][int(sample_rows[i])])
                points.append(
                    {
                        "x": round(coords[i][0], 4),
                        "y": round(coords[i][1], 4),
                        "c": int(labels[i]),
                        "name": entry["names"][lib_idx],
                        "smiles": entry["smiles"][lib_idx],
                        "index": lib_idx,
                        "rep": i in rep_set,
                        "pick": i in picked_set,
                    }
                )

            _check_cancelled(cancel_event)
            _set_job_progress(job_id, "saving", 3, 4, 90.0)
            csv_name = None
            if req.save_csv:
                out_csv = OUTPUTS_DIR / f"cluster_{safe_filename(req.library)}_{_output_stamp(job_id)}.csv"
                sim.write_rows_csv(
                    out_csv,
                    ["name", "smiles", "cluster", "is_representative", "is_maxmin_pick", "library_index"],
                    [
                        [
                            entry["names"][entry["valid_idx"][int(sample_rows[i])]],
                            entry["smiles"][entry["valid_idx"][int(sample_rows[i])]],
                            int(labels[i]),
                            int(reps.get(int(labels[i])) == i),
                            int(i in picked_set),
                            entry["valid_idx"][int(sample_rows[i])],
                        ]
                        for i in range(mat.shape[0])
                    ],
                )
                csv_name = out_csv.name

            res = {
                "ok": True,
                "library": req.library,
                "n_molecules": int(mat.shape[0]),
                "library_size": n_total,
                "k": int(centers.shape[0]),
                "inertia": sim.round_or_none(inertia, 3),
                "silhouette": sim.round_or_none(silhouette),
                "clusters": clusters,
                "picked": picked,
                "n_picked": len(picked),
                "pick_spread": {k: sim.round_or_none(v) for k, v in spread.items()},
                "pca": {"points": points, "explained_ratio": [round(r, 4) for r in ratio]},
                "output_csv_name": csv_name,
            }
            sil_text = "不适用" if silhouette is None else f"{silhouette:.3f}"
            _set_job_progress(job_id, "done", 4, 4, 100.0)
            append_job_log(job_id, f"聚类完成：{len(clusters)} 个非空簇，轮廓系数 {sil_text}")
            record_history(job_id, "cluster", "done", params=params, result=res, replay=replay, started_at=started, **_extract_provenance(req))
            _finish_job(job_id, "done", result=res)
        except ProcessCancelled as exc:
            append_job_log(job_id, str(exc))
            _finish_cancelled_job(job_id, str(exc), started_at=started)
        except Exception as exc:
            append_job_log(job_id, f"聚类失败：{exc}")
            record_history(job_id, "cluster", "error", params=params, replay=replay, error=str(exc), started_at=started, **_extract_provenance(req))
            _finish_job(job_id, "error", error=str(exc))

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


MAX_CLUSTER_MEMBER_SVG = 36
_CLUSTER_CSV_HEADER = ["name", "smiles", "cluster", "is_representative", "is_maxmin_pick", "library_index"]
_CLUSTER_EXPORT_FLUSH_ROWS = 512


def _cluster_csv_stamp(path: Path) -> tuple[int, int, int, int]:
    """Identify a cluster CSV file version via ``(st_dev, st_ino, st_mtime_ns, st_size)``."""
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _resolve_cluster_csv_path(csv_name: str, cluster_id: int) -> Path:
    """Validate ``cluster_id`` and ``csv_name`` against ``OUTPUTS_DIR`` path-safety rules."""
    if cluster_id < 0:
        raise HTTPException(status_code=400, detail="cluster_id 不能为负数")
    raw_name = str(csv_name or "").strip()
    if (
        not raw_name
        or "/" in raw_name
        or "\\" in raw_name
        or ".." in raw_name
        or not raw_name.startswith("cluster_")
        or not raw_name.endswith(".csv")
    ):
        raise HTTPException(status_code=400, detail="无效的聚类 CSV 文件名")

    base = OUTPUTS_DIR.resolve()
    path = (base / raw_name).resolve()
    if path.parent != base or not path.name.startswith("cluster_") or path.suffix != ".csv":
        raise HTTPException(status_code=400, detail="聚类 CSV 路径超出输出目录范围")
    if not path.is_file():
        with _cluster_index_cache_lock:
            _cluster_index_cache.pop(path, None)
        raise HTTPException(status_code=404, detail="找不到指定的聚类输出 CSV")
    return path


def _read_csv_record_bytes(raw_stream: Any) -> tuple[list[str] | None, int]:
    """Read one RFC 4180 CSV record from a binary stream, returning ``(row, bytes_read)``.

    Uses a fast single-line unquoted path while preserving exact ``csv.reader(..., strict=True)``
    parsing for quoted cells (including embedded commas, quotes, ``\\r``, and ``\\n``).
    """
    chunk = raw_stream.readline()
    if not chunk:
        return None, 0

    if b'"' not in chunk:
        body = chunk[:-2] if chunk.endswith(b"\r\n") else (chunk[:-1] if chunk.endswith(b"\n") else chunk)
        if b"\r" not in body:
            text = body.decode("utf-8")
            if not text:
                return [], len(chunk)
            return text.split(","), len(chunk)

    buf = chunk
    while buf.count(b'"') % 2 == 1:
        extra = raw_stream.readline()
        if not extra:
            break
        buf += extra

    rows = list(csv.reader(io.StringIO(buf.decode("utf-8"), newline=""), strict=True))
    if not rows:
        return [], len(buf)
    if len(rows) > 1:
        raise ValueError("聚类 CSV 行格式不符合预期")
    return rows[0], len(buf)


def _lookup_cluster_index_cached(path: Path, stamp: tuple[int, int, int, int]) -> dict[str, Any] | None:
    with _cluster_index_cache_lock:
        cached = _cluster_index_cache.get(path)
        if cached is not None:
            if cached["stamp"] == stamp:
                _cluster_index_cache.move_to_end(path)
                return cached
            _cluster_index_cache.pop(path, None)
    return None


def _put_cluster_index_cache(path: Path, entry: dict[str, Any]) -> None:
    with _cluster_index_cache_lock:
        _cluster_index_cache[path] = entry
        _cluster_index_cache.move_to_end(path)
        while len(_cluster_index_cache) > _CLUSTER_INDEX_CACHE_MAX_ENTRIES:
            _cluster_index_cache.popitem(last=False)


def _build_cluster_csv_index(path: Path, stamp: tuple[int, int, int, int]) -> dict[str, Any]:
    """Build a per-cluster row byte-offset index in one streaming pass."""
    clusters: dict[int, array] = {}
    with path.open("rb") as raw_stream:
        header, pos = _read_csv_record_bytes(raw_stream)
        if header != _CLUSTER_CSV_HEADER:
            raise ValueError("聚类 CSV 表头不符合预期")
        while True:
            row_offset = pos
            row, nbytes = _read_csv_record_bytes(raw_stream)
            if row is None:
                break
            pos += nbytes
            if len(row) != 6:
                raise ValueError("聚类 CSV 列数不符合预期")
            cid = int(row[2])
            offsets = clusters.get(cid)
            if offsets is None:
                offsets = array("Q")
                clusters[cid] = offsets
            offsets.append(row_offset)
    return {"stamp": stamp, "clusters": clusters}


def _get_cluster_csv_index(path: Path) -> dict[str, Any]:
    """Return a cached or freshly indexed per-cluster byte-offset map without holding the LRU lock on I/O."""
    try:
        stamp = _cluster_csv_stamp(path)
    except FileNotFoundError:
        with _cluster_index_cache_lock:
            _cluster_index_cache.pop(path, None)
        raise

    cached = _lookup_cluster_index_cached(path, stamp)
    if cached is not None:
        return cached

    with _acquire_library_inflight_lock(("cluster_index", str(path))):
        try:
            stamp = _cluster_csv_stamp(path)
        except FileNotFoundError:
            with _cluster_index_cache_lock:
                _cluster_index_cache.pop(path, None)
            raise
        cached = _lookup_cluster_index_cached(path, stamp)
        if cached is not None:
            return cached
        entry = _build_cluster_csv_index(path, stamp)
        _put_cluster_index_cache(path, entry)
        return entry


def _parse_cluster_member_row(row: list[str]) -> tuple[str, str, int, int, int, int]:
    """Decode and validate one 6-column cluster CSV row."""
    if len(row) != 6:
        raise ValueError("聚类 CSV 列数不符合预期")
    cid = int(row[2])
    name = unsanitize_csv_cell(row[0])
    smi = unsanitize_csv_cell(row[1])
    is_rep = 1 if int(row[3]) else 0
    is_pick = 1 if int(row[4]) else 0
    lib_idx = int(row[5])
    display_name = name or f"Mol_{lib_idx + 1}"
    return display_name, smi, cid, is_rep, is_pick, lib_idx


def _matches_cluster_member_query(q_norm: str, display_name: str, smi: str, lib_idx: int) -> bool:
    return (
        q_norm in display_name.lower()
        or q_norm in smi.lower()
        or q_norm in f"#{lib_idx + 1}"
    )


@app.get("/api/cluster/members")
def get_cluster_members(
    csv_name: str,
    cluster_id: int,
    q: str = "",
    offset: int = 0,
    limit: int = 24,
    render_svg: bool = False,
):
    """Read paginated molecule rows for one cluster from a saved outputs/cluster_*.csv file."""
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset 不能为负数")
    if limit <= 0:
        raise HTTPException(status_code=400, detail="limit 必须大于 0")
    limit = min(limit, MAX_SMILES_PER_REQUEST)

    path = _resolve_cluster_csv_path(csv_name, cluster_id)
    q_norm = str(q or "").strip().lower()
    window_end = offset + limit
    items: list[dict[str, Any]] = []

    try:
        index = _get_cluster_csv_index(path)
        cluster_offsets = index["clusters"].get(cluster_id)
        cluster_total = len(cluster_offsets) if cluster_offsets is not None else 0

        if not q_norm:
            filtered_total = cluster_total
            page_offsets = cluster_offsets[offset:window_end] if cluster_offsets is not None else ()
            if page_offsets:
                with path.open("rb") as raw_stream:
                    cur_pos = -1
                    for row_offset in page_offsets:
                        if cur_pos != row_offset:
                            raw_stream.seek(row_offset)
                            cur_pos = row_offset
                        row, nbytes = _read_csv_record_bytes(raw_stream)
                        if row is None:
                            raise ValueError("聚类 CSV 行数不符合预期")
                        cur_pos += nbytes
                        display_name, smi, cid, is_rep, is_pick, lib_idx = _parse_cluster_member_row(row)
                        items.append(
                            {
                                "name": display_name,
                                "smiles": smi,
                                "cluster": cid,
                                "is_representative": bool(is_rep),
                                "is_maxmin_pick": bool(is_pick),
                                "index": lib_idx,
                            }
                        )
        else:
            filtered_total = 0
            if cluster_offsets:
                with path.open("rb") as raw_stream:
                    cur_pos = -1
                    for row_offset in cluster_offsets:
                        if cur_pos != row_offset:
                            raw_stream.seek(row_offset)
                            cur_pos = row_offset
                        row, nbytes = _read_csv_record_bytes(raw_stream)
                        if row is None:
                            raise ValueError("聚类 CSV 行数不符合预期")
                        cur_pos += nbytes
                        display_name, smi, cid, is_rep, is_pick, lib_idx = _parse_cluster_member_row(row)
                        if not _matches_cluster_member_query(q_norm, display_name, smi, lib_idx):
                            continue
                        if offset <= filtered_total < window_end:
                            items.append(
                                {
                                    "name": display_name,
                                    "smiles": smi,
                                    "cluster": cid,
                                    "is_representative": bool(is_rep),
                                    "is_maxmin_pick": bool(is_pick),
                                    "index": lib_idx,
                                }
                            )
                        filtered_total += 1
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="找不到指定的聚类输出 CSV") from exc
    except (OSError, ValueError, csv.Error) as exc:
        raise HTTPException(status_code=400, detail=f"无法读取聚类 CSV：{exc}") from exc

    if render_svg and items:
        for item in items[:MAX_CLUSTER_MEMBER_SVG]:
            smi = item["smiles"]
            mol = Chem.MolFromSmiles(smi) if smi else None
            item["svg"] = mol_to_svg(mol, 170, 110, label=item["name"]) if mol is not None else None

    return {
        "csv_name": path.name,
        "cluster_id": cluster_id,
        "q": q,
        "offset": offset,
        "limit": limit,
        "total": filtered_total,
        "cluster_total": cluster_total,
        "has_more": offset + len(items) < filtered_total,
        "items": items,
    }


@app.post("/api/cluster/members/export")
def export_cluster_members(req: ClusterMembersExportRequest):
    """Stream selected cluster members as a sanitized RFC 4180 CSV in one HTTP request."""
    path = _resolve_cluster_csv_path(req.csv_name, req.cluster_id)
    try:
        index = _get_cluster_csv_index(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="找不到指定的聚类输出 CSV") from exc
    except (OSError, ValueError, csv.Error) as exc:
        raise HTTPException(status_code=400, detail=f"无法读取聚类 CSV：{exc}") from exc

    cluster_offsets = index["clusters"].get(req.cluster_id)
    q_norm = str(req.q or "").strip().lower()
    select_all = bool(req.select_all)
    selected_set = set(req.selected_keys or ()) if not select_all else set()
    excluded_set = set(req.excluded_keys or ()) if select_all else set()
    download_name = f"{path.stem}_c{req.cluster_id + 1}_members.csv"

    def _iter_csv():
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\r\n")
        writer.writerow(_CLUSTER_CSV_HEADER)
        if not cluster_offsets or (not select_all and not selected_set):
            yield buf.getvalue().encode("utf-8")
            return

        buffered_rows = 0
        with path.open("rb") as raw_stream:
            cur_pos = -1
            for row_offset in cluster_offsets:
                if cur_pos != row_offset:
                    raw_stream.seek(row_offset)
                    cur_pos = row_offset
                row, nbytes = _read_csv_record_bytes(raw_stream)
                if row is None:
                    break
                cur_pos += nbytes
                display_name, smi, cid, is_rep, is_pick, lib_idx = _parse_cluster_member_row(row)
                if q_norm and not _matches_cluster_member_query(q_norm, display_name, smi, lib_idx):
                    continue
                member_key = f"{lib_idx}:{smi}"
                if select_all:
                    if member_key in excluded_set:
                        continue
                elif member_key not in selected_set:
                    continue
                writer.writerow([sanitize_csv_cell(display_name), sanitize_csv_cell(smi), cid, is_rep, is_pick, lib_idx])
                buffered_rows += 1
                if buffered_rows >= _CLUSTER_EXPORT_FLUSH_ROWS:
                    yield buf.getvalue().encode("utf-8")
                    buf.seek(0)
                    buf.truncate(0)
                    buffered_rows = 0

        tail = buf.getvalue()
        if tail:
            yield tail.encode("utf-8")

    return StreamingResponse(
        _iter_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


# ---------------------------------------------------------------------------
# Queue & run history
# ---------------------------------------------------------------------------


@app.get("/api/queue")
def get_queue():
    """Return the FIFO queue and active background jobs sharing its capacity."""
    with _jobs_lock:
        snapshot = _job_lock.snapshot()
        active_jobs = {
            job_id: job for job_id, job in _jobs.items() if job["status"] not in _TERMINAL_JOB_STATUSES
        }
        background = [
            {
                "job_id": job_id,
                "kind": job["kind"],
                "label": job["label"],
                "state": "queued" if job["status"] == "queued" else "running",
                "position": None,
                "waiting_sec": None,
                "running_sec": None,
            }
            for job_id, job in active_jobs.items()
            if job_id in _job_tickets and _job_tickets[job_id] is None
        ]
        for item in [snapshot["running"], *snapshot["queued"], *background]:
            if item is None:
                continue
            jid = item["job_id"]
            job = _jobs.get(jid, {})
            status = job.get("status", "unknown")
            item["job_status"] = status
            item["queue_position"] = item["position"]
            item["cancellable"] = jid in _cancel_events and jid in active_jobs
            item["progress"] = dict(
                job.get("progress") or {"phase": item["state"], "current": 0, "total": 0, "percent": 0.0}
            )
        snapshot.update(background=background, active_total=len(active_jobs), capacity=_job_lock.max_queue_size)
    return snapshot


@app.get("/api/history")
def get_history(
    limit: int = 50,
    offset: int = 0,
    kind: str | None = None,
    status: str | None = None,
    q: str | None = None,
    batch_id: str | None = None,
    chain_id: str | None = None,
    session_id: str | None = None,
    include_replay: bool = True,
):
    limit = max(1, min(int(limit), job_history.DEFAULT_KEEP))
    offset = max(0, int(offset))
    query = q.strip() if isinstance(q, str) and q.strip() else None
    batch_filter = batch_id.strip() if isinstance(batch_id, str) and batch_id.strip() else None
    chain_filter = chain_id.strip() if isinstance(chain_id, str) and chain_id.strip() else None
    session_filter = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    records, summary, total, batch_counts = job_history.query_records_with_stats(
        JOBS_DIR,
        limit=limit,
        offset=offset,
        kind=kind,
        status=status,
        q=query,
        batch_id=batch_filter,
        chain_id=chain_filter,
        session_id=session_filter,
        include_replay=include_replay,
        include_batch_counts=True,
    )
    return {
        "records": records,
        "stats": summary,
        "batch_counts": batch_counts,
        "total": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(records) < total,
    }


def _restore_scaffold_inputs(replay: dict[str, Any]) -> dict[str, Any]:
    """Recover the synchronized columns from a large scaffold run's saved export."""
    base = OUTPUTS_DIR.resolve()
    path = (base / replay["source_csv"]).resolve()
    if path.parent != base or path.suffix != ".csv" or not path.is_file():
        raise HTTPException(status_code=404, detail="找不到骨架划分导出的 CSV")
    names, smiles, targets = [], [], []
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != ["name", "smiles", "scaffold", "split", replay["csv_target_col"]]:
                raise ValueError("表头与保存的目标列不匹配")
            for row in reader:
                if len(row) != 5 or len(names) >= MAX_SMILES_PER_REQUEST:
                    raise ValueError("列数或行数不符合预期")
                names.append(unsanitize_csv_cell(row[0]))
                smiles.append(unsanitize_csv_cell(row[1]))
                targets.append(unsanitize_csv_cell(row[4]))
            if len(names) != replay.get("total_rows"):
                raise ValueError("行数与历史记录不匹配")
    except (OSError, ValueError, csv.Error) as exc:
        raise HTTPException(status_code=400, detail=f"无法恢复骨架划分数据：{exc}") from exc
    return {**replay, "names": names, "smiles": smiles, "targets": targets}


def _restore_train_inputs(replay: dict[str, Any]) -> dict[str, Any]:
    """Recover smiles and targets from a large training run's saved CSV in OUTPUTS_DIR."""
    source_csv = str(replay.get("source_csv") or "")
    base = OUTPUTS_DIR.resolve()
    path = (base / source_csv).resolve()
    if not source_csv or path.parent != base or path.suffix != ".csv" or not path.is_file():
        raise HTTPException(status_code=404, detail=f"找不到训练输入 CSV：{source_csv or '未知文件'}")
    names: list[str] = []
    smiles: list[str] = []
    y_vals: list[Any] = []
    is_regression = replay.get("task_type") == "regression"
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if header == ["smiles", "target"]:
                has_name = False
            elif header == ["name", "smiles", "target"]:
                has_name = True
            else:
                raise ValueError("表头不符合预期（需为 smiles,target）")
            expected_cols = 3 if has_name else 2
            for idx, row in enumerate(reader):
                if len(row) != expected_cols or len(smiles) >= MAX_SMILES_PER_REQUEST:
                    raise ValueError("列数或行数不符合预期")
                if has_name:
                    names.append(unsanitize_csv_cell(row[0]) or f"Mol_{idx + 1}")
                    smi_cell, y_cell = unsanitize_csv_cell(row[1]), unsanitize_csv_cell(row[2])
                else:
                    names.append(f"Mol_{idx + 1}")
                    smi_cell, y_cell = unsanitize_csv_cell(row[0]), unsanitize_csv_cell(row[1])
                smiles.append(smi_cell)
                if is_regression:
                    val = float(y_cell)
                    if not math.isfinite(val):
                        raise ValueError("回归目标值包含非有限数字")
                    y_vals.append(val)
                else:
                    y_vals.append(y_cell)
            expected_rows = replay.get("total_rows")
            if expected_rows is not None and len(smiles) != expected_rows:
                raise ValueError("行数与历史记录不匹配")
    except (OSError, ValueError, csv.Error) as exc:
        raise HTTPException(status_code=400, detail=f"无法恢复训练数据：{exc}") from exc
    return {**replay, "names": names, "smiles": smiles, "y": y_vals}


def _restore_predict_inputs(replay: dict[str, Any]) -> dict[str, Any]:
    """Recover names, smiles, and optional holdout targets from a large predict run's saved CSV."""
    source_csv = str(replay.get("source_csv") or "")
    base = OUTPUTS_DIR.resolve()
    path = (base / source_csv).resolve()
    if not source_csv or path.parent != base or path.suffix != ".csv" or not path.is_file():
        raise HTTPException(status_code=404, detail=f"找不到预测导出的 CSV：{source_csv or '未知文件'}")
    names: list[str] = []
    smiles: list[str] = []
    targets: list[str] = []
    has_targets = False
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if header == ["name", "smiles", "prediction", "actual", "residual"]:
                has_targets = True
                expected_cols = 5
            elif header == ["name", "smiles", "prediction"]:
                has_targets = False
                expected_cols = 3
            else:
                raise ValueError("表头不符合预期")
            for row in reader:
                if len(row) != expected_cols or len(names) >= MAX_SMILES_PER_REQUEST:
                    raise ValueError("列数或行数不符合预期")
                names.append(unsanitize_csv_cell(row[0]))
                smiles.append(unsanitize_csv_cell(row[1]))
                if has_targets:
                    targets.append(unsanitize_csv_cell(row[3]))
            expected_rows = replay.get("total_rows")
            if expected_rows is not None and len(names) != expected_rows:
                raise ValueError("行数与历史记录不匹配")
    except (OSError, ValueError, csv.Error) as exc:
        raise HTTPException(status_code=400, detail=f"无法恢复预测数据：{exc}") from exc
    restored = {**replay, "names": names, "smiles": smiles}
    if has_targets:
        restored["targets"] = targets
        if not restored.get("target_col"):
            restored["target_col"] = "target"
    return restored


def _check_history_outputs_exist(outputs: list[dict[str, Any]]) -> list[str]:
    """Return names of any referenced output/model files that are missing on disk."""
    missing: list[str] = []
    for item in outputs or []:
        if not isinstance(item, dict):
            continue
        folder = item.get("folder")
        name = item.get("name")
        if folder not in ("outputs", "models") or not isinstance(name, str) or not name:
            continue
        base = (OUTPUTS_DIR if folder == "outputs" else MODELS_DIR).resolve()
        target = (base / name).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            missing.append(name)
    return missing


def _reconstruct_legacy_result(record: dict[str, Any]) -> dict[str, Any] | None:
    """Best-effort result reconstruction for older history records lacking a .result.json sidecar."""
    kind = record.get("kind")
    outputs = record.get("outputs") or []
    first_csv = next(
        (o["name"] for o in outputs if isinstance(o, dict) and o.get("folder") == "outputs" and str(o.get("name", "")).endswith(".csv")),
        None,
    )
    if kind == "train":
        model_file = next(
            (o["name"] for o in outputs if isinstance(o, dict) and o.get("folder") == "models" and str(o.get("name", "")).endswith(".joblib")),
            None,
        )
        if not model_file:
            return None
        base = MODELS_DIR.resolve()
        meta_path = (base / Path(model_file).with_suffix(".meta.json").name).resolve()
        if not meta_path.is_relative_to(base) or not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return {
            "ok": True,
            "engine": meta.get("engine", record.get("engine", "windows")),
            "task_type": meta.get("task_type", "regression"),
            "model_name": Path(model_file).stem,
            "n_samples": meta.get("n_samples"),
            "cv_scores": meta.get("cv_scores", {}),
            "blocks": meta.get("blocks", {}),
            "metrics": meta.get("metrics", {}),
            "parity": [],
            "elapsed_sec": record.get("duration_sec") or 0,
        }
    if kind == "predict" and first_csv:
        base = OUTPUTS_DIR.resolve()
        csv_path = (base / first_csv).resolve()
        if not csv_path.is_relative_to(base) or not csv_path.is_file():
            return None
        rows = []
        try:
            with csv_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                for idx, row in enumerate(reader):
                    pred_raw = row.get("prediction", row.get("predicted", ""))
                    pred_val: Any = unsanitize_csv_cell(pred_raw)
                    try:
                        parsed = float(pred_val)
                        if math.isfinite(parsed):
                            pred_val = parsed
                    except (TypeError, ValueError):
                        pass
                    rows.append(
                        {
                            "index": idx,
                            "name": unsanitize_csv_cell(row.get("name", "")) or f"Mol_{idx + 1}",
                            "smiles": unsanitize_csv_cell(row.get("smiles", "")),
                            "prediction": pred_val,
                        }
                    )
        except (OSError, csv.Error):
            return None
        return {
            "ok": True,
            "count": len(rows),
            "model_name": (record.get("params") or {}).get("模型") or (record.get("summary") or {}).get("模型") or "",
            "output_csv_name": first_csv,
            "rows": rows,
        }
    if kind == "scaffold" and first_csv:
        base = OUTPUTS_DIR.resolve()
        csv_path = (base / first_csv).resolve()
        if not csv_path.is_relative_to(base) or not csv_path.is_file():
            return None
        rows = []
        scaf_counts: dict[str, int] = {}
        target_col = None
        try:
            with csv_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, None) or []
                if len(header) >= 5:
                    target_col = header[4]
                for idx, row in enumerate(reader):
                    if len(row) < 4:
                        continue
                    scaf = unsanitize_csv_cell(row[2])
                    scaf_counts[scaf] = scaf_counts.get(scaf, 0) + 1
                    item = {
                        "index": idx,
                        "name": unsanitize_csv_cell(row[0]),
                        "smiles": unsanitize_csv_cell(row[1]),
                        "scaffold": scaf,
                        "split": unsanitize_csv_cell(row[3]),
                    }
                    if len(row) >= 5:
                        item["target"] = unsanitize_csv_cell(row[4])
                    rows.append(item)
        except (OSError, csv.Error):
            return None
        total = len(rows)
        max_cnt = max(scaf_counts.values()) if scaf_counts else 0
        return {
            "ok": True,
            "total_molecules": total,
            "unique_scaffolds": len(scaf_counts),
            "max_cluster_count": max_cnt,
            "max_cluster_pct": round(100.0 * max_cnt / total, 1) if total else 0.0,
            "output_csv_name": first_csv,
            "target_col": target_col,
            "top_scaffolds": [],
            "rows": rows,
        }
    if kind == "egmof_cif":
        zip_file = next(
            (o["name"] for o in outputs if isinstance(o, dict) and o.get("folder") == "outputs" and str(o.get("name", "")).endswith(".zip")),
            None,
        )
        if not zip_file:
            return None
        return {
            "ok": True,
            "zip_filename": zip_file,
            "success_count": (record.get("summary") or {}).get("success_count"),
            "requested_count": (record.get("summary") or {}).get("requested_count"),
        }
    return None


@app.get("/api/history/{job_id}/logs")
def get_history_logs(job_id: str):
    if not job_history.JOB_ID_RE.fullmatch(job_id or ""):
        raise HTTPException(status_code=400, detail=f"非法的任务 ID: {job_id!r}")
    with _jobs_lock:
        live_job = _jobs.get(job_id)
        live_logs = list(live_job.get("logs") or []) if live_job is not None else None
    if live_logs:
        return {
            "job_id": job_id,
            "logs": live_logs,
            "line_count": len(live_logs),
            "source": "memory",
        }
    try:
        disk_logs = job_history.load_log_sidecar(JOBS_DIR, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if disk_logs:
        return {
            "job_id": job_id,
            "logs": disk_logs,
            "line_count": len(disk_logs),
            "source": "sidecar",
        }
    raise HTTPException(status_code=404, detail="该历史记录没有保存的运行日志")


def _is_result_sidecar_complete(kind: str | None, sidecar: dict[str, Any]) -> bool:
    """Return False for older truncated sidecars that lack fields required to render the panel."""
    if not isinstance(sidecar, dict):
        return False
    if kind == "scaffold":
        return isinstance(sidecar.get("rows"), list) and isinstance(sidecar.get("top_scaffolds"), list)
    if kind == "egmof_generate":
        return isinstance(sidecar.get("mofs"), list) and isinstance(sidecar.get("linkers"), list)
    if kind == "egmof_cif":
        zip_name = sidecar.get("zip_filename")
        return isinstance(zip_name, str) and bool(zip_name.strip())
    return True


@app.get("/api/history/{job_id}/result")
def get_history_result(job_id: str):
    try:
        record = job_history.load_record(JOBS_DIR, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="找不到该历史记录")
    if record.get("status") != "done":
        raise HTTPException(status_code=400, detail="仅支持重新打开已成功完成的任务结果")
    missing_files = _check_history_outputs_exist(record.get("outputs") or [])
    sidecar = job_history.load_result_sidecar(JOBS_DIR, job_id)
    if sidecar is not None and _is_result_sidecar_complete(record.get("kind"), sidecar):
        return {
            "job_id": job_id,
            "kind": record.get("kind"),
            "result": sidecar,
            "source": "sidecar",
            "missing_files": missing_files,
        }
    if missing_files:
        raise HTTPException(
            status_code=404,
            detail=f"结果产物文件已被删除或移动：{', '.join(missing_files)}",
        )
    reconstructed = _reconstruct_legacy_result(record)
    if reconstructed is not None:
        return {
            "job_id": job_id,
            "kind": record.get("kind"),
            "result": reconstructed,
            "source": "artifact",
            "missing_files": [],
        }
    raise HTTPException(
        status_code=404,
        detail="该历史记录没有可恢复的结果快照或产物文件（可能是旧版本记录）",
    )


@app.get("/api/history/{job_id}")
def get_history_record(job_id: str, restore_inputs: bool = False):
    try:
        record = job_history.load_record(JOBS_DIR, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="找不到该历史记录")
    replay = record.get("replay") or {}
    if restore_inputs and record.get("kind") == "scaffold" and replay.get("truncated") and replay.get("csv_target_col"):
        record["replay"] = _restore_scaffold_inputs(replay)
    elif restore_inputs and record.get("kind") == "train" and replay.get("truncated") and replay.get("source_csv"):
        record["replay"] = _restore_train_inputs(replay)
    elif restore_inputs and record.get("kind") == "predict" and replay.get("truncated") and replay.get("source_csv"):
        record["replay"] = _restore_predict_inputs(replay)
    return record


@app.delete("/api/history/{job_id}")
def delete_history_record(job_id: str):
    try:
        removed = job_history.delete_record(JOBS_DIR, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="找不到该历史记录")
    return {"ok": True}


@app.post("/api/history/clear")
def clear_history():
    return {"ok": True, "removed": job_history.clear_records(JOBS_DIR)}


@app.get("/api/download/{folder}/{filename}")
def download_file(folder: str, filename: str):
    if folder not in ("outputs", "models"):
        raise HTTPException(status_code=400, detail="非法目录")
    base = (OUTPUTS_DIR if folder == "outputs" else MODELS_DIR).resolve()
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(path=str(target), filename=target.name)


def _require_host_control(request: Request | None) -> None:
    host_header = request.headers.get("host", "") if request is not None else None
    client_host = request.client.host if request is not None and request.client else None
    if not is_host_control_allowed(host_header, client_host=client_host):
        raise HTTPException(
            status_code=403,
            detail=(
                "当前访问条件不允许控制本机文件夹或关闭服务。"
                f"如确需启用，请设置环境变量 {ALLOW_REMOTE_HOST_CONTROL_ENV}=1。"
            ),
        )


def _validate_asset_stem(raw: str, *, kind: str, strip_suffixes: tuple[str, ...] = ()) -> str:
    try:
        return _asset_validate_asset_stem(raw, kind=kind, strip_suffixes=strip_suffixes)
    except AssetOpError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _ensure_contained(path: Path, base_dir: Path, *, kind: str) -> Path:
    try:
        return _asset_ensure_contained(path, base_dir, kind=kind)
    except AssetOpError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _is_model_busy(stem: str) -> bool:
    with _jobs_lock:
        for job_id, job in _jobs.items():
            if job.get("status") in _TERMINAL_JOB_STATUSES:
                continue
            meta = _job_meta.get(job_id) or {}
            params = meta.get("params") or {}
            replay = meta.get("replay") or {}
            candidates = {
                params.get("模型"),
                params.get("model_name"),
                replay.get("model_name"),
            }
            if stem in candidates or f"{stem}.joblib" in candidates:
                return True
    return False


def _is_library_busy(stem: str) -> bool:
    with _jobs_lock:
        for job_id, job in _jobs.items():
            if job.get("status") in _TERMINAL_JOB_STATUSES:
                continue
            meta = _job_meta.get(job_id) or {}
            params = meta.get("params") or {}
            replay = meta.get("replay") or {}
            candidates = {
                params.get("表征库"),
                params.get("library"),
                params.get("output_prefix"),
                replay.get("library"),
            }
            if stem in candidates:
                return True
    return False


def _atomic_rename_paths(pairs: list[tuple[Path, Path]]) -> None:
    try:
        _asset_atomic_rename_paths(pairs)
    except AssetOpError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _atomic_delete_paths(paths: list[Path], parent_dir: Path) -> list[str]:
    try:
        return _asset_atomic_delete_paths(paths, parent_dir)
    except AssetOpError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _clear_model_caches(*model_paths: Path) -> None:
    for p in model_paths:
        _evict_verified_model_cache(p)
    with _saved_models_cache_lock:
        _saved_models_cache.clear()
        for p in model_paths:
            _model_meta_cache.pop(p.with_suffix(".meta.json").resolve(), None)


def _clear_library_caches(*stems: str) -> None:
    sim.clear_library_description_cache()
    with _library_cache_lock:
        for s in stems:
            _library_cache.pop(s, None)
    with _library_index_cache_lock:
        for s in stems:
            _library_index_cache.pop(s, None)
    with _recent_files_cache_lock:
        _recent_files_cache.clear()


@app.get("/api/models")
def list_models_with_health():
    """Return saved models with signature/provenance health and any orphaned sidecars."""
    return {
        "models": list_saved_models(),
        "orphaned_files": list_orphaned_model_files(),
        "models_dir": str(MODELS_DIR),
        "max_screening_models": MAX_SCREENING_MODELS,
    }


@app.get("/api/outputs")
def list_outputs_paginated(
    q: str | None = None,
    offset: int = 0,
    limit: int = 25,
    exclude_libraries: bool = False,
):
    """Return filterable, paginated files from ``outputs/`` without the 25-file cap."""
    cap = max(1, min(int(limit), 200))
    skip = max(int(offset), 0)
    query = (q or "").strip().lower()
    if not OUTPUTS_DIR.is_dir():
        return {"files": [], "total": 0, "offset": skip, "limit": cap, "has_more": False}

    library_files: set[str] = set()
    if exclude_libraries:
        for lib in sim.discover_libraries(OUTPUTS_DIR, limit=500, include_orphans=False):
            if lib.get("npy_name"):
                library_files.add(lib["npy_name"])
            if lib.get("csv_name"):
                library_files.add(lib["csv_name"])

    entries: list[tuple[str, os.stat_result]] = []
    try:
        with os.scandir(OUTPUTS_DIR) as it:
            for entry in it:
                name = entry.name
                if name.startswith("._") or name.endswith(".meta.json") or name.endswith(".sig"):
                    continue
                if exclude_libraries and name in library_files:
                    continue
                if query and query not in name.lower():
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                entries.append((name, st))
    except OSError:
        return {"files": [], "total": 0, "offset": skip, "limit": cap, "has_more": False}

    entries.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)
    total = len(entries)
    page_entries = entries[skip : skip + cap]
    files = [
        {
            "name": name,
            "size_kb": round(st.st_size / 1024, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        }
        for name, st in page_entries
    ]
    return {
        "files": files,
        "total": total,
        "offset": skip,
        "limit": cap,
        "has_more": (skip + len(files)) < total,
    }


@app.patch("/api/models/{model_name}")
def rename_model_bundle(model_name: str, req: RenameAssetRequest, request: Request = None):
    """Atomically rename ``<model>.joblib``, ``.joblib.sig``, and ``.meta.json``."""
    _require_host_control(request)
    old_stem = _validate_asset_stem(model_name, kind="模型", strip_suffixes=(".joblib",))
    new_stem = _validate_asset_stem(req.new_name, kind="模型", strip_suffixes=(".joblib",))
    if old_stem == new_stem:
        raise HTTPException(status_code=400, detail="新模型名与当前名称相同")

    old_model = _ensure_contained(MODELS_DIR / f"{old_stem}.joblib", MODELS_DIR, kind="模型")
    new_model = _ensure_contained(MODELS_DIR / f"{new_stem}.joblib", MODELS_DIR, kind="模型")
    old_sig = _ensure_contained(signature_path_for(old_model), MODELS_DIR, kind="模型")
    new_sig = _ensure_contained(signature_path_for(new_model), MODELS_DIR, kind="模型")
    old_meta = _ensure_contained(old_model.with_suffix(".meta.json"), MODELS_DIR, kind="模型")
    new_meta = _ensure_contained(new_model.with_suffix(".meta.json"), MODELS_DIR, kind="模型")

    if not old_model.is_file():
        raise HTTPException(status_code=404, detail=f"找不到模型文件 {old_model.name}")
    if _is_model_busy(old_stem) or _is_model_busy(new_stem):
        raise HTTPException(status_code=409, detail="该模型正在被排队或运行中的任务使用，请稍后再试")
    if new_model.exists() or new_sig.exists() or new_meta.exists():
        raise HTTPException(status_code=409, detail=f"目标模型名 {new_stem} 已存在")

    pairs: list[tuple[Path, Path]] = [(old_model, new_model)]
    if old_sig.is_file():
        pairs.append((old_sig, new_sig))
    if old_meta.is_file():
        pairs.append((old_meta, new_meta))

    _atomic_rename_paths(pairs)
    _clear_model_caches(old_model, new_model)
    history_updated = job_history.rename_output_references(
        JOBS_DIR,
        folder="models",
        renames={old_model.name: new_model.name},
    )
    return {
        "ok": True,
        "old_name": old_stem,
        "new_name": new_stem,
        "filename": new_model.name,
        "renamed_files": [dst.name for _, dst in pairs],
        "history_updated": history_updated,
    }


@app.delete("/api/models/{model_name}")
def delete_model_bundle(model_name: str, request: Request = None):
    """Atomically delete ``<model>.joblib``, ``.joblib.sig``, and ``.meta.json``."""
    _require_host_control(request)
    stem = _validate_asset_stem(model_name, kind="模型", strip_suffixes=(".joblib.sig", ".meta.json", ".joblib"))
    model_path = _ensure_contained(MODELS_DIR / f"{stem}.joblib", MODELS_DIR, kind="模型")
    sig_path = _ensure_contained(signature_path_for(model_path), MODELS_DIR, kind="模型")
    meta_path = _ensure_contained(model_path.with_suffix(".meta.json"), MODELS_DIR, kind="模型")

    if _is_model_busy(stem):
        raise HTTPException(status_code=409, detail="该模型正在被排队或运行中的任务使用，无法删除")

    targets = [p for p in (model_path, sig_path, meta_path) if p.is_file()]
    if not targets:
        raise HTTPException(status_code=404, detail=f"找不到模型 {stem} 的任何文件")

    deleted_files = _atomic_delete_paths(targets, MODELS_DIR)
    _clear_model_caches(model_path)
    return {
        "ok": True,
        "name": stem,
        "deleted_files": deleted_files,
    }


def _resolve_library_bundle_files(stem: str) -> tuple[Path | None, Path | None, str | None]:
    """Return ``(npy_path, csv_path, layout)`` for an existing library or orphaned library file."""
    npy_path = _ensure_contained(OUTPUTS_DIR / f"{stem}.npy", OUTPUTS_DIR, kind="表征库")
    if npy_path.is_file():
        csv_path, layout = sim.find_index_csv(npy_path)
        if csv_path is not None:
            csv_path = _ensure_contained(csv_path, OUTPUTS_DIR, kind="表征库")
        return npy_path, csv_path, layout

    # Check for orphaned library CSVs without a matching .npy
    for suffix, layout in ((".csv", "embedding_csv"), ("_index.csv", "index_csv")):
        cand = _ensure_contained(OUTPUTS_DIR / f"{stem}{suffix}", OUTPUTS_DIR, kind="表征库")
        if cand.is_file() and sim.describe_orphaned_library_csv(cand) is not None:
            return None, cand, layout
    return None, None, None


@app.patch("/api/libraries/{stem}")
def rename_library_bundle(stem: str, req: RenameAssetRequest, request: Request = None):
    """Atomically rename ``<stem>.npy`` and its paired ``<stem>.csv`` or ``<stem>_index.csv``."""
    _require_host_control(request)
    old_stem = _validate_asset_stem(stem, kind="表征库", strip_suffixes=("_index.csv", ".npy", ".csv"))
    new_stem = _validate_asset_stem(req.new_name, kind="表征库", strip_suffixes=("_index.csv", ".npy", ".csv"))
    if old_stem == new_stem:
        raise HTTPException(status_code=400, detail="新表征库名称与当前名称相同")

    if _is_library_busy(old_stem) or _is_library_busy(new_stem):
        raise HTTPException(status_code=409, detail="该表征库正在被排队或运行中的任务使用，请稍后再试")

    npy_path, csv_path, layout = _resolve_library_bundle_files(old_stem)
    if npy_path is None and csv_path is None:
        raise HTTPException(status_code=404, detail=f"找不到表征库 {old_stem}")

    new_npy = _ensure_contained(OUTPUTS_DIR / f"{new_stem}.npy", OUTPUTS_DIR, kind="表征库")
    new_csv_emb = _ensure_contained(OUTPUTS_DIR / f"{new_stem}.csv", OUTPUTS_DIR, kind="表征库")
    new_csv_idx = _ensure_contained(OUTPUTS_DIR / f"{new_stem}_index.csv", OUTPUTS_DIR, kind="表征库")
    if new_npy.exists() or new_csv_emb.exists() or new_csv_idx.exists():
        raise HTTPException(status_code=409, detail=f"目标表征库名 {new_stem} 已存在")

    pairs: list[tuple[Path, Path]] = []
    renames: dict[str, str] = {}
    if npy_path is not None:
        pairs.append((npy_path, new_npy))
        renames[npy_path.name] = new_npy.name
    if csv_path is not None:
        dst_csv = new_csv_idx if layout == "index_csv" else new_csv_emb
        pairs.append((csv_path, dst_csv))
        renames[csv_path.name] = dst_csv.name

    _atomic_rename_paths(pairs)
    _clear_library_caches(old_stem, new_stem)
    history_updated = job_history.rename_output_references(
        JOBS_DIR,
        folder="outputs",
        renames=renames,
    )
    return {
        "ok": True,
        "old_stem": old_stem,
        "new_stem": new_stem,
        "renamed_files": [dst.name for _, dst in pairs],
        "history_updated": history_updated,
    }


@app.delete("/api/libraries/{stem}")
def delete_library_bundle(stem: str, request: Request = None):
    """Atomically delete ``<stem>.npy`` and its paired ``<stem>.csv`` or ``<stem>_index.csv``."""
    _require_host_control(request)
    clean_stem = _validate_asset_stem(stem, kind="表征库", strip_suffixes=("_index.csv", ".npy", ".csv"))
    if _is_library_busy(clean_stem):
        raise HTTPException(status_code=409, detail="该表征库正在被排队或运行中的任务使用，无法删除")

    npy_path, csv_path, _layout = _resolve_library_bundle_files(clean_stem)
    targets = [p for p in (npy_path, csv_path) if p is not None and p.is_file()]
    if not targets:
        raise HTTPException(status_code=404, detail=f"找不到表征库 {clean_stem}")

    deleted_files = _atomic_delete_paths(targets, OUTPUTS_DIR)
    _clear_library_caches(clean_stem)
    return {
        "ok": True,
        "stem": clean_stem,
        "deleted_files": deleted_files,
    }



@app.get("/api/quantum/status")
def quantum_status(request: Request):
    _require_host_control(request)
    return {"configured": quantum.interpreter() is not None, "methods": quantum.METHODS, "bases": quantum.BASES,
            "max_atoms": quantum.MAX_ATOMS, "max_electrons": quantum.MAX_ELECTRONS, "timeout": quantum.MAX_SECONDS}


@app.post("/api/quantum/calculate", status_code=202)
def quantum_calculate(req: QuantumRequest, request: Request):
    """Run one molecular single point with the same queue, cancellation and result history as Encode."""
    _require_host_control(request)
    try:
        electrons = quantum.validate_geometry(
            req.atoms, req.charge, req.multiplicity, req.method, req.basis, convergence=req.convergence
        )
    except quantum.QuantumError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if quantum.interpreter() is None:
        raise HTTPException(status_code=503, detail="PySCF is not configured. See docs/WAVELENS.md.")
    params: dict[str, Any] = {
        "name": req.name,
        "smiles": req.smiles,
        "method": req.method,
        "basis": req.basis,
        "atoms": len(req.atoms),
        "electrons": electrons,
        "charge": req.charge,
        "multiplicity": req.multiplicity,
        "esp": req.esp,
        "convergence": req.convergence,
    }
    if req.batch_id:
        params["batch_id"] = req.batch_id
    if req.batch_label:
        params["batch_label"] = req.batch_label
    replay: dict[str, Any] = {
        "name": req.name,
        "smiles": req.smiles,
        "geometry": req.geometry,
        "atoms": [list(atom) for atom in req.atoms],
        "charge": req.charge,
        "multiplicity": req.multiplicity,
        "method": req.method,
        "basis": req.basis,
        "esp": req.esp,
    }
    if req.convergence != "standard":
        replay["convergence"] = req.convergence
    if req.batch_id:
        replay["batch_id"] = req.batch_id
    if req.batch_label:
        replay["batch_label"] = req.batch_label
    label_parts = ["WaveLens", req.name, f"{req.method}/{req.basis}", f"{electrons} e⁻"]
    if req.batch_label:
        label_parts.append(req.batch_label)
    job_id, cancel, ticket = _register_cancellable_job(
        "quantum", label=" · ".join(label_parts), engine="PySCF", params=params, replay=replay,
    )
    max_cycle_logs = 140
    cycle_logs_written = 0

    def phase(step: str, percent: int, detail: dict[str, Any] | None = None) -> None:
        nonlocal cycle_logs_written
        if isinstance(detail, dict) and "cycle" in detail:
            cycle = int(detail["cycle"])
            total = int(detail.get("max_cycle") or 0)
            _set_job_progress(job_id, step, current=cycle, total=total, percent=percent)
            if cycle_logs_written < max_cycle_logs:
                cycle_logs_written += 1
                parts = [f"SCF cycle {cycle}/{total}" if total > 0 else f"SCF cycle {cycle}"]
                if "energy" in detail:
                    parts.append(f"E = {detail['energy']:.8f} Eh")
                if "delta_e" in detail:
                    parts.append(f"ΔE = {detail['delta_e']:+.2e} Eh")
                append_job_log(job_id, " · ".join(parts))
            elif cycle_logs_written == max_cycle_logs:
                cycle_logs_written += 1
                append_job_log(job_id, "SCF cycle log limit reached; remaining cycles summarized in progress bar.")
            return
        _set_job_progress(job_id, step, percent=percent)
        append_job_log(job_id, f"PySCF · {step}")

    def worker() -> None:
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel, ticket):
                return
            started = time.time()
            try:
                phase("starting", 5)
                result = quantum.run_calculation(req.model_dump(), cancel, phase)
                with _jobs_lock:
                    if cancel.is_set():
                        raise quantum.Cancelled
                    # Commit point. No cancellation can race the history write.
                    _cancel_events.pop(job_id, None)
                record_history(job_id, "quantum", "done", engine="PySCF", params=params, result=result, replay=replay, started_at=started, **_extract_provenance(req))
                _set_job_progress(job_id, "done", percent=100)
                _finish_job(job_id, "done", result=result)
            except quantum.Cancelled:
                _finish_cancelled_job(job_id, started_at=started)
            except Exception as exc:
                if cancel.is_set():
                    _finish_cancelled_job(job_id, started_at=started)
                    return
                error = str(exc) if isinstance(exc, quantum.QuantumError) else "Could not run the PySCF worker."
                diagnostics = exc.diagnostics if isinstance(exc, quantum.QuantumError) else None
                record_history(job_id, "quantum", "error", engine="PySCF", params=params, replay=replay, error=error, started_at=started, **_extract_provenance(req))
                _finish_job(job_id, "error", error=error, diagnostics=diagnostics)

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


@app.post("/api/open-folder")
def open_folder(req: OpenFolderRequest, request: Request = None):
    _require_host_control(request)
    target = OUTPUTS_DIR if req.folder == "outputs" else MODELS_DIR if req.folder == "models" else WORKSPACE_DIR
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="目录不存在")
    try:
        if IS_WINDOWS:
            os.startfile(str(target))  # noqa: S606 (Windows-only API, guarded above)
        else:
            command = "open" if IS_MACOS else "xdg-open"
            subprocess.run([command, str(target)], check=True, timeout=10, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(status_code=503, detail=f"无法启动文件管理器，目录路径为 {target}") from exc
    return {"ok": True, "path": str(target)}


@app.post("/api/unload")
def unload_gpu():
    was_loaded = unload_windows_model()
    _system_probe_cache.invalidate(("gpu_info",))
    return {"ok": True, "was_loaded": was_loaded, "gpu": get_gpu_info(force=True)}


@app.post("/api/shutdown")
def shutdown_server(request: Request = None):
    _require_host_control(request)
    unload_windows_model()

    def _delayed_exit():
        time.sleep(0.4)
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"ok": True}


# ---------------------------------------------------------------------------
# EGMOF Integration Endpoints (Direction 1 + Direction 2)
# ---------------------------------------------------------------------------


@app.get("/api/egmof/status")
def egmof_status():
    return get_egmof_environment(probe_binary=True, force=True)


@app.post("/api/egmof/config")
def egmof_update_config(req: EgmofConfigRequest, request: Request = None):
    host_header = request.headers.get("host", "") if request is not None else None
    client_host = request.client.host if request is not None and request.client else None
    if not is_egmof_http_config_allowed(host_header, client_host=client_host):
        raise HTTPException(
            status_code=403,
            detail=(
                "当前访问条件不允许通过 HTTP 修改 EGMOF 路径配置。"
                f"如确需启用，请设置环境变量 {ALLOW_REMOTE_EGMOF_CONFIG_ENV}=1。"
            ),
        )
    cfg = req.model_dump()
    errors = validate_egmof_config(cfg)
    if errors:
        raise HTTPException(status_code=400, detail="；".join(f"{k}: {v}" for k, v in errors.items()))
    save_egmof_config(WORKSPACE_DIR, cfg)
    invalidate_egmof_environment_cache()
    return get_egmof_environment(probe_binary=True, force=True)


@app.get("/api/egmof/demo")
def egmof_demo():
    return {"mofs": DEMO_EGMOF_MOFS}


def _parse_egmof_csv_payload(raw_bytes: bytes) -> dict[str, Any]:
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="上传文件为空")
    mofs = parse_egmof_csv(text, max_rows=MAX_EGMOF_MOFS + 1)
    if not mofs:
        raise HTTPException(status_code=400, detail="未能从文件中解析出任何 MOF 序列")
    if len(mofs) > MAX_EGMOF_MOFS:
        raise HTTPException(status_code=400, detail=f"MOF 数量超过单次上限（{MAX_EGMOF_MOFS}）")
    return {"row_count": len(mofs), "mofs": mofs}


@app.post("/api/egmof/parse-mof-csv")
async def egmof_parse_mof_csv(file: UploadFile = File(...)):
    raw_bytes = await _read_upload_limited(file)
    return await asyncio.to_thread(_parse_egmof_csv_payload, raw_bytes)


@app.post("/api/egmof/extract-linkers")
def egmof_extract_linkers(req: EgmofExtractRequest):
    if not req.mofs:
        raise HTTPException(status_code=400, detail="请至少提供一个 MOF 序列")
    if req.capping_mode not in CAPPING_MODES:
        raise HTTPException(status_code=400, detail=f"capping_mode 必须为 {', '.join(CAPPING_MODES)}")

    try:
        extracted = extract_organic_linkers(
            req.mofs,
            capping_mode=req.capping_mode,
            deduplicate=req.deduplicate,
            inspect_fn=inspect_single_molecule,
            max_svg_render=MAX_EGMOF_SVG_RENDER,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    csv_name = None
    if req.save_csv and extracted["linkers"]:
        out_csv = OUTPUTS_DIR / f"egmof_linkers_{req.capping_mode}_{_output_stamp()}.csv"
        _write_egmof_linkers_csv(extracted["linkers"], out_csv)
        csv_name = out_csv.name

    _trim_egmof_payload(extracted, svg_preview_limit=MAX_EGMOF_SVG_RENDER)

    return {
        "ok": True,
        "output_linkers_csv_name": csv_name,
        **extracted,
    }


@app.post("/api/egmof/generate")
def egmof_start_generate(req: EgmofGenerateRequest):
    if req.sampler not in ("ddim", "ddpm"):
        raise HTTPException(status_code=400, detail="sampler 必须为 ddim 或 ddpm")
    if req.device not in ("auto", "cpu", "dml"):
        raise HTTPException(status_code=400, detail="device 必须为 auto、cpu 或 dml")
    if req.capping_mode not in CAPPING_MODES:
        raise HTTPException(status_code=400, detail=f"capping_mode 必须为 {', '.join(CAPPING_MODES)}")

    env_info = get_egmof_environment(probe_binary=False)
    if not env_info["binary_found"] or not env_info["binary_path"]:
        raise HTTPException(
            status_code=400,
            detail="未检测到 egmof-rs 可执行文件，请在面板上方配置 egmof-rs 路径（或先使用示例/导入模式）",
        )
    if not env_info["models_ready"] or not env_info["models_dir"]:
        missing = ", ".join(env_info["missing_model_files"])
        raise HTTPException(
            status_code=400,
            detail=f"EGMOF ONNX 模型目录不完整（缺少: {missing}），请配置 models 目录",
        )

    params = {"target": req.target, "样本数": req.num_samples, "sampler": req.sampler}
    replay = {
        "target": req.target,
        "num_samples": req.num_samples,
        "sampler": req.sampler,
        "steps": req.steps,
        "topk": req.topk,
        "temperature": req.temperature,
        "max_len": req.max_len,
        "wmse_target": req.wmse_target,
        "device": req.device,
        "seed": req.seed,
        "capping_mode": req.capping_mode,
        "deduplicate": req.deduplicate,
        "timeout_sec": req.timeout_sec,
    }
    job_id, cancel_event, ticket = _register_cancellable_job(
        "egmof_generate",
        label=f"生成 {req.num_samples} 个 MOF",
        engine=req.device,
        replay=replay,
        params=params,
        queue=True,
    )
    stamp = _output_stamp(job_id)
    mof_csv = OUTPUTS_DIR / f"egmof_mofs_{stamp}.csv"
    linkers_csv = OUTPUTS_DIR / f"egmof_linkers_{req.capping_mode}_{stamp}.csv"
    cmd = build_egmof_rs_command(
        env_info["binary_path"],
        env_info["models_dir"],
        mof_csv,
        target=req.target,
        num_samples=req.num_samples,
        sampler=req.sampler,
        steps=req.steps,
        topk=req.topk,
        temperature=req.temperature,
        max_len=req.max_len,
        wmse_target=req.wmse_target,
        device=req.device,
        seed=req.seed,
    )

    def worker():
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel_event, ticket):
                return
            started = time.time()
            try:
                _set_job_progress(job_id, "generating", 0, req.num_samples, 0.0)
                if unload_windows_model():
                    append_job_log(job_id, "已卸载本机 ZAO 模型并释放 GPU/MPS 显存，为 egmof-rs 腾出计算资源")
                append_job_log(job_id, f"启动 egmof-rs（超时 {req.timeout_sec} s）: {' '.join(cmd)}")

                stdout_lines: list[str] = []

                def on_line(line: str) -> None:
                    stdout_lines.append(line)
                    _append_job_log_lines(job_id, [line])

                t0 = time.perf_counter()
                rc = run_streaming_process(
                    cmd, timeout_sec=req.timeout_sec, on_line=on_line, cancel_event=cancel_event
                )
                elapsed = time.perf_counter() - t0
                if rc != 0:
                    raise RuntimeError(f"egmof-rs 退出码 {rc}")

                _check_cancelled(cancel_event)
                _set_job_progress(job_id, "extracting", req.num_samples, req.num_samples, 90.0)
                mofs = parse_egmof_csv(mof_csv, max_rows=MAX_EGMOF_MOFS) if mof_csv.is_file() else []
                metrics = parse_egmof_stdout_metrics("\n".join(stdout_lines))
                metrics.setdefault("wall_sec", round(elapsed, 2))
                extracted = extract_organic_linkers(
                    mofs,
                    capping_mode=req.capping_mode,
                    deduplicate=req.deduplicate,
                    inspect_fn=inspect_single_molecule,
                    max_svg_render=MAX_EGMOF_SVG_RENDER,
                )
                linkers_csv_name = None
                if extracted["linkers"]:
                    _write_egmof_linkers_csv(extracted["linkers"], linkers_csv)
                    linkers_csv_name = linkers_csv.name

                _trim_egmof_payload(extracted, svg_preview_limit=MAX_EGMOF_SVG_RENDER)

                _set_job_progress(job_id, "done", req.num_samples, req.num_samples, 100.0)
                append_job_log(
                    job_id,
                    f"完成：有效 MOF {len(mofs)} 个，提取独特有机配体 {extracted['summary']['unique_linkers']} 个（通过 ZAO 校验 {extracted['summary']['zao_eligible_count']} 个）",
                )
                full_result = {
                    "ok": True,
                    "metrics": metrics,
                    "mofs_count": len(mofs),
                    "mof_csv_name": mof_csv.name if mof_csv.is_file() else None,
                    "output_linkers_csv_name": linkers_csv_name,
                    **extracted,
                }
                record_history(
                    job_id,
                    "egmof_generate",
                    "done",
                    engine=req.device,
                    params=params,
                    result=full_result,
                    replay=replay,
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(
                    job_id,
                    "done",
                    result=full_result,
                )
            except ProcessCancelled as exc:
                _discard_job_outputs(job_id, mof_csv, linkers_csv)
                append_job_log(job_id, str(exc))
                _finish_cancelled_job(job_id, str(exc), started_at=started)
            except Exception as exc:
                _discard_job_outputs(job_id, mof_csv, linkers_csv)
                append_job_log(job_id, f"egmof-rs 任务失败：{exc}")
                record_history(
                    job_id,
                    "egmof_generate",
                    "error",
                    engine=req.device,
                    params={"target": req.target, "样本数": req.num_samples},
                    replay=replay,
                    error=str(exc),
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "error", error=str(exc))

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}


@app.post("/api/egmof/build-cif")
def egmof_build_cif(req: EgmofBuildCifRequest):
    if not req.mof_names:
        raise HTTPException(status_code=400, detail="请至少选择一个 MOF")
    if req.opt_engine not in ("mmff", "uff", "xtb"):
        raise HTTPException(status_code=400, detail="opt_engine 必须为 mmff、uff 或 xtb")
    if any(len(name) > MAX_EGMOF_NAME_LEN for name in req.mof_names):
        raise HTTPException(status_code=400, detail=f"MOF 序列长度不能超过 {MAX_EGMOF_NAME_LEN} 个字符")

    env_info = get_egmof_environment(probe_binary=False)
    if not env_info["cif_builder_ready"]:
        raise HTTPException(
            status_code=400,
            detail="未配置独立的 EGMOF Python 环境与仓库路径，无法执行 .cif 晶体组装",
        )

    params = {"MOF 数": len(req.mof_names), "opt_engine": req.opt_engine}
    replay = {
        "mof_names": req.mof_names,
        "opt_engine": req.opt_engine,
        "timeout_sec": req.timeout_sec,
    }
    job_id, cancel_event, ticket = _register_cancellable_job(
        "egmof_cif",
        label=f"组装 {len(req.mof_names)} 个 CIF",
        engine=req.opt_engine,
        replay=replay,
        params=params,
        queue=True,
    )
    zip_path = OUTPUTS_DIR / f"egmof_cifs_{_output_stamp(job_id)}.zip"

    def worker():
        with _job_lock(ticket):
            if not _begin_running_job(job_id, cancel_event, ticket):
                return
            started = time.time()
            try:
                total_mofs = len(req.mof_names)
                completed_mofs = 0

                def on_cif_line(line: str) -> None:
                    nonlocal completed_mofs
                    _append_job_log_lines(job_id, [line])
                    if _is_cif_completion_line(line):
                        completed_mofs = min(total_mofs, completed_mofs + 1)
                        _set_job_progress(job_id, "building_cif", completed_mofs, total_mofs)

                _set_job_progress(job_id, "building_cif", 0, total_mofs, 0.0)
                append_job_log(job_id, f"在隔离 EGMOF 环境中组装 {total_mofs} 个 MOF 晶体 (opt={req.opt_engine})…")
                res = run_isolated_cif_build(
                    env_info["egmof_python_bin"],
                    env_info["egmof_repo_dir"],
                    req.mof_names,
                    zip_path,
                    opt_engine=req.opt_engine,
                    log_cb=on_cif_line,
                    timeout_sec=req.timeout_sec,
                    cancel_event=cancel_event,
                )
                _set_job_progress(job_id, "done", total_mofs, total_mofs, 100.0)
                append_job_log(
                    job_id,
                    f"CIF 组装完成：成功 {res['success_count']}/{res['requested_count']}，打包为 {res['zip_filename']}",
                )
                record_history(
                    job_id,
                    "egmof_cif",
                    "done",
                    engine=req.opt_engine,
                    params=params,
                    result=res,
                    replay=replay,
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "done", result=res)
            except ProcessCancelled as exc:
                _discard_job_outputs(job_id, zip_path)
                append_job_log(job_id, str(exc))
                _finish_cancelled_job(job_id, str(exc), started_at=started)
            except Exception as exc:
                _discard_job_outputs(job_id, zip_path)
                append_job_log(job_id, f"CIF 组装失败：{exc}")
                record_history(
                    job_id,
                    "egmof_cif",
                    "error",
                    engine=req.opt_engine,
                    params=params,
                    replay=replay,
                    error=str(exc),
                    started_at=started,
                    **_extract_provenance(req),
                )
                _finish_job(job_id, "error", error=str(exc))

    _start_job_worker(job_id, worker)
    return {"job_id": job_id}
