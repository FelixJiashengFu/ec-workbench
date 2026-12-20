"""Dependency-free unit tests for backend TTL and mtime caches in app/server.py."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _import_server_with_stubs() -> tuple[types.ModuleType, dict[str, object | None], object | None, bool]:
    """Import ``app.server`` even in bare-Python CI without torch/rdkit/fastapi."""
    saved_server = sys.modules.get("app.server")
    if saved_server is not None:
        return saved_server, {}, saved_server, False

    saved_modules: dict[str, object | None] = {}
    injected_any = False

    def _is_installed(root_pkg: str) -> bool:
        return root_pkg in sys.modules or importlib.util.find_spec(root_pkg) is not None

    def _ensure_mod(name: str, attrs: dict | None = None) -> types.ModuleType:
        nonlocal injected_any
        if name in sys.modules:
            return sys.modules[name]
        if name not in saved_modules:
            saved_modules[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        injected_any = True
        return mod

    # Stub heavy optional dependencies only when genuinely absent.
    if not _is_installed("joblib"):
        _ensure_mod("joblib", {"load": lambda *a, **kw: None, "dump": lambda *a, **kw: None})
    if not _is_installed("numpy"):
        _ensure_mod("numpy", {"ndarray": object, "floating": float, "nan": float("nan")})

    if not _is_installed("torch"):
        torch_cuda = types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
            empty_cache=lambda: None,
        )
        torch_mps = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        _ensure_mod(
            "torch",
            {
                "__version__": "0.0.0-stub",
                "Tensor": type("Tensor", (), {}),
                "version": types.SimpleNamespace(cuda=None),
                "cuda": torch_cuda,
                "mps": torch_mps,
                "backends": types.SimpleNamespace(mps=torch_mps),
            },
        )

    if not _is_installed("zao"):
        _ensure_mod(
            "zao",
            {
                "__version__": "0.0.0-stub",
                "ZAOClassifier": object,
                "ZAORegressor": object,
                "ZAOTransformer": object,
                "scaffold_groups": lambda smiles, **kw: list(range(len(smiles))),
            },
        )
        _ensure_mod("zao.predictors")
        _ensure_mod("zao.predictors.estimator", {"default_features": lambda *a, **kw: []})
        _ensure_mod("zao.preprocess")
        _ensure_mod("zao.preprocess.standardize", {"standardize_smiles": lambda s: s})

    if not _is_installed("rdkit"):
        chem = _ensure_mod("rdkit.Chem", {"MolFromSmiles": lambda s: None})
        _ensure_mod("rdkit.Chem.AllChem")
        _ensure_mod("rdkit.Chem.Descriptors")
        _ensure_mod("rdkit.Chem.rdMolDescriptors")
        draw = _ensure_mod("rdkit.Chem.Draw", {"rdMolDraw2D": types.SimpleNamespace()})
        chem.AllChem = sys.modules["rdkit.Chem.AllChem"]
        chem.Descriptors = sys.modules["rdkit.Chem.Descriptors"]
        chem.rdMolDescriptors = sys.modules["rdkit.Chem.rdMolDescriptors"]
        chem.Draw = draw
        _ensure_mod("rdkit", {"Chem": chem})

    if not _is_installed("sklearn"):
        _ensure_mod("sklearn")
        _ensure_mod(
            "sklearn.metrics",
            {
                "accuracy_score": lambda *a, **kw: 0.0,
                "f1_score": lambda *a, **kw: 0.0,
                "mean_absolute_error": lambda *a, **kw: 0.0,
                "r2_score": lambda *a, **kw: 0.0,
                "root_mean_squared_error": lambda *a, **kw: 0.0,
            },
        )
        _ensure_mod(
            "sklearn.model_selection",
            {"GroupKFold": object, "GroupShuffleSplit": object},
        )

    if not _is_installed("fastapi"):
        class _DummyFastAPI:
            def __init__(self, *a, **kw):
                self.routes = {}

            def add_middleware(self, *a, **kw):
                pass

            def include_router(self, *a, **kw):
                pass

            def mount(self, *a, **kw):
                pass

            def _route(self, method: str, path: str):
                def dec(fn):
                    self.routes[(method, path)] = fn
                    return fn

                return dec

            def get(self, path: str, **kw):
                return self._route("GET", path)

            def post(self, path: str, **kw):
                return self._route("POST", path)

            def patch(self, path: str, **kw):
                return self._route("PATCH", path)

            def delete(self, path: str, **kw):
                return self._route("DELETE", path)

        class _DummyHTTPException(Exception):
            def __init__(self, status_code: int = 500, detail: str = ""):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        _ensure_mod(
            "fastapi",
            {
                "FastAPI": _DummyFastAPI,
                "File": lambda *a, **kw: None,
                "HTTPException": _DummyHTTPException,
                "Request": object,
                "UploadFile": object,
            },
        )
        _ensure_mod("fastapi.responses", {"FileResponse": object, "HTMLResponse": object})
        _ensure_mod("fastapi.staticfiles", {"StaticFiles": lambda *a, **kw: None})
        _ensure_mod("app.decimer", {"router": object()})
        _ensure_mod("app.studio", {"router": object()})

    if not _is_installed("pydantic"):
        class _DummyBaseModel:
            def __init__(self, **kw):
                self.__dict__.update(kw)

            def model_dump(self):
                return dict(self.__dict__)

        _ensure_mod("pydantic", {"BaseModel": _DummyBaseModel, "Field": lambda *a, **kw: None})

    return importlib.import_module("app.server"), saved_modules, saved_server, injected_any


class ServerCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.server,
            cls._saved_modules,
            cls._saved_server,
            cls._injected,
        ) = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        if cls._injected:
            if cls._saved_server is None:
                sys.modules.pop("app.server", None)
            else:
                sys.modules["app.server"] = cls._saved_server
            for name, orig in cls._saved_modules.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

    def setUp(self):
        self.server._system_probe_cache.invalidate()
        with self.server._recent_files_cache_lock:
            self.server._recent_files_cache.clear()
        with self.server._saved_models_cache_lock:
            self.server._saved_models_cache.clear()
            self.server._model_meta_cache.clear()
        with self.server._library_cache_lock:
            self.server._library_cache.clear()
        with self.server._library_index_cache_lock:
            self.server._library_index_cache.clear()
        self.server._clear_verified_model_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.server._system_probe_cache.invalidate()
        with self.server._recent_files_cache_lock:
            self.server._recent_files_cache.clear()
        with self.server._saved_models_cache_lock:
            self.server._saved_models_cache.clear()
            self.server._model_meta_cache.clear()
        with self.server._library_cache_lock:
            self.server._library_cache.clear()
        with self.server._library_index_cache_lock:
            self.server._library_index_cache.clear()
        self.server._clear_verified_model_cache()
        self.tmp.cleanup()

    def test_get_gpu_info_uses_5s_ttl_and_unload_invalidates(self):
        fake_out = "RTX 4090, 1024, 24576, 23552, 42, 5, 550.00\n"
        with mock.patch.object(self.server.subprocess, "check_output", return_value=fake_out) as spy:
            first = self.server.get_gpu_info()
            second = self.server.get_gpu_info()
            self.assertEqual(spy.call_count, 1)
            self.assertTrue(first["available"])
            self.assertEqual(second["name"], "RTX 4090")

            # Explicit unload must bypass/invalidate the GPU cache.
            with mock.patch.object(self.server, "unload_windows_model", return_value=False):
                res = self.server.unload_gpu()
            self.assertTrue(res["ok"])
            self.assertEqual(spy.call_count, 2)

    def test_check_hf_weights_cached_uses_60s_ttl(self):
        hub_root = self.tmp_path / "hf_hub"
        weights_dir = hub_root / "models--syntheticgestalt--zao" / "snapshots" / "abc"
        weights_dir.mkdir(parents=True)
        (weights_dir / "model.safetensors").write_bytes(b"weights")

        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_root)}, clear=False):
            with mock.patch.object(Path, "rglob", autospec=True, wraps=Path.rglob) as spy:
                self.assertTrue(self.server.check_hf_weights_cached())
                self.assertTrue(self.server.check_hf_weights_cached())
                self.assertEqual(spy.call_count, 1)

    def test_egmof_environment_cache_invalidates_on_config_save(self):
        with mock.patch.object(self.server, "WORKSPACE_DIR", self.tmp_path):
            with mock.patch.object(
                self.server,
                "detect_egmof_environment",
                wraps=self.server.detect_egmof_environment,
            ) as spy:
                env1 = self.server.get_egmof_environment(probe_binary=False)
                env2 = self.server.get_egmof_environment(probe_binary=False)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(env1["binary_found"], env2["binary_found"])

                self.server.save_egmof_config(self.tmp_path, {"egmof_rs_bin": "", "models_dir": "", "egmof_repo_dir": "", "egmof_python_bin": ""})
                self.server.invalidate_egmof_environment_cache()
                self.server.get_egmof_environment(probe_binary=False)
                self.assertEqual(spy.call_count, 2)

    def test_list_recent_files_caches_until_folder_changes(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        (out_dir / "a.csv").write_text("x\n", encoding="utf-8")

        first = self.server.list_recent_files(out_dir)
        self.assertEqual([f["name"] for f in first], ["a.csv"])
        with mock.patch.object(self.server.time, "strftime", wraps=self.server.time.strftime) as spy:
            second = self.server.list_recent_files(out_dir)
            self.assertEqual(spy.call_count, 0)
            self.assertEqual(second, first)

            (out_dir / "b.csv").write_text("y\n", encoding="utf-8")
            third = self.server.list_recent_files(out_dir)
            self.assertEqual(spy.call_count, 2)
            self.assertEqual({f["name"] for f in third}, {"a.csv", "b.csv"})

    def test_list_saved_models_does_not_reparse_unchanged_meta_json(self):
        models_dir = self.tmp_path / "models"
        models_dir.mkdir()
        (models_dir / "m1.joblib").write_bytes(b"m1")
        (models_dir / "m1.meta.json").write_text(
            json.dumps({"engine": "windows", "task_type": "regression", "n_samples": 10}),
            encoding="utf-8",
        )

        with mock.patch.object(self.server, "MODELS_DIR", models_dir):
            with mock.patch.object(self.server.json, "loads", wraps=self.server.json.loads) as spy:
                first = self.server.list_saved_models()
                second = self.server.list_saved_models()
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(first[0]["name"], "m1")
                self.assertEqual(second, first)

                # Adding a second model should parse only m2.meta.json, not m1.meta.json again.
                (models_dir / "m2.joblib").write_bytes(b"m2")
                (models_dir / "m2.meta.json").write_text(
                    json.dumps({"engine": "wsl2", "task_type": "classification", "n_samples": 20}),
                    encoding="utf-8",
                )
                third = self.server.list_saved_models()
                self.assertEqual(spy.call_count, 2)
                self.assertEqual({m["name"] for m in third}, {"m1", "m2"})

    @staticmethod
    def _write_fake_index_library(out_dir: Path, stem: str, rows: list[tuple[str, str, int]], mtime: float) -> None:
        """Write a valid v1 .npy header + _index.csv without requiring numpy."""
        npy_path = out_dir / f"{stem}.npy"
        csv_path = out_dir / f"{stem}_index.csv"
        header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({len(rows)}, 4), }}"
        header += " " * (63 - len(header) % 64) + "\n"
        npy_path.write_bytes(
            b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode("latin1") + b"\0" * (len(rows) * 16)
        )
        lines = ["index,name,smiles,ok"]
        for i, (name, smi, ok) in enumerate(rows):
            lines.append(f"{i},{name},{smi},{ok}")
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.utime(npy_path, (mtime, mtime))
        os.utime(csv_path, (mtime, mtime))

    @staticmethod
    def _fake_matrix(n_rows: int, dim: int = 4):
        class _FakeMatrix:
            def __init__(self):
                self.shape = (n_rows, dim)
                self.ndim = 2

            def __getitem__(self, _mask):
                return self

        return _FakeMatrix()

    def test_library_cache_evicts_lru_not_oldest_mtime(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        base = 1_700_000_000.0
        # older_lib has the OLDEST mtime, newer_0..newer_3 have newer mtimes
        self._write_fake_index_library(out_dir, "older_lib", [("A", "CCO", 1), ("B", "CCN", 1)], base + 1.0)
        for j in range(4):
            self._write_fake_index_library(out_dir, f"newer_{j}", [(f"N{j}", "CCC", 1)], base + 100.0 + j * 10.0)

        sim = self.server.sim
        with (
            mock.patch.object(self.server, "OUTPUTS_DIR", out_dir),
            mock.patch.object(sim, "load_matrix", side_effect=lambda p: self._fake_matrix(2 if p.stem == "older_lib" else 1)) as load_spy,
            mock.patch.object(sim, "valid_row_mask", side_effect=lambda m: [True] * m.shape[0]),
            mock.patch.object(sim, "normalize_rows", side_effect=lambda m: m),
        ):
            # Fill cache with 4 newer libraries: [newer_0, newer_1, newer_2, newer_3]
            for j in range(4):
                self.server.get_library(f"newer_{j}")
            self.assertEqual(list(self.server._library_cache.keys()), ["newer_0", "newer_1", "newer_2", "newer_3"])

            # Touch newer_0 so newer_1 becomes the least recently used
            self.server.get_library("newer_0")
            self.assertEqual(list(self.server._library_cache.keys()), ["newer_1", "newer_2", "newer_3", "newer_0"])

            # Load older_lib (oldest mtime): must evict newer_1 (LRU), NOT older_lib!
            self.server.get_library("older_lib")
            self.assertEqual(list(self.server._library_cache.keys()), ["newer_2", "newer_3", "newer_0", "older_lib"])
            self.assertEqual(load_spy.call_count, 5)

            # Subsequent hits on older_lib must NOT reload
            for _ in range(4):
                self.server.get_library("older_lib")
            self.assertEqual(load_spy.call_count, 5)

    def test_library_molecules_browsing_skips_matrix_load_and_avoids_self_eviction(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        base = 1_700_000_000.0
        rows = [(f"Mol_{i}", "CCO", 0 if i % 3 == 0 else 1) for i in range(12)]
        self._write_fake_index_library(out_dir, "old_archive", rows, base + 1.0)
        for j in range(4):
            self._write_fake_index_library(out_dir, f"new_{j}", [(f"N{j}", "CCC", 1)], base + 100.0 + j * 10.0)

        sim = self.server.sim
        with (
            mock.patch.object(self.server, "OUTPUTS_DIR", out_dir),
            mock.patch.object(sim, "load_matrix", side_effect=lambda p: self._fake_matrix(1)) as load_spy,
            mock.patch.object(sim, "valid_row_mask", side_effect=lambda m: [True] * m.shape[0]),
            mock.patch.object(sim, "normalize_rows", side_effect=lambda m: m) as norm_spy,
        ):
            # Occupy all 4 slots of _library_cache with newer libraries
            for j in range(4):
                self.server.get_library(f"new_{j}")
            load_spy.reset_mock()
            norm_spy.reset_mock()

            with mock.patch.object(sim, "read_library_index_with_ok", wraps=sim.read_library_index_with_ok) as read_spy:
                for page in range(5):
                    resp = self.server.library_molecules("old_archive", offset=page * 2, limit=2)
                    self.assertEqual(resp["total"], 12)
                    self.assertEqual(len(resp["molecules"]), 2)
                # 1 cold metadata load, 0 reloads, 0 matrix loads, 0 normalizations
                self.assertEqual(read_spy.call_count, 1)
                self.assertEqual(load_spy.call_count, 0)
                self.assertEqual(norm_spy.call_count, 0)

            # invalidate_system_caches must clear _library_index_cache
            self.assertIn("old_archive", self.server._library_index_cache)
            self.server.invalidate_system_caches()
            self.assertEqual(len(self.server._library_index_cache), 0)

    def test_index_and_full_library_refresh_when_only_older_csv_changes(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        base = 1_700_000_000
        self._write_fake_index_library(out_dir, "paired", [("Old", "CCO", 1)], base)
        os.utime(out_dir / "paired.npy", (base + 100, base + 100))
        sim = self.server.sim
        with (
            mock.patch.object(self.server, "OUTPUTS_DIR", out_dir),
            mock.patch.object(sim, "load_matrix", return_value=self._fake_matrix(1)),
            mock.patch.object(sim, "valid_row_mask", return_value=[True]),
            mock.patch.object(sim, "normalize_rows", side_effect=lambda matrix: matrix),
        ):
            self.assertEqual(self.server.get_library_index("paired")["names"], ["Old"])
            self.assertEqual(self.server.get_library("paired")["names"], ["Old"])
            index_path = out_dir / "paired_index.csv"
            index_path.write_text("index,name,smiles,ok\n0,New,CCN,1\n", encoding="utf-8")
            os.utime(index_path, (base + 1, base + 1))
            self.assertEqual(self.server.get_library_index("paired")["names"], ["New"])
            self.assertEqual(self.server.get_library("paired")["smiles"], ["CCN"])

    def test_cross_cache_reuse_between_index_and_full_library(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        self._write_fake_index_library(out_dir, "shared", [("A", "CCO", 1), ("B", "CCN", 0)], 1_700_000_050.0)

        sim = self.server.sim
        with (
            mock.patch.object(self.server, "OUTPUTS_DIR", out_dir),
            mock.patch.object(sim, "load_matrix", return_value=self._fake_matrix(2)),
            mock.patch.object(sim, "valid_row_mask", return_value=[True, False]),
            mock.patch.object(sim, "normalize_rows", side_effect=lambda m: m),
        ):
            # 1. Warm index cache first -> get_library reuses names/smiles without re-reading CSV
            self.server.get_library_index("shared")
            with mock.patch.object(sim, "read_library_index", wraps=sim.read_library_index) as csv_spy:
                full = self.server.get_library("shared")
                self.assertEqual(csv_spy.call_count, 0)
                self.assertEqual(full["names"], ["A", "B"])

            # 2. Clear index cache -> get_library_index fast-paths from _library_cache without reading CSV
            self.server._library_index_cache.clear()
            with mock.patch.object(sim, "read_library_index_with_ok", wraps=sim.read_library_index_with_ok) as idx_spy:
                meta = self.server.get_library_index("shared")
                self.assertEqual(idx_spy.call_count, 0)
                self.assertEqual(meta["names"], ["A", "B"])
                self.assertEqual(meta["valid_idx"], [0])

    def test_single_flight_deduplicates_concurrent_cold_loads(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        self._write_fake_index_library(out_dir, "concurrent_lib", [("A", "CCO", 1), ("B", "CCN", 1)], 1_700_000_100.0)

        sim = self.server.sim
        orig_read_ok = sim.read_library_index_with_ok
        orig_read = sim.read_library_index
        index_calls = 0
        full_calls = 0
        entered = threading.Event()
        release = threading.Event()

        def slow_read_ok(path):
            nonlocal index_calls
            index_calls += 1
            entered.set()
            release.wait(timeout=5.0)
            return orig_read_ok(path)

        def slow_load_matrix(_path):
            nonlocal full_calls
            full_calls += 1
            entered.set()
            release.wait(timeout=5.0)
            return self._fake_matrix(2)

        with mock.patch.object(self.server, "OUTPUTS_DIR", out_dir):
            # 1. Concurrent get_library_index calls
            results: list[dict] = []
            errors: list[BaseException] = []
            with mock.patch.object(sim, "read_library_index_with_ok", side_effect=slow_read_ok):
                def worker_idx():
                    try:
                        results.append(self.server.get_library_index("concurrent_lib"))
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=worker_idx) for _ in range(5)]
                for t in threads:
                    t.start()
                self.assertTrue(entered.wait(timeout=5.0))
                release.set()
                for t in threads:
                    t.join(timeout=5.0)
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 5)
            self.assertEqual(index_calls, 1)
            self.assertEqual(len(self.server._library_inflight_locks), 0)

            # 2. Concurrent get_library calls
            entered.clear()
            release.clear()
            results.clear()
            with (
                mock.patch.object(sim, "read_library_index", wraps=orig_read),
                mock.patch.object(sim, "load_matrix", side_effect=slow_load_matrix),
                mock.patch.object(sim, "valid_row_mask", return_value=[True, True]),
                mock.patch.object(sim, "normalize_rows", side_effect=lambda m: m),
            ):
                def worker_full():
                    try:
                        results.append(self.server.get_library("concurrent_lib"))
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=worker_full) for _ in range(5)]
                for t in threads:
                    t.start()
                self.assertTrue(entered.wait(timeout=5.0))
                release.set()
                for t in threads:
                    t.join(timeout=5.0)
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 5)
            self.assertEqual(full_calls, 1)
            self.assertEqual(len(self.server._library_inflight_locks), 0)

    def test_get_windows_transformer_ignores_chunk_size_and_updates_in_place(self):
        srv = self.server
        srv.unload_windows_model()
        inits = 0

        class _FakeTransformer:
            def __init__(self, **kwargs):
                nonlocal inits
                inits += 1
                self.chunk_size = kwargs["chunk_size"]
                self.kwargs = kwargs

        try:
            with (
                mock.patch.object(srv, "ZAOTransformer", _FakeTransformer),
                mock.patch.object(srv, "unload_windows_model", wraps=srv.unload_windows_model) as unload_spy,
            ):
                tf1 = srv.get_windows_transformer(10, 128, 2000, 4)
                self.assertEqual(inits, 1)
                self.assertEqual(unload_spy.call_count, 1)
                self.assertEqual(tf1.chunk_size, 2000)

                # Alternating chunk_size (e.g. encode 2000 <-> search 200) must reuse singleton without unloading.
                tf2 = srv.get_windows_transformer(10, 128, 200, 4)
                tf3 = srv.get_windows_transformer(10, 128, 500, 4)
                self.assertIs(tf2, tf1)
                self.assertIs(tf3, tf1)
                self.assertEqual(tf3.chunk_size, 500)
                self.assertEqual(inits, 1)
                self.assertEqual(unload_spy.call_count, 1)

                # Batch size is configurable without evicting the loaded weights.
                tf4 = srv.get_windows_transformer(10, 64, 500, 4)
                self.assertIs(tf4, tf1)
                self.assertEqual(tf4.batch_size, 64)
                self.assertEqual(inits, 1)
                self.assertEqual(unload_spy.call_count, 1)
        finally:
            srv.unload_windows_model()

    def test_verified_model_cache_reuses_and_evicts_lru_at_capacity_two(self):
        from app import model_io

        srv = self.server
        models_dir = self.tmp_path / "models"
        models_dir.mkdir()
        key_path = self.tmp_path / ".zao_model_signing.key"

        paths = []
        for name in ("m1", "m2", "m3"):
            p = models_dir / f"{name}.joblib"
            model_io.save_signed_model(
                {"name": name},
                p,
                key_path=key_path,
                dumper=lambda obj, dst: dst.write_text(json.dumps(obj), encoding="utf-8"),
            )
            paths.append(p)

        load_count = 0

        def _fake_load(path):
            nonlocal load_count
            load_count += 1
            return model_io.load_verified_model(
                path,
                key_path=key_path,
                loader=lambda src: json.loads(src.read_text(encoding="utf-8")),
            )

        with (
            mock.patch.dict(os.environ, {model_io.SIGNING_KEY_ENV: str(key_path)}),
            mock.patch.object(srv, "load_verified_model", side_effect=_fake_load),
        ):
            # Cold load m1, then warm hit m1.
            self.assertEqual(srv._get_cached_verified_model(paths[0]), {"name": "m1"})
            self.assertEqual(srv._get_cached_verified_model(paths[0]), {"name": "m1"})
            self.assertEqual(load_count, 1)

            # Load m2 (cache now [m1, m2]), touch m1 (cache now [m2, m1]), load m3 -> evicts m2.
            self.assertEqual(srv._get_cached_verified_model(paths[1]), {"name": "m2"})
            self.assertEqual(srv._get_cached_verified_model(paths[0]), {"name": "m1"})
            self.assertEqual(srv._get_cached_verified_model(paths[2]), {"name": "m3"})
            self.assertEqual(load_count, 3)

            # m1 and m3 are still cached; m2 must reload.
            self.assertEqual(srv._get_cached_verified_model(paths[0]), {"name": "m1"})
            self.assertEqual(srv._get_cached_verified_model(paths[2]), {"name": "m3"})
            self.assertEqual(load_count, 3)
            self.assertEqual(srv._get_cached_verified_model(paths[1]), {"name": "m2"})
            self.assertEqual(load_count, 4)

    def test_verified_model_cache_detects_tampering_sig_change_and_key_rotation(self):
        from app import model_io

        srv = self.server
        models_dir = self.tmp_path / "models"
        models_dir.mkdir()
        key_path = self.tmp_path / ".zao_model_signing.key"
        model_path = models_dir / "sec.joblib"
        sig_path = model_io.signature_path_for(model_path)

        last_mtime_ns = 0

        def _bump_mtime(*paths: Path):
            nonlocal last_mtime_ns
            max_existing = max((p.stat().st_mtime_ns for p in paths if p.exists()), default=0)
            last_mtime_ns = max(last_mtime_ns, max_existing) + 2_000_000
            for p in paths:
                if p.exists():
                    st = p.stat()
                    os.utime(p, ns=(st.st_atime_ns, last_mtime_ns))

        def _sign_fresh(payload: dict):
            model_io.save_signed_model(
                payload,
                model_path,
                key_path=key_path,
                dumper=lambda obj, dst: dst.write_text(json.dumps(obj), encoding="utf-8"),
            )
            _bump_mtime(model_path, sig_path)

        def _verified_load(path):
            return model_io.load_verified_model(
                path,
                key_path=key_path,
                loader=lambda src: json.loads(src.read_text(encoding="utf-8")),
            )

        with (
            mock.patch.dict(os.environ, {model_io.SIGNING_KEY_ENV: str(key_path)}),
            mock.patch.object(srv, "load_verified_model", side_effect=_verified_load),
        ):
            # 1. Tampering with cached .joblib must miss cache and raise ModelIntegrityError.
            _sign_fresh({"v": 1})
            self.assertEqual(srv._get_cached_verified_model(model_path), {"v": 1})
            model_path.write_text(json.dumps({"v": 999, "tampered": True}), encoding="utf-8")
            with self.assertRaises(model_io.ModelIntegrityError):
                srv._get_cached_verified_model(model_path)

            # 2. Modifying .sig sidecar must miss cache and raise ModelIntegrityError.
            _sign_fresh({"v": 2})
            self.assertEqual(srv._get_cached_verified_model(model_path), {"v": 2})
            bad_digest = ("0" if sig_path.read_text(encoding="utf-8").startswith("1") else "1") * 64 + "\n"
            sig_path.write_text(bad_digest, encoding="utf-8")
            _bump_mtime(sig_path)
            with self.assertRaises(model_io.ModelIntegrityError):
                srv._get_cached_verified_model(model_path)

            # 3. Rotating the signing key must miss cache and raise ModelIntegrityError.
            _sign_fresh({"v": 3})
            self.assertEqual(srv._get_cached_verified_model(model_path), {"v": 3})
            key_path.write_text("f" * 64 + "\n", encoding="utf-8")
            _bump_mtime(key_path)
            with self.assertRaises(model_io.ModelIntegrityError):
                srv._get_cached_verified_model(model_path)

            # 4. Missing model file bypasses cache and raises FileNotFoundError.
            with self.assertRaises(FileNotFoundError):
                srv._get_cached_verified_model(models_dir / "missing.joblib")

    def test_unload_windows_model_and_evict_clear_verified_model_cache(self):
        from app import model_io

        srv = self.server
        models_dir = self.tmp_path / "models"
        models_dir.mkdir()
        key_path = self.tmp_path / ".zao_model_signing.key"
        p1 = models_dir / "a.joblib"
        p2 = models_dir / "b.joblib"
        for p, name in ((p1, "a"), (p2, "b")):
            model_io.save_signed_model(
                {"name": name},
                p,
                key_path=key_path,
                dumper=lambda obj, dst: dst.write_text(json.dumps(obj), encoding="utf-8"),
            )

        with (
            mock.patch.dict(os.environ, {model_io.SIGNING_KEY_ENV: str(key_path)}),
            mock.patch.object(
                srv,
                "load_verified_model",
                side_effect=lambda path: model_io.load_verified_model(
                    path,
                    key_path=key_path,
                    loader=lambda src: json.loads(src.read_text(encoding="utf-8")),
                ),
            ),
        ):
            srv._get_cached_verified_model(p1)
            srv._get_cached_verified_model(p2)
            self.assertEqual(len(srv._verified_model_cache), 2)

            # Targeted eviction removes only p1.
            srv._evict_verified_model_cache(p1)
            self.assertEqual(len(srv._verified_model_cache), 1)
            self.assertEqual(next(iter(srv._verified_model_cache))[0], str(p2.resolve()))

            # unload_windows_model clears remaining cached estimators.
            srv.unload_windows_model()
            self.assertEqual(len(srv._verified_model_cache), 0)

    def test_local_predict_chunk_size_constant_is_256(self):
        self.assertEqual(self.server.LOCAL_PREDICT_CHUNK_SIZE, 256)

    def test_library_smiles_lookup_lazy_cache_reuse_invalidation_and_fallback(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        base = 1_700_000_200.0
        self._write_fake_index_library(
            out_dir,
            "match_lib",
            [("Ethanol", "CCO", 1), ("Benzene", "c1ccccc1", 0), ("Propane", "CCC", 1)],
            base,
        )

        srv = self.server
        sim = srv.sim
        sim._DESCRIBE_CACHE.clear()

        with mock.patch.object(srv, "OUTPUTS_DIR", out_dir):
            # 1. Browse-only get_library_index must NOT eagerly build smiles_lookup.
            entry = srv.get_library_index("match_lib")
            self.assertNotIn("smiles_lookup", entry)

            with mock.patch.object(
                sim,
                "build_library_smiles_lookup",
                wraps=sim.build_library_smiles_lookup,
            ) as build_spy:
                # 2. First match_library call builds lookup once and caches it on the entry.
                req1 = srv.LibraryMatchRequest(smiles=["CCO", "c1ccccc1", "O=C=O"])
                res1 = asyncio.run(srv.match_library("match_lib", req1))
                self.assertEqual(res1["matched"], 1)
                self.assertEqual(res1["invalid_hits"], 1)
                self.assertEqual(build_spy.call_count, 1)
                self.assertIn("smiles_lookup", srv._library_index_cache["match_lib"])

                # 3. Repeated match_library and best_match_library reuse the same cached lookup.
                res2 = asyncio.run(srv.match_library("match_lib", srv.LibraryMatchRequest(smiles=["CCC", "CCO"])))
                self.assertEqual(res2["matched"], 2)
                best = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["CCC", "O=C=O"])))
                self.assertEqual(best["library"], "match_lib")
                self.assertEqual(best["matched"], 1)
                self.assertEqual(build_spy.call_count, 1)

                # 4. Replacing the CSV file invalidates the stamp and rebuilds smiles_lookup.
                csv_path = out_dir / "match_lib_index.csv"
                csv_path.write_text(
                    "index,name,smiles,ok\n0,Methanol,CO,1\n1,Benzene,c1ccccc1,1\n2,Propane,CCC,1\n",
                    encoding="utf-8",
                )
                os.utime(csv_path, (base + 5.0, base + 5.0))
                res3 = asyncio.run(srv.match_library("match_lib", srv.LibraryMatchRequest(smiles=["CO", "CCO"])))
                self.assertEqual(res3["matched"], 1)
                self.assertEqual(build_spy.call_count, 2)

                # 5. invalidate_system_caches clears _library_index_cache and forces a rebuild.
                srv.invalidate_system_caches()
                self.assertEqual(len(srv._library_index_cache), 0)
                res4 = asyncio.run(srv.match_library("match_lib", srv.LibraryMatchRequest(smiles=["CO"])))
                self.assertEqual(res4["matched"], 1)
                self.assertEqual(build_spy.call_count, 3)

                # 6. Entries without valid_mask fall back to valid_idx and cache smiles_lookup.
                mock_entry = {
                    "names": ["A", "B"],
                    "smiles": ["C", "CC"],
                    "valid_idx": [0],
                    "dim": 4,
                }
                info_a = srv._match_library_entry("mock_lib", mock_entry, ["C", "CC"])
                self.assertEqual(info_a["matched"], 1)
                self.assertEqual(info_a["invalid_hits"], 1)
                self.assertIn("smiles_lookup", mock_entry)
                self.assertEqual(build_spy.call_count, 4)
                info_b = srv._match_library_entry("mock_lib", mock_entry, ["C"])
                self.assertEqual(info_b["matched"], 1)
                self.assertEqual(build_spy.call_count, 4)

    def test_single_flight_deduplicates_concurrent_smiles_lookup_builds(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        self._write_fake_index_library(
            out_dir,
            "concurrent_match",
            [("A", "CCO", 1), ("B", "CCN", 1)],
            1_700_000_300.0,
        )

        srv = self.server
        sim = srv.sim
        orig_build = sim.build_library_smiles_lookup
        build_calls = 0
        entered = threading.Event()
        release = threading.Event()

        def slow_build(lib_smiles, valid_mask):
            nonlocal build_calls
            build_calls += 1
            entered.set()
            release.wait(timeout=5.0)
            return orig_build(lib_smiles, valid_mask)

        results: list[dict] = []
        errors: list[BaseException] = []
        with mock.patch.object(srv, "OUTPUTS_DIR", out_dir):
            # Pre-warm metadata so all threads contend specifically on smiles_lookup build.
            srv.get_library_index("concurrent_match")
            with mock.patch.object(sim, "build_library_smiles_lookup", side_effect=slow_build):
                def worker():
                    try:
                        results.append(
                            asyncio.run(srv.match_library("concurrent_match", srv.LibraryMatchRequest(smiles=["CCO"])))
                        )
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=worker) for _ in range(5)]
                for t in threads:
                    t.start()
                self.assertTrue(entered.wait(timeout=5.0))
                release.set()
                for t in threads:
                    t.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r["matched"] == 1 for r in results))
        self.assertEqual(build_calls, 1)
        self.assertEqual(len(srv._library_inflight_locks), 0)

    def test_best_match_and_outputs_exclude_libraries_skip_orphan_csv_scans(self):
        out_dir = self.tmp_path / "outputs_scoped_orphans"
        out_dir.mkdir()
        base = 1_700_000_500.0
        self._write_fake_index_library(
            out_dir,
            "saved_lib",
            [("Ethanol", "CCO", 1), ("Propane", "CCC", 1)],
            base,
        )
        # Orphaned library CSV (no matching .npy) + regular non-library CSV
        (out_dir / "orphan_only.csv").write_text(
            "name,smiles,zao0,zao1\nA,CCO,0.1,0.2\n",
            encoding="utf-8",
        )
        (out_dir / "custom_report.csv").write_text(
            "name,smiles,score\nA,CCO,0.9\n",
            encoding="utf-8",
        )

        srv = self.server
        sim = srv.sim
        sim.clear_library_description_cache()

        with mock.patch.object(srv, "OUTPUTS_DIR", out_dir):
            with mock.patch.object(
                sim,
                "describe_orphaned_library_csv",
                wraps=sim.describe_orphaned_library_csv,
            ) as orphan_spy:
                # 1. best_match_library must not scan orphaned/non-library CSVs
                best = srv.best_match_library(srv.LibraryMatchRequest(smiles=["CCO"]))
                self.assertEqual(best["library"], "saved_lib")
                self.assertEqual(best["matched"], 1)
                self.assertEqual(orphan_spy.call_count, 0)

                # 2. list_outputs_paginated(exclude_libraries=True) must not scan orphans,
                #    excludes .npy-backed library files, and keeps orphaned CSVs visible.
                page = srv.list_outputs_paginated(exclude_libraries=True, limit=50)
                names = {f["name"] for f in page["files"]}
                self.assertNotIn("saved_lib.npy", names)
                self.assertNotIn("saved_lib_index.csv", names)
                self.assertIn("orphan_only.csv", names)
                self.assertIn("custom_report.csv", names)
                self.assertEqual(orphan_spy.call_count, 0)

                # 3. list_libraries still scans and reports orphaned library CSVs
                libs = srv.list_libraries()
                stems = {it["stem"]: it for it in libs["libraries"]}
                self.assertIn("saved_lib", stems)
                self.assertIn("orphan_only", stems)
                self.assertEqual(stems["orphan_only"]["health"], "orphaned_csv")
                self.assertGreater(orphan_spy.call_count, 0)


if __name__ == "__main__":
    unittest.main()
