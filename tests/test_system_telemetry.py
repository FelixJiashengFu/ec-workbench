"""Unit tests for GET /api/system/telemetry and single-pass directory listing.

Runs with the Python standard library alone (stubbing heavy runtime imports
when absent) so the dependency-free CI gate always exercises these checks.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _stub_missing_server_deps() -> tuple[dict[str, object | None], bool]:
    """Install minimal stubs for missing heavy dependencies before importing app.server."""
    saved: dict[str, object | None] = {}
    injected_any = False

    def put(name: str, mod: types.ModuleType) -> None:
        nonlocal injected_any
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
        injected_any = True

    def missing(top: str) -> bool:
        return top not in sys.modules and importlib.util.find_spec(top) is None

    if missing("joblib"):
        put("joblib", types.ModuleType("joblib"))

    if missing("numpy"):
        np_mod = types.ModuleType("numpy")
        np_mod.ndarray = object
        put("numpy", np_mod)

    if missing("torch"):
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = type("Tensor", (), {})  # SciPy probes this when Torch is already imported.
        torch_mod.__version__ = "0.0-test"
        torch_mod.version = types.SimpleNamespace(cuda=None)
        torch_mod.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
            empty_cache=lambda: None,
        )
        torch_mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        put("torch", torch_mod)

    if missing("zao"):
        zao_mod = types.ModuleType("zao")
        zao_mod.__version__ = "0.0-test"
        zao_mod.ZAOClassifier = object
        zao_mod.ZAORegressor = object
        zao_mod.ZAOTransformer = object
        zao_mod.scaffold_groups = lambda smiles: []
        predictors = types.ModuleType("zao.predictors")
        estimator = types.ModuleType("zao.predictors.estimator")
        estimator.default_features = lambda *a, **k: []
        preprocess = types.ModuleType("zao.preprocess")
        standardize = types.ModuleType("zao.preprocess.standardize")
        standardize.standardize_smiles = lambda s: s
        put("zao", zao_mod)
        put("zao.predictors", predictors)
        put("zao.predictors.estimator", estimator)
        put("zao.preprocess", preprocess)
        put("zao.preprocess.standardize", standardize)

    if missing("rdkit"):
        rdkit = types.ModuleType("rdkit")
        rdkit.Chem = types.ModuleType("rdkit.Chem")
        rdkit.Chem.AllChem = object
        rdkit.Chem.Descriptors = object
        rdkit.Chem.rdMolDescriptors = object
        draw = types.ModuleType("rdkit.Chem.Draw")
        draw.rdMolDraw2D = object
        put("rdkit", rdkit)
        put("rdkit.Chem", rdkit.Chem)
        put("rdkit.Chem.Draw", draw)

    if missing("sklearn"):
        sklearn = types.ModuleType("sklearn")
        metrics = types.ModuleType("sklearn.metrics")
        for attr in ("accuracy_score", "f1_score", "mean_absolute_error", "r2_score", "root_mean_squared_error"):
            setattr(metrics, attr, lambda *a, **k: 0.0)
        ms = types.ModuleType("sklearn.model_selection")
        ms.GroupKFold = object
        ms.GroupShuffleSplit = object
        put("sklearn", sklearn)
        put("sklearn.metrics", metrics)
        put("sklearn.model_selection", ms)

    if missing("pydantic"):
        pydantic = types.ModuleType("pydantic")
        pydantic.BaseModel = type("BaseModel", (), {})
        pydantic.Field = lambda *a, **k: None
        put("pydantic", pydantic)

    if missing("fastapi"):
        fastapi = types.ModuleType("fastapi")

        class _FakeFastAPI:
            def __init__(self, *a, **k):
                self.routes = {}

            def add_middleware(self, *a, **k):
                pass

            def include_router(self, *a, **k):
                pass

            def mount(self, *a, **k):
                pass

            def _route(self, method: str, path: str):
                def dec(fn):
                    self.routes[(method, path)] = fn
                    return fn

                return dec

            def get(self, path: str, **k):
                return self._route("GET", path)

            def post(self, path: str, **k):
                return self._route("POST", path)

            def patch(self, path: str, **k):
                return self._route("PATCH", path)

            def delete(self, path: str, **k):
                return self._route("DELETE", path)

        fastapi.FastAPI = _FakeFastAPI
        fastapi.File = lambda *a, **k: None
        fastapi.HTTPException = Exception
        fastapi.Request = object
        fastapi.UploadFile = object
        responses = types.ModuleType("fastapi.responses")
        responses.FileResponse = object
        responses.HTMLResponse = object
        responses.StreamingResponse = object
        staticfiles = types.ModuleType("fastapi.staticfiles")
        staticfiles.StaticFiles = lambda *a, **k: None
        put("fastapi", fastapi)
        put("fastapi.responses", responses)
        put("fastapi.staticfiles", staticfiles)
        decimer = types.ModuleType("app.decimer")
        decimer.router = object()
        put("app.decimer", decimer)
        studio = types.ModuleType("app.studio")
        studio.router = object()
        put("app.studio", studio)

    return saved, injected_any


class _CountingDirEntry:
    """Wrapper around os.DirEntry that counts stat() invocations."""

    def __init__(self, real_entry: os.DirEntry, counter: dict[str, int]):
        self._entry = real_entry
        self._counter = counter

    @property
    def name(self) -> str:
        return self._entry.name

    @property
    def path(self) -> str:
        return self._entry.path

    def is_file(self, follow_symlinks: bool = True) -> bool:
        return self._entry.is_file(follow_symlinks=follow_symlinks)

    def stat(self, follow_symlinks: bool = True) -> os.stat_result:
        self._counter[self._entry.name] = self._counter.get(self._entry.name, 0) + 1
        return self._entry.stat(follow_symlinks=follow_symlinks)


class SystemTelemetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_server = sys.modules.get("app.server")
        cls._saved_modules, cls._injected = _stub_missing_server_deps()
        cls._fastapi_stubbed = "fastapi" in cls._saved_modules
        if "app.server" in sys.modules:
            cls.server = sys.modules["app.server"]
        else:
            cls.server = importlib.import_module("app.server")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._injected:
            app_pkg = sys.modules.get("app")
            if cls._saved_server is None:
                sys.modules.pop("app.server", None)
                if app_pkg is not None and hasattr(app_pkg, "server"):
                    delattr(app_pkg, "server")
            else:
                sys.modules["app.server"] = cls._saved_server
                if app_pkg is not None:
                    setattr(app_pkg, "server", cls._saved_server)
            for name, orig in cls._saved_modules.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

    def setUp(self) -> None:
        self.server.invalidate_egmof_environment_cache()

    def tearDown(self) -> None:
        self.server.invalidate_egmof_environment_cache()

    def test_telemetry_returns_live_fields_without_heavy_probes(self):
        gpu_payload = {
            "available": True,
            "name": "Test GPU",
            "vram_used_mib": 1024,
            "vram_total_mib": 8192,
            "vram_free_mib": 7168,
            "temp_c": 52,
            "util_percent": 15,
            "driver": "555.00",
        }
        ram_payload = {"total_gb": 32.0, "avail_gb": 20.5, "used_percent": 35.9}

        with (
            mock.patch.object(self.server, "get_gpu_info", return_value=gpu_payload) as m_gpu,
            mock.patch.object(self.server, "get_ram_info", return_value=ram_payload) as m_ram,
            mock.patch.object(self.server, "list_saved_models", side_effect=AssertionError("must not call")) as m_models,
            mock.patch.object(self.server, "list_recent_files", side_effect=AssertionError("must not call")) as m_files,
            mock.patch.object(self.server, "check_hf_weights_cached", side_effect=AssertionError("must not call")) as m_hf,
            mock.patch.object(self.server, "check_wsl_status", side_effect=AssertionError("must not call")) as m_wsl,
            mock.patch.object(self.server, "detect_egmof_environment", side_effect=AssertionError("must not call")) as m_egmof,
            mock.patch.object(self.server, "_win_transformer", None),
        ):
            payload = self.server.system_telemetry()

        self.assertEqual(
            payload,
            {
                "gpu": gpu_payload,
                "ram": ram_payload,
                "windows": {"model_loaded": False},
            },
        )
        m_gpu.assert_called_once()
        m_ram.assert_called_once()
        m_models.assert_not_called()
        m_files.assert_not_called()
        m_hf.assert_not_called()
        m_wsl.assert_not_called()
        m_egmof.assert_not_called()

    def test_telemetry_reflects_loaded_model_state(self):
        fake_transformer = types.SimpleNamespace(_model=object())
        with (
            mock.patch.object(self.server, "get_gpu_info", return_value={"available": False}),
            mock.patch.object(self.server, "get_ram_info", return_value={"total_gb": 16.0, "avail_gb": 8.0, "used_percent": 50.0}),
            mock.patch.object(self.server, "_win_transformer", fake_transformer),
        ):
            payload = self.server.system_telemetry()
        self.assertTrue(payload["windows"]["model_loaded"])

    def test_telemetry_route_registered_and_callable_via_asgi(self):
        if self._fastapi_stubbed or not callable(self.server.app):
            self.assertIn(("GET", "/api/system/telemetry"), self.server.app.routes)
            return

        sent: list[dict] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            sent.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/system/telemetry",
            "raw_path": b"/api/system/telemetry",
            "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8765")],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8765),
        }

        with (
            mock.patch.object(self.server, "get_gpu_info", return_value={"available": False}),
            mock.patch.object(self.server, "get_ram_info", return_value={"total_gb": 16.0, "avail_gb": 10.0, "used_percent": 37.5}),
            mock.patch.object(self.server, "list_saved_models", side_effect=AssertionError("must not call")),
            mock.patch.object(self.server, "list_recent_files", side_effect=AssertionError("must not call")),
            mock.patch.object(self.server, "check_hf_weights_cached", side_effect=AssertionError("must not call")),
            mock.patch.object(self.server, "detect_egmof_environment", side_effect=AssertionError("must not call")),
            mock.patch.object(self.server, "_win_transformer", None),
        ):
            asyncio.run(self.server.app(scope, receive, send))

        start = next(m for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        self.assertEqual(start["status"], 200)
        parsed = json.loads(body.decode("utf-8"))
        self.assertEqual(set(parsed.keys()), {"gpu", "ram", "windows"})
        self.assertEqual(parsed["windows"], {"model_loaded": False})

    def test_system_status_preserves_full_schema_and_refresh_wsl(self):
        with (
            mock.patch.object(self.server, "get_gpu_info", return_value={"available": False}),
            mock.patch.object(self.server, "get_ram_info", return_value={"total_gb": 16.0, "avail_gb": 9.0, "used_percent": 43.8}),
            mock.patch.object(self.server, "check_hf_weights_cached", return_value=True),
            mock.patch.object(self.server, "check_wsl_status", return_value={"available": False}) as m_wsl,
            mock.patch.object(self.server, "detect_egmof_environment", return_value={"binary_found": False}),
            mock.patch.object(self.server, "list_recent_files", return_value=[]),
            mock.patch.object(self.server, "list_saved_models", return_value=[]),
        ):
            payload = self.server.system_status(refresh_wsl=True)

        m_wsl.assert_called_once_with(force=True)
        self.assertEqual(
            set(payload.keys()),
            {
                "workbench_version", "platform", "gpu", "ram", "hardware_profile",
                "windows", "wsl2", "egmof", "outputs", "models",
            },
        )
        self.assertEqual(payload["workbench_version"], self.server.workbench_version)
        self.assertEqual(payload["windows"]["zao"], self.server.zao_pkg.__version__)
        self.assertEqual(
            set(payload["windows"].keys()),
            {"torch", "cuda", "cuda_available", "zao", "model_loaded", "weights_cached"},
        )

    def test_list_recent_files_stats_once_per_file_and_sorts_desc(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "._hidden.csv").write_text("skip", encoding="utf-8")
            (folder / "model.meta.json").write_text("{}", encoding="utf-8")
            (folder / "model.joblib.sig").write_text("sig", encoding="utf-8")
            (folder / "subdir").mkdir()

            files = []
            for idx in range(4):
                p = folder / f"out_{idx}.csv"
                p.write_bytes(b"x" * (1024 * (idx + 1)))
                os.utime(p, (1700000000 + idx * 10, 1700000000 + idx * 10))
                files.append(p)

            stat_counts: dict[str, int] = {}
            real_scandir = os.scandir

            class _ScandirCtx:
                def __init__(self, path):
                    self._cm = real_scandir(path)

                def __enter__(self):
                    return (_CountingDirEntry(e, stat_counts) for e in self._cm.__enter__())

                def __exit__(self, *args):
                    return self._cm.__exit__(*args)

            with mock.patch.object(os, "scandir", side_effect=lambda p: _ScandirCtx(p)):
                items = self.server.list_recent_files(folder, limit=3)

            self.assertEqual([i["name"] for i in items], ["out_3.csv", "out_2.csv", "out_1.csv"])
            self.assertEqual(items[0]["size_kb"], 4.0)
            self.assertNotIn("._hidden.csv", stat_counts)
            self.assertNotIn("model.meta.json", stat_counts)
            self.assertNotIn("model.joblib.sig", stat_counts)
            for name, count in stat_counts.items():
                self.assertEqual(count, 1, f"expected single stat() for {name}, got {count}")

    def test_list_saved_models_stats_once_per_model_and_reads_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            (models_dir / "._ignored.joblib").write_bytes(b"ignore")
            (models_dir / "readme.txt").write_text("ignore", encoding="utf-8")

            m1 = models_dir / "alpha.joblib"
            m1.write_bytes(b"a" * 2048)
            os.utime(m1, (1700000100, 1700000100))
            (models_dir / "alpha.meta.json").write_text(
                json.dumps({"engine": "wsl2", "task_type": "classification", "metrics": {"f1": 0.91}}),
                encoding="utf-8",
            )

            m2 = models_dir / "beta.joblib"
            m2.write_bytes(b"b" * 1024)
            os.utime(m2, (1700000200, 1700000200))

            stat_counts: dict[str, int] = {}
            real_scandir = os.scandir

            class _ScandirCtx:
                def __init__(self, path):
                    self._cm = real_scandir(path)

                def __enter__(self):
                    return (_CountingDirEntry(e, stat_counts) for e in self._cm.__enter__())

                def __exit__(self, *args):
                    return self._cm.__exit__(*args)

            with (
                mock.patch.object(self.server, "MODELS_DIR", models_dir),
                mock.patch.object(os, "scandir", side_effect=lambda p: _ScandirCtx(p)),
            ):
                models = self.server.list_saved_models()

            self.assertEqual([m["name"] for m in models], ["beta", "alpha"])
            self.assertEqual(models[0]["size_kb"], 1.0)
            self.assertEqual(models[1]["engine"], "wsl2")
            self.assertEqual(models[1]["metrics"], {"f1": 0.91})
            self.assertEqual(stat_counts, {"alpha.joblib": 1, "beta.joblib": 1})

    def test_list_saved_models_omits_training_scaffolds_but_preserves_generic_scaffold_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            m_with_meta = models_dir / "with_meta.joblib"
            m_with_meta.write_bytes(b"a" * 1024)
            os.utime(m_with_meta, (1700000100, 1700000100))
            (models_dir / "with_meta.meta.json").write_text(
                json.dumps(
                    {
                        "engine": "windows",
                        "task_type": "regression",
                        "generic_scaffold_count": 3,
                        "training_scaffolds": ["C1CCCCC1", "c1ccccc1", "C1CCNCC1"],
                    }
                ),
                encoding="utf-8",
            )

            m_no_meta = models_dir / "no_meta.joblib"
            m_no_meta.write_bytes(b"b" * 1024)
            os.utime(m_no_meta, (1700000200, 1700000200))

            with mock.patch.object(self.server, "MODELS_DIR", models_dir):
                models = self.server.list_saved_models()

            by_name = {m["name"]: m for m in models}
            self.assertNotIn("training_scaffolds", by_name["with_meta"])
            self.assertEqual(by_name["with_meta"]["generic_scaffold_count"], 3)
            self.assertNotIn("training_scaffolds", by_name["no_meta"])
            self.assertIsNone(by_name["no_meta"]["generic_scaffold_count"])

    def test_read_model_meta_cached_and_applicability_still_read_training_scaffolds(self):
        from app.advisor import assess_predict_applicability

        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "domain_model.meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "generic_scaffold_count": 2,
                        "training_scaffolds": ["S1", "S2"],
                        "mw_min": 110.0,
                        "mw_max": 420.0,
                    }
                ),
                encoding="utf-8",
            )

            meta = self.server._read_model_meta_cached(meta_path, meta_path.stat())
            self.assertEqual(meta.get("training_scaffolds"), ["S1", "S2"])
            self.assertEqual(meta.get("generic_scaffold_count"), 2)

            applicability = assess_predict_applicability(
                {"evaluated_rows": 3, "eligible_count": 3},
                model_meta=meta,
                query_scaffolds=["S1", "S3", "S4"],
            )
            self.assertTrue(applicability["has_domain_meta"])
            self.assertEqual(applicability["novel_scaffold_molecules"], 2)
            self.assertEqual(applicability["novel_scaffold_unique"], 2)
            self.assertIn("novel_scaffolds", applicability["warnings"])


if __name__ == "__main__":
    unittest.main()
