"""Bare-Python unit tests for modularized server helpers, caches, middleware, doctor assets, and branch pruner."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from app import asset_ops, presets, system_probes
from scripts import doctor, prune_merged_branches


def _import_server_with_stubs(*, include_starlette_gzip: bool = False):
    """Import ``app.server`` with minimal bare-Python stubs, mirroring ``tests/test_server_caches.py``."""
    installed: dict[str, types.ModuleType] = {}

    def _stub(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        installed[name] = mod
        return mod

    class _FakeHTTPException(Exception):
        def __init__(self, status_code: int = 400, detail: str = ""):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class _FakeFastAPI:
        def __init__(self, *args, **kwargs):
            self.middlewares: list[tuple[object, dict]] = []

        def add_middleware(self, cls, **kwargs):
            self.middlewares.append((cls, kwargs))

        def include_router(self, *args, **kwargs):
            pass

        def mount(self, *args, **kwargs):
            pass

        def _dec(self, *args, **kwargs):
            return lambda fn: fn

        get = post = put = patch = delete = _dec

    class _FakeBaseModel:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeAPIRouter:
        def _dec(self, *args, **kwargs):
            return lambda fn: fn

        get = post = put = patch = delete = _dec

    class _FakeGZipMiddleware:
        pass

    _stub("numpy", ndarray=object, asarray=lambda x, **kw: x, float32=float)
    _stub("torch", cuda=types.SimpleNamespace(is_available=lambda: False), backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)))
    _stub(
        "zao",
        __version__="0.0-stub",
        ZAOClassifier=object,
        ZAORegressor=object,
        ZAOTransformer=object,
        scaffold_groups=lambda x: x,
    )
    _stub("zao.predictors", __path__=[])
    _stub("zao.predictors.estimator", default_features=lambda: [])
    _stub("zao.preprocess", __path__=[])
    _stub("zao.preprocess.standardize", standardize_smiles=lambda s: s)
    _stub(
        "fastapi",
        APIRouter=_FakeAPIRouter,
        FastAPI=_FakeFastAPI,
        File=lambda *a, **k: None,
        HTTPException=_FakeHTTPException,
        Request=object,
        UploadFile=object,
    )
    _stub("app.decimer", router=object())
    _stub("app.studio", router=object())
    _stub("fastapi.responses", FileResponse=object, HTMLResponse=object, JSONResponse=object, StreamingResponse=object)
    _stub("fastapi.staticfiles", StaticFiles=lambda *a, **k: object())
    _stub("pydantic", BaseModel=_FakeBaseModel, Field=lambda *a, **k: k.get("default"))
    _stub("rdkit", Chem=types.SimpleNamespace(MolFromSmiles=lambda s: None))
    _stub(
        "rdkit.Chem",
        AllChem=object,
        Descriptors=object,
        rdMolDescriptors=object,
    )
    _stub("rdkit.Chem.Draw", rdMolDraw2D=object)
    _stub("sklearn", __path__=[])
    _stub(
        "sklearn.metrics",
        accuracy_score=lambda *a, **k: 0.0,
        f1_score=lambda *a, **k: 0.0,
        mean_absolute_error=lambda *a, **k: 0.0,
        r2_score=lambda *a, **k: 0.0,
        root_mean_squared_error=lambda *a, **k: 0.0,
    )
    _stub(
        "sklearn.model_selection",
        GroupKFold=object,
        GroupShuffleSplit=object,
        StratifiedGroupKFold=object,
    )

    if include_starlette_gzip:
        _stub("starlette", __path__=[])
        _stub("starlette.middleware", __path__=[])
        _stub("starlette.middleware.gzip", GZipMiddleware=_FakeGZipMiddleware)

    saved: dict[str, types.ModuleType | None] = {}
    targets = list(
        dict.fromkeys(list(installed.keys()) + ["app.server", "app.schemas", "app.decimer", "app.studio"])
    )
    for name in targets:
        saved[name] = sys.modules.get(name)

    app_pkg = sys.modules.get("app")
    saved_app_attrs = dict(app_pkg.__dict__) if app_pkg is not None else None
    before_modules = set(sys.modules)

    for name in targets:
        sys.modules.pop(name, None)
    if app_pkg is not None:
        for name in targets:
            if name.startswith("app.") and "." not in name[4:]:
                attr = name[4:]
                if hasattr(app_pkg, attr):
                    delattr(app_pkg, attr)

    for name, mod in installed.items():
        sys.modules[name] = mod

    try:
        server = importlib.import_module("app.server")
        return server, _FakeGZipMiddleware
    finally:
        for name in list(sys.modules):
            if name.startswith("app.") and name not in before_modules:
                sys.modules.pop(name, None)
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        if app_pkg is not None and saved_app_attrs is not None:
            for key in list(app_pkg.__dict__):
                if key not in saved_app_attrs:
                    delattr(app_pkg, key)
            for key, val in saved_app_attrs.items():
                if app_pkg.__dict__.get(key) is not val:
                    setattr(app_pkg, key, val)


class TestPresetsModule(unittest.TestCase):
    def test_presets_non_empty_and_well_formed(self):
        self.assertIn("classic_drugs", presets.ENCODE_PRESETS)
        self.assertIn("kinase_inhibitors", presets.ENCODE_PRESETS)
        self.assertGreaterEqual(len(presets.ENCODE_PRESETS["classic_drugs"]["items"]), 5)
        self.assertGreaterEqual(len(presets.TRAIN_DEMO_ESOL), 20)
        self.assertGreaterEqual(len(presets.SCAFFOLD_PRESET), 10)
        for row in presets.TRAIN_DEMO_ESOL:
            self.assertIn("smiles", row)
            self.assertIn("logS", row)
            self.assertTrue(row["smiles"])


class TestSystemProbesModule(unittest.TestCase):
    def test_env_positive_int(self):
        key = "ZAO_TEST_OPT_POSITIVE_INT"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(key, None)
            self.assertEqual(system_probes.env_positive_int(key, 42), 42)
            os.environ[key] = "128"
            self.assertEqual(system_probes.env_positive_int(key, 42), 128)
            os.environ[key] = "0"
            self.assertEqual(system_probes.env_positive_int(key, 42), 42)
            os.environ[key] = "-5"
            self.assertEqual(system_probes.env_positive_int(key, 42), 42)
            os.environ[key] = "not-a-number"
            self.assertEqual(system_probes.env_positive_int(key, 42), 42)

    def test_safe_filename(self):
        self.assertEqual(system_probes.safe_filename("  hello world!.csv "), "hello_world_.csv")
        self.assertEqual(system_probes.safe_filename("..."), "zao_output")
        self.assertEqual(system_probes.safe_filename("分子_模型-1"), "分子_模型-1")

    def test_ttl_cache_lifecycle(self):
        cache = system_probes.TTLCache()
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            return {"count": calls["n"]}

        first = cache.get_or_set(("probe", "a"), 60.0, loader)
        second = cache.get_or_set(("probe", "a"), 60.0, loader)
        self.assertEqual(first, {"count": 1})
        self.assertEqual(second, {"count": 1})
        self.assertEqual(calls["n"], 1)

        forced = cache.get_or_set(("probe", "a"), 60.0, loader, force=True)
        self.assertEqual(forced, {"count": 2})
        self.assertEqual(calls["n"], 2)

        cache.invalidate(("probe", "a"))
        after_inv = cache.get_or_set(("probe", "a"), 60.0, loader)
        self.assertEqual(after_inv, {"count": 3})

        cache.get_or_set(("other", "b"), 60.0, loader)
        cache.invalidate_prefix("probe")
        self.assertEqual(cache.get_or_set(("other", "b"), 60.0, loader), {"count": 4})
        self.assertEqual(cache.get_or_set(("probe", "a"), 60.0, loader), {"count": 5})

    def test_annotate_svg_label(self):
        raw = '<svg viewBox="0 0 100 100" role="presentation" aria-label="old"><title>Old</title><rect/></svg>'
        annotated = system_probes.annotate_svg_label(raw, 'Aspirin <2D> & "Test"')
        self.assertIn('role="img"', annotated)
        self.assertIn('aria-label="Aspirin &lt;2D&gt; &amp; &quot;Test&quot;"', annotated)
        self.assertIn("<title>Aspirin &lt;2D&gt; &amp; &quot;Test&quot;</title>", annotated)
        self.assertNotIn("old", annotated)
        self.assertEqual(system_probes.annotate_svg_label(raw, ""), raw)


class TestAssetOpsModule(unittest.TestCase):
    def test_validate_asset_stem_and_containment(self):
        self.assertEqual(
            asset_ops.validate_asset_stem("demo_model.joblib", kind="模型", strip_suffixes=(".joblib",)),
            "demo_model",
        )
        for bad in ("", "../escape", "a/b", "a\\b", ".hidden", "foo\x00bar"):
            with self.assertRaises(asset_ops.AssetOpError) as ctx:
                asset_ops.validate_asset_stem(bad, kind="模型")
            self.assertEqual(ctx.exception.status_code, 400)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            child = base / "ok.joblib"
            self.assertEqual(asset_ops.ensure_contained(child, base, kind="模型"), child.resolve())
            with self.assertRaises(asset_ops.AssetOpError):
                asset_ops.ensure_contained(base, base, kind="模型")
            with self.assertRaises(asset_ops.AssetOpError):
                asset_ops.ensure_contained(base.parent / "outside.joblib", base, kind="模型")

    def test_atomic_rename_and_delete_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.txt"
            b = root / "b.txt"
            a.write_text("alpha", encoding="utf-8")
            b.write_text("beta", encoding="utf-8")

            # Force second rename to fail -> first rename must roll back
            real_rename = Path.rename
            calls = {"n": 0}

            def flaky_rename(self_path, target):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated rename failure")
                return real_rename(self_path, target)

            with mock.patch.object(Path, "rename", flaky_rename):
                with self.assertRaises(asset_ops.AssetOpError) as ctx:
                    asset_ops.atomic_rename_paths([(a, root / "a2.txt"), (b, root / "b2.txt")])
                self.assertEqual(ctx.exception.status_code, 500)

            self.assertTrue(a.exists())
            self.assertTrue(b.exists())
            self.assertFalse((root / "a2.txt").exists())

            # Atomic delete happy path
            deleted = asset_ops.atomic_delete_paths([a, b], root)
            self.assertEqual(deleted, ["a.txt", "b.txt"])
            self.assertFalse(a.exists())
            self.assertFalse(b.exists())

    def test_list_orphaned_model_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            (models / "good.joblib").write_bytes(b"ok")
            (models / "good.joblib.sig").write_text("sig", encoding="utf-8")
            (models / "orphan.joblib.sig").write_text("sig", encoding="utf-8")
            (models / "orphan2.meta.json").write_text("{}", encoding="utf-8")
            (models / "._appledouble.meta.json").write_text("{}", encoding="utf-8")

            orphans = asset_ops.list_orphaned_model_files(models)
            names = {item["name"] for item in orphans}
            self.assertEqual(names, {"orphan.joblib.sig", "orphan2.meta.json"})


class TestServerOptimizations(unittest.TestCase):
    def test_server_reexports_and_gzip_middleware_ordering(self):
        server, fake_gzip = _import_server_with_stubs(include_starlette_gzip=True)

        # Verify GZipMiddleware is registered BEFORE LocalOnlyGuard (so LocalOnlyGuard is outermost)
        mw_classes = [cls for cls, _ in server.app.middlewares]
        self.assertIn(fake_gzip, mw_classes)
        self.assertIn(server.LocalOnlyGuard, mw_classes)
        self.assertLess(mw_classes.index(fake_gzip), mw_classes.index(server.LocalOnlyGuard))

        # Verify backward-compatible re-exports on app.server
        for attr in (
            "ENCODE_PRESETS",
            "TRAIN_DEMO_ESOL",
            "SCAFFOLD_PRESET",
            "IS_WINDOWS",
            "IS_MACOS",
            "IS_LINUX",
            "_TTLCache",
            "annotate_svg_label",
            "safe_filename",
            "to_wsl_path",
            "InspectRequest",
            "TrainRequest",
            "PredictRequest",
            "CompoundLookup",
            "QuantumRequest",
            "MAX_SMILES_PER_REQUEST",
            "MAX_EGMOF_MOFS",
            "RAM_INFO_TTL_SEC",
        ):
            self.assertTrue(hasattr(server, attr), f"app.server missing re-export {attr}")

    def test_read_index_mtime_cache_hit_and_invalidation(self):
        server, _ = _import_server_with_stubs(include_starlette_gzip=False)
        with tempfile.TemporaryDirectory() as tmp:
            static_dir = Path(tmp)
            index_file = static_dir / "index.html"
            index_file.write_text("<html>v1</html>", encoding="utf-8")

            with mock.patch.object(server, "STATIC_DIR", static_dir):
                server._index_html_cache = None
                real_read_text = Path.read_text
                read_count = {"n": 0}

                def counting_read_text(self_path, *args, **kwargs):
                    if self_path.name == "index.html":
                        read_count["n"] += 1
                    return real_read_text(self_path, *args, **kwargs)

                with mock.patch.object(Path, "read_text", counting_read_text):
                    self.assertEqual(server.read_index(), "<html>v1</html>")
                    self.assertEqual(server.read_index(), "<html>v1</html>")
                    self.assertEqual(read_count["n"], 1)

                    # Modify file content & size -> cache must invalidate
                    index_file.write_text("<html>v2-updated</html>", encoding="utf-8")
                    self.assertEqual(server.read_index(), "<html>v2-updated</html>")
                    self.assertEqual(read_count["n"], 2)

    def test_get_ram_info_ttl_cache_and_invalidation(self):
        server, _ = _import_server_with_stubs(include_starlette_gzip=False)
        server.invalidate_system_caches()
        calls = {"n": 0}

        def fake_probe():
            calls["n"] += 1
            return {"total_gb": 32.0, "avail_gb": float(20 - calls["n"]), "used_percent": 37.5}

        with mock.patch.object(server, "_probe_ram_info", fake_probe):
            r1 = server.get_ram_info()
            r1["total_gb"] = -1.0  # Mutating returned dict must not corrupt cache
            r2 = server.get_ram_info()
            self.assertEqual(r2["total_gb"], 32.0)
            self.assertEqual(r2["avail_gb"], 19.0)
            self.assertEqual(calls["n"], 1)

            r3 = server.get_ram_info(force=True)
            self.assertEqual(r3["avail_gb"], 18.0)
            self.assertEqual(calls["n"], 2)

            server.invalidate_system_caches()
            r4 = server.get_ram_info()
            self.assertEqual(r4["avail_gb"], 17.0)
            self.assertEqual(calls["n"], 3)

    def test_stubbed_server_import_does_not_leak_app_attributes(self):
        import app as app_pkg

        before_has_server = hasattr(app_pkg, "server")
        before_server_attr = getattr(app_pkg, "server", None)
        before_sys_server = sys.modules.get("app.server")

        stubbed_server, _ = _import_server_with_stubs(include_starlette_gzip=True)

        self.assertIsNot(getattr(app_pkg, "server", None), stubbed_server)
        self.assertEqual(hasattr(app_pkg, "server"), before_has_server)
        self.assertIs(getattr(app_pkg, "server", None), before_server_attr)
        self.assertIs(sys.modules.get("app.server"), before_sys_server)

    def test_import_server_with_stubs_restores_app_package_attrs(self):
        app_pkg = sys.modules["app"]
        had_server = hasattr(app_pkg, "server")
        orig_server = getattr(app_pkg, "server", None)

        stub_server, _ = _import_server_with_stubs(include_starlette_gzip=False)
        self.assertIsNot(stub_server, orig_server)
        self.assertEqual(hasattr(app_pkg, "server"), had_server)
        self.assertIs(getattr(app_pkg, "server", None), orig_server)


class TestDoctorStaticAssets(unittest.TestCase):
    def test_static_assets_includes_new_files_and_all_exist(self):
        self.assertIn("focus.js", doctor.STATIC_ASSETS)
        self.assertIn("wavelens/capability.mjs", doctor.STATIC_ASSETS)
        static_root = Path(__file__).resolve().parent.parent / "app" / "static"
        for rel in doctor.STATIC_ASSETS:
            self.assertTrue((static_root / rel).is_file(), f"Missing static asset: {rel}")


class TestPruneMergedBranches(unittest.TestCase):
    def test_parse_and_filter_protects_critical_branches(self):
        raw = "\n".join(
            [
                "  origin/HEAD -> origin/main",
                "  origin/main",
                "  origin/master",
                "  origin/develop",
                "  origin/release/v1.0",
                "  origin/hotfix/urgent",
                "  origin/stitch/pr-101",
                "  origin/stitch/pr-102",
                "  origin/feat/keep-me",
                "  upstream/other-branch",
            ]
        )
        parsed = prune_merged_branches.parse_remote_branches(raw, "origin")
        self.assertNotIn("other-branch", parsed)
        self.assertIn("stitch/pr-101", parsed)

        prunable, skipped = prune_merged_branches.filter_prunable_branches(
            parsed,
            base_branch="main",
            extra_keep=("feat/*",),
        )
        self.assertEqual(prunable, ["stitch/pr-101", "stitch/pr-102"])
        self.assertIn("main", skipped)
        self.assertIn("release/v1.0", skipped)
        self.assertIn("feat/keep-me", skipped)

        only_stitch, _ = prune_merged_branches.filter_prunable_branches(
            parsed,
            base_branch="main",
            only_prefix="stitch/",
        )
        self.assertEqual(only_stitch, ["stitch/pr-101", "stitch/pr-102"])


if __name__ == "__main__":
    unittest.main()
