"""Tests for atomic model/library lifecycle endpoints, bundle health, provenance, and resilient History."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from app import history, model_io, similarity


def _write_fake_npy(path: Path, shape: tuple[int, int]) -> None:
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin1")
    pad = 16 - ((10 + len(header_bytes) + 1) % 16)
    header_bytes = header_bytes + b" " * pad + b"\n"
    with path.open("wb") as fh:
        fh.write(b"\x93NUMPY\x01\x00")
        fh.write(struct.pack("<H", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * (shape[0] * shape[1] * 4))


class SimilarityOrphanHealthTests(unittest.TestCase):
    def setUp(self) -> None:
        similarity.clear_library_description_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        similarity.clear_library_description_cache()
        self.tmp.cleanup()

    def test_discover_libraries_reports_healthy_unpaired_and_orphaned_csvs(self) -> None:
        # 1. Healthy paired library (.npy + .csv)
        _write_fake_npy(self.out_dir / "good_lib.npy", (2, 2))
        (self.out_dir / "good_lib.csv").write_text(
            "name,smiles,zao0,zao1\nA,CCO,0.1,0.2\nB,CCC,0.3,0.4\n",
            encoding="utf-8",
        )
        # 2. Unpaired .npy
        _write_fake_npy(self.out_dir / "only_npy.npy", (2, 2))
        # 3. Orphaned embedding CSV (has zao* columns, no .npy)
        (self.out_dir / "orphan_emb.csv").write_text(
            "name,smiles,zao0,zao1\nA,CCO,0.1,0.2\n",
            encoding="utf-8",
        )
        # 4. Orphaned _index.csv (no .npy)
        (self.out_dir / "orphan_idx_index.csv").write_text(
            "index,name,smiles,ok\n0,A,CCO,1\n",
            encoding="utf-8",
        )
        # 5. Regular non-library CSV (should NOT be flagged as orphaned library)
        (self.out_dir / "predictions_123.csv").write_text(
            "name,smiles,prediction\nA,CCO,1.23\n",
            encoding="utf-8",
        )

        libs = similarity.discover_libraries(self.out_dir)
        by_stem = {item["stem"]: item for item in libs}

        self.assertIn("good_lib", by_stem)
        self.assertTrue(by_stem["good_lib"]["usable"])
        self.assertEqual(by_stem["good_lib"]["health"], "healthy")

        self.assertIn("only_npy", by_stem)
        self.assertFalse(by_stem["only_npy"]["usable"])
        self.assertEqual(by_stem["only_npy"]["health"], "unpaired_npy")

        self.assertIn("orphan_emb", by_stem)
        self.assertFalse(by_stem["orphan_emb"]["usable"])
        self.assertEqual(by_stem["orphan_emb"]["health"], "orphaned_csv")
        self.assertIsNone(by_stem["orphan_emb"]["npy_name"])
        self.assertEqual(by_stem["orphan_emb"]["csv_name"], "orphan_emb.csv")

        self.assertIn("orphan_idx", by_stem)
        self.assertFalse(by_stem["orphan_idx"]["usable"])
        self.assertEqual(by_stem["orphan_idx"]["health"], "orphaned_csv")
        self.assertEqual(by_stem["orphan_idx"]["csv_name"], "orphan_idx_index.csv")

        self.assertNotIn("predictions_123", by_stem)
        # Second call exercises negative cache path cleanly
        self.assertIsNone(similarity.describe_orphaned_library_csv(self.out_dir / "predictions_123.csv"))


class HistoryRenameReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        history.clear_record_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        history.clear_record_cache()
        self.tmp.cleanup()

    def test_rename_output_references_updates_matching_records_only(self) -> None:
        rec1 = history.build_record(
            "job_model_1",
            "train",
            "done",
            outputs=[{"folder": "models", "name": "old_m.joblib"}],
        )
        rec2 = history.build_record(
            "job_encode_1",
            "encode",
            "done",
            outputs=[
                {"folder": "outputs", "name": "old_lib.npy"},
                {"folder": "outputs", "name": "old_lib.csv"},
            ],
        )
        history.save_record(self.jobs_dir, rec1)
        history.save_record(self.jobs_dir, rec2)

        n_models = history.rename_output_references(
            self.jobs_dir,
            folder="models",
            renames={"old_m.joblib": "new_m.joblib"},
        )
        self.assertEqual(n_models, 1)
        reloaded1 = history.load_record(self.jobs_dir, "job_model_1")
        self.assertEqual(reloaded1["outputs"], [{"folder": "models", "name": "new_m.joblib"}])

        n_libs = history.rename_output_references(
            self.jobs_dir,
            folder="outputs",
            renames={"old_lib.npy": "new_lib.npy", "old_lib.csv": "new_lib.csv"},
        )
        self.assertEqual(n_libs, 1)
        reloaded2 = history.load_record(self.jobs_dir, "job_encode_1")
        self.assertEqual(
            reloaded2["outputs"],
            [
                {"folder": "outputs", "name": "new_lib.npy"},
                {"folder": "outputs", "name": "new_lib.csv"},
            ],
        )


from tests.test_server_caches import _import_server_with_stubs


class AssetLifecycleServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        (
            cls.server,
            cls._saved_mods,
            cls._saved_server,
            cls._injected,
        ) = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._injected:
            if cls._saved_server is None:
                sys.modules.pop("app.server", None)
            else:
                sys.modules["app.server"] = cls._saved_server
            for name, orig in cls._saved_mods.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.models_dir = base / "models"
        self.outputs_dir = base / "outputs"
        self.jobs_dir = base / "jobs"
        self.key_path = base / ".test_signing.key"
        self.models_dir.mkdir()
        self.outputs_dir.mkdir()
        self.jobs_dir.mkdir()

        self.patches = [
            mock.patch.object(self.server, "MODELS_DIR", self.models_dir),
            mock.patch.object(self.server, "OUTPUTS_DIR", self.outputs_dir),
            mock.patch.object(self.server, "JOBS_DIR", self.jobs_dir),
            mock.patch.dict(os.environ, {model_io.SIGNING_KEY_ENV: str(self.key_path)}),
        ]
        for p in self.patches:
            p.start()
        self.server.invalidate_system_caches()
        similarity.clear_library_description_cache()
        history.clear_record_cache()

    def tearDown(self) -> None:
        with self.server._jobs_lock:
            self.server._jobs.clear()
            self.server._job_meta.clear()
        self.server.invalidate_system_caches()
        similarity.clear_library_description_cache()
        history.clear_record_cache()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _local_req(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            headers={"host": "127.0.0.1:8765"},
            client=types.SimpleNamespace(host="127.0.0.1"),
        )

    def _remote_req(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            headers={"host": "workbench.example.com"},
            client=types.SimpleNamespace(host="198.51.100.22"),
        )

    def _make_signed_model(self, stem: str, *, meta: dict | None = None) -> Path:
        p = self.models_dir / f"{stem}.joblib"
        p.write_bytes(b"signed-model-payload-" + stem.encode("utf-8"))
        model_io.sign_model_file(p, key_path=self.key_path)
        meta_payload = {
            "engine": "windows",
            "task_type": "regression",
            "n_samples": 42,
            "metrics": {"r2": 0.88},
            "job_id": "job_abc123",
            "library_stem": "lib_alpha",
            "source_dataset": "esol_train.csv",
            "created_at": "2026-12-17 12:00:00",
        }
        if meta:
            meta_payload.update(meta)
        p.with_suffix(".meta.json").write_text(json.dumps(meta_payload), encoding="utf-8")
        return p

    def test_model_rename_keeps_signature_valid_evicts_caches_and_updates_history(self) -> None:
        old_path = self._make_signed_model("qsar_v1")
        # Record a history item pointing at qsar_v1.joblib
        rec = history.build_record(
            "job_abc123",
            "train",
            "done",
            outputs=[{"folder": "models", "name": "qsar_v1.joblib"}],
        )
        history.save_record(self.jobs_dir, rec)

        # Populate caches first
        models_before = self.server.list_saved_models()
        self.assertEqual(models_before[0]["name"], "qsar_v1")
        self.assertEqual(models_before[0]["signature_status"], "valid")
        self.assertEqual(models_before[0]["job_id"], "job_abc123")
        self.assertEqual(models_before[0]["library_stem"], "lib_alpha")
        self.assertEqual(models_before[0]["source_dataset"], "esol_train.csv")

        res = self.server.rename_model_bundle(
            "qsar_v1",
            self.server.RenameAssetRequest(new_name="qsar_v2"),
            request=self._local_req(),
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["new_name"], "qsar_v2")
        self.assertEqual(res["history_updated"], 1)

        new_path = self.models_dir / "qsar_v2.joblib"
        self.assertFalse(old_path.exists())
        self.assertFalse(model_io.signature_path_for(old_path).exists())
        self.assertFalse(old_path.with_suffix(".meta.json").exists())
        self.assertTrue(new_path.is_file())
        self.assertTrue(model_io.signature_path_for(new_path).is_file())
        self.assertTrue(new_path.with_suffix(".meta.json").is_file())

        # HMAC verification must pass immediately after rename
        model_io.verify_model_signature(new_path, key_path=self.key_path)

        # list_saved_models reflects the renamed model immediately
        models_after = self.server.list_saved_models()
        self.assertEqual([m["name"] for m in models_after], ["qsar_v2"])
        self.assertEqual(models_after[0]["signature_status"], "valid")

        # History record points to the renamed file
        reloaded = history.load_record(self.jobs_dir, "job_abc123")
        self.assertEqual(reloaded["outputs"], [{"folder": "models", "name": "qsar_v2.joblib"}])

    def test_model_delete_removes_all_three_files_and_cleans_orphans(self) -> None:
        self._make_signed_model("obsolete_m")
        # Also create an orphaned .sig file
        (self.models_dir / "ghost_m.joblib.sig").write_text("0" * 64 + "\n", encoding="utf-8")

        orphans = self.server.list_orphaned_model_files()
        self.assertEqual([o["name"] for o in orphans], ["ghost_m.joblib.sig"])

        res = self.server.delete_model_bundle("obsolete_m", request=self._local_req())
        self.assertTrue(res["ok"])
        self.assertEqual(
            set(res["deleted_files"]),
            {"obsolete_m.joblib", "obsolete_m.joblib.sig", "obsolete_m.meta.json"},
        )
        self.assertEqual(self.server.list_saved_models(), [])

        # Deleting orphaned sidecar by stem succeeds
        res_orphan = self.server.delete_model_bundle("ghost_m", request=self._local_req())
        self.assertTrue(res_orphan["ok"])
        self.assertEqual(self.server.list_orphaned_model_files(), [])

    def test_model_guards_host_control_collision_busy_and_rollback(self) -> None:
        HTTPException = self.server.HTTPException
        self._make_signed_model("m_a")
        self._make_signed_model("m_b")

        # Remote host blocked with 403
        with self.assertRaises(HTTPException) as ctx:
            self.server.delete_model_bundle("m_a", request=self._remote_req())
        self.assertEqual(ctx.exception.status_code, 403)

        # Path traversal blocked with 400
        with self.assertRaises(HTTPException) as ctx:
            self.server.rename_model_bundle(
                "m_a",
                self.server.RenameAssetRequest(new_name="../escape"),
                request=self._local_req(),
            )
        self.assertEqual(ctx.exception.status_code, 400)

        # Collision blocked with 409
        with self.assertRaises(HTTPException) as ctx:
            self.server.rename_model_bundle(
                "m_a",
                self.server.RenameAssetRequest(new_name="m_b"),
                request=self._local_req(),
            )
        self.assertEqual(ctx.exception.status_code, 409)

        # Active job targeting m_a blocked with 409
        with self.server._jobs_lock:
            self.server._jobs["active_1"] = {"status": "running"}
            self.server._job_meta["active_1"] = {"params": {"模型": "m_a"}, "replay": {}}
        with self.assertRaises(HTTPException) as ctx:
            self.server.delete_model_bundle("m_a", request=self._local_req())
        self.assertEqual(ctx.exception.status_code, 409)
        with self.server._jobs_lock:
            self.server._jobs.clear()
            self.server._job_meta.clear()

        # Partial failure rolls back moved files cleanly
        orig_rename = Path.rename
        calls = {"n": 0}

        def flaky_rename(self_path: Path, target: Path):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated disk error on .sig")
            return orig_rename(self_path, target)

        with mock.patch.object(Path, "rename", flaky_rename):
            with self.assertRaises(HTTPException) as ctx:
                self.server.rename_model_bundle(
                    "m_a",
                    self.server.RenameAssetRequest(new_name="m_c"),
                    request=self._local_req(),
                )
        self.assertEqual(ctx.exception.status_code, 500)
        # m_a.joblib must have been rolled back
        self.assertTrue((self.models_dir / "m_a.joblib").is_file())
        self.assertFalse((self.models_dir / "m_c.joblib").exists())

    def test_library_rename_and_delete_for_both_csv_layouts(self) -> None:
        # Layout 1: <stem>.npy + <stem>.csv
        _write_fake_npy(self.outputs_dir / "enc_a.npy", (2, 2))
        (self.outputs_dir / "enc_a.csv").write_text(
            "name,smiles,zao0,zao1\nM1,CCO,0.1,0.2\nM2,CCC,0.3,0.4\n",
            encoding="utf-8",
        )
        # Layout 2: <stem>.npy + <stem>_index.csv
        _write_fake_npy(self.outputs_dir / "stream_b.npy", (1, 2))
        (self.outputs_dir / "stream_b_index.csv").write_text(
            "index,name,smiles,ok\n0,M1,CCO,1\n",
            encoding="utf-8",
        )
        rec = history.build_record(
            "job_enc_a",
            "encode",
            "done",
            outputs=[
                {"folder": "outputs", "name": "enc_a.npy"},
                {"folder": "outputs", "name": "enc_a.csv"},
            ],
        )
        history.save_record(self.jobs_dir, rec)

        r1 = self.server.rename_library_bundle(
            "enc_a",
            self.server.RenameAssetRequest(new_name="enc_renamed"),
            request=self._local_req(),
        )
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["history_updated"], 1)
        self.assertTrue((self.outputs_dir / "enc_renamed.npy").is_file())
        self.assertTrue((self.outputs_dir / "enc_renamed.csv").is_file())
        self.assertFalse((self.outputs_dir / "enc_a.npy").exists())
        self.assertFalse((self.outputs_dir / "enc_a.csv").exists())

        r2 = self.server.rename_library_bundle(
            "stream_b",
            self.server.RenameAssetRequest(new_name="stream_v2"),
            request=self._local_req(),
        )
        self.assertTrue(r2["ok"])
        self.assertTrue((self.outputs_dir / "stream_v2.npy").is_file())
        self.assertTrue((self.outputs_dir / "stream_v2_index.csv").is_file())

        d1 = self.server.delete_library_bundle("stream_v2", request=self._local_req())
        self.assertTrue(d1["ok"])
        self.assertEqual(set(d1["deleted_files"]), {"stream_v2.npy", "stream_v2_index.csv"})
        self.assertFalse((self.outputs_dir / "stream_v2.npy").exists())
        self.assertFalse((self.outputs_dir / "stream_v2_index.csv").exists())

    def test_list_outputs_paginated_surfaces_files_beyond_25_cap(self) -> None:
        for i in range(32):
            p = self.outputs_dir / f"pred_batch_{i:02d}.csv"
            p.write_text("name,smiles,prediction\nA,CCO,1.0\n", encoding="utf-8")
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))

        page1 = self.server.list_outputs_paginated(offset=0, limit=25)
        self.assertEqual(page1["total"], 32)
        self.assertEqual(len(page1["files"]), 25)
        self.assertTrue(page1["has_more"])

        page2 = self.server.list_outputs_paginated(offset=25, limit=25)
        self.assertEqual(page2["total"], 32)
        self.assertEqual(len(page2["files"]), 7)
        self.assertFalse(page2["has_more"])

        filtered = self.server.list_outputs_paginated(q="batch_03", offset=0, limit=25)
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["files"][0]["name"], "pred_batch_03.csv")

    def test_list_saved_models_reports_missing_and_invalid_signatures(self) -> None:
        # Valid signed model
        self._make_signed_model("good_m")
        # Unsigned model (missing .sig)
        (self.models_dir / "unsigned_m.joblib").write_bytes(b"unsigned")
        # Tampered model (invalid .sig)
        tampered = self.models_dir / "tampered_m.joblib"
        tampered.write_bytes(b"original")
        model_io.sign_model_file(tampered, key_path=self.key_path)
        tampered.write_bytes(b"tampered-bytes")

        models = {m["name"]: m for m in self.server.list_saved_models()}
        self.assertEqual(models["good_m"]["signature_status"], "valid")
        self.assertEqual(models["unsigned_m"]["signature_status"], "missing_sig")
        self.assertIn("missing_sig", models["unsigned_m"]["bundle_warnings"])
        self.assertEqual(models["tampered_m"]["signature_status"], "invalid_sig")
        self.assertIn("invalid_sig", models["tampered_m"]["bundle_warnings"])


try:
    from playwright.sync_api import Error as _PlaywrightError, expect as _pw_expect, sync_playwright as _sync_playwright
except ImportError:
    _sync_playwright = None


@unittest.skipUnless(_sync_playwright, "install Playwright to run browser regressions")
class AssetLifecycleBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.playwright = _sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        import shutil
        chromium = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except _PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def test_system_panel_lazy_load_actions_and_history_missing_banner(self) -> None:
        from urllib.parse import parse_qs, urlsplit

        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        context = self.browser.new_context(viewport={"width": 1440, "height": 960})
        self.addCleanup(context.close)
        context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        page = context.new_page()
        page.set_default_timeout(5000)

        errors: list[str] = []
        requested: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        models_state = [
            {
                "name": "solubility_rf",
                "file": "solubility_rf.joblib",
                "size_kb": 124.5,
                "task": "regression",
                "model_type": "rf",
                "target": "logS",
                "n_samples": 1200,
                "created_at": "2026-04-12 09:30",
                "signature_status": "valid",
                "has_sig": True,
                "has_meta": True,
                "bundle_warnings": [],
                "job_id": "train_001",
                "library_stem": "esol_2026",
                "source_dataset": "esol_clean.csv",
            },
            {
                "name": "legacy_unsigned",
                "file": "legacy_unsigned.joblib",
                "size_kb": 42.1,
                "task": "classification",
                "model_type": "mlp",
                "target": "active",
                "n_samples": 300,
                "created_at": "2026-04-10 14:15",
                "signature_status": "missing_sig",
                "has_sig": False,
                "has_meta": True,
                "bundle_warnings": ["missing_sig"],
                "job_id": "",
                "library_stem": "",
                "source_dataset": "",
            },
        ]
        orphan_model_files = [
            {"name": "stale_model.joblib.sig", "stem": "stale_model", "kind": "orphaned_sig", "size_kb": 0.2},
        ]
        libraries_state = [
            {
                "stem": "esol_2026",
                "npy_name": "esol_2026.npy",
                "csv_name": "esol_2026_index.csv",
                "n_molecules": 1200,
                "dim": 256,
                "size_kb": 1280.0,
                "mtime": "2026-04-12 09:20",
                "usable": True,
                "health": "healthy",
            },
            {
                "stem": "orphan_only",
                "npy_name": None,
                "csv_name": "orphan_only_index.csv",
                "n_molecules": 55,
                "dim": None,
                "size_kb": 8.4,
                "mtime": "2026-04-11 11:00",
                "usable": False,
                "health": "orphaned_csv",
            },
        ]
        outputs_all = [
            {
                "name": f"predictions_batch_{i:02d}.csv",
                "size_kb": round(10.0 + i * 0.5, 1),
                "mtime": f"2026-04-12 08:{i:02d}",
            }
            for i in range(30)
        ]
        history_records = [
            {
                "job_id": "train_001",
                "kind": "train",
                "status": "done",
                "created_at": "2026-04-12 09:25",
                "duration_sec": 12.4,
                "summary": {"model_name": "solubility_rf", "r2": 0.89},
                "outputs": [{"folder": "models", "name": "solubility_rf.joblib"}],
                "has_result": True,
            },
        ]

        def route(r):
            url = urlsplit(r.request.url)
            path = url.path
            method = r.request.method
            if path.startswith("/api/"):
                requested.append(f"{method} {path}" + (("?" + url.query) if url.query else ""))
            if path == "/":
                return r.fulfill(path=static_dir / "index.html")
            if path.startswith("/static/"):
                return r.fulfill(path=static_dir / path.removeprefix("/static/"))
            if path == "/api/system":
                return r.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "python": "3.11"},
                    "ram": {"avail_gb": 8, "total_gb": 16},
                    "models": models_state,
                    "recent_files": outputs_all[:25],
                })
            if path == "/api/system/telemetry":
                return r.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
            if path == "/api/models" and method == "GET":
                return r.fulfill(json={"models": models_state, "orphaned_files": orphan_model_files})
            if path.startswith("/api/models/") and method == "PATCH":
                old_name = path.removeprefix("/api/models/")
                new_name = (r.request.post_data_json or {}).get("new_name", "")
                for m in models_state:
                    if m["name"] == old_name:
                        m["name"] = new_name
                        m["file"] = f"{new_name}.joblib"
                return r.fulfill(json={"renamed": True, "old_name": old_name, "new_name": new_name})
            if path.startswith("/api/libraries") and method == "GET":
                return r.fulfill(json={"libraries": libraries_state})
            if path.startswith("/api/libraries/") and method == "DELETE":
                stem = path.removeprefix("/api/libraries/")
                libraries_state[:] = [lib for lib in libraries_state if lib["stem"] != stem]
                return r.fulfill(json={"deleted": True, "stem": stem, "deleted_files": [f"{stem}_index.csv"]})
            if path == "/api/outputs" and method == "GET":
                qs = parse_qs(url.query)
                q = (qs.get("q", [""])[0] or "").lower()
                offset = int(qs.get("offset", ["0"])[0])
                limit = int(qs.get("limit", ["25"])[0])
                filtered = [f for f in outputs_all if not q or q in f["name"].lower()]
                page_items = filtered[offset:offset + limit]
                return r.fulfill(json={
                    "files": page_items,
                    "total": len(filtered),
                    "offset": offset,
                    "limit": limit,
                    "has_more": offset + len(page_items) < len(filtered),
                })
            if path == "/api/presets":
                return r.fulfill(json={})
            if path == "/api/egmof/status":
                return r.fulfill(json={})
            if path == "/api/queue":
                return r.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/history":
                return r.fulfill(json={
                    "stats": {"total": len(history_records), "by_status": {"done": 1}, "by_kind": {"train": 1}, "total_runtime_sec": 12.4},
                    "records": history_records,
                })
            if path == "/api/history/train_001/result":
                return r.fulfill(json={
                    "job_id": "train_001",
                    "kind": "train",
                    "source": "sidecar",
                    "result": {
                        "model_name": "solubility_rf",
                        "task": "regression",
                        "model_type": "rf",
                        "n_samples": 1200,
                        "metrics": {"r2": 0.89, "rmse": 0.31},
                    },
                    "missing_files": ["solubility_rf.joblib"],
                })
            return r.fulfill(status=404, json={"detail": f"Unhandled {method} {path}"})

        page.route("http://workbench.test/**", route)
        page.goto("http://workbench.test/")
        _pw_expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Verify lazy loading: /api/libraries and /api/outputs NOT requested before opening System tab
        self.assertFalse(any("/api/libraries" in req for req in requested))
        self.assertFalse(any("/api/outputs" in req for req in requested))

        # Open System & Files tab
        page.click("#tab-btn-system")
        _pw_expect(page.locator("#sys-models-tbody")).to_contain_text("solubility_rf")
        _pw_expect(page.locator("#sys-models-tbody")).to_contain_text("esol_2026")
        _pw_expect(page.locator("#sys-models-orphans")).to_be_visible()
        _pw_expect(page.locator("#sys-models-orphans")).to_contain_text("stale_model.joblib.sig")
        _pw_expect(page.locator("#sys-libraries-tbody")).to_contain_text("esol_2026")
        _pw_expect(page.locator("#sys-libraries-tbody")).to_contain_text("orphan_only")
        _pw_expect(page.locator("#sys-outputs-tbody tr")).to_have_count(25)

        # Verify search + pagination beyond 25 files in Other Outputs
        page.fill("#sys-outputs-search", "batch_29")
        _pw_expect(page.locator("#sys-outputs-tbody tr")).to_have_count(1)
        _pw_expect(page.locator("#sys-outputs-tbody")).to_contain_text("predictions_batch_29.csv")
        page.fill("#sys-outputs-search", "")
        _pw_expect(page.locator("#sys-outputs-tbody tr")).to_have_count(25)
        page.click("#sys-outputs-next")
        _pw_expect(page.locator("#sys-outputs-tbody tr")).to_have_count(5)

        # Rename model via modal and verify Predict dropdown updates too
        page.locator("#sys-models-tbody button[data-rename-model='solubility_rf']").click()
        _pw_expect(page.locator("#asset-action-dialog")).to_be_visible()
        page.fill("#asset-action-input", "solubility_rf_v2")
        page.click("#asset-action-confirm")
        _pw_expect(page.locator("#sys-models-tbody")).to_contain_text("solubility_rf_v2")
        predict_options = page.locator("#pred-model-select option").all_text_contents()
        self.assertTrue(any("solubility_rf_v2" in opt for opt in predict_options))

        # Delete orphaned library via confirmation modal
        page.locator("#sys-libraries-tbody button[data-delete-library='orphan_only']").click()
        _pw_expect(page.locator("#asset-action-dialog")).to_be_visible()
        page.click("#asset-action-confirm")
        _pw_expect(page.locator("#sys-libraries-tbody")).not_to_contain_text("orphan_only")

        # Reopen History result with missing files and verify banner renders
        page.click("#tab-btn-history")
        _pw_expect(page.locator('.history-item[data-id="train_001"]')).to_be_visible()
        page.click('.history-item[data-id="train_001"] summary')
        page.click('[data-view-result="train_001"]')
        _pw_expect(page.locator("#panel-train .history-missing-banner")).to_be_visible()
        _pw_expect(page.locator("#panel-train .history-missing-banner")).to_contain_text("solubility_rf.joblib")

        self.assertEqual(errors, [])

    def test_asset_action_dialog_aria_validation_and_focus_restoration(self) -> None:
        from urllib.parse import urlsplit

        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        context = self.browser.new_context(viewport={"width": 1440, "height": 960})
        self.addCleanup(context.close)
        context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        page = context.new_page()
        page.set_default_timeout(5000)

        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        models_state = [
            {
                "name": "solubility_rf",
                "file": "solubility_rf.joblib",
                "size_kb": 124.5,
                "task": "regression",
                "model_type": "rf",
                "target": "logS",
                "n_samples": 1200,
                "created_at": "2026-04-12 09:30",
                "signature_status": "valid",
                "has_sig": True,
                "has_meta": True,
                "bundle_warnings": [],
                "job_id": "",
                "library_stem": "",
                "source_dataset": "",
            },
        ]
        libraries_state = [
            {
                "stem": "esol_2026",
                "npy_name": "esol_2026.npy",
                "csv_name": "esol_2026_index.csv",
                "n_molecules": 1200,
                "dim": 256,
                "size_kb": 1280.0,
                "mtime": "2026-04-12 09:20",
                "usable": True,
                "health": "healthy",
            },
            {
                "stem": "orphan_only",
                "npy_name": None,
                "csv_name": "orphan_only_index.csv",
                "n_molecules": 55,
                "dim": None,
                "size_kb": 8.4,
                "mtime": "2026-04-11 11:00",
                "usable": False,
                "health": "orphaned_csv",
            },
        ]
        fail_next = {"rename": True, "delete": True}

        def route(r):
            url = urlsplit(r.request.url)
            path = url.path
            method = r.request.method
            if path == "/":
                return r.fulfill(path=static_dir / "index.html")
            if path.startswith("/static/"):
                return r.fulfill(path=static_dir / path.removeprefix("/static/"))
            if path == "/api/system":
                return r.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "python": "3.11"},
                    "ram": {"avail_gb": 8, "total_gb": 16},
                    "models": models_state,
                    "recent_files": [],
                })
            if path == "/api/system/telemetry":
                return r.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
            if path == "/api/models" and method == "GET":
                return r.fulfill(json={"models": models_state, "orphaned_files": []})
            if path.startswith("/api/models/") and method == "PATCH":
                if fail_next["rename"]:
                    fail_next["rename"] = False
                    return r.fulfill(status=409, json={"detail": "Model name already exists"})
                old_name = path.removeprefix("/api/models/")
                new_name = (r.request.post_data_json or {}).get("new_name", "")
                for m in models_state:
                    if m["name"] == old_name:
                        m["name"] = new_name
                        m["file"] = f"{new_name}.joblib"
                return r.fulfill(json={"renamed": True, "old_name": old_name, "new_name": new_name})
            if path.startswith("/api/libraries") and method == "GET":
                return r.fulfill(json={"libraries": libraries_state})
            if path.startswith("/api/libraries/") and method == "DELETE":
                if fail_next["delete"]:
                    fail_next["delete"] = False
                    return r.fulfill(status=409, json={"detail": "Library is busy"})
                stem = path.removeprefix("/api/libraries/")
                libraries_state[:] = [lib for lib in libraries_state if lib["stem"] != stem]
                return r.fulfill(json={"deleted": True, "stem": stem, "deleted_files": [f"{stem}_index.csv"]})
            if path == "/api/outputs" and method == "GET":
                return r.fulfill(json={"files": [], "total": 0, "offset": 0, "limit": 25, "has_more": False})
            if path == "/api/presets":
                return r.fulfill(json={})
            if path == "/api/egmof/status":
                return r.fulfill(json={})
            if path == "/api/queue":
                return r.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/history":
                return r.fulfill(json={
                    "stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0},
                    "records": [],
                })
            return r.fulfill(status=404, json={"detail": f"Unhandled {method} {path}"})

        page.route("http://workbench.test/**", route)
        page.goto("http://workbench.test/")
        _pw_expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        page.click("#tab-btn-system")
        _pw_expect(page.locator("#sys-models-tbody")).to_contain_text("solubility_rf")
        _pw_expect(page.locator("#sys-libraries-tbody")).to_contain_text("orphan_only")

        dlg = page.locator("#asset-action-dialog")
        inp = page.locator("#asset-action-input")
        err = page.locator("#asset-action-error")
        _pw_expect(dlg).to_have_attribute("aria-describedby", "asset-action-desc")

        # 1. Empty-name submit sets aria-invalid + aria-describedby, typing clears them, Escape restores trigger focus
        rename_btn = page.locator("#sys-models-tbody button[data-rename-model='solubility_rf']")
        rename_btn.click()
        _pw_expect(dlg).to_be_visible()
        inp.fill("   ")
        page.click("#asset-action-confirm")
        _pw_expect(err).to_be_visible()
        _pw_expect(inp).to_have_attribute("aria-invalid", "true")
        described_by = inp.get_attribute("aria-describedby") or ""
        self.assertIn("asset-action-error", described_by.split())
        _pw_expect(inp).to_be_focused()

        inp.fill("solubility_rf_v2")
        _pw_expect(err).to_be_hidden()
        self.assertIsNone(inp.get_attribute("aria-invalid"))
        self.assertIsNone(inp.get_attribute("aria-describedby"))

        page.keyboard.press("Escape")
        _pw_expect(dlg).to_be_hidden()
        _pw_expect(rename_btn).to_be_focused()

        # 2. Rename server error wires setFieldError; successful rename restores focus to renamed row button
        rename_btn.click()
        _pw_expect(dlg).to_be_visible()
        inp.fill("solubility_rf_v2")
        page.click("#asset-action-confirm")
        _pw_expect(err).to_be_visible()
        _pw_expect(err).to_contain_text("Model name already exists")
        _pw_expect(inp).to_have_attribute("aria-invalid", "true")
        self.assertIn("asset-action-error", (inp.get_attribute("aria-describedby") or "").split())
        _pw_expect(inp).to_be_focused()

        page.click("#asset-action-confirm")
        _pw_expect(dlg).to_be_hidden()
        renamed_btn = page.locator("#sys-models-tbody button[data-rename-model='solubility_rf_v2']")
        _pw_expect(renamed_btn).to_be_visible()
        _pw_expect(renamed_btn).to_be_focused()

        # 3. Delete server error keeps input hidden without aria-invalid and keeps focus inside dialog
        page.locator("#sys-libraries-tbody button[data-delete-library='orphan_only']").click()
        _pw_expect(dlg).to_be_visible()
        page.click("#asset-action-confirm")
        _pw_expect(err).to_be_visible()
        _pw_expect(err).to_contain_text("Library is busy")
        self.assertIsNone(inp.get_attribute("aria-invalid"))
        self.assertTrue(
            page.evaluate("() => document.getElementById('asset-action-dialog').contains(document.activeElement)")
        )

        # 4. Successful delete restores focus to remaining row button; deleting last row falls back to section button
        page.click("#asset-action-confirm")
        _pw_expect(dlg).to_be_hidden()
        remaining_del_btn = page.locator("#sys-libraries-tbody button[data-delete-library='esol_2026']")
        _pw_expect(remaining_del_btn).to_be_focused()

        remaining_del_btn.click()
        _pw_expect(dlg).to_be_visible()
        page.click("#asset-action-confirm")
        _pw_expect(dlg).to_be_hidden()
        _pw_expect(page.locator("#btn-refresh-sys-libraries")).to_be_focused()

        self.assertEqual(errors, [])

    def test_provenance_jump_and_system_async_guards(self) -> None:
        from urllib.parse import parse_qs, urlsplit

        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        context = self.browser.new_context(viewport={"width": 1440, "height": 960})
        self.addCleanup(context.close)
        context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        page = context.new_page()
        page.set_default_timeout(5000)

        errors: list[str] = []
        history_requests: list[str] = []
        orphan_delete_requests: list[str] = []
        library_requests: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        models_state = [
            {
                "name": "solubility_rf",
                "file": "solubility_rf.joblib",
                "size_kb": 124.5,
                "task": "regression",
                "model_type": "rf",
                "target": "logS",
                "n_samples": 1200,
                "created_at": "2026-04-12 09:30",
                "signature_status": "valid",
                "has_sig": True,
                "has_meta": True,
                "bundle_warnings": [],
                "job_id": "train_001",
                "library_stem": "esol_2026",
                "source_dataset": "esol_clean.csv",
            },
        ]
        orphan_model_files = [
            {"name": "stale_model.joblib.sig", "stem": "stale_model", "kind": "orphaned_sig", "size_kb": 0.2},
        ]
        libraries_state = [
            {
                "stem": "esol_2026",
                "npy_name": "esol_2026.npy",
                "csv_name": "esol_2026_index.csv",
                "n_molecules": 1200,
                "dim": 256,
                "size_kb": 1280.0,
                "mtime": "2026-04-12 09:20",
                "usable": True,
                "health": "healthy",
            },
        ]
        history_records = [
            {
                "job_id": "train_001",
                "kind": "train",
                "status": "done",
                "created_at": "2026-04-12 09:25",
                "duration_sec": 12.4,
                "summary": {"model_name": "solubility_rf", "r2": 0.89},
                "outputs": [{"folder": "models", "name": "solubility_rf.joblib"}],
                "has_result": True,
            },
            {
                "job_id": "encode_002",
                "kind": "encode",
                "status": "error",
                "created_at": "2026-04-12 09:10",
                "duration_sec": 3.1,
                "summary": {"n_molecules": 50},
                "outputs": [],
                "has_result": False,
            },
        ]

        def route(r):
            url = urlsplit(r.request.url)
            path = url.path
            method = r.request.method
            if path == "/":
                return r.fulfill(path=static_dir / "index.html")
            if path.startswith("/static/"):
                return r.fulfill(path=static_dir / path.removeprefix("/static/"))
            if path == "/api/system":
                return r.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "python": "3.11"},
                    "ram": {"avail_gb": 8, "total_gb": 16},
                    "models": models_state,
                    "recent_files": [],
                })
            if path == "/api/system/telemetry":
                return r.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
            if path == "/api/models" and method == "GET":
                return r.fulfill(json={"models": models_state, "orphaned_files": orphan_model_files})
            if path.startswith("/api/models/") and method == "DELETE":
                stem = path.removeprefix("/api/models/")
                orphan_delete_requests.append(stem)
                orphan_model_files[:] = [o for o in orphan_model_files if o["stem"] != stem]
                return r.fulfill(json={"ok": True, "deleted_files": [f"{stem}.joblib.sig"]})
            if path.startswith("/api/libraries") and method == "GET":
                library_requests.append(path + (("?" + url.query) if url.query else ""))
                return r.fulfill(json={"libraries": libraries_state})
            if path == "/api/outputs" and method == "GET":
                return r.fulfill(json={"files": [], "total": 0, "offset": 0, "limit": 25, "has_more": False})
            if path == "/api/presets":
                return r.fulfill(json={})
            if path == "/api/egmof/status":
                return r.fulfill(json={})
            if path == "/api/queue":
                return r.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/history":
                qs = parse_qs(url.query)
                history_requests.append(url.query)
                q = (qs.get("q", [""])[0] or "").lower()
                kind = qs.get("kind", [""])[0]
                status = qs.get("status", [""])[0]
                filtered = [
                    rec for rec in history_records
                    if (not q or q in rec["job_id"].lower())
                    and (not kind or rec["kind"] == kind)
                    and (not status or rec["status"] == status)
                ]
                return r.fulfill(json={
                    "stats": {
                        "total": len(history_records),
                        "by_status": {"done": 1, "error": 1},
                        "by_kind": {"train": 1, "encode": 1},
                        "total_runtime_sec": 15.5,
                    },
                    "records": filtered,
                    "total": len(filtered),
                    "offset": int(qs.get("offset", ["0"])[0]),
                    "limit": int(qs.get("limit", ["20"])[0]),
                })
            return r.fulfill(status=404, json={"detail": f"Unhandled {method} {path}"})

        page.route("http://workbench.test/**", route)
        page.goto("http://workbench.test/")
        _pw_expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # 1. Visit History and set active kind/status filters first
        page.click("#tab-btn-history")
        _pw_expect(page.locator('.history-item[data-id="train_001"]')).to_be_visible()
        _pw_expect(page.locator('.history-item[data-id="encode_002"]')).to_be_visible()
        page.select_option("#history-status", "error")
        _pw_expect(page.locator('.history-item[data-id="encode_002"]')).to_be_visible()
        _pw_expect(page.locator('.history-item[data-id="train_001"]')).to_have_count(0)
        page.click('#history-kind-chips button[data-kind="encode"]')
        _pw_expect(page.locator('#history-kind-chips button[data-kind="encode"]')).to_have_attribute("aria-pressed", "true")

        # 2. Switch to System tab, test orphan delete and library refresh controls
        page.click("#tab-btn-system")
        _pw_expect(page.locator("#sys-models-orphans")).to_be_visible()
        page.click('#sys-models-orphans button[data-clean-orphan="stale_model"]')
        _pw_expect(page.locator("#sys-models-orphans")).to_be_hidden()
        self.assertEqual(orphan_delete_requests, ["stale_model"])

        libs_before = len(library_requests)
        page.click("#btn-refresh-sys-libraries")
        page.wait_for_function("() => !document.getElementById('btn-refresh-sys-libraries').classList.contains('is-busy')")
        self.assertEqual(len(library_requests), libs_before + 1)

        # 3. Click provenance job link and verify single filtered /api/history fetch
        history_requests.clear()
        page.click('#sys-models-tbody button[data-jump-job-id="train_001"]')
        _pw_expect(page.locator("#panel-history")).to_have_class(re.compile(r"\bactive\b"))
        _pw_expect(page.locator("#history-search")).to_have_value("train_001")
        _pw_expect(page.locator("#history-status")).to_have_value("")
        _pw_expect(page.locator('.history-item[data-id="train_001"]')).to_be_visible()
        _pw_expect(page.locator('.history-item[data-id="encode_002"]')).to_have_count(0)
        _pw_expect(page.locator('#history-kind-chips button[data-kind=""]')).to_have_attribute("aria-pressed", "true")

        self.assertEqual(len(history_requests), 1, f"Expected a single history fetch on provenance jump, got: {history_requests}")
        qs = parse_qs(history_requests[0])
        self.assertEqual(qs.get("q"), ["train_001"])
        self.assertEqual(qs.get("offset"), ["0"])
        self.assertNotIn("kind", qs)
        self.assertNotIn("status", qs)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
