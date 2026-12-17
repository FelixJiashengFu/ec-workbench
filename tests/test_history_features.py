"""Unit, backend API, and Playwright browser tests for History search, comparison drawer,
result reopen, large training dataset restore, model metrics strip, tab badges, and polling."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from app import history
from tests.test_job_cancellation import HAS_FASTAPI, _import_server_with_stubs

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"


class HistorySearchPaginationSidecarTests(unittest.TestCase):
    """Dependency-free tests for history search, pagination beyond 100, and result sidecars."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, job_id: str, idx: int, **kw):
        rec = history.build_record(job_id, kw.pop("kind", "train"), kw.pop("status", "done"), **kw)
        history.save_record(self.jobs, rec)
        path = history.history_dir(self.jobs) / f"{job_id}.json"
        os.utime(path, (1_700_000_000 + idx, 1_700_000_000 + idx))
        return rec

    def test_search_and_offset_pagination_beyond_100(self):
        for i in range(135):
            model = f"solubility_v{i}" if i % 3 == 0 else f"toxicity_v{i}"
            self._save(
                f"run_{i:03d}",
                i,
                kind="train" if i % 2 == 0 else "encode",
                engine="wsl2" if i % 5 == 0 else "windows",
                params={"模型": model, "cv": 5},
                summary={"r2": round(0.5 + (i % 40) * 0.01, 3)},
            )

        page1, stats, total = history.query_records_with_stats(self.jobs, limit=50, offset=0)
        page3, _stats3, total3 = history.query_records_with_stats(self.jobs, limit=50, offset=100)
        self.assertEqual(total, 135)
        self.assertEqual(total3, 135)
        self.assertEqual(stats["total"], 135)
        self.assertEqual(len(page1), 50)
        self.assertEqual(len(page3), 35)
        self.assertEqual(page1[0]["job_id"], "run_134")
        self.assertEqual(page3[0]["job_id"], "run_034")
        self.assertEqual(page3[-1]["job_id"], "run_000")

        # Keyword search across params, engine, job_id, summary
        q_recs, _q_stats, q_total = history.query_records_with_stats(
            self.jobs, limit=50, offset=0, q="solubility_v120 wsl2"
        )
        self.assertEqual(q_total, 1)
        self.assertEqual(q_recs[0]["job_id"], "run_120")

        by_id, _, id_total = history.query_records_with_stats(self.jobs, limit=50, q="run_007")
        self.assertEqual(id_total, 1)
        self.assertEqual(by_id[0]["job_id"], "run_007")

    def test_result_sidecar_lifecycle_and_exclusion_from_records(self):
        self._save("job_a", 1, params={"模型": "m1"})
        self._save("job_b", 2, params={"模型": "m2"})
        history.save_result_sidecar(self.jobs, "job_a", {"ok": True, "metrics": {"r2": 0.91}})
        history.save_result_sidecar(self.jobs, "job_b", {"ok": True, "metrics": {"r2": 0.85}})

        # Sidecars must not pollute record listings or stats
        recs, stats, total = history.query_records_with_stats(self.jobs, limit=50)
        self.assertEqual(total, 2)
        self.assertEqual(stats["total"], 2)
        self.assertEqual([r["job_id"] for r in recs], ["job_b", "job_a"])

        loaded = history.load_result_sidecar(self.jobs, "job_a")
        self.assertEqual(loaded, {"ok": True, "metrics": {"r2": 0.91}})

        # Delete removes both record and sidecar
        self.assertTrue(history.delete_record(self.jobs, "job_a"))
        self.assertIsNone(history.load_result_sidecar(self.jobs, "job_a"))

        # Prune removes oldest record and its sidecar
        self._save("job_c", 3)
        history.save_result_sidecar(self.jobs, "job_c", {"ok": True})
        removed = history.prune_records(self.jobs, keep=1)
        self.assertEqual(removed, 1)
        self.assertIsNone(history.load_result_sidecar(self.jobs, "job_b"))
        self.assertIsNotNone(history.load_result_sidecar(self.jobs, "job_c"))

        # Clear removes all records and sidecars
        history.clear_records(self.jobs)
        self.assertIsNone(history.load_result_sidecar(self.jobs, "job_c"))

    def test_query_records_with_stats_include_replay_projection(self):
        from unittest import mock

        rec_full = history.build_record(
            "with_replay",
            "encode",
            "done",
            params={"prefix": "p1", "nested": {"k": "v"}},
            summary={"n": 2},
            outputs=[{"folder": "outputs", "name": "a.npy"}],
            replay={"engine": "windows", "smiles": ["CCO", "CCC"], "save_prefix": "p1"},
        )
        rec_empty = history.build_record(
            "empty_replay",
            "encode",
            "done",
            params={"prefix": "p2"},
            replay={},
        )
        rec_none = history.build_record(
            "no_replay",
            "encode",
            "done",
            params={"prefix": "p3"},
        )
        for idx, rec in enumerate((rec_none, rec_empty, rec_full)):
            history.save_record(self.jobs, rec)
            p = history.history_dir(self.jobs) / f"{rec['job_id']}.json"
            os.utime(p, (1_700_000_000 + idx, 1_700_000_000 + idx))

        # Warm the cache first
        history.query_records_with_stats(self.jobs, limit=50)

        cloned_values = []
        orig_clone = history._clone_json_value

        def spy_clone(val):
            cloned_values.append(val)
            return orig_clone(val)

        with mock.patch.object(history, "_clone_json_value", side_effect=spy_clone):
            slim_recs, stats, total = history.query_records_with_stats(
                self.jobs, limit=50, include_replay=False
            )

        self.assertEqual(total, 3)
        self.assertEqual(stats["total"], 3)
        by_id = {r["job_id"]: r for r in slim_recs}
        for r in slim_recs:
            self.assertNotIn("replay", r)
            self.assertIn("has_replay", r)
        self.assertTrue(by_id["with_replay"]["has_replay"])
        self.assertFalse(by_id["empty_replay"]["has_replay"])
        self.assertFalse(by_id["no_replay"]["has_replay"])

        # Ensure _clone_json_value never cloned the replay payload or its smiles list
        self.assertFalse(
            any(isinstance(v, dict) and "smiles" in v for v in cloned_values),
            "replay dict must not be cloned when include_replay=False",
        )
        self.assertFalse(
            any(isinstance(v, list) and v == ["CCO", "CCC"] for v in cloned_values),
            "replay bulk arrays must not be cloned when include_replay=False",
        )

        # Mutating projected nested fields must not leak into cached records
        by_id["with_replay"]["params"]["nested"]["k"] = "mutated"
        by_id["with_replay"]["outputs"][0]["name"] = "mutated.npy"

        default_recs, _, _ = history.query_records_with_stats(self.jobs, limit=50)
        default_by_id = {r["job_id"]: r for r in default_recs}
        self.assertEqual(default_by_id["with_replay"]["params"]["nested"]["k"], "v")
        self.assertEqual(default_by_id["with_replay"]["outputs"][0]["name"], "a.npy")
        self.assertEqual(default_by_id["with_replay"]["replay"]["smiles"], ["CCO", "CCC"])
        self.assertNotIn("has_replay", default_by_id["with_replay"])
        self.assertNotIn("has_replay", default_by_id["no_replay"])


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class BackendHistoryAndModelEndpointTests(unittest.TestCase):
    """Tests for /api/history search/pagination, /result reopen, train CSV restore, and model blocks."""

    @classmethod
    def setUpClass(cls):
        cls.server, cls._saved_stubs = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        import sys

        if "app.server" in sys.modules and cls._saved_stubs:
            sys.modules.pop("app.server", None)
        for name in cls._saved_stubs:
            sys.modules.pop(name, None)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.orig_jobs = self.server.JOBS_DIR
        self.orig_outputs = self.server.OUTPUTS_DIR
        self.orig_models = self.server.MODELS_DIR
        self.server.JOBS_DIR = base / "jobs"
        self.server.OUTPUTS_DIR = base / "outputs"
        self.server.MODELS_DIR = base / "models"
        self.server.JOBS_DIR.mkdir()
        self.server.OUTPUTS_DIR.mkdir()
        self.server.MODELS_DIR.mkdir()
        history.clear_record_cache()

    def tearDown(self):
        self.server.JOBS_DIR = self.orig_jobs
        self.server.OUTPUTS_DIR = self.orig_outputs
        self.server.MODELS_DIR = self.orig_models
        history.clear_record_cache()
        self.tmp.cleanup()

    def test_list_saved_models_includes_blocks(self):
        model_path = self.server.MODELS_DIR / "demo_model.joblib"
        meta_path = self.server.MODELS_DIR / "demo_model.meta.json"
        model_path.write_bytes(b"stub")
        meta_path.write_text(
            json.dumps(
                {
                    "engine": "windows",
                    "task_type": "regression",
                    "n_samples": 128,
                    "cv_scores": {"kernel": 0.87, "trees": 0.84},
                    "blocks": {"kernel": ["zao", "fp"], "trees": ["rdkit"]},
                    "metrics": {"r2": 0.91, "rmse": 0.32},
                }
            ),
            encoding="utf-8",
        )
        models = self.server.list_saved_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["blocks"], {"kernel": ["zao", "fp"], "trees": ["rdkit"]})
        self.assertEqual(models[0]["n_samples"], 128)
        self.assertEqual(models[0]["metrics"]["r2"], 0.91)

    def test_get_history_endpoint_search_and_offset(self):
        for i in range(60):
            rec = history.build_record(
                f"h_{i:03d}",
                "train",
                "done",
                params={"模型": f"model_{i}"},
                summary={"r2": 0.8},
            )
            history.save_record(self.server.JOBS_DIR, rec)
            p = history.history_dir(self.server.JOBS_DIR) / f"h_{i:03d}.json"
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))

        res = self.server.get_history(limit=20, offset=40)
        self.assertEqual(res["total"], 60)
        self.assertEqual(res["offset"], 40)
        self.assertFalse(res["has_more"])
        self.assertEqual(len(res["records"]), 20)
        self.assertEqual(res["records"][0]["job_id"], "h_019")

        filtered = self.server.get_history(limit=20, offset=0, q="model_55")
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["records"][0]["job_id"], "h_055")

    def test_get_history_include_replay_flag_and_detail_record(self):
        rec_with = history.build_record(
            "rep_1",
            "encode",
            "done",
            params={"prefix": "enc1"},
            replay={"engine": "windows", "smiles": ["CCO", "c1ccccc1"], "save_prefix": "enc1"},
        )
        rec_without = history.build_record(
            "rep_0",
            "encode",
            "done",
            params={"prefix": "enc0"},
        )
        history.save_record(self.server.JOBS_DIR, rec_without)
        os.utime(history.history_dir(self.server.JOBS_DIR) / "rep_0.json", (1_700_000_001, 1_700_000_001))
        history.save_record(self.server.JOBS_DIR, rec_with)
        os.utime(history.history_dir(self.server.JOBS_DIR) / "rep_1.json", (1_700_000_002, 1_700_000_002))

        slim = self.server.get_history(limit=10, include_replay=False)
        slim_by_id = {r["job_id"]: r for r in slim["records"]}
        self.assertNotIn("replay", slim_by_id["rep_1"])
        self.assertTrue(slim_by_id["rep_1"]["has_replay"])
        self.assertNotIn("replay", slim_by_id["rep_0"])
        self.assertFalse(slim_by_id["rep_0"]["has_replay"])

        full = self.server.get_history(limit=10)
        full_by_id = {r["job_id"]: r for r in full["records"]}
        self.assertEqual(full_by_id["rep_1"]["replay"]["smiles"], ["CCO", "c1ccccc1"])
        self.assertNotIn("has_replay", full_by_id["rep_1"])
        self.assertNotIn("replay", full_by_id["rep_0"])

        detail = self.server.get_history_record("rep_1")
        self.assertEqual(detail["replay"]["smiles"], ["CCO", "c1ccccc1"])

    def test_get_history_result_sidecar_legacy_and_missing_artifact(self):
        from fastapi import HTTPException

        # 1. Sidecar + existing output file -> succeeds
        (self.server.MODELS_DIR / "m1.joblib").write_bytes(b"bin")
        self.server.record_history(
            "sidecar_1",
            "train",
            "done",
            params={"模型": "m1"},
            result={
                "ok": True,
                "model_name": "m1",
                "model_filename": "m1.joblib",
                "metrics": {"r2": 0.93},
                "parity": [{"smiles": "CCO", "actual": 1.0, "predicted": 1.05}],
            },
        )
        reopened = self.server.get_history_result("sidecar_1")
        self.assertEqual(reopened["source"], "sidecar")
        self.assertEqual(reopened["result"]["metrics"]["r2"], 0.93)

        # Deleting the underlying model file still returns the saved sidecar with missing_files populated
        (self.server.MODELS_DIR / "m1.joblib").unlink()
        reopened_missing = self.server.get_history_result("sidecar_1")
        self.assertEqual(reopened_missing["source"], "sidecar")
        self.assertEqual(reopened_missing["result"]["metrics"]["r2"], 0.93)
        self.assertEqual(reopened_missing["missing_files"], ["m1.joblib"])

        # A legacy record without a sidecar whose output file is missing still triggers HTTP 404
        missing_rec = history.build_record(
            "legacy_missing",
            "predict",
            "done",
            params={"模型": "m_gone"},
            outputs=[{"folder": "outputs", "name": "gone.csv"}],
        )
        history.save_record(self.server.JOBS_DIR, missing_rec)
        with self.assertRaises(HTTPException) as ctx:
            self.server.get_history_result("legacy_missing")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertIn("gone.csv", ctx.exception.detail)

        # 2. Legacy predict record without sidecar -> reconstructs from outputs CSV
        pred_csv = self.server.OUTPUTS_DIR / "pred_legacy.csv"
        with pred_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "smiles", "prediction"])
            w.writerow(["Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "1.23"])
        rec = history.build_record(
            "legacy_pred",
            "predict",
            "done",
            params={"模型": "m_old"},
            outputs=[{"folder": "outputs", "name": "pred_legacy.csv"}],
        )
        history.save_record(self.server.JOBS_DIR, rec)
        legacy = self.server.get_history_result("legacy_pred")
        self.assertEqual(legacy["source"], "artifact")
        self.assertEqual(legacy["result"]["rows"][0]["name"], "Aspirin")
        self.assertAlmostEqual(legacy["result"]["rows"][0]["prediction"], 1.23)

    def test_restore_large_train_inputs_and_security_checks(self):
        from fastapi import HTTPException

        n_rows = 520
        csv_name = "train_input_big_job1.csv"
        csv_path = self.server.OUTPUTS_DIR / csv_name
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["smiles", "target"])
            for i in range(n_rows):
                w.writerow([f"C{'C' * (i % 5)}O", f"{i * 0.5:.2f}"])

        replay = {
            "engine": "windows",
            "smiles": [f"C{'C' * (i % 5)}O" for i in range(n_rows)],
            "y": [i * 0.5 for i in range(n_rows)],
            "task_type": "regression",
            "model_name": "big",
            "source_csv": csv_name,
        }
        rec = history.build_record("train_big_1", "train", "done", replay=replay)
        self.assertTrue(rec["replay"]["truncated"])
        self.assertEqual(rec["replay"]["total_rows"], n_rows)
        self.assertNotIn("smiles", rec["replay"])
        history.save_record(self.server.JOBS_DIR, rec)

        restored = self.server.get_history_record("train_big_1", restore_inputs=True)
        self.assertEqual(len(restored["replay"]["smiles"]), n_rows)
        self.assertEqual(len(restored["replay"]["y"]), n_rows)
        self.assertAlmostEqual(restored["replay"]["y"][3], 1.5)

        # Path traversal is rejected with 404
        bad_replay = {"source_csv": "../outside.csv", "task_type": "regression", "total_rows": 1}
        with self.assertRaises(HTTPException) as ctx:
            self.server._restore_train_inputs(bad_replay)
        self.assertEqual(ctx.exception.status_code, 404)

        # Missing CSV returns 404
        csv_path.unlink()
        with self.assertRaises(HTTPException) as ctx:
            self.server.get_history_record("train_big_1", restore_inputs=True)
        self.assertEqual(ctx.exception.status_code, 404)

    def test_restore_large_predict_inputs_and_security_checks(self):
        from fastapi import HTTPException

        n_rows = 520
        csv_name = "pred_demo_big_1.csv"
        csv_path = self.server.OUTPUTS_DIR / csv_name
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "smiles", "prediction", "actual", "residual"])
            for i in range(n_rows):
                nm = "'=Mol_0" if i == 0 else f"Mol_{i + 1}"
                actual = "'+ACTIVE" if i == 1 else f"{i * 0.25:.2f}"
                w.writerow([nm, f"C{'C' * (i % 5)}O", f"{i * 0.2:.2f}", actual, "0.05"])

        replay = {
            "model_name": "demo_esol",
            "smiles": [f"C{'C' * (i % 5)}O" for i in range(n_rows)],
            "names": [f"Mol_{i + 1}" for i in range(n_rows)],
            "targets": [f"{i * 0.25:.2f}" for i in range(n_rows)],
            "target_col": "logS",
            "source_csv": csv_name,
        }
        rec = history.build_record("pred_big_1", "predict", "done", replay=replay)
        self.assertTrue(rec["replay"]["truncated"])
        self.assertEqual(rec["replay"]["total_rows"], n_rows)
        self.assertNotIn("smiles", rec["replay"])
        self.assertNotIn("targets", rec["replay"])
        self.assertEqual(rec["replay"]["target_col"], "logS")
        history.save_record(self.server.JOBS_DIR, rec)

        restored = self.server.get_history_record("pred_big_1", restore_inputs=True)
        self.assertEqual(len(restored["replay"]["smiles"]), n_rows)
        self.assertEqual(len(restored["replay"]["names"]), n_rows)
        self.assertEqual(len(restored["replay"]["targets"]), n_rows)
        self.assertEqual(restored["replay"]["target_col"], "logS")
        self.assertEqual(restored["replay"]["names"][0], "=Mol_0")
        self.assertEqual(restored["replay"]["targets"][1], "+ACTIVE")
        self.assertEqual(restored["replay"]["targets"][4], "1.00")

        # Unlabeled 3-column predict CSV restores names and smiles without targets
        unlabeled_csv = "pred_demo_unlabeled.csv"
        unlabeled_path = self.server.OUTPUTS_DIR / unlabeled_csv
        with unlabeled_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "smiles", "prediction"])
            for i in range(n_rows):
                w.writerow([f"U_{i + 1}", "CCO", "0.5"])
        rec_unlabeled = history.build_record(
            "pred_big_unlabeled",
            "predict",
            "done",
            replay={
                "model_name": "demo_esol",
                "smiles": ["CCO"] * n_rows,
                "names": [f"U_{i + 1}" for i in range(n_rows)],
                "source_csv": unlabeled_csv,
            },
        )
        history.save_record(self.server.JOBS_DIR, rec_unlabeled)
        restored_u = self.server.get_history_record("pred_big_unlabeled", restore_inputs=True)
        self.assertEqual(len(restored_u["replay"]["smiles"]), n_rows)
        self.assertNotIn("targets", restored_u["replay"])

        # Row-count mismatch is rejected with 400
        with self.assertRaises(HTTPException) as ctx:
            self.server._restore_predict_inputs({"source_csv": csv_name, "total_rows": n_rows + 1})
        self.assertEqual(ctx.exception.status_code, 400)

        # Path traversal is rejected with 404
        with self.assertRaises(HTTPException) as ctx:
            self.server._restore_predict_inputs({"source_csv": "../outside.csv", "total_rows": 1})
        self.assertEqual(ctx.exception.status_code, 404)

        # Missing CSV returns 404
        csv_path.unlink()
        with self.assertRaises(HTTPException) as ctx:
            self.server.get_history_record("pred_big_1", restore_inputs=True)
        self.assertEqual(ctx.exception.status_code, 404)


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class HistoryFeaturesBrowserTests(unittest.TestCase):
    """End-to-end Playwright browser tests for all 8 requirements."""

    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1360, "height": 900})
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(5000)
        self.errors: list[str] = []
        self.models = [
            {
                "name": "esol_v1",
                "filename": "esol_v1.joblib",
                "size_kb": 42.5,
                "engine": "windows",
                "task_type": "regression",
                "n_samples": 1128,
                "cv_scores": {"kernel": 0.88, "trees": 0.85},
                "blocks": {"kernel": ["zao", "fp"], "trees": ["rdkit"]},
                "metrics": {"r2": 0.912, "rmse": 0.41},
                "created_at": "2026-12-12 10:00:00",
            },
            {
                "name": "bbbp_clf",
                "filename": "bbbp_clf.joblib",
                "size_kb": 31.0,
                "engine": "windows",
                "task_type": "classification",
                "n_samples": 800,
                "cv_scores": {"kernel": 0.91},
                "blocks": {"kernel": ["zao"]},
                "metrics": {"accuracy": 0.925, "f1_weighted": 0.921},
                "created_at": "2026-12-12 11:00:00",
            },
        ]
        self.records: list[dict] = []
        for i in range(125):
            self.records.append(
                {
                    "job_id": f"train_{i:03d}",
                    "kind": "train" if i < 120 else "encode",
                    "kind_label": "模型训练" if i < 120 else "分子编码",
                    "status": "done",
                    "engine": "windows",
                    "params": {
                        "模型": f"esol_run_{i}",
                        "任务": "regression",
                        "n_trials": 20 + (i % 3) * 10,
                        "cv": 5,
                    },
                    "summary": {
                        "任务类型": "regression",
                        "样本数": 120 + i,
                        "r2": round(0.80 + (i % 15) * 0.01, 3),
                        "rmse": round(0.55 - (i % 10) * 0.02, 3),
                    },
                    "outputs": [{"folder": "models", "name": f"esol_run_{i}.joblib"}],
                    "replay": {
                        "engine": "windows",
                        "model_name": f"esol_run_{i}",
                        "task_type": "regression",
                        "truncated": i == 0,
                        "total_rows": 520 if i == 0 else 10,
                        "source_csv": "train_input_esol_run_0.csv" if i == 0 else None,
                    },
                    "finished_text": f"2026-12-12 12:{i % 60:02d}:00",
                    "duration_sec": 12.5 + i * 0.5,
                }
            )
        self.result_responses: dict[str, tuple[int, dict]] = {
            "train_000": (
                200,
                {
                    "job_id": "train_000",
                    "kind": "train",
                    "source": "sidecar",
                    "result": {
                        "ok": True,
                        "engine": "windows",
                        "task_type": "regression",
                        "model_name": "esol_run_0",
                        "n_samples": 520,
                        "cv_scores": {"kernel": 0.89, "trees": 0.86},
                        "blocks": {"kernel": ["zao", "fp"], "trees": ["rdkit"]},
                        "metrics": {"r2": 0.91, "rmse": 0.35},
                        "parity": [
                            {"smiles": "CCO", "actual": 1.0, "predicted": 1.1},
                            {"smiles": "CCC", "actual": 2.0, "predicted": 1.9},
                        ],
                        "elapsed_sec": 12.5,
                    },
                },
            ),
            "train_001": (404, {"detail": "结果产物文件已被删除或移动：esol_run_1.joblib"}),
        }
        self.queue = {"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}
        self.job_responses: dict[str, list[tuple[int, dict]]] = {}
        self.job_poll_counts: dict[str, int] = {}
        self.hold_job_log = False
        self.held_job_routes: list = []
        self.submitted_endpoints: list[str] = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        qs = parse_qs(url.query)
        if path == "/":
            return route.fulfill(path=str(STATIC / "index.html"), content_type="text/html; charset=utf-8")
        if path.startswith("/static/"):
            target = STATIC / path.removeprefix("/static/")
            ctype = (
                "application/javascript; charset=utf-8"
                if target.suffix == ".js"
                else "text/css; charset=utf-8"
                if target.suffix == ".css"
                else "application/octet-stream"
            )
            return route.fulfill(path=str(target), content_type=ctype)
        if path == "/favicon.ico":
            return route.fulfill(status=204)
        if path == "/api/system":
            return route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "workbench_version": "0.6.0",
                        "windows": {"zao": "0.1.0"},
                        "ram": {"avail_gb": 8, "total_gb": 16},
                        "gpu": {"available": False, "device": "CPU"},
                        "windows_ready": True,
                        "wsl_ready": False,
                        "models": self.models,
                        "outputs": [],
                        "hf_cached": True,
                    }
                ),
            )
        if path == "/api/system/telemetry":
            return route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"gpu": {"available": False, "device": "CPU"}}),
            )
        if path == "/api/queue":
            return route.fulfill(status=200, content_type="application/json", body=json.dumps(self.queue))
        if path == "/api/libraries":
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({"libraries": []}))
        if path == "/api/preflight":
            return route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"eligible_count": 520, "total_count": 520, "dedup_indices": list(range(520))}),
            )
        if path == "/api/history":
            limit = int(qs.get("limit", ["50"])[0])
            offset = int(qs.get("offset", ["0"])[0])
            kind = qs.get("kind", [""])[0]
            status = qs.get("status", [""])[0]
            q = qs.get("q", [""])[0].strip().lower()
            matched = []
            for r in self.records:
                if kind and r["kind"] != kind:
                    continue
                if status and r["status"] != status:
                    continue
                if q and q not in json.dumps(r, ensure_ascii=False).lower():
                    continue
                matched.append(r)
            by_kind = {}
            by_status = {}
            for r in self.records:
                by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
                by_status[r["status"]] = by_status.get(r["status"], 0) + 1
            page_recs = matched[offset : offset + limit]
            return route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "records": page_recs,
                        "stats": {
                            "total": len(self.records),
                            "by_kind": by_kind,
                            "by_status": by_status,
                            "total_runtime_sec": 1200.0,
                        },
                        "total": len(matched),
                        "offset": offset,
                        "limit": limit,
                        "has_more": offset + len(page_recs) < len(matched),
                    }
                ),
            )
        if path.startswith("/api/history/") and path.endswith("/result"):
            jid = path.removeprefix("/api/history/").removesuffix("/result")
            status_code, payload = self.result_responses.get(jid, (404, {"detail": "Not found"}))
            return route.fulfill(status=status_code, content_type="application/json", body=json.dumps(payload))
        if path.startswith("/api/history/"):
            jid = path.removeprefix("/api/history/")
            if jid == "train_000" and qs.get("restore_inputs") == ["true"]:
                rec = dict(self.records[0])
                rec["replay"] = {
                    **rec["replay"],
                    "smiles": ["CCO"] * 520,
                    "y": [1.5] * 520,
                    "names": [f"Mol_{i+1}" for i in range(520)],
                }
                return route.fulfill(status=200, content_type="application/json", body=json.dumps(rec))
            return route.fulfill(status=404, content_type="application/json", body=json.dumps({"detail": "Not found"}))
        if path in ("/api/train", "/api/encode", "/api/predict"):
            self.submitted_endpoints.append(path)
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "job_new_1"}))
        if path.startswith("/api/jobs/"):
            jid = path.removeprefix("/api/jobs/")
            self.job_poll_counts[jid] = self.job_poll_counts.get(jid, 0) + 1
            if self.hold_job_log:
                self.held_job_routes.append((jid, route))
                return
            queue = self.job_responses.get(jid)
            if queue:
                status_code, payload = queue.pop(0) if len(queue) > 1 else queue[0]
            else:
                status_code, payload = 200, {"job_id": jid, "kind": "encode", "status": "running", "logs": ["line 1"]}
            return route.fulfill(status=status_code, content_type="application/json", body=json.dumps(payload))
        return route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True}))

    def test_history_search_pagination_compare_reopen_and_large_train_restore(self):
        self.page.click("#tab-btn-history")
        expect(self.page.locator("#history-page-info")).to_contain_text("1-50 of 125")

        # Paginate past run 100
        self.page.click("#btn-history-next")
        expect(self.page.locator("#history-page-info")).to_contain_text("51-100 of 125")
        self.page.click("#btn-history-next")
        expect(self.page.locator("#history-page-info")).to_contain_text("101-125 of 125")
        expect(self.page.locator('#history-list .history-item[data-id="train_124"]')).to_be_visible()

        # Search filters across runs
        self.page.fill("#history-search", "esol_run_118")
        self.page.press("#history-search", "Enter")
        expect(self.page.locator("#history-page-info")).to_contain_text("1-1 of 1")
        expect(self.page.locator('#history-list .history-item[data-id="train_118"]')).to_be_visible()

        # Clear search and compare two train runs
        self.page.fill("#history-search", "")
        self.page.press("#history-search", "Enter")
        expect(self.page.locator("#history-page-info")).to_contain_text("1-50 of 125")

        self.page.check('.history-select-cb[data-select-id="train_000"]')
        expect(self.page.locator("#history-compare-bar")).to_be_visible()
        expect(self.page.locator("#btn-history-compare")).to_be_disabled()

        self.page.check('.history-select-cb[data-select-id="train_001"]')
        expect(self.page.locator("#btn-history-compare")).to_be_enabled()
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        expect(self.page.locator("#history-compare-body")).to_contain_text("train_000")
        expect(self.page.locator("#history-compare-body")).to_contain_text("train_001")
        expect(self.page.locator("#history-compare-body .compare-delta")).to_have_count(4)
        self.page.click("#btn-history-compare-close")
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()

        # View results reopens train results without submitting a new job
        self.page.click('.history-item[data-id="train_000"] summary')
        self.page.click('[data-view-result="train_000"]')
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#train-results")).to_be_visible()
        expect(self.page.locator("#parity-svg-wrap svg")).to_be_visible()
        self.assertEqual(self.submitted_endpoints, [])

        # Missing artifact shows error toast
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="train_001"] summary')
        self.page.click('[data-view-result="train_001"]')
        expect(self.page.locator("#global-toast")).to_contain_text("esol_run_1.joblib")

        # Load parameters on >500-row train run restores 520 rows
        self.page.click('.history-item[data-id="train_000"] summary')
        self.page.click('[data-replay-load="train_000"]')
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#train-dataset-status")).to_contain_text("520")

    def test_history_compare_drawer_dialog_focus_management(self):
        self.page.click("#tab-btn-history")
        expect(self.page.locator("#history-page-info")).to_contain_text("1-50 of 125")

        self.page.check('.history-select-cb[data-select-id="train_000"]')
        self.page.check('.history-select-cb[data-select-id="train_001"]')
        self.page.check('.history-select-cb[data-select-id="train_002"]')
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()

        self.assertTrue(self.page.evaluate("Boolean(document.getElementById('history-compare-drawer')?.open)"))
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-history-compare-close")

        # Tab never enters inert background controls (native <dialog> wraps via browser chrome/body)
        seen_in_drawer = set()
        for _ in range(25):
            self.page.keyboard.press("Tab")
            info = self.page.evaluate(
                """() => {
                    const d = document.getElementById('history-compare-drawer');
                    const a = document.activeElement;
                    return {
                        inside: Boolean(d && d.contains(a)),
                        isBody: a === document.body,
                        tag: a ? a.tagName : null,
                        id: a ? a.id : null,
                        outer: a ? a.outerHTML.slice(0, 120) : null,
                    };
                }"""
            )
            self.assertTrue(
                info["inside"] or info["isBody"],
                f"Focus escaped #history-compare-drawer to inert background element: {info['outer']}",
            )
            if info["inside"]:
                seen_in_drawer.add((info["tag"], info["id"]))
        self.assertGreaterEqual(len(seen_in_drawer), 3)

        # Global shortcuts (Ctrl+K) do not fire while the drawer is open
        self.page.keyboard.press("Control+k")
        self.assertFalse(self.page.evaluate("Boolean(document.getElementById('command-palette')?.open)"))

        # Escape closes the drawer from anywhere inside and restores focus to trigger button
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        expect(self.page.locator("#btn-history-compare")).to_be_focused()

        # Reopen with 3 runs; removing one focuses an adjacent [data-compare-remove] button
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        self.page.click('[data-compare-remove="train_001"]')
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        expect(self.page.locator('[data-compare-remove="train_002"]')).to_be_focused()

        # Removing another leaves 1 run -> drawer auto-closes and focuses #btn-history-clear-selection (not BODY)
        self.page.click('[data-compare-remove="train_002"]')
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        expect(self.page.locator("#btn-history-compare")).to_be_disabled()
        expect(self.page.locator("#btn-history-clear-selection")).to_be_focused()

    def test_model_dropdown_and_summary_strip(self):
        self.page.click("#tab-btn-train")
        opt_text = self.page.locator('#pred-model-select option[value="esol_v1"]').text_content()
        self.assertIn("N=1128", opt_text)
        self.assertIn("R2 0.912", opt_text)
        expect(self.page.locator("#pred-model-summary")).to_be_visible()
        expect(self.page.locator("#pred-model-summary")).to_contain_text("1128 samples")
        expect(self.page.locator("#pred-model-summary")).to_contain_text("zao+fp")

        self.page.select_option("#pred-model-select", "bbbp_clf")
        expect(self.page.locator("#pred-model-summary")).to_contain_text("800 samples")
        expect(self.page.locator("#pred-model-summary")).to_contain_text("ACCURACY")

    def test_tab_badges_document_title_and_visibility_throttling(self):
        self.job_responses["job_new_1"] = [
            (200, {"job_id": "job_new_1", "kind": "encode", "status": "running", "logs": ["Running..."], "progress": {"phase": "encoding", "current": 1, "total": 4, "percent": 25}}),
            (200, {"job_id": "job_new_1", "kind": "encode", "status": "running", "logs": ["Still running..."], "progress": {"phase": "encoding", "current": 2, "total": 4, "percent": 50}}),
            (
                200,
                {
                    "job_id": "job_new_1",
                    "kind": "encode",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "valid_count": 2,
                        "total_count": 2,
                        "dim": 256,
                        "elapsed_sec": 1.1,
                        "peak_vram_mib": 0,
                        "engine": "windows",
                        "conformer_backend": "rdkit",
                        "output_npy_name": "enc.npy",
                        "output_csv_name": "enc.csv",
                        "cosine": {"names": [], "matrix": []},
                        "pca": {"points": [], "explained_ratio": []},
                        "rows": [],
                    },
                },
            ),
        ]
        # Start an encode job, then immediately switch to History tab
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.page.click("#btn-run-encode")
        self.page.click("#tab-btn-history")

        # While running, encode tab shows running badge and title shows running
        expect(self.page.locator("#tab-badge-encode")).to_have_class("tab-status-badge is-running")
        self.assertIn("running", self.page.title().lower())

        # Simulate document.hidden = true -> polling pauses
        self.page.evaluate(
            """() => {
                Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
                document.dispatchEvent(new Event('visibilitychange'));
            }"""
        )
        count_when_hidden = self.job_poll_counts.get("job_new_1", 0)
        time.sleep(0.9)
        self.assertLessEqual(self.job_poll_counts.get("job_new_1", 0), count_when_hidden + 1)

        # Resume visibility -> polls immediately and finishes
        self.page.evaluate(
            """() => {
                Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });
                document.dispatchEvent(new Event('visibilitychange'));
            }"""
        )
        expect(self.page.locator("#tab-badge-encode")).to_have_class("tab-status-badge is-done")
        self.assertIn("done", self.page.title().lower())

        # Visiting encode tab clears unread badge and restores title
        self.page.click("#tab-btn-encode")
        expect(self.page.locator("#tab-badge-encode")).to_have_class("tab-status-badge hidden")
        self.assertNotIn("done", self.page.title().lower())

    def test_queue_log_loading_placeholder_before_response(self):
        self.queue = {
            "running": {
                "job_id": "q_run_1",
                "kind": "encode",
                "label": "Encode 5 molecules",
                "job_status": "running",
                "running_sec": 3.0,
                "cancellable": True,
                "progress": {"phase": "encoding", "current": 1, "total": 5, "percent": 20},
            },
            "queued": [],
            "background": [],
            "total": 1,
            "active_total": 1,
        }
        self.hold_job_log = True
        self.page.click("#tab-btn-history")
        expect(self.page.locator("#btn-queue-toggle-log")).to_be_visible()
        self.page.click("#btn-queue-toggle-log")
        expect(self.page.locator("#queue-running-log-box")).to_be_visible()
        expect(self.page.locator("#queue-running-log-box")).to_have_text("Loading…")
        expect(self.page.locator("#queue-running-log-box")).to_have_attribute("aria-busy", "true")

        # Release held response(s)
        self.assertTrue(self.held_job_routes)
        self.hold_job_log = False
        while self.held_job_routes:
            _jid, held = self.held_job_routes.pop(0)
            held.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"job_id": "q_run_1", "kind": "encode", "status": "running", "logs": ["[12:00:01] Batch 1/5"]}),
            )
        expect(self.page.locator("#queue-running-log-box")).to_contain_text("Batch 1/5")
        expect(self.page.locator("#queue-running-log-box")).to_have_attribute("aria-busy", "false")

    def test_compare_drawer_metric_polarity_baseline_swap_and_actions(self):
        # Insert two regression train runs with explicit polarity tradeoffs
        self.records.insert(
            0,
            {
                "job_id": "train_pol_b",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "pol_b", "任务": "regression"},
                "summary": {
                    "任务类型": "regression",
                    "样本数": 140,
                    "r2": 0.85,
                    "rmse": 0.30,
                    "mae": 0.20,
                },
                "outputs": [{"folder": "models", "name": "pol_b.joblib"}],
                "replay": {
                    "engine": "windows",
                    "model_name": "pol_b",
                    "task_type": "regression",
                    "smiles": ["CCO", "CCC"],
                    "y": [1.0, 2.0],
                },
                "finished_text": "2026-12-12 14:02:00",
                "duration_sec": 25.0,
            },
        )
        self.records.insert(
            0,
            {
                "job_id": "train_pol_a",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "pol_a", "任务": "regression"},
                "summary": {
                    "任务类型": "regression",
                    "样本数": 120,
                    "r2": 0.90,
                    "rmse": 0.45,
                    "mae": 0.32,
                },
                "outputs": [{"folder": "models", "name": "pol_a.joblib"}],
                "replay": {
                    "engine": "windows",
                    "model_name": "pol_a",
                    "task_type": "regression",
                    "smiles": ["CCO", "CCC"],
                    "y": [1.0, 2.0],
                },
                "finished_text": "2026-12-12 14:01:00",
                "duration_sec": 15.0,
            },
        )
        self.result_responses["train_pol_b"] = (
            200,
            {
                "job_id": "train_pol_b",
                "kind": "train",
                "source": "sidecar",
                "result": {
                    "ok": True,
                    "engine": "windows",
                    "task_type": "regression",
                    "model_name": "pol_b",
                    "n_samples": 140,
                    "cv_scores": {"kernel": 0.85},
                    "blocks": {"kernel": ["zao"]},
                    "metrics": {"r2": 0.85, "rmse": 0.30, "mae": 0.20},
                    "parity": [{"smiles": "CCO", "actual": 1.0, "predicted": 1.05}],
                    "elapsed_sec": 25.0,
                },
            },
        )

        self.page.click("#tab-btn-history")
        self.page.check('.history-select-cb[data-select-id="train_pol_a"]')
        self.page.check('.history-select-cb[data-select-id="train_pol_b"]')
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()

        # Verify column 0 is baseline and column 1 has "Set as baseline", and no auto-run buttons exist
        headers = self.page.locator("#history-compare-body thead th")
        expect(headers.nth(1).locator(".compare-baseline-badge")).to_have_text("Baseline")
        expect(headers.nth(1).locator("[data-compare-baseline]")).to_have_count(0)
        expect(headers.nth(2).locator("[data-compare-baseline='train_pol_b']")).to_have_text("Set as baseline")
        expect(self.page.locator("#history-compare-body [data-replay-run]")).to_have_count(0)

        def row_delta(field_text: str):
            row = self.page.locator("#history-compare-body tbody tr", has=self.page.locator("th", has_text=field_text)).first
            return row.locator("td").nth(1).locator(".compare-delta")

        # train_pol_b vs train_pol_a:
        # duration_sec: 25 vs 15 (+10) -> worse
        # rmse: 0.30 vs 0.45 (-0.15) -> better
        # mae: 0.20 vs 0.32 (-0.12) -> better
        # r2: 0.85 vs 0.90 (-0.05) -> worse
        # 样本数 (translated to "Samples" in EN): 140 vs 120 (+20) -> neutral
        expect(row_delta("Duration")).to_have_class("compare-delta worse")
        expect(row_delta("Duration")).to_have_text("+10")
        expect(row_delta("rmse")).to_have_class("compare-delta better")
        expect(row_delta("rmse")).to_have_text("-0.15")
        expect(row_delta("mae")).to_have_class("compare-delta better")
        expect(row_delta("mae")).to_have_text("-0.12")
        expect(row_delta("r2")).to_have_class("compare-delta worse")
        expect(row_delta("r2")).to_have_text("-0.05")
        expect(row_delta("Samples")).to_have_class("compare-delta neutral")
        expect(row_delta("Samples")).to_have_text("+20")

        # Swap baseline to train_pol_b
        self.page.click('[data-compare-baseline="train_pol_b"]')
        expect(headers.nth(1)).to_contain_text("train_pol_b")
        expect(headers.nth(1).locator(".compare-baseline-badge")).to_have_text("Baseline")
        expect(headers.nth(2)).to_contain_text("train_pol_a")
        expect(row_delta("Duration")).to_have_class("compare-delta better")
        expect(row_delta("Duration")).to_have_text("-10")
        expect(row_delta("rmse")).to_have_class("compare-delta worse")
        expect(row_delta("rmse")).to_have_text("+0.15")
        expect(row_delta("mae")).to_have_class("compare-delta worse")
        expect(row_delta("mae")).to_have_text("+0.12")
        expect(row_delta("r2")).to_have_class("compare-delta better")
        expect(row_delta("r2")).to_have_text("+0.05")
        expect(row_delta("Samples")).to_have_class("compare-delta neutral")
        expect(row_delta("Samples")).to_have_text("-20")

        # Escape restores focus to trigger button
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-history-compare")

        # Reopen drawer and click "View results" -> closes drawer, opens train panel, lets tab own focus
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        self.page.click('[data-compare-view-result="train_pol_b"]')
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#train-results")).to_be_visible()
        self.assertNotEqual(self.page.evaluate("document.activeElement?.id"), "btn-history-compare")
        self.assertEqual(self.submitted_endpoints, [])

        # Return to History, compare 4 runs, verify compact actions and "Load parameters"
        self.page.click("#tab-btn-history")
        self.page.check('.history-select-cb[data-select-id="train_000"]')
        self.page.check('.history-select-cb[data-select-id="train_001"]')
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        expect(self.page.locator("#history-compare-body thead th")).to_have_count(5)
        # Verify compact 4-run header action buttons are rendered with non-zero dimensions and no overflow clipping
        btn_boxes = self.page.locator("#history-compare-body .compare-col-btn").evaluate_all(
            "els => els.map(el => ({ text: el.textContent.trim(), w: el.getBoundingClientRect().width, h: el.getBoundingClientRect().height }))"
        )
        self.assertGreaterEqual(len(btn_boxes), 8)
        for box in btn_boxes:
            self.assertGreater(box["w"], 20, f"Button too narrow / clipped: {box}")
            self.assertGreater(box["h"], 14, f"Button too short / clipped: {box}")
        self.page.click('[data-compare-load-params="train_000"]')
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#train-dataset-status")).to_contain_text("520")
        self.assertEqual(self.submitted_endpoints, [])

    def test_compare_drawer_encode_metric_polarity(self):
        self.records.insert(
            0,
            {
                "job_id": "enc_b",
                "kind": "encode",
                "kind_label": "分子编码",
                "status": "done",
                "engine": "windows",
                "params": {"前缀": "enc_b"},
                "summary": {
                    "有效分子": "48 / 50",
                    "维度": "256D",
                    "耗时": "18.5 s",
                    "峰值显存": "1024 MiB",
                    "预测分子": 60,
                },
                "outputs": [],
                "replay": {"engine": "windows", "save_prefix": "enc_b"},
                "finished_text": "2026-12-12 15:02:00",
                "duration_sec": 19.0,
            },
        )
        self.records.insert(
            0,
            {
                "job_id": "enc_a",
                "kind": "encode",
                "kind_label": "分子编码",
                "status": "done",
                "engine": "windows",
                "params": {"前缀": "enc_a"},
                "summary": {
                    "有效分子": "45 / 50",
                    "维度": "256D",
                    "耗时": "12.0 s",
                    "峰值显存": "1536 MiB",
                    "预测分子": 50,
                },
                "outputs": [],
                "replay": {"engine": "windows", "save_prefix": "enc_a"},
                "finished_text": "2026-12-12 15:01:00",
                "duration_sec": 12.5,
            },
        )

        self.page.click("#tab-btn-history")
        self.page.check('.history-select-cb[data-select-id="enc_a"]')
        self.page.check('.history-select-cb[data-select-id="enc_b"]')
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()

        def row_delta(field_text: str):
            row = self.page.locator("#history-compare-body tbody tr", has=self.page.locator("th", has_text=field_text)).first
            return row.locator("td").nth(1).locator(".compare-delta")

        # duration_sec (+6.5) -> worse, 耗时/Elapsed (+6.5) -> worse, 峰值显存/Peak VRAM (-512) -> better, 预测分子 -> neutral
        expect(row_delta("Duration")).to_have_class("compare-delta worse")
        expect(row_delta("Elapsed")).to_have_class("compare-delta worse")
        expect(row_delta("Peak VRAM")).to_have_class("compare-delta better")
        expect(row_delta("Predicted")).to_have_class("compare-delta neutral")

    def test_reopen_egmof_cif_and_predict_results(self):
        self.records.insert(
            0,
            {
                "job_id": "pred_reopen_1",
                "kind": "predict",
                "kind_label": "性质预测",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "esol_v1"},
                "summary": {"预测分子": 1},
                "outputs": [{"folder": "outputs", "name": "pred_reopen_1.csv"}],
                "replay": {"engine": "windows", "model_name": "esol_v1", "smiles": ["CCO"]},
                "finished_text": "2026-12-12 16:02:00",
                "duration_sec": 2.1,
            },
        )
        self.records.insert(
            0,
            {
                "job_id": "egmof_cif_1",
                "kind": "egmof_cif",
                "kind_label": "MOF CIF 组装",
                "status": "done",
                "engine": "windows",
                "params": {"优化": "mmff"},
                "summary": {"成功组装": "2 / 2"},
                "outputs": [{"folder": "outputs", "name": "egmof_cifs_demo.zip"}],
                "replay": {},
                "finished_text": "2026-12-12 16:01:00",
                "duration_sec": 8.4,
            },
        )
        self.result_responses["egmof_cif_1"] = (
            200,
            {
                "job_id": "egmof_cif_1",
                "kind": "egmof_cif",
                "source": "sidecar",
                "result": {
                    "ok": True,
                    "zip_filename": "egmof_cifs_demo.zip",
                    "assembled": 2,
                    "total": 2,
                },
            },
        )
        self.result_responses["pred_reopen_1"] = (
            200,
            {
                "job_id": "pred_reopen_1",
                "kind": "predict",
                "source": "sidecar",
                "result": {
                    "ok": True,
                    "model_name": "esol_v1",
                    "task_type": "regression",
                    "output_csv_name": "pred_reopen_1.csv",
                    "rows": [{"index": 0, "name": "Ethanol", "smiles": "CCO", "prediction": -0.32}],
                },
            },
        )

        # Fresh session: #egmof-mof-results starts hidden
        self.assertTrue(self.page.locator("#egmof-mof-results").evaluate("el => el.classList.contains('hidden')"))

        # Reopen egmof_cif -> unhides #egmof-mof-results and #dl-egmof-cif-zip
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="egmof_cif_1"] summary')
        self.page.click('[data-view-result="egmof_cif_1"]')
        expect(self.page.locator("#panel-egmof")).to_have_class("tab-panel active")
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()
        expect(self.page.locator("#dl-egmof-cif-zip")).to_be_visible()
        expect(self.page.locator("#dl-egmof-cif-zip")).to_have_attribute(
            "href", "/api/download/outputs/egmof_cifs_demo.zip"
        )

        # Reopen predict -> activates train tab, renders predictions, and scrolls #card-predict into view
        self.page.evaluate(
            """() => {
                window.__predictScrollCalls = [];
                const card = document.getElementById("card-predict");
                const orig = card.scrollIntoView.bind(card);
                card.scrollIntoView = (opts) => {
                    window.__predictScrollCalls.push(opts || true);
                    return orig(opts);
                };
            }"""
        )
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="pred_reopen_1"] summary')
        self.page.click('[data-view-result="pred_reopen_1"]')
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-results")).to_contain_text("Ethanol")
        scroll_calls = self.page.evaluate("window.__predictScrollCalls")
        self.assertEqual(scroll_calls, [{"behavior": "smooth", "block": "nearest"}])

    def test_history_card_checkbox_outside_summary_keyboard_and_target_size(self):
        self.page.click("#tab-btn-history")
        card = self.page.locator('#history-list .history-item[data-id="train_000"]')
        expect(card).to_be_visible()

        cb = card.locator("> input.history-select-cb")
        details = card.locator("> details.history-details")
        summary = details.locator("> summary")
        expect(cb).to_be_visible()
        expect(summary).to_be_visible()

        # Checkbox is a sibling of <details>, and <summary> contains no interactive descendants
        structure = card.evaluate(
            """(el) => {
                const kids = Array.from(el.children).map((c) => c.tagName.toLowerCase());
                const sum = el.querySelector("details.history-details > summary");
                const nestedInteractive = sum
                    ? sum.querySelectorAll("input, button, a[href], select, textarea, [tabindex]").length
                    : -1;
                return { tag: el.tagName.toLowerCase(), kids, nestedInteractive };
            }"""
        )
        self.assertEqual(structure["tag"], "div")
        self.assertEqual(structure["kids"], ["input", "details"])
        self.assertEqual(structure["nestedInteractive"], 0)

        # Keyboard Tab order: checkbox -> summary; Space toggles checkbox without opening details
        cb.focus()
        self.page.keyboard.press("Space")
        expect(cb).to_be_checked()
        self.assertFalse(details.evaluate("el => el.open"))

        self.page.keyboard.press("Tab")
        focused_is_summary = summary.evaluate("el => document.activeElement === el")
        self.assertTrue(focused_is_summary, "Tab from checkbox should move focus to <summary>")

        # Space opens <details> and Enter closes <details> without toggling checkbox
        self.page.keyboard.press("Space")
        self.assertTrue(details.evaluate("el => el.open"))
        expect(cb).to_be_checked()

        self.page.keyboard.press("Enter")
        self.assertFalse(details.evaluate("el => el.open"))
        expect(cb).to_be_checked()

        # Target size >= 24x24 CSS px and non-overlapping with <summary> on desktop & mobile
        axe_candidates = [
            os.environ.get("AXE_CORE_PATH", ""),
            str(ROOT / "node_modules" / "axe-core" / "axe.min.js"),
        ]
        axe_path = next((Path(p) for p in axe_candidates if p and Path(p).is_file()), None)
        axe_source = axe_path.read_text(encoding="utf-8") if axe_path else None

        for label, viewport in (("desktop", {"width": 1280, "height": 900}), ("mobile", {"width": 390, "height": 844})):
            self.page.set_viewport_size(viewport)
            cb_box = cb.bounding_box()
            sum_box = summary.bounding_box()
            self.assertIsNotNone(cb_box, f"{label}: checkbox bounding box missing")
            self.assertIsNotNone(sum_box, f"{label}: summary bounding box missing")
            self.assertGreaterEqual(cb_box["width"], 24.0, f"{label}: checkbox width < 24px: {cb_box}")
            self.assertGreaterEqual(cb_box["height"], 24.0, f"{label}: checkbox height < 24px: {cb_box}")
            self.assertLessEqual(
                cb_box["x"] + cb_box["width"],
                sum_box["x"] + 0.5,
                f"{label}: checkbox overlaps summary horizontally: cb={cb_box}, summary={sum_box}",
            )

            if axe_source:
                self.page.add_script_tag(content=axe_source)
                violations = self.page.evaluate(
                    """async () => {
                        const res = await window.axe.run("#history-list", {
                            runOnly: { type: "rule", values: ["nested-interactive", "target-size"] },
                        });
                        return res.violations.map((v) => ({ id: v.id, nodes: v.nodes.length }));
                    }"""
                )
                self.assertEqual(violations, [], f"{label}: axe-core violations: {violations}")

    def test_history_include_replay_false_and_on_demand_replay_fetch(self):
        history_queries: list[dict[str, list[str]]] = []
        detail_calls: list[tuple[str, bool]] = []

        slim_records = [
            {
                "job_id": "slim_enc",
                "kind": "encode",
                "kind_label": "分子编码",
                "status": "done",
                "engine": "windows",
                "finished_text": "2026-12-15 10:00:00",
                "duration_sec": 3.0,
                "params": {"前缀": "slim_prefix"},
                "summary": {"分子数": 2},
                "outputs": [],
                "has_replay": True,
            },
            {
                "job_id": "slim_no_rep",
                "kind": "encode",
                "kind_label": "分子编码",
                "status": "done",
                "engine": "windows",
                "finished_text": "2026-12-15 09:59:00",
                "duration_sec": 2.0,
                "params": {"前缀": "no_replay_prefix"},
                "summary": {"分子数": 1},
                "outputs": [],
                "has_replay": False,
            },
            {
                "job_id": "slim_train_trunc",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "done",
                "engine": "windows",
                "finished_text": "2026-12-15 09:58:00",
                "duration_sec": 12.0,
                "params": {"模型": "slim_big_model"},
                "summary": {"r2": 0.91},
                "outputs": [],
                "has_replay": True,
            },
            {
                "job_id": "slim_scaf_trunc",
                "kind": "scaffold",
                "kind_label": "骨架划分",
                "status": "done",
                "engine": "windows",
                "finished_text": "2026-12-15 09:57:00",
                "duration_sec": 4.0,
                "params": {},
                "summary": {},
                "outputs": [],
                "has_replay": True,
            },
            {
                "job_id": "slim_fail",
                "kind": "encode",
                "kind_label": "分子编码",
                "status": "done",
                "engine": "windows",
                "finished_text": "2026-12-15 09:56:00",
                "duration_sec": 1.0,
                "params": {"前缀": "fail_prefix"},
                "summary": {},
                "outputs": [],
                "has_replay": True,
            },
        ]

        def slim_handler(route):
            url = urlsplit(route.request.url)
            path = url.path
            qs = parse_qs(url.query)
            if path == "/api/history":
                history_queries.append(qs)
                kind = qs.get("kind", [""])[0]
                status = qs.get("status", [""])[0]
                q = qs.get("q", [""])[0].strip().lower()
                matched = [
                    r for r in slim_records
                    if (not kind or r["kind"] == kind)
                    and (not status or r["status"] == status)
                    and (not q or q in json.dumps(r, ensure_ascii=False).lower())
                ]
                return route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "records": matched,
                        "stats": {
                            "total": len(slim_records),
                            "by_kind": {"encode": 3, "train": 1, "scaffold": 1},
                            "by_status": {"done": 5},
                            "total_runtime_sec": 22.0,
                        },
                        "total": len(matched),
                        "offset": 0,
                        "limit": 50,
                        "has_more": False,
                    }),
                )
            if path.startswith("/api/history/"):
                jid = path.removeprefix("/api/history/")
                restore = qs.get("restore_inputs") == ["true"]
                detail_calls.append((jid, restore))
                if jid == "slim_enc":
                    return route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps({
                            **slim_records[0],
                            "replay": {
                                "engine": "windows",
                                "save_prefix": "slim_prefix",
                                "smiles": ["CCO", "CCC"],
                                "names": ["Ethanol", "Propane"],
                            },
                        }),
                    )
                if jid == "slim_train_trunc":
                    replay = {
                        "engine": "windows",
                        "model_name": "slim_big_model",
                        "task_type": "regression",
                        "truncated": True,
                        "total_rows": 520,
                        "source_csv": "train_big.csv",
                    }
                    if restore:
                        replay.update({
                            "smiles": ["CCO"] * 520,
                            "y": [1.0] * 520,
                            "names": [f"M_{i}" for i in range(520)],
                        })
                    return route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps({**slim_records[2], "replay": replay}),
                    )
                if jid == "slim_scaf_trunc":
                    replay = {
                        "engine": "windows",
                        "scaffold_type": "murcko",
                        "split_mode": "shuffle",
                        "test_size": 0.2,
                        "truncated": True,
                        "total_rows": 2,
                        "source_csv": "scaf_big.csv",
                        "target_col": "logS",
                        "csv_target_col": "logS",
                    }
                    if restore:
                        replay.update({
                            "smiles": ["CCO", "c1ccccc1"],
                            "names": ["A", "B"],
                            "targets": ["-1.5", "0.2"],
                        })
                    return route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps({**slim_records[3], "replay": replay}),
                    )
                return route.fulfill(
                    status=404,
                    content_type="application/json",
                    body=json.dumps({"detail": "找不到该历史记录"}),
                )
            return route.fallback()

        self.page.route("http://workbench.test/api/history**", slim_handler)

        # Open History tab, filter by kind, status, and search -> all must pass include_replay=false
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            self.page.click("#tab-btn-history")
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            self.page.click('#history-kind-chips button[data-kind="encode"]')
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            self.page.select_option("#history-status", "done")
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            self.page.fill("#history-search", "slim")
            self.page.press("#history-search", "Enter")
        # Reset filters to view all 5 slim records
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            self.page.fill("#history-search", "")
            self.page.press("#history-search", "Enter")
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            self.page.click('#history-kind-chips button[data-kind=""]')

        self.assertGreaterEqual(len(history_queries), 5)
        for qs in history_queries:
            self.assertEqual(qs.get("include_replay"), ["false"])

        # Replay buttons shown for has_replay=True and hidden for has_replay=False
        expect(self.page.locator('[data-replay-load="slim_enc"]')).to_have_count(1)
        expect(self.page.locator('[data-replay-run="slim_enc"]')).to_have_count(1)
        expect(self.page.locator('[data-replay-load="slim_no_rep"]')).to_have_count(0)
        expect(self.page.locator('[data-replay-run="slim_no_rep"]')).to_have_count(0)

        # Compare drawer shows Load params for slim records
        self.page.locator('.history-select-cb[data-select-id="slim_enc"]').check()
        self.page.locator('.history-select-cb[data-select-id="slim_fail"]').check()
        self.page.click("#btn-history-compare")
        expect(self.page.locator('[data-compare-load-params="slim_enc"]')).to_be_visible()
        self.page.click("#btn-history-compare-close")

        # Command palette includes slim replayable records without error
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette-list")).to_contain_text("slim_prefix")
        self.page.keyboard.press("Escape")

        # 1. Load replay on slim encode record -> fetches /api/history/slim_enc on demand
        self.page.click('.history-item[data-id="slim_enc"] summary')
        self.page.click('[data-replay-load="slim_enc"]')
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        expect(self.page.locator("#enc-prefix")).to_have_value("slim_prefix")
        self.assertIn(("slim_enc", False), detail_calls)

        # 2. Load replay on slim truncated train record -> fetches detail then ?restore_inputs=true
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="slim_train_trunc"] summary')
        self.page.click('[data-replay-load="slim_train_trunc"]')
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#tr-model-name")).to_have_value("slim_big_model")
        self.assertIn(("slim_train_trunc", False), detail_calls)
        self.assertIn(("slim_train_trunc", True), detail_calls)

        # 3. Load replay on slim truncated scaffold record -> fetches detail then ?restore_inputs=true
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="slim_scaf_trunc"] summary')
        self.page.click('[data-replay-load="slim_scaf_trunc"]')
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")
        self.assertIn(("slim_scaf_trunc", False), detail_calls)
        self.assertIn(("slim_scaf_trunc", True), detail_calls)

        # 4. Failed detail fetch shows error toast
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="slim_fail"] summary')
        self.page.click('[data-replay-load="slim_fail"]')
        expect(self.page.locator(".toast.error").last).to_contain_text("找不到该历史记录")
        self.assertIn(("slim_fail", False), detail_calls)


if __name__ == "__main__":
    unittest.main()
