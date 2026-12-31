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

    def test_query_records_with_stats_global_batch_counts_and_batch_id_filter(self):
        # Create 70 records where batch_a spans page 1 (newest) and page 2 (older)
        for i in range(70):
            if i in (0, 1, 2, 65, 66, 67):
                params = {"batch_id": "wl-batch-span", "name": f"Mol_{i}", "smiles": "C" * (i % 5 + 1)}
                kind = "quantum"
            elif i in (10, 11):
                params = {"batch_id": "wl-batch-other", "name": f"Other_{i}", "smiles": "O"}
                kind = "quantum"
            else:
                params = {"模型": f"model_{i}"}
                kind = "train"
            self._save(f"rec_{i:03d}", i, kind=kind, params=params)

        page1, stats, total, batch_counts = history.query_records_with_stats(
            self.jobs, limit=50, offset=0, include_batch_counts=True
        )
        self.assertEqual(len(page1), 50)
        self.assertEqual(total, 70)
        self.assertEqual(stats["total"], 70)
        self.assertEqual(batch_counts, {"wl-batch-span": 6, "wl-batch-other": 2})

        # Filtering by batch_id returns all 6 members across page boundaries while preserving global batch_counts
        batch_recs, _b_stats, batch_total, b_counts = history.query_records_with_stats(
            self.jobs, limit=300, offset=0, batch_id="wl-batch-span", include_batch_counts=True
        )
        self.assertEqual(batch_total, 6)
        self.assertEqual(len(batch_recs), 6)
        self.assertEqual(
            [r["job_id"] for r in batch_recs],
            ["rec_067", "rec_066", "rec_065", "rec_002", "rec_001", "rec_000"],
        )
        self.assertEqual(b_counts, {"wl-batch-span": 6, "wl-batch-other": 2})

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

    def test_log_sidecar_lifecycle_bounds_and_cleanup(self):
        # 1. Line cap and byte cap preserve tail and prepend truncation notice
        many_lines = [f"[12:00:{i:02d}] step {i}" for i in range(60)]
        bounded, truncated = history.bound_log_lines(many_lines, max_lines=10, max_bytes=4096)
        self.assertTrue(truncated)
        self.assertLessEqual(len(bounded), 10)
        self.assertIn("truncated", bounded[0])
        self.assertEqual(bounded[-1], many_lines[-1])

        big_lines = ["[12:00:00] " + ("中" * 300) for _ in range(5)]
        bounded_b, truncated_b = history.bound_log_lines(big_lines, max_lines=50, max_bytes=256)
        self.assertTrue(truncated_b)
        self.assertLessEqual(len("\n".join(bounded_b).encode("utf-8")), 256)
        self.assertIn("truncated", bounded_b[0])

        # 2. Save, load, build_record metadata, and exclusion from list/stats
        self._save("log_a", 1, status="error", error="boom", has_logs=True, log_lines=2)
        self._save("log_b", 2, status="cancelled", error="cancelled", has_logs=True, log_lines=1)
        history.save_log_sidecar(self.jobs, "log_a", ["[10:00:01] start", "[10:00:02] RuntimeError: boom"])
        history.save_log_sidecar(self.jobs, "log_b", ["[10:01:00] cancelled by user"])

        recs, stats, total = history.query_records_with_stats(self.jobs, limit=50)
        self.assertEqual(total, 2)
        self.assertEqual(stats["total"], 2)
        self.assertEqual([r["job_id"] for r in recs], ["log_b", "log_a"])
        self.assertTrue(recs[1]["has_logs"])
        self.assertEqual(recs[1]["log_lines"], 2)
        self.assertNotIn("logs", recs[1])

        self.assertEqual(
            history.load_log_sidecar(self.jobs, "log_a"),
            ["[10:00:01] start", "[10:00:02] RuntimeError: boom"],
        )

        # 3. Delete removes .log.txt sidecar
        self.assertTrue(history.delete_record(self.jobs, "log_a"))
        self.assertIsNone(history.load_log_sidecar(self.jobs, "log_a"))

        # 4. Prune removes oldest record's .log.txt sidecar
        self._save("log_c", 3, status="done", has_logs=True, log_lines=1)
        history.save_log_sidecar(self.jobs, "log_c", ["[10:02:00] done"])
        self.assertEqual(history.prune_records(self.jobs, keep=1), 1)
        self.assertIsNone(history.load_log_sidecar(self.jobs, "log_b"))
        self.assertEqual(history.load_log_sidecar(self.jobs, "log_c"), ["[10:02:00] done"])

        # 5. Clear removes records, sidecars, and orphaned .log.txt files
        orphan = history.history_dir(self.jobs) / "orphan_job.log.txt"
        orphan.write_text("[10:03:00] orphan", encoding="utf-8")
        history.clear_records(self.jobs)
        self.assertIsNone(history.load_log_sidecar(self.jobs, "log_c"))
        self.assertFalse(orphan.exists())

    def test_project_record_quantum_projects_name_and_smiles_without_cloning_replay(self):
        from unittest import mock

        legacy_atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.757, 0.586, 0.0], ["H", -0.757, 0.586, 0.0]]
        rec_legacy = history.build_record(
            "q_legacy",
            "quantum",
            "done",
            params={"method": "B3LYP", "basis": "6-31g*", "atoms": 3, "electrons": 10},
            summary={"model": "RKS", "method": "B3LYP", "basis": "6-31g*"},
            replay={
                "name": "Water",
                "smiles": "O",
                "atoms": legacy_atoms,
                "method": "B3LYP",
                "basis": "6-31g*",
            },
        )
        rec_new = history.build_record(
            "q_new",
            "quantum",
            "done",
            params={"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "method": "PBE0", "basis": "def2-svp"},
            summary={"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "model": "RKS", "method": "PBE0", "basis": "def2-svp"},
            replay={
                "name": "OtherName",
                "smiles": "C",
                "atoms": legacy_atoms,
                "method": "PBE0",
                "basis": "def2-svp",
            },
        )
        for idx, rec in enumerate((rec_legacy, rec_new)):
            history.save_record(self.jobs, rec)
            p = history.history_dir(self.jobs) / f"{rec['job_id']}.json"
            os.utime(p, (1_700_000_100 + idx, 1_700_000_100 + idx))

        # Warm the cache first
        history.query_records_with_stats(self.jobs, limit=50)

        cloned_values = []
        orig_clone = history._clone_json_value

        def spy_clone(val):
            cloned_values.append(val)
            return orig_clone(val)

        with mock.patch.object(history, "_clone_json_value", side_effect=spy_clone):
            slim_recs, _stats, total = history.query_records_with_stats(
                self.jobs, limit=50, include_replay=False
            )

        self.assertEqual(total, 2)
        by_id = {r["job_id"]: r for r in slim_recs}
        for r in slim_recs:
            self.assertNotIn("replay", r)
            self.assertTrue(r["has_replay"])

        # Legacy record gets name and smiles projected from replay into params
        self.assertEqual(by_id["q_legacy"]["params"]["name"], "Water")
        self.assertEqual(by_id["q_legacy"]["params"]["smiles"], "O")
        # Newer record preserves params values instead of overwriting from replay
        self.assertEqual(by_id["q_new"]["params"]["name"], "Aspirin")
        self.assertEqual(by_id["q_new"]["params"]["smiles"], "CC(=O)Oc1ccccc1C(=O)O")

        # Bulk replay dict and Cartesian atoms array must never be cloned
        self.assertFalse(
            any(isinstance(v, dict) and "atoms" in v and isinstance(v["atoms"], list) for v in cloned_values),
            "quantum replay dict must not be cloned when include_replay=False",
        )
        self.assertFalse(
            any(isinstance(v, list) and v == legacy_atoms for v in cloned_values),
            "quantum replay atoms array must not be cloned when include_replay=False",
        )

        # Mutating projected params must not leak into cached records
        by_id["q_legacy"]["params"]["name"] = "Mutated"
        full_recs, _, _ = history.query_records_with_stats(self.jobs, limit=50, include_replay=True)
        full_by_id = {r["job_id"]: r for r in full_recs}
        self.assertNotIn("name", full_by_id["q_legacy"]["params"])
        self.assertEqual(full_by_id["q_legacy"]["replay"]["name"], "Water")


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

    def test_get_history_endpoint_batch_counts_and_batch_id_filter(self):
        for i in range(60):
            if i in (0, 1, 58, 59):
                rec = history.build_record(
                    f"qm_{i:03d}",
                    "quantum",
                    "done",
                    params={
                        "name": f"Mol_{i}",
                        "smiles": "C" * ((i % 4) + 1),
                        "batch_id": "wl-batch-split",
                        "method": "B3LYP",
                        "basis": "def2-svp",
                    },
                    replay={
                        "name": f"Mol_{i}",
                        "smiles": "C" * ((i % 4) + 1),
                        "method": "B3LYP",
                        "basis": "def2-svp",
                        "esp": True,
                        "charge": 0,
                        "multiplicity": 1,
                    },
                )
            else:
                rec = history.build_record(
                    f"tr_{i:03d}",
                    "train",
                    "done",
                    params={"模型": f"model_{i}"},
                )
            history.save_record(self.server.JOBS_DIR, rec)
            p = history.history_dir(self.server.JOBS_DIR) / f"{rec['job_id']}.json"
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))

        page1 = self.server.get_history(limit=50, offset=0, include_replay=False)
        self.assertEqual(page1["batch_counts"], {"wl-batch-split": 4})

        # Search filter still returns global batch_counts
        searched = self.server.get_history(limit=50, offset=0, q="Mol_59", include_replay=False)
        self.assertEqual(searched["total"], 1)
        self.assertEqual(searched["batch_counts"], {"wl-batch-split": 4})

        # batch_id filter retrieves all 4 members with replay payloads
        batch_full = self.server.get_history(
            limit=300, offset=0, batch_id="wl-batch-split", include_replay=True
        )
        self.assertEqual(batch_full["total"], 4)
        self.assertEqual(len(batch_full["records"]), 4)
        self.assertEqual(batch_full["records"][0]["replay"]["method"], "B3LYP")
        self.assertIs(batch_full["records"][0]["replay"]["esp"], True)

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

    def test_summarize_predict_holdout_metrics_regression_and_classification(self):
        reg_summary, _ = self.server.summarize_result(
            "predict",
            {
                "count": 25,
                "model_name": "esol_m1",
                "n_evaluated": 24,
                "metrics": {"r2": 0.9123456, "rmse": 0.345678, "mae": 0.21004},
            },
        )
        self.assertEqual(reg_summary["预测分子"], 25)
        self.assertEqual(reg_summary["模型"], "esol_m1")
        self.assertEqual(reg_summary["n_evaluated"], 24)
        self.assertAlmostEqual(reg_summary["r2"], 0.9123, places=4)
        self.assertAlmostEqual(reg_summary["rmse"], 0.3457, places=4)
        self.assertAlmostEqual(reg_summary["mae"], 0.21, places=4)
        self.assertNotIn("accuracy", reg_summary)

        clf_summary, _ = self.server.summarize_result(
            "predict",
            {
                "count": 40,
                "model_name": "bbbp_m1",
                "n_evaluated": 40,
                "metrics": {"accuracy": 0.92504, "f1_weighted": 0.91876},
            },
        )
        self.assertEqual(clf_summary["n_evaluated"], 40)
        self.assertAlmostEqual(clf_summary["accuracy"], 0.925, places=4)
        self.assertAlmostEqual(clf_summary["f1_weighted"], 0.9188, places=4)
        self.assertNotIn("r2", clf_summary)

        plain_summary, _ = self.server.summarize_result(
            "predict",
            {"count": 10, "model_name": "plain_m"},
        )
        self.assertEqual(plain_summary, {"预测分子": 10, "模型": "plain_m"})

    def test_record_history_persists_log_sidecars_and_logs_endpoint(self):
        from fastapi import HTTPException
        from unittest import mock

        with self.server._jobs_lock:
            self.server._jobs.clear()

        for jid, status, lines in (
            ("job_done_log", "done", ["[12:00:01] encode started", "[12:00:05] encode done"]),
            ("job_err_log", "error", ["[12:01:01] train started", "[12:01:03] ValueError: bad target"]),
            ("job_can_log", "cancelled", ["[12:02:01] predict queued", "[12:02:02] cancelled by user"]),
        ):
            with self.server._jobs_lock:
                self.server._jobs[jid] = {"job_id": jid, "status": status, "logs": list(lines)}
            self.server.record_history(jid, "train", status, error="err" if status != "done" else None)

            rec = history.load_record(self.server.JOBS_DIR, jid)
            self.assertIsNotNone(rec)
            self.assertTrue(rec["has_logs"])
            self.assertEqual(rec["log_lines"], len(lines))

            # Live in-memory fetch
            mem_resp = self.server.get_history_logs(jid)
            self.assertEqual(mem_resp["source"], "memory")
            self.assertEqual(mem_resp["logs"], lines)

        # Simulate eviction / server restart
        with self.server._jobs_lock:
            self.server._jobs.clear()

        disk_resp = self.server.get_history_logs("job_err_log")
        self.assertEqual(disk_resp["source"], "sidecar")
        self.assertEqual(disk_resp["logs"], ["[12:01:01] train started", "[12:01:03] ValueError: bad target"])
        self.assertEqual(disk_resp["line_count"], 2)

        can_resp = self.server.get_history_logs("job_can_log")
        self.assertEqual(can_resp["source"], "sidecar")
        self.assertEqual(can_resp["logs"], ["[12:02:01] predict queued", "[12:02:02] cancelled by user"])

        # Missing logs -> 404; invalid job_id -> 400
        with self.assertRaises(HTTPException) as ctx_404:
            self.server.get_history_logs("missing_job")
        self.assertEqual(ctx_404.exception.status_code, 404)

        with self.assertRaises(HTTPException) as ctx_400:
            self.server.get_history_logs("../bad_id")
        self.assertEqual(ctx_400.exception.status_code, 400)

        # Disk error during log sidecar save must not fail record_history
        with self.server._jobs_lock:
            self.server._jobs["job_disk_fail"] = {
                "job_id": "job_disk_fail",
                "status": "error",
                "logs": ["[12:03:00] line"],
            }
        with mock.patch.object(history, "save_log_sidecar", side_effect=OSError("disk full")):
            self.server.record_history("job_disk_fail", "encode", "error", error="boom")
        rec_fail = history.load_record(self.server.JOBS_DIR, "job_disk_fail")
        self.assertIsNotNone(rec_fail)
        self.assertFalse(rec_fail["has_logs"])
        self.assertEqual(rec_fail["log_lines"], 0)

    def test_summarize_result_full_payloads_scaffold_egmof_generate_and_cif(self):
        scaf_summary, scaf_outputs = self.server.summarize_result(
            "scaffold",
            {
                "total_molecules": 12,
                "unique_scaffolds": 4,
                "split_mode": "train_test",
                "max_cluster_count": 5,
                "max_cluster_pct": 41.7,
                "output_csv_name": "scaffold_split_1.csv",
                "top_scaffolds": [{"label": "c1ccccc1", "count": 5, "svg": "<svg/>"}],
                "rows": [{"index": 0, "name": "M1", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "train"}],
            },
        )
        self.assertEqual(scaf_summary, {"分子数": 12, "骨架数": 4, "划分": "train_test"})
        self.assertEqual(scaf_outputs, [{"folder": "outputs", "name": "scaffold_split_1.csv"}])

        gen_summary, gen_outputs = self.server.summarize_result(
            "egmof_generate",
            {
                "ok": True,
                "metrics": {"wall_sec": 3.2},
                "mofs_count": 6,
                "mof_csv_name": "egmof_mofs_1.csv",
                "output_linkers_csv_name": "egmof_linkers_1.csv",
                "mofs": [{"index": 0, "mof_name": "MOF-1"}],
                "linkers": [{"index": 0, "linker_id": "L1"}],
                "summary": {"total_mofs": 6, "unique_linkers": 3, "zao_eligible_count": 2},
            },
        )
        self.assertEqual(gen_summary, {"MOF 数": 6, "独特配体": 3, "通过 ZAO 校验": 2})
        self.assertEqual(
            gen_outputs,
            [
                {"folder": "outputs", "name": "egmof_mofs_1.csv"},
                {"folder": "outputs", "name": "egmof_linkers_1.csv"},
            ],
        )

        cif_summary, cif_outputs = self.server.summarize_result(
            "egmof_cif",
            {
                "ok": True,
                "zip_filename": "egmof_cifs_1.zip",
                "success_count": 2,
                "requested_count": 3,
            },
        )
        self.assertEqual(cif_summary, {"成功": "2 / 3"})
        self.assertEqual(cif_outputs, [{"folder": "outputs", "name": "egmof_cifs_1.zip"}])

        q_summary, q_outputs = self.server.summarize_result(
            "quantum",
            {
                "name": "Aspirin",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "model": "RKS",
                "method": "B3LYP",
                "basis": "6-31g*",
                "electrons": 94,
                "energy": -648.12,
            },
        )
        self.assertEqual(q_summary["name"], "Aspirin")
        self.assertEqual(q_summary["smiles"], "CC(=O)Oc1ccccc1C(=O)O")
        self.assertEqual(q_summary["model"], "RKS")
        self.assertEqual(q_summary["method"], "B3LYP")
        self.assertEqual(q_summary["basis"], "6-31g*")
        self.assertEqual(q_outputs, [])

    def test_get_history_result_completeness_check_and_legacy_fallback(self):
        from fastapi import HTTPException

        # 1. Truncated legacy scaffold sidecar -> falls back to CSV artifact reconstruction
        scaf_csv = self.server.OUTPUTS_DIR / "scaf_legacy.csv"
        with scaf_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "smiles", "scaffold", "split"])
            w.writerow(["Benzene", "c1ccccc1", "c1ccccc1", "train"])
            w.writerow(["Toluene", "Cc1ccccc1", "c1ccccc1", "test"])
        self.server.record_history(
            "scaf_trunc",
            "scaffold",
            "done",
            result={
                "total": 2,
                "n_scaffolds": 1,
                "mode": "train_test",
                "output_csv_name": "scaf_legacy.csv",
            },
        )
        scaf_reopened = self.server.get_history_result("scaf_trunc")
        self.assertEqual(scaf_reopened["source"], "artifact")
        self.assertEqual(scaf_reopened["result"]["total_molecules"], 2)
        self.assertEqual(scaf_reopened["result"]["unique_scaffolds"], 1)
        self.assertEqual(len(scaf_reopened["result"]["rows"]), 2)
        self.assertEqual(scaf_reopened["result"]["top_scaffolds"], [])

        # 2. Full scaffold sidecar -> served directly from sidecar
        self.server.record_history(
            "scaf_full",
            "scaffold",
            "done",
            result={
                "total_molecules": 2,
                "unique_scaffolds": 1,
                "max_cluster_count": 2,
                "max_cluster_pct": 100.0,
                "split_mode": "train_test",
                "output_csv_name": "scaf_legacy.csv",
                "top_scaffolds": [{"label": "c1ccccc1", "count": 2, "svg": "<svg></svg>"}],
                "rows": [
                    {"index": 0, "name": "Benzene", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "train"},
                    {"index": 1, "name": "Toluene", "smiles": "Cc1ccccc1", "scaffold": "c1ccccc1", "split": "test"},
                ],
            },
        )
        scaf_full_resp = self.server.get_history_result("scaf_full")
        self.assertEqual(scaf_full_resp["source"], "sidecar")
        self.assertEqual(len(scaf_full_resp["result"]["top_scaffolds"]), 1)

        # 3. Truncated legacy egmof_cif sidecar (output_csv_name instead of zip_filename) -> falls back to artifact
        cif_zip = self.server.OUTPUTS_DIR / "egmof_cifs_old.zip"
        cif_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        self.server.record_history(
            "cif_trunc",
            "egmof_cif",
            "done",
            result={"成功": "2 / 2", "output_csv_name": "egmof_cifs_old.zip"},
        )
        cif_reopened = self.server.get_history_result("cif_trunc")
        self.assertEqual(cif_reopened["source"], "artifact")
        self.assertEqual(cif_reopened["result"]["zip_filename"], "egmof_cifs_old.zip")

        # 4. Full egmof_cif sidecar -> served directly from sidecar
        self.server.record_history(
            "cif_full",
            "egmof_cif",
            "done",
            result={"ok": True, "zip_filename": "egmof_cifs_old.zip", "success_count": 2, "requested_count": 2},
        )
        cif_full_resp = self.server.get_history_result("cif_full")
        self.assertEqual(cif_full_resp["source"], "sidecar")
        self.assertEqual(cif_full_resp["result"]["zip_filename"], "egmof_cifs_old.zip")

        # 5. Truncated egmof_generate sidecar without mofs/linkers -> rejected with 404
        (self.server.OUTPUTS_DIR / "egmof_linkers_old.csv").write_text("linker_id\nL1\n", encoding="utf-8")
        self.server.record_history(
            "gen_trunc",
            "egmof_generate",
            "done",
            result={
                "MOF 数": 2,
                "独特配体": 1,
                "通过 ZAO 校验": 1,
                "output_csv_name": "egmof_linkers_old.csv",
            },
        )
        with self.assertRaises(HTTPException) as ctx_gen:
            self.server.get_history_result("gen_trunc")
        self.assertEqual(ctx_gen.exception.status_code, 404)

        # 6. Full egmof_generate sidecar -> served directly from sidecar
        self.server.record_history(
            "gen_full",
            "egmof_generate",
            "done",
            result={
                "ok": True,
                "metrics": {"wall_sec": 1.2},
                "mofs_count": 1,
                "mof_csv_name": None,
                "output_linkers_csv_name": "egmof_linkers_old.csv",
                "mofs": [{"index": 0, "mof_name": "MOF-A"}],
                "linkers": [{"index": 0, "linker_id": "L1"}],
                "summary": {"total_mofs": 1, "unique_linkers": 1, "zao_eligible_count": 1},
            },
        )
        gen_full_resp = self.server.get_history_result("gen_full")
        self.assertEqual(gen_full_resp["source"], "sidecar")
        self.assertEqual(len(gen_full_resp["result"]["linkers"]), 1)

    def test_summarize_result_quantum_frontier_metrics_and_legacy_fallback(self):
        summary, outputs = self.server.summarize_result(
            "quantum",
            {
                "name": "Aspirin",
                "model": "RKS",
                "method": "B3LYP",
                "basis": "6-31g*",
                "electrons": 94,
                "energy": -648.712345,
                "homo_ev": -6.543219,
                "lumo_ev": -1.234567,
                "gap_ev": 5.308652,
                "s2": 0.0,
            },
        )
        self.assertEqual(outputs, [])
        self.assertEqual(summary["name"], "Aspirin")
        self.assertEqual(summary["homo_ev"], -6.5432)
        self.assertEqual(summary["lumo_ev"], -1.2346)
        self.assertEqual(summary["gap_ev"], 5.3087)
        self.assertEqual(summary["energy"], -648.712345)

        # Legacy quantum result without name or orbital gap fields still summarizes cleanly
        legacy_summary, _ = self.server.summarize_result(
            "quantum",
            {"model": "RHF", "method": "HF", "basis": "sto-3g", "electrons": 10, "energy": -74.96, "s2": 0.0},
        )
        self.assertNotIn("name", legacy_summary)
        self.assertNotIn("gap_ev", legacy_summary)
        self.assertEqual(legacy_summary["energy"], -74.96)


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
        self.train_payloads: list[dict] = []
        self.log_responses: dict[str, tuple[int, dict]] = {}
        self.log_requests: list[str] = []
        self.preflight_handler = None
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
            if self.preflight_handler is not None:
                return self.preflight_handler(route)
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
            batch_id = qs.get("batch_id", [""])[0].strip()
            q = qs.get("q", [""])[0].strip().lower()
            matched = []
            for r in self.records:
                if kind and r["kind"] != kind:
                    continue
                if status and r["status"] != status:
                    continue
                if batch_id and str((r.get("params") or {}).get("batch_id") or "").strip() != batch_id:
                    continue
                if q and q not in json.dumps(r, ensure_ascii=False).lower():
                    continue
                matched.append(r)
            by_kind = {}
            by_status = {}
            batch_counts = {}
            for r in self.records:
                by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
                by_status[r["status"]] = by_status.get(r["status"], 0) + 1
                bid = str((r.get("params") or {}).get("batch_id") or "").strip()
                if bid:
                    batch_counts[bid] = batch_counts.get(bid, 0) + 1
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
                        "batch_counts": batch_counts,
                        "total": len(matched),
                        "offset": offset,
                        "limit": limit,
                        "has_more": offset + len(page_recs) < len(matched),
                    }
                ),
            )
        if path == "/api/history/clear" and route.request.method == "POST":
            removed = len(self.records)
            self.records.clear()
            return route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"ok": True, "removed": removed}),
            )
        if path.startswith("/api/history/") and path.endswith("/logs"):
            jid = path.removeprefix("/api/history/").removesuffix("/logs")
            self.log_requests.append(jid)
            status_code, payload = self.log_responses.get(jid, (404, {"detail": "No saved logs"}))
            return route.fulfill(status=status_code, content_type="application/json", body=json.dumps(payload))
        if path.startswith("/api/history/") and path.endswith("/result"):
            jid = path.removeprefix("/api/history/").removesuffix("/result")
            status_code, payload = self.result_responses.get(jid, (404, {"detail": "Not found"}))
            return route.fulfill(status=status_code, content_type="application/json", body=json.dumps(payload))
        if path.startswith("/api/history/"):
            jid = path.removeprefix("/api/history/")
            if route.request.method == "DELETE":
                before = len(self.records)
                self.records = [r for r in self.records if r["job_id"] != jid]
                if len(self.records) == before:
                    return route.fulfill(status=404, content_type="application/json", body=json.dumps({"detail": "Not found"}))
                return route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True}))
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
            if path == "/api/train":
                try:
                    self.train_payloads.append(json.loads(route.request.post_data or "{}"))
                except Exception:
                    pass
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

    def test_long_model_feature_summary_fits_a_narrow_screen(self):
        blocks = ["ecfp", "fcfp", "atom_pair", "topological_torsion", "maccs", "rdkit", "descriptors"]
        self.models[0]["blocks"] = {"kernel": blocks, "trees": list(reversed(blocks))}
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.page.reload()
        self.page.click("#tab-btn-train")
        summary = self.page.locator("#pred-model-summary")
        expect(summary).to_contain_text("topological_torsion")
        for width in (390, 360, 680, 768, 1080):
            self.page.set_viewport_size({"width": width, "height": 844})
            with self.subTest(width=width):
                self.assertTrue(summary.evaluate("node => node.scrollWidth <= node.clientWidth + 1"))
                self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), width)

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

    def test_compare_holdout_predict_runs_displays_metrics_and_deltas(self):
        self.records = [
            {
                "job_id": "pred_ho_2",
                "kind": "predict",
                "kind_label": "性质预测",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "esol_v2", "分子数": 30},
                "summary": {
                    "预测分子": 30,
                    "模型": "esol_v2",
                    "n_evaluated": 30,
                    "r2": 0.925,
                    "rmse": 0.28,
                    "mae": 0.19,
                },
                "outputs": [{"folder": "outputs", "name": "pred_ho_2.csv"}],
                "finished_text": "2026-12-12 13:10:00",
                "duration_sec": 3.4,
            },
            {
                "job_id": "pred_ho_1",
                "kind": "predict",
                "kind_label": "性质预测",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "esol_v1", "分子数": 30},
                "summary": {
                    "预测分子": 30,
                    "模型": "esol_v1",
                    "n_evaluated": 30,
                    "r2": 0.86,
                    "rmse": 0.42,
                    "mae": 0.31,
                },
                "outputs": [{"folder": "outputs", "name": "pred_ho_1.csv"}],
                "finished_text": "2026-12-12 13:00:00",
                "duration_sec": 3.8,
            },
        ]
        self.page.click("#tab-btn-history")
        self.page.check('.history-select-cb[data-select-id="pred_ho_1"]')
        self.page.check('.history-select-cb[data-select-id="pred_ho_2"]')
        self.page.click("#btn-history-compare")
        drawer = self.page.locator("#history-compare-drawer")
        expect(drawer).to_be_visible()
        expect(drawer).to_contain_text("n_evaluated")
        expect(drawer).to_contain_text("r2")
        expect(drawer).to_contain_text("rmse")
        expect(drawer).to_contain_text("mae")
        # pred_ho_1 is baseline (checked first); pred_ho_2 has higher r2 (better) and lower rmse/mae (better)
        self.assertGreaterEqual(drawer.locator(".compare-delta.better").count(), 3)

    def test_history_lazy_logs_viewer_copy_and_legacy_fallback(self):
        self.records = [
            {
                "job_id": "err_with_logs",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "error",
                "engine": "windows",
                "params": {"模型": "broken_model"},
                "summary": {},
                "outputs": [],
                "error": "ValueError: target column contains NaN",
                "has_logs": True,
                "log_lines": 2,
                "finished_text": "2026-12-12 14:00:00",
                "duration_sec": 1.2,
            },
            {
                "job_id": "err_legacy_nologs",
                "kind": "encode",
                "kind_label": "分子编码",
                "status": "error",
                "engine": "windows",
                "params": {"分子数": 12},
                "summary": {},
                "outputs": [],
                "error": "CUDA out of memory",
                "finished_text": "2026-12-12 13:55:00",
                "duration_sec": 2.0,
            },
        ]
        self.log_responses["err_with_logs"] = (
            200,
            {
                "job_id": "err_with_logs",
                "logs": ["[14:00:00] Loading dataset", "[14:00:01] ValueError: target column contains NaN"],
                "line_count": 2,
                "source": "sidecar",
            },
        )
        self.page.evaluate(
            """() => {
                window.__copiedLogs = null;
                Object.defineProperty(navigator, "clipboard", {
                    configurable: true,
                    value: { writeText: async (txt) => { window.__copiedLogs = txt; } },
                });
            }"""
        )
        self.page.click("#tab-btn-history")
        expect(self.page.locator('.history-item[data-id="err_with_logs"]')).to_be_visible()
        # Logs must NOT be fetched during initial History list rendering
        self.assertEqual(self.log_requests, [])

        # Expand and click View logs
        self.page.click('.history-item[data-id="err_with_logs"] summary')
        view_btn = self.page.locator('[data-view-logs="err_with_logs"]')
        expect(view_btn).to_be_visible()
        view_btn.click()
        panel = self.page.locator('[data-logs-panel="err_with_logs"]')
        expect(panel).to_be_visible()
        expect(panel.locator(".history-log-pre")).to_contain_text("[14:00:01] ValueError: target column contains NaN")
        self.assertEqual(self.log_requests, ["err_with_logs"])

        # Copy logs works
        panel.locator('[data-copy-logs="err_with_logs"]').click()
        copied = self.page.evaluate("window.__copiedLogs")
        self.assertEqual(copied, "[14:00:00] Loading dataset\n[14:00:01] ValueError: target column contains NaN")

        # Toggling hide/show reuses cached logs without refetching
        view_btn.click()
        expect(panel).to_be_hidden()
        view_btn.click()
        expect(panel).to_be_visible()
        self.assertEqual(self.log_requests, ["err_with_logs"])

        # Legacy error record without logs shows graceful fallback message
        self.page.click('.history-item[data-id="err_legacy_nologs"] summary')
        self.page.click('[data-view-logs="err_legacy_nologs"]')
        legacy_panel = self.page.locator('[data-logs-panel="err_legacy_nologs"]')
        expect(legacy_panel).to_be_visible()
        expect(legacy_panel.locator(".history-log-pre")).to_contain_text("No saved execution logs")
        expect(legacy_panel.locator('[data-copy-logs="err_legacy_nologs"]')).to_be_hidden()

    def test_train_replay_persists_state_preserves_task_and_awaits_preflight(self):
        self.records = [
            {
                "job_id": "train_replay_clf",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "bbbp_replay", "任务": "classification"},
                "summary": {"任务类型": "classification", "accuracy": 0.91},
                "outputs": [],
                "replay": {
                    "engine": "windows",
                    "model_name": "bbbp_replay",
                    "task_type": "classification",
                    "scoring": "f1_macro",
                    "n_trials": 25,
                    "seed": 0,
                    "cv": 3,
                    "smiles": ["CCO", "CCC", "CCN"],
                    "y": ["0", "1", "1"],
                    "names": ["M1", "M2", "M3"],
                },
                "finished_text": "2026-12-12 15:00:00",
                "duration_sec": 5.0,
            }
        ]
        held_preflight: list = []

        def hold_preflight(route):
            held_preflight.append(route)

        self.preflight_handler = hold_preflight
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="train_replay_clf"] summary')
        self.page.click('[data-replay-run="train_replay_clf"]')

        # Wait until /api/preflight is in flight; /api/train must NOT have been posted yet
        self.page.wait_for_timeout(150)
        self.assertEqual(len(held_preflight), 1)
        self.assertEqual(self.submitted_endpoints, [])

        # Fulfill preflight with a conflicting regression target_profile
        held_preflight.pop(0).fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "eligible_count": 3,
                    "total_count": 3,
                    "dedup_indices": [0, 1, 2],
                    "target_profile": {
                        "inferred_task": "regression",
                        "non_empty_count": 3,
                        "unique_count": 2,
                        "recommended_scoring": "r2",
                    },
                }
            ),
        )

        # Now /api/train should be posted with preserved classification + f1_macro
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        self.page.wait_for_function("() => true")
        for _ in range(30):
            if self.train_payloads:
                break
            self.page.wait_for_timeout(50)
        self.assertEqual(len(self.train_payloads), 1)
        self.assertEqual(self.train_payloads[0]["task_type"], "classification")
        self.assertEqual(self.train_payloads[0]["scoring"], "f1_macro")
        self.assertEqual(self.train_payloads[0]["model_name"], "bbbp_replay")
        self.assertEqual(self.train_payloads[0]["n_trials"], 25)
        self.assertEqual(self.train_payloads[0]["cv"], 3)

        # Restored draft state must persist in localStorage across reload
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        self.page.click("#tab-btn-train")
        self.assertEqual(self.page.locator("#tr-model-name").input_value(), "bbbp_replay")
        self.assertEqual(self.page.locator("#tr-task-type").input_value(), "classification")
        self.assertEqual(self.page.locator("#tr-scoring").input_value(), "f1_macro")
        self.assertEqual(self.train_payloads[-1]["seed"], 0)
        self.assertEqual(self.page.locator("#tr-seed").input_value(), "0")
        self.assertEqual(self.page.locator("#tr-trials").input_value(), "25")
        self.assertEqual(self.page.locator("#tr-cv").input_value(), "3")

    def test_reopen_scaffold_egmof_generate_and_incomplete_guards(self):
        self.records = [
            {
                "job_id": "scaf_full_ui",
                "kind": "scaffold",
                "kind_label": "骨架划分",
                "status": "done",
                "engine": "local",
                "params": {"分子数": 2, "划分方式": "train_test"},
                "summary": {"分子数": 2, "骨架数": 1, "划分": "train_test"},
                "outputs": [{"folder": "outputs", "name": "scaf_full_ui.csv"}],
                "replay": {},
                "finished_text": "2026-12-12 16:10:00",
                "duration_sec": 1.2,
            },
            {
                "job_id": "scaf_legacy_ui",
                "kind": "scaffold",
                "kind_label": "骨架划分",
                "status": "done",
                "engine": "local",
                "params": {"分子数": 1},
                "summary": {"分子数": 1, "骨架数": 1},
                "outputs": [{"folder": "outputs", "name": "scaf_legacy_ui.csv"}],
                "replay": {},
                "finished_text": "2026-12-12 16:09:00",
                "duration_sec": 1.0,
            },
            {
                "job_id": "egmof_gen_full_ui",
                "kind": "egmof_generate",
                "kind_label": "EGMOF 生成",
                "status": "done",
                "engine": "cpu",
                "params": {"样本数": 2},
                "summary": {"MOF 数": 1, "独特配体": 1, "通过 ZAO 校验": 1},
                "outputs": [
                    {"folder": "outputs", "name": "egmof_mofs_ui.csv"},
                    {"folder": "outputs", "name": "egmof_linkers_ui.csv"},
                ],
                "replay": {},
                "finished_text": "2026-12-12 16:08:00",
                "duration_sec": 4.5,
            },
            {
                "job_id": "egmof_gen_empty_ui",
                "kind": "egmof_generate",
                "kind_label": "EGMOF 生成",
                "status": "done",
                "engine": "cpu",
                "params": {"样本数": 2},
                "summary": {"MOF 数": 1},
                "outputs": [],
                "replay": {},
                "finished_text": "2026-12-12 16:07:00",
                "duration_sec": 2.0,
            },
            {
                "job_id": "egmof_cif_missing_zip",
                "kind": "egmof_cif",
                "kind_label": "MOF CIF 组装",
                "status": "done",
                "engine": "mmff",
                "params": {"MOF 数": 1},
                "summary": {"成功": "1 / 1"},
                "outputs": [],
                "replay": {},
                "finished_text": "2026-12-12 16:06:00",
                "duration_sec": 3.0,
            },
        ]
        self.result_responses["scaf_full_ui"] = (
            200,
            {
                "job_id": "scaf_full_ui",
                "kind": "scaffold",
                "source": "sidecar",
                "result": {
                    "total_molecules": 2,
                    "unique_scaffolds": 1,
                    "max_cluster_count": 2,
                    "max_cluster_pct": 100.0,
                    "output_csv_name": "scaf_full_ui.csv",
                    "top_scaffolds": [
                        {
                            "label": "c1ccccc1",
                            "count": 2,
                            "svg": "<svg xmlns='http://www.w3.org/2000/svg' width='80' height='60'><circle cx='40' cy='30' r='16'/></svg>",
                        }
                    ],
                    "rows": [
                        {"index": 0, "name": "Benzene", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "train"},
                        {"index": 1, "name": "Toluene", "smiles": "Cc1ccccc1", "scaffold": "c1ccccc1", "split": "test"},
                    ],
                },
            },
        )
        self.result_responses["scaf_legacy_ui"] = (
            200,
            {
                "job_id": "scaf_legacy_ui",
                "kind": "scaffold",
                "source": "sidecar",
                "result": {
                    "total": 1,
                    "n_scaffolds": 1,
                    "output_csv_name": "scaf_legacy_ui.csv",
                    "rows": [{"index": 0, "name": "Ethanol", "smiles": "CCO", "scaffold": "(Acyclic)", "split": "train"}],
                },
            },
        )
        self.result_responses["egmof_gen_full_ui"] = (
            200,
            {
                "job_id": "egmof_gen_full_ui",
                "kind": "egmof_generate",
                "source": "sidecar",
                "result": {
                    "ok": True,
                    "metrics": {"wall_sec": 4.5},
                    "mofs_count": 1,
                    "mof_csv_name": "egmof_mofs_ui.csv",
                    "output_linkers_csv_name": "egmof_linkers_ui.csv",
                    "raw_mofs": [{"filename": "pcu+N1+L1", "wmse": 0.12, "pred_value": 25.0}],
                    "mofs": [
                        {
                            "index": 0,
                            "filename": "pcu+N1+L1",
                            "topology": "pcu",
                            "metal_nodes": ["N1"],
                            "organic_linkers": ["L1"],
                            "wmse": 0.12,
                            "pred_value": 25.0,
                        }
                    ],
                    "linkers": [
                        {
                            "index": 0,
                            "linker_id": "L1",
                            "mof_count": 1,
                            "capped_smiles": "c1ccccc1",
                            "source": "known",
                            "best_wmse": 0.12,
                            "svg": "<svg xmlns='http://www.w3.org/2000/svg' width='80' height='60'><circle cx='40' cy='30' r='14'/></svg>",
                            "inspection": {"eligible": True, "atoms": 6, "mw": 78.11},
                        }
                    ],
                    "summary": {
                        "total_mofs": 1,
                        "unique_linkers": 1,
                        "known_linkers": 1,
                        "novel_linkers": 0,
                        "zao_eligible_count": 1,
                    },
                },
            },
        )
        self.result_responses["egmof_gen_empty_ui"] = (
            200,
            {
                "job_id": "egmof_gen_empty_ui",
                "kind": "egmof_generate",
                "source": "sidecar",
                "result": {"MOF 数": 1, "独特配体": 1},
            },
        )
        self.result_responses["egmof_cif_missing_zip"] = (
            200,
            {
                "job_id": "egmof_cif_missing_zip",
                "kind": "egmof_cif",
                "source": "sidecar",
                "result": {"成功": "1 / 1", "output_csv_name": "old.zip"},
            },
        )

        # 1. Full scaffold reopen renders stats, SVG cards, and rows without TypeError
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="scaf_full_ui"] summary')
        self.page.click('[data-view-result="scaf_full_ui"]')
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaf-stat-total")).to_have_text("2")
        expect(self.page.locator("#scaf-stat-unique")).to_have_text("1")
        expect(self.page.locator("#scaffold-svg-grid .mol-card")).to_have_count(1)
        expect(self.page.locator("#scaffold-result-tbody tr")).to_have_count(2)

        # 2. Legacy scaffold result without top_scaffolds renders without crashing
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="scaf_legacy_ui"] summary')
        self.page.click('[data-view-result="scaf_legacy_ui"]')
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")
        expect(self.page.locator("#scaf-stat-total")).to_have_text("1")
        expect(self.page.locator("#scaf-stat-unique")).to_have_text("1")
        expect(self.page.locator("#scaffold-result-tbody tr")).to_have_count(1)

        # 3. Full egmof_generate reopen populates MOF + linker panels and download links
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="egmof_gen_full_ui"] summary')
        self.page.click('[data-view-result="egmof_gen_full_ui"]')
        expect(self.page.locator("#panel-egmof")).to_have_class("tab-panel active")
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        expect(self.page.locator("#dl-egmof-mof-csv")).to_have_attribute(
            "href", "/api/download/outputs/egmof_mofs_ui.csv"
        )
        expect(self.page.locator("#dl-egmof-linkers-csv")).to_have_attribute(
            "href", "/api/download/outputs/egmof_linkers_ui.csv"
        )

        # 4. Incomplete egmof_generate shows error toast instead of success toast
        self.page.click("#tab-btn-history")
        self.page.click('.history-item[data-id="egmof_gen_empty_ui"] summary')
        self.page.click('[data-view-result="egmof_gen_empty_ui"]')
        expect(self.page.locator("#global-toast")).to_contain_text("Could not reopen results")
        expect(self.page.locator("#global-toast")).to_have_class("toast error")

        # 5. Incomplete egmof_cif (missing zip_filename) shows error toast instead of success toast
        self.page.click('.history-item[data-id="egmof_cif_missing_zip"] summary')
        self.page.click('[data-view-result="egmof_cif_missing_zip"]')
        expect(self.page.locator("#global-toast")).to_contain_text("Could not reopen results")
        expect(self.page.locator("#global-toast")).to_have_class("toast error")

    def test_classification_compare_polarity_clear_history_and_delete_pagination_clamp(self):
        # Build 51 records so page 2 has exactly 1 record (train_050)
        self.records = []
        for i in range(51):
            summary = {"任务类型": "classification", "样本数": 200}
            if i == 0:
                summary.update({"roc_auc": 0.82, "average_precision": 0.78, "f1_macro": 0.75})
            elif i == 1:
                summary.update({"roc_auc": 0.91, "average_precision": 0.71, "f1_macro": 0.84})
            else:
                summary.update({"roc_auc": 0.80, "f1_macro": 0.72})
            self.records.append(
                {
                    "job_id": f"clf_{i:03d}",
                    "kind": "train",
                    "kind_label": "模型训练",
                    "status": "done",
                    "engine": "windows",
                    "params": {"模型": f"clf_model_{i}"},
                    "summary": summary,
                    "outputs": [],
                    "replay": {},
                    "finished_text": f"2026-12-12 12:{i:02d}:00",
                    "duration_sec": 10.0 + i,
                }
            )

        self.page.click("#tab-btn-history")
        expect(self.page.locator("#history-page-info")).to_contain_text("1-50 of 51")

        # 1. Compare two classification runs -> roc_auc, average_precision, f1_macro use better/worse
        self.page.check('.history-select-cb[data-select-id="clf_000"]')
        self.page.check('.history-select-cb[data-select-id="clf_001"]')
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()

        def row_delta(metric_name: str):
            return self.page.locator(
                f"#history-compare-body tr:has(th:text-is('{metric_name}')) td:nth-child(3) .compare-delta"
            )

        expect(row_delta("roc_auc")).to_have_class("compare-delta better")
        expect(row_delta("average_precision")).to_have_class("compare-delta worse")
        expect(row_delta("f1_macro")).to_have_class("compare-delta better")

        # 2. Deleting a selected run while drawer is open closes drawer when < 2 remain
        self.page.evaluate(
            """() => {
                document.querySelector('[data-del="clf_001"]')?.click();
            }"""
        )
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        expect(self.page.locator("#history-compare-count")).to_contain_text("1")

        # Add one more record back so we have 51 again, then test deleting the lone item on page 2
        self.records.append(
            {
                "job_id": "clf_last_p2",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "done",
                "engine": "windows",
                "params": {"模型": "clf_last_p2"},
                "summary": {"任务类型": "classification", "roc_auc": 0.77},
                "outputs": [],
                "replay": {},
                "finished_text": "2026-12-12 11:00:00",
                "duration_sec": 9.0,
            }
        )
        self.page.click("#btn-refresh-history")
        expect(self.page.locator("#history-page-info")).to_contain_text("1-50 of 51")
        self.page.click("#btn-history-next")
        expect(self.page.locator("#history-page-info")).to_contain_text("51-51 of 51")
        expect(self.page.locator('#history-list .history-item[data-id="clf_last_p2"]')).to_be_visible()

        # Delete the only item on page 2 -> automatically clamps to page 1 (1-50 of 50)
        self.page.click('.history-item[data-id="clf_last_p2"] summary')
        self.page.click('[data-del="clf_last_p2"]')
        expect(self.page.locator("#history-page-info")).to_contain_text("1-50 of 50")
        expect(self.page.locator('#history-list .history-item[data-id="clf_000"]')).to_be_visible()

        # 3. Clear History clears selections, hides compare bar, closes drawer, resets offset to 0
        self.page.check('.history-select-cb[data-select-id="clf_002"]')
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        self.page.on("dialog", lambda d: d.accept())
        self.page.evaluate("() => document.getElementById('btn-clear-history')?.click()")
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()
        expect(self.page.locator("#history-compare-bar")).to_be_hidden()
        expect(self.page.locator("#history-list .empty-state")).to_be_visible()
        self.assertEqual(self.page.evaluate("document.querySelectorAll('.history-select-cb:checked').length"), 0)

    def test_quantum_batch_grouping_replay_compare_and_exports(self):
        self.records = [
            {
                "job_id": "qm_b1_aspirin",
                "kind": "quantum",
                "kind_label": "波函数",
                "status": "done",
                "engine": "PySCF",
                "params": {
                    "name": "Aspirin",
                    "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "method": "B3LYP",
                    "basis": "6-31g*",
                    "batch_id": "wl-batch-demo1",
                    "batch_label": "B3LYP/6-31g* · 2",
                },
                "summary": {
                    "name": "Aspirin",
                    "model": "RKS",
                    "method": "B3LYP",
                    "basis": "6-31g*",
                    "electrons": 94,
                    "energy": -648.7123,
                    "homo_ev": -6.5432,
                    "lumo_ev": -1.2346,
                    "gap_ev": 5.3086,
                    "s2": 0.0,
                },
                "outputs": [],
                "has_replay": True,
                "finished_text": "2026-12-21 10:01:00",
                "duration_sec": 12.4,
            },
            {
                "job_id": "qm_b1_caffeine",
                "kind": "quantum",
                "kind_label": "波函数",
                "status": "done",
                "engine": "PySCF",
                "params": {
                    "name": "Caffeine",
                    "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                    "method": "B3LYP",
                    "basis": "6-31g*",
                    "batch_id": "wl-batch-demo1",
                    "batch_label": "B3LYP/6-31g* · 2",
                },
                "summary": {
                    "name": "Caffeine",
                    "model": "RKS",
                    "method": "B3LYP",
                    "basis": "6-31g*",
                    "electrons": 102,
                    "energy": -680.125,
                    "homo_ev": -5.81,
                    "lumo_ev": -0.95,
                    "gap_ev": 4.86,
                    "s2": 0.01,
                },
                "outputs": [],
                "has_replay": True,
                "finished_text": "2026-12-21 10:02:00",
                "duration_sec": 15.0,
            },
            {
                "job_id": "qm_legacy_water",
                "kind": "quantum",
                "kind_label": "波函数",
                "status": "done",
                "engine": "PySCF",
                "params": {"method": "HF", "basis": "sto-3g"},
                "summary": {"model": "RHF", "energy": -74.96, "s2": 0.0},
                "outputs": [],
                "has_replay": False,
                "finished_text": "2026-12-21 09:00:00",
                "duration_sec": 1.2,
            },
        ]

        self.page.click("#tab-btn-history")
        expect(self.page.locator('.history-item[data-id="qm_b1_aspirin"] .badge-batch')).to_contain_text("B3LYP/6-31g* · 2 (2)")
        expect(self.page.locator('.history-item[data-id="qm_b1_aspirin"]')).to_contain_text("Aspirin")
        expect(self.page.locator('.history-item[data-id="qm_b1_aspirin"]')).to_contain_text("5.3086 eV")
        # Legacy record renders cleanly without batch badge
        expect(self.page.locator('.history-item[data-id="qm_legacy_water"] .badge-batch')).to_have_count(0)

        # Open details and click Select batch -> selects both batch runs
        self.page.click('.history-item[data-id="qm_b1_aspirin"] summary')
        self.page.click('.history-item[data-id="qm_b1_aspirin"] [data-select-batch="wl-batch-demo1"]')
        expect(self.page.locator("#history-compare-bar")).to_be_visible()
        expect(self.page.locator("#history-compare-count")).to_contain_text("2")
        expect(self.page.locator("#btn-history-compare")).to_be_enabled()

        # Test History compare-bar CSV and JSON client exports
        with self.page.expect_download() as dl_csv:
            self.page.click("#btn-history-export-csv")
        csv_text = Path(dl_csv.value.path()).read_text(encoding="utf-8")
        self.assertIn("qm_b1_aspirin", csv_text)
        self.assertIn("Aspirin", csv_text)
        self.assertIn("5.3086", csv_text)

        with self.page.expect_download() as dl_json:
            self.page.click("#btn-history-export-json")
        exported_json = json.loads(Path(dl_json.value.path()).read_text(encoding="utf-8"))
        self.assertEqual([r["job_id"] for r in exported_json], ["qm_b1_aspirin", "qm_b1_caffeine"])

        # Open Compare Drawer -> verify readable headers, quantum units & polarity, and CSV/MD export
        self.page.click("#btn-history-compare")
        expect(self.page.locator("#history-compare-drawer")).to_be_visible()
        headers = self.page.locator("#history-compare-body thead th")
        expect(headers.nth(1).locator(".compare-col-title")).to_have_text("Aspirin")
        expect(headers.nth(1)).to_contain_text("qm_b1_aspirin")
        expect(headers.nth(2).locator(".compare-col-title")).to_have_text("Caffeine")
        expect(headers.nth(2)).to_contain_text("qm_b1_caffeine")

        def row_delta(field_text: str):
            row = self.page.locator("#history-compare-body tbody tr", has=self.page.locator("th", has_text=field_text)).first
            return row.locator("td").nth(1).locator(".compare-delta")

        # Caffeine vs Aspirin: energy lower (-31.4127 Ha -> better), gap_ev lower (-0.4486 eV -> worse), s2 higher (+0.01 -> worse)
        expect(row_delta("energy")).to_have_class("compare-delta better")
        expect(row_delta("energy")).to_contain_text("Ha")
        expect(row_delta("gap_ev")).to_have_class("compare-delta worse")
        expect(row_delta("gap_ev")).to_contain_text("eV")
        expect(row_delta("s2")).to_have_class("compare-delta worse")

        with self.page.expect_download() as dl_cmp_csv:
            self.page.click("#btn-history-compare-export-csv")
        cmp_csv = Path(dl_cmp_csv.value.path()).read_text(encoding="utf-8")
        self.assertIn("Aspirin (qm_b1_aspirin)", cmp_csv)
        self.assertIn("5.3086 eV", cmp_csv)

        with self.page.expect_download() as dl_cmp_md:
            self.page.click("#btn-history-compare-export-md")
        cmp_md = Path(dl_cmp_md.value.path()).read_text(encoding="utf-8")
        self.assertIn("| Field | Aspirin (`qm_b1_aspirin`) | Caffeine (`qm_b1_caffeine`) |", cmp_md)
        self.assertIn("5.3086 eV", cmp_md)

        self.page.click("#btn-history-compare-close")
        expect(self.page.locator("#history-compare-drawer")).to_be_hidden()

        # Verify Replay batch sends wl-geometry batch message with all batch molecules to WaveLens
        stub_html = """<!doctype html><html><body><script>
            window.__received = [];
            window.addEventListener('message', (e) => {
                window.__received.push(e.data);
                if (e.data && e.data.kind === 'wl-geometry' && e.data.requestId) {
                    window.parent.postMessage({
                        kind: 'wl-geometry-ack',
                        requestId: e.data.requestId,
                        status: 'opened',
                        count: Array.isArray(e.data.batch) ? e.data.batch.length : 0,
                    }, location.origin);
                }
            });
            window.parent.postMessage({ kind: 'wl-ready' }, location.origin);
        </script></body></html>"""
        self.page.route(
            "**/wavelens.html*",
            lambda route: route.fulfill(status=200, content_type="text/html", body=stub_html),
        )
        self.page.click('.history-item[data-id="qm_b1_aspirin"] [data-replay-batch="qm_b1_aspirin"]')
        expect(self.page.locator("#panel-wavelens")).to_have_class("tab-panel active")
        expect(self.page.locator("#global-toast")).to_contain_text("2 molecule(s)")
        received = self.page.frame_locator("#wavelens-frame").locator("body").evaluate("() => window.__received")
        geo_msgs = [m for m in received if isinstance(m, dict) and m.get("kind") == "wl-geometry"]
        self.assertTrue(geo_msgs, f"Expected wl-geometry batch message, got {received}")
        self.assertEqual(
            geo_msgs[-1]["batch"],
            [
                {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
            ],
        )

    def test_kind_chip_prunes_mixed_selection_and_bulk_delete(self):
        self.records = [
            {
                "job_id": "tr_1",
                "kind": "train",
                "kind_label": "模型训练",
                "status": "done",
                "engine": "windows",
                "params": {"model_name": "sol_v1"},
                "summary": {"r2": 0.88},
                "outputs": [],
                "finished_text": "2026-12-21 10:00:00",
                "duration_sec": 5.0,
            },
            {
                "job_id": "qm_1",
                "kind": "quantum",
                "kind_label": "波函数",
                "status": "done",
                "engine": "PySCF",
                "params": {"name": "Water", "smiles": "O"},
                "summary": {"name": "Water", "gap_ev": 12.1},
                "outputs": [],
                "finished_text": "2026-12-21 10:01:00",
                "duration_sec": 2.0,
            },
            {
                "job_id": "qm_2",
                "kind": "quantum",
                "kind_label": "波函数",
                "status": "done",
                "engine": "PySCF",
                "params": {"name": "Methane", "smiles": "C"},
                "summary": {"name": "Methane", "gap_ev": 14.3},
                "outputs": [],
                "finished_text": "2026-12-21 10:02:00",
                "duration_sec": 2.5,
            },
        ]
        self.page.click("#tab-btn-history")
        self.page.check('.history-select-cb[data-select-id="tr_1"]')
        expect(self.page.locator("#history-compare-count")).to_contain_text("1")

        # Click Quantum kind chip -> prunes incompatible 'train' selection
        self.page.click('#history-kind-chips .chip[data-kind="quantum"]')
        expect(self.page.locator("#history-compare-bar")).to_be_hidden()

        # Select both quantum runs -> Compare stays enabled (no mixed-kind error)
        self.page.check('.history-select-cb[data-select-id="qm_1"]')
        self.page.check('.history-select-cb[data-select-id="qm_2"]')
        expect(self.page.locator("#btn-history-compare")).to_be_enabled()
        expect(self.page.locator("#history-compare-hint")).not_to_contain_text("mixed")

        # Bulk delete selected runs via DELETE /api/history/{job_id}
        self.page.on("dialog", lambda d: d.accept())
        self.page.click("#btn-history-delete-selected")
        expect(self.page.locator("#history-compare-bar")).to_be_hidden()
        expect(self.page.locator('.history-item[data-id="qm_1"]')).to_have_count(0)
        expect(self.page.locator('.history-item[data-id="qm_2"]')).to_have_count(0)
        self.assertEqual([r["job_id"] for r in self.records], ["tr_1"])

    def test_queue_running_actions_and_readonly_queued_log_inspection(self):
        self.queue = {
            "running": {
                "job_id": "enc_active_1",
                "kind": "encode",
                "label": "Encode 10 molecules",
                "job_status": "running",
                "running_sec": 4.0,
                "cancellable": True,
                "progress": {"phase": "encoding", "current": 3, "total": 10, "percent": 30},
            },
            "queued": [
                {
                    "job_id": "enc_queued_2",
                    "kind": "encode",
                    "label": "Encode 8 molecules",
                    "position": 1,
                    "waiting_sec": 12.0,
                    "cancellable": True,
                }
            ],
            "background": [],
            "total": 2,
            "active_total": 2,
        }
        self.page.route(
            "**/api/jobs/enc_active_1",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "enc_active_1",
                    "kind": "encode",
                    "status": "running",
                    "progress": {"phase": "encoding", "current": 3, "total": 10, "percent": 30},
                    "logs": ["[10:00:01] Active encode job running"],
                }),
            ),
        )
        self.page.route(
            "**/api/jobs/enc_queued_2",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "enc_queued_2",
                    "kind": "encode",
                    "status": "queued",
                    "logs": ["[10:00:05] Queued encode job waiting in slot #1"],
                }),
            ),
        )

        # Attach an active poller for enc_active_1 by simulating a persisted active encode job
        self.page.evaluate(
            """() => {
                sessionStorage.setItem('zao_active_jobs_v1', JSON.stringify({ encode: 'enc_active_1' }));
            }"""
        )
        self.page.reload()
        self.page.click("#tab-btn-history")
        expect(self.page.locator("#btn-queue-copy-log")).to_be_visible()
        expect(self.page.locator("#btn-queue-jump-panel")).to_be_visible()

        # Click Log on queued job enc_queued_2 -> opens read-only log card without leaving Queue or hijacking active poller
        self.page.click('[data-queue-inspect="enc_queued_2"]')
        expect(self.page.locator("#queue-inspect-log-card")).to_be_visible()
        expect(self.page.locator("#queue-inspect-log-box")).to_contain_text("Queued encode job waiting in slot #1")
        expect(self.page.locator("#panel-history")).to_have_class("tab-panel active")
        # Active poller for encode slot still belongs to enc_active_1
        saved_jobs = self.page.evaluate("JSON.parse(sessionStorage.getItem('zao_active_jobs_v1') || '{}')")
        self.assertEqual(saved_jobs.get("encode"), "enc_active_1")

        # Close read-only log card, then test Jump to panel button on running job
        self.page.click("#btn-queue-inspect-close")
        expect(self.page.locator("#queue-inspect-log-card")).to_be_hidden()
        self.page.click("#btn-queue-jump-panel")
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")

    def test_global_batch_counts_cross_page_select_export_and_lossless_replay(self):
        # Build 65 records: 15-molecule batch split across page 1 (top 2) and page 2 (bottom 13)
        batch15_smiles = [
            "C", "CC", "CCC", "CCCC", "CCCCC",
            "O", "CO", "CCO", "CCCO", "CCCCO",
            "N", "CN", "CCN", "CCCN", "c1ccccc1",
        ]
        records = []
        for idx in range(2):
            records.append(
                {
                    "job_id": f"qm_b15_{idx:02d}",
                    "kind": "quantum",
                    "kind_label": "波函数",
                    "status": "done",
                    "engine": "PySCF",
                    "params": {
                        "name": f"B15_Mol_{idx + 1}",
                        "smiles": batch15_smiles[idx],
                        "method": "B3LYP",
                        "basis": "def2-svp",
                        "batch_id": "wl-batch-15",
                        "batch_label": "B3LYP/def2-svp · 15",
                    },
                    "summary": {
                        "name": f"B15_Mol_{idx + 1}",
                        "energy": -40.5 - idx,
                        "gap_ev": 6.2 + idx * 0.1,
                    },
                    "replay": {
                        "name": f"B15_Mol_{idx + 1}",
                        "smiles": batch15_smiles[idx],
                        "method": "B3LYP",
                        "basis": "def2-svp",
                        "esp": True,
                        "charge": 0,
                        "multiplicity": 1,
                    },
                    "outputs": [],
                    "has_replay": True,
                    "finished_text": f"2026-12-22 10:{idx:02d}:00",
                    "duration_sec": 3.0,
                }
            )
        for filler in range(50):
            records.append(
                {
                    "job_id": f"tr_fill_{filler:02d}",
                    "kind": "train",
                    "kind_label": "模型训练",
                    "status": "done",
                    "engine": "windows",
                    "params": {"model_name": f"filler_{filler}"},
                    "summary": {"r2": 0.8},
                    "outputs": [],
                    "finished_text": "2026-12-22 09:00:00",
                    "duration_sec": 1.0,
                }
            )
        for idx in range(2, 15):
            records.append(
                {
                    "job_id": f"qm_b15_{idx:02d}",
                    "kind": "quantum",
                    "kind_label": "波函数",
                    "status": "done",
                    "engine": "PySCF",
                    "params": {
                        "name": f"B15_Mol_{idx + 1}",
                        "smiles": batch15_smiles[idx],
                        "method": "B3LYP",
                        "basis": "def2-svp",
                        "batch_id": "wl-batch-15",
                        "batch_label": "B3LYP/def2-svp · 15",
                    },
                    "summary": {
                        "name": f"B15_Mol_{idx + 1}",
                        "energy": -40.5 - idx,
                        "gap_ev": 6.2 + idx * 0.1,
                    },
                    "replay": {
                        "name": f"B15_Mol_{idx + 1}",
                        "smiles": batch15_smiles[idx],
                        "method": "B3LYP",
                        "basis": "def2-svp",
                        "esp": True,
                        "charge": 0,
                        "multiplicity": 1,
                    },
                    "outputs": [],
                    "has_replay": True,
                    "finished_text": f"2026-12-22 08:{idx:02d}:00",
                    "duration_sec": 3.0,
                }
            )
        self.records = records

        self.page.click("#tab-btn-history")
        # Page 1 only has 2 records of wl-batch-15, yet badge and buttons must show full global count (15)
        card = self.page.locator('.history-item[data-id="qm_b15_00"]')
        expect(card.locator(".badge-batch")).to_contain_text("(15)")
        card.locator("summary").click()
        expect(card.locator('[data-select-batch="wl-batch-15"]')).to_contain_text("(15)")
        expect(card.locator('[data-replay-batch="qm_b15_00"]')).to_contain_text("(15)")

        # Search filter q narrows visible list to 1 item, yet global count (15) remains accurate
        self.page.fill("#history-search", "B15_Mol_1")
        self.page.locator("#history-search").press("Enter")
        expect(self.page.locator('.history-item[data-id="qm_b15_00"] .badge-batch')).to_contain_text("(15)")

        # Clicking Select batch under active search filter fetches all 15 members for compare & export
        self.page.click('.history-item[data-id="qm_b15_00"] summary')
        self.page.click('.history-item[data-id="qm_b15_00"] [data-select-batch="wl-batch-15"]')
        expect(self.page.locator("#history-compare-bar")).to_be_visible()
        expect(self.page.locator("#history-compare-count")).to_contain_text("15")

        with self.page.expect_download() as dl_json:
            self.page.click("#btn-history-export-json")
        exported_json = json.loads(Path(dl_json.value.path()).read_text(encoding="utf-8"))
        self.assertEqual(len(exported_json), 15)
        self.assertIn("qm_b15_14", [r["job_id"] for r in exported_json])

        # Replay 15-molecule batch -> all 15 molecules loaded with B3LYP, def2-svp, esp: true
        stub_html = """<!doctype html><html><body><script>
            window.__received = [];
            window.addEventListener('message', (e) => {
                window.__received.push(e.data);
                if (e.data && e.data.kind === 'wl-geometry' && e.data.requestId) {
                    window.parent.postMessage({
                        kind: 'wl-geometry-ack',
                        requestId: e.data.requestId,
                        status: 'opened',
                        count: Array.isArray(e.data.batch) ? e.data.batch.length : 0,
                    }, location.origin);
                }
            });
            window.parent.postMessage({ kind: 'wl-ready' }, location.origin);
        </script></body></html>"""
        self.page.route(
            "**/wavelens.html*",
            lambda route: route.fulfill(status=200, content_type="text/html", body=stub_html),
        )
        self.page.click('.history-item[data-id="qm_b15_00"] [data-replay-batch="qm_b15_00"]')
        expect(self.page.locator("#panel-wavelens")).to_have_class("tab-panel active")
        expect(self.page.locator("#global-toast")).to_contain_text("15 molecule(s)")
        received = self.page.frame_locator("#wavelens-frame").locator("body").evaluate("() => window.__received")
        geo_msgs = [m for m in received if isinstance(m, dict) and m.get("kind") == "wl-geometry"]
        self.assertEqual(len(geo_msgs[-1]["batch"]), 15)
        self.assertEqual(geo_msgs[-1]["method"], "B3LYP")
        self.assertEqual(geo_msgs[-1]["basis"], "def2-svp")
        self.assertIs(geo_msgs[-1]["esp"], True)
        self.assertNotIn("batchMeta", geo_msgs[-1])

        # Now test an 18-molecule batch with mixed settings and a non-neutral row
        self.records = [
            {
                "job_id": f"qm_b18_{i:02d}",
                "kind": "quantum",
                "kind_label": "波函数",
                "status": "done",
                "engine": "PySCF",
                "params": {
                    "name": f"B18_Mol_{i + 1}",
                    "smiles": "[OH-]" if i == 1 else "C" * (i + 1),
                    "method": "PBE0" if i == 2 else "B3LYP",
                    "basis": "def2-svp",
                    "batch_id": "wl-batch-18",
                    "batch_label": "B3LYP/def2-svp · 18",
                },
                "summary": {"name": f"B18_Mol_{i + 1}", "energy": -50.0 - i},
                "replay": {
                    "name": f"B18_Mol_{i + 1}",
                    "smiles": "[OH-]" if i == 1 else "C" * (i + 1),
                    "method": "PBE0" if i == 2 else "B3LYP",
                    "basis": "def2-svp",
                    "esp": True,
                    "charge": -1 if i == 1 else 0,
                    "multiplicity": 1,
                },
                "outputs": [],
                "has_replay": True,
                "finished_text": f"2026-12-22 11:{i:02d}:00",
                "duration_sec": 2.0,
            }
            for i in range(18)
        ]
        self.page.click("#tab-btn-history")
        self.page.fill("#history-search", "")
        self.page.locator("#history-search").press("Enter")
        expect(self.page.locator('.history-item[data-id="qm_b18_00"] .badge-batch')).to_contain_text("(18)")
        self.page.click('.history-item[data-id="qm_b18_00"] summary')
        self.page.click('.history-item[data-id="qm_b18_00"] [data-replay-batch="qm_b18_00"]')
        expect(self.page.locator("#panel-wavelens")).to_have_class("tab-panel active")
        expect(self.page.locator("#global-toast")).to_contain_text("16 of 18")
        expect(self.page.locator("#global-toast")).to_contain_text("2 omitted")
        received2 = self.page.frame_locator("#wavelens-frame").locator("body").evaluate("() => window.__received")
        geo_msgs2 = [m for m in received2 if isinstance(m, dict) and m.get("kind") == "wl-geometry"]
        last_msg = geo_msgs2[-1]
        self.assertEqual(len(last_msg["batch"]), 16)
        self.assertEqual(last_msg["batch"][1]["charge"], -1)
        self.assertEqual(last_msg["batch"][1]["multiplicity"], 1)
        self.assertEqual(last_msg["method"], "B3LYP")
        self.assertEqual(last_msg["basis"], "def2-svp")
        self.assertIs(last_msg["esp"], True)
        self.assertEqual(
            last_msg["batchMeta"],
            {"totalUnique": 18, "truncatedCount": 2, "mixedSettings": True, "nonNeutralCount": 1},
        )

    def test_queue_inspect_log_focus_and_concise_status_announcements(self):
        self.queue = {
            "running": {
                "job_id": "enc_active_1",
                "kind": "encode",
                "label": "Encode 10 molecules",
                "job_status": "running",
                "running_sec": 4.0,
                "cancellable": True,
                "progress": {"phase": "encoding", "current": 3, "total": 10, "percent": 30},
            },
            "queued": [
                {
                    "job_id": "enc_queued_2",
                    "kind": "encode",
                    "label": "Encode 8 molecules",
                    "position": 1,
                    "waiting_sec": 12.0,
                    "cancellable": True,
                }
            ],
            "background": [],
            "total": 2,
            "active_total": 2,
        }
        self.page.route(
            "**/api/jobs/enc_active_1",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "enc_active_1",
                    "kind": "encode",
                    "status": "running",
                    "progress": {"phase": "encoding", "current": 3, "total": 10, "percent": 30},
                    "logs": ["[10:00:01] Active encode job running"],
                }),
            ),
        )
        self.page.route(
            "**/api/jobs/enc_queued_2",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "enc_queued_2",
                    "kind": "encode",
                    "status": "queued",
                    "logs": [
                        "[10:00:05] RAW_LOG_LINE_ONE_SHOULD_NOT_BE_SPOKEN",
                        "[10:00:06] RAW_LOG_LINE_TWO_SHOULD_NOT_BE_SPOKEN",
                    ],
                }),
            ),
        )
        self.page.evaluate(
            """() => {
                sessionStorage.setItem('zao_active_jobs_v1', JSON.stringify({ encode: 'enc_active_1' }));
            }"""
        )
        self.page.reload()
        self.page.click("#tab-btn-history")

        trigger = self.page.locator('[data-queue-inspect="enc_queued_2"]')
        expect(trigger).to_be_visible()
        trigger.focus()
        trigger.press("Enter")

        card = self.page.locator("#queue-inspect-log-card")
        box = self.page.locator("#queue-inspect-log-box")
        announcer = self.page.locator("#a11y-status-announcer")
        expect(card).to_be_visible()
        expect(box).to_contain_text("RAW_LOG_LINE_ONE_SHOULD_NOT_BE_SPOKEN")

        # Card has no aria-live; box exposes role="region" + aria-labelledby="queue-inspect-log-title".
        self.assertIsNone(card.get_attribute("aria-live"))
        self.assertEqual(box.get_attribute("role"), "region")
        self.assertEqual(box.get_attribute("aria-labelledby"), "queue-inspect-log-title")
        expect(announcer).to_contain_text("enc_queued_2")
        expect(announcer).not_to_contain_text("RAW_LOG_LINE_ONE_SHOULD_NOT_BE_SPOKEN")

        # Simulate a queue polling DOM re-render (replaces #queue-list via innerHTML) before closing.
        self.queue["queued"][0]["waiting_sec"] = 18.0
        self.page.locator("#btn-refresh-history").click()
        expect(announcer).to_contain_text("Refresh finished")
        expect(self.page.locator('[data-queue-inspect="enc_queued_2"]')).to_be_visible()

        # Activate close button via keyboard -> focus returns to live [data-queue-inspect="enc_queued_2"], never BODY.
        close_btn = self.page.locator("#btn-queue-inspect-close")
        close_btn.focus()
        expect(close_btn).to_be_focused()
        close_btn.press("Enter")

        expect(card).to_be_hidden()
        expect(self.page.locator('[data-queue-inspect="enc_queued_2"]')).to_be_focused()
        active_tag = self.page.evaluate("document.activeElement?.tagName || ''")
        self.assertNotEqual(active_tag, "BODY")
        expect(announcer).to_contain_text("Closed read-only job log")

    def test_history_compare_bar_clear_and_delete_preserve_keyboard_focus(self):
        self.records = [
            {
                "job_id": "tr_1",
                "kind": "train",
                "status": "done",
                "engine": "windows",
                "params": {"model": "m1"},
                "summary": {"r2": 0.9},
                "outputs": [],
                "finished_text": "2026-12-21 10:00:00",
                "duration_sec": 3.0,
            },
            {
                "job_id": "tr_2",
                "kind": "train",
                "status": "done",
                "engine": "windows",
                "params": {"model": "m2"},
                "summary": {"r2": 0.92},
                "outputs": [],
                "finished_text": "2026-12-21 10:01:00",
                "duration_sec": 2.5,
            },
        ]
        self.page.click("#tab-btn-history")
        self.page.check('.history-select-cb[data-select-id="tr_1"]')
        expect(self.page.locator("#history-compare-bar")).to_be_visible()

        # 1. Clear selection via keyboard -> focus moves to first visible .history-select-cb and announces status.
        clear_btn = self.page.locator("#btn-history-clear-selection")
        clear_btn.focus()
        expect(clear_btn).to_be_focused()
        clear_btn.press("Enter")

        expect(self.page.locator("#history-compare-bar")).to_be_hidden()
        expect(self.page.locator('.history-select-cb[data-select-id="tr_1"]')).to_be_focused()
        expect(self.page.locator("#a11y-status-announcer")).to_contain_text("Cleared history selection")

        # 2. Delete one of two records via keyboard -> after loadHistory() re-renders #history-list,
        #    focus lands on the remaining visible .history-select-cb instead of document.body.
        self.page.check('.history-select-cb[data-select-id="tr_1"]')
        expect(self.page.locator("#history-compare-bar")).to_be_visible()
        self.page.on("dialog", lambda d: d.accept())
        del_btn = self.page.locator("#btn-history-delete-selected")
        del_btn.focus()
        expect(del_btn).to_be_focused()
        del_btn.press("Enter")

        expect(self.page.locator("#history-compare-bar")).to_be_hidden()
        expect(self.page.locator('.history-item[data-id="tr_1"]')).to_have_count(0)
        expect(self.page.locator('.history-select-cb[data-select-id="tr_2"]')).to_be_focused()

        # 3. Delete the final remaining record via keyboard -> #history-list becomes empty,
        #    so focus falls back to #history-search instead of document.body.
        self.page.check('.history-select-cb[data-select-id="tr_2"]')
        expect(self.page.locator("#history-compare-bar")).to_be_visible()
        del_btn.focus()
        expect(del_btn).to_be_focused()
        del_btn.press("Enter")

        expect(self.page.locator("#history-compare-bar")).to_be_hidden()
        expect(self.page.locator('.history-item[data-id="tr_2"]')).to_have_count(0)
        expect(self.page.locator("#history-search")).to_be_focused()
        active_tag = self.page.evaluate("document.activeElement?.tagName || ''")
        self.assertNotEqual(active_tag, "BODY")


if __name__ == "__main__":
    unittest.main()
