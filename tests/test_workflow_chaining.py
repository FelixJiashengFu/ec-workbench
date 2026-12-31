"""Unit, API, WSL2-parity, and Playwright E2E tests for holdout evaluation, batch search, and workflow chaining."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
sys.path.insert(0, str(ROOT))

from app.advisor import (  # noqa: E402
    compute_scaffold_split_diagnostics,
    stratified_scaffold_train_test_split,
)
from app.holdout import build_predict_outputs  # noqa: E402

NEEDED_API = ("fastapi", "httpx", "rdkit", "numpy", "joblib", "sklearn")
HAS_API_DEPS = all(importlib.util.find_spec(m) is not None for m in NEEDED_API)


class HoldoutHelperTests(unittest.TestCase):
    """Pure-Python / sklearn-optional tests for app.holdout.build_predict_outputs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="zao_holdout_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _read_csv(self, path: Path) -> list[list[str]]:
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.reader(fh))

    def test_unlabeled_output_is_backward_compatible(self):
        out_csv = self.tmp / "unlabeled.csv"
        res = build_predict_outputs(
            ["Aspirin", "Ethanol"],
            ["CC(=O)Oc1ccccc1C(=O)O", "CCO"],
            [-1.82, None],
            out_csv,
        )
        self.assertEqual(set(res.keys()), {"rows"})
        self.assertEqual(len(res["rows"]), 2)
        self.assertNotIn("actual", res["rows"][0])
        self.assertNotIn("residual", res["rows"][0])
        rows = self._read_csv(out_csv)
        self.assertEqual(rows[0], ["name", "smiles", "prediction"])
        self.assertEqual(rows[1], ["Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "-1.82"])
        self.assertEqual(rows[2], ["Ethanol", "CCO", ""])

    def test_regression_holdout_metrics_residuals_and_csv_safety(self):
        out_csv = self.tmp / "reg.csv"
        res = build_predict_outputs(
            ["=Mol1", "Mol2", "Mol3"],
            ["CCO", "CCC", "BAD"],
            [1.5, 3.0, None],
            out_csv,
            targets=[1.0, 4.0, 2.0],
            target_col="logS",
            task_type="regression",
        )
        self.assertEqual(res["target_col"], "logS")
        self.assertEqual(res["task_type"], "regression")
        self.assertEqual(res["n_evaluated"], 2)
        self.assertAlmostEqual(res["metrics"]["mae"], 0.75, places=4)
        self.assertAlmostEqual(res["metrics"]["rmse"], 0.7906, places=4)
        self.assertAlmostEqual(res["metrics"]["r2"], 0.7222, places=4)
        self.assertEqual(res["rows"][0]["actual"], 1.0)
        self.assertEqual(res["rows"][0]["residual"], 0.5)
        self.assertEqual(res["rows"][1]["residual"], -1.0)
        self.assertIsNone(res["rows"][2]["residual"])

        csv_rows = self._read_csv(out_csv)
        self.assertEqual(csv_rows[0], ["name", "smiles", "prediction", "actual", "residual"])
        self.assertEqual(csv_rows[1][0], "'=Mol1")
        self.assertEqual(csv_rows[1][3:], ["1", "0.5"])
        self.assertEqual(csv_rows[3][2:], ["", "2", ""])

    def test_regression_single_sample_sets_r2_none(self):
        out_csv = self.tmp / "reg_one.csv"
        res = build_predict_outputs(
            ["Only"],
            ["CCO"],
            [2.5],
            out_csv,
            targets=[2.0],
            target_col="y",
            task_type="regression",
        )
        self.assertEqual(res["n_evaluated"], 1)
        self.assertIsNone(res["metrics"]["r2"])
        self.assertEqual(res["metrics"]["mae"], 0.5)
        self.assertEqual(res["metrics"]["rmse"], 0.5)

    def test_classification_holdout_metrics_and_label_normalization(self):
        out_csv = self.tmp / "clf.csv"
        res = build_predict_outputs(
            ["M1", "M2", "M3", "M4"],
            ["CCO", "CCC", "CCCC", "CCCCC"],
            [1, 0, 1, 1],
            out_csv,
            targets=["1.0", "0", "0", "1"],
            target_col="active",
            task_type="classification",
        )
        self.assertEqual(res["task_type"], "classification")
        self.assertEqual(res["n_evaluated"], 4)
        self.assertAlmostEqual(res["metrics"]["accuracy"], 0.75, places=4)
        self.assertGreater(res["metrics"]["f1_weighted"], 0.7)
        self.assertEqual([r["residual"] for r in res["rows"]], [0, 0, 1, 0])
        csv_rows = self._read_csv(out_csv)
        self.assertEqual(csv_rows[0], ["name", "smiles", "prediction", "actual", "residual"])
        self.assertEqual(csv_rows[3][3:], ["0", "1"])

    def test_unlabeled_and_holdout_outputs_include_applicability_when_domain_meta_exists(self):
        out_csv = self.tmp / "unlabeled_app.csv"
        flags = [
            {"applicability": "in_domain", "novel_scaffold": False},
            {"applicability": "novel_scaffold", "novel_scaffold": True},
            {"applicability": "mw_out_of_range", "novel_scaffold": False},
        ]
        res = build_predict_outputs(
            ["MolA", "MolB", "MolC"],
            ["c1ccccc1", "c1ccncc1", "CCCCCCCCCCCCCCCCCCCC"],
            [1.2, 2.3, 3.4],
            out_csv,
            applicability=flags,
        )
        self.assertEqual([r["applicability"] for r in res["rows"]], ["in_domain", "novel_scaffold", "mw_out_of_range"])
        self.assertEqual([r["novel_scaffold"] for r in res["rows"]], [False, True, False])
        csv_rows = self._read_csv(out_csv)
        self.assertEqual(csv_rows[0], ["name", "smiles", "prediction", "applicability"])
        self.assertEqual(csv_rows[1][3], "in_domain")
        self.assertEqual(csv_rows[2][3], "novel_scaffold")
        self.assertEqual(csv_rows[3][3], "mw_out_of_range")

        holdout_csv = self.tmp / "holdout_app.csv"
        with mock.patch(
            "app.holdout.evaluate_predict_applicability",
            return_value=[
                {"applicability": "in_domain", "novel_scaffold": False},
                {"applicability": "novel_scaffold", "novel_scaffold": True},
            ],
        ):
            hres = build_predict_outputs(
                ["M1", "M2"],
                ["c1ccccc1", "c1ccncc1"],
                [1.5, 2.5],
                holdout_csv,
                targets=[1.0, 2.0],
                target_col="logS",
                task_type="regression",
                model_meta={"training_scaffolds": ["c1ccccc1"], "mw_min": 50.0, "mw_max": 400.0},
            )
        self.assertEqual([r["applicability"] for r in hres["rows"]], ["in_domain", "novel_scaffold"])
        self.assertEqual([r["novel_scaffold"] for r in hres["rows"]], [False, True])
        h_csv_rows = self._read_csv(holdout_csv)
        self.assertEqual(h_csv_rows[0], ["name", "smiles", "prediction", "actual", "residual", "applicability"])
        self.assertEqual(h_csv_rows[1][5], "in_domain")
        self.assertEqual(h_csv_rows[2][5], "novel_scaffold")


class _StubRegressor:
    def predict(self, smiles):
        return [round(-0.5 * len(s), 4) for s in smiles]


class _StubClassifier:
    def predict(self, smiles):
        return [1 if "c1" in s else 0 for s in smiles]


@unittest.skipUnless(HAS_API_DEPS, "needs fastapi, httpx, rdkit, numpy, joblib, sklearn")
class HoldoutAndBatchSearchApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_library_api import LIBRARY, install_stubs

        install_stubs(cls)
        from fastapi.testclient import TestClient
        from app import model_io, server, wsl_worker

        cls.server = server
        cls.wsl_worker = wsl_worker
        cls.LIBRARY = LIBRARY

        cls.tmp = Path(tempfile.mkdtemp(prefix="zao_chain_api_"))
        cls._env_patch = mock.patch.dict(
            os.environ,
            {"ZAO_MODEL_SIGNING_KEY_PATH": str(cls.tmp / ".signing.key")},
        )
        cls._env_patch.start()

        cls._orig = (server.OUTPUTS_DIR, server.MODELS_DIR, server.JOBS_DIR)
        server.OUTPUTS_DIR = cls.tmp / "outputs"
        server.MODELS_DIR = cls.tmp / "models"
        server.JOBS_DIR = cls.tmp / "jobs"
        for d in (server.OUTPUTS_DIR, server.MODELS_DIR, server.JOBS_DIR, server.JOBS_DIR / "history"):
            d.mkdir(parents=True, exist_ok=True)
        server._library_cache.clear()

        cls.fake_encoder = sys.modules["zao"].ZAOTransformer()
        cls.enterClassContext(mock.patch.object(server, "get_windows_transformer", return_value=cls.fake_encoder))
        cls.enterClassContext(mock.patch.object(server, "scaffold_groups", sys.modules["zao"].scaffold_groups))

        # Save signed regression & classification stub models
        reg_path = server.MODELS_DIR / "stub_reg.joblib"
        model_io.save_signed_model(_StubRegressor(), reg_path)
        reg_path.with_suffix(".meta.json").write_text(
            json.dumps({"engine": "windows", "task_type": "regression"}),
            encoding="utf-8",
        )
        cls.reg_path = reg_path

        clf_path = server.MODELS_DIR / "stub_clf.joblib"
        model_io.save_signed_model(_StubClassifier(), clf_path)
        clf_path.with_suffix(".meta.json").write_text(
            json.dumps({"engine": "windows", "task_type": "classification"}),
            encoding="utf-8",
        )
        cls.clf_path = clf_path

        cls.client = TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

        # Encode a test library
        job = cls.wait(
            cls.client.post(
                "/api/encode",
                json={
                    "smiles": [s for _, s in LIBRARY],
                    "names": [n for n, _ in LIBRARY],
                    "save_prefix": "batchlib",
                },
            ).json()["job_id"]
        )
        assert job["status"] == "done", job
        cls.stem = Path(job["result"]["output_npy_name"]).stem

    @classmethod
    def tearDownClass(cls):
        cls.server.OUTPUTS_DIR, cls.server.MODELS_DIR, cls.server.JOBS_DIR = cls._orig
        cls._env_patch.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def wait(cls, job_id: str, timeout: float = 30.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = cls.client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("done", "error", "cancelled"):
                return job
            time.sleep(0.05)
        raise AssertionError(f"job {job_id} did not finish")

    def test_predict_unlabeled_backward_compatible(self):
        resp = self.client.post(
            "/api/predict",
            json={"model_name": "stub_reg", "smiles": ["CCO", "CCC"], "names": ["A", "B"]},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        job = self.wait(resp.json()["job_id"])
        self.assertEqual(job["status"], "done")
        res = job["result"]
        self.assertNotIn("metrics", res)
        self.assertNotIn("actual", res["rows"][0])
        csv_text = self.client.get(f"/api/download/outputs/{res['output_csv_name']}").text
        rows = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(rows[0], ["name", "smiles", "prediction"])

    def test_predict_holdout_regression_matches_between_windows_and_wsl2(self):
        smiles = ["CCO", "CCCC", "c1ccccc1"]
        names = ["Ethanol", "Butane", "Benzene"]
        targets = [-1.2, -2.1, -3.8]

        resp = self.client.post(
            "/api/predict",
            json={
                "model_name": "stub_reg",
                "smiles": smiles,
                "names": names,
                "targets": targets,
                "target_col": "logS",
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        win_job = self.wait(resp.json()["job_id"])
        self.assertEqual(win_job["status"], "done", win_job)
        win_res = win_job["result"]
        win_csv = (self.server.OUTPUTS_DIR / win_res["output_csv_name"]).read_text(encoding="utf-8")

        wsl_csv_path = self.tmp / "wsl_reg.csv"
        wsl_log = self.tmp / "wsl_reg.log"
        wsl_res = self.wsl_worker.run_predict(
            {
                "smiles": smiles,
                "names": names,
                "targets": targets,
                "target_col": "logS",
                "task_type": "regression",
                "model_path": str(self.reg_path),
                "output_csv": str(wsl_csv_path),
            },
            wsl_log,
        )
        wsl_csv = wsl_csv_path.read_text(encoding="utf-8")

        self.assertEqual(win_res["metrics"], wsl_res["metrics"])
        self.assertEqual(win_res["rows"], wsl_res["rows"])
        self.assertEqual(win_res["n_evaluated"], 3)
        self.assertEqual(win_res["target_col"], "logS")
        self.assertEqual(win_csv, wsl_csv)

    def test_predict_holdout_classification_matches_between_windows_and_wsl2(self):
        smiles = ["c1ccccc1", "CCO", "c1ccncc1", "CCC"]
        names = ["A", "B", "C", "D"]
        targets = ["1", "0", "0", "0"]

        resp = self.client.post(
            "/api/predict",
            json={
                "model_name": "stub_clf",
                "smiles": smiles,
                "names": names,
                "targets": targets,
                "target_col": "active",
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        win_res = self.wait(resp.json()["job_id"])["result"]

        wsl_csv_path = self.tmp / "wsl_clf.csv"
        wsl_res = self.wsl_worker.run_predict(
            {
                "smiles": smiles,
                "names": names,
                "targets": targets,
                "target_col": "active",
                "task_type": "classification",
                "model_path": str(self.clf_path),
                "output_csv": str(wsl_csv_path),
            },
            self.tmp / "wsl_clf.log",
        )
        self.assertEqual(win_res["metrics"], wsl_res["metrics"])
        self.assertEqual(win_res["rows"], wsl_res["rows"])
        self.assertEqual(win_res["metrics"]["accuracy"], 0.75)

    def test_predict_rejects_mismatched_targets_length(self):
        resp = self.client.post(
            "/api/predict",
            json={"model_name": "stub_reg", "smiles": ["CCO", "CCC"], "targets": [1.0]},
        )
        self.assertEqual(resp.status_code, 400)

    def test_batch_search_encodes_once_and_exports_combined_csv(self):
        queries = self.LIBRARY[:5]
        smiles_list = [s for _, s in queries]
        names_list = [n for n, _ in queries]

        calls = []
        orig_transform = self.fake_encoder.transform

        def spy_transform(batch):
            calls.append(list(batch))
            return orig_transform(batch)

        with mock.patch.object(self.fake_encoder, "transform", side_effect=spy_transform):
            resp = self.client.post(
                "/api/search",
                json={
                    "library": self.stem,
                    "query_smiles_list": smiles_list,
                    "query_names": names_list,
                    "top_k": 3,
                    "render_svg": False,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            job = self.wait(resp.json()["job_id"])

        self.assertEqual(job["status"], "done", job)
        self.assertEqual(len(calls), 1, "batch search must encode all queries in a single tf.transform call")
        self.assertEqual(calls[0], smiles_list)

        res = job["result"]
        self.assertTrue(res["batch"])
        self.assertEqual(res["query_count"], 5)
        self.assertEqual(len(res["queries"]), 5)
        self.assertEqual(res["returned"], 15)
        for q, (exp_name, exp_smi) in zip(res["queries"], queries, strict=True):
            self.assertTrue(q["ok"])
            self.assertEqual(q["query_name"], exp_name)
            self.assertEqual(q["query_smiles"], exp_smi)
            self.assertEqual(len(q["hits"]), 3)

        csv_text = self.client.get(f"/api/download/outputs/{res['output_csv_name']}").text
        csv_rows = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(
            csv_rows[0],
            ["query_index", "query_name", "query_smiles", "rank", "name", "smiles", "cosine_similarity", "library_index"],
        )
        self.assertEqual(len(csv_rows), 16)

    def test_batch_search_enforces_query_limit(self):
        limit = self.server.MAX_BATCH_SEARCH_QUERIES
        resp = self.client.post(
            "/api/search",
            json={
                "library": self.stem,
                "query_smiles_list": ["CCO"] * (limit + 1),
            },
        )
        self.assertIn(resp.status_code, (400, 422))

    def test_batch_search_svg_dedup_cap_and_rank_first_allocation(self):
        queries = self.LIBRARY[:4]
        smiles_list = [s for _, s in queries]
        names_list = [n for n, _ in queries]

        with mock.patch.object(self.server, "MAX_BATCH_SEARCH_SVG_RENDER", 4):
            resp = self.client.post(
                "/api/search",
                json={
                    "library": self.stem,
                    "query_smiles_list": smiles_list,
                    "query_names": names_list,
                    "top_k": 6,
                    "render_svg": True,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            job = self.wait(resp.json()["job_id"])

        self.assertEqual(job["status"], "done", job)
        res = job["result"]
        self.assertEqual(res["svg_cap"], 4)
        self.assertIsInstance(res["svg_by_index"], dict)
        self.assertEqual(res["svg_rendered_count"], len(res["svg_by_index"]))
        self.assertLessEqual(res["svg_rendered_count"], 4)
        self.assertGreater(res["svg_rendered_count"], 0)

        for key, svg in res["svg_by_index"].items():
            self.assertIsInstance(key, str)
            self.assertIn("<svg", svg)

        # No individual batch hit should carry inline svg, while query_svg is rendered.
        rank1_indices: set[str] = set()
        for q in res["queries"]:
            self.assertTrue(q["ok"])
            self.assertIsNotNone(q["query_svg"])
            self.assertIn("<svg", q["query_svg"])
            if q["hits"]:
                rank1_indices.add(str(q["hits"][0]["index"]))
            for h in q["hits"]:
                self.assertNotIn("svg", h)

        # Rank-first allocation: all distinct rank-1 hits (up to cap=4) must be rendered first.
        self.assertLessEqual(len(rank1_indices), 4)
        for idx_key in rank1_indices:
            self.assertIn(idx_key, res["svg_by_index"])

    def test_batch_search_render_svg_false_skips_query_and_hit_svgs(self):
        queries = self.LIBRARY[:3]
        resp = self.client.post(
            "/api/search",
            json={
                "library": self.stem,
                "query_smiles_list": [s for _, s in queries],
                "query_names": [n for n, _ in queries],
                "top_k": 4,
                "render_svg": False,
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        job = self.wait(resp.json()["job_id"])
        self.assertEqual(job["status"], "done", job)
        res = job["result"]
        self.assertEqual(res["svg_by_index"], {})
        self.assertEqual(res["svg_rendered_count"], 0)
        self.assertEqual(res["svg_cap"], self.server.MAX_BATCH_SEARCH_SVG_RENDER)
        for q in res["queries"]:
            self.assertIsNone(q["query_svg"])
            for h in q["hits"]:
                self.assertNotIn("svg", h)

    def test_batch_search_50x200_sidecar_under_2mib_and_capped(self):
        import numpy as np

        rng = np.random.default_rng(42)
        n_lib = 200
        dim = 16
        mat = rng.normal(size=(n_lib, dim)).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        unit = mat / np.where(norms == 0, 1.0, norms)
        base_mols = self.LIBRARY
        names = [f"LibMol_{i}" for i in range(n_lib)]
        smiles = [base_mols[i % len(base_mols)][1] for i in range(n_lib)]
        fake_entry = {
            "stamp": (0, 0, 0, 0),
            "names": names,
            "smiles": smiles,
            "valid_idx": list(range(n_lib)),
            "valid_mask": np.ones(n_lib, dtype=bool),
            "unit": unit,
            "dim": dim,
        }
        q_count = 50
        q_smiles = [base_mols[i % len(base_mols)][1] for i in range(q_count)]
        q_names = [f"Q_{i}" for i in range(q_count)]
        q_vecs = rng.normal(size=(q_count, dim)).astype(np.float32)

        with (
            mock.patch.object(self.server, "get_library_index", return_value=fake_entry),
            mock.patch.object(self.server, "get_library", return_value=fake_entry),
            mock.patch.object(self.fake_encoder, "transform", return_value=q_vecs),
        ):
            resp = self.client.post(
                "/api/search",
                json={
                    "library": self.stem,
                    "query_smiles_list": q_smiles,
                    "query_names": q_names,
                    "top_k": 200,
                    "render_svg": True,
                    "save_csv": False,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            job_id = resp.json()["job_id"]
            job = self.wait(job_id, timeout=30.0)

        self.assertEqual(job["status"], "done", job)
        res = job["result"]
        self.assertEqual(res["query_count"], 50)
        self.assertEqual(res["returned"], 10_000)
        self.assertEqual(res["svg_cap"], 36)
        self.assertEqual(res["svg_rendered_count"], len(res["svg_by_index"]))
        self.assertLessEqual(res["svg_rendered_count"], 36)
        self.assertGreater(res["svg_rendered_count"], 0)
        for q in res["queries"]:
            for h in q["hits"]:
                self.assertNotIn("svg", h)

        sidecar_path = self.server.JOBS_DIR / "history" / f"{job_id}.result.json"
        # The worker marks the job done before it writes the history sidecar, so the
        # file can land a moment after the status flips. Wait for it instead of racing.
        deadline = time.monotonic() + 10.0
        while not sidecar_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(sidecar_path.is_file(), f"Missing sidecar at {sidecar_path}")
        sidecar_bytes = sidecar_path.stat().st_size
        self.assertLess(
            sidecar_bytes,
            2 * 1024 * 1024,
            f"50x200 batch sidecar unexpectedly large: {sidecar_bytes / (1024 * 1024):.2f} MiB",
        )

        hist_resp = self.client.get(f"/api/history/{job_id}/result")
        self.assertEqual(hist_resp.status_code, 200)
        self.assertLess(len(hist_resp.content), 2 * 1024 * 1024)

    def test_single_query_search_schema_unchanged(self):
        resp = self.client.post(
            "/api/search",
            json={
                "library": self.stem,
                "query_index": 0,
                "top_k": 3,
                "render_svg": True,
                "save_csv": False,
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        job = self.wait(resp.json()["job_id"])
        self.assertEqual(job["status"], "done", job)
        res = job["result"]
        self.assertNotIn("batch", res)
        self.assertNotIn("svg_by_index", res)
        self.assertNotIn("svg_cap", res)
        self.assertNotIn("svg_rendered_count", res)
        self.assertGreater(len(res["hits"]), 0)
        self.assertIn("<svg", res["hits"][0]["svg"])

    def test_batch_search_deduplicates_queries_and_preserves_metadata_errors_and_min_score(self):
        import numpy as np

        mol_a_name, mol_a_smi = self.LIBRARY[0]
        mol_b_name, mol_b_smi = self.LIBRARY[1]
        mol_c_name, mol_c_smi = self.LIBRARY[2]
        # Batch with: valid A, invalid SMILES, duplicate A with different name,
        # valid B (will return NaN vector), duplicate B, valid C.
        smiles_list = [mol_a_smi, "NOT_A_SMILES", mol_a_smi, mol_b_smi, mol_b_smi, mol_c_smi]
        names_list = ["Alpha_1", "Broken", "Alpha_2", "Beta_NaN_1", "Beta_NaN_2", "Gamma"]

        transform_calls: list[list[str]] = []
        orig_transform = self.fake_encoder.transform

        def custom_transform(batch):
            batch_list = list(batch)
            transform_calls.append(batch_list)
            vecs = orig_transform(batch_list).astype(np.float32, copy=True)
            for idx, smi in enumerate(batch_list):
                if smi == mol_b_smi:
                    vecs[idx, :] = np.nan
            return vecs

        scored_query_counts: list[int] = []
        orig_batch_top_k = self.server.sim.batch_top_k_cosine

        def spy_batch_top_k(queries, unit_mat, k, *args, **kwargs):
            scored_query_counts.append(int(np.asarray(queries).shape[0]))
            return orig_batch_top_k(queries, unit_mat, k, *args, **kwargs)

        with (
            mock.patch.object(self.fake_encoder, "transform", side_effect=custom_transform),
            mock.patch.object(self.server.sim, "batch_top_k_cosine", side_effect=spy_batch_top_k),
        ):
            resp = self.client.post(
                "/api/search",
                json={
                    "library": self.stem,
                    "query_smiles_list": smiles_list,
                    "query_names": names_list,
                    "top_k": 5,
                    "min_score": 0.99,
                    "render_svg": True,
                    "save_csv": True,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            job = self.wait(resp.json()["job_id"])

        self.assertEqual(job["status"], "done", job)
        # Only 3 unique eligible SMILES encoded (A, B, C), and only 2 non-NaN scored (A, C).
        self.assertEqual(transform_calls, [[mol_a_smi, mol_b_smi, mol_c_smi]])
        self.assertEqual(scored_query_counts, [2])

        res = job["result"]
        self.assertEqual(res["query_count"], 6)
        qs = res["queries"]
        self.assertEqual(len(qs), 6)

        # Query 0 and Query 2 share SMILES A -> identical hits, distinct metadata & SVGs
        self.assertTrue(qs[0]["ok"])
        self.assertTrue(qs[2]["ok"])
        self.assertEqual(qs[0]["query_index"], 0)
        self.assertEqual(qs[0]["query_name"], "Alpha_1")
        self.assertEqual(qs[0]["query_label"], "Alpha_1")
        self.assertEqual(qs[2]["query_index"], 2)
        self.assertEqual(qs[2]["query_name"], "Alpha_2")
        self.assertEqual(qs[2]["query_label"], "Alpha_2")
        self.assertEqual(qs[0]["hits"], qs[2]["hits"])
        self.assertIsNotNone(qs[0]["query_svg"])
        self.assertIsNotNone(qs[2]["query_svg"])
        self.assertGreater(len(qs[0]["hits"]), 0)
        for h in qs[0]["hits"]:
            self.assertGreaterEqual(h["score"], 0.99)

        # Query 1 is invalid SMILES
        self.assertFalse(qs[1]["ok"])
        self.assertEqual(qs[1]["query_index"], 1)
        self.assertEqual(qs[1]["query_name"], "Broken")
        self.assertEqual(qs[1]["hits"], [])
        self.assertTrue(qs[1]["error"])

        # Query 3 and Query 4 are both NaN-encoded duplicates of B
        for idx, nm in ((3, "Beta_NaN_1"), (4, "Beta_NaN_2")):
            self.assertFalse(qs[idx]["ok"])
            self.assertEqual(qs[idx]["query_index"], idx)
            self.assertEqual(qs[idx]["query_name"], nm)
            self.assertIn("NaN", qs[idx]["error"])
            self.assertEqual(qs[idx]["hits"], [])

        # Query 5 is valid C
        self.assertTrue(qs[5]["ok"])
        self.assertEqual(qs[5]["query_index"], 5)
        self.assertEqual(qs[5]["query_name"], "Gamma")
        for h in qs[5]["hits"]:
            self.assertGreaterEqual(h["score"], 0.99)

        # CSV export includes separate rows for both duplicates with their own 1-based query_index & query_name
        csv_text = self.client.get(f"/api/download/outputs/{res['output_csv_name']}").text
        csv_rows = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(
            csv_rows[0],
            ["query_index", "query_name", "query_smiles", "rank", "name", "smiles", "cosine_similarity", "library_index"],
        )
        data_rows = csv_rows[1:]
        self.assertEqual(len(data_rows), res["returned"])
        seen_qpairs = {(int(r[0]), r[1], r[2]) for r in data_rows}
        self.assertIn((1, "Alpha_1", mol_a_smi), seen_qpairs)
        self.assertIn((3, "Alpha_2", mol_a_smi), seen_qpairs)
        self.assertIn((6, "Gamma", mol_c_smi), seen_qpairs)

    def test_batch_search_all_nan_raises_expected_error(self):
        import numpy as np

        smiles_list = [self.LIBRARY[0][1], self.LIBRARY[0][1]]
        orig_transform = self.fake_encoder.transform

        def nan_transform(batch):
            return np.full_like(orig_transform(batch), np.nan, dtype=np.float32)

        with mock.patch.object(self.fake_encoder, "transform", side_effect=nan_transform):
            resp = self.client.post(
                "/api/search",
                json={
                    "library": self.stem,
                    "query_smiles_list": smiles_list,
                    "top_k": 3,
                    "render_svg": False,
                    "save_csv": False,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            job = self.wait(resp.json()["job_id"])

        self.assertEqual(job["status"], "error", job)
        self.assertIn("所有查询分子编码均失败（返回 NaN）", job.get("error") or "")

    def test_batch_search_mid_scan_cancellation_aborts_between_chunks(self):
        import threading

        chunk_started = threading.Event()
        allow_continue = threading.Event()
        chunks_completed: list[int] = []
        orig_batch_top_k = self.server.sim.batch_top_k_cosine

        def chunked_wrapper(queries, unit_mat, k, chunk_rows=16_384, on_chunk=None):
            def wrapped_on_chunk(done_rows: int, total_rows: int) -> None:
                chunks_completed.append(done_rows)
                if len(chunks_completed) == 1:
                    chunk_started.set()
                    allow_continue.wait(5.0)
                if on_chunk is not None:
                    on_chunk(done_rows, total_rows)

            return orig_batch_top_k(queries, unit_mat, k, chunk_rows=2, on_chunk=wrapped_on_chunk)

        with mock.patch.object(self.server.sim, "batch_top_k_cosine", side_effect=chunked_wrapper):
            resp = self.client.post(
                "/api/search",
                json={
                    "library": self.stem,
                    "query_smiles_list": [self.LIBRARY[0][1], self.LIBRARY[1][1]],
                    "top_k": 3,
                    "render_svg": False,
                    "save_csv": False,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            job_id = resp.json()["job_id"]
            self.assertTrue(chunk_started.wait(10.0), "batch_top_k_cosine did not reach first chunk")
            cancel_resp = self.client.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(cancel_resp.status_code, 200, cancel_resp.text)
            allow_continue.set()
            job = self.wait(job_id, timeout=15.0)

        self.assertEqual(job["status"], "cancelled", job)
        # Aborted right after the first chunk (2 rows) instead of scanning all library rows.
        self.assertEqual(chunks_completed, [2])


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class WorkflowChainingBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = (
            shutil.which("google-chrome")
            or shutil.which("chromium")
            or shutil.which("chromium-browser")
        )
        try:
            cls.browser = cls.playwright.chromium.launch(
                executable_path=chromium,
                headless=True,
                args=["--no-sandbox"],
            )
        except Error as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 900})
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(6000)
        self.errors = []
        self.predict_payloads = []
        self.search_payloads = []
        self.encode_payloads = []
        self.cluster_payloads = []
        self.train_payloads = []
        self.scaffold_payloads = []
        self.cancelled_jobs = []
        self.encode_job_status = "done"
        self.cluster_job_status = "done"
        self.train_job_status = "done"
        self.encode_valid_count = 3
        self.encode_poll_count = 0
        self.hold_encode_running = False
        self.hold_cluster_running = False
        self.hold_train_running = False
        self.csv_fixture = None
        self.models = [{"name": "demo_esol", "task_type": "regression", "score_str": "R2=0.89"}]
        self.libraries = [
            {"stem": "demo_lib", "usable": True, "n_molecules": 10, "dim": 2, "size_kb": 1, "mtime": ""}
        ]
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path == "/api/system":
            return route.fulfill(json={
                "workbench_version": "0.6.0",
                "windows": {"zao": "0.1.0"},
                "ram": {"avail_gb": 8, "total_gb": 16},
                "models": list(self.models),
            })
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path in ("/api/presets", "/api/egmof/status"):
            return route.fulfill(json={})
        if path == "/api/queue":
            return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
        if path == "/api/history":
            return route.fulfill(json={"stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0}, "records": []})
        if path == "/api/inspect":
            return route.fulfill(json={"summary": {"total": 0, "eligible": 0}, "items": []})
        if path == "/api/preflight":
            # Successful preflight is now required before any prediction,
            # including an automatic holdout step after training.
            count = len(route.request.post_data_json["smiles"])
            return route.fulfill(json={
                "evaluated_rows": count, "eligible_count": count,
                "ineligible_count": 0, "ineligible_indices": [],
            })
        if path == "/api/parse-csv":
            if self.csv_fixture is not None:
                return route.fulfill(json=self.csv_fixture)
            return route.fulfill(json={
                "columns": ["name", "smiles", "logS"],
                "smiles_col": "smiles",
                "target_candidates": ["logS"],
                "row_count": 4,
                "rows": [
                    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": "-1.82"},
                    {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "logS": "-2.15"},
                    {"name": "Ethanol", "smiles": "CCO", "logS": "0.10"},
                    {"name": "Propanol", "smiles": "CCCO", "logS": "-0.30"},
                ],
            })
        if path == "/api/scaffold":
            body = route.request.post_data_json
            self.scaffold_payloads.append(body)
            scaffolds = [f"scaf_{i}" if body.get("stratify_targets") and len(body["smiles"]) >= 4 and "c1" not in smi and "N" in smi else ("c1ccccc1" if "c1" in smi else f"acyc_{i}") for i, smi in enumerate(body["smiles"])]
            if hasattr(self, "scaffold_groups_override") and self.scaffold_groups_override is not None:
                scaffolds = list(self.scaffold_groups_override)
            stratified = False
            strategy = "group_kfold" if body.get("split_mode") == "kfold" else "group_shuffle"
            strat_status = "unstratified"
            strat_note = None
            if body.get("stratify_targets") and body.get("targets") is not None and body.get("split_mode") != "kfold":
                sres = stratified_scaffold_train_test_split(
                    scaffolds,
                    body["targets"],
                    test_size=float(body.get("test_size", 0.25)),
                    seed=int(body.get("seed", 42)),
                    column=body.get("target_col") or "target",
                )
                if sres["applied"] and sres["assignments"]:
                    assignments = sres["assignments"]
                    stratified = True
                    strategy = sres["strategy"]
                    strat_status = "applied"
                else:
                    splits = ["Train", "Train", "Test", "Test"]
                    assignments = [splits[i % len(splits)] for i in range(len(body["smiles"]))]
                    strat_status = sres["status"]
                    strat_note = sres["note"]
            else:
                splits = ["Train", "Train", "Test", "Test"]
                assignments = [splits[i % len(splits)] for i in range(len(body["smiles"]))]
            rows = []
            for i, smi in enumerate(body["smiles"]):
                r = {
                    "index": i,
                    "name": body["names"][i],
                    "smiles": smi,
                    "scaffold": scaffolds[i],
                    "split": assignments[i],
                }
                if body.get("targets") is not None:
                    r["target"] = body["targets"][i]
                rows.append(r)
            payload = {
                "total_molecules": len(rows),
                "unique_scaffolds": len(set(scaffolds)),
                "max_cluster_count": 2,
                "max_cluster_pct": 50.0,
                "output_csv_name": "scaf_out.csv",
                "top_scaffolds": [{"scaffold": "c1ccccc1", "label": "c1ccccc1", "count": 2, "svg": None}],
                "rows": rows,
                "stratified": stratified,
                "strategy": strategy,
                "warnings_cleared": True,
                "stratification_status": strat_status,
                "stratification_note": strat_note,
            }
            if body.get("targets") is not None:
                tcol = body.get("target_col") or "target"
                payload["target_col"] = tcol
                diag = compute_scaffold_split_diagnostics(assignments, body["targets"], column=tcol)
                payload["target_profile"] = diag["target_profile"]
                payload["split_stats"] = diag["split_stats"]
                payload["warnings"] = diag["warnings"]
                payload["warnings_cleared"] = len(diag["warnings"]) == 0
                if stratified and not payload["warnings_cleared"]:
                    payload["stratification_status"] = "applied_with_residual_warnings"
                    payload["stratification_note"] = (
                        "Selected the lowest-penalty feasible scaffold partition; "
                        "full balance is impossible without breaking scaffold isolation."
                    )
            return route.fulfill(json=payload)
        if path == "/api/predict":
            body = route.request.post_data_json
            self.predict_payloads.append(body)
            return route.fulfill(json={"job_id": "pred_job"})
        if path == "/api/jobs/pred_job":
            last = self.predict_payloads[-1]
            has_targets = bool(last.get("targets"))
            rows = []
            for i, smi in enumerate(last["smiles"]):
                row = {"index": i, "name": last["names"][i], "smiles": smi, "prediction": round(-0.5 - i * 0.4, 2)}
                if has_targets:
                    raw_t = last["targets"][i]
                    if raw_t != "" and raw_t is not None:
                        actual = float(raw_t)
                        row["actual"] = actual
                        row["residual"] = round(row["prediction"] - actual, 4)
                    else:
                        row["actual"] = None
                        row["residual"] = None
                rows.append(row)
            result = {"elapsed_sec": 0.3, "output_csv_name": "pred_out.csv", "rows": rows}
            if has_targets:
                n_eval = sum(1 for r in rows if r.get("actual") is not None)
                result.update({
                    "target_col": last.get("target_col") or "target",
                    "task_type": "regression",
                    "n_evaluated": n_eval,
                    "metrics": {"r2": 0.9123, "rmse": 0.245, "mae": 0.19},
                })
            return route.fulfill(json={"id": "pred_job", "status": "done", "logs": ["Done"], "result": result})
        if path == "/api/libraries":
            return route.fulfill(json={"libraries": self.libraries})
        if path.endswith("/molecules"):
            return route.fulfill(json={
                "library": "demo_lib", "offset": 0, "total": 1, "filtered_total": 1, "has_more": False,
                "molecules": [{"index": 0, "name": "QueryMol", "ok": True}],
            })
        if path == "/api/search":
            body = route.request.post_data_json
            self.search_payloads.append(body)
            return route.fulfill(json={"job_id": "search_job"})
        if path == "/api/jobs/search_job":
            last = self.search_payloads[-1]
            q_smiles = last.get("query_smiles_list") or []
            if not q_smiles:
                return route.fulfill(json={
                    "id": "search_job",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "ok": True,
                        "batch": False,
                        "library": last["library"],
                        "library_size": 10,
                        "query_is_new": False,
                        "query_name": "QueryMol",
                        "query_smiles": "CCO",
                        "returned": 2,
                        "top_score": 0.96,
                        "hits": [
                            {"rank": 1, "index": 0, "name": "NeighborA", "smiles": "CCO", "score": 0.96, "svg": None},
                            {"rank": 2, "index": 1, "name": "NeighborB", "smiles": "CCC", "score": 0.88, "svg": None},
                        ],
                        "output_csv_name": "search_lib_out.csv",
                    },
                })
            q_names = last.get("query_names") or [f"Query_{i + 1}" for i in range(len(q_smiles))]
            queries = []
            for i, (smi, nm) in enumerate(zip(q_smiles, q_names, strict=True)):
                queries.append({
                    "query_index": i,
                    "query_name": nm,
                    "query_smiles": smi,
                    "query_label": nm,
                    "query_svg": None,
                    "ok": True,
                    "error": None,
                    "returned": 2,
                    "top_score": round(0.95 - i * 0.02, 2),
                    "hits": [
                        {"rank": 1, "index": i, "name": f"Neighbor_{i + 1}A", "smiles": "CCO", "score": round(0.95 - i * 0.02, 2), "svg": None},
                        {"rank": 2, "index": i + 5, "name": f"Neighbor_{i + 1}B", "smiles": "CCC", "score": round(0.82 - i * 0.02, 2), "svg": None},
                    ],
                })
            return route.fulfill(json={
                "id": "search_job",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "ok": True,
                    "batch": True,
                    "library": last["library"],
                    "library_size": 10,
                    "query_is_new": True,
                    "query_count": len(queries),
                    "returned": len(queries) * 2,
                    "top_score": 0.95,
                    "queries": queries,
                    "output_csv_name": "search_batch_demo_lib.csv",
                },
            })
        if path == "/api/encode":
            body = route.request.post_data_json
            self.encode_payloads.append(body)
            self.encode_poll_count = 0
            return route.fulfill(json={"job_id": "enc_job"})
        if path == "/api/jobs/enc_job/cancel":
            self.cancelled_jobs.append("enc_job")
            self.encode_job_status = "cancelled"
            self.hold_encode_running = False
            return route.fulfill(json={"ok": True, "status": "cancelled"})
        if path == "/api/jobs/enc_job":
            self.encode_poll_count += 1
            if self.hold_encode_running:
                return route.fulfill(json={
                    "id": "enc_job",
                    "status": "running",
                    "logs": ["Encoding…"],
                    "progress": {"phase": "encoding", "current": 1, "total": 3, "percent": 33.0},
                })
            if self.encode_job_status == "cancelled":
                return route.fulfill(json={"id": "enc_job", "status": "cancelled", "error": "Cancelled", "logs": ["Cancelled"]})
            new_stem = "predict_cluster_20261212"
            if self.encode_valid_count > 0 and not any(lib["stem"] == new_stem for lib in self.libraries):
                self.libraries.insert(0, {
                    "stem": new_stem, "usable": True, "n_molecules": self.encode_valid_count, "dim": 2048, "size_kb": 4, "mtime": "",
                })
            return route.fulfill(json={
                "id": "enc_job",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "ok": True,
                    "engine": "windows",
                    "conformer_backend": "rdkit",
                    "peak_vram_mib": 0.0,
                    "valid_count": self.encode_valid_count,
                    "total_count": 3,
                    "dim": 2048,
                    "elapsed_sec": 0.5,
                    "output_npy_name": f"{new_stem}.npy",
                    "output_csv_name": f"{new_stem}.csv",
                    "rows": [],
                    "cosine": {"names": [], "matrix": []},
                    "pca": {"points": [], "explained_ratio": [0.5, 0.5]},
                },
            })
        if path == "/api/cluster":
            body = route.request.post_data_json
            self.cluster_payloads.append(body)
            return route.fulfill(json={"job_id": "cl_job"})
        if path == "/api/jobs/cl_job/cancel":
            self.cancelled_jobs.append("cl_job")
            self.cluster_job_status = "cancelled"
            self.hold_cluster_running = False
            return route.fulfill(json={"ok": True, "status": "cancelled"})
        if path == "/api/jobs/cl_job":
            if self.hold_cluster_running:
                return route.fulfill(json={
                    "id": "cl_job",
                    "status": "running",
                    "logs": ["Clustering…"],
                    "progress": {"phase": "clustering", "current": 1, "total": 2, "percent": 50.0},
                })
            if self.cluster_job_status == "cancelled":
                return route.fulfill(json={"id": "cl_job", "status": "cancelled", "error": "Cancelled", "logs": ["Cancelled"]})
            last = self.cluster_payloads[-1]
            return route.fulfill(json={
                "id": "cl_job",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "library": last["library"],
                    "library_size": 3,
                    "n_molecules": 3,
                    "n_picked": 2,
                    "silhouette": 0.61,
                    "pick_spread": {"min_distance": 0.3, "mean_distance": 0.5},
                    "output_csv_name": "cluster_out.csv",
                    "pca": {
                        "explained_ratio": [0.6, 0.4],
                        "points": [
                            {"index": 0, "x": -0.4, "y": 0.1, "c": 0, "name": "Mol1", "smiles": "CCO"},
                            {"index": 1, "x": 0.4, "y": -0.1, "c": 1, "name": "Mol2", "smiles": "CCC"},
                        ],
                    },
                    "clusters": [
                        {"id": 0, "size": 2, "share": 0.67, "mean_similarity": 0.9, "representative": {"index": 0, "name": "Mol1", "smiles": "CCO", "svg": None}},
                        {"id": 1, "size": 1, "share": 0.33, "mean_similarity": 1.0, "representative": {"index": 1, "name": "Mol2", "smiles": "CCC", "svg": None}},
                    ],
                    "picked": [
                        {"rank": 1, "index": 0, "name": "Mol1", "smiles": "CCO", "cluster": 0, "svg": None},
                        {"rank": 2, "index": 1, "name": "Mol2", "smiles": "CCC", "cluster": 1, "svg": None},
                    ],
                },
            })
        if path == "/api/train":
            body = route.request.post_data_json
            self.train_payloads.append(body)
            return route.fulfill(json={"job_id": "train_job"})
        if path == "/api/jobs/train_job/cancel":
            self.cancelled_jobs.append("train_job")
            self.train_job_status = "cancelled"
            self.hold_train_running = False
            return route.fulfill(json={"ok": True, "status": "cancelled"})
        if path == "/api/jobs/train_job":
            if self.hold_train_running:
                return route.fulfill(json={
                    "id": "train_job",
                    "status": "running",
                    "logs": ["Training…"],
                    "progress": {"phase": "training", "current": 1, "total": 5, "percent": 20.0},
                })
            if self.train_job_status == "cancelled":
                return route.fulfill(json={"id": "train_job", "status": "cancelled", "error": "Cancelled", "logs": ["Cancelled"]})
            last = self.train_payloads[-1]
            model_name = last.get("model_name") or "zao_model"
            if not any(m["name"] == model_name for m in self.models):
                self.models.insert(0, {
                    "name": model_name,
                    "task_type": last.get("task_type") or "regression",
                    "score_str": "ROC_AUC=0.92" if last.get("task_type") == "classification" else "R2=0.91",
                })
            return route.fulfill(json={
                "id": "train_job",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "model_name": model_name,
                    "task_type": last.get("task_type") or "regression",
                    "best_score": 0.92,
                    "scoring": last.get("scoring") or ("roc_auc" if last.get("task_type") == "classification" else "r2"),
                    "best_params": {"model": "Ridge"},
                    "elapsed_sec": 0.4,
                    "n_samples": len(last.get("smiles") or []),
                    "parity": [],
                },
            })
        if path == "/api/egmof/extract-linkers":
            return route.fulfill(json={
                "mofs": [],
                "output_linkers_csv_name": "egmof_linkers.csv",
                "summary": {"total_mofs": 1, "unique_linkers": 2, "known_linkers": 1, "novel_linkers": 1, "zao_eligible_count": 2},
                "linkers": [
                    {"index": 0, "linker_id": "L1", "is_novel": False, "cn": 2, "caps_applied": "-COOH", "capped_smiles": "O=C(O)c1ccc(C(=O)O)cc1", "mof_count": 1, "source_mofs": [], "inspection": {"eligible": True, "mw": 166.1, "reason": "OK"}},
                    {"index": 1, "linker_id": "L2", "is_novel": True, "cn": 2, "caps_applied": "-COOH", "capped_smiles": "O=C(O)c1ccncc1", "mof_count": 1, "source_mofs": [], "inspection": {"eligible": True, "mw": 123.1, "reason": "OK"}},
                ],
            })
        return route.fulfill(status=404, json={"detail": f"unhandled {path}"})

    def test_scaffold_holdout_split_to_predict_displays_metrics_and_actuals(self):
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,logS\nAspirin,CC(=O)Oc1ccccc1C(=O)O,-1.82\nNaproxen,COc1ccc2cc(C(C)C(=O)O)ccc2c1,-2.15\nEthanol,CCO,0.10\nPropanol,CCCO,-0.30\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.page.locator("#scaffold-split-filter").select_option("Test")
        self.page.locator("#btn-scaffold-to-predict").click()

        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#pred-holdout-badge")).to_be_visible()
        expect(self.page.locator("#pred-holdout-badge-text")).to_have_text("Holdout labels: logS (2)")

        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-holdout-metrics")).to_be_visible()
        expect(self.page.locator("#pred-holdout-metrics")).to_contain_text("R2")
        expect(self.page.locator("#pred-holdout-metrics")).to_contain_text("0.9123")
        expect(self.page.locator("#pred-actual-th")).to_be_visible()
        expect(self.page.locator("#pred-actual-th")).to_have_text("Actual (logS)")
        expect(self.page.locator("#pred-residual-th")).to_be_visible()

        self.assertEqual(self.predict_payloads[-1]["target_col"], "logS")
        self.assertEqual(self.predict_payloads[-1]["targets"], ["0.10", "-0.30"])

    def test_excluding_a_holdout_row_keeps_labels_aligned_and_is_reversible(self):
        def audited(route):
            smiles = route.request.post_data_json["smiles"]
            bad = [i for i, smi in enumerate(smiles) if smi == "CCO"]
            return route.fulfill(json={
                "evaluated_rows": len(smiles), "eligible_count": len(smiles) - len(bad),
                "ineligible_indices": bad,
            })

        self.page.route("**/api/preflight", audited)
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.page.locator("#scaffold-split-filter").select_option("Test")
        self.page.locator("#btn-scaffold-to-predict").click()
        badge = self.page.locator("#pred-holdout-badge-text")
        exclude = self.page.locator("#btn-exclude-pred-ineligible")
        exclude.click()
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(badge).to_have_text("Holdout labels: logS (1)")
        self.page.locator("#btn-undo-predict-clean").click()
        expect(badge).to_have_text("Holdout labels: logS (2)")
        exclude.click()
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(badge).to_have_text("Holdout labels: logS (1)")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.assertEqual(self.predict_payloads[-1]["smiles"], ["CCCO"])
        self.assertEqual(self.predict_payloads[-1]["targets"], ["-0.30"])

    def test_reset_drops_labels_even_when_the_same_smiles_are_entered_again(self):
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        self.page.locator("#scaffold-split-filter").select_option("Test")
        self.page.locator("#btn-scaffold-to-predict").click()
        badge = self.page.locator("#pred-holdout-badge")
        expect(badge).to_be_visible()
        self.page.once("dialog", lambda dialog: dialog.accept())
        self.page.locator("#btn-reset-session").click()
        field = self.page.locator("#pred-smiles-input")
        expect(field).to_have_value("")
        field.fill("New sample,CCO")
        expect(badge).to_be_hidden(timeout=1000)
        expect(self.page.locator("#scaffold-csv-mapper")).to_be_hidden()

    def test_predict_direct_csv_target_import_edit_safe_reconciliation_reload_and_export(self):
        self.page.route(
            "**/api/parse-csv",
            lambda route: route.fulfill(json={
                "columns": ["name", "smiles", "logS"],
                "smiles_col": "smiles",
                "target_candidates": ["logS"],
                "row_count": 4,
                "rows": [
                    {"name": "EthanolA", "smiles": "CCO", "logS": "0.10"},
                    {"name": "BadMol", "smiles": "BAD_SMI", "logS": "-9.99"},
                    {"name": "Propanol", "smiles": "CCCO", "logS": "-0.30"},
                    {"name": "EthanolB", "smiles": "CCO", "logS": "0.25"},
                ],
            }),
        )
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-file-input").set_input_files({
            "name": "holdout.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,logS\nEthanolA,CCO,0.10\nBadMol,BAD_SMI,-9.99\nPropanol,CCCO,-0.30\nEthanolB,CCO,0.25\n",
        })
        expect(self.page.locator("#pred-csv-mapper")).to_be_visible()
        expect(self.page.locator("#pred-csv-target-col")).to_be_visible()
        expect(self.page.locator("#pred-csv-target-col")).to_have_value("logS")
        expect(self.page.locator("#pred-holdout-badge")).to_be_visible()
        expect(self.page.locator("#pred-holdout-badge-text")).to_have_text("Holdout labels: logS (4)")

        # Delete invalid row, reorder remaining rows (preserving duplicate CCO occurrence order), and append an unlabeled row
        edited = "Propanol,CCCO\nEthanolA,CCO\nNewMol,CCCC\nEthanolB,CCO"
        self.page.locator("#pred-smiles-input").fill(edited)
        expect(self.page.locator("#pred-holdout-badge-text")).to_have_text(
            "Holdout labels: logS (3/4 matched, 1 unlabeled)"
        )
        expect(self.page.locator("#pred-holdout-badge-text")).to_have_class("badge badge-warn")

        # Reload browser tab and verify both SMILES input and holdout labels restore
        self.page.wait_for_timeout(350)
        self.page.reload()
        expect(self.page.locator("#pred-smiles-input")).to_have_value(edited)
        expect(self.page.locator("#pred-holdout-badge")).to_be_visible()
        expect(self.page.locator("#pred-holdout-badge-text")).to_have_text(
            "Holdout labels: logS (3/4 matched, 1 unlabeled)"
        )

        # Run prediction and verify aligned targets (including "" for the appended row)
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-holdout-metrics")).to_be_visible()
        self.assertEqual(self.predict_payloads[-1]["target_col"], "logS")
        self.assertEqual(self.predict_payloads[-1]["smiles"], ["CCCO", "CCO", "CCCC", "CCO"])
        self.assertEqual(self.predict_payloads[-1]["targets"], ["-0.30", "0.10", "", "0.25"])

        # Export selected holdout rows -> 6 columns including actual & residual
        with self.page.expect_download() as dl_info:
            self.page.locator("#btn-pred-export-csv").click()
        csv_text = dl_info.value.path().read_text(encoding="utf-8-sig")
        csv_lines = [line.split(",") for line in csv_text.strip().splitlines()]
        self.assertEqual(csv_lines[0], ["index", "name", "smiles", "prediction", "actual", "residual"])
        self.assertEqual(len(csv_lines), 5)
        self.assertEqual(csv_lines[1][4], "-0.3")
        self.assertEqual(csv_lines[3][4], "")

        # Clearing holdout labels removes badge, runs unlabeled prediction, and exports 4 columns
        self.page.locator("#btn-pred-clear-holdout").click()
        expect(self.page.locator("#pred-holdout-badge")).to_be_hidden()
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-holdout-metrics")).to_be_hidden()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.assertNotIn("targets", self.predict_payloads[-1])
        with self.page.expect_download() as dl_unlabeled:
            self.page.locator("#btn-pred-export-csv").click()
        unlabeled_text = dl_unlabeled.value.path().read_text(encoding="utf-8-sig")
        unlabeled_lines = [line.split(",") for line in unlabeled_text.strip().splitlines()]
        self.assertEqual(unlabeled_lines[0], ["index", "name", "smiles", "prediction"])

    def test_predict_large_history_replay_restores_holdout_targets(self):
        n_rows = 505
        restored_calls = []
        truncated_record = {
            "job_id": "pred_big_hist",
            "kind": "predict",
            "status": "done",
            "label": f"Predict {n_rows} molecules",
            "engine": "windows",
            "created_at": "2026-12-14T10:00:00Z",
            "duration_sec": 1.2,
            "params": {"模型": "demo_esol", "分子数": n_rows, "验证标签": "logS"},
            "outputs": [{"folder": "outputs", "name": "pred_big_hist.csv"}],
            "replay": {
                "model_name": "demo_esol",
                "target_col": "logS",
                "source_csv": "pred_big_hist.csv",
                "truncated": True,
                "total_rows": n_rows,
            },
        }
        restored_replay = {
            **truncated_record["replay"],
            "names": [f"Mol_{i + 1}" for i in range(n_rows)],
            "smiles": [f"C{'C' * (i % 4)}O" for i in range(n_rows)],
            "targets": [f"{i * 0.1:.1f}" for i in range(n_rows)],
        }

        def history_handler(route):
            url = route.request.url
            if "/api/history/pred_big_hist" in url:
                if "restore_inputs=true" in url:
                    restored_calls.append(url)
                    return route.fulfill(json={**truncated_record, "replay": restored_replay})
                return route.fulfill(json=truncated_record)
            return route.fulfill(json={
                "stats": {"total": 1, "by_status": {"done": 1}, "by_kind": {"predict": 1}, "total_runtime_sec": 1.2},
                "records": [truncated_record],
                "total": 1,
                "offset": 0,
                "limit": 100,
                "has_more": False,
            })

        self.page.route("**/api/history**", history_handler)
        self.page.locator("#tab-btn-history").click()
        expect(self.page.locator('#history-list .history-item[data-id="pred_big_hist"]')).to_be_visible()
        self.page.click('.history-item[data-id="pred_big_hist"] summary')
        self.page.click('[data-replay-load="pred_big_hist"]')

        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        self.assertEqual(len(restored_calls), 1)
        expect(self.page.locator("#pred-holdout-badge")).to_be_visible()
        expect(self.page.locator("#pred-holdout-badge-text")).to_have_text(f"Holdout labels: logS ({n_rows})")

        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.assertEqual(self.predict_payloads[-1]["target_col"], "logS")
        self.assertEqual(len(self.predict_payloads[-1]["targets"]), n_rows)
        self.assertEqual(self.predict_payloads[-1]["targets"][0], "0.0")
        self.assertEqual(self.predict_payloads[-1]["targets"][-1], f"{(n_rows - 1) * 0.1:.1f}")

    def test_predict_five_molecules_to_batch_similarity_search(self):
        self.page.locator("#tab-btn-train").click()
        five = "\n".join(f"Hit{i + 1},{'C' * (i + 2)}O" for i in range(5))
        self.page.locator("#pred-smiles-input").fill(five)
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-search").click()
        expect(self.page.locator("#panel-search")).to_have_class("tab-panel active")
        expect(self.page.locator("#search-query-count")).to_be_visible()
        expect(self.page.locator("#search-query-count")).to_contain_text("5 query molecules ready")

        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator(".search-batch-group")).to_have_count(5)
        self.assertEqual(len(self.search_payloads[-1]["query_smiles_list"]), 5)
        self.assertEqual(self.search_payloads[-1]["query_names"], ["Hit1", "Hit2", "Hit3", "Hit4", "Hit5"])
        expect(self.page.locator("#dl-search-csv")).to_be_visible()

    def _confirm_recipe_review(self):
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_hidden()

    def test_encode_for_clustering_chains_automatically_to_cluster(self):
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()

        expect(self.page.locator("#panel-cluster")).to_have_class("tab-panel active")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(self.page.locator("#workflow-chain-steps")).to_contain_text("predict_cluster_20261212")
        expect(self.page.locator("#workflow-chain-steps")).to_contain_text("cluster_out.csv")
        self.assertEqual(len(self.encode_payloads), 1)
        self.assertEqual(len(self.cluster_payloads), 1)
        self.assertEqual(self.cluster_payloads[0]["library"], "predict_cluster_20261212")

    def test_cancel_chain_stops_automatic_handoff_to_cluster(self):
        self.hold_encode_running = True
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Cluster")

        # Click Cancel Chain while encode is running -> must cancel bound encode job & hide banner
        self.page.locator("#btn-cancel-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        expect(self.page.locator("#encode-status-badge")).to_have_text("Cancelled")
        self.assertIn("enc_job", self.cancelled_jobs)
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        self.assertEqual(self.cluster_payloads, [])

    def test_busy_encode_slot_rejects_chain_without_hijacking(self):
        self.hold_encode_running = True
        self.page.locator("#encode-smiles-input").fill("Existing,c1ccccc1")
        self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-status-badge")).to_have_text("Running")

        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        expect(self.page.locator("#global-toast")).to_contain_text("busy")
        self.assertEqual(len(self.encode_payloads), 1)
        self.assertEqual(self.page.locator("#encode-smiles-input").input_value(), "Existing,c1ccccc1")

        # Complete the unrelated encode job -> must NOT hijack or launch Cluster
        self.hold_encode_running = False
        self.page.locator("#tab-btn-encode").click()
        expect(self.page.locator("#encode-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        self.assertEqual(self.cluster_payloads, [])

    def test_busy_cluster_slot_pauses_encode_to_cluster_chain_and_allows_retry(self):
        self.hold_cluster_running = True
        self.page.locator("#tab-btn-cluster").click()
        expect(self.page.locator("#cluster-library")).to_have_value("demo_lib")
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-status-badge")).to_have_text("Running")

        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#encode-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("busy")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_visible()
        expect(self.page.locator("#btn-cancel-chain")).to_be_hidden()
        expect(self.page.locator("#global-toast")).to_contain_text("busy")
        self.assertEqual(len(self.encode_payloads), 1)
        self.assertEqual(len(self.cluster_payloads), 1)

        # Unrelated cluster job remains undisturbed and finishes normally
        self.hold_cluster_running = False
        self.page.locator("#tab-btn-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        self.assertEqual(len(self.cluster_payloads), 1)

        # Once slot clears, Retry Step runs the chained Cluster job with the encoded library
        self.page.locator("#btn-retry-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        self.assertEqual(len(self.cluster_payloads), 2)
        self.assertEqual(self.cluster_payloads[-1]["library"], "predict_cluster_20261212")

    def test_cancel_chain_during_in_flight_submission_cancels_returned_job(self):
        gate = {"release": False}

        def delayed_encode(route):
            body = route.request.post_data_json
            self.encode_payloads.append(body)
            deadline = time.time() + 5.0
            while not gate["release"] and time.time() < deadline:
                self.page.wait_for_timeout(25)
            return route.fulfill(json={"job_id": "enc_job"})

        self.hold_encode_running = True
        self.page.route("**/api/encode", delayed_encode)
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        self.page.locator("#btn-cancel-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

        gate["release"] = True
        expect(self.page.locator("#encode-status-badge")).to_have_text("Cancelled")
        self.assertIn("enc_job", self.cancelled_jobs)
        self.assertEqual(self.cluster_payloads, [])

    def test_scaffold_binary_targets_select_classification_and_preflight_respects_manual_override(self):
        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 4,
            "rows": [
                {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "active": "1"},
                {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "active": "0"},
                {"name": "Ethanol", "smiles": "CCO", "active": "1"},
                {"name": "Propanol", "smiles": "CCCO", "active": "0"},
            ],
        }
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#tr-task-type").select_option("regression")
        self.page.locator("#tr-scoring").select_option("r2")

        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "binary.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.page.locator("#scaffold-split-filter").select_option("Train")
        self.page.locator("#btn-scaffold-to-train").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#tr-task-type")).to_have_value("classification")
        expect(self.page.locator("#tr-scoring")).to_have_value("auto")

        self.page.locator("#btn-run-train").click()
        expect(self.page.locator("#train-results")).to_be_visible()
        self.assertEqual(self.train_payloads[-1]["task_type"], "classification")
        self.assertEqual(self.train_payloads[-1]["y"], ["1", "0"])

        # Verify /api/preflight target_profile auto-applies when user has not overridden #tr-task-type
        def preflight_clf(route):
            return route.fulfill(json={
                "evaluated_rows": 2,
                "eligible_count": 2,
                "ineligible_indices": [],
                "target_profile": {
                    "column": "grade",
                    "inferred_task": "classification",
                    "unique_count": 3,
                    "non_empty_count": 24,
                    "is_binary": False,
                    "class_balance_ratio": 0.8,
                    "imbalanced": False,
                    "recommended_scoring": "f1_macro",
                },
            })

        self.page.route("**/api/preflight", preflight_clf)
        self.csv_fixture = {
            "columns": ["name", "smiles", "grade"],
            "smiles_col": "smiles",
            "target_candidates": ["grade"],
            "row_count": 4,
            "rows": [
                {"name": "M1", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "grade": "1"},
                {"name": "M2", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "grade": "2"},
                {"name": "M3", "smiles": "CCO", "grade": "3"},
                {"name": "M4", "smiles": "CCCO", "grade": "4"},
            ],
        }
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "grades.csv", "mimeType": "text/csv", "buffer": b"name,smiles,grade\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.page.locator("#btn-scaffold-to-train").click()
        expect(self.page.locator("#tr-task-type")).to_have_value("classification")

    def test_scaffold_train_holdout_predict_one_click_chain_and_cancel(self):
        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 4,
            "rows": [
                {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "active": "1"},
                {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "active": "0"},
                {"name": "Ethanol", "smiles": "CCO", "active": "1"},
                {"name": "Propanol", "smiles": "CCCO", "active": "0"},
            ],
        }
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "binary.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#btn-scaffold-train-holdout")).to_be_enabled()

        # Hold train briefly to verify banner text, then release to complete holdout predict
        self.hold_train_running = True
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Train")
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Holdout Predict")

        self.hold_train_running = False
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-holdout-metrics")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")

        self.assertEqual(len(self.train_payloads), 1)
        self.assertEqual(self.train_payloads[0]["task_type"], "classification")
        self.assertEqual(self.train_payloads[0]["y"], ["1", "0"])
        self.assertEqual(len(self.predict_payloads), 1)
        self.assertEqual(self.predict_payloads[0]["model_name"], self.train_payloads[0]["model_name"])
        self.assertEqual(self.predict_payloads[0]["target_col"], "active")
        self.assertEqual(self.predict_payloads[0]["targets"], ["1", "0"])

        # Now test cancelling during Train step
        self.hold_train_running = True
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        self.page.locator("#btn-cancel-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        expect(self.page.locator("#train-status-badge")).to_have_text("Cancelled")
        self.assertIn("train_job", self.cancelled_jobs)
        self.assertEqual(len(self.predict_payloads), 1)

    def test_new_chain_ui_and_toasts_render_in_zh_and_en(self):
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#btn-scaffold-train-holdout")).to_have_text("Train & Holdout Predict")

        # Switch to Chinese locale
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#btn-scaffold-train-holdout")).to_have_text("一键训练并留出预测")

        self.hold_train_running = True
        self.page.locator("#btn-scaffold-train-holdout").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        expect(self.page.locator("#recipe-review-confirm")).to_have_text("确认并启动")
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("模型训练")
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("留出预测")
        self.page.locator("#btn-cancel-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

    def test_cancel_encode_job_clears_chain_and_aborts_cluster(self):
        self.hold_encode_running = True
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()

        self.page.locator("#btn-cancel-encode").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        self.assertEqual(self.cluster_payloads, [])

    def test_zero_valid_encoded_molecules_aborts_chain_cleanly(self):
        self.encode_valid_count = 0
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,BAD1\nM2,BAD2")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#encode-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        self.assertEqual(self.cluster_payloads, [])

        # Adjust inputs and retry in place -> completes step 1 and advances to Cluster
        self.encode_valid_count = 3
        self.page.locator("#encode-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-retry-chain").click()
        expect(self.page.locator("#panel-cluster")).to_have_class("tab-panel active")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.cluster_payloads), 1)

    def test_scaffold_diagnostics_seed_and_train_holdout_guards(self):
        # 1. Unlabeled split omits diagnostics card and seed input appears only in shuffle mode
        self.page.locator("#tab-btn-scaffold").click()
        expect(self.page.locator("#scaf-seed-wrap")).to_be_hidden()
        self.page.locator("#scaf-mode").select_option("shuffle")
        expect(self.page.locator("#scaf-seed-wrap")).to_be_visible()
        self.page.locator("#scaf-seed").fill("123")
        self.page.locator("#scaffold-smiles-input").fill("M1,c1ccccc1\nM2,c1ccccc1C\nM3,CCO\nM4,CCCO")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaffold-diagnostics-card")).to_be_hidden()
        self.assertEqual(self.scaffold_payloads[-1]["seed"], 123)

        # 2. Single-class Train split renders diagnostics + warning banner + split filter badge and blocks Train+Holdout
        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 4,
            "rows": [
                {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "active": "1"},
                {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "active": "1"},
                {"name": "Ethanol", "smiles": "CCO", "active": "0"},
                {"name": "Propanol", "smiles": "CCCO", "active": "1"},
            ],
        }
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "collapsed_train.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-diagnostics-card")).to_be_visible()
        expect(self.page.locator("#scaffold-warnings-banner")).to_be_visible()
        expect(self.page.locator("#scaffold-warnings-banner")).to_contain_text("Train")
        expect(self.page.locator("#scaffold-split-filter option[value='Train']")).to_contain_text("Single class")

        chain_btn = self.page.locator("#btn-scaffold-train-holdout")
        expect(chain_btn).to_have_attribute("aria-disabled", "true")
        expect(chain_btn).to_have_attribute("aria-describedby", "scaffold-train-holdout-hint")
        expect(self.page.locator("#scaffold-train-holdout-hint")).to_contain_text("one class")

        chain_btn.click(force=True)
        self.assertEqual(len(self.train_payloads), 0)
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")

        # 3. Balanced Train + missing-class Test requires confirmation before launching
        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 4,
            "rows": [
                {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "active": "1"},
                {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "active": "0"},
                {"name": "Ethanol", "smiles": "CCO", "active": "0"},
                {"name": "Propanol", "smiles": "CCCO", "active": "0"},
            ],
        }
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "missing_test.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-diagnostics-card")).to_be_visible()
        expect(self.page.locator("#scaffold-warnings-banner")).to_contain_text("Holdout split 'Test'")
        self.assertIsNone(chain_btn.get_attribute("aria-disabled"))

        chain_btn.click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        expect(self.page.locator("#recipe-review-warnings")).to_contain_text("Test")
        self.page.locator("#recipe-review-cancel").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_hidden()
        self.assertEqual(len(self.train_payloads), 0)

        chain_btn.click()
        self._confirm_recipe_review()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.assertEqual(len(self.train_payloads), 1)
        self.assertEqual(len(self.predict_payloads), 1)

        # 4. Regression split renders summary stats, mean shift warning, and supports zh/en toggle
        self.page.locator("#tab-btn-scaffold").click()
        self.csv_fixture = {
            "columns": ["name", "smiles", "logS"],
            "smiles_col": "smiles",
            "target_candidates": ["logS"],
            "row_count": 4,
            "rows": [
                {"name": "A", "smiles": "c1ccccc1", "logS": "1.0"},
                {"name": "B", "smiles": "c1ccccc1C", "logS": "2.0"},
                {"name": "C", "smiles": "CCO", "logS": "10.0"},
                {"name": "D", "smiles": "CCCO", "logS": "12.0"},
            ],
        }
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "reg_shift.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-diagnostics-card")).to_be_visible()
        expect(self.page.locator("#scaffold-diag-badge")).to_contain_text("Regression")
        expect(self.page.locator("#scaffold-warnings-banner")).to_contain_text("Mean Shift")
        expect(self.page.locator("#scaffold-split-stats-tbody")).to_contain_text("11 ± 1")

        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#scaffold-diag-badge")).to_contain_text("回归")
        expect(self.page.locator("#scaffold-warnings-banner")).to_contain_text("均值偏移")

    def test_scaffold_inline_stratified_recovery_unblocks_train_holdout_and_handles_dominant_scaffold(self):
        self.page.locator("#tab-btn-scaffold").click()
        # Checking stratify toggle in kfold mode reveals seed input
        expect(self.page.locator("#scaf-seed-wrap")).to_be_hidden()
        self.page.locator("#scaf-stratify").check()
        expect(self.page.locator("#scaf-seed-wrap")).to_be_visible()
        self.page.locator("#scaf-stratify").uncheck()
        expect(self.page.locator("#scaf-seed-wrap")).to_be_hidden()

        # Switch to shuffle mode with a 6-molecule dataset whose unstratified split collapses Train
        self.page.locator("#scaf-mode").select_option("shuffle")
        self.scaffold_groups_override = ["s1", "s2", "s3", "s4", "s5", "s6"]
        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 6,
            "rows": [
                {"name": "M1", "smiles": "c1ccccc1", "active": "1"},
                {"name": "M2", "smiles": "c1ccccc1C", "active": "1"},
                {"name": "M3", "smiles": "CCO", "active": "0"},
                {"name": "M4", "smiles": "CCCO", "active": "0"},
                {"name": "M5", "smiles": "CCCCO", "active": "1"},
                {"name": "M6", "smiles": "CCCCCO", "active": "1"},
            ],
        }
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "recover.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-warnings-banner")).to_be_visible()
        expect(self.page.locator("#btn-scaffold-train-holdout")).to_have_attribute("aria-disabled", "true")
        recover_btn = self.page.locator("#btn-scaffold-stratify-recover")
        expect(recover_btn).to_be_visible()
        self.assertFalse(self.scaffold_payloads[-1]["stratify_targets"])

        # Click inline recovery button -> checks toolbar checkbox, re-runs with stratify_targets=True, clears warnings, re-enables Train+Holdout
        recover_btn.click()
        expect(self.page.locator("#scaf-stratify")).to_be_checked()
        expect(self.page.locator("#scaffold-warnings-banner")).to_be_hidden()
        expect(recover_btn).to_be_hidden()
        expect(self.page.locator("#scaffold-stratify-note")).to_be_visible()
        expect(self.page.locator("#scaffold-diag-badge")).to_contain_text("Stratified")
        self.assertTrue(self.scaffold_payloads[-1]["stratify_targets"])
        self.assertIsNone(self.page.locator("#btn-scaffold-train-holdout").get_attribute("aria-disabled"))

        # Dominant scaffold scenario: uncheck stratify, run collapsed split, recover -> shows residual warning note and hides recover button
        self.page.locator("#scaf-stratify").uncheck()
        self.scaffold_groups_override = ["dom_pos", "dom_pos", "neg_1", "neg_2", "neg_3", "neg_4"]
        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 6,
            "rows": [
                {"name": "P1", "smiles": "c1ccccc1", "active": "1"},
                {"name": "P2", "smiles": "c1ccccc1C", "active": "1"},
                {"name": "N1", "smiles": "CCO", "active": "0"},
                {"name": "N2", "smiles": "CCCO", "active": "0"},
                {"name": "N3", "smiles": "CCCCO", "active": "0"},
                {"name": "N4", "smiles": "CCCCCO", "active": "0"},
            ],
        }
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "dominant.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(recover_btn).to_be_visible()
        recover_btn.click()
        expect(recover_btn).to_be_hidden()
        expect(self.page.locator("#scaffold-warnings-banner")).to_be_visible()
        expect(self.page.locator("#scaffold-stratify-note")).to_contain_text("dominant scaffold")
        self.scaffold_groups_override = None

    def test_reload_during_active_encode_to_cluster_chain_restores_and_completes(self):
        self.hold_encode_running = True
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#encode-status-badge")).to_have_text("Running")
        self.page.wait_for_timeout(150)

        # Reload while encode job is still running
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Cluster")

        # Complete step 1 -> step 2 (Cluster) should launch automatically
        self.hold_encode_running = False
        expect(self.page.locator("#panel-cluster")).to_have_class("tab-panel active")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.cluster_payloads), 1)
        self.assertEqual(self.cluster_payloads[0]["library"], "predict_cluster_20261212")

    def test_reload_after_train_completed_advances_to_holdout_predict_with_targets(self):
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.hold_train_running = True
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#train-status-badge")).to_have_text("Training")
        self.page.wait_for_timeout(150)

        # Step 1 finishes on the server before the reloaded page initializes
        self.hold_train_running = False
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-holdout-metrics")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")

        self.assertEqual(len(self.predict_payloads), 1)
        self.assertEqual(self.predict_payloads[0]["model_name"], self.train_payloads[0]["model_name"])
        self.assertEqual(self.predict_payloads[0]["smiles"], ["CCO", "CCCO"])
        self.assertEqual(self.predict_payloads[0]["target_col"], "logS")
        self.assertEqual(self.predict_payloads[0]["targets"], ["0.10", "-0.30"])

    def test_train_chain_syncs_selected_library_and_clears_when_zao_unchecked(self):
        # Load libraries on Train tab and select demo_lib with ZAO enabled
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#tr-library-select option[value='demo_lib']")).to_be_attached()
        self.page.locator("#tr-use-zao").check()
        self.page.locator("#tr-library-select").select_option("demo_lib")
        self.page.locator("#pred-library-select").select_option("")

        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(self.page.locator("#pred-library-select")).to_have_value("demo_lib")
        self.assertEqual(self.train_payloads[-1]["library"], "demo_lib")
        self.assertEqual(self.predict_payloads[-1]["library"], "demo_lib")

        # Now uncheck ZAO on Train (pred-library-select still holds demo_lib) -> Holdout Predict must clear it
        self.page.locator("#tr-use-zao").uncheck()
        self.page.locator("#tab-btn-scaffold").click()
        self.hold_train_running = True
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#train-status-badge")).to_have_text("Training")
        self.hold_train_running = False
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(self.page.locator("#pred-library-select")).to_have_value("")
        self.assertEqual(len(self.train_payloads), 2)
        self.assertEqual(len(self.predict_payloads), 2)
        self.assertIsNone(self.train_payloads[-1]["library"])
        self.assertIsNone(self.predict_payloads[-1]["library"])

    def test_scaffold_train_chain_awaits_preflight_applies_recommended_cv_and_pauses_on_block(self):
        preflight_mode = {"mode": "cv3"}

        def custom_preflight(route):
            body = route.request.post_data_json
            count = len(body["smiles"])
            if preflight_mode["mode"] == "cv3":
                self.page.wait_for_timeout(120)
                return route.fulfill(json={
                    "evaluated_rows": count,
                    "eligible_count": count,
                    "ineligible_count": 0,
                    "ineligible_indices": [],
                    "cv_feasible": True,
                    "recommended_cv": 3,
                    "generic_scaffolds": 3,
                })
            if preflight_mode["mode"] == "blocked":
                return route.fulfill(json={
                    "evaluated_rows": count,
                    "eligible_count": count,
                    "ineligible_count": 0,
                    "ineligible_indices": [],
                    "cv_feasible": False,
                    "recommended_cv": 0,
                    "generic_scaffolds": 1,
                })
            return route.fulfill(json={
                "evaluated_rows": count,
                "eligible_count": count,
                "ineligible_count": 0,
                "ineligible_indices": [],
            })

        self.page.route("**/api/preflight", custom_preflight)
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        # Clean tr-cv -> awaits preflight and submits recommended_cv=3
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(self.train_payloads[-1]["cv"], 3)

        # Manual override of tr-cv (dirty) -> must be preserved instead of overwritten by recommended_cv=3
        self.page.locator("#tr-cv").fill("4")
        self.page.locator("#tr-cv").dispatch_event("change")
        self.page.locator("#tab-btn-scaffold").click()
        self.hold_train_running = True
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#train-status-badge")).to_have_text("Training")
        self.hold_train_running = False
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.train_payloads), 2)
        self.assertEqual(self.train_payloads[-1]["cv"], 4)

        # Blocking preflight (cv_feasible: False) -> pauses chain without submitting Train
        preflight_mode["mode"] = "blocked"
        prev_train_count = len(self.train_payloads)
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_visible()
        self.assertEqual(len(self.train_payloads), prev_train_count)

        # Dismiss clears paused chain
        self.page.locator("#btn-dismiss-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

    def test_step2_predict_submission_error_pauses_preserves_holdout_across_reload_and_retries(self):
        fail_predict = {"active": True}

        def flaky_predict(route):
            if fail_predict["active"]:
                return route.fulfill(status=500, json={"detail": "Temporary GPU OOM"})
            body = route.request.post_data_json
            self.predict_payloads.append(body)
            return route.fulfill(json={"job_id": "pred_job"})

        self.page.route("**/api/predict", flaky_predict)
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Temporary GPU OOM")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        self.assertEqual(len(self.predict_payloads), 0)
        self.page.wait_for_timeout(150)

        # Reload page while paused -> paused banner and holdout payload must persist
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Temporary GPU OOM")

        # Clear error and click Retry Step -> Holdout Predict succeeds with intact targets
        fail_predict["active"] = False
        self.page.locator("#btn-retry-chain").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-holdout-metrics")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.predict_payloads), 1)
        self.assertEqual(self.predict_payloads[0]["smiles"], ["CCO", "CCCO"])
        self.assertEqual(self.predict_payloads[0]["target_col"], "logS")
        self.assertEqual(self.predict_payloads[0]["targets"], ["0.10", "-0.30"])

    def test_reload_with_missing_active_job_pauses_chain_and_dismiss_clears_snapshot(self):
        self.hold_encode_running = True
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#encode-status-badge")).to_have_text("Running")
        self.page.wait_for_timeout(150)

        # Simulate server losing the job (404) before reload
        self.page.route("**/api/jobs/enc_job", lambda route: route.fulfill(status=404, json={"detail": "Job not found"}))
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_visible()

        # Dismiss clears persisted chain snapshot so a subsequent reload stays clean
        self.page.locator("#btn-dismiss-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        self.page.wait_for_timeout(150)
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

    def test_retry_paused_predict_preserves_edited_smiles_and_model(self):
        self.models.append({"name": "alt_model", "task_type": "regression", "score_str": "R2=0.95"})

        def preflight_reject_bad(route):
            body = route.request.post_data_json
            smiles = body["smiles"]
            if any(s == "CCO" for s in smiles):
                return route.fulfill(json={
                    "evaluated_rows": len(smiles),
                    "eligible_count": 0,
                    "ineligible_count": len(smiles),
                    "ineligible_indices": list(range(len(smiles))),
                })
            return route.fulfill(json={
                "evaluated_rows": len(smiles),
                "eligible_count": len(smiles),
                "ineligible_count": 0,
                "ineligible_indices": [],
            })

        self.page.route("**/api/preflight", preflight_reject_bad)
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        self.assertEqual(len(self.predict_payloads), 0)

        # User edits pred-smiles-input and switches pred-model-select before clicking Retry
        self.page.locator("#pred-smiles-input").fill("FixedMol,c1ccccc1")
        self.page.locator("#pred-model-select").select_option("alt_model")
        self.page.locator("#btn-retry-chain").click()

        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.predict_payloads), 1)
        self.assertEqual(self.predict_payloads[0]["smiles"], ["c1ccccc1"])
        self.assertEqual(self.predict_payloads[0]["model_name"], "alt_model")

    def test_retry_paused_cluster_preserves_edited_library_and_k(self):
        fail_cluster = {"active": True}

        def flaky_cluster(route):
            if fail_cluster["active"]:
                return route.fulfill(status=500, json={"detail": "Cluster OOM"})
            body = route.request.post_data_json
            self.cluster_payloads.append(body)
            return route.fulfill(json={"job_id": "cl_job"})

        self.page.route("**/api/cluster", flaky_cluster)
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#cluster-library")).to_have_value("predict_cluster_20261212")

        # User changes cluster-library and cluster-k before clicking Retry
        fail_cluster["active"] = False
        self.page.locator("#cluster-library").select_option("demo_lib")
        self.page.locator("#cluster-k").fill("4")
        self.page.locator("#btn-retry-chain").click()

        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.cluster_payloads), 1)
        self.assertEqual(self.cluster_payloads[0]["library"], "demo_lib")
        self.assertEqual(self.cluster_payloads[0]["k"], 4)

    def test_pause_between_steps_checkpoint_continue_command_palette_and_completion_links(self):
        self.hold_encode_running = True
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        self.page.locator("#chain-pause-toggle").check()
        expect(self.page.locator("#chain-pause-toggle")).to_be_checked()

        # Finish Encode -> should pause in checkpoint state with Cluster populated and NOT auto-submitted
        self.hold_encode_running = False
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(self.page.locator("#btn-continue-chain")).to_be_visible()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_visible()
        expect(self.page.locator("#cluster-library")).to_have_value("predict_cluster_20261212")
        self.assertEqual(len(self.cluster_payloads), 0)

        # Checkpoint state and pause preference survive reload
        self.page.wait_for_timeout(150)
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(self.page.locator("#btn-continue-chain")).to_be_visible()
        expect(self.page.locator("#chain-pause-toggle")).to_be_checked()

        # Command Palette exposes Continue and Dismiss during checkpoint
        self.page.keyboard.press("Control+k")
        self.page.locator("#command-palette-input").fill("Continue")
        expect(self.page.locator("#cmd-wf-continue-chain")).to_be_visible()
        self.page.locator("#cmd-wf-continue-chain").click()

        # Step 2 completes -> completed summary with clickable step links
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        step_links = self.page.locator("#workflow-chain-steps .workflow-chain-step-link")
        expect(step_links).to_have_count(2)
        expect(step_links.nth(0)).to_contain_text("predict_cluster_20261212")
        expect(step_links.nth(1)).to_contain_text("cluster_out.csv")

        # Clicking step 1 link navigates back to Encode panel
        step_links.nth(0).click()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")

        # Completed banner persists across reload until Dismiss via Command Palette
        self.page.wait_for_timeout(150)
        self.page.reload()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.page.keyboard.press("Control+k")
        self.page.locator("#command-palette-input").fill("Dismiss")
        expect(self.page.locator("#cmd-wf-dismiss-chain")).to_be_visible()
        self.page.locator("#cmd-wf-dismiss-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

    def test_registered_recipes_encode_search_train_predict_and_egmof_encode_predict(self):
        # 1. Encode -> Similarity Search via panel button
        self.page.locator("#tab-btn-encode").click()
        self.page.locator("#encode-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-encode-chain-search").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#panel-search")).to_have_class("tab-panel active")
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(self.page.locator("#workflow-chain-steps")).to_contain_text("predict_cluster_20261212")
        expect(self.page.locator("#workflow-chain-steps")).to_contain_text("search_lib_out.csv")
        self.assertEqual(len(self.search_payloads), 1)
        self.assertEqual(self.search_payloads[0]["library"], "predict_cluster_20261212")

        # 2. Train -> Predict via panel button (empty pred-smiles enters checkpoint, then Continue runs Predict)
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        expect(self.page.locator("#train-dataset-status")).to_contain_text("4")
        self.page.locator("#pred-smiles-input").fill("")
        self.page.locator("#btn-train-chain-predict").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(self.page.locator("#btn-continue-chain")).to_be_visible()

        self.page.locator("#pred-smiles-input").fill("QueryA,c1ccccc1")
        self.page.locator("#btn-continue-chain").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(self.predict_payloads[-1]["smiles"], ["c1ccccc1"])

        # 3. EGMOF Linkers -> Encode -> Predict via panel button
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("MOF1,Cu,c1ccccc1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        self.page.locator("#btn-send-zao-encode-predict").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(self.page.locator("#workflow-chain-steps")).to_contain_text("predict_cluster_20261212")
        expect(self.page.locator("#workflow-chain-steps")).to_contain_text("pred_out.csv")
        self.assertEqual(self.predict_payloads[-1]["library"], "predict_cluster_20261212")

        # 4. Command Palette lists all 5 registered recipes and paused Retry action
        self.page.keyboard.press("Control+k")
        for recipe_id in (
            "predict_encode_cluster",
            "scaffold_train_holdout",
            "encode_to_search",
            "train_to_predict",
            "egmof_encode_predict",
        ):
            self.page.locator("#command-palette-input").fill(recipe_id)
            expect(self.page.locator(f"#cmd-recipe-{recipe_id}")).to_be_visible()
        self.page.keyboard.press("Escape")

    def test_hydrate_legacy_workflow_chain_snapshot_backward_compatible(self):
        # Seed a legacy IndexedDB snapshot missing recipeId, pauseBetweenSteps, and stepResults
        self.page.evaluate(
            """() => new Promise((resolve, reject) => {
                const req = indexedDB.open("zao-workbench-snapshots", 1);
                req.onupgradeneeded = () => {
                    if (!req.result.objectStoreNames.contains("snapshots")) {
                        req.result.createObjectStore("snapshots");
                    }
                };
                req.onerror = () => reject(req.error);
                req.onsuccess = () => {
                    const db = req.result;
                    const tx = db.transaction("snapshots", "readwrite");
                    tx.objectStore("snapshots").put({
                        chainId: "chain_legacy_1",
                        steps: [{ target: "encode", autoRun: true }, { target: "cluster", autoRun: true }],
                        currentIndex: 1,
                        waitingForSlot: "cluster",
                        activeJobId: null,
                        pendingSubmission: false,
                        status: "paused",
                        pauseReason: "Legacy pause reason",
                        pauseReasonI18n: null,
                    }, "workflowChain");
                    tx.oncomplete = () => resolve();
                    tx.onerror = () => reject(tx.error);
                };
            })"""
        )
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#workflow-chain-text")).to_contain_text("Legacy pause reason")
        # Command Palette exposes Retry & Dismiss when paused
        self.page.keyboard.press("Control+k")
        self.page.locator("#command-palette-input").fill("Retry")
        expect(self.page.locator("#cmd-wf-retry-chain")).to_be_visible()
        self.page.locator("#command-palette-input").fill("Dismiss")
        expect(self.page.locator("#cmd-wf-dismiss-chain")).to_be_visible()
        self.page.locator("#cmd-wf-dismiss-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

    def test_recipe_buttons_reflect_missing_inputs_and_active_chain_lock(self):
        # 1. All 4 panel recipe buttons start with aria-disabled="true" (focusable, not native disabled) and tooltips
        enc_btn = self.page.locator("#btn-encode-chain-search")
        train_btn = self.page.locator("#btn-train-chain-predict")
        scaf_btn = self.page.locator("#btn-scaffold-train-holdout")
        egmof_btn = self.page.locator("#btn-send-zao-encode-predict")

        expect(enc_btn).to_have_attribute("aria-disabled", "true")
        expect(enc_btn).to_have_attribute("aria-describedby", "encode-chain-search-hint")
        self.assertIsNone(enc_btn.get_attribute("disabled"))
        self.assertIn("SMILES", enc_btn.get_attribute("title") or "")

        expect(train_btn).to_have_attribute("aria-disabled", "true")
        expect(train_btn).to_have_attribute("aria-describedby", "train-chain-predict-hint")
        self.assertIsNone(train_btn.get_attribute("disabled"))
        self.assertIn("training dataset", train_btn.get_attribute("title") or "")

        expect(scaf_btn).to_have_attribute("aria-disabled", "true")
        expect(scaf_btn).to_have_attribute("aria-describedby", "scaffold-train-holdout-hint")
        self.assertIsNone(scaf_btn.get_attribute("disabled"))

        expect(egmof_btn).to_have_attribute("aria-disabled", "true")
        expect(egmof_btn).to_have_attribute("aria-describedby", "egmof-encode-predict-hint")
        self.assertIsNone(egmof_btn.get_attribute("disabled"))

        # 2. Supplying inputs unlocks each recipe button automatically
        self.page.locator("#encode-smiles-input").fill("M1,CCO\nM2,CCC")
        self.assertIsNone(enc_btn.get_attribute("aria-disabled"))
        self.assertIsNone(enc_btn.get_attribute("title"))

        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        expect(self.page.locator("#train-dataset-status")).to_contain_text("4")
        self.assertIsNone(train_btn.get_attribute("aria-disabled"))

        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.assertIsNone(scaf_btn.get_attribute("aria-disabled"))

        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("MOF1,Cu,c1ccccc1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        self.assertIsNone(egmof_btn.get_attribute("aria-disabled"))
        # Clearing linker selection re-locks EGMOF button
        self.page.locator("#btn-egmof-linker-clear").click()
        expect(egmof_btn).to_have_attribute("aria-disabled", "true")
        self.page.locator("#btn-egmof-linker-select-all").click()
        self.assertIsNone(egmof_btn.get_attribute("aria-disabled"))

        # 3. Active chain locks all four recipe buttons with active-chain reason, and cancelling unlocks them
        self.hold_encode_running = True
        self.page.locator("#tab-btn-encode").click()
        enc_btn.click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        for btn in (enc_btn, train_btn, scaf_btn, egmof_btn):
            expect(btn).to_have_attribute("aria-disabled", "true")
            self.assertIn("already active", btn.get_attribute("title") or "")

        self.page.locator("#btn-cancel-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        for btn in (enc_btn, train_btn, scaf_btn, egmof_btn):
            self.assertIsNone(btn.get_attribute("aria-disabled"))

    def test_command_palette_recipe_ranking_readiness_badges_and_missing_input_navigation(self):
        # Load a training dataset so train_to_predict is ready while encode_to_search is missing input
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        expect(self.page.locator("#train-dataset-status")).to_contain_text("4")

        # Switch to Encode (empty SMILES) and open Command Palette
        self.page.locator("#tab-btn-encode").click()
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_be_visible()

        recipe_ids = self.page.locator('#command-palette-list [id^="cmd-recipe-"]').evaluate_all(
            "els => els.map(el => el.id)"
        )
        # Active-panel recipe (encode_to_search) first, then ready recipe (train_to_predict), then not-ready recipes
        self.assertEqual(recipe_ids[0], "cmd-recipe-encode_to_search")
        self.assertEqual(recipe_ids[1], "cmd-recipe-train_to_predict")
        self.assertEqual(set(recipe_ids[2:]), {
            "cmd-recipe-predict_encode_cluster",
            "cmd-recipe-scaffold_train_holdout",
            "cmd-recipe-egmof_encode_predict",
        })

        expect(self.page.locator("#cmd-recipe-encode_to_search")).to_have_attribute("data-readiness", "missing")
        expect(self.page.locator("#cmd-recipe-encode_to_search .command-palette-badge")).to_have_text("Needs Input")
        expect(self.page.locator("#cmd-recipe-encode_to_search .command-palette-item-subhint")).to_contain_text("Enter SMILES in Encode")

        expect(self.page.locator("#cmd-recipe-train_to_predict")).to_have_attribute("data-readiness", "ready")
        expect(self.page.locator("#cmd-recipe-train_to_predict .command-palette-badge")).to_have_text("Ready")

        # Clicking a missing-input recipe switches to its source panel and shows an info toast (not error)
        self.page.locator("#cmd-recipe-scaffold_train_holdout").click()
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")
        expect(self.page.locator("#global-toast")).to_be_visible()
        self.assertIn("info", (self.page.locator("#global-toast").get_attribute("class") or "").split())

        # On Scaffold panel, scaffold_train_holdout is ranked first; verify Chinese localization as well
        self.page.locator("#btn-lang-toggle").click()
        self.page.keyboard.press("Control+k")
        zh_recipe_ids = self.page.locator('#command-palette-list [id^="cmd-recipe-"]').evaluate_all(
            "els => els.map(el => el.id)"
        )
        self.assertEqual(zh_recipe_ids[0], "cmd-recipe-scaffold_train_holdout")
        self.assertEqual(zh_recipe_ids[1], "cmd-recipe-train_to_predict")
        expect(self.page.locator("#cmd-recipe-scaffold_train_holdout .command-palette-badge")).to_have_text("缺输入")
        expect(self.page.locator("#cmd-recipe-train_to_predict .command-palette-badge")).to_have_text("就绪")
        self.page.keyboard.press("Escape")

    def test_live_chain_step_rail_visible_during_running_checkpoint_paused_and_completed(self):
        fail_cluster = {"active": False}

        def flaky_cluster(route):
            if fail_cluster["active"]:
                return route.fulfill(status=500, json={"detail": "Cluster OOM"})
            body = route.request.post_data_json
            self.cluster_payloads.append(body)
            return route.fulfill(json={"job_id": "cl_job"})

        self.page.route("**/api/cluster", flaky_cluster)
        self.hold_encode_running = True
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        self.page.locator("#btn-pred-to-cluster").click()
        self._confirm_recipe_review()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        self.page.locator("#chain-pause-toggle").check()

        # 1. Running state: #workflow-chain-steps is visible with active Running chip and Pending chip
        steps_el = self.page.locator("#workflow-chain-steps")
        expect(steps_el).to_be_visible()
        expect(steps_el.locator(".workflow-chain-step-link")).to_have_count(0)
        expect(steps_el.locator(".workflow-chain-step-chip.is-current.is-running")).to_have_count(1)
        expect(steps_el.locator(".workflow-chain-step-chip.is-current.is-running")).to_have_attribute("aria-current", "step")
        expect(steps_el.locator(".workflow-chain-step-chip.is-current.is-running")).to_contain_text("Running")
        expect(steps_el.locator(".workflow-chain-step-chip.is-pending")).to_have_count(1)
        expect(steps_el.locator(".workflow-chain-step-chip.is-pending")).to_contain_text("Pending")

        # 2. Checkpoint state: step 1 becomes clickable artifact link, step 2 shows Checkpoint chip
        self.hold_encode_running = False
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(steps_el).to_be_visible()
        expect(steps_el.locator(".workflow-chain-step-link")).to_have_count(1)
        expect(steps_el.locator(".workflow-chain-step-link").first).to_contain_text("predict_cluster_20261212")
        expect(steps_el.locator(".workflow-chain-step-chip.is-current.is-checkpoint")).to_contain_text("Checkpoint")

        # Clicking completed step 1 link during checkpoint switches to Encode without cancelling/altering banner
        steps_el.locator(".workflow-chain-step-link").first.click()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(self.page.locator("#btn-continue-chain")).to_be_visible()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_visible()

        # 3. Paused state: step 2 fails -> step 1 link remains clickable, step 2 shows Paused chip
        fail_cluster["active"] = True
        self.page.locator("#btn-continue-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(steps_el).to_be_visible()
        expect(steps_el.locator(".workflow-chain-step-link")).to_have_count(1)
        expect(steps_el.locator(".workflow-chain-step-link").first).to_contain_text("predict_cluster_20261212")
        expect(steps_el.locator(".workflow-chain-step-chip.is-current.is-paused")).to_contain_text("Paused")

        # Clicking completed step 1 link during paused switches to Encode and keeps Retry button intact
        self.page.locator("#tab-btn-cluster").click()
        steps_el.locator(".workflow-chain-step-link").first.click()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()

        # Verify Chinese localization of live step rail
        self.page.locator("#btn-lang-toggle").click()
        expect(steps_el.locator(".workflow-chain-step-chip.is-current.is-paused")).to_contain_text("已暂停")
        self.page.locator("#btn-lang-toggle").click()

        # 4. Retry succeeds -> completed state with 2 clickable step links
        fail_cluster["active"] = False
        self.page.locator("#btn-retry-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        expect(steps_el.locator(".workflow-chain-step-link")).to_have_count(2)

    def test_recipe_review_modal_overrides_checkpoint_and_stale_inputs(self):
        # 1. Encode -> Search: verify hidden params shown, Escape cancels without submitting, inline edits propagate
        self.page.locator("#tab-btn-encode").click()
        self.page.locator("#encode-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#enc-conformers").fill("8")
        self.page.locator("#enc-batch").fill("12")
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-topk").fill("7")
        self.page.locator("#tab-btn-encode").click()

        # Launch via Command Palette -> opens review modal, submits nothing until confirmed
        self.page.keyboard.press("Control+k")
        self.page.locator("#command-palette-input").fill("encode_to_search")
        self.page.locator("#cmd-recipe-encode_to_search").click()
        dlg = self.page.locator("#recipe-review-dialog")
        expect(dlg).to_be_visible()
        expect(self.page.locator("#recipe-review-field-enc-conformers")).to_have_value("8")
        expect(self.page.locator("#recipe-review-field-enc-batch")).to_have_value("12")
        expect(self.page.locator("#recipe-review-field-search-topk")).to_have_value("7")
        self.assertEqual(len(self.encode_payloads), 0)

        # Escape cancels cleanly without submitting
        self.page.keyboard.press("Escape")
        expect(dlg).to_be_hidden()
        self.assertEqual(len(self.encode_payloads), 0)

        # Open via button, edit overrides, enable pre-run pause-between-steps checkpoint, and confirm
        self.page.locator("#btn-encode-chain-search").click()
        expect(dlg).to_be_visible()
        self.page.locator("#recipe-review-field-prefix").fill("custom_search_prefix")
        self.page.locator("#recipe-review-field-enc-conformers").fill("6")
        self.page.locator("#recipe-review-field-queryIndex").fill("1")
        self.page.locator("#recipe-review-field-search-topk").fill("5")
        self.page.locator("#recipe-review-pause-toggle").check()
        self.page.locator("#recipe-review-confirm").click()
        expect(dlg).to_be_hidden()

        # Encode submits with overridden prefix & conformers, then pauses at checkpoint before Search
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(self.page.locator("#chain-pause-toggle")).to_be_checked()
        expect(self.page.locator("#btn-continue-chain")).to_be_visible()
        self.assertEqual(len(self.encode_payloads), 1)
        self.assertEqual(self.encode_payloads[0]["save_prefix"], "custom_search_prefix")
        self.assertEqual(self.encode_payloads[0]["num_conformers"], 6)
        self.assertEqual(len(self.search_payloads), 0)

        # Continue runs Search with overridden top_k=5
        self.page.locator("#btn-continue-chain").click()
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.search_payloads), 1)
        self.assertEqual(self.search_payloads[0]["top_k"], 5)
        self.page.locator("#btn-dismiss-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()

        # 2. Train -> Predict: flags stale #pred-smiles-input and clears it when toggle is checked
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        expect(self.page.locator("#train-dataset-status")).to_contain_text("4")
        self.page.locator("#pred-smiles-input").fill("Stale1,CCO\nStale2,CCC")
        self.page.locator("#btn-train-chain-predict").click()
        expect(dlg).to_be_visible()
        expect(self.page.locator("#recipe-review-warnings")).to_contain_text("2 SMILES")
        # Pause toggle persists from previous run; uncheck it to verify clearing SMILES alone forces checkpoint
        expect(self.page.locator("#recipe-review-pause-toggle")).to_be_checked()
        self.page.locator("#recipe-review-pause-toggle").uncheck()
        self.page.locator("#recipe-review-field-clearPredSmiles").check()
        self.page.locator("#recipe-review-field-tr-model-name").fill("reviewed_model")
        self.page.locator("#recipe-review-confirm").click()

        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-checkpoint")
        expect(self.page.locator("#pred-smiles-input")).to_have_value("")
        self.assertEqual(self.train_payloads[-1]["model_name"], "reviewed_model")
        self.assertEqual(len(self.predict_payloads), 0)
        self.page.locator("#btn-dismiss-chain").click()

    def test_missing_train_model_name_pauses_chain_and_allows_retry(self):
        omit_model_name = {"active": True}

        def flaky_train_job(route):
            if omit_model_name["active"]:
                return route.fulfill(json={
                    "id": "train_job",
                    "status": "done",
                    "logs": ["Done without model"],
                    "result": {
                        "task_type": "regression",
                        "model_name": "",
                        "metrics": {"r2": 0.5, "rmse": 0.3, "mae": 0.2},
                    },
                })
            return route.fallback()

        self.page.route("**/api/jobs/train_job", flaky_train_job)
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        self.page.locator("#btn-scaffold-train-holdout").click()
        self._confirm_recipe_review()

        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()
        self.assertEqual(len(self.predict_payloads), 0)

        # Fix response and retry -> Train returns model_name and advances to Holdout Predict
        omit_model_name["active"] = False
        self.page.locator("#btn-retry-chain").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(len(self.predict_payloads), 1)

    def test_scaffold_train_holdout_review_model_name_and_effective_scoring_chips(self):
        # Configure Train panel with regression + r2 before running a classification scaffold split
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#tr-task-type").select_option("regression")
        self.page.locator("#tr-scoring").select_option("r2")

        self.csv_fixture = {
            "columns": ["name", "smiles", "active"],
            "smiles_col": "smiles",
            "target_candidates": ["active"],
            "row_count": 4,
            "rows": [
                {"name": "M1", "smiles": "c1ccccc1", "active": "1"},
                {"name": "M2", "smiles": "c1ccncc1", "active": "0"},
                {"name": "M3", "smiles": "CCO", "active": "1"},
                {"name": "M4", "smiles": "CCCO", "active": "0"},
            ],
        }
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "bbb.csv", "mimeType": "text/csv", "buffer": b"name,smiles,active\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        # 1. Confirm without editing tr-model-name -> chips reflect classification + auto, contextual name applies
        self.page.locator("#btn-scaffold-train-holdout").click()
        dlg = self.page.locator("#recipe-review-dialog")
        expect(dlg).to_be_visible()
        train_chips = self.page.locator('[data-review-step-target="train"] .recipe-review-params')
        expect(train_chips).to_contain_text("Task classification")
        expect(train_chips).to_contain_text("Scoring auto")
        expect(train_chips).not_to_contain_text("r2")
        self.page.locator("#recipe-review-confirm").click()
        expect(dlg).to_be_hidden()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(self.train_payloads[-1]["task_type"], "classification")
        self.assertIsNone(self.train_payloads[-1]["scoring"])
        self.assertEqual(self.train_payloads[-1]["model_name"], "Scaffold_Split_active")
        self.page.locator("#btn-dismiss-chain").click()

        # 2. Edit tr-model-name in review to a colliding name -> exact name submitted and collision hint synced
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#btn-scaffold-train-holdout").click()
        expect(dlg).to_be_visible()
        self.page.locator("#recipe-review-field-tr-model-name").fill("demo_esol")
        self.page.locator("#recipe-review-confirm").click()
        expect(dlg).to_be_hidden()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")
        self.assertEqual(self.train_payloads[-1]["model_name"], "demo_esol")
        expect(self.page.locator("#tr-model-name")).to_have_value("demo_esol")
        expect(self.page.locator("#tr-model-name-hint")).to_be_visible()
        expect(self.page.locator("#tr-model-name-hint-text")).to_contain_text("demo_esol")

    def test_train_to_predict_preserves_csv_state_task_type_scoring_and_review_edits(self):
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        expect(self.page.locator("#train-dataset-status")).to_contain_text("4")
        expect(self.page.locator("#train-csv-mapper")).to_be_visible()

        # Manually override task type and scoring on Train panel
        self.page.locator("#tr-task-type").select_option("classification")
        self.page.locator("#tr-scoring").select_option("f1_macro")
        self.page.locator("#pred-smiles-input").fill("Q1,CCO")

        # Launch train_to_predict, edit model name & CV in review dialog, confirm
        self.page.locator("#btn-train-chain-predict").click()
        dlg = self.page.locator("#recipe-review-dialog")
        expect(dlg).to_be_visible()
        train_chips = self.page.locator('[data-review-step-target="train"] .recipe-review-params')
        expect(train_chips).to_contain_text("Task classification")
        expect(train_chips).to_contain_text("Scoring f1_macro")
        self.page.locator("#recipe-review-field-tr-model-name").fill("custom_csv_clf")
        self.page.locator("#recipe-review-field-tr-cv").fill("3")
        self.page.locator("#recipe-review-confirm").click()
        expect(dlg).to_be_hidden()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")

        # Submitted train payload reflects manual task type, scoring, and review edits
        self.assertEqual(self.train_payloads[-1]["model_name"], "custom_csv_clf")
        self.assertEqual(self.train_payloads[-1]["cv"], 3)
        self.assertEqual(self.train_payloads[-1]["task_type"], "classification")
        self.assertEqual(self.train_payloads[-1]["scoring"], "f1_macro")

        # Loaded CSV mapper, task type, and scoring remain intact after train_to_predict
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#train-csv-mapper")).to_be_visible()
        expect(self.page.locator("#tr-task-type")).to_have_value("classification")
        expect(self.page.locator("#tr-scoring")).to_have_value("f1_macro")
        expect(self.page.locator("#tr-model-name")).to_have_value("custom_csv_clf")
        expect(self.page.locator("#tr-cv")).to_have_value("3")

    def test_review_numeric_clamping_dirty_protection_and_search_min_score_sync(self):
        # 1. encode_to_search: clamp out-of-range numbers, sync #search-min-score-val & aria-valuetext, protect from recs
        self.page.locator("#tab-btn-encode").click()
        self.page.locator("#encode-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-encode-chain-search").click()
        dlg = self.page.locator("#recipe-review-dialog")
        expect(dlg).to_be_visible()
        self.page.locator("#recipe-review-field-enc-batch").fill("999")
        self.page.locator("#recipe-review-field-search-topk").fill("500")
        self.page.locator("#recipe-review-field-search-min-score").fill("1.5")
        self.page.locator("#recipe-review-confirm").click()
        expect(dlg).to_be_hidden()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")

        self.assertEqual(self.encode_payloads[-1]["batch_size"], 256)
        self.assertEqual(self.search_payloads[-1]["top_k"], 200)
        self.assertAlmostEqual(self.search_payloads[-1]["min_score"], 1.0)
        expect(self.page.locator("#enc-batch")).to_have_value("256")
        expect(self.page.locator("#search-topk")).to_have_value("200")
        expect(self.page.locator("#search-min-score")).to_have_value("1")
        expect(self.page.locator("#search-min-score-val")).to_have_text("≥ 1.00")
        expect(self.page.locator("#search-min-score")).to_have_attribute("aria-valuetext", "≥ 1.00")
        self.page.locator("#btn-dismiss-chain").click()

        # 2. predict_encode_cluster: clamp cluster-k / cluster-pick and protect them from panel recommendations
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.page.locator("#btn-pred-to-cluster").click()
        expect(dlg).to_be_visible()
        self.page.locator("#recipe-review-field-cluster-k").fill("0")
        self.page.locator("#recipe-review-field-cluster-pick").fill("999")
        self.page.locator("#recipe-review-confirm").click()
        expect(dlg).to_be_hidden()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-completed")

        self.assertEqual(self.cluster_payloads[-1]["k"], 2)
        self.assertEqual(self.cluster_payloads[-1]["pick_count"], 500)
        expect(self.page.locator("#cluster-k")).to_have_value("2")
        expect(self.page.locator("#cluster-pick")).to_have_value("500")

        # Applying Cluster recommendations must skip dirty cluster-k & cluster-pick while updating clean cluster-max
        if self.page.locator("#btn-apply-cluster-rec").is_visible():
            self.page.locator("#btn-apply-cluster-rec").click()
            expect(self.page.locator("#cluster-k")).to_have_value("2")
            expect(self.page.locator("#cluster-pick")).to_have_value("500")

    def test_recipe_review_dialog_focus_warnings_and_keyboard_scroll(self):
        dlg = self.page.locator("#recipe-review-dialog")
        close_btn = self.page.locator("#recipe-review-close")
        warnings = self.page.locator("#recipe-review-warnings")
        steps = self.page.locator("#recipe-review-steps")

        # 1. Without warnings: opening focuses #recipe-review-close and aria-describedby omits warnings
        self.page.locator("#tab-btn-encode").click()
        self.page.locator("#encode-smiles-input").fill("M1,CCO\nM2,CCC\nM3,CCCC")
        self.page.locator("#btn-encode-chain-search").click()
        expect(dlg).to_be_visible()
        expect(close_btn).to_be_focused()
        expect(dlg).to_have_attribute("aria-describedby", "recipe-review-summary")
        expect(warnings).to_be_hidden()
        expect(steps).to_have_attribute("tabindex", "0")
        expect(steps).to_have_attribute("role", "region")
        expect(steps).to_have_attribute("aria-label", "Workflow recipe steps")

        self.page.keyboard.press("Escape")
        expect(dlg).to_be_hidden()

        # 2. With warnings: opening focuses #recipe-review-close and includes #recipe-review-warnings in aria-describedby
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files({
            "name": "esol.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\n",
        })
        expect(self.page.locator("#train-dataset-status")).to_contain_text("4")
        self.page.locator("#pred-smiles-input").fill("Stale1,CCO\nStale2,CCC")
        self.page.locator("#btn-train-chain-predict").click()
        expect(dlg).to_be_visible()
        expect(close_btn).to_be_focused()
        expect(warnings).to_be_visible()
        expect(warnings).to_have_attribute("role", "status")
        expect(warnings).to_have_attribute("aria-live", "polite")
        expect(dlg).to_have_attribute("aria-describedby", "recipe-review-summary recipe-review-warnings")

        # 3. Keyboard scroll on #recipe-review-steps when overflowing
        self.page.evaluate("""() => {
            const el = document.getElementById("recipe-review-steps");
            el.style.maxHeight = "120px";
            el.scrollTop = 0;
        }""")
        overflows = steps.evaluate("el => el.scrollHeight > el.clientHeight")
        self.assertTrue(overflows, "#recipe-review-steps should overflow for keyboard scroll test")

        # Tab from #recipe-review-close directly onto #recipe-review-steps
        self.page.keyboard.press("Tab")
        expect(steps).to_be_focused()
        outline_style = steps.evaluate("el => getComputedStyle(el).outlineStyle")
        self.assertNotEqual(outline_style, "none")

        before_top = steps.evaluate("el => el.scrollTop")
        self.page.keyboard.press("ArrowDown")
        self.page.wait_for_function(
            "prev => document.getElementById('recipe-review-steps').scrollTop > prev",
            arg=before_top,
            timeout=2000,
        )
        after_arrow = steps.evaluate("el => el.scrollTop")
        self.assertGreater(after_arrow, before_top, "ArrowDown should scroll #recipe-review-steps")

        self.page.keyboard.press("PageDown")
        self.page.wait_for_function(
            "prev => document.getElementById('recipe-review-steps').scrollTop > prev",
            arg=after_arrow,
            timeout=2000,
        )
        after_pagedown = steps.evaluate("el => el.scrollTop")
        self.assertGreater(after_pagedown, after_arrow, "PageDown should scroll #recipe-review-steps further")

        # Closing via Escape restores clean state
        self.page.keyboard.press("Escape")
        expect(dlg).to_be_hidden()

        # Re-opening a recipe without warnings resets aria-describedby back to summary only
        self.page.locator("#tab-btn-encode").click()
        self.page.locator("#btn-encode-chain-search").click()
        expect(dlg).to_be_visible()
        expect(close_btn).to_be_focused()
        expect(warnings).to_be_hidden()
        expect(dlg).to_have_attribute("aria-describedby", "recipe-review-summary")
        self.page.keyboard.press("Escape")
        expect(dlg).to_be_hidden()


if __name__ == "__main__":
    unittest.main()
