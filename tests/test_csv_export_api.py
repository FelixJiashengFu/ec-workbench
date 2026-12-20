"""Integration tests verifying CSV formula-injection neutralization across all export endpoints.

Uses the same lightweight ``torch``/``zao`` stub strategy as ``tests/test_library_api.py``
so FastAPI routes, RDKit, numpy, joblib, and scikit-learn run without GPU weights.
Skipped automatically when optional heavy dependencies are absent (e.g. zero-dep CI).
"""

from __future__ import annotations

import csv
import importlib.util
import io
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NEEDED = ("fastapi", "httpx", "rdkit", "numpy", "joblib", "sklearn")
HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in NEEDED)

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class _NegativeEmbeddingTransformer:
    """Deterministic stub transformer producing both negative and positive floats."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def transform(self, smiles):
        import numpy as np
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=16)
        out = np.full((len(smiles), 16), np.nan, dtype=np.float32)
        for i, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                fp = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)
                out[i] = fp - 0.5
        return out


class _NegativeRegressionModel:
    def predict(self, smiles):
        return [-1.25 - 0.5 * i for i in range(len(smiles))]


class _FormulaLabelClassifier:
    def predict(self, smiles):
        return ["=CLASS_A" if i == 0 else "CLASS_B" for i in range(len(smiles))]


@unittest.skipUnless(HAS_DEPS, "needs fastapi, httpx, rdkit, numpy, joblib, sklearn")
class CsvExportApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_library_api import install_stubs

        install_stubs(cls)
        from fastapi.testclient import TestClient

        from app import model_io, server

        cls.server = server
        cls.tmp = Path(tempfile.mkdtemp(prefix="zao-csv-api-"))
        cls._env_patch = mock.patch.dict(
            os.environ,
            {model_io.SIGNING_KEY_ENV: str(cls.tmp / "test_model_signing.key")},
        )
        cls._env_patch.start()
        cls._orig = (server.OUTPUTS_DIR, server.MODELS_DIR, server.JOBS_DIR)
        server.OUTPUTS_DIR = cls.tmp / "outputs"
        server.MODELS_DIR = cls.tmp / "models"
        server.JOBS_DIR = cls.tmp / "jobs"
        server.OUTPUTS_DIR.mkdir()
        server.MODELS_DIR.mkdir()
        server.JOBS_DIR.mkdir()
        server._library_cache.clear()
        cls.client = TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

    @classmethod
    def tearDownClass(cls):
        cls.server.OUTPUTS_DIR, cls.server.MODELS_DIR, cls.server.JOBS_DIR = cls._orig
        cls.server._library_cache.clear()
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

    def _download_csv_rows(self, filename: str) -> list[list[str]]:
        resp = self.client.get(f"/api/download/outputs/{filename}")
        self.assertEqual(resp.status_code, 200)
        return list(csv.reader(io.StringIO(resp.text)))

    def test_scaffold_csv_neutralizes_formula_and_keeps_json_clean(self):
        fake_groups = lambda smiles, scaffold="generic": [  # noqa: E731
            "c1ccccc1" if "c1ccccc1" in s else "" for s in smiles
        ]
        with mock.patch.object(self.server, "scaffold_groups", side_effect=fake_groups):
            resp = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": ["c1ccccc1", "CCO"],
                    "names": ["=1+1", "Ethanol"],
                    "scaffold_type": "murcko",
                    "split_mode": "train_test",
                    "test_size": 0.5,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        # In-memory JSON response must NOT be mutated.
        benzene_json = next(r for r in data["rows"] if r["smiles"] == "c1ccccc1")
        self.assertEqual(benzene_json["name"], "=1+1")

        rows = self._download_csv_rows(data["output_csv_name"])
        benzene_row = next(r for r in rows[1:] if r[1] == "c1ccccc1")
        self.assertFalse(benzene_row[0].startswith(FORMULA_PREFIXES))
        self.assertEqual(benzene_row[0], "'=1+1")

    def test_encode_search_cluster_roundtrip_without_double_prefix(self):
        names = ["=1+1", "+SUM(A1:A2)", "-cmd|' /C calc'!A0", "@SUM(1,2)", "\tTabMol", "\rCrMol", "Ethanol"]
        smiles = [
            "c1ccccc1",
            "Cc1ccccc1",
            "CCc1ccccc1",
            "CC(=O)Oc1ccccc1C(=O)O",
            "O=C(O)c1ccccc1O",
            "COC(=O)c1ccccc1O",
            "CCO",
        ]
        with mock.patch.object(
            self.server,
            "get_windows_transformer",
            return_value=_NegativeEmbeddingTransformer(),
        ):
            enc_job = self.wait(
                self.client.post(
                    "/api/encode",
                    json={"smiles": smiles, "names": names, "save_prefix": "injlib"},
                ).json()["job_id"]
            )
        self.assertEqual(enc_job["status"], "done", enc_job.get("error"))
        enc_res = enc_job["result"]
        # In-memory JSON response stays unmutated.
        self.assertEqual(enc_res["rows"][0]["name"], "=1+1")

        enc_rows = self._download_csv_rows(enc_res["output_csv_name"])
        for idx, raw_name in enumerate(names[:-1], start=1):
            self.assertFalse(enc_rows[idx][0].startswith(FORMULA_PREFIXES))
            self.assertEqual(enc_rows[idx][0], f"'{raw_name}")
        self.assertEqual(enc_rows[len(names)][0], "Ethanol")
        # Embedding columns contain negative floats that must remain valid unprefixed numbers.
        neg_vals = [v for v in enc_rows[1][2:] if v.startswith("-")]
        self.assertTrue(neg_vals, "expected negative embedding values")
        for v in neg_vals:
            self.assertLess(float(v), 0.0)

        stem = Path(enc_res["output_npy_name"]).stem

        # /api/search against the encoded library: clean JSON, single-prefixed CSV.
        search_job = self.wait(
            self.client.post(
                "/api/search",
                json={"library": stem, "query_index": 6, "top_k": 10, "render_svg": False},
            ).json()["job_id"]
        )
        self.assertEqual(search_job["status"], "done", search_job.get("error"))
        search_res = search_job["result"]
        hit_names_json = {h["name"] for h in search_res["hits"]}
        self.assertIn("=1+1", hit_names_json)

        search_rows = self._download_csv_rows(search_res["output_csv_name"])
        by_smi = {r[2]: r for r in search_rows[1:]}
        self.assertEqual(by_smi["c1ccccc1"][1], "'=1+1")
        self.assertEqual(by_smi["Cc1ccccc1"][1], "'+SUM(A1:A2)")
        # Cosine similarity column remains a valid float (including negative values if present).
        for r in search_rows[1:]:
            float(r[3])

        # /api/cluster against the encoded library: clean JSON, single-prefixed CSV.
        cluster_job = self.wait(
            self.client.post(
                "/api/cluster",
                json={"library": stem, "k": 2, "pick_count": 2, "seed": 0, "render_svg": False},
            ).json()["job_id"]
        )
        self.assertEqual(cluster_job["status"], "done", cluster_job.get("error"))
        cluster_rows = self._download_csv_rows(cluster_job["result"]["output_csv_name"])
        cluster_by_smi = {r[1]: r for r in cluster_rows[1:]}
        self.assertEqual(cluster_by_smi["c1ccccc1"][0], "'=1+1")
        self.assertEqual(cluster_by_smi["CCO"][0], "Ethanol")

    def test_predict_csv_neutralizes_text_and_preserves_negative_floats(self):
        from app.model_io import save_signed_model

        reg_path = self.server.MODELS_DIR / "neg_reg.joblib"
        save_signed_model(_NegativeRegressionModel(), reg_path)
        job = self.wait(
            self.client.post(
                "/api/predict",
                json={"model_name": "neg_reg", "smiles": ["c1ccccc1", "CCO"], "names": ["=1+1", "Ethanol"]},
            ).json()["job_id"]
        )
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(job["result"]["rows"][0]["name"], "=1+1")
        rows = self._download_csv_rows(job["result"]["output_csv_name"])
        self.assertEqual(rows[1][0], "'=1+1")
        self.assertEqual(rows[1][2], "-1.25")
        self.assertEqual(rows[2][0], "Ethanol")
        self.assertEqual(rows[2][2], "-1.75")

        clf_path = self.server.MODELS_DIR / "formula_clf.joblib"
        save_signed_model(_FormulaLabelClassifier(), clf_path)
        clf_job = self.wait(
            self.client.post(
                "/api/predict",
                json={"model_name": "formula_clf", "smiles": ["c1ccccc1", "CCO"], "names": ["MolA", "MolB"]},
            ).json()["job_id"]
        )
        self.assertEqual(clf_job["status"], "done", clf_job.get("error"))
        clf_rows = self._download_csv_rows(clf_job["result"]["output_csv_name"])
        self.assertEqual(clf_rows[1][2], "'=CLASS_A")
        self.assertEqual(clf_rows[2][2], "CLASS_B")

    def test_egmof_extract_linkers_csv_neutralizes_mof_filename_and_preserves_numbers(self):
        resp = self.client.post(
            "/api/egmof/extract-linkers",
            json={
                "mofs": [{"filename": "=pcu+N101+E1", "wmse": 0.1421, "pred_value": -24.85}],
                "capping_mode": "auto",
                "deduplicate": True,
                "save_csv": True,
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertTrue(data["output_linkers_csv_name"])
        rows = self._download_csv_rows(data["output_linkers_csv_name"])
        header = rows[0]
        src_idx = header.index("source_mofs")
        pred_idx = header.index("best_pred_value")
        wmse_idx = header.index("best_wmse")
        self.assertFalse(rows[1][src_idx].startswith(FORMULA_PREFIXES))
        self.assertEqual(rows[1][src_idx], "'=pcu+N101+E1")
        self.assertEqual(rows[1][pred_idx], "-24.850000")
        self.assertEqual(rows[1][wmse_idx], "0.142100")

    def test_egmof_extract_csv_keeps_all_source_mofs_while_json_trims_and_caps_svgs(self):
        from app.egmof_bridge import load_bb_catalog

        organic_bbs = load_bb_catalog()["organic_bbs"]
        seen_smiles = {organic_bbs["E1"]["smiles_lr"]}
        extra_ids: list[str] = []
        for bb_id in sorted(
            (k for k in organic_bbs if k.startswith("E") and k[1:].isdigit() and k != "E1"),
            key=lambda s: int(s[1:]),
        ):
            smi_lr = organic_bbs[bb_id]["smiles_lr"]
            if smi_lr in seen_smiles:
                continue
            seen_smiles.add(smi_lr)
            extra_ids.append(bb_id)
            if len(extra_ids) == 41:
                break
        self.assertEqual(len(extra_ids), 41)

        mofs = [
            {"filename": "pcu+N101+E1", "wmse": 0.10, "pred_value": 25.0},
            {"filename": "pcu+N102+E1", "wmse": 0.20, "pred_value": 24.0},
            {"filename": "pcu+N103+E1", "wmse": 0.30, "pred_value": 23.0},
        ] + [
            {"filename": f"pcu+N101+{bb_id}", "wmse": 0.15, "pred_value": 20.0}
            for bb_id in extra_ids
        ]
        resp = self.client.post(
            "/api/egmof/extract-linkers",
            json={"mofs": mofs, "capping_mode": "auto", "deduplicate": True, "save_csv": True},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertGreater(len(data["linkers"]), 36)
        self.assertEqual(data["summary"]["svg_preview_limit"], 36)
        self.assertEqual(data["summary"]["svg_preview_count"], 36)
        with_svg = [l for l in data["linkers"] if (l.get("inspection") or {}).get("svg")]
        without_svg = [l for l in data["linkers"] if not (l.get("inspection") or {}).get("svg")]
        self.assertEqual(len(with_svg), 36)
        self.assertEqual(len(without_svg), len(data["linkers"]) - 36)
        self.assertTrue(all((l.get("inspection") or {}).get("formula") for l in without_svg))
        e1 = next(l for l in data["linkers"] if l["linker_id"] == "E1")
        self.assertEqual(e1["mof_count"], 3)
        self.assertEqual(len(e1["source_mofs"]), 1)
        self.assertEqual(e1["source_mofs"][0]["filename"], "pcu+N101+E1")

        rows = self._download_csv_rows(data["output_linkers_csv_name"])
        header = rows[0]
        id_idx = header.index("linker_id")
        src_idx = header.index("source_mofs")
        e1_row = next(r for r in rows[1:] if r[id_idx] == "E1")
        self.assertEqual(e1_row[src_idx], "pcu+N101+E1; pcu+N102+E1; pcu+N103+E1")

    def test_wsl_worker_encode_and_predict_csv_sanitization(self):
        from app import wsl_worker
        from app.model_io import save_signed_model

        out_npy = self.tmp / "wsl_enc.npy"
        out_csv = self.tmp / "wsl_enc.csv"
        log_file = self.tmp / "wsl.log"
        with mock.patch.object(wsl_worker, "ZAOTransformer", _NegativeEmbeddingTransformer):
            res = wsl_worker.run_encode(
                {
                    "smiles": ["c1ccccc1", "CCO"],
                    "names": ["=1+1", "Ethanol"],
                    "output_npy": str(out_npy),
                    "output_csv": str(out_csv),
                },
                log_file,
            )
        self.assertEqual(res["rows"][0]["name"], "=1+1")
        with out_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[1][0], "'=1+1")
        self.assertEqual(rows[2][0], "Ethanol")
        self.assertTrue(any(v.startswith("-") and float(v) < 0 for v in rows[1][2:]))

        model_path = self.tmp / "wsl_reg.joblib"
        save_signed_model(_NegativeRegressionModel(), model_path)
        pred_csv = self.tmp / "wsl_pred.csv"
        pred_res = wsl_worker.run_predict(
            {
                "smiles": ["c1ccccc1", "CCO"],
                "names": ["+1+1", "Ethanol"],
                "model_path": str(model_path),
                "output_csv": str(pred_csv),
            },
            log_file,
        )
        self.assertEqual(pred_res["rows"][0]["name"], "+1+1")
        with pred_csv.open("r", encoding="utf-8", newline="") as f:
            pred_rows = list(csv.reader(f))
        self.assertEqual(pred_rows[1][0], "'+1+1")
        self.assertEqual(pred_rows[1][2], "-1.25")
        self.assertEqual(pred_rows[2][0], "Ethanol")
        self.assertEqual(pred_rows[2][2], "-1.75")

    def test_encode_local_and_wsl_worker_produce_identical_csv_with_nan_rows(self):
        from app import wsl_worker

        names = ["=1+1", "comma,mol", "InvalidMol", "Ethanol"]
        smiles = ["c1ccccc1", "Cc1ccccc1", "NOT_A_VALID_SMILES", "CCO"]

        with mock.patch.object(
            self.server,
            "get_windows_transformer",
            return_value=_NegativeEmbeddingTransformer(),
        ):
            enc_job = self.wait(
                self.client.post(
                    "/api/encode",
                    json={"smiles": smiles, "names": names, "save_prefix": "parity"},
                ).json()["job_id"]
            )
        self.assertEqual(enc_job["status"], "done", enc_job.get("error"))
        local_csv = self.server.OUTPUTS_DIR / enc_job["result"]["output_csv_name"]

        wsl_npy = self.tmp / "wsl_parity.npy"
        wsl_csv = self.tmp / "wsl_parity.csv"
        log_file = self.tmp / "wsl_parity.log"
        with mock.patch.object(wsl_worker, "ZAOTransformer", _NegativeEmbeddingTransformer):
            wsl_res = wsl_worker.run_encode(
                {
                    "smiles": smiles,
                    "names": names,
                    "output_npy": str(wsl_npy),
                    "output_csv": str(wsl_csv),
                },
                log_file,
            )
        self.assertEqual(wsl_res["failed_indices"], [2])
        self.assertEqual(local_csv.read_bytes(), wsl_csv.read_bytes())

        rows = list(csv.reader(io.StringIO(local_csv.read_text(encoding="utf-8"))))
        self.assertEqual(rows[0], ["name", "smiles"] + [f"zao{i}" for i in range(16)])
        self.assertEqual(rows[1][0], "'=1+1")
        self.assertEqual(rows[2][0], "comma,mol")
        # Invalid SMILES row has all-empty embedding columns.
        self.assertEqual(rows[3], ["InvalidMol", "NOT_A_VALID_SMILES"] + [""] * 16)
        self.assertEqual(rows[4][0], "Ethanol")


if __name__ == "__main__":
    unittest.main()
