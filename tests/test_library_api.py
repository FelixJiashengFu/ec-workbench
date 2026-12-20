"""End-to-end tests for the search / cluster / queue / history endpoints.

``app.server`` imports torch and the ``zao`` package at module scope. These
tests replace both with tiny stand-ins (the fake encoder turns a 2,048-bit
Morgan fingerprint into the embedding), so the real FastAPI routes, RDKit
rendering and numpy maths run without GPU weights. Skipped automatically when
fastapi / httpx / rdkit / numpy are not installed.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NEEDED = ("fastapi", "httpx", "rdkit", "numpy", "joblib", "sklearn")
HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in NEEDED)


def install_stubs(case: type[unittest.TestCase]) -> None:
    """Scope fake ML dependencies and any server imports that bind them to this test class."""
    import app
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})  # scipy's array-API shim probes this
    torch.__version__ = "0.0-test"
    torch.version = types.SimpleNamespace(cuda=None)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        empty_cache=lambda: None,
    )
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    class ZAOTransformer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def transform(self, smiles):
            out = np.full((len(smiles), 2048), np.nan, dtype=np.float32)
            for i, smi in enumerate(smiles):
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    out[i] = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)
            return out

    zao = types.ModuleType("zao")
    zao._IS_TEST_STUB = True
    zao.__version__ = "0.0-test"
    zao.ZAOTransformer = ZAOTransformer
    zao.ZAORegressor = zao.ZAOClassifier = object
    zao.scaffold_groups = lambda smiles, scaffold="generic": list(range(len(smiles)))
    predictors = types.ModuleType("zao.predictors")
    estimator = types.ModuleType("zao.predictors.estimator")
    estimator.default_features = lambda *a, **k: []
    preprocess = types.ModuleType("zao.preprocess")
    standardize = types.ModuleType("zao.preprocess.standardize")
    standardize.standardize_smiles = lambda smi: (
        Chem.MolToSmiles(Chem.MolFromSmiles(smi)) if Chem.MolFromSmiles(smi) is not None else None
    )
    stubs = {
        "torch": torch,
        "zao": zao,
        "zao.predictors": predictors,
        "zao.predictors.estimator": estimator,
        "zao.preprocess": preprocess,
        "zao.preprocess.standardize": standardize,
    }
    # These two modules bind the stubs at import time. Python also stores
    # imported submodules on their parent, which `from app import server` reads.
    missing = object()
    app_attrs = {name: vars(app).get(name, missing) for name in ("server", "wsl_worker")}
    targets = [*stubs, *(f"app.{name}" for name in app_attrs)]
    modules = {name: sys.modules.get(name, missing) for name in targets}

    def restore():
        for namespace, saved in ((sys.modules, modules), (vars(app), app_attrs)):
            for name, previous in saved.items():
                if previous is missing:
                    namespace.pop(name, None)
                else:
                    namespace[name] = previous

    case.addClassCleanup(restore)
    sys.modules.update(stubs)


LIBRARY = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Salicylic acid", "O=C(O)c1ccccc1O"),
    ("Methyl salicylate", "COC(=O)c1ccccc1O"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("Naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
    ("Ketoprofen", "CC(C(=O)O)c1cccc(C(=O)c2ccccc2)c1"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("Theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O"),
    ("Theobromine", "Cn1cnc2c1c(=O)[nH]c(=O)n2C"),
    ("Diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"),
    ("Lorazepam", "O=C1NC(O)N=C(c2ccccc2Cl)c2cc(Cl)ccc21"),
    ("Nordazepam", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"),
]


@unittest.skipUnless(HAS_DEPS, "needs fastapi, httpx, rdkit, numpy, joblib, sklearn")
class LibraryApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        install_stubs(cls)
        from fastapi.testclient import TestClient

        from app import server

        cls.server = server
        # Another test can import the server before install_stubs() runs.
        fake_encoder = sys.modules["zao"].ZAOTransformer()
        cls.enterClassContext(mock.patch.object(server, "get_windows_transformer", return_value=fake_encoder))
        cls.enterClassContext(mock.patch.object(server, "scaffold_groups", sys.modules["zao"].scaffold_groups))
        cls.tmp = Path(tempfile.mkdtemp(prefix="zao-api-"))
        # Point outputs/ and jobs/ at a scratch folder so tests never touch real runs.
        cls._orig = (server.OUTPUTS_DIR, server.JOBS_DIR)
        server.OUTPUTS_DIR = cls.tmp / "outputs"
        server.JOBS_DIR = cls.tmp / "jobs"
        server.OUTPUTS_DIR.mkdir()
        server.JOBS_DIR.mkdir()
        server._library_cache.clear()
        cls.client = TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

        # Build a library the same way /api/encode does.
        job = cls.wait(cls.client.post("/api/encode", json={
            "smiles": [s for _, s in LIBRARY] + ["not_a_smiles"],
            "names": [n for n, _ in LIBRARY] + ["Broken"],
            "save_prefix": "testlib",
        }).json()["job_id"])
        assert job["status"] == "done", job
        cls.stem = Path(job["result"]["output_npy_name"]).stem

    @classmethod
    def tearDownClass(cls):
        cls.server.OUTPUTS_DIR, cls.server.JOBS_DIR = cls._orig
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

    def test_library_is_discovered(self):
        data = self.client.get("/api/libraries").json()
        lib = next(it for it in data["libraries"] if it["stem"] == self.stem)
        self.assertTrue(lib["usable"])
        self.assertEqual(lib["n_molecules"], len(LIBRARY) + 1)
        self.assertEqual(lib["dim"], 2048)

    def test_library_molecules_defaults_omit_smiles_and_include_paging_meta(self):
        res = self.client.get(f"/api/libraries/{self.stem}/molecules")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        expected_total = len(LIBRARY) + 1
        self.assertEqual(data["library"], self.stem)
        self.assertEqual(data["total"], expected_total)
        self.assertEqual(data["filtered_total"], expected_total)
        self.assertEqual(data["offset"], 0)
        self.assertEqual(data["limit"], 200)
        self.assertFalse(data["has_more"])
        self.assertEqual(len(data["molecules"]), expected_total)
        for item in data["molecules"]:
            self.assertNotIn("smiles", item)
            self.assertIn("index", item)
            self.assertIn("name", item)
            self.assertIn("ok", item)
        self.assertTrue(data["molecules"][0]["ok"])
        self.assertFalse(data["molecules"][-1]["ok"])

    def test_library_molecules_include_smiles_opt_in(self):
        res = self.client.get(f"/api/libraries/{self.stem}/molecules?include_smiles=true")
        self.assertEqual(res.status_code, 200)
        mols = res.json()["molecules"]
        self.assertEqual(len(mols), len(LIBRARY) + 1)
        self.assertEqual(mols[0]["smiles"], LIBRARY[0][1])
        for item in mols:
            self.assertIn("smiles", item)

    def test_library_molecules_filter_and_pagination(self):
        # Case-insensitive name match
        res = self.client.get(f"/api/libraries/{self.stem}/molecules?q=aspirin&offset=0&limit=50")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], len(LIBRARY) + 1)
        self.assertEqual(data["filtered_total"], 1)
        self.assertFalse(data["has_more"])
        self.assertEqual([m["name"] for m in data["molecules"]], ["Aspirin"])
        self.assertEqual(data["molecules"][0]["index"], 0)
        self.assertNotIn("smiles", data["molecules"][0])

        # 1-based row label (#index) match
        res_idx = self.client.get(f"/api/libraries/{self.stem}/molecules?q=%237")
        self.assertEqual(res_idx.status_code, 200)
        idx_mols = res_idx.json()["molecules"]
        self.assertEqual([m["name"] for m in idx_mols], ["Caffeine"])
        self.assertEqual(idx_mols[0]["index"], 6)

        # Substring match with pagination
        res_p1 = self.client.get(f"/api/libraries/{self.stem}/molecules?q=PROFEN&offset=0&limit=1")
        p1 = res_p1.json()
        self.assertEqual(p1["filtered_total"], 2)
        self.assertTrue(p1["has_more"])
        self.assertEqual(len(p1["molecules"]), 1)

        res_p2 = self.client.get(f"/api/libraries/{self.stem}/molecules?q=PROFEN&offset=1&limit=1")
        p2 = res_p2.json()
        self.assertEqual(p2["filtered_total"], 2)
        self.assertFalse(p2["has_more"])
        self.assertEqual(len(p2["molecules"]), 1)
        self.assertNotEqual(p1["molecules"][0]["index"], p2["molecules"][0]["index"])

        # Cap limit at 1000
        res_cap = self.client.get(f"/api/libraries/{self.stem}/molecules?limit=5000")
        self.assertEqual(res_cap.status_code, 200)
        self.assertEqual(res_cap.json()["limit"], 1000)

    def test_library_molecules_default_page_caps_at_200(self):
        import csv
        import numpy as np

        stem = "paged250"
        npy_path = self.server.OUTPUTS_DIR / f"{stem}.npy"
        csv_path = self.server.OUTPUTS_DIR / f"{stem}.csv"
        np.save(npy_path, np.ones((250, 8), dtype=np.float32))
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "smiles"])
            for i in range(250):
                # Leave row 204 blank to test fallback Mol_205 matching too
                w.writerow(["" if i == 204 else f"Comp_{i + 1}", "CCO"])

        res = self.client.get(f"/api/libraries/{stem}/molecules")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total"], 250)
        self.assertEqual(data["filtered_total"], 250)
        self.assertEqual(data["offset"], 0)
        self.assertEqual(data["limit"], 200)
        self.assertTrue(data["has_more"])
        self.assertEqual(len(data["molecules"]), 200)
        self.assertTrue(all("smiles" not in m for m in data["molecules"]))

        # Second page has remaining 50
        res2 = self.client.get(f"/api/libraries/{stem}/molecules?offset=200&limit=200")
        data2 = res2.json()
        self.assertEqual(len(data2["molecules"]), 50)
        self.assertFalse(data2["has_more"])

        # Blank CSV name falls back to Mol_205 and is searchable
        res_fb = self.client.get(f"/api/libraries/{stem}/molecules?q=mol_205")
        fb = res_fb.json()
        self.assertEqual(fb["filtered_total"], 1)
        self.assertEqual(fb["molecules"][0]["index"], 204)
        self.assertEqual(fb["molecules"][0]["name"], "Mol_205")

    def test_library_molecules_rejects_invalid_paging_params(self):
        self.assertIn(
            self.client.get(f"/api/libraries/{self.stem}/molecules?offset=-1").status_code,
            (400, 422),
        )
        self.assertIn(
            self.client.get(f"/api/libraries/{self.stem}/molecules?limit=0").status_code,
            (400, 422),
        )
        self.assertIn(
            self.client.get(f"/api/libraries/{self.stem}/molecules?limit=-10").status_code,
            (400, 422),
        )

    def test_library_molecules_ok_flags_match_nan_mask_for_both_layouts(self):
        import csv
        import numpy as np

        rng = np.random.default_rng(123)
        mat = rng.standard_normal((12, 16)).astype(np.float32)
        mat[0, :] = np.nan
        mat[5, 3] = np.nan
        mat[11, :] = np.nan
        expected_ok = (~np.isnan(mat).any(axis=1)).tolist()

        # 1. embedding_csv layout (<stem>.csv)
        emb_stem = "ok_parity_emb"
        np.save(self.server.OUTPUTS_DIR / f"{emb_stem}.npy", mat)
        with (self.server.OUTPUTS_DIR / f"{emb_stem}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "smiles", "zao0"])
            for i in range(len(expected_ok)):
                w.writerow([f"Emb_{i}", "CCO", "0.0"])

        # 2. index_csv layout (<stem>_index.csv)
        idx_stem = "ok_parity_idx"
        np.save(self.server.OUTPUTS_DIR / f"{idx_stem}.npy", mat)
        with (self.server.OUTPUTS_DIR / f"{idx_stem}_index.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "name", "smiles", "ok"])
            for i, ok in enumerate(expected_ok):
                w.writerow([i, f"Idx_{i}", "CCN", 1 if ok else 0])

        self.server._library_cache.clear()
        self.server._library_index_cache.clear()
        sim = self.server.sim
        with (
            mock.patch.object(sim, "load_matrix", side_effect=AssertionError("browse must not call load_matrix")),
            mock.patch.object(sim, "normalize_rows", side_effect=AssertionError("browse must not call normalize_rows")),
        ):
            for stem in (emb_stem, idx_stem):
                res = self.client.get(f"/api/libraries/{stem}/molecules")
                self.assertEqual(res.status_code, 200, res.text)
                mols = res.json()["molecules"]
                self.assertEqual([m["ok"] for m in mols], expected_ok)

    def test_library_molecules_contract_errors_return_400(self):
        import csv
        import numpy as np

        def write_pair(stem: str, arr, rows: list[list[str]], index_csv: bool = False):
            np.save(self.server.OUTPUTS_DIR / f"{stem}.npy", arr)
            csv_name = f"{stem}_index.csv" if index_csv else f"{stem}.csv"
            with (self.server.OUTPUTS_DIR / csv_name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["index", "name", "smiles", "ok"] if index_csv else ["name", "smiles", "zao0"])
                w.writerows(rows)

        # 1. Non-2D matrix
        write_pair("err_1d", np.ones(4, dtype=np.float32), [["A", "C", "1"]] * 4)
        self.assertEqual(self.client.get("/api/libraries/err_1d/molecules").status_code, 400)

        # 2. Row mismatch between .npy and .csv
        write_pair("err_mismatch", np.ones((4, 8), dtype=np.float32), [["A", "C", "1"]] * 3)
        self.assertEqual(self.client.get("/api/libraries/err_mismatch/molecules").status_code, 400)

        # 3. All-NaN matrix (embedding_csv) and all ok=0 (index_csv)
        write_pair("err_all_nan", np.full((3, 8), np.nan, dtype=np.float32), [["A", "C", "1"]] * 3)
        self.assertEqual(self.client.get("/api/libraries/err_all_nan/molecules").status_code, 400)

        write_pair(
            "err_all_zero_idx",
            np.full((3, 8), np.nan, dtype=np.float32),
            [["0", "A", "C", "0"], ["1", "B", "CC", "0"], ["2", "D", "CCC", "0"]],
            index_csv=True,
        )
        self.assertEqual(self.client.get("/api/libraries/err_all_zero_idx/molecules").status_code, 400)

        # 4. Exceeds MAX_LIBRARY_ROWS
        write_pair("err_too_big", np.ones((6, 4), dtype=np.float32), [["A", "C", "1"]] * 6)
        with mock.patch.object(self.server.sim, "MAX_LIBRARY_ROWS", 5):
            self.assertEqual(self.client.get("/api/libraries/err_too_big/molecules").status_code, 400)

    def test_in_library_search_ranks_analogues_first(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_index": 0, "top_k": 3,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"]
        names = [h["name"] for h in res["hits"]]
        self.assertNotIn("Aspirin", names, "exclude_self should drop the query")
        self.assertIn(names[0], {"Salicylic acid", "Methyl salicylate"})
        scores = [h["score"] for h in res["hits"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(res["hits"][0]["svg"].lstrip().startswith(("<?xml", "<svg")))
        self.assertTrue((self.server.OUTPUTS_DIR / res["output_csv_name"]).is_file())

    def test_new_molecule_search_goes_through_the_queue(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_smiles": "Cn1cnc2c1c(=O)n(CC)c(=O)n2C", "top_k": 3,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertTrue(job["result"]["query_is_new"])
        top = {h["name"] for h in job["result"]["hits"]}
        self.assertTrue(top <= {"Caffeine", "Theophylline", "Theobromine"}, top)

    def test_failed_rows_are_never_returned(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_index": 0, "top_k": 50, "render_svg": False,
        }).json()["job_id"])
        self.assertNotIn("Broken", [h["name"] for h in job["result"]["hits"]])
        self.assertEqual(job["result"]["returned"], len(LIBRARY) - 1)

    def test_min_score_filters(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_index": 0, "top_k": 50, "min_score": 0.99, "render_svg": False,
        }).json()["job_id"])
        self.assertEqual(job["result"]["returned"], 0)

    def test_bad_requests_are_rejected(self):
        self.assertEqual(self.client.post("/api/search", json={"library": self.stem}).status_code, 400)
        self.assertEqual(self.client.post("/api/search", json={"library": "../etc", "query_index": 0}).status_code, 400)
        self.assertEqual(self.client.post("/api/search", json={"library": self.stem, "query_index": 999}).status_code, 400)
        self.assertEqual(self.client.post("/api/cluster", json={"library": self.stem, "k": 40}).status_code, 400)

    def test_cluster_separates_chemical_families(self):
        job = self.wait(self.client.post("/api/cluster", json={
            "library": self.stem, "k": 4, "pick_count": 4, "seed": 0, "n_init": 8,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"]
        self.assertEqual(res["n_molecules"], len(LIBRARY))
        self.assertEqual(sum(c["size"] for c in res["clusters"]), len(LIBRARY))
        self.assertIsNotNone(res["silhouette"])
        # The three xanthines must land in one cluster.
        by_name = {p["name"]: p["c"] for p in res["pca"]["points"]}
        self.assertEqual(len({by_name["Caffeine"], by_name["Theophylline"], by_name["Theobromine"]}), 1)
        self.assertEqual(len(res["picked"]), 4)
        self.assertEqual(len({p["index"] for p in res["picked"]}), 4)
        self.assertTrue((self.server.OUTPUTS_DIR / res["output_csv_name"]).is_file())

    def test_history_records_runs_and_can_be_deleted(self):
        job_id = self.client.post("/api/search", json={"library": self.stem, "query_index": 3, "top_k": 2}).json()["job_id"]
        self.wait(job_id)
        data = self.client.get("/api/history?kind=search").json()
        ids = [r["job_id"] for r in data["records"]]
        self.assertIn(job_id, ids)
        rec = self.client.get(f"/api/history/{job_id}").json()
        self.assertEqual(rec["kind_label"], "相似性检索")
        self.assertEqual(rec["status"], "done")
        self.assertTrue(any(o["name"].startswith("search_") for o in rec["outputs"]))
        self.assertEqual(self.client.delete(f"/api/history/{job_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/history/{job_id}").status_code, 404)
        self.assertEqual(self.client.get("/api/history/..%2Fx").status_code in (400, 404), True)

    def test_encode_runs_are_in_history(self):
        records = self.client.get("/api/history?kind=encode").json()["records"]
        self.assertTrue(records)
        self.assertTrue(any(o["name"].endswith(".npy") for o in records[0]["outputs"]))
        self.assertIn("replay", records[0])
        self.assertEqual(records[0]["replay"]["save_prefix"], "testlib")

    def test_scaffold_runs_are_recorded_with_replay(self):
        resp = self.client.post("/api/scaffold", json={
            "smiles": [s for _, s in LIBRARY[:6]],
            "names": [n for n, _ in LIBRARY[:6]],
            "scaffold_type": "generic",
            "split_mode": "kfold",
            "n_splits": 3,
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        records = self.client.get("/api/history?kind=scaffold").json()["records"]
        self.assertTrue(records)
        rec = records[0]
        self.assertEqual(rec["kind"], "scaffold")
        self.assertEqual(rec["status"], "done")
        self.assertEqual(rec["replay"]["scaffold_type"], "generic")
        self.assertEqual(rec["replay"]["split_mode"], "kfold")
        self.assertEqual(rec["replay"]["n_splits"], 3)
        self.assertEqual(len(rec["replay"]["smiles"]), 6)

    def test_scaffold_and_search_keep_separate_exports_in_same_second(self):
        with mock.patch.object(self.server.time, "strftime", return_value="20261210_000000"):
            for endpoint, payload in (
                ("scaffold", {"smiles": [s for _, s in LIBRARY[:3]], "n_splits": 2}),
                ("search", {"library": self.stem, "query_index": 0, "render_svg": False}),
            ):
                with self.subTest(endpoint=endpoint):
                    files = []
                    for _ in range(2):
                        response = self.client.post(f"/api/{endpoint}", json=payload)
                        self.assertEqual(response.status_code, 200, response.text)
                        data = response.json()
                        result = self.wait(data["job_id"])["result"] if endpoint == "search" else data
                        files.append(result["output_csv_name"])
                    self.assertNotEqual(files[0], files[1])
                    self.assertTrue(all((self.server.OUTPUTS_DIR / name).is_file() for name in files))

    def test_scaffold_rejects_test_fraction_that_uses_all_groups(self):
        response = self.client.post("/api/scaffold", json={
            "smiles": [s for _, s in LIBRARY[:2]],
            "split_mode": "shuffle",
            "test_size": 0.9,
        })
        self.assertEqual(response.status_code, 400, response.text)

    def test_cluster_rejects_sample_cap_below_requested_cluster_count(self):
        response = self.client.post("/api/cluster", json={"library": self.stem, "k": 11, "max_molecules": 10})
        self.assertEqual(response.status_code, 400, response.text)

    def test_search_and_cluster_defer_matrix_load_to_worker(self):
        import threading

        sim = self.server.sim
        orig_load = sim.load_matrix

        for endpoint, payload in (
            ("/api/search", {"library": self.stem, "query_index": 0, "top_k": 3, "render_svg": False}),
            ("/api/cluster", {"library": self.stem, "k": 3, "pick_count": 3, "seed": 0, "n_init": 4, "render_svg": False}),
        ):
            with self.subTest(endpoint=endpoint):
                self.server._library_cache.clear()
                self.server._library_index_cache.clear()
                # Warm metadata index cache (simulating library browsing) while full matrix cache stays cold.
                self.server.get_library_index(self.stem)

                load_started = threading.Event()
                allow_load = threading.Event()
                load_threads: list[int] = []
                request_threads: list[int] = []

                orig_get_index = self.server.get_library_index

                def record_request_thread(stem):
                    request_threads.append(threading.get_ident())
                    return orig_get_index(stem)

                def gated_load(npy_path):
                    load_threads.append(threading.get_ident())
                    load_started.set()
                    self.assertTrue(allow_load.wait(timeout=5.0), "timed out waiting for test to unblock load_matrix")
                    return orig_load(npy_path)

                with (
                    mock.patch.object(self.server, "get_library_index", side_effect=record_request_thread),
                    mock.patch.object(sim, "load_matrix", side_effect=gated_load),
                ):
                    t0 = time.perf_counter()
                    resp = self.client.post(endpoint, json=payload)
                    elapsed = time.perf_counter() - t0
                    self.assertEqual(resp.status_code, 200, resp.text)
                    job_id = resp.json()["job_id"]
                    self.assertTrue(job_id)
                    # POST returned while load_matrix is still blocked in the worker thread.
                    self.assertLess(elapsed, 2.0)
                    self.assertTrue(load_started.wait(timeout=5.0), "worker did not invoke load_matrix")
                    self.assertEqual(len(request_threads), 1)
                    self.assertEqual(len(load_threads), 1)
                    self.assertNotEqual(load_threads[0], request_threads[0])
                    allow_load.set()
                    job = self.wait(job_id)
                self.assertEqual(job["status"], "done", job.get("error"))

    def test_search_and_cluster_preserve_400_validation_without_loading_matrix(self):
        self.server._library_cache.clear()
        self.server._library_index_cache.clear()
        with mock.patch.object(
            self.server.sim,
            "load_matrix",
            side_effect=AssertionError("validation must not call load_matrix"),
        ):
            self.assertEqual(self.client.post("/api/search", json={"library": self.stem}).status_code, 400)
            self.assertEqual(self.client.post("/api/search", json={"library": "nonexistent_lib", "query_index": 0}).status_code, 400)
            self.assertEqual(self.client.post("/api/search", json={"library": self.stem, "query_index": 999}).status_code, 400)
            self.assertEqual(self.client.post("/api/cluster", json={"library": "nonexistent_lib", "k": 2}).status_code, 400)
            self.assertEqual(self.client.post("/api/cluster", json={"library": self.stem, "k": 40}).status_code, 400)
            self.assertEqual(self.client.post("/api/cluster", json={"library": self.stem, "k": 11, "max_molecules": 10}).status_code, 400)

    def test_search_and_cluster_worker_load_failure_records_error_and_history(self):
        sim = self.server.sim
        for endpoint, kind, payload in (
            ("/api/search", "search", {"library": self.stem, "query_index": 0, "top_k": 3, "render_svg": False}),
            ("/api/cluster", "cluster", {"library": self.stem, "k": 3, "pick_count": 3, "render_svg": False}),
        ):
            with self.subTest(endpoint=endpoint):
                self.server._library_cache.clear()
                self.server._library_index_cache.clear()
                with mock.patch.object(sim, "load_matrix", side_effect=sim.LibraryError("corrupt npy")):
                    resp = self.client.post(endpoint, json=payload)
                    self.assertEqual(resp.status_code, 200, resp.text)
                    job_id = resp.json()["job_id"]
                    job = self.wait(job_id)
                self.assertEqual(job["status"], "error")
                self.assertIn("corrupt npy", job.get("error") or "")
                rec = self.client.get(f"/api/history/{job_id}").json()
                self.assertEqual(rec["kind"], kind)
                self.assertEqual(rec["status"], "error")

    def test_cluster_worker_rechecks_valid_rows_after_load(self):
        shrunk = {
            "stem": self.stem,
            "stamp": (0, 0, 0, 0),
            "names": ["A"],
            "smiles": ["C"],
            "valid_idx": [0],
            "valid_mask": [True],
            "unit": None,
            "dim": 4,
        }
        with mock.patch.object(self.server, "get_library", return_value=shrunk):
            resp = self.client.post("/api/cluster", json={"library": self.stem, "k": 3, "pick_count": 3, "render_svg": False})
            self.assertEqual(resp.status_code, 200, resp.text)
            job = self.wait(resp.json()["job_id"])
        self.assertEqual(job["status"], "error")
        self.assertIn("k=3", job.get("error") or "")

    def test_search_and_cluster_cancel_during_worker_matrix_load(self):
        import threading

        sim = self.server.sim
        orig_load = sim.load_matrix

        for endpoint, payload, forbidden_fn in (
            ("/api/search", {"library": self.stem, "query_index": 0, "top_k": 3, "render_svg": False}, "cosine_scores"),
            ("/api/cluster", {"library": self.stem, "k": 3, "pick_count": 3, "render_svg": False}, "kmeans"),
        ):
            with self.subTest(endpoint=endpoint):
                self.server._library_cache.clear()
                load_started = threading.Event()
                release_load = threading.Event()

                def slow_load(npy_path):
                    load_started.set()
                    self.assertTrue(release_load.wait(timeout=5.0))
                    return orig_load(npy_path)

                with (
                    mock.patch.object(sim, "load_matrix", side_effect=slow_load),
                    mock.patch.object(sim, forbidden_fn, side_effect=AssertionError(f"{forbidden_fn} must not run after cancel")),
                ):
                    resp = self.client.post(endpoint, json=payload)
                    self.assertEqual(resp.status_code, 200, resp.text)
                    job_id = resp.json()["job_id"]
                    self.assertTrue(load_started.wait(timeout=5.0))
                    cancel_resp = self.client.post(f"/api/jobs/{job_id}/cancel")
                    self.assertEqual(cancel_resp.status_code, 200, cancel_resp.text)
                    release_load.set()
                    job = self.wait(job_id)
                self.assertEqual(job["status"], "cancelled")

    def test_queue_endpoint_shape(self):
        snap = self.client.get("/api/queue").json()
        self.assertIn("running", snap)
        self.assertIsInstance(snap["queued"], list)

    def test_scaffold_accepts_valid_types_and_confines_output(self):
        smiles = [s for _, s in LIBRARY[:6]]
        names = [n for n, _ in LIBRARY[:6]]
        outputs_root = self.server.OUTPUTS_DIR.resolve()
        for scaffold_type in ("generic", "murcko"):
            resp = self.client.post("/api/scaffold", json={
                "smiles": smiles,
                "names": names,
                "scaffold_type": scaffold_type,
                "split_mode": "kfold",
                "n_splits": 3,
            })
            self.assertEqual(resp.status_code, 200, resp.text)
            data = resp.json()
            self.assertEqual(data["total_molecules"], len(smiles))
            self.assertTrue(data["output_csv_name"].startswith(f"scaffold_{scaffold_type}_"))
            self.assertTrue(data["output_csv_name"].endswith(".csv"))
            out_path = (self.server.OUTPUTS_DIR / data["output_csv_name"]).resolve()
            self.assertTrue(out_path.is_relative_to(outputs_root))
            self.assertTrue(out_path.is_file())

    def test_scaffold_rejects_invalid_scaffold_type(self):
        smiles = [s for _, s in LIBRARY[:6]]
        before_files = set(self.tmp.rglob("*"))
        invalid_types = [
            "../pwn",
            "..\\pwn",
            "a/b",
            "generic/../evil",
            "unknown",
            "GENERIC",
            " generic ",
            "",
        ]
        for bad_type in invalid_types:
            resp = self.client.post("/api/scaffold", json={
                "smiles": smiles,
                "scaffold_type": bad_type,
                "split_mode": "kfold",
                "n_splits": 3,
            })
            self.assertIn(resp.status_code, (400, 422), f"expected 400/422 for {bad_type!r}, got {resp.status_code}")
        self.assertEqual(set(self.tmp.rglob("*")), before_files)

    def test_scaffold_defensive_handler_rejects_invalid_type(self):
        from fastapi import HTTPException

        before_files = set(self.tmp.rglob("*"))
        unvalidated = self.server.ScaffoldRequest.model_construct(
            smiles=[s for _, s in LIBRARY[:6]],
            names=None,
            scaffold_type="../escape",
            split_mode="kfold",
            n_splits=3,
            test_size=0.2,
        )
        with self.assertRaises(HTTPException) as ctx:
            self.server.split_scaffolds(unvalidated)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(set(self.tmp.rglob("*")), before_files)

    def test_cluster_pca_points_metadata_and_members_api(self):
        job = self.wait(self.client.post("/api/cluster", json={
            "library": self.stem, "k": 4, "pick_count": 4, "seed": 0, "n_init": 8,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"]

        # pca.points carries smiles, index, rep, pick flags matching clusters & picked
        points = res["pca"]["points"]
        self.assertEqual(len(points), len(LIBRARY))
        rep_indices = {c["representative"]["index"] for c in res["clusters"] if c.get("representative")}
        pick_indices = {p["index"] for p in res["picked"]}
        for pt in points:
            self.assertIn("smiles", pt)
            self.assertIn("index", pt)
            self.assertIn("rep", pt)
            self.assertIn("pick", pt)
            self.assertTrue(pt["smiles"])
            self.assertEqual(pt["rep"], pt["index"] in rep_indices)
            self.assertEqual(pt["pick"], pt["index"] in pick_indices)

        # GET /api/cluster/members returns exact cluster members, pagination, search, and bounded SVG
        csv_name = res["output_csv_name"]
        target_cluster = res["clusters"][0]
        cid = target_cluster["id"]
        page1 = self.client.get(
            "/api/cluster/members",
            params={"csv_name": csv_name, "cluster_id": cid, "offset": 0, "limit": 2, "render_svg": "true"},
        )
        self.assertEqual(page1.status_code, 200, page1.text)
        data1 = page1.json()
        self.assertEqual(data1["total"], target_cluster["size"])
        self.assertEqual(data1["cluster_total"], target_cluster["size"])
        self.assertEqual(len(data1["items"]), min(2, target_cluster["size"]))
        self.assertTrue(all(item["cluster"] == cid for item in data1["items"]))
        self.assertTrue(all(item.get("svg") and "<svg" in item["svg"] for item in data1["items"]))

        if target_cluster["size"] > 2:
            self.assertTrue(data1["has_more"])
            page2 = self.client.get(
                "/api/cluster/members",
                params={"csv_name": csv_name, "cluster_id": cid, "offset": 2, "limit": 10},
            )
            self.assertEqual(page2.status_code, 200, page2.text)
            data2 = page2.json()
            self.assertEqual(len(data1["items"]) + len(data2["items"]), target_cluster["size"])
            self.assertFalse(data2["has_more"])

        # Search query q filters by name / SMILES
        first_name = data1["items"][0]["name"]
        filtered = self.client.get(
            "/api/cluster/members",
            params={"csv_name": csv_name, "cluster_id": cid, "q": first_name.lower()},
        )
        self.assertEqual(filtered.status_code, 200, filtered.text)
        self.assertGreaterEqual(filtered.json()["total"], 1)
        self.assertTrue(any(it["name"] == first_name for it in filtered.json()["items"]))

        # Formula-escaped CSV cells are unsanitized on read
        formula_csv = self.server.OUTPUTS_DIR / "cluster_formula_roundtrip.csv"
        self.server.sim.write_rows_csv(
            formula_csv,
            ["name", "smiles", "cluster", "is_representative", "is_maxmin_pick", "library_index"],
            [["=SUM(A1)", "CCO", 0, 1, 0, 0]],
        )
        f_resp = self.client.get(
            "/api/cluster/members",
            params={"csv_name": formula_csv.name, "cluster_id": 0},
        )
        self.assertEqual(f_resp.status_code, 200, f_resp.text)
        self.assertEqual(f_resp.json()["items"][0]["name"], "=SUM(A1)")

        # SVG rendering is bounded to MAX_CLUSTER_MEMBER_SVG (36) even if limit > 36
        many_csv = self.server.OUTPUTS_DIR / "cluster_svg_cap.csv"
        self.server.sim.write_rows_csv(
            many_csv,
            ["name", "smiles", "cluster", "is_representative", "is_maxmin_pick", "library_index"],
            [[f"M{i}", "CCO", 0, int(i == 0), 0, i] for i in range(42)],
        )
        cap_resp = self.client.get(
            "/api/cluster/members",
            params={"csv_name": many_csv.name, "cluster_id": 0, "limit": 42, "render_svg": "true"},
        )
        self.assertEqual(cap_resp.status_code, 200, cap_resp.text)
        cap_items = cap_resp.json()["items"]
        self.assertEqual(len(cap_items), 42)
        self.assertEqual(sum(1 for it in cap_items if it.get("svg")), 36)

        # Path traversal, non-cluster filenames, and missing files return 400 or 404
        for bad_name in (
            "../secret.csv",
            "..\\secret.csv",
            "sub/cluster_a.csv",
            "search_123.csv",
            "cluster_bad.txt",
            "",
        ):
            r = self.client.get("/api/cluster/members", params={"csv_name": bad_name, "cluster_id": 0})
            self.assertEqual(r.status_code, 400, f"expected 400 for {bad_name!r}, got {r.status_code}")
        missing = self.client.get("/api/cluster/members", params={"csv_name": "cluster_does_not_exist.csv", "cluster_id": 0})
        self.assertEqual(missing.status_code, 404)

    def test_cluster_downsampling_above_3000_retains_all_reps_and_picks(self):
        import numpy as np

        n = 3050
        rng = np.random.default_rng(42)
        centers = rng.standard_normal((4, 8)).astype(np.float32)
        vecs = np.vstack([centers[i % 4] + 0.05 * rng.standard_normal(8).astype(np.float32) for i in range(n)])
        stem = "bigclusterlib"
        np.save(self.server.OUTPUTS_DIR / f"{stem}.npy", vecs)
        self.server.sim.write_rows_csv(
            self.server.OUTPUTS_DIR / f"{stem}_index.csv",
            ["name", "smiles"],
            [[f"BigMol_{i}", "CCO"] for i in range(n)],
        )
        job = self.wait(self.client.post("/api/cluster", json={
            "library": stem, "k": 4, "pick_count": 7, "seed": 0, "n_init": 1, "max_molecules": n, "render_svg": False,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"]
        points = res["pca"]["points"]
        point_indices = {pt["index"] for pt in points}
        rep_indices = {c["representative"]["index"] for c in res["clusters"] if c.get("representative")}
        pick_indices = {p["index"] for p in res["picked"]}
        self.assertTrue(rep_indices.issubset(point_indices))
        self.assertTrue(pick_indices.issubset(point_indices))
        self.assertEqual(sum(1 for pt in points if pt["rep"]), len(rep_indices))
        self.assertEqual(sum(1 for pt in points if pt["pick"]), len(pick_indices))


if __name__ == "__main__":
    unittest.main()
