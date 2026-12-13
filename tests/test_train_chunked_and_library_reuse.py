"""Unit and browser tests for chunked training cancellation, weight caching, and library reuse."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import similarity as sim
from app.precomputed_zao import PrecomputedZAOTransformer, replace_transformer_instances
from tests.test_job_cancellation import HAS_FASTAPI, _import_server_with_stubs

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    sync_playwright = None

STATIC = ROOT / "app" / "static"


class PrecomputedZAOAdapterTests(unittest.TestCase):
    """Dependency-free tests for PrecomputedZAOTransformer and estimator graph restoration."""

    def test_precomputed_transform_uses_lookup_and_deduplicated_fallback(self):
        fallback_calls: list[list[str]] = []

        class _Fallback:
            def transform(self, batch):
                fallback_calls.append(list(batch))
                return [[float(len(s)), 9.0, 1.0, 2.0] for s in batch]

        adapter = PrecomputedZAOTransformer(
            embeddings={"CCO": [10.0, 20.0, 30.0, 40.0]},
            dim=4,
            fallback=_Fallback(),
        )
        self.assertIs(adapter.fit(["CCO"]), adapter)
        out = adapter.transform(["CCO", "CCC", "CCC", "CCO"])
        self.assertEqual(len(out), 4)
        self.assertEqual(list(out[0]), [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(list(out[1]), [3.0, 9.0, 1.0, 2.0])
        self.assertEqual(list(out[2]), [3.0, 9.0, 1.0, 2.0])
        self.assertEqual(list(out[3]), [10.0, 20.0, 30.0, 40.0])
        # Duplicate unmatched SMILES "CCC" is encoded only once.
        self.assertEqual(fallback_calls, [["CCC"]])

    def test_replace_transformer_instances_handles_nested_tuples_dicts_and_cycles(self):
        adapter = PrecomputedZAOTransformer(embeddings={"CCO": [1.0, 2.0]}, dim=2)

        class _Estimator:
            def __init__(self, feat):
                self.features = [("zao", feat), ("morgan", "ok")]
                self.nested = {"block": [feat]}
                self.self_ref = self  # cycle

        est = _Estimator(adapter)
        sentinel = object()
        count = replace_transformer_instances(
            est,
            lambda obj: isinstance(obj, PrecomputedZAOTransformer),
            lambda _obj: sentinel,
        )
        self.assertEqual(count, 2)
        self.assertIs(est.features[0][1], sentinel)
        self.assertEqual(est.features[1], ("morgan", "ok"))
        self.assertIs(est.nested["block"][0], sentinel)

    def test_match_library_smiles_counts_valid_unmatched_and_invalid_hits(self):
        lib_smiles = ["CCO", "c1ccccc1", "CCN", "CCC"]
        valid_mask = [True, False, True, True]
        query = ["CCO", "c1ccccc1", "O=C=O", "CCO", "c1ccccc1"]
        info = sim.match_library_smiles(lib_smiles, valid_mask, query)
        self.assertEqual(info["matched"], 2)
        self.assertEqual(info["total"], 5)
        self.assertEqual(info["unmatched"], 3)
        self.assertEqual(info["invalid_hits"], 2)
        self.assertEqual(info["unmatched_smiles"], ["c1ccccc1", "O=C=O"])
        self.assertEqual(info["matched_indices"], {"CCO": 0})


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class RawLibraryLookupNumericTests(unittest.TestCase):
    """Tests that raw library lookup preserves unnormalized vectors and skips NaN/Inf rows."""

    def test_load_raw_library_embeddings_preserves_unnormalized_values_and_skips_nan(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            raw = np.array(
                [
                    [3.0, 4.0, 0.0, 0.0],  # norm = 5.0 (must NOT be L2-normalized)
                    [np.nan, np.nan, np.nan, np.nan],
                    [1.0, np.inf, 0.0, 0.0],
                    [10.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
            np.save(out_dir / "demo_lib.npy", raw)
            (out_dir / "demo_lib_index.csv").write_text(
                "index,name,smiles,ok\n"
                "0,Ethanol,CCO,1\n"
                "1,Benzene,c1ccccc1,0\n"
                "2,InfMol,CCN,1\n"
                "3,Propane,CCC,1\n",
                encoding="utf-8",
            )

            info = sim.load_raw_library_embeddings(
                out_dir,
                "demo_lib",
                ["CCO", "c1ccccc1", "CCN", "O=C=O", "CCC"],
            )
            self.assertEqual(info["dim"], 4)
            self.assertEqual(info["matched"], 2)
            self.assertEqual(info["unmatched"], 3)
            self.assertEqual(info["invalid_hits"], 2)
            self.assertEqual(info["unmatched_smiles"], ["c1ccccc1", "CCN", "O=C=O"])
            np.testing.assert_allclose(info["embeddings"]["CCO"], [3.0, 4.0, 0.0, 0.0])
            np.testing.assert_allclose(info["embeddings"]["CCC"], [10.0, 0.0, 0.0, 0.0])
            self.assertAlmostEqual(float(np.linalg.norm(info["embeddings"]["CCO"])), 5.0, places=5)

    def test_load_raw_library_embeddings_raises_when_all_rows_nan(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            raw = np.full((2, 4), np.nan, dtype=np.float32)
            np.save(out_dir / "bad_lib.npy", raw)
            (out_dir / "bad_lib_index.csv").write_text(
                "index,name,smiles,ok\n0,A,CCO,0\n1,B,CCC,0\n",
                encoding="utf-8",
            )
            with self.assertRaises(sim.LibraryError):
                sim.load_raw_library_embeddings(out_dir, "bad_lib", ["CCO"])


@unittest.skipUnless(HAS_FASTAPI, "needs fastapi")
class ServerWeightCacheAndChunkedTrainingTests(unittest.TestCase):
    """Tests for get_windows_transformer caching, cancellable chunked training, and library reuse."""

    @classmethod
    def setUpClass(cls):
        cls.server, cls._saved_stubs = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        if "app.server" in sys.modules and cls._saved_stubs:
            sys.modules.pop("app.server", None)
        for name in cls._saved_stubs:
            sys.modules.pop(name, None)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_jobs_dir = self.server.JOBS_DIR
        self.orig_outputs_dir = self.server.OUTPUTS_DIR
        self.orig_models_dir = self.server.MODELS_DIR
        self.orig_tf = self.server._win_transformer
        self.orig_tf_key = self.server._win_transformer_key
        self._np_patches = []
        if not hasattr(self.server.np, "array"):
            p = mock.patch.object(self.server.np, "array", lambda x, dtype=None: list(x), create=True)
            p.start()
            self._np_patches.append(p)
        if not hasattr(self.server.np, "isnan"):
            p = mock.patch.object(self.server.np, "isnan", lambda x: x != x, create=True)
            p.start()
            self._np_patches.append(p)

        self.server.JOBS_DIR = Path(self.tmp.name) / "jobs"
        self.server.OUTPUTS_DIR = Path(self.tmp.name) / "outputs"
        self.server.MODELS_DIR = Path(self.tmp.name) / "models"
        self.server.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self.server.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        self.server.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.server._win_transformer = None
        self.server._win_transformer_key = None

    def tearDown(self):
        for p in self._np_patches:
            p.stop()
        self.server.JOBS_DIR = self.orig_jobs_dir
        self.server.OUTPUTS_DIR = self.orig_outputs_dir
        self.server.MODELS_DIR = self.orig_models_dir
        self.server._win_transformer = self.orig_tf
        self.server._win_transformer_key = self.orig_tf_key
        self.tmp.cleanup()

    def test_get_windows_transformer_reuses_instance_across_batch_param_changes(self):
        srv = self.server
        created: list[object] = []

        class _FakeTransformer:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
                created.append(self)

        with (
            mock.patch.object(srv, "ZAOTransformer", _FakeTransformer),
            mock.patch.object(srv, "_pick_local_device", return_value="cpu"),
            mock.patch.object(srv, "unload_windows_model", wraps=srv.unload_windows_model) as unload_spy,
        ):
            tf1 = srv.get_windows_transformer(num_conformers=10, batch_size=16, chunk_size=500, n_jobs=4)
            self.assertEqual(len(created), 1)
            self.assertEqual(unload_spy.call_count, 1)

            # Changing batch_size, chunk_size, num_conformers, n_jobs keeps the same cached object.
            tf2 = srv.get_windows_transformer(num_conformers=5, batch_size=32, chunk_size=200, n_jobs=2)
            self.assertIs(tf2, tf1)
            self.assertEqual(len(created), 1)
            self.assertEqual(unload_spy.call_count, 1)
            self.assertEqual(tf2.num_conformers, 5)
            self.assertEqual(tf2.batch_size, 32)
            self.assertEqual(tf2.chunk_size, 200)
            self.assertEqual(tf2.n_jobs, 2)

    def test_cancel_local_training_during_chunked_encoding_releases_lock_and_cleans_staging(self):
        srv = self.server
        chunk_started = threading.Event()
        chunk_release = threading.Event()
        chunks_encoded = 0

        class _ChunkedTransformer:
            def transform(self, batch):
                nonlocal chunks_encoded
                chunks_encoded += 1
                chunk_started.set()
                chunk_release.wait(3)
                return [[1.0, 2.0, 3.0, 4.0] for _ in batch]

        smiles = [f"C{'C' * i}O" for i in range(40)]
        y = [float(i) for i in range(40)]

        with (
            mock.patch.object(srv, "get_windows_transformer", return_value=_ChunkedTransformer()),
            mock.patch.object(srv, "scaffold_groups", return_value=list(range(len(smiles)))),
            mock.patch.object(srv, "record_history", return_value=None),
        ):
            req = srv.TrainRequest(
                smiles=smiles,
                y=y,
                cv=2,
                use_zao=True,
                batch_size=16,
                chunk_size=16,
                model_name="cancel_chunk_test",
            )
            train_job_id = srv.start_train(req)["job_id"]
            self.assertTrue(chunk_started.wait(2), "chunked encoding did not start")

            # Queue a second job behind the training job to verify _job_lock release.
            j2, ev2, t2 = srv._register_cancellable_job("encode", label="Queued next", engine="windows", queue=True)
            j2_ran = threading.Event()

            def _queued_worker():
                with srv._job_lock(t2):
                    if srv._begin_running_job(j2, ev2, t2):
                        j2_ran.set()
                        srv._finish_job(j2, "done", result={"ok": True})

            th2 = threading.Thread(target=_queued_worker, daemon=True)
            th2.start()

            cancel_res = srv.cancel_job(train_job_id)
            self.assertEqual(cancel_res["status"], "cancelling")
            chunk_release.set()

            deadline = time.monotonic() + 3.0
            while srv.get_job(train_job_id)["status"] != "cancelled" and time.monotonic() < deadline:
                time.sleep(0.02)

            final = srv.get_job(train_job_id)
            self.assertEqual(final["status"], "cancelled")
            self.assertEqual(chunks_encoded, 1)
            self.assertFalse((srv.MODELS_DIR / ".pending" / train_job_id).exists())
            self.assertTrue(j2_ran.wait(2), "queued job did not acquire _job_lock after cancel")
            th2.join(2)

    def test_local_train_encodes_unique_smiles_once_skips_predict_reencode_and_restores_transformer(self):
        srv = self.server
        transform_calls: list[list[str]] = []
        saved_estimators: list[object] = []

        class _FakeZAO:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def transform(self, batch):
                transform_calls.append(list(batch))
                return [[float(len(s)), 1.0, 2.0, 3.0] for s in batch]

        class _FakeLearner:
            best_score_ = 0.91

        class _FakeEstimator:
            def __init__(self, features, **kwargs):
                self.features = features
                self.blocks_ = {"kernel": ["zao"]}
                self.model_ = types.SimpleNamespace(
                    estimators=[("kernel", None)],
                    estimators_=[_FakeLearner()],
                )

            def fit(self, smiles, y):
                # Call the provided ZAO feature block during fit.
                self._zao_feat = self.features[0][1]
                self._fit_X = self._zao_feat.transform(smiles)
                return self

            def predict(self, smiles):
                # Call the provided ZAO feature block during post-fit parity predict.
                X = self.features[0][1].transform(smiles)
                return [float(row[0]) for row in X]

        def _fake_save(est, path):
            saved_estimators.append(est)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"MODEL")
            srv.signature_path_for(path).write_bytes(b"SIG")

        encoder = _FakeZAO()
        smiles = ["CCO", "CCC", "CCO", "CCCC"]  # 3 unique molecules
        y = [1.0, 2.0, 1.0, 3.0]

        with (
            mock.patch.object(srv, "ZAOTransformer", _FakeZAO),
            mock.patch.object(srv, "get_windows_transformer", return_value=encoder),
            mock.patch.object(srv, "default_features", side_effect=lambda zao, **kw: [("zao", zao)]),
            mock.patch.object(srv, "ZAORegressor", _FakeEstimator),
            mock.patch.object(srv, "save_signed_model", side_effect=_fake_save),
            mock.patch.object(srv, "scaffold_groups", return_value=[0, 1, 0, 2]),
            mock.patch.object(srv, "record_history", return_value=None),
        ):
            req = srv.TrainRequest(
                smiles=smiles,
                y=y,
                cv=2,
                use_zao=True,
                batch_size=16,
                chunk_size=16,
                model_name="once_only",
            )
            job_id = srv.start_train(req)["job_id"]
            deadline = time.monotonic() + 3.0
            while srv.get_job(job_id)["status"] not in ("done", "error") and time.monotonic() < deadline:
                time.sleep(0.02)

            final = srv.get_job(job_id)
            self.assertEqual(final["status"], "done", final.get("error"))
            # Encoded once per unique SMILES; zero extra ZAOTransformer.transform calls during parity predict.
            self.assertEqual(transform_calls, [["CCO", "CCC", "CCCC"]])
            self.assertEqual(len(saved_estimators), 1)
            saved_est = saved_estimators[0]
            self.assertIsInstance(saved_est.features[0][1], _FakeZAO)
            self.assertNotIsInstance(saved_est.features[0][1], PrecomputedZAOTransformer)
            self.assertIsInstance(saved_est._zao_feat, _FakeZAO)

    def test_train_and_predict_reuse_saved_library_and_match_endpoint(self):
        srv = self.server
        lib_vectors = {
            "CCO": [3.0, 4.0, 0.0, 0.0],
            "CCC": [5.0, 12.0, 0.0, 0.0],
        }
        transform_calls: list[list[str]] = []

        class _FakeZAO:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def transform(self, batch):
                transform_calls.append(list(batch))
                return [[float(len(s)), 1.0, 0.0, 0.0] for s in batch]

        class _FakeLearner:
            best_score_ = 0.88

        class _FakeEstimator:
            def __init__(self, features, **kwargs):
                self.features = features
                self.blocks_ = {"kernel": ["zao"]}
                self.model_ = types.SimpleNamespace(
                    estimators=[("kernel", None)],
                    estimators_=[_FakeLearner()],
                )

            def fit(self, smiles, y):
                self.fitted_X = self.features[0][1].transform(smiles)
                return self

            def predict(self, smiles):
                X = self.features[0][1].transform(smiles)
                return [float(row[0]) + float(row[1]) for row in X]

        def _fake_load_raw(_out_dir, stem, query_smiles):
            embeddings = {s: list(lib_vectors[s]) for s in query_smiles if s in lib_vectors}
            unmatched = [s for s in dict.fromkeys(query_smiles) if s not in lib_vectors]
            return {
                "stem": stem,
                "dim": 4,
                "library_rows": 2,
                "library_valid_rows": 2,
                "matched": sum(1 for s in query_smiles if s in lib_vectors),
                "total": len(query_smiles),
                "unmatched": sum(1 for s in query_smiles if s not in lib_vectors),
                "invalid_hits": 0,
                "unmatched_smiles": unmatched,
                "embeddings": embeddings,
            }

        saved_model_ref: list[object] = []

        def _fake_save(est, path):
            saved_model_ref.append(est)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"MODEL")
            srv.signature_path_for(path).write_bytes(b"SIG")

        fake_npy = srv.OUTPUTS_DIR / "saved_lib.npy"
        fake_csv = srv.OUTPUTS_DIR / "saved_lib_index.csv"
        fake_npy.write_bytes(b"NPY")
        fake_csv.write_text("index,name,smiles,ok\n0,Eth,CCO,1\n1,Pro,CCC,1\n", encoding="utf-8")

        with (
            mock.patch.object(srv, "ZAOTransformer", _FakeZAO),
            mock.patch.object(srv, "get_windows_transformer", return_value=_FakeZAO()),
            mock.patch.object(srv, "default_features", side_effect=lambda zao, **kw: [("zao", zao)]),
            mock.patch.object(srv, "ZAORegressor", _FakeEstimator),
            mock.patch.object(srv, "save_signed_model", side_effect=_fake_save),
            mock.patch.object(srv, "scaffold_groups", return_value=[0, 1, 2]),
            mock.patch.object(srv, "record_history", return_value=None),
            mock.patch.object(srv.sim, "load_raw_library_embeddings", side_effect=_fake_load_raw),
            mock.patch.object(
                srv,
                "get_library_index",
                return_value={"smiles": ["CCO", "CCC"], "valid_mask": [True, True], "valid_idx": [0, 1], "dim": 4},
            ),
        ):
            # 1. Match endpoint counts matched/unmatched correctly.
            match_res = srv.match_library("saved_lib", srv.LibraryMatchRequest(smiles=["CCO", "CCC", "CCCC"]))
            self.assertEqual(match_res["matched"], 2)
            self.assertEqual(match_res["unmatched"], 1)
            self.assertEqual(match_res["total"], 3)

            # 2. Train with library only encodes unmatched "CCCC".
            train_req = srv.TrainRequest(
                smiles=["CCO", "CCC", "CCCC"],
                y=[1.0, 2.0, 3.0],
                cv=2,
                use_zao=True,
                model_name="lib_model",
                library="saved_lib",
            )
            train_job_id = srv.start_train(train_req)["job_id"]
            deadline = time.monotonic() + 3.0
            while srv.get_job(train_job_id)["status"] not in ("done", "error") and time.monotonic() < deadline:
                time.sleep(0.02)
            train_final = srv.get_job(train_job_id)
            self.assertEqual(train_final["status"], "done", train_final.get("error"))
            self.assertEqual(transform_calls, [["CCCC"]])
            self.assertEqual(train_final["result"]["library"], "saved_lib")
            self.assertEqual(train_final["result"]["library_matched"], 2)

            # 3. Predict with library reuses matched rows and encodes only unmatched "CCCCC".
            transform_calls.clear()
            with mock.patch.object(srv, "load_verified_model", return_value=saved_model_ref[0]):
                pred_req = srv.PredictRequest(
                    model_name="lib_model",
                    smiles=["CCO", "CCCCC"],
                    library="saved_lib",
                )
                pred_job_id = srv.start_predict(pred_req)["job_id"]
                deadline = time.monotonic() + 3.0
                while srv.get_job(pred_job_id)["status"] not in ("done", "error") and time.monotonic() < deadline:
                    time.sleep(0.02)
                pred_final = srv.get_job(pred_job_id)
                self.assertEqual(pred_final["status"], "done", pred_final.get("error"))
                self.assertEqual(transform_calls, [["CCCCC"]])
                # CCO reused [3.0, 4.0, 0.0, 0.0] -> 3.0 + 4.0 = 7.0; CCCCC fresh [5.0, 1.0, 0.0, 0.0] -> 6.0
                self.assertEqual(pred_final["result"]["rows"][0]["prediction"], 7.0)
                self.assertEqual(pred_final["result"]["rows"][1]["prediction"], 6.0)


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class WslWorkerChunkedTrainTests(unittest.TestCase):
    """Tests WSL2 run_train emits chunked encoding phases, avoids re-encoding, and restores ZAOTransformer."""

    def test_wsl_run_train_emits_encoding_phase_once_per_unique_molecule_and_restores_zao(self):
        import numpy as np

        saved_modules: dict[str, object | None] = {}
        for mod_name in ("torch", "sklearn", "sklearn.metrics", "zao", "zao.predictors", "zao.predictors.estimator", "app.wsl_worker"):
            saved_modules[mod_name] = sys.modules.get(mod_name)

        transform_calls: list[list[str]] = []
        saved_models: list[object] = []

        class _FakeWslZAO:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def transform(self, batch):
                transform_calls.append(list(batch))
                return np.array([[float(len(s)), 1.0, 2.0, 3.0] for s in batch], dtype=np.float32)

        class _FakeLearner:
            best_score_ = 0.85

        class _FakeReg:
            def __init__(self, features, **kwargs):
                self.features = features
                self.blocks_ = {"kernel": ["zao"]}
                self.model_ = types.SimpleNamespace(
                    estimators=[("kernel", None)],
                    estimators_=[_FakeLearner()],
                )

            def fit(self, smiles, y):
                self.features[0][1].transform(smiles)
                return self

            def predict(self, smiles):
                X = self.features[0][1].transform(smiles)
                return [float(row[0]) for row in X]

        try:
            if "torch" not in sys.modules:
                t_mod = types.ModuleType("torch")
                t_mod.cuda = types.SimpleNamespace(
                    is_available=lambda: False,
                    reset_peak_memory_stats=lambda: None,
                    max_memory_allocated=lambda: 0,
                )
                sys.modules["torch"] = t_mod
            if "sklearn" not in sys.modules:
                sk = types.ModuleType("sklearn")
                sk_m = types.ModuleType("sklearn.metrics")
                for fn in ("accuracy_score", "f1_score", "mean_absolute_error", "r2_score", "root_mean_squared_error"):
                    setattr(sk_m, fn, lambda *a, **kw: 0.5)
                sys.modules["sklearn"] = sk
                sys.modules["sklearn.metrics"] = sk_m
            if "zao" not in sys.modules:
                z = types.ModuleType("zao")
                z.ZAOClassifier = _FakeReg
                z.ZAORegressor = _FakeReg
                z.ZAOTransformer = _FakeWslZAO
                zp = types.ModuleType("zao.predictors")
                ze = types.ModuleType("zao.predictors.estimator")
                ze.default_features = lambda zao, **kw: [("zao", zao)]
                sys.modules["zao"] = z
                sys.modules["zao.predictors"] = zp
                sys.modules["zao.predictors.estimator"] = ze

            sys.modules.pop("app.wsl_worker", None)
            worker = importlib.import_module("app.wsl_worker")

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                log_file = tmp / "progress.log"
                model_path = tmp / "wsl_model.joblib"

                with (
                    mock.patch.object(worker, "ZAOTransformer", _FakeWslZAO),
                    mock.patch.object(worker, "ZAORegressor", _FakeReg),
                    mock.patch.object(worker, "default_features", side_effect=lambda zao, **kw: [("zao", zao)]),
                    mock.patch.object(worker, "save_signed_model", side_effect=lambda est, p: saved_models.append(est)),
                ):
                    res = worker.run_train(
                        {
                            "smiles": ["CCO", "CCC", "CCO", "CCCC", "CCCCC"],
                            "y": [1.0, 2.0, 1.0, 3.0, 4.0],
                            "task_type": "regression",
                            "use_zao": True,
                            "chunk_size": 2,
                            "model_path": str(model_path),
                        },
                        log_file,
                    )
                self.assertTrue(res["ok"])
                # 4 unique SMILES chunked by 2 -> 2 transform calls, 0 calls during parity predict.
                self.assertEqual(transform_calls, [["CCO", "CCC"], ["CCCC", "CCCCC"]])
                self.assertEqual(len(saved_models), 1)
                self.assertIsInstance(saved_models[0].features[0][1], _FakeWslZAO)
                self.assertNotIsInstance(saved_models[0].features[0][1], PrecomputedZAOTransformer)

                progress_phases = []
                for line in log_file.read_text(encoding="utf-8").splitlines():
                    if line.startswith(worker.PROGRESS_PREFIX):
                        progress_phases.append(json.loads(line[len(worker.PROGRESS_PREFIX):])["phase"])
                for expected_phase in ("preparing", "encoding", "fitting", "evaluating", "saving", "done"):
                    self.assertIn(expected_phase, progress_phases)
        finally:
            for mod_name, prev in saved_modules.items():
                if prev is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = prev


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class PropertyModelingLibraryReuseBrowserTests(unittest.TestCase):
    """Browser regression test for saved-library selectors, match status, and EN/ZH i18n."""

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
        self.context = self.browser.new_context(viewport={"width": 1360, "height": 960})
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(5000)
        self.errors: list[str] = []
        self.submitted_train: list[dict] = []
        self.submitted_predict: list[dict] = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=(STATIC / "index.html").read_text(encoding="utf-8"))
            return
        if path.startswith("/static/"):
            target = STATIC / path[len("/static/"):]
            ctype = "application/javascript" if target.suffix == ".js" else "text/css" if target.suffix == ".css" else "application/octet-stream"
            route.fulfill(status=200, content_type=ctype, body=target.read_bytes())
            return
        if path == "/api/system":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "workbench_version": "0.9.0",
                    "platform": "linux",
                    "local_engine": {"available": True, "device": "cpu", "model_loaded": False},
                    "wsl2": {"available": False},
                    "models": [{"name": "esol_solubility_model", "filename": "esol_solubility_model.joblib", "size_kb": 120, "mtime": "2026-12-12 10:00:00"}],
                    "recent_files": [],
                    "telemetry": {"ram_used_gb": 4.2, "ram_total_gb": 16.0},
                }),
            )
            return
        if path == "/api/telemetry":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"ram_used_gb": 4.2, "ram_total_gb": 16.0}))
            return
        if path == "/api/queue":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}))
            return
        if path == "/api/libraries":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "libraries": [
                        {
                            "stem": "esol_20261210_a1b2",
                            "npy_name": "esol_20261210_a1b2.npy",
                            "csv_name": "esol_20261210_a1b2.csv",
                            "n_molecules": 24,
                            "dim": 2048,
                            "size_kb": 192.0,
                            "mtime": "2026-12-10 14:22:08",
                            "usable": True,
                            "reason": "可用",
                        }
                    ],
                    "usable_count": 1,
                }),
            )
            return
        if path == "/api/libraries/esol_20261210_a1b2/match":
            body = json.loads(route.request.post_data or "{}")
            n = len(body.get("smiles", []))
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"library": "esol_20261210_a1b2", "matched": n, "total": n, "unmatched": 0, "invalid_hits": 0, "dim": 2048}),
            )
            return
        if path == "/api/preflight":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True, "recommendations": []}))
            return
        if path == "/api/presets":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "train_demo_esol": [
                        {"name": "Ethanol", "smiles": "CCO", "logS": -0.5},
                        {"name": "Propane", "smiles": "CCC", "logS": -1.2},
                        {"name": "Butane", "smiles": "CCCC", "logS": -1.8},
                        {"name": "Benzene", "smiles": "c1ccccc1", "logS": -2.1},
                    ]
                }),
            )
            return
        if path == "/api/train":
            self.submitted_train.append(json.loads(route.request.post_data or "{}"))
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "train_1"}))
            return
        if path == "/api/predict":
            self.submitted_predict.append(json.loads(route.request.post_data or "{}"))
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "pred_1"}))
            return
        if path == "/api/jobs/train_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "train_1",
                    "status": "running",
                    "cancellable": True,
                    "progress": {"phase": "encoding", "current": 18, "total": 24, "percent": 68.0},
                    "logs": ["[14:22:08] Loaded esol_20261210_a1b2.npy", "[14:22:14] Encoding batch 3/4: 18/24 molecules"],
                }),
            )
            return
        if path == "/api/jobs/pred_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "pred_1",
                    "status": "done",
                    "cancellable": False,
                    "progress": {"phase": "done", "current": 2, "total": 2, "percent": 100.0},
                    "logs": ["Prediction done"],
                    "result": {
                        "ok": True,
                        "elapsed_sec": 0.12,
                        "output_csv_name": "pred_out.csv",
                        "rows": [{"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "prediction": -1.42}],
                    },
                }),
            )
            return
        route.fulfill(status=200, content_type="application/json", body="{}")

    def test_train_and_predict_library_selectors_match_and_submit(self):
        self.page.click("#tab-btn-train")
        expect(self.page.locator("#tr-library-select option[value='esol_20261210_a1b2']")).to_have_count(1)
        expect(self.page.locator("#pred-library-select option[value='esol_20261210_a1b2']")).to_have_count(1)

        # Load ESOL demo and select saved library in Train card.
        self.page.click("#btn-load-esol-demo")
        self.page.select_option("#tr-library-select", "esol_20261210_a1b2")
        expect(self.page.locator("#tr-library-match-status")).to_contain_text("4/4 SMILES matched")

        # Start training -> sends library in POST /api/train and shows encoding progress + Cancel Job.
        self.page.click("#btn-run-train")
        expect(self.page.locator("#train-progress-text")).to_contain_text("Batch encoding")
        expect(self.page.locator("#btn-cancel-train")).to_be_visible()
        self.assertEqual(self.submitted_train[0]["library"], "esol_20261210_a1b2")

        # Select saved library in Predict card, enter SMILES, and run prediction.
        self.page.select_option("#pred-library-select", "esol_20261210_a1b2")
        self.page.fill("#pred-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("1/1 SMILES matched")
        self.page.click("#btn-run-predict")
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.assertEqual(self.submitted_predict[0]["library"], "esol_20261210_a1b2")

        # Toggle language to Chinese and verify translations update cleanly.
        self.page.click("#btn-lang-toggle")
        expect(self.page.locator("label[for='tr-library-select']")).to_contain_text("复用已保存的表征库")
        expect(self.page.locator("#tr-library-match-status")).to_contain_text("4/4 条 SMILES 已命中")


if __name__ == "__main__":
    unittest.main()
