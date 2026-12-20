"""Unit and browser tests for chunked training cancellation, weight caching, and library reuse."""

from __future__ import annotations

import asyncio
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

    def test_build_library_smiles_lookup_and_cached_match_equal_uncached(self):
        lib_smiles = [
            "  CCO  ",      # 0: valid, whitespace padded (first valid for CCO)
            "CCO",          # 1: valid duplicate -> must NOT overwrite row 0
            "c1ccccc1",     # 2: invalid (first occurrence)
            " c1ccccc1 ",   # 3: valid duplicate -> must become first valid for c1ccccc1
            "CCN",          # 4: invalid
            " CCN ",        # 5: invalid duplicate -> all occurrences invalid
            "",             # 6: empty string
            "   ",          # 7: whitespace-only string
            None,           # 8: non-string entry
            "CCC",          # 9: valid
        ]
        valid_mask = [True, True, False, True, False, False, True, True, True, True]
        query = [
            "CCO",
            " CCO ",
            "c1ccccc1",
            "  c1ccccc1",
            "CCN",
            " CCN ",
            "",
            "   ",
            "O=C=O",
            "O=C=O",
            "CCC",
        ]

        valid_lookup, all_seen = sim.build_library_smiles_lookup(lib_smiles, valid_mask)
        self.assertEqual(valid_lookup, {"CCO": 0, "c1ccccc1": 3, "CCC": 9})
        self.assertEqual(all_seen, {"CCO", "c1ccccc1", "CCN", "CCC"})

        uncached = sim.match_library_smiles(lib_smiles, valid_mask, query)
        cached = sim.match_library_smiles(
            lib_smiles,
            valid_mask,
            query,
            lookup=(valid_lookup, all_seen),
        )
        self.assertEqual(cached, uncached)
        self.assertEqual(cached["matched"], 5)
        self.assertEqual(cached["invalid_hits"], 2)
        self.assertEqual(cached["matched_indices"]["CCO"], 0)
        self.assertEqual(cached["matched_indices"][" CCO "], 0)
        self.assertEqual(cached["matched_indices"]["c1ccccc1"], 3)
        self.assertEqual(cached["matched_indices"]["  c1ccccc1"], 3)
        self.assertEqual(cached["matched_indices"]["CCC"], 9)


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

    def test_load_raw_library_embeddings_uses_mmap_closes_handle_and_preserves_duplicate_order(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            raw = np.array(
                [
                    [np.nan, np.nan, np.nan, np.nan],  # duplicate CCO #1 (NaN)
                    [1.0, np.inf, 0.0, 0.0],  # duplicate CCO #2 (Inf, ok=1 in CSV)
                    [3.0, 4.0, 0.0, 0.0],  # duplicate CCO #3 (first finite!)
                    [9.0, 9.0, 9.0, 9.0],  # duplicate CCO #4 (later finite, must not win)
                    [5.0, 12.0, 0.0, 0.0],  # CCC
                ],
                dtype=np.float64,  # verify conversion to float32 copy
            )
            np.save(out_dir / "dup_lib.npy", raw)
            (out_dir / "dup_lib_index.csv").write_text(
                "index,name,smiles,ok\n"
                "0,Eth0,CCO,0\n"
                "1,Eth1,CCO,1\n"
                "2,Eth2,CCO,1\n"
                "3,Eth3,CCO,1\n"
                "4,Pro,CCC,1\n",
                encoding="utf-8",
            )

            lib_smiles = ["CCO", "CCO", "CCO", "CCO", "CCC"]
            valid_mask = [False, True, True, True, True]
            orig_smiles = list(lib_smiles)
            orig_mask = list(valid_mask)

            opened_mmaps: list[object] = []
            real_np_load = np.load

            def _tracking_load(*args, **kwargs):
                self.assertEqual(kwargs.get("mmap_mode"), "r")
                self.assertIs(kwargs.get("allow_pickle"), False)
                arr = real_np_load(*args, **kwargs)
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    opened_mmaps.append(mm)
                return arr

            with (
                mock.patch.object(sim, "load_matrix", side_effect=AssertionError("must not call load_matrix")),
                mock.patch.object(sim, "read_library_index_with_ok", side_effect=AssertionError("must not re-read CSV")),
                mock.patch.object(np, "load", side_effect=_tracking_load),
            ):
                info = sim.load_raw_library_embeddings(
                    out_dir,
                    "dup_lib",
                    [" CCO ", "CCC", "O=C=O"],
                    lib_smiles=lib_smiles,
                    valid_mask=valid_mask,
                )

            # Cached inputs must not be mutated.
            self.assertEqual(lib_smiles, orig_smiles)
            self.assertEqual(valid_mask, orig_mask)
            # Mmap handle must be closed deterministically.
            self.assertTrue(opened_mmaps, "expected an underlying mmap handle")
            for mm in opened_mmaps:
                self.assertTrue(mm.closed, "mmap handle was not closed")
            # Returned vectors are independent float32 copies and match first finite duplicate row.
            self.assertEqual(info["matched"], 2)
            self.assertEqual(info["unmatched"], 1)
            self.assertEqual(info["invalid_hits"], 0)
            self.assertEqual(info["unmatched_smiles"], ["O=C=O"])
            self.assertEqual(info["embeddings"][" CCO "].dtype, np.float32)
            self.assertEqual(info["embeddings"]["CCO"].dtype, np.float32)
            np.testing.assert_allclose(info["embeddings"][" CCO "], [3.0, 4.0, 0.0, 0.0])
            np.testing.assert_allclose(info["embeddings"]["CCO"], [3.0, 4.0, 0.0, 0.0])
            np.testing.assert_allclose(info["embeddings"]["CCC"], [5.0, 12.0, 0.0, 0.0])

    def test_load_raw_library_embeddings_zero_matches_checks_chunked_finiteness(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            # Valid library with zero matching queries succeeds without calling load_matrix.
            valid_raw = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
            np.save(out_dir / "valid_lib.npy", valid_raw)
            (out_dir / "valid_lib_index.csv").write_text(
                "index,name,smiles,ok\n0,A,CCO,1\n1,B,CCC,1\n",
                encoding="utf-8",
            )
            with mock.patch.object(sim, "load_matrix", side_effect=AssertionError("must not call load_matrix")):
                info = sim.load_raw_library_embeddings(out_dir, "valid_lib", ["O=C=O"])
            self.assertEqual(info["matched"], 0)
            self.assertEqual(info["unmatched"], 1)
            self.assertEqual(info["unmatched_smiles"], ["O=C=O"])

            # All-NaN library still raises LibraryError even when CSV ok=1 and zero queries match.
            nan_raw = np.full((2, 4), np.nan, dtype=np.float32)
            np.save(out_dir / "all_nan.npy", nan_raw)
            (out_dir / "all_nan_index.csv").write_text(
                "index,name,smiles,ok\n0,A,CCO,1\n1,B,CCC,1\n",
                encoding="utf-8",
            )
            with self.assertRaises(sim.LibraryError):
                sim.load_raw_library_embeddings(
                    out_dir,
                    "all_nan",
                    ["O=C=O"],
                    lib_smiles=["CCO", "CCC"],
                    valid_mask=[True, True],
                )

            # All-Inf library also raises LibraryError when zero queries match.
            inf_raw = np.full((2, 4), np.inf, dtype=np.float32)
            np.save(out_dir / "all_inf.npy", inf_raw)
            (out_dir / "all_inf_index.csv").write_text(
                "index,name,smiles,ok\n0,A,CCO,1\n1,B,CCC,1\n",
                encoding="utf-8",
            )
            with self.assertRaises(sim.LibraryError):
                sim.load_raw_library_embeddings(out_dir, "all_inf", ["O=C=O"])

    def test_load_raw_library_embeddings_memory_scales_with_matched_queries(self):
        import tracemalloc
        import numpy as np

        n_rows, dim = 20_000, 2048
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            npy_path = out_dir / "big_lib.npy"
            csv_path = out_dir / "big_lib_index.csv"

            # Write a 20,000 x 2,048 float32 matrix (~156 MiB) using a memmap so test setup stays fast.
            mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float32, shape=(n_rows, dim))
            mm[:] = 1.0
            for idx in range(0, n_rows, 400):
                mm[idx, 0] = float(idx)
            mm.flush()
            del mm

            lib_smiles = [f"C{'C' * (i % 8)}O_{i}" for i in range(n_rows)]
            valid_mask = [True] * n_rows
            csv_path.write_text("index,name,smiles,ok\n", encoding="utf-8")  # unused when lib_smiles is provided
            queries = [lib_smiles[i] for i in range(0, n_rows, 400)]  # 50 queries

            tracemalloc.start()
            try:
                info = sim.load_raw_library_embeddings_from_paths(
                    npy_path,
                    csv_path,
                    queries,
                    stem="big_lib",
                    lib_smiles=lib_smiles,
                    valid_mask=valid_mask,
                )
                _cur, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertEqual(info["matched"], 50)
            self.assertEqual(info["dim"], dim)
            self.assertEqual(info["library_rows"], n_rows)
            self.assertAlmostEqual(float(info["embeddings"][queries[3]][0]), 1200.0, places=5)
            # Peak traced allocation must scale with 50 matched rows (< 10 MiB), not 156 MiB full matrix.
            self.assertLess(peak_bytes, 10 * 1024 * 1024)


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

        def _fake_load_raw(_out_dir, stem, query_smiles, *, lib_smiles=None, valid_mask=None):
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
            match_res = asyncio.run(srv.match_library("saved_lib", srv.LibraryMatchRequest(smiles=["CCO", "CCC", "CCCC"])))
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

    @staticmethod
    def _write_minimal_library(
        outputs_dir: Path,
        stem: str,
        rows: list[tuple[str, str, int]],
        *,
        dim: int = 2048,
        mtime: float | None = None,
        npy_rows: int | None = None,
    ) -> None:
        import os

        n_rows = len(rows) if npy_rows is None else npy_rows
        header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n_rows}, {dim}), }}"
        pad_len = (16 - ((10 + len(header) + 1) % 16)) % 16
        header_bytes = (header + (" " * pad_len) + "\n").encode("latin1")
        npy_path = outputs_dir / f"{stem}.npy"
        npy_path.write_bytes(b"\x93NUMPY\x01\x00" + len(header_bytes).to_bytes(2, "little") + header_bytes)
        csv_lines = ["index,name,smiles,ok"]
        for i, (name, smi, ok) in enumerate(rows):
            csv_lines.append(f"{i},{name},{smi},{ok}")
        csv_path = outputs_dir / f"{stem}_index.csv"
        csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        if mtime is not None:
            os.utime(npy_path, (mtime, mtime))
            os.utime(csv_path, (mtime, mtime))

    def test_best_match_library_ranks_coverage_breaks_ties_by_mtime_and_skips_broken(self):
        srv = self.server
        srv._library_index_cache.clear()
        srv._library_cache.clear()
        sim._DESCRIBE_CACHE.clear()

        now = time.time()
        # Partial library (1/3 matched)
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "partial_lib",
            [("Ethanol", "CCO", 1), ("Other", "CCCl", 1)],
            mtime=now - 10,
        )
        # Older tie library (2/3 matched)
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "older_tie_lib",
            [("Ethanol", "CCO", 1), ("Propane", "CCC", 1), ("Bad", "CCCC", 0)],
            mtime=now - 300,
        )
        # Newer tie library (2/3 matched) -> should win tie against older_tie_lib
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "newer_tie_lib",
            [("Ethanol", "CCO", 1), ("Propane", "CCC", 1), ("Other", "CCN", 1)],
            mtime=now - 60,
        )
        # Mismatched/unusable library (npy rows != csv rows) -> skipped without error
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "broken_lib",
            [("Ethanol", "CCO", 1), ("Propane", "CCC", 1), ("Butane", "CCCC", 1)],
            npy_rows=99,
            mtime=now,
        )
        # Library with all rows invalid (ok=0) -> get_library_index raises LibraryError, skipped cleanly
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "all_nan_lib",
            [("Ethanol", "CCO", 0), ("Propane", "CCC", 0)],
            mtime=now - 5,
        )

        with (
            mock.patch.object(srv, "get_library", side_effect=AssertionError("must not load full .npy")),
            mock.patch.object(sim, "load_matrix", side_effect=AssertionError("must not load full .npy")),
        ):
            res = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["CCO", "CCC", "CCCC"])))
            self.assertEqual(res["library"], "newer_tie_lib")
            self.assertEqual(res["matched"], 2)
            self.assertEqual(res["total"], 3)
            self.assertEqual(res["unmatched"], 1)
            self.assertAlmostEqual(res["coverage"], 2 / 3, places=5)
            self.assertFalse(res["truncated"])

            # Zero-match query returns library=None
            no_hit = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["O=C=O"])))
            self.assertIsNone(no_hit["library"])
            self.assertIsNone(no_hit["best"])
            self.assertEqual(no_hit["matched"], 0)
            self.assertEqual(no_hit["unmatched"], 1)

            # Empty query returns immediately
            empty_res = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=[])))
            self.assertIsNone(empty_res["library"])
            self.assertEqual(empty_res["scanned"], 0)

    def test_best_match_library_respects_max_libraries_and_time_budget(self):
        srv = self.server
        srv._library_index_cache.clear()
        srv._library_cache.clear()
        sim._DESCRIBE_CACHE.clear()

        now = time.time()
        for idx in range(4):
            self._write_minimal_library(
                srv.OUTPUTS_DIR,
                f"lib_{idx}",
                [(f"Mol_{idx}", f"C{'C' * idx}O", 1)],
                mtime=now - (4 - idx) * 10,
            )

        with mock.patch.object(srv, "BEST_MATCH_MAX_LIBRARIES", 2):
            res = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["O=C=O"])))
            self.assertEqual(res["scanned"], 2)
            self.assertTrue(res["truncated"])

        # Wall-clock budget stops scan after first library when deadline exceeded
        times = iter([100.0, 102.0, 103.0, 104.0])
        with mock.patch.object(srv.time, "monotonic", side_effect=lambda: next(times, 200.0)):
            res = srv._best_match_library_sync(srv.LibraryMatchRequest(smiles=["O=C=O"]))
            self.assertEqual(res["scanned"], 1)
            self.assertTrue(res["truncated"])

    @unittest.skipUnless(HAS_NUMPY, "needs numpy")
    def test_local_train_and_predict_reuse_warm_library_index_cache_without_rereading_csv(self):
        import numpy as np

        srv = self.server
        srv._library_index_cache.clear()
        srv._library_cache.clear()

        raw = np.array(
            [
                [3.0, 4.0, 0.0, 0.0],
                [5.0, 12.0, 0.0, 0.0],
                [1.0, np.inf, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.save(srv.OUTPUTS_DIR / "cached_lib.npy", raw)
        (srv.OUTPUTS_DIR / "cached_lib_index.csv").write_text(
            "index,name,smiles,ok\n"
            "0,Ethanol,CCO,1\n"
            "1,Propane,CCC,1\n"
            "2,InfMol,CCN,1\n",
            encoding="utf-8",
        )

        # Warm the server index cache via the match endpoint.
        match_res = asyncio.run(srv.match_library("cached_lib", srv.LibraryMatchRequest(smiles=["CCO", "CCC", "CCN"])))
        self.assertEqual(match_res["matched"], 3)
        self.assertIn("cached_lib", srv._library_index_cache)

        transform_calls: list[list[str]] = []
        saved_models: list[object] = []

        class _FakeZAO:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def transform(self, batch):
                transform_calls.append(list(batch))
                return [[float(len(s)), 1.0, 0.0, 0.0] for s in batch]

        class _FakeLearner:
            best_score_ = 0.9

        class _FakeEstimator:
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
                return [float(row[0]) + float(row[1]) for row in X]

        def _fake_save(est, path):
            saved_models.append(est)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"MODEL")
            srv.signature_path_for(path).write_bytes(b"SIG")

        # Now local train and predict must reuse the warm cache (zero CSV re-reads, zero load_matrix).
        with (
            mock.patch.object(srv.sim, "read_library_index", side_effect=AssertionError("must not re-read CSV")),
            mock.patch.object(srv.sim, "read_library_index_with_ok", side_effect=AssertionError("must not re-read CSV")),
            mock.patch.object(srv.sim, "load_matrix", side_effect=AssertionError("must not call load_matrix")),
            mock.patch.object(srv, "ZAOTransformer", _FakeZAO),
            mock.patch.object(srv, "get_windows_transformer", return_value=_FakeZAO()),
            mock.patch.object(srv, "default_features", side_effect=lambda zao, **kw: [("zao", zao)]),
            mock.patch.object(srv, "ZAORegressor", _FakeEstimator),
            mock.patch.object(srv, "save_signed_model", side_effect=_fake_save),
            mock.patch.object(srv, "scaffold_groups", return_value=[0, 1, 2]),
            mock.patch.object(srv, "record_history", return_value=None),
        ):
            train_job_id = srv.start_train(
                srv.TrainRequest(
                    smiles=["CCO", "CCN", "CCCC"],
                    y=[1.0, 2.0, 3.0],
                    cv=2,
                    use_zao=True,
                    model_name="cached_lib_model",
                    library="cached_lib",
                )
            )["job_id"]
            deadline = time.monotonic() + 3.0
            while srv.get_job(train_job_id)["status"] not in ("done", "error") and time.monotonic() < deadline:
                time.sleep(0.02)
            train_final = srv.get_job(train_job_id)
            self.assertEqual(train_final["status"], "done", train_final.get("error"))
            self.assertEqual(train_final["result"]["library_matched"], 1)
            # CCN had ok=1 in CSV but Inf in .npy -> skipped and re-encoded alongside CCCC.
            self.assertEqual(transform_calls, [["CCN", "CCCC"]])

            transform_calls.clear()
            with mock.patch.object(srv, "load_verified_model", return_value=saved_models[0]):
                pred_job_id = srv.start_predict(
                    srv.PredictRequest(
                        model_name="cached_lib_model",
                        smiles=["CCC", "CCN"],
                        library="cached_lib",
                    )
                )["job_id"]
                deadline = time.monotonic() + 3.0
                while srv.get_job(pred_job_id)["status"] not in ("done", "error") and time.monotonic() < deadline:
                    time.sleep(0.02)
                pred_final = srv.get_job(pred_job_id)
                self.assertEqual(pred_final["status"], "done", pred_final.get("error"))
                self.assertEqual(pred_final["result"]["library_matched"], 1)
                self.assertEqual(transform_calls, [["CCN"]])
                # CCC reused [5.0, 12.0, 0.0, 0.0] -> 17.0; CCN fell back -> [3.0, 1.0, 0.0, 0.0] -> 4.0
                self.assertEqual(pred_final["result"]["rows"][0]["prediction"], 17.0)
                self.assertEqual(pred_final["result"]["rows"][1]["prediction"], 4.0)

    def test_best_match_library_reuses_cached_smiles_lookup_across_repeated_calls(self):
        srv = self.server
        srv._library_index_cache.clear()
        srv._library_cache.clear()
        sim._DESCRIBE_CACHE.clear()

        now = time.time()
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "reuse_older_tie",
            [("Ethanol", "CCO", 1), ("Propane", "CCC", 1), ("Invalid", "CCCC", 0)],
            mtime=now - 200,
        )
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "reuse_newer_tie",
            [("Ethanol", "CCO", 1), ("Propane", "CCC", 1), ("Other", "CCN", 1)],
            mtime=now - 50,
        )
        self._write_minimal_library(
            srv.OUTPUTS_DIR,
            "reuse_broken",
            [("Ethanol", "CCO", 1)],
            npy_rows=5,
            mtime=now - 10,
        )

        with mock.patch.object(
            sim,
            "build_library_smiles_lookup",
            wraps=sim.build_library_smiles_lookup,
        ) as build_spy:
            first = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["CCO", "CCC", "CCCC"])))
            self.assertEqual(first["library"], "reuse_newer_tie")
            self.assertEqual(first["matched"], 2)
            self.assertEqual(first["scanned"], 2)
            self.assertFalse(first["truncated"])
            self.assertEqual(build_spy.call_count, 2)

            # Repeated calls with different queries must reuse cached lookups with 0 rebuilds.
            second = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["CCN", "O=C=O"])))
            self.assertEqual(second["library"], "reuse_newer_tie")
            self.assertEqual(second["matched"], 1)
            self.assertEqual(second["scanned"], 2)
            self.assertEqual(build_spy.call_count, 2)

            third = asyncio.run(srv.best_match_library(srv.LibraryMatchRequest(smiles=["CCO", "CCC"])))
            self.assertEqual(third["library"], "reuse_newer_tie")
            self.assertEqual(third["matched"], 2)
            # Early stop at 100% coverage on the newer tie library.
            self.assertEqual(third["scanned"], 1)
            self.assertEqual(build_spy.call_count, 2)

            # Wall-clock budget truncation still works with cached lookups.
            times = iter([100.0, 102.0, 103.0])
            with mock.patch.object(srv.time, "monotonic", side_effect=lambda: next(times, 200.0)):
                truncated = srv._best_match_library_sync(srv.LibraryMatchRequest(smiles=["O=C=O"]))
                self.assertEqual(truncated["scanned"], 1)
                self.assertTrue(truncated["truncated"])
            self.assertEqual(build_spy.call_count, 2)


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

    def test_wsl_run_train_and_predict_reuse_library_via_mmap_without_load_matrix(self):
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
                return np.array([[float(len(s)), 1.0, 0.0, 0.0] for s in batch], dtype=np.float32)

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
                return [float(row[0]) + float(row[1]) for row in X]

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
                out_csv = tmp / "pred.csv"
                npy_path = tmp / "wsl_lib.npy"
                csv_path = tmp / "wsl_lib_index.csv"

                raw = np.array(
                    [
                        [3.0, 4.0, 0.0, 0.0],
                        [1.0, np.inf, 0.0, 0.0],
                    ],
                    dtype=np.float32,
                )
                np.save(npy_path, raw)
                csv_path.write_text(
                    "index,name,smiles,ok\n0,Ethanol,CCO,1\n1,InfMol,CCN,1\n",
                    encoding="utf-8",
                )

                with (
                    mock.patch.object(sim, "load_matrix", side_effect=AssertionError("must not call load_matrix")),
                    mock.patch.object(worker, "ZAOTransformer", _FakeWslZAO),
                    mock.patch.object(worker, "ZAORegressor", _FakeReg),
                    mock.patch.object(worker, "default_features", side_effect=lambda zao, **kw: [("zao", zao)]),
                    mock.patch.object(worker, "save_signed_model", side_effect=lambda est, p: saved_models.append(est)),
                ):
                    train_res = worker.run_train(
                        {
                            "smiles": ["CCO", "CCN", "CCCC"],
                            "y": [1.0, 2.0, 3.0],
                            "task_type": "regression",
                            "use_zao": True,
                            "chunk_size": 2,
                            "model_path": str(model_path),
                            "library": "wsl_lib",
                            "library_npy": str(npy_path),
                            "library_csv": str(csv_path),
                        },
                        log_file,
                    )
                self.assertTrue(train_res["ok"])
                self.assertEqual(train_res["library_matched"], 1)
                self.assertEqual(transform_calls, [["CCN", "CCCC"]])

                transform_calls.clear()
                with (
                    mock.patch.object(sim, "load_matrix", side_effect=AssertionError("must not call load_matrix")),
                    mock.patch.object(worker, "ZAOTransformer", _FakeWslZAO),
                    mock.patch.object(worker, "load_verified_model", return_value=saved_models[0]),
                ):
                    pred_res = worker.run_predict(
                        {
                            "smiles": ["CCO", "CCN"],
                            "names": ["Ethanol", "InfMol"],
                            "model_path": str(model_path),
                            "output_csv": str(out_csv),
                            "library": "wsl_lib",
                            "library_npy": str(npy_path),
                            "library_csv": str(csv_path),
                        },
                        log_file,
                    )
                self.assertTrue(pred_res["ok"])
                self.assertEqual(pred_res["library_matched"], 1)
                self.assertEqual(transform_calls, [["CCN"]])
                self.assertEqual(pred_res["rows"][0]["prediction"], 7.0)
                self.assertEqual(pred_res["rows"][1]["prediction"], 4.0)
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


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class LibraryHandoffAndAutoMatchBrowserTests(unittest.TestCase):
    """Browser E2E tests for Predict library handoffs and Train/Predict auto-match recommendations."""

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
        self.best_match_calls: list[list[str]] = []
        self.match_calls: list[tuple[str, list[str]]] = []
        self.best_match_handler = None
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
                            "stem": "enc_lib_1",
                            "npy_name": "enc_lib_1.npy",
                            "csv_name": "enc_lib_1.csv",
                            "n_molecules": 12,
                            "dim": 2048,
                            "size_kb": 96.0,
                            "mtime": "2026-12-12 12:00:00",
                            "usable": True,
                            "reason": "可用",
                        },
                        {
                            "stem": "search_lib_1",
                            "npy_name": "search_lib_1.npy",
                            "csv_name": "search_lib_1.csv",
                            "n_molecules": 24,
                            "dim": 2048,
                            "size_kb": 192.0,
                            "mtime": "2026-12-11 10:00:00",
                            "usable": True,
                            "reason": "可用",
                        },
                        {
                            "stem": "cluster_lib_1",
                            "npy_name": "cluster_lib_1.npy",
                            "csv_name": "cluster_lib_1.csv",
                            "n_molecules": 30,
                            "dim": 2048,
                            "size_kb": 240.0,
                            "mtime": "2026-12-10 08:00:00",
                            "usable": True,
                            "reason": "可用",
                        },
                    ],
                    "usable_count": 3,
                }),
            )
            return
        if path == "/api/libraries/best-match":
            body = json.loads(route.request.post_data or "{}")
            smiles = body.get("smiles", [])
            self.best_match_calls.append(smiles)
            if self.best_match_handler is not None:
                self.best_match_handler(route, smiles)
                return
            n = len(smiles)
            if n == 0 or smiles == ["NO_MATCH_SMILES"]:
                resp = {"best": None, "library": None, "matched": 0, "total": n, "unmatched": n, "coverage": 0.0, "scanned": 3, "truncated": False}
            else:
                lib = "enc_lib_1" if "CCO" in smiles else "search_lib_1"
                resp = {
                    "best": {"library": lib, "matched": n, "total": n, "unmatched": 0, "coverage": 1.0, "dim": 2048},
                    "library": lib,
                    "matched": n,
                    "total": n,
                    "unmatched": 0,
                    "coverage": 1.0,
                    "dim": 2048,
                    "scanned": 3,
                    "truncated": False,
                }
            route.fulfill(status=200, content_type="application/json", body=json.dumps(resp))
            return
        if path.startswith("/api/libraries/") and path.endswith("/match"):
            stem = path[len("/api/libraries/"):-len("/match")]
            body = json.loads(route.request.post_data or "{}")
            smiles = body.get("smiles", [])
            self.match_calls.append((stem, smiles))
            n = len(smiles)
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"library": stem, "matched": n, "total": n, "unmatched": 0, "invalid_hits": 0, "dim": 2048}),
            )
            return
        if path.startswith("/api/libraries/") and path.endswith("/molecules"):
            stem = path[len("/api/libraries/"):-len("/molecules")]
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "library": stem,
                    "total": 2,
                    "filtered_total": 2,
                    "offset": 0,
                    "limit": 200,
                    "has_more": False,
                    "molecules": [
                        {"index": 0, "name": "Aspirin", "ok": True},
                        {"index": 1, "name": "Caffeine", "ok": True},
                    ],
                }),
            )
            return
        if path == "/api/preflight":
            body = json.loads(route.request.post_data or "{}")
            n = len(body.get("smiles", []))
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "ok": True,
                    "evaluated_rows": n,
                    "eligible_count": n,
                    "total_rows": n,
                    "pass_rate": 100,
                    "cv_feasible": True,
                    "generic_scaffolds": max(1, n),
                    "max_scaffold_pct": 25,
                    "recommended_cv": 5,
                    "failure_breakdown": {},
                    "applicability": {},
                }),
            )
            return
        if path == "/api/presets":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "train_demo_esol": [
                        {"name": "Ethanol", "smiles": "CCO", "logS": -0.5},
                        {"name": "Propane", "smiles": "CCC", "logS": -1.2},
                    ]
                }),
            )
            return
        if path == "/api/encode":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "enc_job_1"}))
            return
        if path == "/api/jobs/enc_job_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "enc_job_1",
                    "status": "done",
                    "result": {
                        "ok": True,
                        "valid_count": 2,
                        "total_count": 2,
                        "dim": 2048,
                        "elapsed_sec": 0.2,
                        "peak_vram_mib": 128,
                        "engine": "windows",
                        "conformer_backend": "rdkit",
                        "output_npy_name": "enc_lib_1.npy",
                        "output_csv_name": "enc_lib_1.csv",
                        "rows": [
                            {"index": 0, "name": "Ethanol", "smiles": "CCO", "ok": True, "preview": [0.1, 0.2]},
                            {"index": 1, "name": "Propane", "smiles": "CCC", "ok": True, "preview": [0.3, 0.4]},
                        ],
                    },
                }),
            )
            return
        if path == "/api/search":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "search_job_1"}))
            return
        if path == "/api/jobs/search_job_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "search_job_1",
                    "status": "done",
                    "result": {
                        "ok": True,
                        "library": "search_lib_1",
                        "library_size": 24,
                        "returned": 2,
                        "top_score": 0.96,
                        "query_label": "Aspirin",
                        "query_is_new": False,
                        "output_csv_name": "search_out.csv",
                        "hits": [
                            {"rank": 1, "index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "score": 0.96},
                            {"rank": 2, "index": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "score": 0.88},
                        ],
                    },
                }),
            )
            return
        if path == "/api/cluster":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "cluster_job_1"}))
            return
        if path == "/api/jobs/cluster_job_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "cluster_job_1",
                    "status": "done",
                    "result": {
                        "ok": True,
                        "library": "cluster_lib_1",
                        "library_size": 30,
                        "n_molecules": 30,
                        "silhouette": 0.42,
                        "k": 1,
                        "n_picked": 1,
                        "projection_method": "pca",
                        "output_csv_name": "cluster_out.csv",
                        "pca": {
                            "points": [{"index": 0, "name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "x": 0.1, "y": 0.2, "c": 0}],
                            "explained_ratio": [0.6, 0.4],
                        },
                        "clusters": [
                            {
                                "id": 0,
                                "size": 30,
                                "share": 1.0,
                                "mean_similarity": 0.85,
                                "representative": {"index": 0, "name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
                            }
                        ],
                        "picked": [
                            {"rank": 1, "index": 0, "name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "cluster": 0}
                        ],
                        "pick_spread": {"min_distance": 0.3, "mean_distance": 0.5},
                    },
                }),
            )
            return
        if path == "/api/history":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "records": [
                        {
                            "job_id": "hist_pred_1",
                            "kind": "predict",
                            "status": "done",
                            "title": "Predict Aspirin",
                            "created_at": "2026-12-12T10:00:00Z",
                            "summary": {"model_name": "esol_solubility_model", "n_molecules": 1},
                            "replay": {
                                "model_name": "esol_solubility_model",
                                "library": "search_lib_1",
                                "names": ["Aspirin"],
                                "smiles": ["CC(=O)Oc1ccccc1C(=O)O"],
                            },
                        }
                    ],
                    "stats": {
                        "total": 1,
                        "by_status": {"done": 1, "error": 0, "cancelled": 0},
                        "by_kind": {"predict": 1},
                    },
                }),
            )
            return
        if path == "/api/history/hist_pred_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "hist_pred_1",
                    "kind": "predict",
                    "status": "done",
                    "replay": {
                        "model_name": "esol_solubility_model",
                        "library": "search_lib_1",
                        "names": ["Aspirin"],
                        "smiles": ["CC(=O)Oc1ccccc1C(=O)O"],
                    },
                }),
            )
            return
        route.fulfill(status=200, content_type="application/json", body="{}")

    def test_handoffs_from_encode_search_cluster_cards_and_history_select_library(self):
        # 1. Encode -> Send to Predict
        self.page.fill("#encode-smiles-input", "Ethanol,CCO\nPropane,CCC")
        self.page.click("#btn-run-encode")
        expect(self.page.locator("#encode-results")).to_be_visible()
        self.page.click("#btn-encode-select-all")
        self.page.click("#btn-encode-to-predict")
        expect(self.page.locator("#pred-library-select")).to_have_value("enc_lib_1")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("2/2 SMILES matched")

        # 2. Search hits -> Send to Predict & molecule card Predict button
        self.page.click("#tab-btn-search")
        expect(self.page.locator("#search-library option[value='search_lib_1']")).to_have_count(1)
        self.page.select_option("#search-library", "search_lib_1")
        self.page.click("#btn-run-search")
        expect(self.page.locator("#search-results")).to_be_visible()
        self.page.click("#btn-search-select-all")
        self.page.click("#btn-search-to-predict")
        expect(self.page.locator("#pred-library-select")).to_have_value("search_lib_1")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("2/2 SMILES matched")

        # Reset dropdown to verify molecule card action also sets library
        self.page.select_option("#pred-library-select", "")
        self.page.click("#tab-btn-search")
        self.page.locator("#search-hit-grid [data-card-action='predict']").first.click()
        expect(self.page.locator("#pred-library-select")).to_have_value("search_lib_1")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("1/1 SMILES matched")

        # 3. Cluster picks & cluster rep card -> Predict
        self.page.click("#tab-btn-cluster")
        expect(self.page.locator("#cluster-library option[value='cluster_lib_1']")).to_have_count(1)
        self.page.select_option("#cluster-library", "cluster_lib_1")
        self.page.click("#btn-run-cluster")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        self.page.click("#btn-cluster-select-all")
        self.page.click("#btn-cluster-to-predict")
        expect(self.page.locator("#pred-library-select")).to_have_value("cluster_lib_1")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("1/1 SMILES matched")

        self.page.select_option("#pred-library-select", "")
        self.page.click("#tab-btn-cluster")
        self.page.locator("#cluster-list [data-card-action='predict']").first.click()
        expect(self.page.locator("#pred-library-select")).to_have_value("cluster_lib_1")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("1/1 SMILES matched")

        # 4. Predict history replay -> restores #pred-library-select via handoffToPanel
        self.page.select_option("#pred-library-select", "")
        self.page.click("#tab-btn-history")
        history_item = self.page.locator(".history-item[data-id='hist_pred_1']")
        expect(history_item).to_be_visible()
        history_item.locator("summary").click()
        self.page.click("[data-replay-load='hist_pred_1']")
        expect(self.page.locator("#pred-library-select")).to_have_value("search_lib_1")
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("1/1 SMILES matched")

    def test_auto_match_recommendations_apply_dismiss_manual_lock_and_zao_toggle(self):
        self.page.click("#tab-btn-train")
        expect(self.page.locator("#tr-library-select option[value='enc_lib_1']")).to_have_count(1)

        # Train: load ESOL demo with empty library selector -> auto-match suggests enc_lib_1
        self.page.click("#btn-load-esol-demo")
        expect(self.page.locator("#train-lib-rec-bar")).to_be_visible()
        expect(self.page.locator("#train-lib-rec-summary")).to_contain_text("enc_lib_1.npy")

        # Unchecking #tr-use-zao hides the Train library suggestion
        self.page.uncheck("#tr-use-zao")
        expect(self.page.locator("#train-lib-rec-bar")).to_be_hidden()
        self.page.check("#tr-use-zao")
        expect(self.page.locator("#train-lib-rec-bar")).to_be_visible()

        # Apply selects enc_lib_1, hides suggestion bar, and updates match status badge
        self.page.click("#btn-apply-train-lib-rec")
        expect(self.page.locator("#tr-library-select")).to_have_value("enc_lib_1")
        expect(self.page.locator("#train-lib-rec-bar")).to_be_hidden()
        expect(self.page.locator("#tr-library-match-status")).to_contain_text("2/2 SMILES matched")

        # Manually clearing #tr-library-select locks choice for current input set (no re-suggestion)
        calls_before = len(self.best_match_calls)
        self.page.select_option("#tr-library-select", "")
        self.page.wait_for_timeout(350)
        expect(self.page.locator("#train-lib-rec-bar")).to_be_hidden()
        self.assertEqual(len(self.best_match_calls), calls_before)

        # Predict: pasting SMILES with empty library selector triggers best-match after debounce
        self.page.fill("#pred-smiles-input", "Ethanol,CCO")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_visible()
        expect(self.page.locator("#predict-lib-rec-summary")).to_contain_text("enc_lib_1.npy")

        # Dismiss hides suggestion for current input set
        self.page.click("#btn-dismiss-predict-lib-rec")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_hidden()

        # Changing Predict SMILES unlocks and surfaces suggestion for new input set
        self.page.fill("#pred-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_visible()
        expect(self.page.locator("#predict-lib-rec-summary")).to_contain_text("search_lib_1.npy")

        # Apply selects search_lib_1 and refreshes match badge
        self.page.click("#btn-apply-predict-lib-rec")
        expect(self.page.locator("#pred-library-select")).to_have_value("search_lib_1")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_hidden()
        expect(self.page.locator("#pred-library-match-status")).to_contain_text("1/1 SMILES matched")

        saved = self.page.evaluate("JSON.parse(localStorage.getItem('zao-workbench-state')).fields")
        self.assertEqual(saved["pred-library-select"], "search_lib_1")
        # Manually clearing #pred-library-select locks choice until input changes
        calls_before = len(self.best_match_calls)
        self.page.select_option("#pred-library-select", "")
        self.page.wait_for_timeout(350)
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_hidden()
        self.assertEqual(len(self.best_match_calls), calls_before)

    def test_stale_best_match_response_does_not_overwrite_newer_predict_input(self):
        self.page.click("#tab-btn-train")
        expect(self.page.locator("#pred-library-select option[value='enc_lib_1']")).to_have_count(1)

        held_routes: list[tuple[object, list[str]]] = []

        def custom_handler(route, smiles):
            if smiles == ["CCO"]:
                held_routes.append((route, smiles))
                return
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "best": {"library": "search_lib_1", "matched": 1, "total": 1, "unmatched": 0, "coverage": 1.0, "dim": 2048},
                    "library": "search_lib_1",
                    "matched": 1,
                    "total": 1,
                    "unmatched": 0,
                    "coverage": 1.0,
                    "dim": 2048,
                    "scanned": 3,
                    "truncated": False,
                }),
            )

        self.best_match_handler = custom_handler
        self.page.fill("#pred-smiles-input", "Ethanol,CCO")
        deadline = time.monotonic() + 3.0
        while not held_routes and time.monotonic() < deadline:
            self.page.wait_for_timeout(50)
        self.assertEqual(len(held_routes), 1)

        # User edits input before the first request returns
        self.page.fill("#pred-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        expect(self.page.locator("#predict-lib-rec-summary")).to_contain_text("search_lib_1.npy")

        # Now fulfill the stale earlier request with enc_lib_1 -> must NOT overwrite search_lib_1
        stale_route, _ = held_routes.pop(0)
        stale_route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({
                "best": {"library": "enc_lib_1", "matched": 1, "total": 1, "unmatched": 0, "coverage": 1.0, "dim": 2048},
                "library": "enc_lib_1",
                "matched": 1,
                "total": 1,
                "unmatched": 0,
                "coverage": 1.0,
                "dim": 2048,
                "scanned": 3,
                "truncated": False,
            }),
        )
        self.page.wait_for_timeout(200)
        expect(self.page.locator("#predict-lib-rec-summary")).to_contain_text("search_lib_1.npy")


if __name__ == "__main__":
    unittest.main()
