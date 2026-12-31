"""Unit and regression tests for job-scoped feature caching and scaffold group reuse."""

from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import model_io  # noqa: E402
from app.train_cache import (  # noqa: E402
    fit_accepts_groups,
    fit_with_optional_groups,
    predict_with_cached_features,
    serialize_scaffold_groups,
)

HAS_FASTAPI = all(importlib.machinery.PathFinder.find_spec(m) is not None for m in ("fastapi", "multipart"))
HAS_REAL_ZAO = importlib.machinery.PathFinder.find_spec("zao") is not None


@contextlib.contextmanager
def _without_zao_stub():
    """Temporarily evict non-package ``zao`` test stubs from ``sys.modules``.

    Earlier test modules (such as ``tests.test_library_api.install_stubs``) replace
    ``sys.modules["zao"]`` with a plain ``types.ModuleType`` stub so HTTP route tests
    can run without GPU weights. Evicting those stub entries for the duration of real
    ``zao`` integration tests lets Python import the installed ``zao`` package cleanly
    while restoring the prior ``sys.modules`` state afterward.
    """
    root = sys.modules.get("zao")
    is_stub = root is not None and (
        getattr(root, "_IS_TEST_STUB", False) or getattr(root, "__spec__", None) is None
    )
    if not is_stub:
        yield
        return

    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "zao" or name.startswith("zao.")
    }
    try:
        yield
    finally:
        for name in list(sys.modules):
            if name == "zao" or name.startswith("zao."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def _install_minimal_stubs() -> dict[str, object]:
    """Stub absent heavy ML/chem packages without overwriting installed ones.

    Returns a snapshot of sys.modules keys added/replaced so tearDownClass can
    restore sys.modules cleanly and avoid contaminating other test suites.
    """
    added: dict[str, object] = {}

    def _ensure_mod(name: str, attrs: dict | None = None) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        added[name] = None
        return mod

    def _needs_stub(pkg: str) -> bool:
        return pkg not in sys.modules and importlib.machinery.PathFinder.find_spec(pkg) is None

    if _needs_stub("joblib"):
        _ensure_mod("joblib", {"load": lambda *a, **k: None, "dump": lambda *a, **k: None})

    if _needs_stub("numpy"):
        _ensure_mod(
            "numpy",
            {
                "ndarray": object,
                "floating": float,
                "nan": float("nan"),
                "array": lambda vals, dtype=None: list(vals),
            },
        )

    if _needs_stub("torch"):
        _ensure_mod(
            "torch",
            {
                "__version__": "0.0-stub",
                "Tensor": type("Tensor", (), {}),
                "version": types.SimpleNamespace(cuda=None),
                "cuda": types.SimpleNamespace(
                    is_available=lambda: False,
                    reset_peak_memory_stats=lambda: None,
                    max_memory_allocated=lambda: 0,
                    empty_cache=lambda: None,
                ),
                "backends": types.SimpleNamespace(
                    mps=types.SimpleNamespace(is_available=lambda: False)
                ),
            },
        )

    if _needs_stub("rdkit"):
        chem = _ensure_mod("rdkit.Chem", {"MolFromSmiles": lambda s: None})
        _ensure_mod("rdkit.Chem.AllChem")
        _ensure_mod("rdkit.Chem.Descriptors")
        _ensure_mod("rdkit.Chem.rdMolDescriptors")
        draw = _ensure_mod("rdkit.Chem.Draw", {"rdMolDraw2D": types.SimpleNamespace()})
        chem.AllChem = sys.modules["rdkit.Chem.AllChem"]
        chem.Descriptors = sys.modules["rdkit.Chem.Descriptors"]
        chem.rdMolDescriptors = sys.modules["rdkit.Chem.rdMolDescriptors"]
        chem.Draw = draw
        _ensure_mod("rdkit", {"Chem": chem})

    if _needs_stub("sklearn"):
        _ensure_mod("sklearn")
        _ensure_mod(
            "sklearn.metrics",
            {
                "accuracy_score": lambda *a, **k: 1.0,
                "f1_score": lambda *a, **k: 1.0,
                "mean_absolute_error": lambda *a, **k: 0.0,
                "r2_score": lambda *a, **k: 1.0,
                "root_mean_squared_error": lambda *a, **k: 0.0,
            },
        )
        _ensure_mod(
            "sklearn.model_selection",
            {"GroupKFold": object, "GroupShuffleSplit": object},
        )

    if _needs_stub("zao"):
        _ensure_mod(
            "zao",
            {
                "__version__": "0.0-stub",
                "ZAOClassifier": object,
                "ZAORegressor": object,
                "ZAOTransformer": object,
                "scaffold_groups": lambda smiles, **kw: [f"scaf_{i}" for i in range(len(smiles))],
            },
        )
        _ensure_mod("zao.predictors")
        _ensure_mod("zao.predictors.estimator", {"default_features": lambda *a, **k: []})
        _ensure_mod("zao.preprocess")
        _ensure_mod("zao.preprocess.standardize", {"standardize_smiles": lambda s: s})

    return added


def _make_recording_estimator_class(records: list[dict]):
    """Build a fake estimator class that records cache_dir, groups, and save state."""

    class RecordingEstimator:
        def __init__(self, **kwargs):
            self.init_kwargs = dict(kwargs)
            self.cache_dir = kwargs.get("cache_dir")
            self.cache_dir_exists_at_fit = False
            self.fit_smiles = None
            self.fit_y = None
            self.fit_groups = None
            self.predict_calls = 0
            self.blocks_ = {"kernel": ["ecfp"], "trees": ["ecfp"]}
            self.model_ = types.SimpleNamespace(
                estimators=[("kernel", None), ("trees", None)],
                estimators_=[
                    types.SimpleNamespace(best_score_=0.85),
                    types.SimpleNamespace(best_score_=0.82),
                ],
            )
            records.append({"estimator": self})

        def fit(self, smiles, y, groups=None):
            self.fit_smiles = list(smiles)
            self.fit_y = list(y)
            self.fit_groups = list(groups) if groups is not None else None
            self.cache_dir_exists_at_fit = bool(self.cache_dir and Path(self.cache_dir).is_dir())
            return self

        def predict(self, smiles):
            self.predict_calls += 1
            return list(self.fit_y)

    return RecordingEstimator


class TrainCacheHelperTests(unittest.TestCase):
    def test_serialize_scaffold_groups_handles_scalars_and_strings(self):
        class _Scalar:
            def __init__(self, val):
                self._val = val

            def item(self):
                return self._val

        raw = [_Scalar("c1ccccc1"), _Scalar(""), "C1CCCCC1"]
        serialized = serialize_scaffold_groups(raw)
        self.assertEqual(serialized, ["c1ccccc1", "", "C1CCCCC1"])
        # Must be JSON-serializable without custom encoders.
        self.assertEqual(json.loads(json.dumps(serialized)), serialized)

    def test_fit_accepts_groups_detects_supported_signatures(self):
        class _TwoArg:
            def fit(self, smiles, y):
                return (smiles, y)

        class _ExplicitGroups:
            def fit(self, smiles, y, groups=None):
                return (smiles, y, groups)

        class _Kwargs:
            def fit(self, smiles, y, **kwargs):
                return (smiles, y, kwargs.get("groups"))

        self.assertFalse(fit_accepts_groups(_TwoArg().fit))
        self.assertTrue(fit_accepts_groups(_ExplicitGroups().fit))
        self.assertTrue(fit_accepts_groups(_Kwargs().fit))

        self.assertEqual(
            fit_with_optional_groups(_TwoArg(), ["CCO"], [1.0], ["g0"]),
            (["CCO"], [1.0]),
        )
        self.assertEqual(
            fit_with_optional_groups(_ExplicitGroups(), ["CCO"], [1.0], ["g0"]),
            (["CCO"], [1.0], ["g0"]),
        )
        self.assertEqual(
            fit_with_optional_groups(_Kwargs(), ["CCO"], [1.0], ["g0"]),
            (["CCO"], [1.0], ["g0"]),
        )

    def test_predict_with_cached_features_falls_back_cleanly_for_stubs(self):
        class _StubEst:
            def __init__(self):
                self.cache_dir = None
                self.called_with = None

            def predict(self, smiles):
                self.called_with = list(smiles)
                return [1.0 for _ in smiles]

        est = _StubEst()
        out = predict_with_cached_features(est, ["CCO", "c1ccccc1"])
        self.assertEqual(out, [1.0, 1.0])
        self.assertEqual(est.called_with, ["CCO", "c1ccccc1"])


class WslWorkerTrainCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._added_modules = _install_minimal_stubs()
        cls._had_wsl_worker = "app.wsl_worker" in sys.modules
        cls.wsl_worker = importlib.import_module("app.wsl_worker")

    @classmethod
    def tearDownClass(cls):
        if not cls._had_wsl_worker:
            sys.modules.pop("app.wsl_worker", None)
        for name in cls._added_modules:
            sys.modules.pop(name, None)

    def _run_worker_train(self, task_type: str, y_vals: list, include_groups: bool = True):
        records: list[dict] = []
        est_cls = _make_recording_estimator_class(records)
        saved_cache_dirs: list[object] = []

        def fake_save_signed_model(obj, path, **kwargs):
            saved_cache_dirs.append(getattr(obj, "cache_dir", "UNSET"))
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(b"signed-model")
            model_io.signature_path_for(Path(path)).write_text("0" * 64 + "\n", encoding="utf-8")
            return "0" * 64

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            model_path = tmp / "models" / f"wsl_{task_type}.joblib"
            log_file = tmp / "wsl.log"
            req = {
                "task": "train",
                "smiles": ["CCO", "c1ccccc1", "CC(=O)O"],
                "y": y_vals,
                "task_type": task_type,
                "n_trials": 5,
                "seed": 0,
                "cv": 2,
                "use_zao": False,
                "use_mordred": False,
                "model_path": str(model_path),
            }
            if include_groups:
                req["groups"] = ["", "c1ccccc1", ""]

            target_attr = "ZAOClassifier" if task_type == "classification" else "ZAORegressor"
            np_array_patch = (
                mock.patch.object(
                    self.wsl_worker.np,
                    "array",
                    side_effect=lambda vals, dtype=None: list(vals),
                    create=True,
                )
                if not hasattr(self.wsl_worker.np, "array")
                else contextlib.nullcontext()
            )
            with (
                np_array_patch,
                mock.patch.object(self.wsl_worker, target_attr, est_cls),
                mock.patch.object(self.wsl_worker, "default_features", return_value=[]),
                mock.patch.object(self.wsl_worker, "save_signed_model", side_effect=fake_save_signed_model),
            ):
                res = self.wsl_worker.run_train(req, log_file)

        self.assertTrue(res["ok"])
        self.assertEqual(len(records), 1)
        est = records[0]["estimator"]
        self.assertEqual(est.init_kwargs["random_state"], 0)
        self.assertIn("python", res["_runtime_versions"])
        return est, saved_cache_dirs, res

    def test_wsl_worker_regressor_uses_temp_cache_dir_forwards_groups_and_clears_before_save(self):
        est, saved_cache_dirs, _ = self._run_worker_train("regression", [1.0, 2.0, 3.0], include_groups=True)
        passed_cache_dir = est.init_kwargs.get("cache_dir")
        self.assertTrue(passed_cache_dir, "cache_dir must be passed to ZAORegressor")
        self.assertIn("zao-train-cache-", Path(passed_cache_dir).name)
        self.assertTrue(est.cache_dir_exists_at_fit, "cache_dir must exist during fit")
        self.assertFalse(Path(passed_cache_dir).exists(), "TemporaryDirectory must be cleaned up on exit")
        self.assertEqual(est.fit_groups, ["", "c1ccccc1", ""])
        self.assertEqual(saved_cache_dirs, [None], "est.cache_dir must be reset to None before save_signed_model")

    def test_wsl_worker_classifier_uses_temp_cache_dir_forwards_groups_and_clears_before_save(self):
        est, saved_cache_dirs, _ = self._run_worker_train("classification", [0, 1, 0], include_groups=True)
        passed_cache_dir = est.init_kwargs.get("cache_dir")
        self.assertTrue(passed_cache_dir, "cache_dir must be passed to ZAOClassifier")
        self.assertIn("zao-train-cache-", Path(passed_cache_dir).name)
        self.assertTrue(est.cache_dir_exists_at_fit)
        self.assertFalse(Path(passed_cache_dir).exists())
        self.assertEqual(est.fit_groups, ["", "c1ccccc1", ""])
        self.assertEqual(saved_cache_dirs, [None])

    def test_wsl_worker_cleans_up_temp_cache_dir_on_fit_error(self):
        seen_cache_dirs: list[str] = []

        class FailingEstimator:
            def __init__(self, **kwargs):
                seen_cache_dirs.append(kwargs.get("cache_dir"))

            def fit(self, smiles, y, groups=None):
                raise RuntimeError("boom during fit")

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            with (
                mock.patch.object(self.wsl_worker, "ZAORegressor", FailingEstimator),
                mock.patch.object(self.wsl_worker, "default_features", return_value=[]),
            ):
                with self.assertRaisesRegex(RuntimeError, "boom during fit"):
                    self.wsl_worker.run_train(
                        {
                            "task": "train",
                            "smiles": ["CCO", "c1ccccc1"],
                            "y": [1.0, 2.0],
                            "groups": ["g0", "g1"],
                            "task_type": "regression",
                            "use_zao": False,
                            "use_mordred": False,
                            "model_path": str(tmp / "m.joblib"),
                        },
                        tmp / "wsl.log",
                    )

        self.assertEqual(len(seen_cache_dirs), 1)
        self.assertTrue(seen_cache_dirs[0])
        self.assertFalse(Path(seen_cache_dirs[0]).exists(), "TemporaryDirectory must be deleted on error")

    def test_wsl_worker_handles_missing_groups_key_gracefully(self):
        est, saved_cache_dirs, _ = self._run_worker_train("regression", [1.0, 2.0, 3.0], include_groups=False)
        self.assertIsNone(est.fit_groups)
        self.assertEqual(saved_cache_dirs, [None])


@unittest.skipUnless(HAS_FASTAPI, "fastapi and python-multipart are required for server tests")
class ServerTrainCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._added_modules = _install_minimal_stubs()
        cls._had_server = "app.server" in sys.modules
        cls.server = importlib.import_module("app.server")

    @classmethod
    def tearDownClass(cls):
        if not cls._had_server:
            sys.modules.pop("app.server", None)
        for name in cls._added_modules:
            sys.modules.pop(name, None)

    def _wait_job(self, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.server.get_job(job_id)
            if job["status"] in ("done", "error", "cancelled"):
                return job
            time.sleep(0.02)
        self.fail(f"Job {job_id} did not finish within {timeout}s")

    def test_local_train_uses_staging_cache_dir_forwards_groups_and_clears_before_save(self):
        srv = self.server
        for task_type, y_vals in (("regression", [1.0, 2.0, 3.0]), ("classification", [0, 1, 0])):
            with self.subTest(task_type=task_type), tempfile.TemporaryDirectory() as tmp_str:
                tmp = Path(tmp_str)
                models_dir = tmp / "models"
                models_dir.mkdir()
                records: list[dict] = []
                est_cls = _make_recording_estimator_class(records)
                saved_cache_dirs: list[object] = []
                scaffold_calls: list[list[str]] = []

                def fake_scaffold_groups(smiles, **kw):
                    scaffold_calls.append(list(smiles))
                    return ["", "c1ccccc1", "C1CCCCC1"]

                def fake_save_signed_model(obj, path, **kwargs):
                    saved_cache_dirs.append(getattr(obj, "cache_dir", "UNSET"))
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    Path(path).write_bytes(b"signed-model")
                    model_io.signature_path_for(Path(path)).write_text("0" * 64 + "\n", encoding="utf-8")
                    return "0" * 64

                target_attr = "ZAOClassifier" if task_type == "classification" else "ZAORegressor"
                class _Encoder:
                    def transform(self, smiles):
                        return [[1.0] * 2048 for _ in smiles]

                sentinel_tf = _Encoder()
                sentinel_tf.marker = "singleton"
                np_array_patch = (
                    mock.patch.object(
                        srv.np,
                        "array",
                        side_effect=lambda vals, dtype=None: list(vals),
                        create=True,
                    )
                    if not hasattr(srv.np, "array")
                    else contextlib.nullcontext()
                )
                with (
                    np_array_patch,
                    mock.patch.object(srv, "MODELS_DIR", models_dir),
                    mock.patch.object(srv, "scaffold_groups", side_effect=fake_scaffold_groups),
                    mock.patch.object(srv, target_attr, est_cls),
                    mock.patch.object(srv, "default_features", return_value=[]),
                    mock.patch.object(srv, "save_signed_model", side_effect=fake_save_signed_model),
                    mock.patch.object(srv, "_win_transformer", sentinel_tf),
                    mock.patch.object(srv, "get_windows_transformer", return_value=sentinel_tf),
                    mock.patch.object(srv, "record_history"),
                ):
                    req = srv.TrainRequest(
                        engine="windows",
                        smiles=["CCO", "c1ccccc1", "C1CCCCC1"],
                        y=y_vals,
                        task_type=task_type,
                        model_name=f"local_{task_type}",
                        n_trials=5,
                        seed=37,
                        cv=2,
                        use_zao=True,
                        use_mordred=False,
                    )
                    job_id = srv.start_train(req)["job_id"]
                    job = self._wait_job(job_id)

                self.assertEqual(job["status"], "done", job)
                self.assertEqual(len(scaffold_calls), 1, "scaffold_groups must be called only once")
                self.assertEqual(len(records), 1)
                est = records[0]["estimator"]
                self.assertEqual(est.init_kwargs["random_state"], 37)
                self.assertEqual(job["result"]["training_record"]["settings"]["seed"], 37)
                passed_cache_dir = Path(est.init_kwargs["cache_dir"])
                expected_staging = models_dir / ".pending" / job_id
                self.assertEqual(passed_cache_dir, expected_staging / "feature_cache")
                self.assertTrue(est.cache_dir_exists_at_fit)
                self.assertFalse(expected_staging.exists(), "staging_dir and feature_cache must be removed")
                self.assertEqual(est.fit_groups, ["", "c1ccccc1", "C1CCCCC1"])
                self.assertEqual(saved_cache_dirs, [None], "est.cache_dir must be None before save_signed_model")
                # Singleton transformer must not be mutated.
                self.assertEqual(vars(sentinel_tf), {"marker": "singleton"})

    def test_large_train_submission_restores_escaped_labels_and_smiles(self):
        srv = self.server
        size = srv.job_history.MAX_INLINE_REPLAY_ROWS + 1
        req = srv.TrainRequest(
            smiles=["CCO", "c1ccccc1"] * (size // 2) + ["CCO"] * (size % 2),
            y=["=class", "other"] * (size // 2) + ["=class"] * (size % 2),
            cv=2, task_type="classification", use_zao=False,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(srv, "OUTPUTS_DIR", Path(tmp)),
            mock.patch.object(srv, "JOBS_DIR", Path(tmp)),
            mock.patch.object(srv, "scaffold_groups", return_value=[i % 2 for i in range(size)]),
            mock.patch.object(srv, "default_features", side_effect=RuntimeError("stop before fit")),
            mock.patch.object(srv, "_start_job_worker", side_effect=lambda jid, run: run()),
        ):
            job_id = srv.start_train(req)["job_id"]
            rec = srv.get_history_record(job_id, restore_inputs=True)
            self.assertEqual(rec["status"], "error")
            self.assertIn("stop before fit", rec["error"])
            self.assertEqual(rec["replay"]["smiles"], req.smiles)
            self.assertEqual(rec["replay"]["y"], req.y)
            csv_text = (Path(tmp) / rec["replay"]["source_csv"]).read_text(encoding="utf-8")
            self.assertIn("'=class", csv_text)

    def test_wsl2_train_dispatch_forwards_serialized_groups_in_payload(self):
        srv = self.server
        captured_payloads: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            models_dir = tmp / "models"
            models_dir.mkdir()

            def fake_run_wsl_job(job_id, payload, cancel_event=None):
                captured_payloads.append(payload)
                # Ensure payload is JSON-serializable just like real run_wsl_job.
                json.dumps(payload)
                staged_model = models_dir / ".pending" / job_id / "wsl_dispatch.joblib"
                staged_model.parent.mkdir(parents=True, exist_ok=True)
                staged_model.write_bytes(b"wsl-model")
                model_io.signature_path_for(staged_model).write_text("0" * 64 + "\n", encoding="utf-8")
                return {
                    "ok": True,
                    "engine": "wsl2",
                    "task_type": "regression",
                    "model_name": "wsl_dispatch",
                    "n_samples": 3,
                    "cv_scores": {"kernel": 0.9},
                    "blocks": {"kernel": ["zao"]},
                    "metrics": {"r2": 0.9, "rmse": 0.1, "mae": 0.1},
                    "parity": [],
                }

            class _Scalar:
                def __init__(self, v):
                    self._v = v

                def item(self):
                    return self._v

            with (
                mock.patch.object(srv, "IS_WINDOWS", True),
                mock.patch.object(srv, "MODELS_DIR", models_dir),
                mock.patch.object(
                    srv,
                    "scaffold_groups",
                    return_value=[_Scalar(""), _Scalar("c1ccccc1"), _Scalar("C1CCCCC1")],
                ),
                mock.patch.object(srv, "run_wsl_job", side_effect=fake_run_wsl_job),
                mock.patch.object(srv, "to_wsl_path", side_effect=lambda p: str(p)),
                mock.patch.object(srv, "record_history"),
            ):
                req = srv.TrainRequest(
                    engine="wsl2",
                    smiles=["CCO", "c1ccccc1", "C1CCCCC1"],
                    y=[1.0, 2.0, 3.0],
                    task_type="regression",
                    model_name="wsl_dispatch",
                    n_trials=5,
                    seed=123,
                    cv=2,
                    use_zao=False,
                    use_mordred=False,
                )
                job_id = srv.start_train(req)["job_id"]
                job = self._wait_job(job_id)

            self.assertEqual(job["status"], "done", job)
            self.assertEqual(len(captured_payloads), 1)
            self.assertEqual(captured_payloads[0]["seed"], 123)
            self.assertEqual(captured_payloads[0]["groups"], ["", "c1ccccc1", "C1CCCCC1"])
            self.assertIsInstance(captured_payloads[0]["groups"], list)


@unittest.skipUnless(HAS_REAL_ZAO, "real zao package required for cache-hit integration tests")
class RealZaoFeatureCacheIntegrationTests(unittest.TestCase):
    def test_precomputed_block_exposes_columns_to_real_zao_selector(self):
        with _without_zao_stub():
            from sklearn.base import clone
            from sklearn.pipeline import FeatureUnion
            from zao.predictors.estimator import _block_spans
            from app.precomputed_zao import PrecomputedZAOTransformer

            adapter = PrecomputedZAOTransformer({"CCO": [0.5, 0.25, 1.0]}, dim=3)
            features = clone(FeatureUnion([("zao", adapter)]))
            self.assertEqual(features.fit_transform(["CCO"]).shape, (1, 3))
            self.assertEqual(_block_spans(features)[0][2], slice(0, 3))
            self.assertEqual(list(adapter.get_feature_names_out()), ["zao0", "zao1", "zao2"])

    def test_real_zao_regressor_and_classifier_hit_cache_and_round_trip_signed_checkpoint(self):
        with _without_zao_stub():
            self._run_real_zao_cache_integration()

    def _run_real_zao_cache_integration(self):
        import numpy as np
        import zao.predictors.estimator as zao_est
        from zao import ZAOClassifier, ZAORegressor, scaffold_groups
        from zao.predictors.estimator import default_features
        from zao.transformers import MorganTransformer

        smiles = [
            "CCO",
            "c1ccccc1",
            "CC(=O)O",
            "c1ccncc1",
            "c1ccc2ccccc2c1",
            "CC(C)O",
            "c1ccccc1O",
            "CCN",
            "c1ccc(N)cc1",
            "CC(=O)N",
        ]
        groups = serialize_scaffold_groups(scaffold_groups(smiles))

        cases = [
            ("regression", ZAORegressor, [float(i) for i in range(len(smiles))]),
            ("classification", ZAOClassifier, [i % 2 for i in range(len(smiles))]),
        ]

        orig_morgan_transform = MorganTransformer.transform
        orig_est_scaffold = zao_est.scaffold_groups

        for task_name, cls, y in cases:
            with self.subTest(task=task_name):
                morgan_calls: list[int] = []
                inner_scaffold_calls: list[int] = []

                def tracked_morgan(self, X):
                    morgan_calls.append(len(X))
                    return orig_morgan_transform(self, X)

                def tracked_inner_scaffold(X, *a, **kw):
                    inner_scaffold_calls.append(len(X))
                    return orig_est_scaffold(X, *a, **kw)

                with tempfile.TemporaryDirectory() as outer_tmp:
                    key_path = Path(outer_tmp) / "test.key"
                    model_path = Path(outer_tmp) / f"{task_name}.joblib"

                    with (
                        mock.patch.dict(os.environ, {model_io.SIGNING_KEY_ENV: str(key_path)}),
                        mock.patch.object(MorganTransformer, "transform", tracked_morgan),
                        mock.patch.object(zao_est, "scaffold_groups", tracked_inner_scaffold),
                    ):
                        with tempfile.TemporaryDirectory(prefix="zao-train-cache-") as cache_dir:
                            feats = default_features(zao=False, mordred=False, n_jobs=1)
                            est = cls(
                                features=feats,
                                n_trials=5,
                                cv=3,
                                n_jobs=1,
                                random_state=42,
                                cache_dir=cache_dir,
                            )
                            fit_with_optional_groups(est, smiles, y, groups)
                            calls_after_fit = len(morgan_calls)
                            self.assertEqual(
                                inner_scaffold_calls,
                                [],
                                "fit() must not recompute scaffold_groups when groups are forwarded",
                            )
                            pred_cached = predict_with_cached_features(est, smiles)
                            self.assertEqual(
                                len(morgan_calls),
                                calls_after_fit,
                                "predict_with_cached_features must hit cache_dir with 0 extra transforms",
                            )
                            pred_uncached = est.predict(smiles)
                            self.assertTrue(
                                np.array_equal(pred_cached, pred_uncached, equal_nan=True),
                                "Cached in-sample prediction must match uncached est.predict exactly",
                            )
                            est.cache_dir = None

                        # Temp cache_dir is already deleted; checkpoint must save, verify, load, and predict.
                        model_io.save_signed_model(est, model_path)
                        loaded = model_io.load_verified_model(model_path)
                        self.assertIsNone(loaded.cache_dir)
                        pred_after_reload = loaded.predict(["CCO", "c1ccccc1"])
                        self.assertEqual(len(pred_after_reload), 2)


if __name__ == "__main__":
    unittest.main()
