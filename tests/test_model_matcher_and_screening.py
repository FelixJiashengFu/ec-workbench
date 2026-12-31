"""Unit and integration tests for cross-model applicability matching and multi-model screening."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.advisor import assess_predict_applicability, rank_models_for_query
from app.holdout import build_multi_predict_outputs
from app.precomputed_zao import PrecomputedZAOTransformer, replace_transformer_instances

HAS_FASTAPI = all(
    importlib.util.find_spec(m) is not None for m in ("fastapi", "multipart")
)


class AdvisorModelRankingTests(unittest.TestCase):
    def test_assess_predict_applicability_counts_mw_out_of_range(self):
        preflight = {"evaluated_rows": 3, "eligible_count": 3, "failure_breakdown": {}}
        meta = {
            "training_scaffolds": ["c1ccccc1", "C1CCCCC1"],
            "mw_min": 150.0,
            "mw_max": 450.0,
        }
        res = assess_predict_applicability(
            preflight,
            model_meta=meta,
            query_scaffolds=["c1ccccc1", "c1ccncc1", "C1CCCCC1"],
            query_mws=[180.0, 220.0, 520.0],
        )
        self.assertTrue(res["has_domain_meta"])
        self.assertEqual(res["novel_scaffold_molecules"], 1)
        self.assertEqual(res["mw_out_of_range_molecules"], 1)
        self.assertEqual(res["mw_checked_molecules"], 3)
        self.assertIn("novel_scaffolds", res["warnings"])
        self.assertIn("mw_out_of_range", res["warnings"])

    def test_assess_predict_applicability_backward_compatible_without_query_mws(self):
        preflight = {"evaluated_rows": 2, "eligible_count": 2, "failure_breakdown": {}}
        meta = {"training_scaffolds": ["c1ccccc1"], "mw_min": 100.0, "mw_max": 500.0}
        res = assess_predict_applicability(
            preflight,
            model_meta=meta,
            query_scaffolds=["c1ccccc1", "c1ccncc1"],
        )
        self.assertEqual(res["novel_scaffold_molecules"], 1)
        self.assertEqual(res["mw_out_of_range_molecules"], 0)
        self.assertEqual(res["warnings"], ["novel_scaffolds"])

    def test_rank_models_for_query_orders_by_domain_then_cv_and_keeps_unranked(self):
        preflight = {"evaluated_rows": 4, "eligible_count": 4, "failure_breakdown": {}}
        query_scaffolds = ["S1", "S1", "S2", "S3"]
        query_mws = [200.0, 250.0, 300.0, 350.0]

        models_with_meta = [
            (
                {"name": "legacy_no_meta", "task_type": "regression", "engine": "windows", "n_samples": 900},
                {},
            ),
            (
                {"name": "low_fit", "task_type": "regression", "engine": "windows", "n_samples": 500},
                {"training_scaffolds": ["S9"], "mw_min": 100.0, "mw_max": 210.0, "cv_scores": {"r2": 0.95}},
            ),
            (
                {"name": "good_fit_lower_cv", "task_type": "regression", "engine": "windows", "n_samples": 400},
                {"training_scaffolds": ["S1", "S2", "S3"], "mw_min": 150.0, "mw_max": 400.0, "cv_scores": {"r2": 0.80}},
            ),
            (
                {"name": "good_fit_higher_cv", "task_type": "classification", "engine": "windows", "n_samples": 300},
                {"training_scaffolds": ["S1", "S2", "S3"], "mw_min": 150.0, "mw_max": 400.0, "cv_scores": {"roc_auc": 0.91}},
            ),
            (
                {"name": "partial_fit", "task_type": "regression", "engine": "windows", "n_samples": 200},
                {"training_scaffolds": ["S1", "S2"], "mw_min": 150.0, "mw_max": 400.0, "cv_scores": {"r2": 0.88}},
            ),
        ]

        ranked = rank_models_for_query(
            preflight,
            models_with_meta,
            query_scaffolds=query_scaffolds,
            query_mws=query_mws,
            current_model="low_fit",
        )

        names = [m["name"] for m in ranked["models"]]
        self.assertEqual(
            names,
            ["good_fit_higher_cv", "good_fit_lower_cv", "partial_fit", "low_fit", "legacy_no_meta"],
        )
        self.assertEqual(ranked["best"]["name"], "good_fit_higher_cv")
        self.assertTrue(ranked["has_better_recommendation"])
        self.assertEqual(ranked["ranked_count"], 4)
        self.assertEqual(ranked["unranked_count"], 1)

        unranked = ranked["models"][-1]
        self.assertEqual(unranked["compatibility"], "unranked")
        self.assertIsNone(unranked["rank"])
        self.assertFalse(unranked["has_domain_meta"])

        top = ranked["models"][0]
        self.assertEqual(top["compatibility"], "high")
        self.assertEqual(top["applicability_score"], 1.0)
        self.assertEqual(top["novel_scaffold_molecules"], 0)
        self.assertEqual(top["mw_out_of_range_molecules"], 0)


class PrecomputedSharedCacheTests(unittest.TestCase):
    def test_cache_fallback_reuses_embeddings_across_isolated_models(self):
        class DummyZAO:
            def __init__(self):
                self.calls = 0

            def transform(self, smiles):
                self.calls += 1
                return [[float(len(s)), 1.0, 2.0, 3.0] for s in smiles]

        shared_embeddings: dict[str, list[float]] = {}
        fb1 = DummyZAO()
        fb2 = DummyZAO()
        t1 = PrecomputedZAOTransformer(embeddings=shared_embeddings, dim=4, fallback=fb1, cache_fallback=True)
        t2 = PrecomputedZAOTransformer(embeddings=shared_embeddings, dim=4, fallback=fb2, cache_fallback=True)

        out1 = t1.transform(["CCO", "c1ccccc1"])
        out2 = t2.transform(["CCO", "c1ccccc1"])

        self.assertEqual(fb1.calls, 1)
        self.assertEqual(fb2.calls, 0, "Second model must reuse cached embeddings without recomputing")
        self.assertEqual(len(out1), 2)
        self.assertEqual(len(out2), 2)
        self.assertEqual(list(out1[0]), list(out2[0]))


class MultiPredictOutputsTests(unittest.TestCase):
    def test_build_multi_predict_outputs_writes_merged_csv_and_molecule_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "merged.csv"
            names = ["Aspirin", "=EvilName"]
            smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CCO"]
            model_results = [
                {
                    "name": "sol_rf",
                    "preds": [-2.15, -0.35],
                    "probabilities": None,
                    "task_type": "regression",
                    "engine": "windows",
                    "model_meta": None,
                    "applicability": [
                        {"applicability": "in_domain", "novel_scaffold": False},
                        {"applicability": "novel_scaffold", "novel_scaffold": True},
                    ],
                    "elapsed_sec": 0.42,
                },
                {
                    "name": "tox_clf",
                    "preds": [1, 0],
                    "probabilities": [0.8765, 0.1234],
                    "task_type": "classification",
                    "engine": "windows",
                    "model_meta": None,
                    "applicability": [
                        {"applicability": "in_domain", "novel_scaffold": False},
                        {"applicability": "mw_out_of_range", "novel_scaffold": False},
                    ],
                    "elapsed_sec": 0.31,
                },
            ]

            merged = build_multi_predict_outputs(names, smiles, model_results, out_csv)

            self.assertEqual(len(merged["rows"]), 2)
            self.assertEqual(len(merged["models"]), 2)
            self.assertTrue(merged["models"][1]["has_probabilities"])
            self.assertFalse(merged["rows"][0]["any_warning"])
            self.assertEqual(merged["rows"][0]["worst_applicability"], "in_domain")
            self.assertTrue(merged["rows"][1]["any_warning"])
            self.assertEqual(merged["rows"][1]["worst_applicability"], "mw_out_of_range")
            self.assertEqual(merged["rows"][0]["predictions"]["tox_clf"]["probability"], 0.8765)

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                csv_rows = list(csv.reader(f))
            self.assertEqual(
                csv_rows[0],
                [
                    "name",
                    "smiles",
                    "sol_rf_prediction",
                    "sol_rf_applicability",
                    "tox_clf_prediction",
                    "tox_clf_probability",
                    "tox_clf_applicability",
                ],
            )
            self.assertEqual(csv_rows[1][0], "Aspirin")
            self.assertEqual(csv_rows[1][5], "0.8765")
            # Formula-injection protection preserved
            self.assertTrue(csv_rows[2][0].startswith("'="))


@unittest.skipUnless(HAS_FASTAPI, "needs fastapi and python-multipart")
class ServerModelMatcherAndBatchScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev_modules = set(sys.modules.keys())
        from tests.test_server_limits import _install_minimal_stubs

        _install_minimal_stubs()
        import app.server as srv

        cls.srv = srv

    @classmethod
    def tearDownClass(cls):
        for name in list(sys.modules.keys()):
            if name not in cls._prev_modules and (
                name == "app.server"
                or name in ("rdkit", "torch", "numpy", "joblib", "sklearn", "zao")
                or name.startswith(("rdkit.", "torch.", "numpy.", "sklearn.", "zao."))
            ):
                sys.modules.pop(name, None)

    def _wait_job(self, job_id: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            payload = self.srv._job_public_payload(job_id)
            if payload and payload["status"] in ("done", "error", "cancelled"):
                return payload
            time.sleep(0.02)
        self.fail(f"Job {job_id} did not finish within {timeout}s")

    def test_best_match_models_never_loads_joblib_weights(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()
            (models_dir / "model_good.joblib").write_bytes(b"NOT_A_PICKLE")
            (models_dir / "model_good.meta.json").write_text(
                json.dumps(
                    {
                        "engine": "windows",
                        "task_type": "regression",
                        "n_samples": 120,
                        "training_scaffolds": ["S1", "S2"],
                        "mw_min": 100.0,
                        "mw_max": 400.0,
                        "cv_scores": {"r2": 0.89},
                    }
                ),
                encoding="utf-8",
            )
            (models_dir / "model_unranked.joblib").write_bytes(b"NOT_A_PICKLE")

            req = self.srv.ModelMatchRequest(smiles=["CCO", "c1ccccc1"], current_model="model_unranked")
            fake_audit = {
                "evaluated_rows": 2,
                "eligible_count": 2,
                "failure_breakdown": {},
                "gen_groups": ["S1", "S2"],
                "sampled": False,
            }
            with (
                mock.patch.object(self.srv, "MODELS_DIR", models_dir),
                mock.patch.object(self.srv, "audit_dataset", return_value=fake_audit),
                mock.patch.object(
                    self.srv,
                    "_compute_applicability_features",
                    return_value=({"CCO": 46.07, "c1ccccc1": 78.11}, {}),
                ),
                mock.patch.object(
                    self.srv,
                    "load_verified_model",
                    side_effect=AssertionError("Must never load .joblib during matching"),
                ),
            ):
                res = self.srv._best_match_models_sync(req)

            self.assertEqual(res["total_models"], 2)
            self.assertEqual(res["ranked_count"], 1)
            self.assertEqual(res["unranked_count"], 1)
            self.assertEqual(res["models"][0]["name"], "model_good")
            self.assertEqual(res["models"][1]["name"], "model_unranked")
            self.assertEqual(res["models"][1]["compatibility"], "unranked")

    def test_multi_predict_enforces_limit_isolates_failures_and_shares_embeddings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            outputs_dir = Path(tmpdir) / "outputs"
            models_dir.mkdir()
            outputs_dir.mkdir()

            for stem in ("m_reg", "m_clf", "m_broken"):
                (models_dir / f"{stem}.joblib").write_bytes(b"stub")
            (models_dir / "m_reg.meta.json").write_text(
                json.dumps({"engine": "windows", "task_type": "regression"}),
                encoding="utf-8",
            )
            (models_dir / "m_clf.meta.json").write_text(
                json.dumps({"engine": "windows", "task_type": "classification"}),
                encoding="utf-8",
            )
            (models_dir / "m_broken.meta.json").write_text(
                json.dumps({"engine": "windows", "task_type": "regression"}),
                encoding="utf-8",
            )

            # Enforce upper limit on models per batch
            with (
                mock.patch.object(self.srv, "MODELS_DIR", models_dir),
                mock.patch.object(self.srv, "MAX_SCREENING_MODELS", 2),
            ):
                too_many = self.srv.MultiPredictRequest.model_construct(
                    model_names=["m_reg", "m_clf", "m_broken"],
                    smiles=["CCO"],
                )
                with self.assertRaises(self.srv.HTTPException) as ctx:
                    self.srv.start_multi_predict(too_many)
                self.assertEqual(ctx.exception.status_code, 400)

            # Shared library lookup once + isolated estimator instances + partial failure isolation
            class FakeZAO(self.srv.ZAOTransformer):
                def __init__(self):
                    self.fallback_calls = 0

                def transform(self, X):
                    self.fallback_calls += 1
                    return [[1.0, 2.0] for _ in X]

            class FakeRegModel:
                def __init__(self):
                    self.transformer = FakeZAO()

                def predict(self, X):
                    self.transformer.transform(X)
                    return [-1.5 for _ in X]

            class FakeClfModel:
                def __init__(self):
                    self.transformer = FakeZAO()

                def predict(self, X):
                    self.transformer.transform(X)
                    return [1 for _ in X]

                def predict_proba(self, X):
                    return [[0.2, 0.8] for _ in X]

            loaded_instances: list[object] = []

            def fake_load(path: Path):
                if path.stem == "m_broken":
                    raise RuntimeError("corrupted weights")
                inst = FakeRegModel() if path.stem == "m_reg" else FakeClfModel()
                loaded_instances.append(inst)
                return inst

            load_lib_mock = mock.Mock(
                return_value={
                    "embeddings": {"CCO": [0.5, 0.5], "c1ccccc1": [0.2, 0.8]},
                    "dim": 2,
                    "matched": 2,
                    "total": 2,
                    "invalid_hits": 0,
                }
            )

            req = self.srv.MultiPredictRequest(
                model_names=["m_reg", "m_clf", "m_broken", "m_missing"],
                smiles=["CCO", "c1ccccc1"],
                names=["Ethanol", "Benzene"],
                library="shared_lib",
            )

            with (
                mock.patch.object(self.srv, "MODELS_DIR", models_dir),
                mock.patch.object(self.srv, "OUTPUTS_DIR", outputs_dir),
                mock.patch.object(self.srv, "load_verified_model", side_effect=fake_load),
                mock.patch.object(self.srv.sim, "resolve_library", return_value=(outputs_dir / "shared_lib.npy", outputs_dir / "shared_lib.csv")),
                mock.patch.object(self.srv, "get_library_index", return_value={"smiles": ["CCO", "c1ccccc1"], "valid_mask": [True, True]}),
                mock.patch.object(self.srv.sim, "load_raw_library_embeddings", load_lib_mock),
                mock.patch.object(self.srv, "record_history"),
            ):
                resp = self.srv.start_multi_predict(req)
                job = self._wait_job(resp["job_id"])

            self.assertEqual(job["status"], "done", job.get("error"))
            result = job["result"]
            self.assertEqual(result["mode"], "multi")
            self.assertEqual(result["completed_models"], ["m_reg", "m_clf"])
            self.assertEqual([f["name"] for f in result["failed_models"]], ["m_broken", "m_missing"])
            # Shared library lookup loaded exactly ONCE across all models
            self.assertEqual(load_lib_mock.call_count, 1)
            # Isolated estimator instances
            self.assertEqual(len(loaded_instances), 2)
            self.assertIsNot(loaded_instances[0], loaded_instances[1])
            # Merged CSV written on disk
            csv_path = outputs_dir / result["output_csv_name"]
            self.assertTrue(csv_path.exists())
            self.assertEqual(len(result["rows"]), 2)
            self.assertEqual(result["rows"][0]["predictions"]["m_reg"]["prediction"], -1.5)
            self.assertEqual(result["rows"][0]["predictions"]["m_clf"]["probability"], 0.8)


if __name__ == "__main__":
    unittest.main()
