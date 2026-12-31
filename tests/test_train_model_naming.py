"""Tests for smart contextual model naming, backend collision policy, and inline overwrite guard."""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import json
import os
import re
import socketserver
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = (REPO_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
APP_JS = (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
SCHEMAS_PY = (REPO_ROOT / "app" / "schemas.py").read_text(encoding="utf-8")

HAS_HTTP_RUNTIME = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("fastapi", "httpx", "rdkit", "joblib", "sklearn")
)
HAS_PLAYWRIGHT = importlib.util.find_spec("playwright") is not None


class TrainModelNamingStaticTests(unittest.TestCase):
    """Dependency-free static contract tests for model naming and collision guards."""

    def test_train_request_defines_on_conflict_policy(self):
        self.assertIn('on_conflict: Literal["version", "fail", "overwrite"] = "version"', SCHEMAS_PY)

    def test_index_html_has_collision_hint_rec_bar_and_overwrite_guard(self):
        for elem_id in (
            'id="tr-model-name-hint"',
            'id="tr-model-name-hint-text"',
            'id="btn-apply-tr-model-version"',
            'id="train-name-conflict-bar"',
            'id="train-name-conflict-summary"',
            'id="btn-apply-train-name-version"',
            'id="train-overwrite-guard"',
            'id="train-overwrite-guard-text"',
            'id="btn-train-guard-version"',
            'id="btn-train-guard-overwrite"',
            'id="btn-train-guard-cancel"',
        ):
            self.assertIn(elem_id, INDEX_HTML)

    def test_app_js_tracks_dirty_model_name_and_sends_on_conflict(self):
        self.assertIn('bindDirtyTracking("train", ["tr-model-name"', APP_JS)
        self.assertIn("on_conflict: resolvedConflictPolicy", APP_JS)
        self.assertIn('submitTrainJob({ autoRun: true, onConflict: "version" })', APP_JS)


class _DummyLearner:
    def __init__(self, score: float):
        self.best_score_ = score


class _DummyEnsemble:
    def __init__(self):
        self.estimators = [("ridge", None)]
        self.estimators_ = [_DummyLearner(0.87)]


class _DummyEstimator:
    def __init__(self, *args, **kwargs):
        self.blocks_ = ["ecfp4", "rdkit2d"]
        self.cache_dir = kwargs.get("cache_dir")
        self.model_ = _DummyEnsemble()

    def fit(self, X, y, groups=None):
        return self

    def predict(self, X):
        return [float(i) for i in range(len(X))]


@unittest.skipUnless(HAS_HTTP_RUNTIME, "HTTP runtime dependencies not installed")
class TrainModelConflictBackendTests(unittest.TestCase):
    """Backend HTTP tests for POST /api/train on_conflict policies and atomic reservations."""

    def setUp(self):
        from fastapi.testclient import TestClient
        import app.server as srv
        from app.model_io import save_signed_model

        self.srv = srv
        self.save_signed_model = save_signed_model
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.models_dir = self.tmp_path / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.key_path = self.tmp_path / "signing.key"

        self.stack = contextlib.ExitStack()
        self.stack.enter_context(mock.patch.dict(os.environ, {"ZAO_MODEL_SIGNING_KEY_PATH": str(self.key_path)}))
        self.stack.enter_context(mock.patch.object(srv, "MODELS_DIR", self.models_dir))
        self.stack.enter_context(mock.patch.object(srv, "ZAORegressor", _DummyEstimator))
        self.stack.enter_context(mock.patch.object(srv, "ZAOClassifier", _DummyEstimator))
        self.stack.enter_context(mock.patch.object(srv, "default_features", lambda **kw: []))
        self.stack.enter_context(mock.patch.object(srv, "fit_with_optional_groups", lambda est, X, y, g: est.fit(X, y, groups=g)))
        self.stack.enter_context(mock.patch.object(srv, "predict_with_cached_features", lambda est, X: est.predict(X)))
        self.stack.enter_context(mock.patch.object(srv, "record_history", lambda *a, **kw: None))
        self.client = TestClient(srv.app)

        self.base_payload = {
            "engine": "windows",
            "smiles": ["c1ccccc1", "C1CCCC1", "c1ccncc1", "C1CCNCC1"],
            "y": [1.0, 2.0, 3.0, 4.0],
            "task_type": "regression",
            "model_name": "esol_model",
            "n_trials": 5,
            "cv": 2,
            "use_zao": False,
            "use_mordred": False,
        }

    def tearDown(self):
        # Wait briefly for any background worker threads to exit before removing temp dir
        deadline = time.time() + 5.0
        while time.time() < deadline:
            with self.srv._jobs_lock:
                active = [
                    j for j in self.srv._jobs.values()
                    if j.get("kind") == "train" and j.get("status") not in self.srv._TERMINAL_JOB_STATUSES
                ]
            if not active:
                break
            time.sleep(0.05)
        self.stack.close()
        self.tmpdir.cleanup()

    def _seed_existing_model(self, stem: str, *, n_samples: int = 24, created_at: str = "2026-12-20 10:00:00"):
        model_path = self.models_dir / f"{stem}.joblib"
        self.save_signed_model({"seed": stem}, model_path)
        meta_path = self.models_dir / f"{stem}.meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "engine": "windows",
                    "task_type": "regression",
                    "n_samples": n_samples,
                    "created_at": created_at,
                    "source_dataset": "seed.csv",
                }
            ),
            encoding="utf-8",
        )
        return model_path, self.srv.signature_path_for(model_path), meta_path

    def _wait_job(self, job_id: str, timeout: float = 10.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            resp = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            if data.get("status") in ("done", "error", "cancelled"):
                return data
            time.sleep(0.05)
        self.fail(f"Job {job_id} did not finish within {timeout}s")

    def test_default_version_policy_preserves_original_and_increments_cleanly(self):
        orig_model, orig_sig, orig_meta = self._seed_existing_model("esol_model")
        orig_model_bytes = orig_model.read_bytes()
        orig_sig_bytes = orig_sig.read_bytes()
        orig_meta_bytes = orig_meta.read_bytes()

        resp = self.client.post("/api/train", json=self.base_payload)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["model_name"], "esol_model_v2")
        self.assertEqual(body["requested_model_name"], "esol_model")
        self.assertTrue(body["conflict_resolved"])

        job = self._wait_job(body["job_id"])
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["result"]["model_name"], "esol_model_v2")

        # Original files untouched
        self.assertEqual(orig_model.read_bytes(), orig_model_bytes)
        self.assertEqual(orig_sig.read_bytes(), orig_sig_bytes)
        self.assertEqual(orig_meta.read_bytes(), orig_meta_bytes)

        # New v2 files exist
        self.assertTrue((self.models_dir / "esol_model_v2.joblib").exists())
        self.assertTrue((self.models_dir / "esol_model_v2.joblib.sig").exists())
        self.assertTrue((self.models_dir / "esol_model_v2.meta.json").exists())

        # Submitting esol_model_v2 allocates esol_model_v3 (never esol_model_v2_v2)
        resp2 = self.client.post("/api/train", json={**self.base_payload, "model_name": "esol_model_v2"})
        self.assertEqual(resp2.status_code, 200, resp2.text)
        self.assertEqual(resp2.json()["model_name"], "esol_model_v3")
        job2 = self._wait_job(resp2.json()["job_id"])
        self.assertEqual(job2["status"], "done", job2)
        self.assertEqual(job2["result"]["model_name"], "esol_model_v3")

    def test_fail_policy_returns_409_with_existing_metadata_and_suggestion(self):
        self._seed_existing_model("esol_model", n_samples=42, created_at="2026-12-19 08:30:00")

        resp = self.client.post("/api/train", json={**self.base_payload, "on_conflict": "fail"})
        self.assertEqual(resp.status_code, 409)
        detail = resp.json()["detail"]
        self.assertEqual(detail["code"], "model_name_conflict")
        self.assertEqual(detail["model_name"], "esol_model")
        self.assertEqual(detail["suggested_model_name"], "esol_model_v2")
        self.assertEqual(detail["existing_model"]["n_samples"], 42)
        self.assertEqual(detail["existing_model"]["created_at"], "2026-12-19 08:30:00")
        self.assertFalse(detail["existing_model"]["active_job"])

    def test_overwrite_policy_replaces_existing_model(self):
        orig_model, _, orig_meta = self._seed_existing_model("esol_model", n_samples=99)
        orig_bytes = orig_model.read_bytes()

        resp = self.client.post("/api/train", json={**self.base_payload, "on_conflict": "overwrite"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["model_name"], "esol_model")
        self.assertFalse(body["conflict_resolved"])

        job = self._wait_job(body["job_id"])
        self.assertEqual(job["status"], "done", job)
        self.assertNotEqual(orig_model.read_bytes(), orig_bytes)
        new_meta = json.loads(orig_meta.read_text(encoding="utf-8"))
        self.assertEqual(new_meta["n_samples"], 4)

    def test_concurrent_queued_train_jobs_reserve_distinct_stems(self):
        entered = threading.Event()
        release = threading.Event()

        def slow_fit(est, X, y, g):
            entered.set()
            release.wait(timeout=5.0)
            return est.fit(X, y, groups=g)

        with mock.patch.object(self.srv, "fit_with_optional_groups", side_effect=slow_fit):
            r1 = self.client.post("/api/train", json={**self.base_payload, "model_name": "race_model"})
            self.assertEqual(r1.status_code, 200, r1.text)
            self.assertEqual(r1.json()["model_name"], "race_model")
            self.assertTrue(entered.wait(timeout=3.0))

            # Second request while job 1 is still running reserves race_model_v2
            r2 = self.client.post("/api/train", json={**self.base_payload, "model_name": "race_model"})
            self.assertEqual(r2.status_code, 200, r2.text)
            self.assertEqual(r2.json()["model_name"], "race_model_v2")
            self.assertTrue(r2.json()["conflict_resolved"])

            # Third request with on_conflict="fail" gets HTTP 409 citing active_job=True and suggesting v3
            r3 = self.client.post(
                "/api/train",
                json={**self.base_payload, "model_name": "race_model", "on_conflict": "fail"},
            )
            self.assertEqual(r3.status_code, 409)
            detail = r3.json()["detail"]
            self.assertEqual(detail["suggested_model_name"], "race_model_v3")
            self.assertTrue(detail["existing_model"]["active_job"])

            release.set()
            j1 = self._wait_job(r1.json()["job_id"])
            j2 = self._wait_job(r2.json()["job_id"])
            self.assertEqual(j1["status"], "done", j1)
            self.assertEqual(j2["status"], "done", j2)
            self.assertTrue((self.models_dir / "race_model.joblib").exists())
            self.assertTrue((self.models_dir / "race_model_v2.joblib").exists())


def _resolve_unique_stem_py(requested: str, existing_names: set[str]) -> str:
    if requested not in existing_names:
        return requested
    m = re.match(r"^(.*)_v(\d+)$", requested)
    if m and m.group(1):
        base, ver = m.group(1), max(2, int(m.group(2)) + 1)
    else:
        base, ver = requested, 2
    while f"{base}_v{ver}" in existing_names:
        ver += 1
    return f"{base}_v{ver}"


@unittest.skipUnless(HAS_PLAYWRIGHT, "playwright not installed")
class TrainModelNamingBrowserTests(unittest.TestCase):
    """End-to-end Playwright browser tests for contextual naming, collision UI, overwrite guard, replay, and chains."""

    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        cls.state = {
            "models": [],
            "train_payloads": [],
            "predict_payloads": [],
            "jobs": {},
            "history": [],
            "job_seq": 0,
        }
        state = cls.state

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(REPO_ROOT / "app"), **kwargs)

            def log_message(self, format, *args):
                return

            def _send_json(self, obj, status=200):
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/api/system":
                    return self._send_json(
                        {
                            "ok": True,
                            "workbench_version": "0.6.0",
                            "windows": {"zao": "0.1.0"},
                            "ram": {"avail_gb": 8, "total_gb": 16},
                            "engines": {"windows": {"available": True, "label": "Local"}},
                            "models": list(state["models"]),
                            "outputs": [],
                            "hardware": {"tier": "cpu_only", "batch_size": 16, "n_jobs": 4, "chunk_size": 200},
                        }
                    )
                if path == "/api/system/telemetry":
                    return self._send_json({"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
                if path == "/api/presets":
                    return self._send_json(
                        {
                            "train_demo_esol": [
                                {"name": f"Mol_{i}", "smiles": smi, "logS": float(-i * 0.5)}
                                for i, smi in enumerate(
                                    ["c1ccccc1", "C1CCCC1", "c1ccncc1", "C1CCNCC1", "CCO", "CC(=O)O"],
                                    start=1,
                                )
                            ]
                        }
                    )
                if path == "/api/queue":
                    return self._send_json({"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
                if path == "/api/libraries":
                    return self._send_json({"libraries": []})
                if path == "/api/history":
                    return self._send_json(
                        {
                            "records": list(state["history"]),
                            "stats": {
                                "total": len(state["history"]),
                                "by_status": {"done": len(state["history"])},
                                "by_kind": {"train": len(state["history"])},
                                "total_runtime_sec": 1.0,
                            },
                        }
                    )
                if path.startswith("/api/history/"):
                    jid = path.split("/")[3]
                    for rec in state["history"]:
                        if rec["job_id"] == jid:
                            return self._send_json(rec)
                    return self._send_json({"detail": "not found"}, status=404)
                if path.startswith("/api/jobs/"):
                    job_id = path.split("/")[-1]
                    job = state["jobs"].get(job_id)
                    if not job:
                        return self._send_json({"detail": "not found"}, status=404)
                    return self._send_json(job)
                if path == "/":
                    self.path = "/static/index.html"
                return super().do_GET()

            def do_POST(self):
                parsed = urlparse(self.path)
                path = parsed.path
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                if path == "/api/parse-csv":
                    return self._send_json(
                        {
                            "columns": ["smiles", "pIC50", "logD"],
                            "smiles_col": "smiles",
                            "target_candidates": ["pIC50", "logD"],
                            "rows": [
                                {"smiles": "c1ccccc1", "pIC50": "7.1", "logD": "2.1"},
                                {"smiles": "C1CCCC1", "pIC50": "6.5", "logD": "1.8"},
                                {"smiles": "c1ccncc1", "pIC50": "5.9", "logD": "0.9"},
                                {"smiles": "C1CCNCC1", "pIC50": "6.2", "logD": "1.2"},
                            ],
                            "target_profiles": {
                                "pIC50": {"inferred_task": "regression", "unique_count": 4, "non_empty_count": 4},
                                "logD": {"inferred_task": "regression", "unique_count": 4, "non_empty_count": 4},
                            },
                        }
                    )
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if path in ("/api/train/preflight", "/api/preflight"):
                    return self._send_json(
                        {
                            "ok": True,
                            "evaluated_rows": len(payload.get("smiles") or []),
                            "eligible_count": len(payload.get("smiles") or []),
                            "unique_parents": len(payload.get("smiles") or []),
                            "pass_rate": 100.0,
                            "generic_scaffolds": 4,
                            "max_scaffold_pct": 25.0,
                            "recommended_cv": 2,
                            "cv_feasible": True,
                            "salt_collision_groups": 0,
                            "target_conflicts": 0,
                        }
                    )
                if path == "/api/train":
                    state["train_payloads"].append(payload)
                    state["job_seq"] += 1
                    job_id = f"tr_{state['job_seq']}"
                    requested = payload.get("model_name") or "zao_model"
                    policy = payload.get("on_conflict") or "version"
                    existing_names = {m["name"] for m in state["models"]}
                    if policy == "overwrite":
                        resolved = requested
                    else:
                        resolved = _resolve_unique_stem_py(requested, existing_names)
                    if not any(m["name"] == resolved for m in state["models"]):
                        state["models"].append(
                            {
                                "name": resolved,
                                "filename": f"{resolved}.joblib",
                                "size_kb": 120.0,
                                "n_samples": len(payload.get("smiles") or []),
                                "created_at": "2026-12-21 11:00:00",
                                "task_type": payload.get("task_type", "regression"),
                                "engine": "windows",
                            }
                        )
                    state["jobs"][job_id] = {
                        "job_id": job_id,
                        "kind": "train",
                        "status": "done",
                        "logs": [f"Saved {resolved}"],
                        "progress": {"phase": "done", "current": 4, "total": 4, "percent": 100.0},
                        "result": {
                            "ok": True,
                            "engine": "windows",
                            "task_type": payload.get("task_type", "regression"),
                            "model_name": resolved,
                            "n_samples": len(payload.get("smiles") or []),
                            "cv_scores": {"kernel": 0.88, "trees": 0.85},
                            "blocks": {"kernel": ["ecfp4"]},
                            "metrics": {"r2": 0.91, "rmse": 0.3, "mae": 0.2},
                            "parity": [],
                            "elapsed_sec": 0.5,
                        },
                    }
                    return self._send_json(
                        {
                            "job_id": job_id,
                            "model_name": resolved,
                            "requested_model_name": requested,
                            "conflict_resolved": resolved != requested,
                        }
                    )
                if path == "/api/predict":
                    state["predict_payloads"].append(payload)
                    state["job_seq"] += 1
                    job_id = f"pr_{state['job_seq']}"
                    state["jobs"][job_id] = {
                        "job_id": job_id,
                        "kind": "predict",
                        "status": "done",
                        "logs": ["Predicted"],
                        "progress": {"phase": "done", "current": 1, "total": 1, "percent": 100.0},
                        "result": {
                            "ok": True,
                            "model_name": payload.get("model_name"),
                            "task_type": "regression",
                            "count": len(payload.get("smiles") or []),
                            "predictions": [
                                {"name": f"Mol_{i}", "smiles": smi, "prediction": 1.0}
                                for i, smi in enumerate(payload.get("smiles") or [], start=1)
                            ],
                        },
                    }
                    return self._send_json({"job_id": job_id})
                return self._send_json({"ok": True})

        class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True

        cls.server = ThreadedTCPServer(("127.0.0.1", 0), Handler)
        cls.addClassCleanup(cls.server.server_close)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.addClassCleanup(cls.server.shutdown)

        cls.pw = sync_playwright().start()
        cls.addClassCleanup(cls.pw.stop)
        try:
            cls.browser = cls.pw.chromium.launch(headless=True, args=["--no-sandbox"])
        except Exception as exc:
            raise unittest.SkipTest(f"Chromium unavailable: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.state["models"] = [
            {
                "name": "esol_solubility_model",
                "filename": "esol_solubility_model.joblib",
                "size_kb": 128.0,
                "n_samples": 24,
                "created_at": "2026-12-20 10:00:00",
                "task_type": "regression",
                "engine": "windows",
            }
        ]
        self.state["train_payloads"] = []
        self.state["predict_payloads"] = []
        self.state["jobs"] = {}
        self.state["history"] = [
            {
                "job_id": "hist_train_1",
                "kind": "train",
                "status": "done",
                "engine": "windows",
                "started_at": "2026-12-20 10:00:00",
                "finished_at": "2026-12-20 10:00:05",
                "elapsed_sec": 5.0,
                "has_replay": True,
                "params": {"模型": "esol_solubility_model", "任务": "regression", "样本数": 4},
                "replay": {
                    "engine": "windows",
                    "model_name": "esol_solubility_model",
                    "task_type": "regression",
                    "smiles": ["c1ccccc1", "C1CCCC1", "c1ccncc1", "C1CCNCC1"],
                    "y": [1.0, 2.0, 3.0, 4.0],
                    "n_trials": 5,
                    "cv": 2,
                    "use_zao": False,
                },
            }
        ]
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.page = self.context.new_page()
        self.page.goto(f"http://127.0.0.1:{self.port}/static/index.html?lang=en", wait_until="networkidle")
        self.page.click("#tab-btn-train")

    def tearDown(self):
        self.context.close()

    def test_csv_upload_contextual_naming_and_dirty_guard(self):
        from playwright.sync_api import expect

        self.page.set_input_files(
            "#train-file-input",
            {
                "name": "kinase_ic50.csv",
                "mimeType": "text/csv",
                "buffer": b"smiles,pIC50,logD\nc1ccccc1,7.1,2.1\nC1CCCC1,6.5,1.8\n",
            },
        )
        expect(self.page.locator("#tr-model-name")).to_have_value("kinase_ic50_pIC50")

        # Switching target column updates contextual name when field is not dirty
        self.page.select_option("#train-target-col", "logD")
        expect(self.page.locator("#tr-model-name")).to_have_value("kinase_ic50_logD")

        # Manually typing marks field dirty; subsequent target column switch must not overwrite it
        self.page.fill("#tr-model-name", "my_manual_name")
        self.page.select_option("#train-target-col", "pIC50")
        expect(self.page.locator("#tr-model-name")).to_have_value("my_manual_name")

    def test_live_collision_warning_and_inline_overwrite_guard(self):
        from playwright.sync_api import expect

        # Loading ESOL demo when esol_solubility_model already exists suggests _v2
        self.page.click("#btn-load-esol-demo")
        expect(self.page.locator("#tr-model-name")).to_have_value("esol_solubility_model_v2")
        expect(self.page.locator("#tr-model-name-hint")).to_be_hidden()
        self.assertNotIn(
            "tr-model-name-hint-text",
            (self.page.locator("#tr-model-name").get_attribute("aria-describedby") or "").split(),
        )

        # Typing existing model name triggers live warning in hint + recommendation card
        self.page.fill("#tr-model-name", "esol_solubility_model")
        expect(self.page.locator("#tr-model-name-hint")).to_be_visible()
        expect(self.page.locator("#tr-model-name-hint-text")).to_contain_text("24 samples")
        expect(self.page.locator("#tr-model-name-hint-text")).to_contain_text("2026-12-20 10:00:00")
        expect(self.page.locator("#tr-model-name-hint-text")).to_have_attribute("role", "status")
        expect(self.page.locator("#tr-model-name-hint-text")).to_have_attribute("aria-live", "polite")
        expect(self.page.locator("#tr-model-name-hint-text")).to_have_attribute("aria-atomic", "true")
        self.assertIsNone(self.page.locator("#tr-model-name-hint").get_attribute("aria-live"))
        self.assertIn(
            "tr-model-name-hint-text",
            (self.page.locator("#tr-model-name").get_attribute("aria-describedby") or "").split(),
        )
        self.assertIsNone(self.page.locator("#tr-model-name").get_attribute("aria-invalid"))
        expect(self.page.locator("#train-name-conflict-bar")).to_be_visible()
        expect(self.page.locator("#train-rec-bullets")).to_contain_text("esol_solubility_model_v2")

        # Clicking Train shows inline guard instead of submitting immediately
        self.page.click("#btn-run-train")
        expect(self.page.locator("#train-overwrite-guard")).to_be_visible()
        expect(self.page.locator("#btn-train-guard-version")).to_be_focused()
        for btn_id in ("#btn-train-guard-version", "#btn-train-guard-overwrite", "#btn-train-guard-cancel"):
            expect(self.page.locator(btn_id)).to_have_attribute("aria-describedby", "train-overwrite-guard-text")
        expect(self.page.locator("#a11y-alert-announcer")).to_contain_text("esol_solubility_model")
        self.assertEqual(len(self.state["train_payloads"]), 0)

        # Clicking "Save as esol_solubility_model_v2" submits with version policy
        self.page.click("#btn-train-guard-version")
        expect(self.page.locator("#train-overwrite-guard")).to_be_hidden()
        self.page.wait_for_function("() => document.querySelector('#tr-model-name').value === 'esol_solubility_model_v2'")
        self.assertNotIn(
            "tr-model-name-hint-text",
            (self.page.locator("#tr-model-name").get_attribute("aria-describedby") or "").split(),
        )
        self.assertEqual(len(self.state["train_payloads"]), 1)
        self.assertEqual(self.state["train_payloads"][0]["model_name"], "esol_solubility_model_v2")
        self.assertEqual(self.state["train_payloads"][0]["on_conflict"], "version")

        # Wait for job completion, then verify explicit Overwrite path
        expect(self.page.locator("#train-results")).to_be_visible()
        self.page.fill("#tr-model-name", "esol_solubility_model")
        self.page.click("#btn-run-train")
        expect(self.page.locator("#train-overwrite-guard")).to_be_visible()
        self.page.click("#btn-train-guard-overwrite")
        expect(self.page.locator("#train-overwrite-guard")).to_be_hidden()
        self.page.wait_for_timeout(300)
        self.assertEqual(len(self.state["train_payloads"]), 2)
        self.assertEqual(self.state["train_payloads"][1]["model_name"], "esol_solubility_model")
        self.assertEqual(self.state["train_payloads"][1]["on_conflict"], "overwrite")

    def test_history_replay_autorun_versions_without_blocking_guard(self):
        from playwright.sync_api import expect

        self.page.click("#tab-btn-history")
        summary = self.page.locator("#history-list details summary").first
        expect(summary).to_be_visible()
        summary.click()
        rerun_btn = self.page.locator("#history-list [data-replay-run]").first
        expect(rerun_btn).to_be_visible()
        rerun_btn.click()

        # Must auto-run without showing the overwrite guard, allocating v2
        self.page.wait_for_function("() => document.querySelector('#tr-model-name').value === 'esol_solubility_model_v2'")
        expect(self.page.locator("#train-overwrite-guard")).to_be_hidden()
        self.page.wait_for_timeout(300)
        self.assertEqual(len(self.state["train_payloads"]), 1)
        self.assertEqual(self.state["train_payloads"][0]["model_name"], "esol_solubility_model_v2")
        self.assertEqual(self.state["train_payloads"][0]["on_conflict"], "version")

    def test_chained_train_to_predict_forwards_resolved_versioned_model_name(self):
        from playwright.sync_api import expect

        # Seed predict SMILES so train_to_predict runs both steps automatically without pausing
        self.page.fill("#pred-smiles-input", "CCO\nc1ccccc1")
        self.page.click("#btn-load-esol-demo")
        # Force a colliding name manually so backend auto-versions to esol_solubility_model_v2
        self.page.fill("#tr-model-name", "esol_solubility_model")
        self.page.click("#btn-train-chain-predict")
        expect(self.page.locator("#recipe-review-field-tr-model-name")).to_have_value("esol_solubility_model")
        self.page.click("#recipe-review-confirm")

        # Chained recipe must not be blocked by overwrite guard and must pass resolved v2 to Predict
        self.page.wait_for_function("() => document.querySelector('#tr-model-name').value === 'esol_solubility_model_v2'")
        expect(self.page.locator("#train-overwrite-guard")).to_be_hidden()
        deadline = time.time() + 5.0
        while time.time() < deadline and not self.state["predict_payloads"]:
            self.page.wait_for_timeout(100)
        self.assertEqual(len(self.state["train_payloads"]), 1)
        self.assertEqual(self.state["train_payloads"][0]["on_conflict"], "version")
        self.assertEqual(len(self.state["predict_payloads"]), 1)
        self.assertEqual(self.state["predict_payloads"][0]["model_name"], "esol_solubility_model_v2")


if __name__ == "__main__":
    unittest.main()
