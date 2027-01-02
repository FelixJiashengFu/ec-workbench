"""Unit and browser tests for classification diagnostics, abortable auto-match, and Predict holdout triage."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.holdout import build_predict_outputs, compute_classification_summary

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    PlaywrightError = Exception
    sync_playwright = None

STATIC = ROOT / "app" / "static"


class ClassificationSummaryUnitTests(unittest.TestCase):
    """Dependency-free unit tests for compute_classification_summary and build_predict_outputs."""

    def test_binary_and_numeric_label_ordering(self):
        y_true = [0, 0, 1, 1, 1, 10, 10, 2]
        y_pred = [0, 1, 1, 1, 0, 10, 2, 2]
        summary = compute_classification_summary(y_true, y_pred)
        self.assertIsNotNone(summary)
        # Numeric-aware sorting puts "2" before "10".
        self.assertEqual(summary["labels"], ["0", "1", "2", "10"])
        self.assertEqual(summary["total"], 8)
        self.assertEqual(
            summary["confusion_matrix"],
            [
                [1, 1, 0, 0],
                [1, 2, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 1, 1],
            ],
        )
        by_lbl = {item["label"]: item for item in summary["per_class"]}
        self.assertEqual(by_lbl["0"]["support"], 2)
        self.assertAlmostEqual(by_lbl["0"]["precision"], 0.5, places=4)
        self.assertAlmostEqual(by_lbl["0"]["recall"], 0.5, places=4)
        self.assertAlmostEqual(by_lbl["0"]["f1"], 0.5, places=4)
        self.assertEqual(by_lbl["10"]["support"], 2)
        self.assertAlmostEqual(by_lbl["10"]["precision"], 1.0, places=4)
        self.assertAlmostEqual(by_lbl["10"]["recall"], 0.5, places=4)

    def test_string_labels_and_empty_inputs(self):
        self.assertIsNone(compute_classification_summary([], []))
        self.assertIsNone(compute_classification_summary([None, ""], [None, ""]))
        summary = compute_classification_summary(["inactive", "active", "active"], ["inactive", "active", "inactive"])
        self.assertEqual(summary["labels"], ["active", "inactive"])
        self.assertEqual(summary["confusion_matrix"], [[1, 1], [0, 1]])

    def test_build_predict_outputs_attaches_classification_summary_only_for_classification_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_clf = Path(tmp) / "clf.csv"
            res_clf = build_predict_outputs(
                ["A", "B", "C", "D"],
                ["CCO", "CCC", "CCN", "c1ccccc1"],
                ["active", "inactive", "active", "active"],
                out_clf,
                targets=["active", "inactive", "inactive", "active"],
                target_col="activity",
                task_type="classification",
            )
            self.assertIn("classification_summary", res_clf)
            self.assertEqual(res_clf["classification_summary"]["labels"], ["active", "inactive"])
            self.assertEqual(res_clf["classification_summary"]["confusion_matrix"], [[2, 0], [1, 1]])

            out_reg = Path(tmp) / "reg.csv"
            res_reg = build_predict_outputs(
                ["A", "B"],
                ["CCO", "CCC"],
                [1.2, 2.5],
                out_reg,
                targets=[1.0, 2.0],
                target_col="logS",
                task_type="regression",
            )
            self.assertNotIn("classification_summary", res_reg)

            out_unlabeled = Path(tmp) / "unlabeled.csv"
            res_unlabeled = build_predict_outputs(["A"], ["CCO"], ["active"], out_unlabeled)
            self.assertNotIn("classification_summary", res_unlabeled)

    def test_server_and_wsl_worker_wire_classification_summary(self):
        server_src = (ROOT / "app" / "server.py").read_text(encoding="utf-8")
        wsl_src = (ROOT / "app" / "wsl_worker.py").read_text(encoding="utf-8")
        self.assertIn("compute_classification_summary(yt, yp)", server_src)
        self.assertIn('"classification_summary": classification_summary', server_src)
        self.assertIn("compute_classification_summary(yt, yp)", wsl_src)
        self.assertIn('"classification_summary": classification_summary', wsl_src)


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class DiagnosticsAutoMatchAndTriageBrowserTests(unittest.TestCase):
    """Headless Chromium E2E tests for auto-match, Train diagnostics, and Predict holdout triage."""

    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
        try:
            cls.browser = cls.playwright.chromium.launch(
                executable_path=chromium,
                headless=True,
                args=["--no-sandbox"],
            )
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1360, "height": 960})
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(6000)
        self.errors: list[str] = []
        self.best_match_requests: list[list[str]] = []
        self.train_submissions: list[dict] = []
        self.predict_submissions: list[dict] = []
        self.best_match_handler = None
        self.train_job_result: dict | None = None
        self.predict_job_result: dict | None = None
        self.history_items: list[dict] = []
        self.history_results: dict[str, dict] = {}
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#panel-train")).to_be_visible()

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=(STATIC / "index.html").read_text(encoding="utf-8"),
            )
            return
        if path.startswith("/static/"):
            target = STATIC / path[len("/static/"):]
            ctype = (
                "application/javascript"
                if target.suffix == ".js"
                else "text/css"
                if target.suffix == ".css"
                else "application/octet-stream"
            )
            route.fulfill(status=200, content_type=ctype, body=target.read_bytes())
            return
        if path == "/api/system":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "workbench_version": "0.10.0",
                    "platform": "linux",
                    "local_engine": {"available": True, "device": "cpu", "model_loaded": False},
                    "wsl2": {"available": False},
                    "models": [
                        {
                            "name": "demo_model",
                            "filename": "demo_model.joblib",
                            "size_kb": 120,
                            "mtime": "2026-12-15 10:00:00",
                            "task_type": "regression",
                        }
                    ],
                    "recent_files": [],
                    "telemetry": {"ram_used_gb": 4.2, "ram_total_gb": 16.0},
                }),
            )
            return
        if path == "/api/telemetry":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"ram_used_gb": 4.2, "ram_total_gb": 16.0}),
            )
            return
        if path == "/api/queue":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}),
            )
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
                            "n_molecules": 24,
                            "dim": 2048,
                            "size_kb": 192.0,
                            "mtime": "2026-12-15 12:00:00",
                            "usable": True,
                            "reason": "OK",
                        }
                    ]
                }),
            )
            return
        if path == "/api/libraries/best-match":
            body = route.request.post_data_json or {}
            smiles = body.get("smiles") or []
            self.best_match_requests.append(smiles)
            if self.best_match_handler:
                self.best_match_handler(route, smiles)
                return
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"library": None, "matched": 0, "total": len(smiles), "truncated": False}),
            )
            return
        if path.startswith("/api/libraries/") and path.endswith("/match"):
            body = route.request.post_data_json or {}
            smiles = body.get("smiles") or []
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "matched": len(smiles),
                    "total": len(smiles),
                    "unmatched": 0,
                    "invalid_hits": 0,
                }),
            )
            return
        if path == "/api/train/preflight":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "cv_feasible": True,
                    "generic_scaffolds": 12,
                    "max_scaffold_pct": 12.5,
                    "dominant_scaffold_warning": False,
                    "recommended_cv": 5,
                    "salt_collision_groups": 0,
                    "salt_collision_rows": 0,
                    "target_conflicts": 0,
                }),
            )
            return
        if path == "/api/predict/preflight":
            body = route.request.post_data_json or {}
            n = len(body.get("smiles") or [])
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"evaluated_rows": n, "eligible_count": n, "warnings": []}),
            )
            return
        if path == "/api/train":
            body = route.request.post_data_json or {}
            self.train_submissions.append(body)
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"job_id": "train_job_1"}),
            )
            return
        if path == "/api/predict":
            body = route.request.post_data_json or {}
            self.predict_submissions.append(body)
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"job_id": "pred_job_1"}),
            )
            return
        if path == "/api/jobs/train_job_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "train_job_1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": self.train_job_result or {
                        "ok": True,
                        "engine": "windows",
                        "task_type": "regression",
                        "model_name": "demo_model",
                        "n_samples": 3,
                        "cv_scores": {"kernel": 0.42, "trees": 0.45},
                        "blocks": {"kernel": ["zao"]},
                        "metrics": {"r2": 0.96, "rmse": 0.12, "mae": 0.09},
                        "parity": [
                            {"smiles": "CCO", "actual": 1.0, "predicted": 1.25},
                            {"smiles": "c1ccccc1", "actual": 2.0, "predicted": 1.85},
                            {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "actual": 3.0, "predicted": 3.05},
                        ],
                        "elapsed_sec": 1.2,
                    },
                }),
            )
            return
        if path == "/api/jobs/pred_job_1":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "pred_job_1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": self.predict_job_result or {
                        "ok": True,
                        "engine": "windows",
                        "elapsed_sec": 0.4,
                        "output_csv_name": "pred_demo.csv",
                        "rows": [
                            {"index": 0, "name": "M1", "smiles": "CCO", "prediction": 1.0, "applicability": "in_domain"},
                            {"index": 1, "name": "M2", "smiles": "CCC", "prediction": 2.0, "applicability": "in_domain"},
                        ],
                    },
                }),
            )
            return
        if path == "/api/history":
            by_kind: dict[str, int] = {}
            by_status: dict[str, int] = {}
            for item in self.history_items:
                by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
                by_status[item["status"]] = by_status.get(item["status"], 0) + 1
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "records": self.history_items,
                    "stats": {
                        "total": len(self.history_items),
                        "by_kind": by_kind,
                        "by_status": by_status,
                        "total_runtime_sec": 0.0,
                    },
                    "total": len(self.history_items),
                    "offset": 0,
                    "limit": 50,
                }),
            )
            return
        if path.startswith("/api/history/") and path.endswith("/result"):
            job_id = path[len("/api/history/"):-len("/result")]
            payload = self.history_results.get(job_id)
            if payload is None:
                route.fulfill(status=404, content_type="application/json", body=json.dumps({"detail": "not found"}))
            else:
                route.fulfill(status=200, content_type="application/json", body=json.dumps(payload))
            return
        if path == "/api/presets":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "train_demo_esol": [
                        {"name": "Ethanol", "smiles": "CCO", "logS": -0.77},
                        {"name": "Propane", "smiles": "CCC", "logS": -1.2},
                        {"name": "Ethylamine", "smiles": "CCN", "logS": -0.5},
                    ],
                }),
            )
            return
        route.fulfill(status=200, content_type="application/json", body=json.dumps({}))

    def test_predict_automatch_aborts_stale_requests_and_surfaces_truncated_and_error_states(self):
        # 1. Truncated scan state
        def handle_truncated(route, smiles):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"library": None, "matched": 0, "total": len(smiles), "truncated": True}),
            )

        self.best_match_handler = handle_truncated
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC")
        status = self.page.locator("#pred-library-match-status")
        expect(status).to_have_class(re.compile(r"\bis-partial\b"))
        expect(status).to_contain_text("scan cap")

        # 2. Error state (not silently swallowed)
        def handle_error(route, smiles):
            route.fulfill(status=500, content_type="application/json", body=json.dumps({"detail": "scan backend down"}))

        self.best_match_handler = handle_error
        self.page.locator("#pred-smiles-input").fill("CCN\nc1ccccc1")
        expect(status).to_have_class(re.compile(r"\bis-error\b"))
        expect(status).to_contain_text("Library match check failed")

        # 2b. Rapid edits abort previous in-flight /api/libraries/best-match request
        aborted_urls: list[str] = []
        self.page.on(
            "requestfailed",
            lambda req: aborted_urls.append(req.url) if "/api/libraries/best-match" in req.url else None,
        )
        pending_routes = []

        def handle_slow_then_fast(route, smiles):
            if smiles == ["CCCC"]:
                pending_routes.append(route)
                return
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"library": None, "matched": 0, "total": len(smiles), "truncated": False}),
            )

        self.best_match_handler = handle_slow_then_fast
        self.page.locator("#pred-smiles-input").fill("CCCC")
        # Wait for the 250ms debounce to fire the first best-match request
        self.page.wait_for_timeout(320)
        self.assertEqual(len(pending_routes), 1)
        expect(status).to_have_class(re.compile(r"\bis-checking\b"))
        # Edit input while first scan is in flight -> cancels via AbortController
        self.page.locator("#pred-smiles-input").fill("CCCCC")
        self.page.wait_for_timeout(350)
        self.assertTrue(any("/api/libraries/best-match" in u for u in aborted_urls))
        for r in pending_routes:
            try:
                r.abort()
            except Exception:
                pass

        # 3. Clicking Run while auto-match is in flight waits for match and applies library
        def handle_delayed_match(route, smiles):
            time.sleep(0.35)
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "library": "enc_lib_1",
                    "matched": len(smiles),
                    "total": len(smiles),
                    "unmatched": 0,
                    "coverage": 1.0,
                    "dim": 2048,
                    "truncated": False,
                }),
            )

        self.best_match_handler = handle_delayed_match
        self.page.locator("#pred-model-select").select_option("demo_model")
        self.page.locator("#pred-smiles-input").fill("CCO\nCCN")
        # Immediately click Run before the 250ms debounce + 350ms scan completes
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.assertEqual(len(self.predict_submissions), 1)
        self.assertEqual(self.predict_submissions[0].get("library"), "enc_lib_1")

    def test_training_seed_bounds_prevent_queueing_and_manifest_download_preserves_zero(self):
        loc = self.page.locator
        loc("#btn-load-esol-demo").click()
        expect(loc("#train-dataset-status")).to_contain_text("ESOL")
        expect(loc("#tr-seed")).to_have_value("42")
        loc("#tr-seed").fill("2147483648")
        loc("#btn-run-train").click()
        expect(loc("#tr-seed")).to_be_focused()
        self.assertEqual(self.train_submissions, [])
        record = {"schema": "ec-workbench.training.v1", "settings": {"seed": 0}}
        self.train_job_result = {
            "ok": True, "engine": "windows", "task_type": "regression", "model_name": "seeded",
            "n_samples": 24, "cv_scores": {"kernel": 0.8, "trees": 0.8}, "blocks": {"kernel": ["ecfp"]},
            "metrics": {"r2": 0.82}, "parity": [], "elapsed_sec": 1.0, "training_record": record,
        }
        loc("#tr-seed").fill("0")
        loc("#btn-run-train").click()
        expect(loc("#btn-training-record")).to_be_visible()
        self.assertEqual(self.train_submissions[0]["seed"], 0)
        loc("#tr-seed").fill("17")
        self.assertEqual(json.loads(self._download("#btn-training-record")), record)

    def test_train_overfitting_callout_interactive_parity_and_classification_summary(self):
        # 1. Regression training with overfitting gap + SMILES/residual parity tooltips + activation
        self.page.locator("#btn-load-esol-demo").click()
        expect(self.page.locator("#train-dataset-status")).to_contain_text("ESOL")
        self.page.locator("#btn-run-train").click()
        expect(self.page.locator("#train-results")).to_be_visible()

        # Overfitting callout visible with guidance
        diag = self.page.locator("#train-diagnostics-wrap")
        expect(diag).to_be_visible()
        expect(diag).to_contain_text("Likely Overfitting Detected")

        # Parity SVG dot has SMILES and signed residual, and clicking shows action bar
        first_dot = self.page.locator("#parity-svg-wrap svg circle").first
        tip = first_dot.get_attribute("data-tip") or ""
        self.assertIn("CCO", tip)
        self.assertIn("+0.25", tip)
        first_dot.click()
        actions = self.page.locator("#parity-point-actions")
        expect(actions).to_be_visible()
        expect(actions).to_contain_text("CCO")
        expect(actions.locator('[data-parity-action="studio"]')).to_be_visible()
        expect(actions.locator('[data-parity-action="search"]')).to_be_visible()

        # 1b. Canvas-mode parity (> CANVAS_MARK_THRESHOLD=400) shows SMILES + residual on focus & activates on Enter
        big_parity = [
            {"smiles": f"C{'C' * (i % 6)}O", "actual": float(i) * 0.1, "predicted": float(i) * 0.1 + 0.15}
            for i in range(420)
        ]
        self.train_job_result = {
            "ok": True,
            "engine": "windows",
            "task_type": "regression",
            "model_name": "big_reg_model",
            "n_samples": 420,
            "cv_scores": {"kernel": 0.92, "trees": 0.91},
            "blocks": {"kernel": ["zao"]},
            "metrics": {"r2": 0.95, "rmse": 0.15, "mae": 0.15},
            "parity": big_parity,
            "elapsed_sec": 1.5,
        }
        self.page.locator("#btn-run-train").click()
        canvas = self.page.locator('#parity-svg-wrap [data-chart-mode="canvas"] canvas')
        expect(canvas).to_be_visible()
        canvas.focus()
        expect(self.page.locator("#parity-hover-info")).to_contain_text("CO")
        expect(self.page.locator("#parity-hover-info")).to_contain_text("+0.15")
        canvas.press("Enter")
        expect(actions).to_be_visible()
        expect(actions).to_contain_text("CO")

        # 2. Classification training renders confusion matrix & per-class table (and caps > 8 classes)
        labels_10 = [f"C{i}" for i in range(10)]
        matrix_10 = [[10 - r if r == c else (1 if c == (r + 1) % 10 else 0) for c in range(10)] for r in range(10)]
        per_class_10 = [
            {"label": f"C{i}", "precision": 0.9, "recall": 0.85, "f1": 0.87, "support": 11 - i}
            for i in range(10)
        ]
        self.train_job_result = {
            "ok": True,
            "engine": "wsl2",
            "task_type": "classification",
            "model_name": "clf_model",
            "n_samples": 65,
            "cv_scores": {"kernel": 0.88, "trees": 0.86},
            "blocks": {"trees": ["zao"]},
            "metrics": {"accuracy": 0.91, "f1_weighted": 0.90},
            "parity": [],
            "classification_summary": {
                "labels": labels_10,
                "confusion_matrix": matrix_10,
                "per_class": per_class_10,
                "total": 65,
            },
            "elapsed_sec": 2.1,
        }
        self.page.locator("#btn-run-train").click()
        expect(self.page.locator("#parity-svg-wrap .clf-matrix-table")).to_be_visible()
        expect(self.page.locator("#parity-svg-wrap .clf-metrics-table")).to_be_visible()
        # Capped to 8 classes + 1 header col = 9 th in header row
        self.assertEqual(self.page.locator("#parity-svg-wrap .clf-matrix-table thead th").count(), 9)
        expect(self.page.locator("#parity-svg-wrap .clf-cap-note")).to_contain_text("Showing top 8 of 10")
        # No overfitting warning when gap < 0.12
        expect(diag).to_be_hidden()

        # 3. Legacy classification result without classification_summary falls back safely
        self.train_job_result = {
            "ok": True,
            "engine": "windows",
            "task_type": "classification",
            "model_name": "legacy_clf",
            "n_samples": 10,
            "cv_scores": {"kernel": 0.8, "trees": 0.8},
            "blocks": {"kernel": ["zao"]},
            "metrics": {"accuracy": 0.82, "f1_weighted": 0.81},
            "parity": [],
            "elapsed_sec": 1.0,
        }
        self.page.locator("#btn-run-train").click()
        expect(self.page.locator("#parity-svg-wrap")).to_contain_text("Classification model ready")

    def _open_validation(self):
        from app.validation import validate_holdout

        def audit(route):
            try:
                route.fulfill(json=validate_holdout(**route.request.post_data_json))
            except ValueError as exc:
                route.fulfill(status=400, json={"detail": str(exc)})

        self.page.route("**/api/holdout/validate", audit)
        self.page.locator("#holdout-validation > summary").click()

    def _download(self, selector):
        with self.page.expect_download() as download:
            self.page.locator(selector).click()
        return download.value.path().read_text(encoding="utf-8-sig")

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
    def test_charts_filter_rows_and_exports_keep_their_scope(self):
        self._open_validation()
        loc = self.page.locator
        loc("#va-esol").click()
        expect(loc("#va-chart .va-plot")).to_be_visible()
        hashes = json.loads(self._download("#va-json"))["sha256"]
        for source in ("current", "reference", "training"):
            with self.page.expect_download() as file:
                loc(f"#va-{source}-save").click()
            self.assertEqual(hashlib.sha256(file.value.path().read_bytes()).hexdigest(), hashes[source])
        loc("#va-model").select_option("b")
        loc("#va-mode").select_option("parity")
        loc("#va-cursor").press("End")
        expect(loc("#va-point")).to_contain_text("Ketoconazole")
        loc("#va-pick-point").click()
        expect(loc("#va-preview tbody tr")).to_have_count(1)
        selected, = csv.DictReader(io.StringIO(self._download("#va-filtered-csv")))
        self.assertEqual(selected["name"], "Ketoconazole")
        self.assertEqual(selected["row"], "7")
        self.assertEqual(len(list(csv.DictReader(io.StringIO(self._download("#va-csv"))))), 7)
        html = self._download("#va-html")
        self.assertNotIn("<script", html.lower())
        self.assertIn("default-src 'none'", html)
        self.assertIn("Carbamazepine", html)
        self.assertIn("Ketoconazole", html)
        self.assertEqual(html.count('<svg '), 2)
        loc("#va-slice").click()
        loc("#va-query").fill("NAPROXEN")
        loc("#va-sort").select_option("sourceOrder")
        loc("#btn-lang-toggle").click()
        expect(loc("#va-model")).to_have_value("b")
        expect(loc("#va-sort")).to_have_value("sourceOrder")
        expect(loc("#va-preview tbody tr")).to_have_count(1)
        expect(loc("#va-preview")).to_contain_text("Naproxen")
        loc("#va-group-details > summary").click()
        groups = list(csv.DictReader(io.StringIO(self._download("[data-unit-save]"))))
        self.assertEqual(len(groups), 6)
        self.assertEqual(sum(int(g["n"]) for g in groups), 7)
        loc("#va-groups [data-unit]").first.click()
        expect(loc("#va-query")).to_have_value("")
        expect(loc("#va-slice")).to_be_visible()
        loc("#va-bbb").click()
        expect(loc("#va-mode")).to_be_hidden()
        loc("#va-model").select_option("b")
        cell = loc("#va-chart .va-cell").first
        count = int(cell.inner_text())
        cell.click()
        expect(loc("#va-preview tbody tr")).to_have_count(count)
        expect(loc("#va-slice")).to_contain_text("B")
        loc("#va-filter-clear").click()
        expect(loc("#va-preview tbody tr")).to_have_count(10)

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
    def test_filtered_download_spans_pages_and_report_keeps_names_as_plain_text(self):
        self._open_validation()
        loc = self.page.locator
        rows = "".join(f"tag-{i},CC,1,{i}\n" for i in range(23))
        text = "name,smiles,actual,prediction\n<script>example</script>,O,1,2\n" + rows
        loc("#va-current").set_input_files({"name": "a.csv", "mimeType": "text/csv", "buffer": text.encode()})
        loc("#va-run").click()
        expect(loc("#va-preview tbody tr")).to_have_count(20)
        loc("#va-query").fill("tag-")
        loc("#va-next").click()
        expect(loc("#va-preview tbody tr")).to_have_count(3)
        records = list(csv.DictReader(io.StringIO(self._download("#va-filtered-csv"))))
        self.assertEqual(len(records), 23)
        self.assertEqual(records[0]["name"], "tag-22")
        html = self._download("#va-html")
        self.assertIn("&lt;script&gt;example&lt;/script&gt;", html)
        self.assertNotIn("<script", html.lower())
        loc("#va-query").fill("missing")
        expect(loc("#va-filtered-csv")).to_be_disabled()
        expect(loc("#va-studio")).to_be_disabled()

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
    def test_large_confusion_and_group_views_paginate_without_losing_selection_identity(self):
        self._open_validation()
        loc = self.page.locator
        text = "smiles,actual,prediction,group,name\n" + "".join(
            f"O,L{i:02},L{i:02},g{i:02},molecule_{i:02}\n" for i in range(36)
        )
        loc("#va-current").set_input_files({"name": "large.csv", "mimeType": "text/csv", "buffer": text.encode()})
        loc("#va-task").select_option("classification")
        loc("#va-group").select_option("provided")
        loc("#va-run").click()
        expect(loc("#va-chart .va-cell")).to_have_count(25)
        expect(loc('#va-insights .va-page-tools [role="status"]')).to_have_count(0)
        loc('[data-page="pairs"][data-step="1"]').click()
        expect(loc("#va-chart .va-cell")).to_have_count(11)
        expect(loc('[data-page="pairs"][data-step="-1"]')).to_be_focused()
        expect(loc("#a11y-status-announcer")).to_contain_text("2 / 2 · 36")
        loc("#va-chart .va-cell").first.click()
        expect(loc("#va-preview tbody tr")).to_have_count(1)
        expect(loc("#va-preview")).to_contain_text("molecule_25")
        loc('[data-page="classes"][data-step="1"]').click()
        expect(loc("#va-chart table").last.locator("tbody tr")).to_have_count(11)
        expect(loc("#a11y-status-announcer")).to_contain_text("2 / 2 · 36")
        loc("#va-group-details > summary").click()
        expect(loc("#va-groups [data-unit]")).to_have_count(10)
        loc('[data-page="units"][data-step="1"]').click()
        expect(loc("#a11y-status-announcer")).to_contain_text("2 / 4 · 36")
        loc("#va-groups [data-unit]").first.click()
        expect(loc("#va-preview")).to_contain_text("molecule_10")
        html = self._download("#va-html")
        self.assertIn("molecule_35", html)
        self.assertNotIn("data-page=", html)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(self._download("[data-unit-save]"))))), 36)

    def test_holdout_pagination_announces_via_shared_status_announcer_without_ephemeral_live_regions(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.validation import validate_holdout

        text = "smiles,actual,prediction,group,name\n" + "".join(
            f"C{i:02},L{i:02},L{i:02},g{i:02},molecule_{i:02}\n" for i in range(36)
        )
        fake_rdkit = SimpleNamespace(rdBase=SimpleNamespace(rdkitVersion="test"))
        with (
            patch.dict(sys.modules, {"rdkit": fake_rdkit}),
            patch("app.validation.structure_keys", side_effect=lambda s: (s, s)),
            patch("app.validation._parent_key", side_effect=lambda s: s),
        ):
            payload = validate_holdout(
                text,
                reference_csv=text,
                task_type="classification",
                grouping="provided",
                resamples=0,
            )

        self.page.route("**/api/holdout/validate", lambda route: route.fulfill(json=payload))
        loc = self.page.locator
        loc("#holdout-validation > summary").click()
        loc("#va-current").set_input_files({"name": "large.csv", "mimeType": "text/csv", "buffer": text.encode()})
        loc("#va-task").select_option("classification")
        loc("#va-group").select_option("provided")
        loc("#va-run").click()

        expect(loc("#va-chart .va-cell")).to_have_count(25)
        expect(loc('#va-insights .va-page-tools [role="status"]')).to_have_count(0)
        expect(loc("#va-insights .va-page-tools .va-page-info")).to_have_count(3)
        expect(loc("#a11y-status-announcer")).not_to_contain_text("1 / 2 · 36")

        pairs_label = loc('[data-page="pairs"]').first.locator("xpath=ancestor::div[contains(@class,'va-page-tools')]").get_attribute("aria-label")
        loc('[data-page="pairs"][data-step="1"]').click()
        expect(loc("#va-chart .va-cell")).to_have_count(11)
        expect(loc('[data-page="pairs"][data-step="-1"]')).to_be_focused()
        expect(loc("#a11y-status-announcer")).to_have_text(f"{pairs_label}: 2 / 2 · 36")

        classes_label = loc('[data-page="classes"]').first.locator("xpath=ancestor::div[contains(@class,'va-page-tools')]").get_attribute("aria-label")
        loc('[data-page="classes"][data-step="1"]').click()
        expect(loc("#va-chart table").last.locator("tbody tr")).to_have_count(11)
        expect(loc('[data-page="classes"][data-step="-1"]')).to_be_focused()
        expect(loc("#a11y-status-announcer")).to_have_text(f"{classes_label}: 2 / 2 · 36")

        loc("#va-group-details > summary").click()
        expect(loc("#va-groups [data-unit]")).to_have_count(10)
        units_label = loc('[data-page="units"]').first.locator("xpath=ancestor::div[contains(@class,'va-page-tools')]").get_attribute("aria-label")
        loc('[data-page="units"][data-step="1"]').click()
        expect(loc('[data-page="units"][data-step="1"]')).to_be_focused()
        expect(loc("#a11y-status-announcer")).to_have_text(f"{units_label}: 2 / 4 · 36")

        # Switching models resets pagination silently without unsolicited page announcements.
        self.page.evaluate("window.ZAO_ANNOUNCE.clear()")
        loc("#va-model").select_option("b")
        expect(loc("#va-chart .va-cell")).to_have_count(25)
        self.page.wait_for_timeout(150)
        expect(loc("#a11y-status-announcer")).to_have_text("")

    def test_holdout_cancel_discards_late_response_and_keeps_inputs(self):
        pending = []
        self.page.route("**/api/holdout/validate", lambda route: pending.append(route))
        loc = self.page.locator
        loc("#holdout-validation > summary").click()
        with self.page.expect_request("**/api/holdout/validate"):
            loc("#va-esol").click()
        loc("#va-cancel").click()
        expect(loc("#va-status")).to_contain_text("Inputs retained")
        expect(loc("#va-run")).to_be_enabled()
        expect(loc("#va-results")).to_be_hidden()
        pending[0].fulfill(status=400, json={"detail": "stale"})
        with self.page.expect_request("**/api/holdout/validate"):
            loc("#va-run").click()
        self.assertEqual(pending[0].request.post_data_json, pending[1].request.post_data_json)
        pending[1].fulfill(status=400, json={"detail": "new error"})
        expect(loc("#va-status")).to_contain_text("new error")
        expect(loc("#va-results")).to_be_hidden()

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
    def test_holdout_validation_for_both_tasks_download_filter_and_reset(self):
        self._open_validation()
        self.page.locator("#va-esol").click()
        expect(self.page.locator("#va-summary")).to_contain_text("Spearman")
        expect(self.page.locator("#va-preview tbody tr")).to_have_count(7)
        self.page.locator("button[data-loss=worse]").click()
        expect(self.page.locator("#va-filter")).to_have_value("worse")
        with self.page.expect_download() as download:
            self.page.locator("#va-json").click()
        report = json.loads(download.value.path().read_bytes())
        self.assertEqual(report["statistics"]["n_groups"], 6)
        self.assertEqual(report["statistics"]["metrics"]["mae"]["valid_delta_resamples"], 1000)
        self.assertEqual(len(report["rows"]), 7)
        self.page.locator("#va-bbb").click()
        expect(self.page.locator("#va-summary")).to_contain_text("MCC")
        expect(self.page.locator("#va-preview tbody tr")).to_have_count(10)
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#va-summary")).to_contain_text("平衡准确率")
        self.page.locator("#va-seed").fill("123")
        expect(self.page.locator("#va-results")).to_be_hidden()
        self.page.locator("#va-reset").click()
        expect(self.page.locator("#va-run")).to_be_disabled()

        data = "name,smiles,actual,prediction\n" + "".join(
            f"=name{i},C,0,{i}\n" for i in range(23)
        )
        self.page.locator("#va-current").set_input_files(
            {"name": "test.csv", "mimeType": "text/csv", "buffer": data.encode()}
        )
        self.page.locator("#va-run").click()
        expect(self.page.locator("#va-preview tbody tr")).to_have_count(20)
        self.page.locator("#va-next").click()
        expect(self.page.locator("#va-preview tbody tr")).to_have_count(3)
        with self.page.expect_download() as download:
            self.page.locator("#va-csv").click()
        exported = download.value.path().read_text(encoding="utf-8")
        self.assertEqual(len(exported.splitlines()), 24)
        self.assertIn("'=name0", exported)
        self.page.locator("#va-reference").set_input_files(
            {"name": "ref.csv", "mimeType": "text/csv", "buffer": data.encode()}
        )
        self.page.locator("#va-run").click()
        expect(self.page.locator("#va-status")).to_contain_text("duplicate structure")
        expect(self.page.locator("#va-results")).to_be_hidden()

    def test_full_holdout_handoff_ignores_triage_filter(self):
        self.page.locator("#pred-model-select").select_option("demo_model")
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC")
        self.predict_job_result = {
            "ok": True, "engine": "windows", "task_type": "regression", "elapsed_sec": 0.1,
            "output_csv_name": "snapshot.csv", "target_col": "logS", "n_evaluated": 2,
            "rows": [
                {"index": 0, "smiles": "CCO", "name": "A", "actual": 0, "prediction": 1e-8, "residual": 1e-8},
                {"index": 1, "smiles": "CCC", "name": "B", "actual": 0, "prediction": 2, "residual": 2},
            ],
        }
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#va-use")).to_be_visible()
        self.page.locator("#pred-filter-resid-min").fill("1")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(1)
        self.page.locator("#va-use").click()
        expect(self.page.locator("#va-target")).to_have_value("logS")
        with self.page.expect_request("**/api/holdout/validate") as request:
            self.page.locator("#va-run").click()
        payload = request.value.post_data_json
        self.assertIn("A,CCO,1e-8,0", payload["current_csv"])
        self.assertIn("B,CCC,2,0", payload["current_csv"])

    def test_last_prediction_can_be_compared_against_a_file(self):
        loc = self.page.locator
        loc("#pred-model-select").select_option("demo_model")
        loc("#pred-smiles-input").fill("CCO\nCCC")
        self.predict_job_result = {
            "ok": True, "engine": "windows", "task_type": "regression", "elapsed_sec": 0.1,
            "output_csv_name": "recent.csv", "target_col": "logS", "n_evaluated": 2,
            "rows": [
                {"index": 0, "smiles": "CCO", "name": "A", "actual": 0, "prediction": 1, "residual": 1},
                {"index": 1, "smiles": "CCC", "name": "B", "actual": 0, "prediction": 2, "residual": 2},
            ],
        }
        loc("#btn-run-predict").click()
        expect(loc("#va-use")).to_be_visible()
        loc("#holdout-validation > summary").click()
        expect(loc("#va-latest-b")).to_be_hidden()
        data = b"smiles,actual,prediction\nCCC,0,3\nCCO,0,4"
        loc("#va-current").set_input_files({"name": "a.csv", "mimeType": "text/csv", "buffer": data})
        loc("#va-task").select_option("classification")
        loc("#va-latest-b").click()
        expect(loc("#va-status")).to_contain_text("tasks differ")
        expect(loc("#va-reference-clear")).to_be_hidden()
        loc("#va-task").select_option("regression")
        loc("#va-latest-b").click()
        expect(loc("#va-task")).to_be_disabled()
        expect(loc("#va-reference-name")).to_contain_text("recent.csv")
        expect(loc("#va-current-save")).to_be_hidden()
        with self.page.expect_download() as download:
            loc("#va-reference-save").click()
        snapshot = download.value.path().read_bytes()
        with self.page.expect_request("**/api/holdout/validate") as request:
            loc("#va-run").click()
        payload = request.value.post_data_json
        self.assertEqual(payload["current_csv"], data.decode())
        self.assertIn("A,CCO,1,0", payload["reference_csv"])
        self.assertEqual(snapshot, payload["reference_csv"].encode("utf-8"))
        self.assertIsNone(payload["training_csv"])

    def test_predict_holdout_controls_sorting_and_error_triage(self):
        self.page.locator("#pred-model-select").select_option("demo_model")
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC\nCCN")

        # 1. Unlabeled predict hides holdout sort options & error triage group
        self.predict_job_result = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.2,
            "output_csv_name": "pred_unlabeled.csv",
            "rows": [
                {"index": 0, "name": "M1", "smiles": "CCO", "prediction": 1.0, "applicability": "in_domain"},
                {"index": 1, "name": "M2", "smiles": "CCC", "prediction": 2.0, "applicability": "in_domain"},
            ],
        }
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-holdout-filter-group")).to_be_hidden()
        self.assertTrue(self.page.locator('#pred-sort-select option[value="resid_abs_desc"]').is_hidden())

        # 2. Regression holdout enables residual sorting & high-residual filtering
        self.predict_job_result = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.3,
            "output_csv_name": "pred_reg_holdout.csv",
            "target_col": "logS",
            "task_type": "regression",
            "n_evaluated": 3,
            "metrics": {"r2": 0.72, "rmse": 0.8, "mae": 0.6},
            "rows": [
                {"index": 0, "name": "SmallErr", "smiles": "CCO", "prediction": 1.1, "actual": 1.0, "residual": 0.1, "applicability": "in_domain"},
                {"index": 1, "name": "HugeNegErr", "smiles": "CCC", "prediction": 0.2, "actual": 2.0, "residual": -1.8, "applicability": "in_domain"},
                {"index": 2, "name": "MidErr", "smiles": "CCN", "prediction": 2.9, "actual": 2.0, "residual": 0.9, "applicability": "in_domain"},
            ],
        }
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-holdout-filter-group")).to_be_visible()
        expect(self.page.locator("#pred-filter-resid-min")).to_be_visible()

        self.page.locator("#pred-sort-select").select_option("resid_abs_desc")
        names_desc = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_inner_texts()
        self.assertEqual(names_desc, ["HugeNegErr", "MidErr", "SmallErr"])

        self.page.locator("#pred-sort-select").select_option("resid_abs_asc")
        names_asc = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_inner_texts()
        self.assertEqual(names_asc, ["SmallErr", "MidErr", "HugeNegErr"])

        self.page.locator("#pred-filter-error").select_option("errors_only")
        names_high = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_inner_texts()
        self.assertEqual(names_high, ["MidErr", "HugeNegErr"])

        self.page.locator("#pred-filter-resid-min").fill("1.5")
        names_custom = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_inner_texts()
        self.assertEqual(names_custom, ["HugeNegErr"])

        # 3. Classification holdout renders confusion matrix and filters misclassified rows
        self.predict_job_result = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.3,
            "output_csv_name": "pred_clf_holdout.csv",
            "target_col": "activity",
            "task_type": "classification",
            "n_evaluated": 3,
            "metrics": {"accuracy": 0.6667, "f1_weighted": 0.6667},
            "classification_summary": {
                "labels": ["active", "inactive"],
                "confusion_matrix": [[1, 1], [0, 1]],
                "per_class": [
                    {"label": "active", "precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2},
                    {"label": "inactive", "precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 1},
                ],
                "total": 3,
            },
            "rows": [
                {"index": 0, "name": "Right1", "smiles": "CCO", "prediction": "active", "actual": "active", "residual": 0, "applicability": "in_domain"},
                {"index": 1, "name": "Wrong1", "smiles": "CCC", "prediction": "inactive", "actual": "active", "residual": 1, "applicability": "in_domain"},
                {"index": 2, "name": "Right2", "smiles": "CCN", "prediction": "inactive", "actual": "inactive", "residual": 0, "applicability": "in_domain"},
            ],
        }
        self.page.locator("#pred-filter-error").select_option("all")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-holdout-clf-summary .clf-matrix-table")).to_be_visible()
        expect(self.page.locator("#pred-filter-resid-min")).to_be_hidden()

        self.page.locator("#pred-filter-error").select_option("errors_only")
        names_mis = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_inner_texts()
        self.assertEqual(names_mis, ["Wrong1"])

    def test_predict_triage_reset_controls_and_new_run_or_history_clear(self):
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC\nCCN\nc1ccccc1")

        # Run A: 105 regression holdout rows (spans 2 pages; TABLE_PAGE_SIZE=100)
        run_a_rows = [
            {
                "index": i,
                "name": f"A{i + 1}",
                "smiles": "CCO" if i % 2 == 0 else "CCC",
                "prediction": round(1.0 + i * 0.1, 2) if i != 0 else "NaN",
                "actual": 1.0,
                "residual": round(i * 0.1, 2) if i != 0 else "",
                "applicability": "in_domain" if i % 2 == 0 else "novel_scaffold",
            }
            for i in range(105)
        ]
        self.predict_job_result = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.2,
            "output_csv_name": "pred_run_a.csv",
            "target_col": "logS",
            "task_type": "regression",
            "n_evaluated": 104,
            "metrics": {"r2": 0.85, "rmse": 0.5, "mae": 0.4},
            "rows": run_a_rows,
        }
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#btn-pred-reset-filters")).to_be_disabled()
        expect(self.page.locator("#pred-active-filter-count")).to_be_hidden()

        # Navigate to page 2, then apply all 8 triage filters
        self.page.locator("#btn-pred-next").click()
        expect(self.page.locator("#pred-page-info")).to_contain_text("2 / 2")

        self.page.locator("#pred-sort-select").select_option("pred_desc")
        self.page.locator("#pred-filter-exclude-nan").check()
        self.page.locator("#pred-filter-error").select_option("errors_only")
        self.page.locator("#pred-filter-resid-min").fill("0.2")
        self.page.locator("#pred-filter-applicability").select_option("in_domain")
        self.page.locator("#pred-filter-min").fill("1.0")
        self.page.locator("#pred-filter-max").fill("12.0")
        self.page.locator("#pred-filter-top-n").fill("5")

        expect(self.page.locator("#btn-pred-reset-filters")).to_be_enabled()
        expect(self.page.locator("#pred-active-filter-count")).to_be_visible()
        expect(self.page.locator("#pred-active-filter-count")).to_have_text("8 active")

        # Language switch preserves active filters and localizes button + active count indicator
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#btn-pred-reset-filters")).to_have_text("重置筛选")
        expect(self.page.locator("#pred-active-filter-count")).to_have_text("已启用 8 项筛选")
        expect(self.page.locator("#pred-sort-select")).to_have_value("pred_desc")
        expect(self.page.locator("#pred-filter-exclude-nan")).to_be_checked()
        expect(self.page.locator("#pred-filter-min")).to_have_value("1.0")
        expect(self.page.locator("#pred-filter-max")).to_have_value("12.0")
        expect(self.page.locator("#pred-filter-top-n")).to_have_value("5")
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#btn-pred-reset-filters")).to_have_text("Reset filters")
        expect(self.page.locator("#pred-active-filter-count")).to_have_text("8 active")

        # Toolbar Reset filters clears all 8 controls, resets pagination to page 1, and restores all rows
        self.page.locator("#btn-pred-reset-filters").click()
        expect(self.page.locator("#pred-sort-select")).to_have_value("raw")
        expect(self.page.locator("#pred-filter-exclude-nan")).not_to_be_checked()
        expect(self.page.locator("#pred-filter-error")).to_have_value("all")
        expect(self.page.locator("#pred-filter-resid-min")).to_have_value("")
        expect(self.page.locator("#pred-filter-applicability")).to_have_value("all")
        expect(self.page.locator("#pred-filter-min")).to_have_value("")
        expect(self.page.locator("#pred-filter-max")).to_have_value("")
        expect(self.page.locator("#pred-filter-top-n")).to_have_value("")
        expect(self.page.locator("#btn-pred-reset-filters")).to_be_disabled()
        expect(self.page.locator("#pred-active-filter-count")).to_be_hidden()
        expect(self.page.locator("#pred-page-info")).to_contain_text("1 / 2")
        expect(self.page.locator("#pred-bridge-meta")).to_contain_text("105 of 105")

        # Keyboard Enter and Space on focused #btn-pred-reset-filters disable the button
        # and relocate focus to #pred-sort-select instead of dropping to document.body.
        reset_btn = self.page.locator("#btn-pred-reset-filters")
        sort_select = self.page.locator("#pred-sort-select")
        min_input = self.page.locator("#pred-filter-min")

        min_input.fill("1.0")
        expect(reset_btn).to_be_enabled()
        reset_btn.focus()
        expect(reset_btn).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(reset_btn).to_be_disabled()
        expect(sort_select).to_be_focused()

        self.page.locator("#pred-filter-exclude-nan").check()
        expect(reset_btn).to_be_enabled()
        reset_btn.focus()
        expect(reset_btn).to_be_focused()
        self.page.keyboard.press("Space")
        expect(reset_btn).to_be_disabled()
        expect(sort_select).to_be_focused()

        # Clearing a filter directly in #pred-filter-min disables #btn-pred-reset-filters
        # without stealing focus away from #pred-filter-min.
        min_input.focus()
        min_input.fill("2.5")
        expect(reset_btn).to_be_enabled()
        min_input.fill("")
        expect(reset_btn).to_be_disabled()
        expect(min_input).to_be_focused()

        # Filter until zero rows match -> inline Reset filters button appears and restores full table
        self.page.locator("#pred-filter-min").fill("999")
        inline_reset = self.page.locator('#pred-result-tbody [data-action="reset-predict-filters"]')
        expect(inline_reset).to_be_visible()
        expect(inline_reset).to_have_text("Reset filters")
        expect(self.page.locator("#pred-bridge-meta")).to_contain_text("0 of 0")

        inline_reset.click()
        expect(self.page.locator("#pred-filter-min")).to_have_value("")
        expect(self.page.locator("#btn-pred-reset-filters")).to_be_disabled()
        expect(self.page.locator("#pred-bridge-meta")).to_contain_text("105 of 105")

        # Apply strict filters on Run A, then run Run B -> all 8 controls reset and full Run B rows are visible
        self.page.locator("#pred-sort-select").select_option("pred_desc")
        self.page.locator("#pred-filter-exclude-nan").check()
        self.page.locator("#pred-filter-error").select_option("errors_only")
        self.page.locator("#pred-filter-resid-min").fill("2.0")
        self.page.locator("#pred-filter-applicability").select_option("novel_only")
        self.page.locator("#pred-filter-min").fill("50")
        self.page.locator("#pred-filter-max").fill("100")
        self.page.locator("#pred-filter-top-n").fill("1")

        self.predict_job_result = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.2,
            "output_csv_name": "pred_run_b.csv",
            "target_col": "pIC50",
            "task_type": "regression",
            "n_evaluated": 3,
            "metrics": {"r2": 0.91, "rmse": 0.2, "mae": 0.15},
            "rows": [
                {"index": 0, "name": "B1", "smiles": "CCO", "prediction": 0.5, "actual": 0.4, "residual": 0.1, "applicability": "in_domain"},
                {"index": 1, "name": "B2", "smiles": "CCC", "prediction": 0.8, "actual": 0.9, "residual": -0.1, "applicability": "in_domain"},
                {"index": 2, "name": "B3", "smiles": "CCN", "prediction": 1.2, "actual": 1.0, "residual": 0.2, "applicability": "novel_scaffold"},
            ],
        }
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-bridge-meta")).to_contain_text("3 of 3")
        expect(self.page.locator("#pred-sort-select")).to_have_value("raw")
        expect(self.page.locator("#pred-filter-exclude-nan")).not_to_be_checked()
        expect(self.page.locator("#pred-filter-error")).to_have_value("all")
        expect(self.page.locator("#pred-filter-resid-min")).to_have_value("")
        expect(self.page.locator("#pred-filter-applicability")).to_have_value("all")
        expect(self.page.locator("#pred-filter-min")).to_have_value("")
        expect(self.page.locator("#pred-filter-max")).to_have_value("")
        expect(self.page.locator("#pred-filter-top-n")).to_have_value("")
        expect(self.page.locator("#btn-pred-reset-filters")).to_be_disabled()
        expect(self.page.locator("#pred-active-filter-count")).to_be_hidden()

        # Verify downstream handoff (sendPredictTo -> Encode) receives all 3 unfiltered rows of Run B
        self.page.locator("#btn-pred-to-encode").click()
        expect(self.page.locator("#panel-encode")).to_be_visible()
        enc_val = self.page.locator("#encode-smiles-input").input_value()
        self.assertIn("B1,CCO", enc_val)
        self.assertIn("B2,CCC", enc_val)
        self.assertIn("B3,CCN", enc_val)

        # Go back to Train/Predict, set filters on Run B, then reopen Run C from History -> resets all 8 controls
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-filter-min").fill("9.9")
        self.page.locator("#pred-filter-top-n").fill("1")
        self.page.locator("#pred-filter-exclude-nan").check()
        expect(self.page.locator("#pred-bridge-meta")).to_contain_text("0 of 0")

        self.history_items = [
            {
                "job_id": "hist_pred_c",
                "kind": "predict",
                "status": "done",
                "created_at": "2026-12-15 11:00:00",
                "summary": {"model": "demo_model"},
                "params": {},
                "outputs": [],
            }
        ]
        self.history_results["hist_pred_c"] = {
            "kind": "predict",
            "result": {
                "ok": True,
                "engine": "windows",
                "elapsed_sec": 0.1,
                "output_csv_name": "pred_run_c.csv",
                "rows": [
                    {"index": 0, "name": "C1", "smiles": "CCO", "prediction": -1.5, "applicability": "in_domain"},
                    {"index": 1, "name": "C2", "smiles": "CCN", "prediction": -0.5, "applicability": "in_domain"},
                ],
            },
        }
        self.page.locator("#tab-btn-history").click()
        summary = self.page.locator("#history-list details summary").first
        expect(summary).to_be_visible()
        summary.click()
        view_btn = self.page.locator('[data-view-result="hist_pred_c"]')
        expect(view_btn).to_be_visible()
        view_btn.click()

        expect(self.page.locator("#panel-train")).to_be_visible()
        expect(self.page.locator("#pred-bridge-meta")).to_contain_text("2 of 2")
        expect(self.page.locator("#pred-filter-min")).to_have_value("")
        expect(self.page.locator("#pred-filter-top-n")).to_have_value("")
        expect(self.page.locator("#pred-filter-exclude-nan")).not_to_be_checked()
        expect(self.page.locator("#btn-pred-reset-filters")).to_be_disabled()
        expect(self.page.locator("#pred-active-filter-count")).to_be_hidden()
        names_c = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_inner_texts()
        self.assertEqual(names_c, ["C1", "C2"])


if __name__ == "__main__":
    unittest.main()
