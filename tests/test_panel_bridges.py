"""Regression and browser E2E tests for panel sort, filter, selection, and bridge bars."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
SERVER_PY = ROOT / "app" / "server.py"


class PanelBridgeStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = INDEX_HTML.read_text(encoding="utf-8")
        cls.app = APP_JS.read_text(encoding="utf-8")
        cls.server = SERVER_PY.read_text(encoding="utf-8")

    def test_predict_and_scaffold_bridge_controls_exist(self):
        for el_id in (
            "pred-sort-select",
            "pred-filter-exclude-nan",
            "pred-filter-applicability",
            "pred-applicability-th",
            "pred-filter-min",
            "pred-filter-max",
            "pred-filter-top-n",
            "pred-bridge-bar",
            "pred-bridge-meta",
            "pred-select-all",
            "btn-pred-select-all",
            "btn-pred-clear",
            "btn-pred-to-encode",
            "btn-pred-to-scaffold",
            "btn-pred-to-cluster",
            "btn-pred-to-search",
            "btn-pred-to-studio",
            "btn-encode-to-studio",
            "btn-scaffold-to-studio",
            "btn-send-zao-studio",
            "btn-search-to-studio",
            "btn-cluster-to-studio",
            "btn-cluster-member-to-studio",
            "pred-pagination",
            "btn-pred-prev",
            "pred-page-info",
            "btn-pred-next",
            "scaffold-csv-target-col",
            "scaffold-bridge-bar",
            "scaffold-bridge-meta",
            "scaffold-split-filter",
            "scaffold-select-all",
            "scaffold-target-th",
            "btn-scaffold-select-all",
            "btn-scaffold-clear",
            "btn-scaffold-to-train",
            "btn-scaffold-to-predict",
            "btn-scaffold-to-encode",
            "scaffold-pagination",
            "btn-scaffold-prev",
            "scaffold-page-info",
            "btn-scaffold-next",
            "egmof-select-all-linkers",
            "egmof-linker-bridge-meta",
            "btn-egmof-linker-select-all",
            "btn-egmof-linker-clear",
            "egmof-mof-pagination",
            "btn-egmof-mof-prev",
            "btn-egmof-mof-next",
            "egmof-linker-preview-note",
            "egmof-linker-table-pagination",
            "btn-egmof-linker-table-prev",
            "btn-egmof-linker-table-next",
            "btn-search-select-all",
            "btn-search-clear",
            "btn-cluster-select-all",
            "btn-cluster-clear",
            "encode-status-filter",
            "encode-search-input",
            "encode-select-all",
            "encode-selection-meta",
            "btn-encode-select-all",
            "btn-encode-clear",
            "btn-encode-export-csv",
            "btn-encode-copy-smiles",
            "btn-encode-to-predict",
            "btn-encode-to-scaffold",
            "btn-pred-export-csv",
            "btn-pred-copy-smiles",
            "btn-scaffold-export-csv",
            "btn-scaffold-copy-smiles",
            "btn-egmof-export-csv",
            "btn-egmof-copy-smiles",
            "btn-search-export-csv",
            "btn-search-copy-smiles",
            "btn-cluster-export-csv",
            "btn-cluster-copy-smiles",
            "dl-enc-csv",
            "dl-pred-csv",
            "dl-scaf-csv",
            "dl-egmof-linkers-csv",
            "dl-search-csv",
            "dl-cluster-csv",
        ):
            self.assertIn(f'id="{el_id}"', self.index, f"missing #{el_id} in index.html")

    def test_server_scaffold_model_and_csv_sanitization(self):
        schemas_src = (Path(__file__).resolve().parents[1] / "app" / "schemas.py").read_text(encoding="utf-8")
        self.assertIn("targets: list[str | float | int | None] | None", schemas_src)
        self.assertIn("target_col: str | None", schemas_src)
        self.assertIn("csv_header = sanitize_csv_row(fields)", self.server)

    def test_single_molecule_quick_actions_wiring_and_i18n(self):
        i18n_src = (STATIC / "i18n.js").read_text(encoding="utf-8")
        css_src = (STATIC / "glass.css").read_text(encoding="utf-8")
        for token in (
            "function renderMoleculeCardActions(",
            'action === "studio"',
            'action === "wavelens"',
            'data-parity-action="wavelens"',
            "STUDIO_ICON_SVG",
            "WAVELENS_ICON_SVG",
            'renderSmilesCell(r.smiles, { name: r.name, returnTarget: "encode" })',
            'renderSmilesCell(r.smiles, { name: r.name, returnTarget: "pred" })',
            'renderSmilesCell(r.smiles, { name: r.name, returnTarget: "scaffold" })',
            'renderSmilesCell(item.capped_smiles, { name: item.linker_id, returnTarget: "egmof" })',
        ):
            self.assertIn(token, self.app)
        for key in (
            "handoff.card_studio",
            "handoff.card_wavelens",
            "handoff.card_studio_title",
            "handoff.card_wavelens_title",
            "handoff.cell_studio_aria",
            "handoff.cell_wavelens_aria",
            "train.parity_action_wavelens",
        ):
            self.assertEqual(i18n_src.count(f'"{key}"'), 2, f"expected bilingual i18n key {key}")
        self.assertIn(".smiles-action-btn", css_src)
        self.assertIn("flex-wrap: wrap;", css_src)


class ScaffoldTargetApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import fastapi  # noqa: F401
            import httpx  # noqa: F401
            import numpy  # noqa: F401
            from fastapi.testclient import TestClient
        except ImportError as exc:
            raise unittest.SkipTest(f"runtime HTTP dependencies not installed: {exc}") from exc

        cls.tmp = Path(tempfile.mkdtemp(prefix="zao_scaffold_target_"))
        cls._env_patch = mock.patch.dict(os.environ, {"ZAO_OUTPUTS_DIR": str(cls.tmp / "outputs")})
        cls._env_patch.start()

        import app.server as srv

        cls.server = srv
        cls._orig = (srv.OUTPUTS_DIR, srv.MODELS_DIR, srv.JOBS_DIR)
        srv.OUTPUTS_DIR = cls.tmp / "outputs"
        srv.MODELS_DIR = cls.tmp / "models"
        srv.JOBS_DIR = cls.tmp / "jobs"
        for d in (srv.OUTPUTS_DIR, srv.MODELS_DIR, srv.JOBS_DIR, srv.JOBS_DIR / "history"):
            d.mkdir(parents=True, exist_ok=True)
        cls.client = TestClient(srv.app)

    @classmethod
    def tearDownClass(cls):
        cls.server.OUTPUTS_DIR, cls.server.MODELS_DIR, cls.server.JOBS_DIR = cls._orig
        cls._env_patch.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _download_csv_rows(self, filename: str) -> list[list[str]]:
        resp = self.client.get(f"/api/download/outputs/{filename}")
        self.assertEqual(resp.status_code, 200)
        return list(csv.reader(io.StringIO(resp.text)))

    def test_scaffold_without_targets_is_backward_compatible(self):
        fake_groups = lambda smiles, scaffold="generic": [  # noqa: E731
            "c1ccccc1" if "c1ccccc1" in s else "" for s in smiles
        ]
        with mock.patch.object(self.server, "scaffold_groups", side_effect=fake_groups):
            resp = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": ["c1ccccc1", "CCO"],
                    "names": ["Benzene", "Ethanol"],
                    "split_mode": "shuffle",
                    "test_size": 0.5,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertNotIn("target_col", data)
        self.assertNotIn("target_profile", data)
        self.assertNotIn("split_stats", data)
        self.assertNotIn("warnings", data)
        self.assertNotIn("target", data["rows"][0])
        csv_rows = self._download_csv_rows(data["output_csv_name"])
        self.assertEqual(csv_rows[0], ["name", "smiles", "scaffold", "split"])

    def test_scaffold_classification_and_regression_diagnostics_and_seed(self):
        fake_groups = lambda smiles, scaffold="generic": [f"scaf_{i}" for i in range(len(smiles))]  # noqa: E731
        smiles = [f"C{'C' * i}O" for i in range(6)]
        names = [f"Mol_{i}" for i in range(6)]
        with mock.patch.object(self.server, "scaffold_groups", side_effect=fake_groups):
            # Default seed omitted vs explicit seed=42 must match identically
            r_default = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": ["0", "0", "0", "1", "1", "1"],
                    "target_col": "active",
                    "split_mode": "shuffle",
                    "test_size": 0.34,
                },
            )
            r_42 = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": ["0", "0", "0", "1", "1", "1"],
                    "target_col": "active",
                    "split_mode": "shuffle",
                    "test_size": 0.34,
                    "seed": 42,
                },
            )
            r_other = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": ["0", "0", "0", "1", "1", "1"],
                    "target_col": "active",
                    "split_mode": "shuffle",
                    "test_size": 0.34,
                    "seed": 7,
                },
            )
            r_reg = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": [1.0, 1.5, 2.0, 2.5, 10.0, 12.0],
                    "target_col": "logS",
                    "split_mode": "shuffle",
                    "test_size": 0.34,
                },
            )
        self.assertEqual(r_default.status_code, 200, r_default.text)
        self.assertEqual(r_42.status_code, 200, r_42.text)
        self.assertEqual(r_other.status_code, 200, r_other.text)
        self.assertEqual(r_reg.status_code, 200, r_reg.text)

        d_def, d_42, d_other = r_default.json(), r_42.json(), r_other.json()
        self.assertEqual([r["split"] for r in d_def["rows"]], [r["split"] for r in d_42["rows"]])
        self.assertNotEqual([r["split"] for r in d_def["rows"]], [r["split"] for r in d_other["rows"]])
        self.assertEqual(d_def["target_profile"]["inferred_task"], "classification")
        self.assertEqual(len(d_def["split_stats"]), 2)
        self.assertIn("warnings", d_def)

        d_reg = r_reg.json()
        self.assertEqual(d_reg["target_profile"]["inferred_task"], "regression")
        self.assertEqual(len(d_reg["split_stats"]), 2)
        for st in d_reg["split_stats"]:
            self.assertIsNotNone(st["mean"])
            self.assertIsNotNone(st["std"])
            self.assertIsNotNone(st["median"])
            self.assertIsNotNone(st["min"])
            self.assertIsNotNone(st["max"])

    def test_scaffold_with_targets_preserves_json_and_sanitizes_csv(self):
        fake_groups = lambda smiles, scaffold="generic": [  # noqa: E731
            "c1ccccc1" if "c1ccccc1" in s else "" for s in smiles
        ]
        with mock.patch.object(self.server, "scaffold_groups", side_effect=fake_groups):
            resp = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": ["c1ccccc1", "CCO"],
                    "names": ["Benzene", "Ethanol"],
                    "targets": ["-2.13", "=1+1"],
                    "target_col": "logS",
                    "split_mode": "shuffle",
                    "test_size": 0.5,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["target_col"], "logS")
        by_smi = {r["smiles"]: r for r in data["rows"]}
        self.assertEqual(by_smi["c1ccccc1"]["target"], "-2.13")
        self.assertEqual(by_smi["CCO"]["target"], "=1+1")

        csv_rows = self._download_csv_rows(data["output_csv_name"])
        self.assertEqual(csv_rows[0], ["name", "smiles", "scaffold", "split", "logS"])
        csv_by_smi = {r[1]: r for r in csv_rows[1:]}
        self.assertEqual(csv_by_smi["c1ccccc1"][4], "-2.13")
        self.assertEqual(csv_by_smi["CCO"][4], "'=1+1")

    def test_labeled_scaffold_replay_preserves_columns_for_small_and_large_runs(self):
        smiles = ["c1ccccc1", "CCO"]
        names = ["Sample, A", "Sample B"]
        targets = ["-2.13", "=1+1"]
        for inline_limit in (500, 1):
            with (
                self.subTest(inline_limit=inline_limit),
                mock.patch.object(self.server.job_history, "MAX_INLINE_REPLAY_ROWS", inline_limit),
                mock.patch.object(self.server, "scaffold_groups", return_value=["ring", ""]),
            ):
                result = self.client.post("/api/scaffold", json={
                    "smiles": smiles, "names": names, "targets": targets, "target_col": "split",
                    "split_mode": "shuffle", "test_size": 0.5,
                })
                self.assertEqual(result.status_code, 200, result.text)
                filename = result.json()["output_csv_name"]
                self.assertEqual(self._download_csv_rows(filename)[0][-2:], ["split", "split_target"])
                records = self.client.get("/api/history?kind=scaffold").json()["records"]
                rec = next(r for r in records if r["replay"]["source_csv"] == filename)
                self.assertEqual("targets" in rec["replay"], inline_limit >= len(smiles))
                url = f"/api/history/{rec['job_id']}?restore_inputs=true"
                detail = self.client.get(url)
                self.assertEqual(detail.status_code, 200, detail.text)
                replay = detail.json()["replay"]
                self.assertEqual((replay["names"], replay["smiles"], replay["targets"]), (names, smiles, targets))
                self.assertEqual(replay["target_col"], "split")

    def test_scaffold_rejects_mismatched_targets_length(self):
        resp = self.client.post(
            "/api/scaffold",
            json={
                "smiles": ["c1ccccc1", "CCO"],
                "targets": [-2.13],
                "target_col": "logS",
            },
        )
        self.assertEqual(resp.status_code, 400)

    def test_scaffold_stratify_targets_kfold_and_shuffle_with_replay(self):
        # 12 distinct scaffolds (2 molecules each): first 6 scaffolds class 0, next 6 class 1
        smiles = [f"C{'C' * (i // 2)}O" for i in range(24)]
        names = [f"Mol_{i}" for i in range(24)]
        groups = [f"scaf_{i // 2}" for i in range(24)]
        clf_targets = ["0"] * 12 + ["1"] * 12
        reg_targets = [1.0 + (i // 2) * 2.0 for i in range(24)]

        def _assert_isolated(rows):
            seen = {}
            for r in rows:
                sc = r["scaffold"]
                if sc in seen:
                    self.assertEqual(seen[sc], r["split"])
                else:
                    seen[sc] = r["split"]

        with mock.patch.object(self.server, "scaffold_groups", return_value=groups):
            # K-Fold classification stratified
            r_kf_clf = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": clf_targets,
                    "target_col": "active",
                    "split_mode": "kfold",
                    "n_splits": 3,
                    "seed": 11,
                    "stratify_targets": True,
                },
            )
            self.assertEqual(r_kf_clf.status_code, 200, r_kf_clf.text)
            d_kf_clf = r_kf_clf.json()
            self.assertTrue(d_kf_clf["stratified"])
            self.assertEqual(d_kf_clf["strategy"], "stratified_group_kfold")
            self.assertTrue(d_kf_clf["warnings_cleared"])
            self.assertEqual(d_kf_clf["warnings"], [])
            _assert_isolated(d_kf_clf["rows"])

            # Verify history replay stores stratify_targets and seed and reproduces identical split
            records = self.client.get("/api/history?kind=scaffold").json()["records"]
            rec = next(r for r in records if r["replay"]["source_csv"] == d_kf_clf["output_csv_name"])
            self.assertTrue(rec["replay"]["stratify_targets"])
            self.assertEqual(rec["replay"]["seed"], 11)
            r_kf_replay = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": rec["replay"]["smiles"],
                    "names": rec["replay"]["names"],
                    "targets": rec["replay"]["targets"],
                    "target_col": rec["replay"]["target_col"],
                    "split_mode": rec["replay"]["split_mode"],
                    "n_splits": rec["replay"]["n_splits"],
                    "seed": rec["replay"]["seed"],
                    "stratify_targets": rec["replay"]["stratify_targets"],
                },
            )
            self.assertEqual(
                [r["split"] for r in r_kf_replay.json()["rows"]],
                [r["split"] for r in d_kf_clf["rows"]],
            )

            # K-Fold regression stratified (quantile binning)
            r_kf_reg = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": reg_targets,
                    "target_col": "logS",
                    "split_mode": "kfold",
                    "n_splits": 3,
                    "seed": 11,
                    "stratify_targets": True,
                },
            )
            self.assertEqual(r_kf_reg.status_code, 200, r_kf_reg.text)
            d_kf_reg = r_kf_reg.json()
            self.assertTrue(d_kf_reg["stratified"])
            self.assertEqual(d_kf_reg["strategy"], "quantile_stratified_group_kfold")
            self.assertTrue(d_kf_reg["warnings_cleared"])
            _assert_isolated(d_kf_reg["rows"])

            # Shuffle classification stratified
            r_sh_clf = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": clf_targets,
                    "target_col": "active",
                    "split_mode": "shuffle",
                    "test_size": 0.25,
                    "seed": 19,
                    "stratify_targets": True,
                },
            )
            self.assertEqual(r_sh_clf.status_code, 200, r_sh_clf.text)
            d_sh_clf = r_sh_clf.json()
            self.assertTrue(d_sh_clf["stratified"])
            self.assertEqual(d_sh_clf["strategy"], "stratified_group_shuffle")
            self.assertTrue(d_sh_clf["warnings_cleared"])
            _assert_isolated(d_sh_clf["rows"])

            # Shuffle regression stratified
            r_sh_reg = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "names": names,
                    "targets": reg_targets,
                    "target_col": "logS",
                    "split_mode": "shuffle",
                    "test_size": 0.25,
                    "seed": 19,
                    "stratify_targets": True,
                },
            )
            self.assertEqual(r_sh_reg.status_code, 200, r_sh_reg.text)
            d_sh_reg = r_sh_reg.json()
            self.assertTrue(d_sh_reg["stratified"])
            self.assertEqual(d_sh_reg["strategy"], "regression_balanced_group_shuffle")
            self.assertTrue(d_sh_reg["warnings_cleared"])
            _assert_isolated(d_sh_reg["rows"])

    def test_scaffold_stratify_fallbacks_and_dominant_scaffold_residual_warning(self):
        smiles = ["CCO", "CCCO", "c1ccccc1", "c1ccccc1C", "c1ccncc1", "c1ccncc1C"]
        groups = ["s1", "s1", "s2", "s3", "s4", "s5"]
        with mock.patch.object(self.server, "scaffold_groups", return_value=groups):
            # Missing targets -> fallback cleanly
            r_no_t = self.client.post(
                "/api/scaffold",
                json={"smiles": smiles, "split_mode": "shuffle", "test_size": 0.34, "stratify_targets": True},
            )
            self.assertEqual(r_no_t.status_code, 200, r_no_t.text)
            d_no_t = r_no_t.json()
            self.assertFalse(d_no_t["stratified"])
            self.assertEqual(d_no_t["stratification_status"], "fallback_no_targets")
            self.assertTrue(d_no_t["stratification_note"])

            # All blank targets -> fallback cleanly
            r_unlbl = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "targets": ["", None, "NaN", "NA", "", ""],
                    "split_mode": "kfold",
                    "n_splits": 3,
                    "stratify_targets": True,
                },
            )
            self.assertEqual(r_unlbl.status_code, 200, r_unlbl.text)
            d_unlbl = r_unlbl.json()
            self.assertFalse(d_unlbl["stratified"])
            self.assertEqual(d_unlbl["stratification_status"], "fallback_unlabeled")

            # Dominant scaffold holding all minority class "1" samples -> residual warning with explanation
            r_dom = self.client.post(
                "/api/scaffold",
                json={
                    "smiles": smiles,
                    "targets": ["1", "1", "0", "0", "0", "0"],
                    "target_col": "active",
                    "split_mode": "shuffle",
                    "test_size": 0.34,
                    "stratify_targets": True,
                },
            )
            self.assertEqual(r_dom.status_code, 200, r_dom.text)
            d_dom = r_dom.json()
            self.assertTrue(d_dom["stratified"])
            self.assertFalse(d_dom["warnings_cleared"])
            self.assertEqual(d_dom["stratification_status"], "applied_with_residual_warnings")
            self.assertTrue(d_dom["stratification_note"])
            # Dominant scaffold s1 stays together in one split
            s1_splits = {r["split"] for r in d_dom["rows"] if r["scaffold"] == "s1"}
            self.assertEqual(len(s1_splits), 1)


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class PanelBridgeBrowserTests(unittest.TestCase):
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
        self.page.set_default_timeout(5000)
        self.errors = []
        self.preflight_payloads = []
        self.scaffold_payloads = []
        self.egmof_extract_response = None
        self.encode_job_result = None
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
                "models": [{"name": "demo_esol", "task_type": "regression", "score_str": "R2=0.89"}],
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
            self.preflight_payloads.append(route.request.post_data_json)
            return route.fulfill(json={"n_total": 2, "n_valid": 2, "recommendations": [], "target_profile": {"kind": "regression"}})
        if path == "/api/predict":
            return route.fulfill(json={"job_id": "pred1"})
        if path == "/api/encode":
            return route.fulfill(json={"job_id": "enc1"})
        if path == "/api/jobs/enc1":
            default_rows = [
                {"index": 0, "name": "=CMD|' /C calc'!A0", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "ok": True, "norm": 12.34, "preview": [0.1, 0.2, 0.3, 0.4]},
                {"index": 1, "name": "BadMol", "smiles": "NOT_A_SMILES", "ok": False, "norm": None, "preview": []},
                {"index": 2, "name": "LongMol", "smiles": "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)Oc1ccc(NC(=O)c2ccccc2)cc1", "ok": True, "norm": 9.87, "preview": [0.5, 0.6, 0.7, 0.8]},
            ]
            result = self.encode_job_result or {
                "valid_count": 2,
                "total_count": 3,
                "dim": 2048,
                "elapsed_sec": 0.5,
                "peak_vram_mib": 128,
                "engine": "windows",
                "conformer_backend": "rdkit",
                "output_npy_name": "enc_out.npy",
                "output_csv_name": "enc_out.csv",
                "cosine": {"names": [], "matrix": []},
                "pca": {"points": [], "explained_ratio": [0.5, 0.5]},
                "rows": default_rows,
            }
            return route.fulfill(json={"id": "enc1", "status": "done", "logs": ["Done"], "result": result})
        if path == "/api/jobs/pred1":
            return route.fulfill(json={
                "id": "pred1",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "elapsed_sec": 0.4,
                    "output_csv_name": "pred_out.csv",
                    "rows": [
                        {"index": 0, "name": "MolA", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "prediction": -2.48},
                        {"index": 1, "name": "MolNaN", "smiles": "BAD_SMILES", "prediction": None},
                        {"index": 2, "name": "MolTop", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "prediction": -1.12},
                        {"index": 3, "name": "MolLow", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "prediction": -4.65},
                    ],
                },
            })
        if path == "/api/parse-csv":
            return route.fulfill(json={
                "columns": ["name", "smiles", "logS"],
                "smiles_col": "smiles",
                "target_candidates": ["name", "logS"],
                "row_count": 3,
                "rows": [
                    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": "-1.82"},
                    {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "logS": "-2.15"},
                    {"name": "Ethanol", "smiles": "CCO", "logS": "0.10"},
                ],
            })
        if path == "/api/scaffold":
            body = route.request.post_data_json
            self.scaffold_payloads.append(body)
            has_targets = "targets" in body and body["targets"] is not None
            splits = ["Train", "Train", "Test"]
            rows = []
            for i, smi in enumerate(body["smiles"]):
                r = {
                    "index": i,
                    "name": (body.get("names") or [f"Mol_{i + 1}" for _ in body["smiles"]])[i],
                    "smiles": smi,
                    "scaffold": "c1ccccc1" if "c1" in smi else "(Acyclic)",
                    "split": splits[i % len(splits)],
                }
                if has_targets:
                    r["target"] = body["targets"][i]
                rows.append(r)
            resp = {
                "total_molecules": len(rows),
                "unique_scaffolds": 2,
                "max_cluster_count": 2,
                "max_cluster_pct": 66.7,
                "output_csv_name": "scaf_out.csv",
                "top_scaffolds": [{"scaffold": "c1ccccc1", "label": "c1ccccc1", "count": 2, "svg": None}],
                "rows": rows,
            }
            if has_targets:
                resp["target_col"] = body.get("target_col") or "target"
            return route.fulfill(json=resp)
        if path == "/api/libraries":
            return route.fulfill(json={"libraries": [
                {"stem": "demo_lib", "usable": True, "n_molecules": 10, "dim": 2, "size_kb": 1, "mtime": ""}
            ]})
        if path.endswith("/molecules"):
            return route.fulfill(json={
                "library": "demo_lib", "offset": 0, "total": 1, "filtered_total": 1, "has_more": False,
                "molecules": [{"index": 0, "name": "QueryMol", "ok": True}],
            })
        if path == "/api/search":
            return route.fulfill(json={"job_id": "search1"})
        if path == "/api/jobs/search1":
            return route.fulfill(json={
                "id": "search1",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "library": "demo_lib",
                    "library_size": 10,
                    "returned": 3,
                    "query_is_new": False,
                    "query_label": "QueryMol",
                    "query_svg": None,
                    "top_score": 0.95,
                    "output_csv_name": "search_out.csv",
                    "hits": [
                        {"rank": 1, "index": 1, "name": "Hit1", "smiles": "CCO", "score": 0.95, "svg": None},
                        {"rank": 2, "index": 2, "name": "Hit2", "smiles": "CCC", "score": 0.85, "svg": None},
                        {"rank": 3, "index": 3, "name": "Hit3", "smiles": "CCCC", "score": 0.75, "svg": None},
                    ],
                },
            })
        if path == "/api/cluster":
            return route.fulfill(json={"job_id": "cl1"})
        if path == "/api/jobs/cl1":
            return route.fulfill(json={
                "id": "cl1",
                "status": "done",
                "logs": ["Done"],
                "result": {
                    "library": "demo_lib",
                    "library_size": 10,
                    "n_molecules": 10,
                    "n_picked": 2,
                    "silhouette": 0.52,
                    "pick_spread": {"min_distance": 0.3, "mean_distance": 0.5},
                    "output_csv_name": "cluster_out.csv",
                    "pca": {
                        "explained_ratio": [0.55, 0.25],
                        "points": [
                            {"index": 0, "x": -0.5, "y": 0.2, "c": 0, "name": "Rep0", "smiles": "c1ccccc1"},
                            {"index": 1, "x": 0.5, "y": -0.2, "c": 1, "name": "Rep1", "smiles": "CCO"},
                        ],
                    },
                    "clusters": [
                        {"id": 0, "size": 5, "share": 0.5, "mean_similarity": 0.9, "representative": {"index": 0, "name": "Rep0", "smiles": "c1ccccc1", "svg": None}},
                        {"id": 1, "size": 5, "share": 0.5, "mean_similarity": 0.8, "representative": {"index": 1, "name": "Rep1", "smiles": "CCO", "svg": None}},
                    ],
                    "picked": [
                        {"rank": 1, "index": 2, "name": "Pick1", "smiles": "CCC", "cluster": 0, "svg": None},
                        {"rank": 2, "index": 3, "name": "Pick2", "smiles": "CCCC", "cluster": 1, "svg": None},
                    ],
                },
            })
        if path == "/api/egmof/extract-linkers":
            if self.egmof_extract_response is not None:
                return route.fulfill(json=self.egmof_extract_response)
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

    def test_predict_sort_filter_selection_and_handoff(self):
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("MolA,CC(=O)Oc1ccccc1C(=O)O\nMolNaN,BAD_SMILES\nMolTop,COc1ccc2cc(C(C)C(=O)O)ccc2c1\nMolLow,CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("4 of 4 molecules selected")

        # Sort descending places NaN at bottom
        self.page.locator("#pred-sort-select").select_option("pred_desc")
        names = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_text_contents()
        self.assertEqual(names, ["MolTop", "MolA", "MolLow", "MolNaN"])

        # Exclude NaN removes NaN row
        self.page.locator("#pred-filter-exclude-nan").check()
        names = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_text_contents()
        self.assertEqual(names, ["MolTop", "MolA", "MolLow"])
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("3 of 3 molecules selected")

        # Top N = 2 limits display to top 2
        self.page.locator("#pred-filter-top-n").fill("2")
        names = self.page.locator("#pred-result-tbody tr td:nth-child(3)").all_text_contents()
        self.assertEqual(names, ["MolTop", "MolA"])
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("2 of 2 molecules selected")

        # Uncheck 2nd row -> 1 of 2 selected -> Send to Encode sends only MolTop
        self.page.locator("#pred-result-tbody .pred-row-check").nth(1).uncheck()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("1 of 2 molecules selected")
        self.page.locator("#btn-pred-to-encode").click()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        self.assertEqual(self.page.locator("#encode-smiles-input").input_value(), "MolTop,COc1ccc2cc(C(C)C(=O)O)ccc2c1")

        self.page.locator("#tab-btn-train").click()
        self.page.locator("#btn-pred-to-cluster").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#panel-encode")).to_be_visible()
        expect(self.page.locator("#enc-prefix")).to_have_value("predict_cluster")
        expect(self.page.locator("#encode-smiles-input")).to_have_value("MolTop,COc1ccc2cc(C(C)C(=O)O)ccc2c1")

        # Go back to Predict, Clear all, click Send to Scaffold -> error toast and does not overwrite
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#btn-pred-clear").click()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("0 of 2 molecules selected")
        self.page.locator("#btn-pred-to-scaffold").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        expect(self.page.locator('#a11y-alert-announcer[role="alert"]')).to_contain_text("Select at least 1 molecule")

    def test_scaffold_target_passthrough_and_send_to_train(self):
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,logS\nAspirin,CC(=O)Oc1ccccc1C(=O)O,-1.82\nNaproxen,COc1ccc2cc(C(C)C(=O)O)ccc2c1,-2.15\nEthanol,CCO,0.10\n",
        })
        expect(self.page.locator("#scaffold-csv-target-col")).to_have_value("logS")

        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.assertEqual(self.scaffold_payloads[-1]["target_col"], "logS")
        self.assertEqual(self.scaffold_payloads[-1]["targets"], ["-1.82", "-2.15", "0.10"])
        expect(self.page.locator("#scaffold-target-th")).to_be_visible()
        expect(self.page.locator("#scaffold-target-th")).to_have_text("logS")

        # Filter to Train split -> 2 rows selected -> Send to Train
        self.page.locator("#scaffold-split-filter").select_option("Train")
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("2 of 2 molecules selected")
        expect(self.page.locator("#btn-scaffold-to-train")).to_be_enabled()
        self.page.locator("#btn-scaffold-to-train").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        train_preflights = [p for p in self.preflight_payloads if p.get("y") is not None]
        self.assertEqual(len(train_preflights), 1)
        self.assertEqual(len(train_preflights[0]["smiles"]), 2)
        self.assertEqual(train_preflights[0]["y"], [-1.82, -2.15])

        # Re-run without target column -> Send to Train disabled with tooltip
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-csv-target-col").select_option("")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#btn-scaffold-to-train")).to_be_disabled()
        self.assertTrue(self.page.locator("#btn-scaffold-to-train").get_attribute("title"))

    def test_replaying_a_large_scaffold_restores_targets_to_the_form(self):
        compact = {"source_csv": "split.csv", "truncated": True, "total_rows": 2,
                   "target_col": "logS", "csv_target_col": "logS"}
        record = {"job_id": "sc1", "kind": "scaffold", "status": "done", "engine": "local", "replay": compact}
        stats = {"total": 1, "by_kind": {"scaffold": 1}, "by_status": {"done": 1}, "total_runtime_sec": 0}
        restored = {**compact, "smiles": ["CCO", "c1ccccc1"], "names": ["A", "B"], "targets": ["-1.5", "0"]}
        self.page.route("**/api/history?*", lambda route: route.fulfill(json={"stats": stats, "records": [record]}))
        self.page.route("**/api/history/sc1?restore_inputs=true", lambda route: route.fulfill(json={**record, "replay": restored}))
        self.page.locator("#tab-btn-history").click()
        self.page.locator('.history-item[data-id="sc1"] summary').click()
        with self.page.expect_request(lambda request: request.url.endswith("/api/scaffold")):
            self.page.locator('[data-replay-run="sc1"]').click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.assertEqual(self.scaffold_payloads[-1]["targets"], ["-1.5", "0"])
        self.assertEqual(self.scaffold_payloads[-1]["target_col"], "logS")

    def test_search_cluster_and_egmof_selection_handoffs(self):
        # 1. Search selection
        self.page.locator("#tab-btn-search").click()
        expect(self.page.locator("#search-query-index")).to_have_value("0")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-bridge-bar")).to_be_visible()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("3 of 3 hit(s) selected")
        self.page.locator("#search-hit-grid .search-hit-check").nth(0).uncheck()
        self.page.locator("#search-hit-grid .search-hit-check").nth(2).uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("1 of 3 hit(s) selected")
        self.page.locator("#btn-search-to-predict").click()
        self.assertEqual(self.page.locator("#pred-smiles-input").input_value(), "Hit2,CCC")

        # 2. Cluster selection (MaxMin picks + Reps)
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("2 of 2 MaxMin pick(s) selected")
        self.page.locator("#cluster-pick-grid .cluster-pick-check").nth(0).uncheck()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("1 of 2 MaxMin pick(s) selected")
        self.page.locator("#btn-cluster-to-scaffold").click()
        self.assertEqual(self.page.locator("#scaffold-smiles-input").input_value(), "Pick2,CCCC")

        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#cluster-bridge-src-reps").click()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("2 of 2 cluster representative(s) selected")
        self.page.locator("#cluster-list .cluster-rep-check").nth(1).uncheck()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("1 of 2 cluster representative(s) selected")
        self.page.locator("#btn-cluster-to-encode").click()
        self.assertEqual(self.page.locator("#encode-smiles-input").input_value(), "Rep0,c1ccccc1")

        # 3. EGMOF Linkers card <-> table sync and zero-selection guard
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("2 of 2 linker(s) selected")
        # Uncheck card 0 -> table checkbox 0 syncs automatically
        self.page.locator("#egmof-linker-grid .egmof-linker-card-check").nth(0).uncheck()
        expect(self.page.locator("#egmof-linker-tbody .egmof-linker-check").nth(0)).not_to_be_checked()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("1 of 2 linker(s) selected")
        self.page.locator("#btn-send-zao-predict").click()
        self.assertEqual(self.page.locator("#pred-smiles-input").input_value(), "L2,O=C(O)c1ccncc1")

        # Zero selection guard does not overwrite destination
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#btn-egmof-linker-clear").click()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("0 of 2 linker(s) selected")
        self.page.locator("#btn-send-zao-predict").click()
        expect(self.page.locator("#panel-egmof")).to_have_class("tab-panel active")
        self.assertEqual(self.page.locator("#pred-smiles-input").input_value(), "L2,O=C(O)c1ccncc1")

    def _install_announcer_spy(self):
        self.page.evaluate(
            """() => {
                window.__testStatusLog = [];
                window.__testAlertLog = [];
                const origStatus = window.ZAO_ANNOUNCE.status;
                const origAlert = window.ZAO_ANNOUNCE.alert;
                window.ZAO_ANNOUNCE.status = (msg) => {
                    window.__testStatusLog.push(String(msg));
                    return origStatus.call(window.ZAO_ANNOUNCE, msg);
                };
                window.ZAO_ANNOUNCE.alert = (msg) => {
                    window.__testAlertLog.push(String(msg));
                    return origAlert.call(window.ZAO_ANNOUNCE, msg);
                };
            }"""
        )

    def test_predict_bridge_debounced_announcements_empty_filter_and_aria_sort(self):
        self._install_announcer_spy()
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill(
            "MolA,CC(=O)Oc1ccccc1C(=O)O\nMolNaN,BAD_SMILES\nMolTop,COc1ccc2cc(C(C)C(=O)O)ccc2c1\nMolLow,CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
        )
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        # Initial render should not announce bridge counter after debounce window
        self.page.wait_for_timeout(350)
        initial_log = self.page.evaluate("window.__testStatusLog.slice()")
        self.assertFalse(any("molecules selected" in msg for msg in initial_log), initial_log)

        # Initial aria-sort on prediction header is none; other headers omit aria-sort
        pred_th = self.page.locator("#pred-col-prediction")
        expect(pred_th).to_have_attribute("aria-sort", "none")
        other_sorts = self.page.evaluate(
            """() => Array.from(document.querySelectorAll('#pred-results thead th'))
                .filter(th => th.id !== 'pred-col-prediction')
                .map(th => th.getAttribute('aria-sort'))"""
        )
        self.assertEqual(other_sorts, [None] * 7)  # Includes applicability and both holdout columns.

        # Switching sort updates aria-sort and announces sort mode
        self.page.evaluate("window.__testStatusLog.length = 0")
        self.page.locator("#pred-sort-select").select_option("pred_desc")
        expect(pred_th).to_have_attribute("aria-sort", "descending")
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("Sorted by Prediction: High to Low")

        self.page.locator("#pred-sort-select").select_option("pred_asc")
        expect(pred_th).to_have_attribute("aria-sort", "ascending")
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("Sorted by Prediction: Low to High")

        self.page.locator("#pred-sort-select").select_option("raw")
        expect(pred_th).to_have_attribute("aria-sort", "none")
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("Sorted by Input Order")

        # Rapid typing into #pred-filter-min produces a single debounced announcement and preserves focus
        self.page.evaluate("window.__testStatusLog.length = 0")
        min_input = self.page.locator("#pred-filter-min")
        min_input.focus()
        min_input.fill("-3")
        self.page.wait_for_timeout(60)
        min_input.fill("-2")
        self.page.wait_for_timeout(60)
        min_input.fill("100")
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("No predictions match the active filter")
        self.assertEqual(self.page.evaluate("document.activeElement.id"), "pred-filter-min")
        self.assertEqual(self.page.evaluate("window.__testStatusLog.slice()"), ["No predictions match the active filter"])

        # Clearing filter restores rows and announces count; language switch does not spuriously announce
        min_input.fill("")
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("4 of 4 molecules selected")
        self.page.evaluate("window.__testStatusLog.length = 0")
        self.page.locator("#btn-lang-toggle").click()
        self.page.wait_for_timeout(350)
        lang_log = self.page.evaluate("window.__testStatusLog.slice()")
        self.assertEqual(lang_log, [])

    def test_scaffold_aria_disabled_focusable_and_blocks_handoff(self):
        self._install_announcer_spy()
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("Aspirin,CC(=O)Oc1ccccc1C(=O)O\nEthanol,CCO")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        train_btn = self.page.locator("#btn-scaffold-to-train")
        hint = self.page.locator("#scaffold-train-hint")
        expect(train_btn).to_have_attribute("aria-disabled", "true")
        expect(train_btn).to_have_attribute("aria-describedby", "scaffold-train-hint")
        self.assertFalse(train_btn.evaluate("el => el.disabled"))
        expect(hint).to_have_text("No target values in the selected subset; map a target column when importing CSV")

        # Remains keyboard focusable and blocks handoff on Enter and click
        initial_train = self.page.locator("#train-dataset-status").text_content()
        train_btn.focus()
        self.assertEqual(self.page.evaluate("document.activeElement.id"), "btn-scaffold-to-train")
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")
        expect(self.page.locator("#a11y-alert-announcer")).to_have_text(
            "No target values in the selected subset; map a target column when importing CSV"
        )
        # Scaffold recommendations may audit SMILES. No labeled Train request is allowed.
        self.assertFalse(any(p.get("y") is not None for p in self.preflight_payloads))
        self.assertEqual(self.page.locator("#train-dataset-status").text_content(), initial_train)

        self.page.evaluate("window.__testAlertLog.length = 0")
        # aria-disabled needs a forced click. Force skips Playwright's usual
        # stability and hit tests, so first wait out focus scrolling and layout
        # changes from the keyboard-triggered alert.
        train_btn.scroll_into_view_if_needed()
        self.page.wait_for_function("""() => {
          const button = document.getElementById("btn-scaffold-to-train");
          const box = button.getBoundingClientRect();
          const target = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
          return target && button.contains(target);
        }""")
        train_btn.click(force=True)
        expect(self.page.locator("#panel-scaffold")).to_have_class("tab-panel active")
        self.assertEqual(
            self.page.evaluate("window.__testAlertLog.slice()"),
            ["No target values in the selected subset; map a target column when importing CSV"],
        )
        self.assertFalse(any(p.get("y") is not None for p in self.preflight_payloads))
        self.assertEqual(self.page.locator("#train-dataset-status").text_content(), initial_train)

        # Toggling a checkbox announces updated count without moving focus
        cb = self.page.locator("#scaffold-result-tbody .scaffold-row-check").nth(0)
        cb.focus()
        cb.uncheck()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("1 of 2 molecules selected")
        self.assertTrue(self.page.evaluate("document.activeElement.classList.contains('scaffold-row-check')"))

        # Importing CSV with targets clears aria-disabled and aria-describedby and enables handoff
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,logS\nAspirin,CC(=O)Oc1ccccc1C(=O)O,-1.82\nEthanol,CCO,0.10\n",
        })
        expect(self.page.locator("#scaffold-csv-target-col")).to_have_value("logS")
        self.page.locator("#btn-run-scaffold").click()
        expect(train_btn).not_to_have_attribute("aria-disabled", "true")
        self.assertIsNone(train_btn.get_attribute("aria-disabled"))
        self.assertIsNone(train_btn.get_attribute("aria-describedby"))
        train_btn.click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")

    def test_egmof_search_and_cluster_bridge_status_announcements(self):
        # Search
        self.page.locator("#tab-btn-search").click()
        expect(self.page.locator("#search-query-index")).to_have_value("0")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-bridge-bar")).to_be_visible()
        self.page.locator("#search-hit-grid .search-hit-check").nth(0).uncheck()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("2 of 3 hit(s) selected")
        self.page.locator("#btn-search-clear").click()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("0 of 3 hit(s) selected")
        self.page.locator("#btn-search-select-all").click()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("3 of 3 hit(s) selected")

        # Cluster
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        self.page.locator("#cluster-bridge-src-reps").click()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("2 of 2 cluster representative(s) selected")
        self.page.locator("#cluster-list .cluster-rep-check").nth(0).uncheck()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("1 of 2 cluster representative(s) selected")

        # EgMOF
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        self.page.locator("#egmof-linker-grid .egmof-linker-card-check").nth(0).uncheck()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("1 of 2 linker(s) selected")
        self.page.locator("#btn-egmof-linker-select-all").click()
        expect(self.page.locator("#a11y-status-announcer")).to_have_text("2 of 2 linker(s) selected")
    def test_predict_and_scaffold_pagination_and_in_place_selection(self):
        n_rows = 250
        pred_rows = [
            {
                "index": i,
                "name": f"PredMol_{i + 1:03d}",
                "smiles": "CCO" if i % 2 == 0 else "c1ccccc1",
                "prediction": round(5.0 - i * 0.01, 4),
            }
            for i in range(n_rows)
        ]
        scaf_rows = [
            {
                "index": i,
                "name": f"ScafMol_{i + 1:03d}",
                "smiles": "c1ccccc1" if i % 2 == 0 else "CCO",
                "scaffold": "c1ccccc1" if i % 2 == 0 else "(Acyclic)",
                "split": "Train" if i < 160 else "Test",
                "target": "-1.25" if i == 240 else "",
            }
            for i in range(n_rows)
        ]

        self.page.route(
            "**/api/jobs/pred1",
            lambda route: route.fulfill(json={
                "id": "pred1",
                "status": "done",
                "logs": ["Done"],
                "result": {"output_csv_name": "pred_250.csv", "rows": pred_rows},
            }),
        )
        self.page.route(
            "**/api/scaffold",
            lambda route: route.fulfill(json={
                "total_molecules": n_rows,
                "unique_scaffolds": 2,
                "max_cluster_count": 125,
                "max_cluster_pct": 50.0,
                "output_csv_name": "scaf_250.csv",
                "target_col": "logS",
                "top_scaffolds": [],
                "rows": scaf_rows,
            }),
        )

        # 1. Predict pagination, DOM node identity on bulk selection, language switch, and cross-page handoff
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("PredMol_001,CCO")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-pagination")).to_be_visible()
        expect(self.page.locator("#pred-page-info")).to_have_text("Page 1 / 3 · 250 rows")
        expect(self.page.locator("#btn-pred-prev")).to_be_disabled()
        expect(self.page.locator("#btn-pred-next")).to_be_enabled()
        self.assertEqual(self.page.locator("#pred-result-tbody tr").count(), 100)

        # Verify bulk selection buttons and header checkbox mutate in place without replacing <tr> nodes
        self.page.evaluate("window.__predFirstTr = document.querySelector('#pred-result-tbody tr')")
        self.page.locator("#btn-pred-clear").click()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("0 of 250 molecules selected")
        self.assertTrue(self.page.evaluate("window.__predFirstTr === document.querySelector('#pred-result-tbody tr')"))
        expect(self.page.locator("#pred-result-tbody .pred-row-check").first).not_to_be_checked()

        self.page.locator("#btn-pred-select-all").click()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("250 of 250 molecules selected")
        self.assertTrue(self.page.evaluate("window.__predFirstTr === document.querySelector('#pred-result-tbody tr')"))
        expect(self.page.locator("#pred-result-tbody .pred-row-check").first).to_be_checked()

        self.page.locator("#pred-select-all").uncheck()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("0 of 250 molecules selected")
        self.assertTrue(self.page.evaluate("window.__predFirstTr === document.querySelector('#pred-result-tbody tr')"))

        # Select row 1 on page 1, navigate to page 3, select row 201 -> cross-page handoff
        self.page.locator("#pred-result-tbody .pred-row-check").nth(0).check()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("1 of 250 molecules selected")

        self.page.locator("#btn-pred-next").click()
        expect(self.page.locator("#pred-page-info")).to_have_text("Page 2 / 3 · 250 rows")
        self.assertEqual(self.page.locator("#pred-result-tbody tr").count(), 100)

        self.page.locator("#btn-pred-next").click()
        expect(self.page.locator("#pred-page-info")).to_have_text("Page 3 / 3 · 250 rows")
        expect(self.page.locator("#btn-pred-next")).to_be_disabled()
        self.assertEqual(self.page.locator("#pred-result-tbody tr").count(), 50)

        self.page.locator("#pred-result-tbody .pred-row-check").nth(0).check()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("2 of 250 molecules selected")

        # Language switch preserves active page (page 3) and selections
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#pred-page-info")).to_have_text("第 3 / 3 页 · 共 250 条")
        self.assertEqual(self.page.locator("#pred-result-tbody tr").count(), 50)
        expect(self.page.locator("#pred-result-tbody .pred-row-check").nth(0)).to_be_checked()
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#pred-page-info")).to_have_text("Page 3 / 3 · 250 rows")

        # Handoff sends both selected rows across pages 1 and 3
        self.page.locator("#btn-pred-to-encode").click()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        self.assertEqual(
            self.page.locator("#encode-smiles-input").input_value(),
            "PredMol_001,CCO\nPredMol_201,CCO",
        )

        # 2. Scaffold pagination, DOM node identity on bulk selection, and cross-page target check
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("ScafMol_001,c1ccccc1")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaffold-pagination")).to_be_visible()
        expect(self.page.locator("#scaffold-page-info")).to_have_text("Page 1 / 3 · 250 rows")
        expect(self.page.locator("#btn-scaffold-prev")).to_be_disabled()
        expect(self.page.locator("#btn-scaffold-next")).to_be_enabled()
        self.assertEqual(self.page.locator("#scaffold-result-tbody tr").count(), 100)

        self.page.evaluate("window.__scafFirstTr = document.querySelector('#scaffold-result-tbody tr')")
        self.page.locator("#btn-scaffold-clear").click()
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("0 of 250 molecules selected")
        expect(self.page.locator("#btn-scaffold-to-train")).to_be_disabled()
        self.assertTrue(self.page.evaluate("window.__scafFirstTr === document.querySelector('#scaffold-result-tbody tr')"))

        # Select row without target on page 1 -> Send to Train stays disabled
        self.page.locator("#scaffold-result-tbody .scaffold-row-check").nth(0).check()
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("1 of 250 molecules selected")
        expect(self.page.locator("#btn-scaffold-to-train")).to_be_disabled()

        # Navigate to page 3 and select row index 240 (41st row on page 3, has target "-1.25")
        self.page.locator("#btn-scaffold-next").click()
        self.page.locator("#btn-scaffold-next").click()
        expect(self.page.locator("#scaffold-page-info")).to_have_text("Page 3 / 3 · 250 rows")
        expect(self.page.locator("#btn-scaffold-next")).to_be_disabled()
        self.assertEqual(self.page.locator("#scaffold-result-tbody tr").count(), 50)
        self.page.locator('#scaffold-result-tbody .scaffold-row-check[data-idx="240"]').check()
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("2 of 250 molecules selected")
        expect(self.page.locator("#btn-scaffold-to-train")).to_be_enabled()

        # Split filter to Test (90 rows <= 100) hides pagination bar and resets to page 1
        self.page.locator("#scaffold-split-filter").select_option("Test")
        expect(self.page.locator("#scaffold-pagination")).to_be_hidden()
        self.assertEqual(self.page.locator("#scaffold-result-tbody tr").count(), 90)
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("1 of 90 molecules selected")
        expect(self.page.locator("#btn-scaffold-to-train")).to_be_enabled()
    def _install_clipboard_spy(self, *, disable_navigator_clipboard: bool = False):
        self.page.evaluate(
            """(disableNav) => {
                window.__copiedTexts = [];
                if (disableNav) {
                    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });
                } else {
                    Object.defineProperty(navigator, 'clipboard', {
                        value: {
                            writeText: async (text) => { window.__copiedTexts.push(text); }
                        },
                        configurable: true,
                    });
                }
                const origExec = document.execCommand ? document.execCommand.bind(document) : null;
                document.execCommand = (cmd) => {
                    if (cmd === 'copy') {
                        const active = document.activeElement;
                        if (active && typeof active.value === 'string') {
                            window.__copiedTexts.push(active.value);
                        }
                        return true;
                    }
                    return origExec ? origExec(cmd) : false;
                };
            }""",
            disable_navigator_clipboard,
        )

    def _click_and_read_csv(self, selector: str) -> tuple[str, list[list[str]]]:
        with self.page.expect_download() as dl_info:
            self.page.locator(selector).click()
        download = dl_info.value
        path = download.path()
        self.assertIsNotNone(path)
        text = Path(path).read_text(encoding="utf-8")
        rows = list(csv.reader(io.StringIO(text)))
        return download.suggested_filename, rows

    def test_encode_filter_search_multipage_selection_export_and_copy(self):
        self._install_clipboard_spy()
        rows = []
        long_smiles = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)Oc1ccc(NC(=O)c2ccccc2)cc1"
        rows.append({"index": 0, "name": "=CMD|' /C calc'!A0", "smiles": long_smiles, "ok": True, "norm": 12.34, "preview": [0.1, 0.2, 0.3, 0.4]})
        rows.append({"index": 1, "name": "@FormulaName", "smiles": "BAD_SMILES", "ok": False, "norm": None, "preview": []})
        for i in range(2, 105):
            rows.append({"index": i, "name": f"Mol_{i}", "smiles": f"C{'C' * (i % 6)}O", "ok": True, "norm": 1.5, "preview": [0.1, 0.2, 0.3, 0.4]})
        self.encode_job_result = {
            "valid_count": 104,
            "total_count": 105,
            "dim": 2048,
            "elapsed_sec": 0.8,
            "peak_vram_mib": 128,
            "engine": "windows",
            "conformer_backend": "rdkit",
            "output_npy_name": "batch105.npy",
            "output_csv_name": "batch105.csv",
            "cosine": {"names": [], "matrix": []},
            "pca": {"points": [], "explained_ratio": [0.5, 0.5]},
            "rows": rows,
        }

        self.page.locator("#encode-smiles-input").fill("Mol_0,CCO")
        self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-results")).to_be_visible()
        expect(self.page.locator("#encode-selection-meta")).to_have_text("105 of 105 molecule(s) selected")
        expect(self.page.locator("#encode-pagination")).to_be_visible()

        # Filter to NaN only
        self.page.locator("#encode-status-filter").select_option("nan")
        expect(self.page.locator("#encode-selection-meta")).to_have_text("1 of 1 molecule(s) selected")
        expect(self.page.locator("#encode-result-tbody tr")).to_have_count(1)

        # Filter to Valid only (104 rows across 2 pages)
        self.page.locator("#encode-status-filter").select_option("valid")
        expect(self.page.locator("#encode-selection-meta")).to_have_text("104 of 104 molecule(s) selected")
        # Uncheck row 0 on page 1, navigate to page 2 and uncheck first row there
        self.page.locator("#encode-result-tbody .encode-row-check").first.uncheck()
        expect(self.page.locator("#encode-selection-meta")).to_have_text("103 of 104 molecule(s) selected")
        self.page.locator("#btn-encode-next").click()
        expect(self.page.locator("#encode-result-tbody tr")).to_have_count(4)
        self.page.locator("#encode-result-tbody .encode-row-check").first.uncheck()
        expect(self.page.locator("#encode-selection-meta")).to_have_text("102 of 104 molecule(s) selected")

        # Navigate back to page 1, re-check row 0, and filter via search
        self.page.locator("#btn-encode-prev").click()
        self.page.locator("#encode-result-tbody .encode-row-check").first.check()
        self.page.locator("#encode-search-input").fill("CMD")
        expect(self.page.locator("#encode-result-tbody tr")).to_have_count(1)
        expect(self.page.locator("#encode-selection-meta")).to_have_text("1 of 1 molecule(s) selected")

        # Export selected CSV -> verifies formula neutralization + filtered subset
        fname, csv_rows = self._click_and_read_csv("#btn-encode-export-csv")
        self.assertEqual(fname, "batch105_selected.csv")
        self.assertEqual(len(csv_rows), 2)
        self.assertEqual(csv_rows[0], ["index", "name", "smiles", "status", "l2_norm", "preview"])
        self.assertEqual(csv_rows[1][1], "'=CMD|' /C calc'!A0")
        self.assertEqual(csv_rows[1][2], long_smiles)

        # Inline copy button next to truncated .mono-cell copies full untruncated SMILES
        self.page.locator("#encode-result-tbody .smiles-copy-btn").first.click()
        copied = self.page.evaluate("() => window.__copiedTexts")
        self.assertEqual(copied[-1], long_smiles)
        expect(self.page.locator(".toast")).to_contain_text("Copied SMILES")

        # Bulk Copy SMILES button copies selected SMILES and shows toast with count
        self.page.locator("#btn-encode-copy-smiles").click()
        copied = self.page.evaluate("() => window.__copiedTexts")
        self.assertEqual(copied[-1], long_smiles)
        expect(self.page.locator(".toast")).to_contain_text("Copied 1 SMILES")

        # Handoff selected Encode rows to Predict
        self.page.locator("#btn-encode-to-predict").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        self.assertIn(long_smiles, self.page.locator("#pred-smiles-input").input_value())

    def test_predict_and_scaffold_clear_removes_hidden_selections_and_exports_subset(self):
        self._install_clipboard_spy()

        # Predict: filter to exclude NaN + Top N = 2, uncheck 1, export & copy, then Clear and remove filters
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("MolA,CC(=O)Oc1ccccc1C(=O)O\nMolNaN,BAD_SMILES\nMolTop,COc1ccc2cc(C(C)C(=O)O)ccc2c1\nMolLow,CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        self.page.locator("#pred-sort-select").select_option("pred_desc")
        self.page.locator("#pred-filter-exclude-nan").check()
        self.page.locator("#pred-filter-top-n").fill("2")
        self.page.locator("#pred-result-tbody .pred-row-check").nth(1).uncheck()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("1 of 2 molecules selected")

        fname, csv_rows = self._click_and_read_csv("#btn-pred-export-csv")
        self.assertEqual(fname, "pred_out_selected.csv")
        self.assertEqual(len(csv_rows), 2)
        self.assertEqual(csv_rows[1][1], "MolTop")
        self.assertEqual(csv_rows[1][3], "-1.12")

        self.page.locator("#btn-pred-copy-smiles").click()
        self.assertEqual(self.page.evaluate("() => window.__copiedTexts")[-1], "COc1ccc2cc(C(C)C(=O)O)ccc2c1")

        # Clicking Clear while filtered must clear ALL selections including hidden rows
        self.page.locator("#btn-pred-clear").click()
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("0 of 2 molecules selected")
        self.page.locator("#pred-filter-exclude-nan").uncheck()
        self.page.locator("#pred-filter-top-n").fill("")
        expect(self.page.locator("#pred-bridge-meta")).to_have_text("0 of 4 molecules selected")
        self.assertEqual(self.page.locator("#pred-result-tbody .pred-row-check:checked").count(), 0)

        # Scaffold: filter to Train, export CSV, Clear, switch back to All -> 0 checked rows
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "esol.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,logS\nAspirin,CC(=O)Oc1ccccc1C(=O)O,-1.82\nNaproxen,COc1ccc2cc(C(C)C(=O)O)ccc2c1,-2.15\nEthanol,CCO,0.10\n",
        })
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.page.locator("#scaffold-split-filter").select_option("Train")
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("2 of 2 molecules selected")

        fname, csv_rows = self._click_and_read_csv("#btn-scaffold-export-csv")
        self.assertEqual(fname, "scaf_out_selected.csv")
        self.assertEqual(len(csv_rows), 3)
        self.assertEqual(csv_rows[0], ["index", "name", "smiles", "scaffold", "split", "logS"])

        self.page.locator("#btn-scaffold-copy-smiles").click()
        self.assertEqual(
            self.page.evaluate("() => window.__copiedTexts")[-1],
            "CC(=O)Oc1ccccc1C(=O)O\nCOc1ccc2cc(C(C)C(=O)O)ccc2c1",
        )

        self.page.locator("#btn-scaffold-clear").click()
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("0 of 2 molecules selected")
        self.page.locator("#scaffold-split-filter").select_option("")
        expect(self.page.locator("#scaffold-bridge-meta")).to_have_text("0 of 3 molecules selected")
        self.assertEqual(self.page.locator("#scaffold-result-tbody .scaffold-row-check:checked").count(), 0)

    def test_egmof_eligibility_filter_syncs_checkboxes_dimming_counts_export_and_handoff(self):
        self._install_clipboard_spy()
        self.egmof_extract_response = {
            "mofs": [],
            "output_linkers_csv_name": "egmof_mixed.csv",
            "summary": {"total_mofs": 2, "unique_linkers": 3, "known_linkers": 2, "novel_linkers": 1, "zao_eligible_count": 2},
            "linkers": [
                {"index": 0, "linker_id": "L_OK_1", "is_novel": False, "cn": 2, "caps_applied": "-COOH", "capped_smiles": "O=C(O)c1ccc(C(=O)O)cc1", "mof_count": 1, "source_mofs": [], "inspection": {"eligible": True, "mw": 166.1, "reason": "OK"}},
                {"index": 1, "linker_id": "L_BAD", "is_novel": True, "cn": 4, "caps_applied": "-COOH", "capped_smiles": "O=C(O)c1cc(C(=O)O)cc(C(=O)O)c1", "mof_count": 1, "source_mofs": [], "inspection": {"eligible": False, "mw": 1200.5, "reason": "MW > 1000"}},
                {"index": 2, "linker_id": "L_OK_2", "is_novel": False, "cn": 2, "caps_applied": "-COOH", "capped_smiles": "O=C(O)c1ccncc1", "mof_count": 1, "source_mofs": [], "inspection": {"eligible": True, "mw": 123.1, "reason": "OK"}},
            ],
        }
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()

        # Default: #egmof-only-eligible is checked -> only 2 eligible start checked, ineligible is dimmed & disabled
        expect(self.page.locator("#egmof-only-eligible")).to_be_checked()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("2 of 2 linker(s) selected")
        expect(self.page.locator("#egmof-select-all-linkers")).to_be_checked()
        self.assertFalse(self.page.locator("#egmof-select-all-linkers").evaluate("el => el.indeterminate"))

        bad_card_cb = self.page.locator("#egmof-linker-grid .egmof-linker-card-check").nth(1)
        bad_row_cb = self.page.locator("#egmof-linker-tbody .egmof-linker-check").nth(1)
        expect(bad_card_cb).to_be_disabled()
        expect(bad_card_cb).not_to_be_checked()
        expect(bad_row_cb).to_be_disabled()
        expect(bad_row_cb).not_to_be_checked()
        expect(self.page.locator("#egmof-linker-grid .mol-card").nth(1)).to_have_class(re.compile(r"\bis-ineligible-dimmed\b"))
        expect(self.page.locator("#egmof-linker-tbody tr").nth(1)).to_have_class(re.compile(r"\bis-ineligible-dimmed\b"))

        # Export Selected CSV & Copy SMILES include only the 2 eligible linkers
        fname, csv_rows = self._click_and_read_csv("#btn-egmof-export-csv")
        self.assertEqual(fname, "egmof_mixed_selected.csv")
        self.assertEqual([r[1] for r in csv_rows[1:]], ["L_OK_1", "L_OK_2"])
        self.page.locator("#btn-egmof-copy-smiles").click()
        self.assertEqual(
            self.page.evaluate("() => window.__copiedTexts")[-1],
            "O=C(O)c1ccc(C(=O)O)cc1\nO=C(O)c1ccncc1",
        )

        # Uncheck #egmof-only-eligible -> ineligible becomes enabled & undimmed, counts update to 2 of 3
        self.page.locator("#egmof-only-eligible").uncheck()
        expect(bad_card_cb).to_be_enabled()
        expect(bad_row_cb).to_be_enabled()
        expect(self.page.locator("#egmof-linker-tbody tr").nth(1)).not_to_have_class(re.compile(r"\bis-ineligible-dimmed\b"))
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("2 of 3 linker(s) selected")
        self.assertTrue(self.page.locator("#egmof-select-all-linkers").evaluate("el => el.indeterminate"))

        # Check ineligible linker -> 3 of 3 selected, handoff sends all 3
        bad_row_cb.check()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("3 of 3 linker(s) selected")
        expect(self.page.locator("#egmof-select-all-linkers")).to_be_checked()
        self.page.locator("#btn-send-zao-predict").click()
        self.assertEqual(len(self.page.locator("#pred-smiles-input").input_value().splitlines()), 3)

        # Re-check #egmof-only-eligible -> ineligible pruned/disabled/dimmed, counts return to 2 of 2
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-only-eligible").check()
        expect(bad_row_cb).to_be_disabled()
        expect(bad_row_cb).not_to_be_checked()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("2 of 2 linker(s) selected")
        expect(self.page.locator("#egmof-select-all-linkers")).to_be_checked()
        self.page.locator("#btn-send-zao-predict").click()
        self.assertEqual(len(self.page.locator("#pred-smiles-input").input_value().splitlines()), 2)

    def test_search_and_cluster_export_csv_and_http_clipboard_fallback(self):
        # Simulate non-secure HTTP origin where navigator.clipboard is undefined
        self._install_clipboard_spy(disable_navigator_clipboard=True)

        # Search: uncheck 1 hit -> export 2 rows & copy 2 SMILES via textarea fallback
        self.page.locator("#tab-btn-search").click()
        expect(self.page.locator("#search-query-index")).to_have_value("0")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-bridge-bar")).to_be_visible()
        self.page.locator("#search-hit-grid .search-hit-check").nth(1).uncheck()

        fname, csv_rows = self._click_and_read_csv("#btn-search-export-csv")
        self.assertEqual(fname, "search_out_selected.csv")
        self.assertEqual([r[2] for r in csv_rows[1:]], ["Hit1", "Hit3"])
        self.page.locator("#btn-search-copy-smiles").click()
        self.assertEqual(self.page.evaluate("() => window.__copiedTexts")[-1], "CCO\nCCCC")
        expect(self.page.locator(".toast")).to_contain_text("Copied 2 SMILES")

        # Cluster: picked mode & reps mode export + copy
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        self.page.locator("#cluster-pick-grid .cluster-pick-check").nth(0).uncheck()
        fname, csv_rows = self._click_and_read_csv("#btn-cluster-export-csv")
        self.assertEqual(fname, "cluster_out_picked_selected.csv")
        self.assertEqual([r[3] for r in csv_rows[1:]], ["Pick2"])
        self.page.locator("#btn-cluster-copy-smiles").click()
        self.assertEqual(self.page.evaluate("() => window.__copiedTexts")[-1], "CCCC")

        self.page.locator("#cluster-bridge-src-reps").click()
        self.page.locator("#cluster-list .cluster-rep-check").nth(0).uncheck()
        fname, csv_rows = self._click_and_read_csv("#btn-cluster-export-csv")
        self.assertEqual(fname, "cluster_out_reps_selected.csv")
        self.assertEqual([r[4] for r in csv_rows[1:]], ["Rep1"])
        self.page.locator("#btn-cluster-copy-smiles").click()
        self.assertEqual(self.page.evaluate("() => window.__copiedTexts")[-1], "CCO")
    def test_egmof_pagination_preview_cap_and_cross_page_selection(self):
        total = 220
        mofs = [
            {
                "index": i,
                "filename": f"pcu+N101+E{i + 1}",
                "topology": "pcu",
                "metal_sbus": ["N101"],
                "direct_edges": [],
                "organic_labels": [f"E{i + 1}"],
                "wmse": 0.1 + i * 0.001,
                "pred_value": 25.0 - i * 0.01,
            }
            for i in range(total)
        ]
        linkers = [
            {
                "index": i,
                "linker_id": f"L{i + 1}",
                "is_novel": i >= 10,
                "cn": 2,
                "caps_applied": "2× -COOH",
                "capped_smiles": f"O=C(O)c1ccc(C(=O)O)cc1",
                "mof_count": 3,
                "source_mofs": [{"filename": f"pcu+N101+E{i + 1}", "wmse": 0.1, "pred_value": 24.5}],
                "inspection": {
                    "eligible": True,
                    "mw": 166.13,
                    "svg": "<svg viewBox='0 0 100 60'><circle cx='50' cy='30' r='10'/></svg>" if i < 36 else None,
                },
            }
            for i in range(total)
        ]
        cif_payloads = []

        def handle_extract(route):
            return route.fulfill(json={
                "ok": True,
                "mofs": mofs,
                "summary": {
                    "total_mofs": total,
                    "unique_linkers": total,
                    "known_linkers": 10,
                    "novel_linkers": total - 10,
                    "zao_eligible_count": total,
                    "svg_preview_limit": 36,
                    "svg_preview_count": 36,
                },
                "linkers": linkers,
                "errors": [],
            })

        def handle_build_cif(route):
            cif_payloads.append(route.request.post_data_json)
            return route.fulfill(json={"job_id": "cif1"})

        def handle_cif_job(route):
            return route.fulfill(json={
                "id": "cif1",
                "status": "done",
                "logs": ["Done"],
                "result": {"zip_filename": "cifs.zip", "success_count": 218, "requested_count": 218},
            })

        self.page.route("**/api/egmof/status", lambda route: route.fulfill(json={
            "binary_found": True,
            "models_ready": True,
            "cif_builder_ready": True,
            "selfies_installed": True,
            "catalog_organic_count": 248,
        }))
        self.page.route("**/api/egmof/extract-linkers", handle_extract)
        self.page.route("**/api/egmof/build-cif", handle_build_cif)
        self.page.route("**/api/jobs/cif1", handle_cif_job)

        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#btn-egmof-refresh").click()
        expect(self.page.locator("#btn-egmof-build-cif")).to_be_enabled()
        self.page.locator("#egmof-mof-input").fill("pcu+N101+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()

        # 24 cards per page and 36 SVG previews with visible info banner
        expect(self.page.locator("#egmof-linker-grid .mol-card")).to_have_count(24)
        expect(self.page.locator("#egmof-linker-preview-note")).to_be_visible()
        expect(self.page.locator("#egmof-linker-preview-note-text")).to_contain_text("36 of 220")

        # MOF table paginated to 100 rows/page
        expect(self.page.locator("#egmof-mof-tbody tr")).to_have_count(100)
        expect(self.page.locator("#egmof-mof-pagination")).to_be_visible()
        expect(self.page.locator("#egmof-mof-page-info")).to_have_text("Page 1 / 3 · 220 rows")

        # Uncheck 1 MOF on page 1, navigate to page 2, uncheck 1 MOF on page 2
        self.page.locator("#egmof-mof-tbody .egmof-mof-check").nth(0).uncheck()
        self.page.locator("#btn-egmof-mof-next").click()
        expect(self.page.locator("#egmof-mof-page-info")).to_have_text("Page 2 / 3 · 220 rows")
        self.page.locator("#egmof-mof-tbody .egmof-mof-check").nth(0).uncheck()
        self.page.locator("#btn-egmof-mof-prev").click()
        expect(self.page.locator("#egmof-mof-tbody .egmof-mof-check").nth(0)).not_to_be_checked()

        # Build CIF sends all 218 selected MOFs across all 3 pages
        self.page.locator("#btn-egmof-build-cif").click()
        expect(self.page.locator("#dl-egmof-cif-zip")).to_be_visible()
        self.assertEqual(len(cif_payloads), 1)
        self.assertEqual(len(cif_payloads[0]["mof_names"]), 218)
        self.assertNotIn("pcu+N101+E1", cif_payloads[0]["mof_names"])
        self.assertNotIn("pcu+N101+E101", cif_payloads[0]["mof_names"])

        # Linker table paginated to 100 rows/page, cross-page selection persists
        expect(self.page.locator("#egmof-linker-tbody tr")).to_have_count(100)
        expect(self.page.locator("#egmof-linker-table-pagination")).to_be_visible()
        expect(self.page.locator("#egmof-linker-table-page-info")).to_have_text("Page 1 / 3 · 220 rows")

        # Uncheck card 0 -> syncs table row 0
        self.page.locator("#egmof-linker-grid .egmof-linker-card-check").nth(0).uncheck()
        expect(self.page.locator("#egmof-linker-tbody .egmof-linker-check").nth(0)).not_to_be_checked()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("219 of 220 linker(s) selected")

        # Go to page 2, uncheck row 0 (linker index 100), go to page 3 -> still 218 selected
        self.page.locator("#btn-egmof-linker-table-next").click()
        expect(self.page.locator("#egmof-linker-table-page-info")).to_have_text("Page 2 / 3 · 220 rows")
        self.page.locator("#egmof-linker-tbody .egmof-linker-check").nth(0).uncheck()
        expect(self.page.locator("#egmof-linker-bridge-meta")).to_have_text("218 of 220 linker(s) selected")
        self.page.locator("#btn-egmof-linker-table-next").click()
        expect(self.page.locator("#egmof-linker-table-page-info")).to_have_text("Page 3 / 3 · 220 rows")
        expect(self.page.locator("#egmof-linker-tbody tr")).to_have_count(20)

        # Send to Encode receives all 218 selected linkers across all pages
        self.page.locator("#btn-send-zao-encode").click()
        expect(self.page.locator("#panel-encode")).to_have_class("tab-panel active")
        sent_lines = [ln for ln in self.page.locator("#encode-smiles-input").input_value().splitlines() if ln.strip()]
        self.assertEqual(len(sent_lines), 218)
        self.assertFalse(any(ln.startswith("L1,") for ln in sent_lines))
        self.assertFalse(any(ln.startswith("L101,") for ln in sent_lines))

    def test_cluster_bridge_auto_sync_scatter_inspection_and_member_drawer(self):
        self._install_announcer_spy()
        cluster_members_by_id = {
            0: [
                {
                    "name": f"C0_Mol_{i + 1}",
                    "smiles": "c1ccccc1" if i == 0 else f"{'C' * ((i % 4) + 2)}O",
                    "cluster": 0,
                    "is_representative": i == 0,
                    "is_maxmin_pick": i in (0, 2),
                    "index": i,
                    "svg": "<svg viewBox='0 0 10 10'><circle cx='5' cy='5' r='3'/></svg>",
                }
                for i in range(30)
            ],
            1: [
                {
                    "name": "Rep1",
                    "smiles": "CCO",
                    "cluster": 1,
                    "is_representative": True,
                    "is_maxmin_pick": False,
                    "index": 30,
                    "svg": "<svg viewBox='0 0 10 10'><circle cx='5' cy='5' r='3'/></svg>",
                },
            ],
        }
        member_requests = []

        def handle_cluster_members(route):
            req_url = route.request.url
            parsed = urlsplit(req_url)
            qs = parse_qs(parsed.query)
            cid = int(qs.get("cluster_id", ["0"])[0])
            q = (qs.get("q", [""])[0] or "").strip().lower()
            offset = int(qs.get("offset", ["0"])[0])
            limit = int(qs.get("limit", ["24"])[0])
            member_requests.append({"cid": cid, "q": q, "offset": offset, "limit": limit})
            all_rows = cluster_members_by_id.get(cid, [])
            filtered = [r for r in all_rows if not q or q in r["name"].lower() or q in r["smiles"].lower()]
            page_rows = filtered[offset : offset + limit]
            return route.fulfill(
                status=200,
                json={
                    "csv_name": qs.get("csv_name", ["cluster_out.csv"])[0],
                    "cluster_id": cid,
                    "q": q,
                    "offset": offset,
                    "limit": limit,
                    "total": len(filtered),
                    "cluster_total": len(all_rows),
                    "has_more": offset + len(page_rows) < len(filtered),
                    "items": page_rows,
                },
            )

        self.page.route("**/api/cluster/members*", handle_cluster_members)

        # Render cluster results directly with enriched pca.points
        cluster_payload = {
            "ok": True,
            "library": "demo_lib",
            "n_molecules": 31,
            "library_size": 31,
            "k": 2,
            "inertia": 1.2,
            "silhouette": 0.65,
            "pick_spread": {"min_distance": 0.42, "mean_distance": 0.55},
            "clusters": [
                {"id": 0, "size": 30, "share": 30 / 31, "mean_similarity": 0.88, "representative": {"index": 0, "name": "C0_Mol_1", "smiles": "c1ccccc1"}},
                {"id": 1, "size": 1, "share": 1 / 31, "mean_similarity": 0.91, "representative": {"index": 30, "name": "Rep1", "smiles": "CCO"}},
            ],
            "picked": [
                {"rank": 1, "index": 0, "cluster": 0, "name": "Pick1", "smiles": "CCC"},
                {"rank": 2, "index": 2, "cluster": 0, "name": "Pick2", "smiles": "CCCC"},
            ],
            "n_picked": 2,
            "pca": {
                "explained_ratio": [0.6, 0.3],
                "points": [
                    {"x": 0.1, "y": 0.2, "c": 0, "name": "C0_Mol_1", "smiles": "c1ccccc1", "index": 0, "rep": True, "pick": True},
                    {"x": 0.4, "y": 0.5, "c": 0, "name": "C0_Mol_2", "smiles": "CCO", "index": 1, "rep": False, "pick": False},
                    {"x": 0.8, "y": 0.7, "c": 1, "name": "Rep1", "smiles": "CCO", "index": 30, "rep": True, "pick": False},
                ],
            },
            "output_csv_name": "cluster_out.csv",
        }
        self.page.locator("#tab-btn-cluster").click()
        self.page.evaluate(
            """(res) => {
                // Trigger cluster UI via existing mock run path
                window.__overrideClusterResult = res;
            }""",
            cluster_payload,
        )
        self.page.route(
            "**/api/jobs/job-cluster-enriched",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-enriched", "status": "done", "result": cluster_payload, "logs": []}),
        )
        self.page.route(
            "**/api/cluster",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-enriched"}),
        )
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()

        # 1. Auto-sync bridge source when toggling inactive list (.cluster-rep-check while in "picked" mode)
        expect(self.page.locator("#cluster-bridge-src-picked")).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator("#cluster-picks-card")).to_have_class(re.compile(r"\bis-bridge-source\b"))
        self.page.locator("#cluster-list .cluster-rep-check").nth(1).uncheck()
        expect(self.page.locator("#cluster-bridge-src-reps")).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator("#cluster-reps-card")).to_have_class(re.compile(r"\bis-bridge-source\b"))
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("1 of 2 cluster representative(s) selected")
        self.page.wait_for_timeout(350)
        status_log = self.page.evaluate("() => window.__testStatusLog")
        self.assertTrue(any("1 of 2 cluster representative(s) selected" in msg for msg in status_log))
        self.page.locator("#btn-cluster-to-predict").click()
        self.assertEqual(self.page.locator("#pred-smiles-input").input_value(), "C0_Mol_1,c1ccccc1")

        # Return to cluster panel; toggling .cluster-pick-check switches back to "picked"
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#cluster-pick-grid .cluster-pick-check").nth(0).uncheck()
        expect(self.page.locator("#cluster-bridge-src-picked")).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("1 of 2 MaxMin pick(s) selected")

        # 2. Distinct overlays in SVG scatter + click & Enter-key inspection
        expect(self.page.locator("#cluster-scatter-key")).to_be_visible()
        expect(self.page.locator('#cluster-svg-wrap .scatter-mark[data-rep="1"]')).to_have_count(2)
        expect(self.page.locator('#cluster-svg-wrap .scatter-mark[data-pick="1"]')).to_have_count(1)

        rep_mark = self.page.locator('#cluster-svg-wrap .scatter-mark[data-i="0"]')
        rep_mark.click()
        expect(self.page.locator("#cluster-point-detail")).to_be_visible()
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("C0_Mol_1")
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("c1ccccc1")

        expect(self.page.locator('#cluster-point-detail [data-card-action="predict"]')).to_have_attribute(
            "data-library", "demo_lib", timeout=1000
        )
        # Press Enter on another mark via keyboard
        other_mark = self.page.locator('#cluster-svg-wrap .scatter-mark[data-i="2"]')
        other_mark.focus()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("Rep1")
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("CCO")

        # 3. Open Cluster Member Drawer from legend focus & from .cluster-row, paginate, filter, and hand off
        self.page.locator('#cluster-legend button[data-c="0"]').click()
        expect(self.page.locator("#btn-legend-inspect-cluster")).to_be_visible()
        self.page.locator("#btn-legend-inspect-cluster").click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(24)
        expect(self.page.locator("#cluster-member-sel-meta")).to_have_text("30 of 30 cluster member(s) selected")
        expect(self.page.locator("#cluster-member-page-info")).to_contain_text("Page 1 of 2")

        expect(self.page.locator('#cluster-member-drawer-body [data-card-action="predict"]').first).to_have_attribute(
            "data-library", "demo_lib"
        )
        self.page.locator("#pred-library-select").evaluate("el => el.value = ''")
        # Uncheck 1 item on page 1, paginate to page 2 (6 rows), then hand off to Predict -> 29 molecules
        self.page.locator("#cluster-member-drawer-body .cluster-member-check").nth(0).uncheck()
        expect(self.page.locator("#cluster-member-sel-meta")).to_have_text("29 of 30 cluster member(s) selected")
        self.page.locator("#btn-cluster-member-next").click()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(6)
        expect(self.page.locator("#cluster-member-page-info")).to_contain_text("Page 2 of 2")
        self.page.locator("#btn-cluster-member-to-predict").click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        pred_lines = [ln for ln in self.page.locator("#pred-smiles-input").input_value().splitlines() if ln.strip()]
        expect(self.page.locator("#pred-library-select")).to_have_value("demo_lib")
        self.assertEqual(len(pred_lines), 29)
        self.assertFalse(any(ln.startswith("C0_Mol_1,") for ln in pred_lines))

        # 4. save_csv=false hides/disables member drawer trigger with inline hint
        no_csv_payload = {**cluster_payload, "output_csv_name": None}
        self.page.route(
            "**/api/jobs/job-cluster-nocsv",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-nocsv", "status": "done", "result": no_csv_payload, "logs": []}),
        )
        self.page.route(
            "**/api/cluster",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-nocsv"}),
        )
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-no-csv-hint")).to_be_visible()
        expect(self.page.locator("#cluster-list .cluster-inspect-btn").first).to_be_disabled()

    def test_cluster_drawer_bulk_busy_guard_abort_feedback_and_clipboard_retry(self):
        bulk_btn_ids = [
            "btn-cluster-member-export-csv",
            "btn-cluster-member-copy-smiles",
            "btn-cluster-member-to-predict",
            "btn-cluster-member-to-encode",
            "btn-cluster-member-to-scaffold",
        ]
        cluster_members = [
            {
                "index": i,
                "name": f"C0_Mol_{i + 1}",
                "smiles": "c1ccccc1" if i % 2 == 0 else "CCO",
                "cluster": 0,
                "is_representative": i == 0,
                "is_maxmin_pick": i in (0, 2),
                "svg": "<svg role='img' aria-label='mol'></svg>",
            }
            for i in range(30)
        ]

        def handle_cluster_members(route):
            qs = parse_qs(urlsplit(route.request.url).query)
            offset = int(qs.get("offset", ["0"])[0])
            limit = int(qs.get("limit", ["24"])[0])
            page_rows = cluster_members[offset : offset + limit]
            return route.fulfill(
                status=200,
                json={
                    "csv_name": "cluster_out.csv",
                    "cluster_id": 0,
                    "q": "",
                    "offset": offset,
                    "limit": limit,
                    "total": len(cluster_members),
                    "cluster_total": len(cluster_members),
                    "has_more": offset + len(page_rows) < len(cluster_members),
                    "items": page_rows,
                },
            )

        self.page.route("**/api/cluster/members*", handle_cluster_members)

        cluster_payload = {
            "ok": True,
            "library": "demo_lib",
            "n_molecules": 30,
            "library_size": 30,
            "k": 1,
            "inertia": 1.0,
            "silhouette": 0.7,
            "pick_spread": {"min_distance": 0.4, "mean_distance": 0.5},
            "clusters": [
                {
                    "id": 0,
                    "size": 30,
                    "share": 1.0,
                    "mean_similarity": 0.9,
                    "representative": {"index": 0, "name": "C0_Mol_1", "smiles": "c1ccccc1"},
                }
            ],
            "picked": [
                {"rank": 1, "index": 0, "cluster": 0, "name": "C0_Mol_1", "smiles": "c1ccccc1"},
            ],
            "n_picked": 1,
            "pca": {
                "explained_ratio": [0.6, 0.3],
                "points": [
                    {"x": 0.1, "y": 0.2, "c": 0, "name": "C0_Mol_1", "smiles": "c1ccccc1", "index": 0, "rep": True, "pick": True},
                ],
            },
            "output_csv_name": "cluster_out.csv",
        }
        self.page.route(
            "**/api/jobs/job-cluster-bulk-guard",
            lambda route: route.fulfill(
                status=200,
                json={"job_id": "job-cluster-bulk-guard", "status": "done", "result": cluster_payload, "logs": []},
            ),
        )
        self.page.route(
            "**/api/cluster",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-bulk-guard"}),
        )

        # Wrap window.fetch so limit=5000 bulk fetches can be held in-flight, aborted via AbortSignal,
        # rejected, or resolved deterministically without blocking Playwright's route handler.
        self.page.evaluate(
            """(allRows) => {
                const origFetch = window.fetch.bind(window);
                window.__bulkFetchCount = 0;
                window.__bulkAbortedCount = 0;
                window.__pendingBulk = [];
                window.fetch = (url, opts = {}) => {
                    const urlStr = String(url);
                    const isBulkExport = urlStr.includes("/api/cluster/members/export");
                    const isBulkMembers = urlStr.includes("/api/cluster/members") && urlStr.includes("limit=5000");
                    if (isBulkExport || isBulkMembers) {
                        window.__bulkFetchCount += 1;
                        return new Promise((resolve, reject) => {
                            const entry = {
                                settled: false,
                                resolveSuccess() {
                                    if (this.settled) return;
                                    this.settled = true;
                                    if (isBulkExport) {
                                        resolve(new Response("name,smiles,cluster,is_representative,is_maxmin_pick,library_index\\r\\n", {
                                            status: 200,
                                            headers: { "Content-Type": "text/csv; charset=utf-8" },
                                        }));
                                        return;
                                    }
                                    resolve(new Response(JSON.stringify({
                                        csv_name: "cluster_out.csv",
                                        cluster_id: 0,
                                        q: "",
                                        offset: 0,
                                        limit: 5000,
                                        total: allRows.length,
                                        cluster_total: allRows.length,
                                        has_more: false,
                                        items: allRows,
                                    }), { status: 200, headers: { "Content-Type": "application/json" } }));
                                },
                                rejectError(msg) {
                                    if (this.settled) return;
                                    this.settled = true;
                                    reject(new Error(msg));
                                },
                            };
                            const signal = opts && opts.signal;
                            if (signal) {
                                const onAbort = () => {
                                    if (entry.settled) return;
                                    entry.settled = true;
                                    window.__bulkAbortedCount += 1;
                                    reject(new DOMException("Aborted", "AbortError"));
                                };
                                if (signal.aborted) {
                                    onAbort();
                                    return;
                                }
                                signal.addEventListener("abort", onAbort, { once: true });
                            }
                            window.__pendingBulk.push(entry);
                        });
                    }
                    return origFetch(url, opts);
                };
            }""",
            cluster_members,
        )

        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()

        def open_drawer():
            self.page.locator('#cluster-list .cluster-inspect-btn[data-inspect-cluster="0"]').click()
            expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
            expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(24)

        def assert_all_bulk_buttons_idle():
            for bid in bulk_btn_ids:
                btn = self.page.locator(f"#{bid}")
                expect(btn).to_be_enabled()
                self.assertIsNone(btn.get_attribute("aria-busy"))

        # 1. Duplicate-click blocking, busy state, sibling disable, and error restoration
        open_drawer()
        self.page.locator("#btn-cluster-member-export-csv").click()
        expect(self.page.locator("#btn-cluster-member-export-csv")).to_have_attribute("aria-busy", "true")
        expect(self.page.locator("#btn-cluster-member-export-csv")).to_be_disabled()
        for bid in bulk_btn_ids[1:]:
            expect(self.page.locator(f"#{bid}")).to_be_disabled()
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 1)

        # Programmatically dispatch duplicate clicks while busy; lock must block extra fetches
        self.page.evaluate(
            """() => {
                document.getElementById("btn-cluster-member-export-csv").dispatchEvent(new MouseEvent("click", { bubbles: true }));
                document.getElementById("btn-cluster-member-to-predict").dispatchEvent(new MouseEvent("click", { bubbles: true }));
            }"""
        )
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 1)

        # Reject fetch with a network error -> toast shown and all 5 buttons restored cleanly
        self.page.evaluate("() => window.__pendingBulk.shift().rejectError('Simulated network error')")
        expect(self.page.locator("#global-toast")).to_be_visible()
        expect(self.page.locator("#global-toast")).to_contain_text("Simulated network error")
        assert_all_bulk_buttons_idle()

        # 2. Pagination aborts in-flight bulk action and shows localized cancellation toast
        self.page.locator("#btn-cluster-member-to-predict").click()
        expect(self.page.locator("#btn-cluster-member-to-predict")).to_have_attribute("aria-busy", "true")
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 2)

        self.page.locator("#btn-cluster-member-next").click()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(6)
        self.assertEqual(self.page.evaluate("() => window.__bulkAbortedCount"), 1)
        expect(self.page.locator("#global-toast")).to_contain_text("Cluster member bulk action cancelled")
        assert_all_bulk_buttons_idle()

        # 3. Closing drawer aborts in-flight bulk action with toast; closing idle drawer shows no toast
        self.page.locator("#btn-cluster-member-to-encode").click()
        expect(self.page.locator("#btn-cluster-member-to-encode")).to_have_attribute("aria-busy", "true")
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 3)

        self.page.locator("#btn-cluster-member-close").click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        self.assertEqual(self.page.evaluate("() => window.__bulkAbortedCount"), 2)
        expect(self.page.locator("#global-toast")).to_contain_text("Cluster member bulk action cancelled")

        # Reopen drawer: all buttons must be enabled; closing while idle must not trigger a toast
        open_drawer()
        assert_all_bulk_buttons_idle()
        self.page.evaluate("() => { document.getElementById('global-toast').classList.add('hidden'); }")
        self.page.locator("#btn-cluster-member-close").click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        expect(self.page.locator("#global-toast")).to_be_hidden()

        # 4. Clipboard copy failure after async fetch offers fresh-gesture retry without extra /api/cluster/members call
        open_drawer()
        self.page.evaluate(
            """() => {
                window.__clipCalls = 0;
                window.__retriedCopyText = null;
                Object.defineProperty(navigator, "clipboard", {
                    configurable: true,
                    value: {
                        writeText: (text) => {
                            window.__clipCalls += 1;
                            if (window.__clipCalls === 1) {
                                return Promise.reject(new DOMException("NotAllowedError", "NotAllowedError"));
                            }
                            window.__retriedCopyText = text;
                            return Promise.resolve();
                        },
                    },
                });
                document.execCommand = () => false;
            }"""
        )
        self.page.locator("#btn-cluster-member-copy-smiles").click()
        expect(self.page.locator("#btn-cluster-member-copy-smiles")).to_have_attribute("aria-busy", "true")
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 4)

        self.page.evaluate("() => window.__pendingBulk.pop().resolveSuccess()")
        expect(self.page.locator("#global-toast")).to_be_visible()
        expect(self.page.locator("#global-toast")).to_contain_text("Clipboard copy failed; click retry to copy 30 SMILES")
        retry_btn = self.page.locator("#global-toast .toast-action-btn")
        expect(retry_btn).to_be_visible()
        expect(retry_btn).to_have_text("Retry Copy")
        assert_all_bulk_buttons_idle()

        retry_btn.click()
        expect(self.page.locator("#global-toast")).to_contain_text("Copied 30 SMILES to clipboard")
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 4)
        copied_lines = self.page.evaluate("() => (window.__retriedCopyText || '').split('\\n').filter(Boolean)")
        self.assertEqual(len(copied_lines), 30)

        # 5. Successful handoff closes drawer without abort toast and restores all buttons for next open
        self.page.locator("#btn-cluster-member-to-predict").click()
        expect(self.page.locator("#btn-cluster-member-to-predict")).to_have_attribute("aria-busy", "true")
        self.assertEqual(self.page.evaluate("() => window.__bulkFetchCount"), 5)
        self.page.evaluate("() => window.__pendingBulk.pop().resolveSuccess()")
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        pred_lines = [ln for ln in self.page.locator("#pred-smiles-input").input_value().splitlines() if ln.strip()]
        self.assertEqual(len(pred_lines), 30)
        self.assertNotIn("cancelled", self.page.locator("#global-toast").inner_text().lower())

        self.page.locator("#tab-btn-cluster").click()
        open_drawer()
        assert_all_bulk_buttons_idle()

    def test_cluster_drawer_studio_upfront_guard_bulk_export_and_parallel_fetch(self):
        total_members = 12_000
        first_page_rows = [
            {
                "index": i,
                "name": f"BigMol_{i + 1}",
                "smiles": "c1ccccc1" if i % 2 == 0 else "CCO",
                "cluster": 0,
                "is_representative": i == 0,
                "is_maxmin_pick": i == 0,
                "svg": "<svg role='img' aria-label='mol'></svg>",
            }
            for i in range(24)
        ]

        def handle_cluster_members(route):
            qs = parse_qs(urlsplit(route.request.url).query)
            offset = int(qs.get("offset", ["0"])[0])
            limit = int(qs.get("limit", ["24"])[0])
            q = qs.get("q", [""])[0]
            if limit <= 24:
                rows = first_page_rows if not q else first_page_rows[:2]
                total = total_members if not q else 2
                return route.fulfill(
                    status=200,
                    json={
                        "csv_name": "cluster_big.csv",
                        "cluster_id": 0,
                        "q": q,
                        "offset": offset,
                        "limit": limit,
                        "total": total,
                        "cluster_total": total_members,
                        "has_more": offset + len(rows) < total,
                        "items": rows,
                    },
                )
            return route.fulfill(status=500, json={"detail": "unexpected unintercepted bulk call"})

        self.page.route("**/api/cluster/members?*", handle_cluster_members)

        cluster_payload = {
            "ok": True,
            "library": "big_lib",
            "n_molecules": total_members,
            "library_size": total_members,
            "k": 1,
            "inertia": 1.0,
            "silhouette": None,
            "pick_spread": {"min_distance": 0.4, "mean_distance": 0.5},
            "clusters": [
                {
                    "id": 0,
                    "size": total_members,
                    "share": 1.0,
                    "mean_similarity": 0.9,
                    "representative": {"index": 0, "name": "BigMol_1", "smiles": "c1ccccc1"},
                }
            ],
            "picked": [{"rank": 1, "index": 0, "cluster": 0, "name": "BigMol_1", "smiles": "c1ccccc1"}],
            "n_picked": 1,
            "pca": {
                "explained_ratio": [0.6, 0.3],
                "points": [
                    {"x": 0.1, "y": 0.2, "c": 0, "name": "BigMol_1", "smiles": "c1ccccc1", "index": 0, "rep": True, "pick": True},
                ],
            },
            "output_csv_name": "cluster_big.csv",
        }
        self.page.route(
            "**/api/jobs/job-cluster-big",
            lambda route: route.fulfill(
                status=200,
                json={"job_id": "job-cluster-big", "status": "done", "result": cluster_payload, "logs": []},
            ),
        )
        self.page.route(
            "**/api/cluster",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-big"}),
        )

        self.page.evaluate(
            """() => {
                const origFetch = window.fetch.bind(window);
                window.__bulkMemberCalls = [];
                window.__exportCalls = [];
                window.__exportAborted = 0;
                window.__pendingExport = [];
                window.__pendingParallel = [];
                window.__maxConcurrentParallel = 0;
                let activeParallel = 0;
                window.fetch = (url, opts = {}) => {
                    const urlStr = String(url);
                    if (urlStr.includes("/api/cluster/members/export")) {
                        const body = JSON.parse(opts.body || "{}");
                        window.__exportCalls.push(body);
                        return new Promise((resolve, reject) => {
                            const entry = {
                                settled: false,
                                resolveCsv(csvText) {
                                    if (this.settled) return;
                                    this.settled = true;
                                    resolve(new Response(csvText, {
                                        status: 200,
                                        headers: { "Content-Type": "text/csv; charset=utf-8" },
                                    }));
                                },
                            };
                            const signal = opts && opts.signal;
                            if (signal) {
                                const onAbort = () => {
                                    if (entry.settled) return;
                                    entry.settled = true;
                                    window.__exportAborted += 1;
                                    reject(new DOMException("Aborted", "AbortError"));
                                };
                                if (signal.aborted) {
                                    onAbort();
                                    return;
                                }
                                signal.addEventListener("abort", onAbort, { once: true });
                            }
                            window.__pendingExport.push(entry);
                        });
                    }
                    if (urlStr.includes("/api/cluster/members") && urlStr.includes("limit=5000")) {
                        const qs = new URL(urlStr, window.location.origin).searchParams;
                        const offset = Number(qs.get("offset") || "0");
                        window.__bulkMemberCalls.push(offset);
                        activeParallel += 1;
                        window.__maxConcurrentParallel = Math.max(window.__maxConcurrentParallel, activeParallel);
                        return new Promise((resolve, reject) => {
                            const entry = {
                                offset,
                                settled: false,
                                resolvePage(items, hasMore) {
                                    if (this.settled) return;
                                    this.settled = true;
                                    activeParallel -= 1;
                                    resolve(new Response(JSON.stringify({
                                        csv_name: "cluster_big.csv",
                                        cluster_id: 0,
                                        q: "",
                                        offset,
                                        limit: 5000,
                                        total: 12000,
                                        cluster_total: 12000,
                                        has_more: hasMore,
                                        items,
                                    }), { status: 200, headers: { "Content-Type": "application/json" } }));
                                },
                            };
                            const signal = opts && opts.signal;
                            if (signal) {
                                signal.addEventListener("abort", () => {
                                    if (entry.settled) return;
                                    entry.settled = true;
                                    activeParallel -= 1;
                                    reject(new DOMException("Aborted", "AbortError"));
                                }, { once: true });
                            }
                            window.__pendingParallel.push(entry);
                        });
                    }
                    return origFetch(url, opts);
                };
            }"""
        )

        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        self.page.locator('#cluster-list .cluster-inspect-btn[data-inspect-cluster="0"]').click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(24)

        # 1. Upfront Studio limit guard rejects immediately with ZERO /api/cluster/members bulk requests
        self.page.locator("#btn-cluster-member-to-studio").click()
        expect(self.page.locator("#global-toast")).to_be_visible()
        expect(self.page.locator("#global-toast")).to_contain_text("200")
        self.assertEqual(self.page.evaluate("() => window.__bulkMemberCalls.length"), 0)

        # 2. Export CSV sends ONE POST /api/cluster/members/export with exclusions and aborts cleanly on drawer close
        self.page.locator("#cluster-member-drawer-body .cluster-member-check").nth(0).uncheck()
        self.page.locator("#btn-cluster-member-export-csv").click()
        expect(self.page.locator("#btn-cluster-member-export-csv")).to_have_attribute("aria-busy", "true")
        self.assertEqual(self.page.evaluate("() => window.__exportCalls.length"), 1)
        self.assertEqual(self.page.evaluate("() => window.__bulkMemberCalls.length"), 0)
        export_req = self.page.evaluate("() => window.__exportCalls[0]")
        self.assertEqual(export_req["csv_name"], "cluster_big.csv")
        self.assertEqual(export_req["cluster_id"], 0)
        self.assertTrue(export_req["select_all"])
        self.assertEqual(export_req["excluded_keys"], ["0:c1ccccc1"])

        # Closing drawer aborts in-flight export
        self.page.locator("#btn-cluster-member-close").click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        self.assertEqual(self.page.evaluate("() => window.__exportAborted"), 1)
        expect(self.page.locator("#global-toast")).to_contain_text("Cluster member bulk action cancelled")

        # Reopen and test successful single-request export
        self.page.locator('#cluster-list .cluster-inspect-btn[data-inspect-cluster="0"]').click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(24)
        self.page.locator("#btn-cluster-member-export-csv").click()
        self.assertEqual(self.page.evaluate("() => window.__exportCalls.length"), 2)
        self.page.evaluate(
            """() => window.__pendingExport.pop().resolveCsv("name,smiles,cluster,is_representative,is_maxmin_pick,library_index\\r\\nBigMol_1,c1ccccc1,0,1,1,0\\r\\n")"""
        )
        expect(self.page.locator("#global-toast")).to_contain_text("cluster_big_c1_members.csv")

        # 3. Non-CSV bulk handoff fetches 3 pages (12,000 / 5,000) in parallel and preserves exact row order
        self.page.locator("#btn-cluster-member-to-predict").click()
        self.page.wait_for_function("() => window.__pendingParallel.length === 3")
        self.assertEqual(self.page.evaluate("() => window.__bulkMemberCalls"), [0, 5000, 10000])
        self.assertEqual(self.page.evaluate("() => window.__maxConcurrentParallel"), 3)

        # Resolve out of order: offset 10000 -> offset 0 -> offset 5000
        self.page.evaluate(
            """() => {
                const byOff = Object.fromEntries(window.__pendingParallel.map((e) => [e.offset, e]));
                byOff[10000].resolvePage([{ index: 10000, name: "Page2_Mol", smiles: "CCC", cluster: 0 }], false);
                byOff[0].resolvePage([{ index: 0, name: "Page0_Mol", smiles: "c1ccccc1", cluster: 0 }], true);
                byOff[5000].resolvePage([{ index: 5000, name: "Page1_Mol", smiles: "CCO", cluster: 0 }], true);
            }"""
        )
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        pred_lines = [ln for ln in self.page.locator("#pred-smiles-input").input_value().splitlines() if ln.strip()]
        self.assertEqual(pred_lines, ["Page0_Mol,c1ccccc1", "Page1_Mol,CCO", "Page2_Mol,CCC"])

    def test_predict_applicability_badges_filtering_export_and_legacy_fallback(self):
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill(
            "InDom,c1ccccc1\nNovelMol,c1ccncc1\nHeavyMol,CCCCCCCCCCCCCCCCCCCC"
        )
        pred_payload = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.12,
            "output_csv_name": "pred_app.csv",
            "rows": [
                {"index": 0, "name": "InDom", "smiles": "c1ccccc1", "prediction": 2.4, "applicability": "in_domain", "novel_scaffold": False},
                {"index": 1, "name": "NovelMol", "smiles": "c1ccncc1", "prediction": 3.9, "applicability": "novel_scaffold", "novel_scaffold": True},
                {"index": 2, "name": "HeavyMol", "smiles": "CCCCCCCCCCCCCCCCCCCC", "prediction": 1.1, "applicability": "mw_out_of_range", "novel_scaffold": False},
            ],
        }
        self.page.route(
            "**/api/predict",
            lambda route: route.fulfill(status=200, json={"job_id": "job-pred-app"}),
        )
        self.page.route(
            "**/api/jobs/job-pred-app",
            lambda route: route.fulfill(status=200, json={"job_id": "job-pred-app", "status": "done", "result": pred_payload, "logs": []}),
        )
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        # Verify per-row applicability badges render for all 3 statuses
        expect(self.page.locator('#pred-result-tbody [data-applicability="in_domain"]')).to_have_count(1)
        expect(self.page.locator('#pred-result-tbody [data-applicability="novel_scaffold"]')).to_have_count(1)
        expect(self.page.locator('#pred-result-tbody [data-applicability="mw_out_of_range"]')).to_have_count(1)

        # Filter to in_domain only
        self.page.locator("#pred-filter-applicability").select_option("in_domain")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(1)
        expect(self.page.locator("#pred-result-tbody")).to_contain_text("InDom")

        # Export selected CSV while filtered to in_domain and verify applicability column is present
        self.page.evaluate(
            """() => {
                window.__capturedBlob = null;
                const origCreate = URL.createObjectURL;
                URL.createObjectURL = (blob) => { window.__capturedBlob = blob; return origCreate.call(URL, blob); };
            }"""
        )
        self.page.locator("#btn-pred-export-csv").click()
        exported_csv = self.page.evaluate("async () => window.__capturedBlob ? await window.__capturedBlob.text() : ''")
        self.assertIn("applicability", exported_csv.splitlines()[0])
        self.assertIn("InDom", exported_csv)
        self.assertIn("in_domain", exported_csv)
        self.assertNotIn("NovelMol", exported_csv)

        # Filter to novel_only
        self.page.locator("#pred-filter-applicability").select_option("novel_only")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(1)
        expect(self.page.locator("#pred-result-tbody")).to_contain_text("NovelMol")

        # Legacy model without applicability metadata resets filter safely to all and renders unknown badge
        legacy_payload = {
            "ok": True,
            "engine": "windows",
            "elapsed_sec": 0.08,
            "output_csv_name": "pred_legacy.csv",
            "rows": [
                {"index": 0, "name": "LegacyA", "smiles": "CCO", "prediction": 0.5},
                {"index": 1, "name": "LegacyB", "smiles": "CCC", "prediction": 0.9},
            ],
        }
        self.page.route(
            "**/api/predict",
            lambda route: route.fulfill(status=200, json={"job_id": "job-pred-legacy"}),
        )
        self.page.route(
            "**/api/jobs/job-pred-legacy",
            lambda route: route.fulfill(status=200, json={"job_id": "job-pred-legacy", "status": "done", "result": legacy_payload, "logs": []}),
        )
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-filter-applicability")).to_have_value("all")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(2)
        expect(self.page.locator('#pred-result-tbody [data-applicability="unknown"]')).to_have_count(2)

    def test_studio_handoff_across_result_bars_preserves_inputs_and_enforces_limits(self):
        # Intercept studio.html inside the iframe with a lightweight handshake stub that records studio-start
        stub_studio_html = """<!doctype html><html><body><script>
            window.addEventListener("message", (event) => {
                if (event.data && event.data.kind === "studio-start") {
                    parent.__studioStartPayloads = parent.__studioStartPayloads || [];
                    parent.__studioStartPayloads.push(event.data);
                }
            });
            parent.postMessage({ kind: "studio-ready" }, location.origin);
        </script></body></html>"""
        self.page.route(
            "**/static/studio.html*",
            lambda route: route.fulfill(status=200, content_type="text/html; charset=utf-8", body=stub_studio_html),
        )

        # Seed distinct sentinel text in raw input textareas to verify Studio handoff never overwrites them
        self.page.evaluate(
            """() => {
                document.getElementById('encode-smiles-input').value = 'SentEnc,CCO';
                document.getElementById('pred-smiles-input').value = 'SentPred,CCC';
                document.getElementById('scaffold-smiles-input').value = 'SentScaf,CCCC';
            }"""
        )

        # 1. Predict result bar -> Studio (plus 0-selected and >200-selected guardrails)
        self.page.locator("#tab-btn-train").click()
        many_rows = [
            {"index": i, "name": f"Mol_{i + 1}", "smiles": "c1ccccc1", "prediction": float(i), "applicability": "in_domain", "novel_scaffold": False}
            for i in range(205)
        ]
        self.page.route(
            "**/api/predict",
            lambda route: route.fulfill(status=200, json={"job_id": "job-pred-205"}),
        )
        self.page.route(
            "**/api/jobs/job-pred-205",
            lambda route: route.fulfill(
                status=200,
                json={"job_id": "job-pred-205", "status": "done", "result": {"ok": True, "engine": "windows", "elapsed_sec": 0.1, "output_csv_name": "pred_205.csv", "rows": many_rows}, "logs": []},
            ),
        )
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()

        # >200 selected shows error toast and does NOT open studio-shell
        self.page.locator("#btn-pred-to-studio").click()
        expect(self.page.locator("#global-toast")).to_contain_text("200")
        self.assertFalse(self.page.evaluate("() => document.getElementById('studio-shell').open"))

        # 0 selected shows error toast and does NOT open studio-shell
        self.page.locator("#btn-pred-clear").click()
        self.page.locator("#btn-pred-to-studio").click()
        expect(self.page.locator("#global-toast")).to_contain_text("Select at least 1 molecule")
        self.assertFalse(self.page.evaluate("() => document.getElementById('studio-shell').open"))

        # Select 2 molecules -> opens studio-shell with returnTarget='pred' and preserves textareas
        self.page.locator("#pred-result-tbody .pred-row-check").nth(0).check()
        self.page.locator("#pred-result-tbody .pred-row-check").nth(1).check()
        self.page.locator("#btn-pred-to-studio").click()
        self.page.wait_for_function("() => (window.__studioStartPayloads || []).length === 1")
        payload_pred = self.page.evaluate("() => window.__studioStartPayloads[0]")
        self.assertEqual(payload_pred["target"], "pred")
        self.assertEqual([m["name"] for m in payload_pred["molecules"]], ["Mol_1", "Mol_2"])
        self.page.evaluate("() => document.getElementById('studio-shell').close()")

        # 2. Encode result bar -> Studio
        self.page.locator("#tab-btn-encode").click()
        self.page.route(
            "**/api/encode",
            lambda route: route.fulfill(status=200, json={"job_id": "job-enc-studio"}),
        )
        self.page.route(
            "**/api/jobs/job-enc-studio",
            lambda route: route.fulfill(
                status=200,
                json={
                    "job_id": "job-enc-studio",
                    "status": "done",
                    "result": {
                        "ok": True,
                        "engine": "windows",
                        "conformer_backend": "rdkit",
                        "valid_count": 2,
                        "total_count": 2,
                        "dim": 4,
                        "elapsed_sec": 0.1,
                        "peak_vram_mib": 0,
                        "output_npy_name": "enc_studio.npy",
                        "output_csv_name": "enc_studio.csv",
                        "rows": [
                            {"index": 0, "name": "EncA", "smiles": "c1ccccc1", "ok": True, "norm": 1.0, "preview": [0.1, 0.2, 0.3, 0.4]},
                            {"index": 1, "name": "EncB", "smiles": "CCO", "ok": True, "norm": 1.0, "preview": [0.1, 0.2, 0.3, 0.4]},
                        ],
                    },
                    "logs": [],
                },
            ),
        )
        self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-results")).to_be_visible()
        self.page.locator("#btn-encode-to-studio").click()
        self.page.wait_for_function("() => (window.__studioStartPayloads || []).length === 2")
        payload_enc = self.page.evaluate("() => window.__studioStartPayloads[1]")
        self.assertEqual(payload_enc["target"], "encode")
        self.assertEqual([m["name"] for m in payload_enc["molecules"]], ["EncA", "EncB"])
        self.page.evaluate("() => document.getElementById('studio-shell').close()")

        # 3. Scaffold result bar -> Studio
        self.page.locator("#tab-btn-scaffold").click()
        self.page.route(
            "**/api/scaffold",
            lambda route: route.fulfill(
                status=200,
                json={
                    "ok": True,
                    "n_total": 2,
                    "n_scaffolds": 2,
                    "n_splits": 2,
                    "leakage_count": 0,
                    "split_counts": {"Train": 1, "Test": 1},
                    "output_csv_name": "scaf_studio.csv",
                    "rows": [
                        {"index": 0, "name": "ScafA", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "Train"},
                        {"index": 1, "name": "ScafB", "smiles": "c1ccncc1", "scaffold": "c1ccncc1", "split": "Test"},
                    ],
                },
            ),
        )
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.page.locator("#btn-scaffold-to-studio").click()
        self.page.wait_for_function("() => (window.__studioStartPayloads || []).length === 3")
        payload_scaf = self.page.evaluate("() => window.__studioStartPayloads[2]")
        self.assertEqual(payload_scaf["target"], "scaffold")
        self.assertEqual([m["name"] for m in payload_scaf["molecules"]], ["ScafA", "ScafB"])
        self.page.evaluate("() => document.getElementById('studio-shell').close()")

        # Verify none of the raw input textareas were modified
        self.assertEqual(self.page.locator("#encode-smiles-input").input_value(), "SentEnc,CCO")
        self.assertEqual(self.page.locator("#pred-smiles-input").input_value(), "SentPred,CCC")
        self.assertEqual(self.page.locator("#scaffold-smiles-input").input_value(), "SentScaf,CCCC")

    def test_cluster_member_drawer_dialog_accessibility_and_focus_management(self):
        cluster_payload = {
            "ok": True,
            "library": "demo_lib",
            "library_size": 30,
            "n_molecules": 30,
            "k": 1,
            "inertia": 1.0,
            "silhouette": 0.52,
            "pick_spread": {"min_distance": 0.25, "mean_distance": 0.4},
            "output_csv_name": "cluster_a11y.csv",
            "clusters": [
                {
                    "id": 0,
                    "size": 30,
                    "share": 1.0,
                    "mean_similarity": 0.88,
                    "representative": {"index": 0, "name": "A11y_Mol_1", "smiles": "c1ccccc1"},
                }
            ],
            "picked": [
                {"rank": 1, "index": 0, "cluster": 0, "name": "A11y_Mol_1", "smiles": "c1ccccc1"},
            ],
            "n_picked": 1,
            "pca": {
                "explained_ratio": [0.6, 0.3],
                "points": [
                    {"x": 0.1, "y": 0.2, "c": 0, "name": "A11y_Mol_1", "smiles": "c1ccccc1", "index": 0, "rep": True, "pick": True},
                ],
            },
        }
        members_all = [
            {
                "index": i,
                "name": f"A11y_Mol_{i + 1}",
                "smiles": "c1ccccc1" if i % 2 == 0 else "CCO",
                "cluster": 0,
                "is_representative": i == 0,
                "is_maxmin_pick": i == 0,
                "svg": "",
            }
            for i in range(30)
        ]

        self.page.route(
            "**/api/cluster",
            lambda route: route.fulfill(status=200, json={"job_id": "job-cluster-a11y"}),
        )
        self.page.route(
            "**/api/jobs/job-cluster-a11y",
            lambda route: route.fulfill(
                status=200,
                json={"job_id": "job-cluster-a11y", "status": "done", "result": cluster_payload, "logs": []},
            ),
        )

        # Wrap fetch for /api/cluster/members so we can observe the loading state and simulate an error
        self.page.evaluate(
            """(membersAll) => {
                window.__memberReqs = [];
                window.__memberMode = "defer";
                const origFetch = window.fetch.bind(window);
                window.fetch = (input, init) => {
                    const url = typeof input === "string" ? input : (input && input.url) || "";
                    if (url.includes("/api/cluster/members")) {
                        const parsed = new URL(url, window.location.origin);
                        const offset = Number(parsed.searchParams.get("offset") || "0");
                        const limit = Number(parsed.searchParams.get("limit") || "24");
                        const q = (parsed.searchParams.get("q") || "").trim().toLowerCase();
                        const filtered = q
                            ? membersAll.filter((m) => m.name.toLowerCase().includes(q) || m.smiles.toLowerCase().includes(q))
                            : membersAll;
                        const makeResponse = () => new Response(JSON.stringify({
                            ok: true,
                            cluster_id: 0,
                            total: filtered.length,
                            cluster_total: membersAll.length,
                            offset,
                            limit,
                            has_more: offset + limit < filtered.length,
                            items: filtered.slice(offset, offset + limit),
                        }), { status: 200, headers: { "Content-Type": "application/json" } });
                        if (window.__memberMode === "immediate") {
                            return Promise.resolve(makeResponse());
                        }
                        return new Promise((resolve, reject) => {
                            window.__memberReqs.push({
                                resolveOk: () => resolve(makeResponse()),
                                rejectErr: (msg) => reject(new Error(msg || "Members fetch failed")),
                            });
                        });
                    }
                    return origFetch(input, init);
                };
            }""",
            members_all,
        )

        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()

        trigger = self.page.locator('#cluster-list .cluster-inspect-btn[data-inspect-cluster="0"]')
        trigger.focus()
        trigger.click()

        # 1. Immediate accessible name while request is still pending (SC 4.1.2)
        expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
        self.assertTrue(self.page.evaluate("Boolean(document.getElementById('cluster-member-drawer')?.open)"))
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-cluster-member-close")
        expect(self.page.locator("#cluster-member-drawer-title")).to_contain_text("Cluster 1")

        # 2. Title remains populated when /api/cluster/members fails, and Escape restores focus to trigger
        self.page.evaluate("() => window.__memberReqs.shift().rejectErr('Simulated member load failure')")
        expect(self.page.locator("#cluster-member-drawer-body")).to_contain_text("Simulated member load failure")
        expect(self.page.locator("#cluster-member-drawer-title")).to_contain_text("Cluster 1")
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        expect(trigger).to_be_focused()

        # 3. Reopen with immediate responses -> Tab focus containment + global shortcut suppression
        self.page.evaluate("() => { window.__memberMode = 'immediate'; }")
        trigger.click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(24)
        expect(self.page.locator("#cluster-member-drawer-title")).to_contain_text("Cluster 1 Members · 30")

        seen_in_drawer = set()
        for _ in range(30):
            self.page.keyboard.press("Tab")
            info = self.page.evaluate(
                """() => {
                    const d = document.getElementById('cluster-member-drawer');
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
                f"Focus escaped #cluster-member-drawer to inert background element: {info['outer']}",
            )
            if info["inside"]:
                seen_in_drawer.add((info["tag"], info["id"]))
        self.assertGreaterEqual(len(seen_in_drawer), 4)

        self.page.keyboard.press("Control+k")
        self.assertFalse(self.page.evaluate("Boolean(document.getElementById('command-palette')?.open)"))

        # 4. Pagination boundary focus handoff (never drops focus to document.body)
        next_btn = self.page.locator("#btn-cluster-member-next")
        prev_btn = self.page.locator("#btn-cluster-member-prev")
        close_btn = self.page.locator("#btn-cluster-member-close")

        next_btn.focus()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(6)
        expect(next_btn).to_be_disabled()
        expect(prev_btn).to_be_focused()

        self.page.keyboard.press("Enter")
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(24)
        expect(prev_btn).to_be_disabled()
        expect(next_btn).to_be_focused()

        # Filtering down to 1 page while next_btn is focused hands focus off to close_btn
        self.page.locator("#cluster-member-search").fill("A11y_Mol_10")
        next_btn.focus()
        expect(self.page.locator("#cluster-member-drawer-body .cluster-member-row")).to_have_count(1)
        expect(prev_btn).to_be_disabled()
        expect(next_btn).to_be_disabled()
        expect(close_btn).to_be_focused()

        # 5. Escape closes the native dialog and returns focus to trigger
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        expect(trigger).to_be_focused()

    def test_single_molecule_smiles_cell_and_card_quick_actions(self):
        # Capture Studio/WaveLens iframe postMessages and keep frames lightweight
        self.page.route(
            "http://workbench.test/static/studio.html*",
            lambda r: r.fulfill(
                content_type="text/html",
                body=(
                    "<!doctype html><html><body><script>"
                    "window.__studioMsgs=[];"
                    "window.addEventListener('message',e=>{window.__studioMsgs.push(e.data);});"
                    "window.parent.postMessage({kind:'studio-ready'},'*');"
                    "</script></body></html>"
                ),
            ),
        )
        self.page.route(
            "http://workbench.test/static/wavelens.html*",
            lambda r: r.fulfill(
                content_type="text/html",
                body=(
                    "<!doctype html><html><body><script>"
                    "window.__wlMsgs=[];"
                    "window.addEventListener('message',e=>{"
                    "window.__wlMsgs.push(e.data);"
                    "if(e.data&&e.data.kind==='wl-geometry'){"
                    "window.parent.postMessage({kind:'wl-geometry-ack',requestId:e.data.requestId,status:'ok'},'*');"
                    "}"
                    "});"
                    "window.parent.postMessage({kind:'wl-ready'},'*');"
                    "</script></body></html>"
                ),
            ),
        )

        # 1. Encode table: SMILES cell quick actions + empty SMILES omits buttons + checkboxes untouched
        self.encode_job_result = {
            "valid_count": 1,
            "total_count": 2,
            "dim": 2048,
            "elapsed_sec": 0.2,
            "peak_vram_mib": 64,
            "engine": "windows",
            "conformer_backend": "rdkit",
            "output_npy_name": "enc_out.npy",
            "output_csv_name": "enc_out.csv",
            "cosine": {"names": [], "matrix": []},
            "pca": {"points": [], "explained_ratio": [0.5, 0.5]},
            "rows": [
                {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "ok": True, "norm": 10.1, "preview": [0.1, 0.2]},
                {"index": 1, "name": "BlankRow", "smiles": "", "ok": False, "norm": None, "preview": []},
            ],
        }
        self.page.locator("#encode-smiles-input").fill("Aspirin,CC(=O)Oc1ccccc1C(=O)O\nBlankRow,")
        self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-results")).to_be_visible()
        # Column count preserved (7 columns)
        expect(self.page.locator("#encode-result-tbody tr").first.locator("td")).to_have_count(7)
        row0 = self.page.locator("#encode-result-tbody tr").nth(0)
        row1 = self.page.locator("#encode-result-tbody tr").nth(1)
        enc_studio_btn = row0.locator('.smiles-action-btn[data-card-action="studio"]')
        enc_wl_btn = row0.locator('.smiles-action-btn[data-card-action="wavelens"]')
        expect(enc_studio_btn).to_be_visible()
        expect(enc_wl_btn).to_be_visible()
        self.assertEqual(enc_studio_btn.get_attribute("aria-label"), "Open Aspirin in Molecular Studio")
        self.assertEqual(enc_wl_btn.get_attribute("aria-label"), "Send Aspirin to WaveLens")
        self.assertEqual(enc_studio_btn.get_attribute("title"), "Open this molecule in Molecular Studio")
        self.assertEqual(enc_wl_btn.get_attribute("title"), "Send this molecule to WaveLens")
        expect(row1.locator(".smiles-action-btn")).to_have_count(0)

        # Uncheck row 0, click WaveLens icon -> opens WaveLens without re-checking row 0
        row0.locator(".encode-row-check").uncheck()
        expect(row0.locator(".encode-row-check")).not_to_be_checked()
        enc_wl_btn.click()
        expect(self.page.locator("#panel-wavelens")).to_be_visible()
        self.page.locator("#tab-btn-encode").click()
        expect(row0.locator(".encode-row-check")).not_to_be_checked()

        # Click Studio icon -> opens Studio shell with single molecule, checkbox still untouched
        enc_studio_btn.click()
        expect(self.page.locator("#studio-shell")).to_be_visible()
        self.page.evaluate("() => document.getElementById('studio-shell').close()")
        expect(row0.locator(".encode-row-check")).not_to_be_checked()

        # 2. Predict table SMILES cell quick actions preserve checkboxes
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("MolA,CC(=O)Oc1ccccc1C(=O)O\nMolTop,COc1ccc2cc(C(C)C(=O)O)ccc2c1")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        pred_row0 = self.page.locator("#pred-result-tbody tr").nth(0)
        pred_row0.locator(".pred-row-check").uncheck()
        pred_row0.locator('.smiles-action-btn[data-card-action="wavelens"]').click()
        expect(self.page.locator("#panel-wavelens")).to_be_visible()
        self.page.locator("#tab-btn-train").click()
        expect(pred_row0.locator(".pred-row-check")).not_to_be_checked()

        # 3. Scaffold table SMILES cell quick actions
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("Benzene,c1ccccc1\nEthanol,CCO")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        scaf_row0 = self.page.locator("#scaffold-result-tbody tr").nth(0)
        expect(scaf_row0.locator('.smiles-action-btn[data-card-action="studio"]')).to_have_attribute("data-return-target", "scaffold")
        expect(scaf_row0.locator('.smiles-action-btn[data-card-action="wavelens"]')).to_have_attribute("data-return-target", "scaffold")

        # 4. EGMOF linker cards & table SMILES cell quick actions
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-linker-grid .mol-card")).to_have_count(2)
        first_linker_card = self.page.locator("#egmof-linker-grid .mol-card").first
        expect(first_linker_card.locator('[data-card-action="studio"]')).to_have_text("Studio")
        expect(first_linker_card.locator('[data-card-action="wavelens"]')).to_have_text("WaveLens")
        expect(self.page.locator("#egmof-linker-tbody tr").first.locator('.smiles-action-btn[data-card-action="wavelens"]')).to_be_visible()
        first_linker_card.locator('[data-card-action="wavelens"]').click()
        expect(self.page.locator("#panel-wavelens")).to_be_visible()

        # 5. Search hit cards: Studio & WaveLens actions + narrow-viewport no horizontal overflow
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(3)
        first_hit = self.page.locator("#search-hit-grid .hit-card").first
        expect(first_hit.locator('[data-card-action="studio"]')).to_have_text("Studio")
        expect(first_hit.locator('[data-card-action="wavelens"]')).to_have_text("WaveLens")
        overflow = first_hit.locator(".hit-card-actions").evaluate("el => el.scrollWidth > el.clientWidth + 1")
        self.assertFalse(overflow, "hit-card-actions should wrap without horizontal overflow")

        # 6. Cluster: MaxMin pick card, representative row, scatter point detail, and member drawer
        self.page.route(
            "http://workbench.test/api/cluster/members*",
            lambda r: r.fulfill(
                json={
                    "library": "demo_lib",
                    "cluster_id": 0,
                    "offset": 0,
                    "limit": 24,
                    "total": 1,
                    "items": [
                        {"index": 0, "name": "Rep0", "smiles": "c1ccccc1", "is_representative": True, "is_picked": False}
                    ],
                }
            ),
        )
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator('#cluster-pick-grid .hit-card [data-card-action="studio"]').first).to_be_visible()
        expect(self.page.locator('#cluster-pick-grid .hit-card [data-card-action="wavelens"]').first).to_be_visible()
        expect(self.page.locator('#cluster-list .cluster-row [data-card-action="studio"]').first).to_be_visible()
        expect(self.page.locator('#cluster-list .cluster-row [data-card-action="wavelens"]').first).to_be_visible()

        # Scatter point detail card has Studio & WaveLens
        self.page.locator("#cluster-svg-wrap .scatter-mark").first.click()
        expect(self.page.locator("#cluster-point-detail")).to_be_visible()
        expect(self.page.locator('#cluster-point-detail [data-card-action="studio"]')).to_be_visible()
        expect(self.page.locator('#cluster-point-detail [data-card-action="wavelens"]')).to_be_visible()

        # Cluster member drawer: clicking WaveLens closes drawer before opening WaveLens
        self.page.locator('#cluster-list .cluster-inspect-btn[data-inspect-cluster="0"]').click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_visible()
        drawer_wl_btn = self.page.locator('#cluster-member-drawer-body [data-card-action="wavelens"]').first
        expect(drawer_wl_btn).to_be_visible()
        drawer_wl_btn.click()
        expect(self.page.locator("#cluster-member-drawer")).to_be_hidden()
        expect(self.page.locator("#panel-wavelens")).to_be_visible()

        # 7. Chinese (zh) localization check
        self.page.evaluate("() => window.ZAO_I18N.setLang('zh')")
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator('#search-hit-grid .hit-card [data-card-action="studio"]').first).to_have_text("工作室")
        expect(self.page.locator('#search-hit-grid .hit-card [data-card-action="wavelens"]').first).to_have_text("WaveLens")
        self.assertEqual(
            self.page.locator('#search-hit-grid .hit-card [data-card-action="studio"]').first.get_attribute("title"),
            "在分子工作室打开该分子",
        )


if __name__ == "__main__":
    unittest.main()
