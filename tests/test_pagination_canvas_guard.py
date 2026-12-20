"""Regression tests for client-side pagination, canvas chart fallback, and textarea length guard."""

from __future__ import annotations

import json
import re
import shutil
import unittest
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
APP_JS = STATIC / "app.js"
INDEX_HTML = STATIC / "index.html"


class PaginationCanvasGuardStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")
        cls.index_html = INDEX_HTML.read_text(encoding="utf-8")

    def test_pagination_bars_exist_in_index_html(self):
        for bar_id in (
            "encode-pagination",
            "pred-pagination",
            "scaffold-pagination",
            "egmof-mof-pagination",
            "egmof-linker-grid-pagination",
            "egmof-linker-table-pagination",
            "search-pagination",
            "cluster-pick-pagination",
        ):
            self.assertIn(f'id="{bar_id}"', self.index_html)

    def test_shared_helpers_and_length_guard_exist(self):
        for snippet in (
            "function createPaginationController(",
            "function renderSearchResultsView(",
            "const clusterPickPager = createPaginationController(",
            "function bindAccessibleCanvasChart(",
            "egmofMofSelected: new Set()",
            "if (val.length > remainingBytes)",
        ):
            self.assertIn(snippet, self.app_js)

    def test_search_and_cluster_bridge_bars_use_o1_counters(self):
        search_bar_fn = re.search(r"function updateSearchBridgeBar\([^)]*\)\s*\{.*?\n  \}", self.app_js, flags=re.S)
        self.assertIsNotNone(search_bar_fn)
        self.assertNotIn("getAllSearchHits(", search_bar_fn.group(0))
        self.assertNotIn("dedupeSearchHits(", search_bar_fn.group(0))
        self.assertIn("state.searchSelected.size", search_bar_fn.group(0))
        self.assertIn("state.searchValidCount", search_bar_fn.group(0))

        cluster_bar_fn = re.search(r"function updateClusterBridgeBar\([^)]*\)\s*\{.*?\n  \}", self.app_js, flags=re.S)
        self.assertIsNotNone(cluster_bar_fn)
        self.assertNotIn("getClusterBridgeMolecules(", cluster_bar_fn.group(0))
        self.assertIn("state.clusterPickedSelected.size", cluster_bar_fn.group(0))
        self.assertIn("state.clusterRepsSelected.size", cluster_bar_fn.group(0))
        self.assertIn("state.clusterPickedValidCount", cluster_bar_fn.group(0))
        self.assertIn("state.clusterRepsValidCount", cluster_bar_fn.group(0))


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class PaginationCanvasGuardBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except Error as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(8000)
        self.errors = []
        self.jobs = {}
        self.build_cif_requests = []
        self.scaffold_response = None
        self.extract_linkers_response = None
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.9.0")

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
                "workbench_version": "0.9.0",
                "windows": {"zao": "0.1.0"},
                "ram": {"avail_gb": 8, "total_gb": 16},
                "models": [{"name": "demo_model.joblib", "task_type": "regression", "size_kb": 12, "mtime": ""}],
            })
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/presets":
            return route.fulfill(json={
                "train_demo_esol": [{"name": f"M{i}", "smiles": "CCO", "logS": i * 0.1} for i in range(10)]
            })
        if path == "/api/egmof/status":
            return route.fulfill(json={"cif_builder_ready": True})
        if path == "/api/queue":
            return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
        if path == "/api/history":
            return route.fulfill(json={"stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0}, "records": []})
        if path == "/api/libraries":
            return route.fulfill(json={"libraries": [
                {"stem": "dense_lib", "usable": True, "n_molecules": 450, "dim": 2048, "size_kb": 120, "mtime": ""}
            ]})
        if path.startswith("/api/libraries/") and path.endswith("/molecules"):
            return route.fulfill(json={"library": "dense_lib", "total": 1, "offset": 0, "limit": 200, "items": [{"index": 0, "name": "Mol_0", "smiles": "CCO"}]})
        if path.startswith("/api/jobs/"):
            job_id = path.removeprefix("/api/jobs/")
            job = self.jobs.get(job_id)
            if job:
                return route.fulfill(json=job)
            return route.fulfill(status=404, json={"detail": "not found"})
        if path == "/api/encode":
            return route.fulfill(json={"job_id": "job-encode"})
        if path == "/api/train":
            return route.fulfill(json={"job_id": "job-train"})
        if path == "/api/predict":
            return route.fulfill(json={"job_id": "job-predict"})
        if path == "/api/search":
            return route.fulfill(json={"job_id": "job-search"})
        if path == "/api/cluster":
            return route.fulfill(json={"job_id": "job-cluster"})
        if path == "/api/scaffold":
            return route.fulfill(json=self.scaffold_response or {"total_molecules": 0, "unique_scaffolds": 0, "max_cluster_count": 0, "max_cluster_pct": 0, "output_csv_name": "scaf.csv", "top_scaffolds": [], "rows": []})
        if path == "/api/egmof/extract-linkers":
            return route.fulfill(json=self.extract_linkers_response or {"mofs": [], "linkers": [], "summary": {}})
        if path == "/api/egmof/build-cif":
            self.build_cif_requests.append(route.request.post_data_json)
            return route.fulfill(json={"job_id": "job-cif"})
        if path == "/api/inspect":
            return route.fulfill(json={"total": 1, "eligible": 1, "items": [{"index": 0, "smiles": "CCO", "eligible": True}]})
        if path == "/api/preflight":
            return route.fulfill(json={"ok": True, "warnings": [], "n_rows": 10})
        return route.fulfill(status=404, json={"detail": f"Unhandled route: {path}"})

    def test_pagination_and_lang_switch_preserve_page_across_views(self):
        # 1. Predict pagination (135 rows -> 100 on page 1, 35 on page 2)
        pred_rows = [
            {"index": i, "name": f"Pred_{i}", "smiles": "CCO", "prediction": round(i * 0.1, 2)}
            for i in range(135)
        ]
        self.jobs["job-predict"] = {
            "job_id": "job-predict",
            "kind": "predict",
            "status": "done",
            "logs": ["done"],
            "result": {"output_csv_name": "pred.csv", "rows": pred_rows},
        }
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-results")).to_be_visible()
        expect(self.page.locator("#pred-pagination")).to_be_visible()
        expect(self.page.locator("#pred-page-info")).to_have_text("Page 1 / 2 · 135 rows")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(100)

        self.page.locator("#btn-pred-next").click()
        expect(self.page.locator("#pred-page-info")).to_have_text("Page 2 / 2 · 135 rows")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(35)

        # Toggle language to zh -> keeps page 2!
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#pred-page-info")).to_have_text("第 2 / 2 页 · 共 135 条")
        expect(self.page.locator("#pred-result-tbody tr")).to_have_count(35)
        self.page.locator("#btn-lang-toggle").click()

        # 2. Scaffold pagination (125 rows -> 100 on page 1, 25 on page 2)
        self.scaffold_response = {
            "total_molecules": 125,
            "unique_scaffolds": 3,
            "max_cluster_count": 50,
            "max_cluster_pct": 40.0,
            "output_csv_name": "scaf.csv",
            "top_scaffolds": [],
            "rows": [
                {"index": i, "name": f"Scaf_{i}", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": f"fold_{i % 4}"}
                for i in range(125)
            ],
        }
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("c1ccccc1\nCCO")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaffold-pagination")).to_be_visible()
        expect(self.page.locator("#scaffold-result-tbody tr")).to_have_count(100)
        self.page.locator("#btn-scaffold-next").click()
        expect(self.page.locator("#scaffold-page-info")).to_have_text("Page 2 / 2 · 125 rows")
        expect(self.page.locator("#scaffold-result-tbody tr")).to_have_count(25)

        # 3. EGMOF MOFs (115), Linker Cards (24/page), Linker Table (100/page)
        mofs = [
            {
                "index": i,
                "filename": f"mof_{i:03d}.cif",
                "topology": "pcu",
                "metal_sbus": ["N1"],
                "direct_edges": [],
                "organic_labels": ["E1"],
                "wmse": 0.12,
                "pred_value": 10.5,
            }
            for i in range(115)
        ]
        linkers = [
            {
                "index": i,
                "linker_id": f"L_{i:03d}",
                "is_novel": i % 2 == 0,
                "cn": 2,
                "caps_applied": "-COOH",
                "cap_confidence": "high",
                "capped_smiles": "O=C(O)c1ccccc1",
                "mof_count": 1,
                "best_wmse": 0.12,
                "source_mofs": [{"filename": f"mof_{i:03d}.cif", "wmse": 0.12, "pred_value": 10.5}],
                "inspection": {"eligible": True, "mw": 122.1, "svg": "<svg viewBox='0 0 10 10'></svg>"},
            }
            for i in range(110)
        ]
        self.extract_linkers_response = {
            "mofs": mofs,
            "linkers": linkers,
            "summary": {"total_mofs": 115, "unique_linkers": 110, "known_linkers": 55, "novel_linkers": 55, "zao_eligible_count": 110},
            "output_linkers_csv_name": "linkers.csv",
        }
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()
        expect(self.page.locator("#egmof-mof-tbody tr")).to_have_count(100)
        expect(self.page.locator("#egmof-linker-grid .mol-card")).to_have_count(24)
        expect(self.page.locator("#egmof-linker-tbody tr")).to_have_count(100)

        self.page.locator("#btn-egmof-linker-grid-next").click()
        expect(self.page.locator("#egmof-linker-grid-page-info")).to_have_text("Page 2 / 5 · 110 rows")
        self.page.locator("#btn-egmof-linker-table-next").click()
        expect(self.page.locator("#egmof-linker-tbody tr")).to_have_count(10)

        # Toggle language -> keeps page 2 on linker cards and table
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#egmof-linker-grid-page-info")).to_have_text("第 2 / 5 页 · 共 110 条")
        expect(self.page.locator("#egmof-linker-table-page-info")).to_have_text("第 2 / 2 页 · 共 110 条")

    def test_egmof_mof_selection_persists_across_pages_and_builds_cif(self):
        mofs = [
            {
                "index": i,
                "filename": f"mof_{i:03d}.cif",
                "topology": "pcu",
                "metal_sbus": ["N1"],
                "direct_edges": [],
                "organic_labels": ["E1"],
                "wmse": 0.1,
                "pred_value": 12.0,
            }
            for i in range(115)
        ]
        self.extract_linkers_response = {
            "mofs": mofs,
            "linkers": [],
            "summary": {"total_mofs": 115, "unique_linkers": 0},
        }
        self.jobs["job-cif"] = {
            "job_id": "job-cif",
            "kind": "egmof_cif",
            "status": "done",
            "logs": ["built"],
            "result": {"zip_filename": "cifs.zip", "success_count": 113, "requested_count": 113},
        }
        self.page.locator("#tab-btn-egmof").click()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-mof-tbody tr")).to_have_count(100)

        # Uncheck mof_001.cif on page 1
        self.page.locator('.egmof-mof-check[data-filename="mof_001.cif"]').uncheck()
        # Go to page 2 and uncheck mof_101.cif
        self.page.locator("#btn-egmof-mof-next").click()
        expect(self.page.locator("#egmof-mof-tbody tr")).to_have_count(15)
        self.page.locator('.egmof-mof-check[data-filename="mof_101.cif"]').uncheck()

        # Navigate back to page 1 and verify mof_001.cif is still unchecked
        self.page.locator("#btn-egmof-mof-prev").click()
        expect(self.page.locator('.egmof-mof-check[data-filename="mof_001.cif"]')).not_to_be_checked()
        expect(self.page.locator('.egmof-mof-check[data-filename="mof_000.cif"]')).to_be_checked()

        # Submit build-cif and verify all 113 selected filenames across both pages are sent
        self.page.locator("#btn-egmof-build-cif").click()
        expect(self.page.locator("#dl-egmof-cif-zip")).to_be_visible()
        self.assertEqual(len(self.build_cif_requests), 1)
        sent = self.build_cif_requests[0]["mof_names"]
        self.assertEqual(len(sent), 113)
        self.assertNotIn("mof_001.cif", sent)
        self.assertNotIn("mof_101.cif", sent)
        self.assertIn("mof_000.cif", sent)
        self.assertIn("mof_114.cif", sent)

        # Select All applies to all pages
        self.page.locator("#egmof-select-all-mofs").click()
        expect(self.page.locator('.egmof-mof-check[data-filename="mof_001.cif"]')).to_be_checked()
        self.page.locator("#btn-egmof-mof-next").click()
        expect(self.page.locator('.egmof-mof-check[data-filename="mof_101.cif"]')).to_be_checked()

    def test_canvas_fallback_for_dense_charts_keyboard_hover_theme_and_legend(self):
        # 1. Encode: 450 PCA points + 25x25 cosine heatmap
        n_hm = 25
        hm_names = [f"HM_{i}" for i in range(n_hm)]
        hm_mat = [[1.0 if i == j else round(0.5 + 0.01 * ((i + j) % 25), 4) for j in range(n_hm)] for i in range(n_hm)]
        pca_pts = [
            {"name": f"Mol_{i}", "smiles": "CCO", "x": (i % 30) * 0.2, "y": (i // 30) * 0.2, "norm": 12.34}
            for i in range(450)
        ]
        self.jobs["job-encode"] = {
            "job_id": "job-encode",
            "kind": "encode",
            "status": "done",
            "logs": ["done"],
            "result": {
                "valid_count": 450,
                "total_count": 450,
                "dim": 2048,
                "elapsed_sec": 1.2,
                "peak_vram_mib": 120,
                "engine": "windows",
                "conformer_backend": "rdkit",
                "output_npy_name": "dense.npy",
                "output_csv_name": "dense.csv",
                "cosine": {"names": hm_names, "matrix": hm_mat},
                "pca": {"points": pca_pts, "explained_ratio": [0.6, 0.25]},
                "rows": [{"index": i, "name": f"Mol_{i}", "smiles": "CCO", "ok": True, "norm": 12.34, "preview": [0.1, 0.2]} for i in range(450)],
            },
        }
        self.page.locator("#encode-smiles-input").fill("CCO")
        self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-results")).to_be_visible()
        expect(self.page.locator("#cosine-svg-wrap canvas.chart-canvas")).to_have_count(1)
        expect(self.page.locator("#cosine-svg-wrap svg")).to_have_count(0)
        expect(self.page.locator("#pca-svg-wrap canvas.chart-canvas")).to_have_count(1)
        expect(self.page.locator("#pca-svg-wrap svg")).to_have_count(0)

        # Keyboard navigation on PCA canvas
        pca_canvas = self.page.locator("#pca-svg-wrap canvas.chart-canvas")
        pca_canvas.focus()
        expect(self.page.locator("#pca-hover-info")).to_contain_text("Mol_0")
        self.page.keyboard.press("ArrowRight")
        expect(self.page.locator("#pca-hover-info")).to_contain_text("Mol_1")
        expect(self.page.locator("#pca-svg-wrap .canvas-focus-ring")).to_be_visible()

        # Keyboard navigation on Cosine heatmap canvas (25 cols -> ArrowDown goes to row 1 col 0)
        hm_canvas = self.page.locator("#cosine-svg-wrap canvas.chart-canvas")
        hm_canvas.focus()
        expect(self.page.locator("#cos-hover-info")).to_contain_text("HM_0 vs HM_0")
        self.page.keyboard.press("ArrowDown")
        expect(self.page.locator("#cos-hover-info")).to_contain_text("HM_1 vs HM_0")

        # Toggle theme -> redraws cleanly without errors
        self.page.locator("#btn-theme-toggle").click()
        expect(self.page.locator("#pca-svg-wrap canvas.chart-canvas")).to_have_count(1)

        # 2. Train parity plot: 450 parity points -> canvas fallback + keyboard nav
        parity_pts = [{"actual": round(i * 0.05, 2), "predicted": round(i * 0.05 + 0.1, 2)} for i in range(450)]
        self.jobs["job-train"] = {
            "job_id": "job-train",
            "kind": "train",
            "status": "done",
            "logs": ["done"],
            "result": {
                "model_name": "dense_model.joblib",
                "elapsed_sec": 2.5,
                "cv_scores": {"kernel": 0.91, "trees": 0.89},
                "metrics": {"r2": 0.95},
                "blocks": {"kernel": ["zao"]},
                "parity": parity_pts,
            },
        }
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#btn-load-esol-demo").click()
        self.page.locator("#btn-run-train").click()
        expect(self.page.locator("#train-results")).to_be_visible()
        expect(self.page.locator("#parity-svg-wrap canvas.chart-canvas")).to_have_count(1)
        expect(self.page.locator("#parity-svg-wrap svg")).to_have_count(0)
        parity_canvas = self.page.locator("#parity-svg-wrap canvas.chart-canvas")
        parity_canvas.focus()
        self.page.keyboard.press("ArrowRight")
        expect(self.page.locator("#parity-hover-info")).to_contain_text("0.05")

        # 3. Cluster: 450 scatter points across 3 clusters
        cluster_pts = [
            {
                "name": f"Cl_{i}",
                "x": (i % 30) * 0.2,
                "y": (i // 30) * 0.2,
                "c": i % 3,
                "smiles": "c1ccccc1" if i % 2 == 0 else "CCO",
                "index": i,
                "rep": i < 3,
                "pick": i in (0, 5, 10),
            }
            for i in range(450)
        ]
        self.jobs["job-cluster"] = {
            "job_id": "job-cluster",
            "kind": "cluster",
            "status": "done",
            "logs": ["done"],
            "result": {
                "library": "dense_lib",
                "n_molecules": 450,
                "library_size": 450,
                "silhouette": 0.42,
                "pick_spread": {"min_distance": 0.35},
                "pca": {"points": cluster_pts, "explained_ratio": [0.55, 0.3]},
                "clusters": [
                    {"id": cid, "size": 150, "mean_cos": 0.85, "representative": {"index": cid, "name": f"Rep_{cid}", "smiles": "CCO"}}
                    for cid in range(3)
                ],
                "picked": [],
                "output_csv_name": "cluster.csv",
            },
        }
        self.page.locator("#tab-btn-cluster").click()
        expect(self.page.locator("#cluster-library")).to_have_value("dense_lib")
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#cluster-svg-wrap canvas.chart-canvas")).to_have_count(1)
        expect(self.page.locator("#cluster-svg-wrap svg")).to_have_count(0)

        # Keyboard focus + arrow on cluster canvas shows tooltip & updates readout
        cl_canvas = self.page.locator("#cluster-svg-wrap canvas.chart-canvas")
        cl_canvas.focus()
        expect(self.page.locator("#cluster-hover-info")).to_contain_text("Cl_0")
        self.page.keyboard.press("ArrowRight")
        expect(self.page.locator("#cluster-hover-info")).to_contain_text("Cl_1")

        # Pressing Enter on focused Canvas point opens #cluster-point-detail with SMILES & quick actions
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#cluster-point-detail")).to_be_visible()
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("Cl_1")
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("CCO")
        expect(self.page.locator("#cluster-scatter-key")).to_be_visible()

        # Click legend button -> filters/highlights cluster without DOM mark loop
        legend_btn = self.page.locator('#cluster-legend button[data-c="0"]')
        legend_btn.click()
        expect(legend_btn).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator('.cluster-row[data-c="0"]')).to_have_class(re.compile(r"\bhl\b"))

        # Pointer hover + click over cluster canvas triggers hit-test and updates detail bar
        box = cl_canvas.bounding_box()
        self.assertIsNotNone(box)
        self.page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        self.page.wait_for_timeout(120)
        expect(self.page.locator("#cluster-hover-info")).to_contain_text("Cl_")
        self.page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        expect(self.page.locator("#cluster-point-detail")).to_be_visible()
        expect(self.page.locator("#cluster-point-detail")).to_contain_text("Cl_")

    def test_large_textarea_skips_textencoder_and_sets_omitted_flag(self):
        self.page.evaluate(
            """() => {
              window.__largeEncodeCalls = 0;
              const orig = TextEncoder.prototype.encode;
              TextEncoder.prototype.encode = function(str) {
                if (typeof str === "string" && str.length > 200 * 1024) {
                  window.__largeEncodeCalls += 1;
                }
                return orig.call(this, str);
              };
              const el = document.getElementById("encode-smiles-input");
              el.value = "C".repeat(1024 * 1024);
              el.dispatchEvent(new Event("input", { bubbles: true }));
            }"""
        )
        self.page.wait_for_timeout(400)
        large_calls = self.page.evaluate("() => window.__largeEncodeCalls")
        self.assertEqual(large_calls, 0)
        saved = self.page.evaluate("() => JSON.parse(localStorage.getItem('zao-workbench-state') || '{}')")
        self.assertFalse(saved.get("draftInputsOmitted"))
        self.assertNotIn("encode-smiles-input", saved.get("textareas", {}))
        self.assertIn("encode-smiles-input", saved.get("spilledTextareas", []))

        # Exceeding the 10 MB IndexedDB snapshot cap marks draftInputsOmitted without calling TextEncoder
        self.page.evaluate(
            """() => {
              const el = document.getElementById("encode-smiles-input");
              el.value = "C".repeat(10 * 1024 * 1024 + 16);
              el.dispatchEvent(new Event("input", { bubbles: true }));
            }"""
        )
        self.page.wait_for_timeout(400)
        self.assertEqual(self.page.evaluate("() => window.__largeEncodeCalls"), 0)
        saved_over = self.page.evaluate("() => JSON.parse(localStorage.getItem('zao-workbench-state') || '{}')")
        self.assertTrue(saved_over.get("draftInputsOmitted"))
        self.assertNotIn("encode-smiles-input", saved_over.get("textareas", {}))
        self.assertNotIn("encode-smiles-input", saved_over.get("spilledTextareas", []))

    def test_search_single_and_batch_pagination_cross_page_selection_and_lang_switch(self):
        # 1. Single-query search with 60 hits (3 pages: 24, 24, 12)
        single_hits = [
            {
                "rank": i + 1,
                "index": i,
                "name": f"Hit_{i:03d}",
                "smiles": "CCO" if i % 2 == 0 else "CCC",
                "score": round(0.99 - i * 0.005, 4),
                "svg": "<svg width='120' height='90' viewBox='0 0 120 90'></svg>",
            }
            for i in range(60)
        ]
        self.jobs["job-search"] = {
            "job_id": "job-search",
            "kind": "search",
            "status": "done",
            "logs": ["done"],
            "result": {
                "batch": False,
                "library": "dense_lib",
                "library_size": 450,
                "query_is_new": True,
                "query_label": "Ethanol",
                "query_svg": "<svg width='120' height='90' viewBox='0 0 120 90'></svg>",
                "returned": 60,
                "top_score": 0.99,
                "hits": single_hits,
                "output_csv_name": "search_single.csv",
            },
        }
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("CCO")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator("#search-pagination")).to_be_visible()
        expect(self.page.locator("#search-page-info")).to_have_text("Page 1 / 3 (60 items)")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        expect(self.page.locator("#search-bridge-meta")).to_have_text("60 of 60 hit(s) selected")

        # Uncheck hit 0 on page 1, then navigate to page 2 and uncheck hit 24
        self.page.locator('#search-hit-grid .search-hit-check[data-sel-idx="0"]').uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("59 of 60 hit(s) selected")
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator("#search-page-info")).to_have_text("Page 2 / 3 (60 items)")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        self.page.locator('#search-hit-grid .search-hit-check[data-sel-idx="24"]').uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("58 of 60 hit(s) selected")

        # Go to page 3 (12 cards) and switch language -> stays on page 3 with selection preserved
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator("#search-page-info")).to_have_text("Page 3 / 3 (60 items)")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(12)
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#search-page-info")).to_have_text("第 3 / 3 页（共 60 项）")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(12)
        self.page.locator("#btn-lang-toggle").click()

        # Navigate back to page 1 and confirm hit 0 is still unchecked
        self.page.locator("#btn-search-page-prev").click()
        self.page.locator("#btn-search-page-prev").click()
        expect(self.page.locator('#search-hit-grid .search-hit-check[data-sel-idx="0"]')).not_to_be_checked()

        # Clear and Select All operate across all pages
        self.page.locator("#btn-search-clear").click()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("0 of 60 hit(s) selected")
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator('#search-hit-grid .search-hit-check[data-sel-idx="24"]')).not_to_be_checked()
        self.page.locator("#btn-search-select-all").click()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("60 of 60 hit(s) selected")
        self.page.locator("#btn-search-page-prev").click()
        expect(self.page.locator('#search-hit-grid .search-hit-check[data-sel-idx="0"]')).to_be_checked()

        # 2. Batch search with 4 queries: Q0 (30 hits), Q1 (failed), Q2 (empty), Q3 (20 hits, 2 overlapping indices with Q0)
        q0_hits = [
            {"rank": i + 1, "index": i, "name": f"Q0_H{i}", "smiles": "CCO", "score": round(0.95 - i * 0.01, 4)}
            for i in range(30)
        ]
        q3_hits = [
            {
                "rank": i + 1,
                "index": i if i < 2 else 100 + i,
                "name": f"Q3_H{i}",
                "smiles": "CCC",
                "score": round(0.98 - i * 0.01, 4),
            }
            for i in range(20)
        ]
        self.jobs["job-search"] = {
            "job_id": "job-search",
            "kind": "search",
            "status": "done",
            "logs": ["done"],
            "result": {
                "batch": True,
                "library": "dense_lib",
                "library_size": 450,
                "query_count": 4,
                "returned": 50,
                "top_score": 0.98,
                "output_csv_name": "search_batch.csv",
                "queries": [
                    {"query_index": 0, "query_name": "QueryA", "query_smiles": "CCO", "ok": True, "top_score": 0.95, "hits": q0_hits},
                    {"query_index": 1, "query_name": "QueryBad", "query_smiles": "BAD_SMI", "ok": False, "error": "Invalid SMILES", "hits": []},
                    {"query_index": 2, "query_name": "QueryEmpty", "query_smiles": "CCCC", "ok": True, "top_score": None, "hits": []},
                    {"query_index": 3, "query_name": "QueryB", "query_smiles": "CCC", "ok": True, "top_score": 0.98, "hits": q3_hits},
                ],
            },
        }
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-pagination")).to_be_visible()
        # The batch triage pager counts the failed and empty queries as one item each:
        # 50 hits + 2 query notices = 52 items over 3 pages.
        expect(self.page.locator("#search-page-info")).to_have_text("Page 1 / 3 (52 items)")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        # O(1) unique count reflects 2 duplicate indices (50 total -> 48 unique)
        expect(self.page.locator("#search-bridge-meta")).to_have_text("50 of 50 hit(s) selected (48 unique)")

        # Page 2 has the 6 remaining Q0 hits, the failed and empty query notices, and 16 Q3 hits
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator("#search-page-info")).to_have_text("Page 2 / 3 (52 items)")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(22)
        expect(self.page.locator("#search-hit-grid .search-batch-group")).to_have_count(4)
        expect(self.page.locator('#search-hit-grid .search-batch-group[data-query-idx="1"]')).to_contain_text("Invalid SMILES")
        expect(self.page.locator('#search-hit-grid .search-batch-group[data-query-idx="2"]')).to_be_visible()

        # Uncheck one overlapping hit (selIdx=30, index=0) on page 2 -> unique count stays 48
        self.page.locator('#search-hit-grid .search-hit-check[data-sel-idx="30"]').uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("49 of 50 hit(s) selected (48 unique)")

        # Handoff to Predict sends all 48 unique selected hits across all 3 pages
        self.page.locator("#btn-search-to-predict").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        pred_lines = [line for line in self.page.locator("#pred-smiles-input").input_value().splitlines() if line.strip()]
        self.assertEqual(len(pred_lines), 48)

    def test_cluster_pick_pagination_cross_page_selection_and_lang_switch(self):
        picked_60 = [
            {
                "rank": i + 1,
                "index": i,
                "cluster": i % 3,
                "name": f"Pick_{i:03d}",
                "smiles": "CCO" if i % 2 == 0 else "c1ccccc1",
                "svg": "<svg width='120' height='90' viewBox='0 0 120 90'></svg>",
            }
            for i in range(60)
        ]
        cluster_pts = [
            {"name": f"Cl_{i}", "x": i * 0.1, "y": i * 0.1, "c": i % 3, "smiles": "CCO", "index": i, "rep": i < 3, "pick": True}
            for i in range(12)
        ]
        self.jobs["job-cluster"] = {
            "job_id": "job-cluster",
            "kind": "cluster",
            "status": "done",
            "logs": ["done"],
            "result": {
                "library": "dense_lib",
                "n_molecules": 450,
                "library_size": 450,
                "silhouette": 0.42,
                "n_picked": 60,
                "pick_spread": {"min_distance": 0.35, "mean_distance": 0.62},
                "pca": {"points": cluster_pts, "explained_ratio": [0.55, 0.3]},
                "clusters": [
                    {"id": cid, "size": 150, "share": 1 / 3, "mean_similarity": 0.85, "representative": {"index": cid, "name": f"Rep_{cid}", "smiles": "CCO"}}
                    for cid in range(3)
                ],
                "picked": picked_60,
                "output_csv_name": "cluster.csv",
            },
        }
        self.page.locator("#tab-btn-cluster").click()
        expect(self.page.locator("#cluster-library")).to_have_value("dense_lib")
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#cluster-pick-pagination")).to_be_visible()
        expect(self.page.locator("#cluster-pick-page-info")).to_have_text("Page 1 / 3 (60 items)")
        expect(self.page.locator("#cluster-pick-grid .hit-card")).to_have_count(24)
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("60 of 60 MaxMin pick(s) selected")

        # Uncheck pick 0 on page 1, navigate to page 2 and uncheck pick 24
        self.page.locator('#cluster-pick-grid .cluster-pick-check[data-sel-idx="0"]').uncheck()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("59 of 60 MaxMin pick(s) selected")
        self.page.locator("#btn-cluster-pick-next").click()
        expect(self.page.locator("#cluster-pick-page-info")).to_have_text("Page 2 / 3 (60 items)")
        expect(self.page.locator("#cluster-pick-grid .hit-card")).to_have_count(24)
        self.page.locator('#cluster-pick-grid .cluster-pick-check[data-sel-idx="24"]').uncheck()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("58 of 60 MaxMin pick(s) selected")

        # Language switch on page 2 preserves page 2 and selection count
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#cluster-pick-page-info")).to_have_text("第 2 / 3 页 · 共 60 条")
        expect(self.page.locator("#cluster-pick-grid .hit-card")).to_have_count(24)
        self.page.locator("#btn-lang-toggle").click()

        # Page 3 has 12 cards; handoff to Predict includes all 58 selected picks across all pages
        self.page.locator("#btn-cluster-pick-next").click()
        expect(self.page.locator("#cluster-pick-grid .hit-card")).to_have_count(12)
        self.page.locator("#btn-cluster-to-predict").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        pred_lines = [line for line in self.page.locator("#pred-smiles-input").input_value().splitlines() if line.strip()]
        self.assertEqual(len(pred_lines), 58)

        # Return to Cluster: Clear and Select All apply across all pages
        self.page.locator("#tab-btn-cluster").click()
        self.page.locator("#btn-cluster-clear").click()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("0 of 60 MaxMin pick(s) selected")
        self.page.locator("#btn-cluster-select-all").click()
        expect(self.page.locator("#cluster-bridge-meta")).to_have_text("60 of 60 MaxMin pick(s) selected")

        # Small result (<= 24 picks) automatically hides #cluster-pick-pagination and resets to page 1
        self.jobs["job-cluster"]["result"]["picked"] = picked_60[:10]
        self.jobs["job-cluster"]["result"]["n_picked"] = 10
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-pick-pagination")).to_be_hidden()
        expect(self.page.locator("#cluster-pick-grid .hit-card")).to_have_count(10)


if __name__ == "__main__":
    unittest.main()
