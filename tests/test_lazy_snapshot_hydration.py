"""Regression and browser E2E tests for lazy per-panel IndexedDB snapshot hydration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
APP_JS = STATIC / "app.js"


def _sample_snapshots() -> dict:
    mini_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 60"><circle cx="40" cy="30" r="16"/></svg>'
    return {
        "encodeResult": {
            "valid_count": 2,
            "total_count": 2,
            "dim": 768,
            "elapsed_sec": 0.4,
            "peak_vram_mib": 128,
            "engine": "local",
            "conformer_backend": "rdkit",
            "output_npy_name": "enc_snap.npy",
            "output_csv_name": "enc_snap.csv",
            "rows": [
                {"index": 0, "name": "enc_a", "smiles": "c1ccccc1", "ok": True, "norm": 10.1, "preview": [0.1, 0.2]},
                {"index": 1, "name": "enc_b", "smiles": "CCO", "ok": True, "norm": 9.8, "preview": [0.3, 0.4]},
            ],
            "cosine": {"names": ["enc_a", "enc_b"], "matrix": [[1.0, 0.5], [0.5, 1.0]]},
            "pca": {
                "explained_variance_ratio": [0.6, 0.4],
                "points": [
                    {"index": 0, "name": "enc_a", "x": -0.5, "y": 0.2},
                    {"index": 1, "name": "enc_b", "x": 0.5, "y": -0.2},
                ],
            },
        },
        "trainDataset": {
            "trainCsvData": {
                "columns": ["name", "smiles", "bandgap"],
                "smiles_col": "smiles",
                "target_candidates": ["bandgap"],
                "row_count": 3,
            },
            "trainDataset": {
                "smiles": ["c1ccccc1", "CCO", "CC(=O)O"],
                "y": [1.2, 2.3, 3.1],
                "names": ["m1", "m2", "m3"],
                "smiles_col": "smiles",
                "target_col": "bandgap",
            },
            "trainCsvFileName": "snap_train.csv",
            "lastTrainDatasetInfo": {
                "name": "snap_train.csv",
                "valid": 3,
                "dropped": 0,
                "targetCol": "bandgap",
                "smilesCol": "smiles",
            },
            "trainTargetProfile": {"task_type": "regression", "unique_count": 3},
            "smilesCol": "smiles",
            "targetCol": "bandgap",
        },
        "trainResult": {
            "model_name": "snap_model_old",
            "task_type": "regression",
            "elapsed_sec": 1.1,
            "cv_scores": {"kernel": 0.88, "trees": 0.85},
            "metrics": {"r2": 0.88, "rmse": 0.22},
            "blocks": {"kernel": ["zao_3d"]},
            "parity": [
                {"name": "m1", "smiles": "c1ccccc1", "actual": 1.2, "predicted": 1.25},
                {"name": "m2", "smiles": "CCO", "actual": 2.3, "predicted": 2.28},
            ],
        },
        "predictResult": {
            "model_name": "snap_model_old",
            "task_type": "regression",
            "output_csv_name": "pred_snap.csv",
            "rows": [
                {
                    "index": 0,
                    "name": "p1",
                    "smiles": "c1ccccc1",
                    "prediction": 1.85,
                    "uncertainty": 0.04,
                    "applicability": "in_domain",
                }
            ],
        },
        "predictHoldout": {
            "targetCol": "bandgap",
            "entries": [["c1ccccc1", "1.9"]],
        },
        "scaffoldResult": {
            "total_molecules": 2,
            "unique_scaffolds": 1,
            "max_cluster_count": 2,
            "max_cluster_pct": 100.0,
            "output_csv_name": "scaf_snap.csv",
            "top_scaffolds": [{"label": "c1ccccc1", "count": 2, "svg": mini_svg}],
            "rows": [
                {"index": 0, "name": "s1", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "train", "group_size": 2},
                {"index": 1, "name": "s2", "smiles": "Cc1ccccc1", "scaffold": "c1ccccc1", "split": "test", "group_size": 2},
            ],
        },
        "searchResult": {
            "batch": False,
            "library": "snap_lib",
            "library_size": 10,
            "query_smiles": "c1ccccc1",
            "query_name": "benzene",
            "query_svg": mini_svg,
            "top_score": 0.98,
            "returned": 1,
            "hits": [
                {"rank": 1, "index": 0, "name": "hit_1", "smiles": "c1ccccc1", "score": 0.98, "svg": mini_svg}
            ],
        },
        "clusterResult": {
            "library": "snap_lib",
            "library_size": 4,
            "n_molecules": 4,
            "output_csv_name": "cluster_snap.csv",
            "silhouette": 0.712,
            "n_picked": 1,
            "pick_spread": {"min_distance": 0.31, "mean_distance": 0.42},
            "clusters": [
                {
                    "id": 0,
                    "size": 4,
                    "share": 1.0,
                    "mean_similarity": 0.91,
                    "representative": {"index": 0, "name": "cl_rep_0", "smiles": "c1ccccc1", "svg": mini_svg},
                }
            ],
            "picked": [
                {"index": 0, "name": "pick_0", "smiles": "c1ccccc1", "cluster": 0, "svg": mini_svg}
            ],
            "pca": {
                "explained_variance_ratio": [0.5, 0.3],
                "points": [
                    {"index": 0, "name": "cl_rep_0", "cluster": 0, "x": 0.1, "y": 0.2},
                    {"index": 1, "name": "cl_1", "cluster": 0, "x": 0.2, "y": 0.3},
                ],
            },
        },
        "egmofResult": {
            "egmofMofs": [
                {
                    "index": 0,
                    "filename": "MOF_001.cif",
                    "mof_id": "MOF_001",
                    "topology": "pcu",
                    "wmse": 0.12,
                    "pred_value": 4.8,
                }
            ],
            "lastEgmofMetrics": {"total_gen_sec": 2.1, "passed": 1, "total": 1, "pred_mean": 4.8, "pred_std": 0.0},
            "egmofMofCsvName": "egmof_snap.csv",
            "egmofExtracted": {
                "mofs": [{"index": 0, "filename": "MOF_001.cif", "mof_id": "MOF_001", "topology": "pcu", "wmse": 0.12, "pred_value": 4.8}],
                "linkers": [
                    {
                        "index": 0,
                        "linker_id": "LNK_001",
                        "is_novel": True,
                        "cn": 2,
                        "caps_applied": "H",
                        "cap_confidence": "high",
                        "capped_smiles": "c1ccccc1",
                        "mof_count": 1,
                        "best_wmse": 0.12,
                        "source_mofs": [{"filename": "MOF_001.cif", "wmse": 0.12, "pred_value": 4.8}],
                        "inspection": {"eligible": True, "mw": 78.1, "svg": mini_svg},
                    }
                ],
                "summary": {"total_mofs": 1, "unique_linkers": 1, "known_linkers": 0, "novel_linkers": 1, "eligible_linkers": 1},
            },
        },
    }


class LazySnapshotStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")

    def test_keyed_reader_and_panel_snapshot_mapping_exist(self):
        self.assertIn("const PANEL_SNAPSHOT_KEYS = {", self.app_js)
        self.assertIn("async function loadSnapshotsByKeys(", self.app_js)
        self.assertIn("function hydratePanelSnapshots(", self.app_js)
        self.assertIn("async function hydrateSnapshots(", self.app_js)
        self.assertIn("dirtyTabs.snapshot.has(panelId)", self.app_js)
        self.assertNotIn("store.openCursor()", self.app_js)
        for key in (
            "encodeResult",
            "trainDataset",
            "trainResult",
            "predictResult",
            "predictHoldout",
            "scaffoldResult",
            "searchResult",
            "clusterResult",
            "egmofResult",
        ):
            self.assertIn(f'"{key}"', self.app_js)


@unittest.skipIf(sync_playwright is None, "playwright is not installed")
class LazySnapshotHydrationBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        cls._browser = cls._pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox"],
        )

    @classmethod
    def tearDownClass(cls):
        cls._browser.close()
        cls._pw.stop()

    def _new_page(self, extra_routes=None):
        context = self._browser.new_context(viewport={"width": 1440, "height": 900})

        def handle(route):
            parsed = urlsplit(route.request.url)
            path = parsed.path
            if extra_routes and path in extra_routes:
                extra_routes[path](route)
                return
            if path in ("/", "/index.html"):
                route.fulfill(
                    status=200,
                    content_type="text/html; charset=utf-8",
                    body=(STATIC / "index.html").read_text(encoding="utf-8"),
                )
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                fp = STATIC / rel
                if fp.exists():
                    ctype = (
                        "application/javascript; charset=utf-8"
                        if rel.endswith(".js")
                        else "text/css; charset=utf-8"
                        if rel.endswith(".css")
                        else "application/octet-stream"
                    )
                    route.fulfill(status=200, content_type=ctype, body=fp.read_bytes())
                    return
            if path == "/api/presets":
                route.fulfill(status=200, content_type="application/json", body=json.dumps({"presets": []}))
                return
            if path == "/api/system":
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "ok": True,
                        "device": "cpu",
                        "gpu_name": "CPU",
                        "vram_free_gb": 0,
                        "vram_total_gb": 0,
                        "models": [],
                        "outputs": [],
                        "libraries": [],
                    }),
                )
                return
            if path == "/api/queue":
                route.fulfill(status=200, content_type="application/json", body=json.dumps({"running": None, "queued": []}))
                return
            if path.startswith("/api/"):
                route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True, "items": [], "libraries": []}))
                return
            route.abort()

        context.route("http://workbench.test/**", handle)
        page = context.new_page()
        self.addCleanup(context.close)
        return page

    def _seed_snapshots(self, page, snapshots: dict):
        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_timeout(150)
        page.evaluate(
            """async (snaps) => {
                const db = await new Promise((res, rej) => {
                    const r = indexedDB.open("zao-workbench-snapshots", 1);
                    r.onupgradeneeded = () => {
                        if (!r.result.objectStoreNames.contains("snapshots")) {
                            r.result.createObjectStore("snapshots");
                        }
                    };
                    r.onsuccess = () => res(r.result);
                    r.onerror = () => rej(r.error);
                });
                await new Promise((res, rej) => {
                    const tx = db.transaction("snapshots", "readwrite");
                    const st = tx.objectStore("snapshots");
                    st.clear();
                    for (const [k, v] of Object.entries(snaps)) {
                        st.put({ updatedAt: Date.now(), data: v }, k);
                    }
                    tx.oncomplete = () => res();
                    tx.onerror = () => rej(tx.error);
                });
                db.close();
            }""",
            snapshots,
        )

    def _install_idb_spy(self, page):
        page.add_init_script(
            """
            window.__idbSpy = { getKeys: [], openCursorCount: 0 };
            const origGet = IDBObjectStore.prototype.get;
            IDBObjectStore.prototype.get = function(key) {
                if (this.name === "snapshots") {
                    window.__idbSpy.getKeys.push(String(key));
                }
                return origGet.apply(this, arguments);
            };
            const origCursor = IDBObjectStore.prototype.openCursor;
            IDBObjectStore.prototype.openCursor = function() {
                if (this.name === "snapshots") {
                    window.__idbSpy.openCursorCount += 1;
                }
                return origCursor.apply(this, arguments);
            };
            """
        )

    def test_boot_hydrates_only_active_panel_and_lazy_loads_hidden_tabs_once(self):
        page = self._new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())
        page.evaluate(
            """() => localStorage.setItem("zao-workbench-state", JSON.stringify({
                textareas: { "pred-smiles-input": "c1ccccc1" },
            }))"""
        )
        self._install_idb_spy(page)

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => !document.getElementById('encode-results').classList.contains('hidden')")

        boot_state = page.evaluate(
            """() => ({
                getKeys: window.__idbSpy.getKeys.slice(),
                openCursorCount: window.__idbSpy.openCursorCount,
                hiddenResultsStillHidden: [
                    "train-results",
                    "pred-results",
                    "scaffold-results",
                    "search-results",
                    "cluster-results",
                    "egmof-mof-results",
                    "egmof-linker-results",
                ].every((id) => document.getElementById(id).classList.contains("hidden")),
                encodeRows: document.querySelectorAll("#encode-result-tbody tr").length,
            })"""
        )
        self.assertEqual(boot_state["openCursorCount"], 0)
        self.assertIn("encodeResult", boot_state["getKeys"])
        for hidden_key in (
            "trainDataset",
            "trainResult",
            "predictResult",
            "predictHoldout",
            "scaffoldResult",
            "searchResult",
            "clusterResult",
            "egmofResult",
        ):
            self.assertNotIn(hidden_key, boot_state["getKeys"], f"Hidden key {hidden_key} read eagerly on boot")
        self.assertTrue(boot_state["hiddenResultsStillHidden"])
        self.assertEqual(boot_state["encodeRows"], 2)

        # Activate panel-train: restores trainDataset, trainResult, predictResult, predictHoldout
        page.evaluate("() => { window.__idbSpy.getKeys = []; }")
        page.click("#tab-btn-train")
        page.wait_for_function(
            "() => !document.getElementById('train-results').classList.contains('hidden') && !document.getElementById('pred-results').classList.contains('hidden')"
        )
        train_state = page.evaluate(
            """() => ({
                getKeys: window.__idbSpy.getKeys.slice(),
                mapperVisible: !document.getElementById("train-csv-mapper").classList.contains("hidden"),
                smilesCol: document.getElementById("train-smiles-col").value,
                targetCol: document.getElementById("train-target-col").value,
                holdoutVisible: !document.getElementById("pred-holdout-badge").classList.contains("hidden"),
            })"""
        )
        self.assertCountEqual(
            train_state["getKeys"],
            ["trainDataset", "trainResult", "predictResult", "predictHoldout"],
        )
        self.assertTrue(train_state["mapperVisible"])
        self.assertEqual(train_state["smilesCol"], "smiles")
        self.assertEqual(train_state["targetCol"], "bandgap")
        self.assertTrue(train_state["holdoutVisible"])

        # Revisiting panel-train performs zero additional IDB reads
        page.evaluate("() => { window.__idbSpy.getKeys = []; }")
        page.click("#tab-btn-encode")
        page.click("#tab-btn-train")
        page.wait_for_timeout(100)
        self.assertEqual(page.evaluate("() => window.__idbSpy.getKeys"), [])

        # Each remaining snapshot-backed tab hydrates once on first activation
        for tab_id, expected_key, result_id in (
            ("#tab-btn-scaffold", "scaffoldResult", "scaffold-results"),
            ("#tab-btn-search", "searchResult", "search-results"),
            ("#tab-btn-cluster", "clusterResult", "cluster-results"),
            ("#tab-btn-egmof", "egmofResult", "egmof-linker-results"),
        ):
            page.evaluate("() => { window.__idbSpy.getKeys = []; }")
            page.click(tab_id)
            page.wait_for_function(f"() => !document.getElementById('{result_id}').classList.contains('hidden')")
            self.assertEqual(page.evaluate("() => window.__idbSpy.getKeys"), [expected_key])
            # Revisit performs no extra IDB read
            page.evaluate("() => { window.__idbSpy.getKeys = []; }")
            page.click("#tab-btn-encode")
            page.click(tab_id)
            page.wait_for_timeout(80)
            self.assertEqual(page.evaluate("() => window.__idbSpy.getKeys"), [])

        self.assertEqual(errors, [])

    def test_reattached_active_job_blocks_stale_snapshot_on_hidden_tab(self):
        def running_job_route(route):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "job-live-train",
                    "kind": "train",
                    "status": "running",
                    "logs": ["Training live model..."],
                    "progress": 0.4,
                }),
            )

        page = self._new_page(extra_routes={"/api/jobs/job-live-train": running_job_route})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())
        page.evaluate('() => sessionStorage.setItem("zao_active_jobs", JSON.stringify({ train: "job-live-train" }))')

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => !document.getElementById('encode-results').classList.contains('hidden')")

        # Activate panel-train while live train job is still running
        page.click("#tab-btn-train")
        page.wait_for_function("() => !document.getElementById('pred-results').classList.contains('hidden')")
        page.wait_for_timeout(120)

        # Stale trainResult must NOT overwrite the active job slot, while predictResult still hydrates
        self.assertTrue(
            page.evaluate("() => document.getElementById('train-results').classList.contains('hidden')"),
            "Stale trainResult snapshot should be blocked while activeJobIds.train is active",
        )
        self.assertEqual(errors, [])

    def test_lang_and_theme_change_before_activating_hidden_tab_renders_once(self):
        page = self._new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())
        self._install_idb_spy(page)

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => !document.getElementById('encode-results').classList.contains('hidden')")

        # Switch language to English and toggle theme while panel-cluster is still unhydrated
        page.click("#btn-lang-toggle")
        page.click("#btn-theme-toggle")
        page.wait_for_timeout(100)
        self.assertTrue(
            page.evaluate("() => document.getElementById('cluster-results').classList.contains('hidden')")
        )

        # Count mutations to #cluster-list during first activation of panel-cluster
        page.evaluate(
            """() => {
                window.__clusterRenders = 0;
                const el = document.getElementById("cluster-list");
                new MutationObserver(() => { window.__clusterRenders += 1; }).observe(el, { childList: true });
                window.__idbSpy.getKeys = [];
            }"""
        )
        page.click("#tab-btn-cluster")
        page.wait_for_function("() => !document.getElementById('cluster-results').classList.contains('hidden')")
        page.wait_for_timeout(100)

        result = page.evaluate(
            """() => ({
                renders: window.__clusterRenders,
                getKeys: window.__idbSpy.getKeys.slice(),
                lang: document.documentElement.lang,
                clusterText: document.getElementById("cluster-list").textContent,
            })"""
        )
        self.assertEqual(result["renders"], 1, "Hidden panel should render once on first activation without double render")
        self.assertEqual(result["getKeys"], ["clusterResult"])
        self.assertIn("Cluster", result["clusterText"])
        self.assertEqual(errors, [])

    def test_indexeddb_read_error_handled_gracefully(self):
        page = self._new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => !document.getElementById('encode-results').classList.contains('hidden')")

        # Force IDBObjectStore.get to throw on hidden tab activation
        page.evaluate(
            """() => {
                IDBObjectStore.prototype.get = function() {
                    throw new Error("Simulated IDB failure");
                };
            }"""
        )
        page.click("#tab-btn-scaffold")
        page.wait_for_timeout(150)

        self.assertTrue(
            page.evaluate("() => document.getElementById('panel-scaffold').classList.contains('active')")
        )
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
