"""Regression and browser E2E tests for lazy per-panel IndexedDB snapshot hydration."""

from __future__ import annotations

import json
import shutil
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
            "scaffoldTargets",
            "searchResult",
            "clusterResult",
            "egmofResult",
        ):
            self.assertIn(f'"{key}"', self.app_js)

    def test_boot_decoupling_and_deferred_preflight_helpers_exist(self):
        self.assertIn("preflight: new Set()", self.app_js)
        self.assertIn("function flushPanelPreflight(", self.app_js)
        self.assertIn("dirtyTabs.preflight.has(panelId)", self.app_js)
        self.assertIn("function reconcilePredictPreflightForModelChange(", self.app_js)
        init_idx = self.app_js.index("async function init()")
        init_body = self.app_js[init_idx:]
        self.assertNotIn("await Promise.allSettled(bootTasks)", init_body)
        self.assertIn("const workflowChainTask = hydrateWorkflowChain()", init_body)
        self.assertIn("await Promise.allSettled([workflowChainTask, queueTask])", init_body)


@unittest.skipIf(sync_playwright is None, "playwright is not installed")
class LazySnapshotHydrationBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        cls.addClassCleanup(cls._pw.stop)
        exe = shutil.which("google-chrome") or shutil.which("chromium")
        kwargs = {"headless": True, "args": ["--no-sandbox"]}
        if exe:
            kwargs["executable_path"] = exe
        try:
            cls._browser = cls._pw.chromium.launch(**kwargs)
        except Exception as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls._browser.close)

    @classmethod
    def tearDownClass(cls):
        pass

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
            "scaffoldTargets",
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
        # This legacy fixture stores a prepared dataset and headers, without
        # any raw rows to remap or review.
        for name in ("smiles", "name", "target"):
            self.assertTrue(page.locator(f"#train-{name}-col").is_disabled())
        self.assertTrue(page.locator("#train-import-details").is_hidden())
        self.assertTrue(page.locator("#train-mapping-status").inner_text())
        self.assertTrue(train_state["holdoutVisible"])

        # Revisiting panel-train performs zero additional IDB reads
        page.evaluate("() => { window.__idbSpy.getKeys = []; }")
        page.click("#tab-btn-encode")
        page.click("#tab-btn-train")
        page.wait_for_timeout(100)
        self.assertEqual(page.evaluate("() => window.__idbSpy.getKeys"), [])

        # Each remaining snapshot-backed tab hydrates once on first activation
        for tab_id, expected_keys, result_id in (
            ("#tab-btn-scaffold", ["scaffoldResult", "scaffoldTargets"], "scaffold-results"),
            ("#tab-btn-search", ["searchResult"], "search-results"),
            ("#tab-btn-cluster", ["clusterResult"], "cluster-results"),
            ("#tab-btn-egmof", ["egmofResult"], "egmof-linker-results"),
        ):
            page.evaluate("() => { window.__idbSpy.getKeys = []; }")
            page.click(tab_id)
            page.wait_for_function(f"() => !document.getElementById('{result_id}').classList.contains('hidden')")
            self.assertCountEqual(page.evaluate("() => window.__idbSpy.getKeys"), expected_keys)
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

    def _preflight_and_inspect_routes(self, recorded_posts: list, *, models=None):
        mini_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 60"><circle cx="40" cy="30" r="16"/></svg>'

        def handle_inspect(route):
            body = json.loads(route.request.post_data or "{}")
            recorded_posts.append({"path": "/api/inspect", "body": body})
            smiles = body.get("smiles") or []
            names = body.get("names") or []
            items = [
                {
                    "index": idx,
                    "name": names[idx] if idx < len(names) else f"mol_{idx}",
                    "smiles": smi,
                    "eligible": True,
                    "mw": 78.1,
                    "svg": mini_svg,
                }
                for idx, smi in enumerate(smiles)
            ]
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "ok": True,
                    "total_received": len(smiles),
                    "inspected": len(items),
                    "items": items,
                }),
            )

        def handle_preflight(route):
            body = json.loads(route.request.post_data or "{}")
            recorded_posts.append({"path": "/api/preflight", "body": body})
            smiles = body.get("smiles") or []
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "ok": True,
                    "total_rows": len(smiles),
                    "evaluated_rows": len(smiles),
                    "eligible_count": len(smiles),
                    "unique_parents": len(smiles),
                    "n_total": len(smiles),
                    "n_valid": len(smiles),
                    "n_eligible": len(smiles),
                    "n_ineligible": 0,
                    "n_rdkit_invalid": 0,
                    "generic_scaffolds": 2,
                    "murcko_scaffolds": 2,
                    "model_name": body.get("model_name"),
                    "domain": {
                        "model_name": body.get("model_name"),
                        "in_domain_count": len(smiles),
                        "out_of_domain_count": 0,
                    },
                    "warnings": [],
                }),
            )

        routes = {
            "/api/inspect": handle_inspect,
            "/api/preflight": handle_preflight,
        }
        if models is not None:
            def handle_system(route):
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "ok": True,
                        "device": "cuda",
                        "gpu_name": "Mock GPU",
                        "vram_free_gb": 12.0,
                        "vram_total_gb": 16.0,
                        "models": models,
                        "outputs": [],
                        "libraries": [],
                    }),
                )

            routes["/api/system"] = handle_system
        return routes

    def test_active_tab_hydration_decoupled_from_slow_system_probe(self):
        recorded_posts = []
        models = [
            {
                "name": "snap_model_old",
                "task_type": "regression",
                "engine": "local",
                "n_samples": 40,
                "metrics": {"r2": 0.91},
            }
        ]
        page = self._new_page(extra_routes=self._preflight_and_inspect_routes(recorded_posts, models=models))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())
        page.evaluate(
            """() => localStorage.setItem("zao-workbench-state", JSON.stringify({
                activeTab: "tab-btn-cluster",
                searchMode: "new",
                fields: {
                    "pred-model-select": "snap_model_old",
                    "search-query-smiles": "c1ccccc1\\nCCO",
                },
                textareas: {
                    "encode-smiles-input": "c1ccccc1 benzene\\nCCO ethanol",
                    "pred-smiles-input": "c1ccccc1\\nCCO",
                    "scaffold-smiles-input": "c1ccccc1\\nCc1ccccc1",
                },
            }))"""
        )
        page.add_init_script(
            """
            window.__bootTiming = {
                idbGetTimes: {},
                systemStartedAt: null,
                systemFinishedAt: null,
                clusterRenderedAt: null,
                domContentLoadedAt: null,
            };
            document.addEventListener("DOMContentLoaded", () => {
                window.__bootTiming.domContentLoadedAt = performance.now();
                const el = document.getElementById("cluster-results");
                if (el) {
                    if (!el.classList.contains("hidden")) {
                        window.__bootTiming.clusterRenderedAt = performance.now();
                    } else {
                        const obs = new MutationObserver(() => {
                            if (!el.classList.contains("hidden") && window.__bootTiming.clusterRenderedAt === null) {
                                window.__bootTiming.clusterRenderedAt = performance.now();
                                obs.disconnect();
                            }
                        });
                        obs.observe(el, { attributes: true, attributeFilter: ["class"] });
                    }
                }
            });
            const origGet = IDBObjectStore.prototype.get;
            IDBObjectStore.prototype.get = function(key) {
                if (this.name === "snapshots") {
                    const k = String(key);
                    if (!(k in window.__bootTiming.idbGetTimes)) {
                        window.__bootTiming.idbGetTimes[k] = performance.now();
                    }
                }
                return origGet.apply(this, arguments);
            };
            const origFetch = window.fetch.bind(window);
            window.fetch = function(input, init) {
                const url = typeof input === "string" ? input : (input && input.url) || "";
                if (url.includes("/api/system")) {
                    if (window.__bootTiming.systemStartedAt === null) {
                        window.__bootTiming.systemStartedAt = performance.now();
                    }
                    return new Promise((resolve, reject) => {
                        setTimeout(() => {
                            origFetch(input, init).then((resp) => {
                                if (window.__bootTiming.systemFinishedAt === null) {
                                    window.__bootTiming.systemFinishedAt = performance.now();
                                }
                                resolve(resp);
                            }, reject);
                        }, 1500);
                    });
                }
                return origFetch(input, init);
            };
            """
        )

        page.goto("http://workbench.test/", wait_until="domcontentloaded")
        page.wait_for_function("() => !document.getElementById('cluster-results').classList.contains('hidden')")
        before_system = page.evaluate(
            """() => {
                if (window.__bootTiming.clusterRenderedAt === null) {
                    window.__bootTiming.clusterRenderedAt = performance.now();
                }
                return {
                    navStartToClusterMs: window.__bootTiming.clusterRenderedAt,
                    dclToClusterMs:
                        window.__bootTiming.domContentLoadedAt !== null
                            ? window.__bootTiming.clusterRenderedAt - window.__bootTiming.domContentLoadedAt
                            : window.__bootTiming.clusterRenderedAt,
                    systemStartedAt: window.__bootTiming.systemStartedAt,
                    systemFinishedAt: window.__bootTiming.systemFinishedAt,
                    workflowChainReadAt: window.__bootTiming.idbGetTimes["workflowChain"] ?? null,
                    clusterReadAt: window.__bootTiming.idbGetTimes["clusterResult"] ?? null,
                    clusterActive: document.getElementById("panel-cluster").classList.contains("active"),
                    searchCountText: document.getElementById("search-query-count").textContent,
                    searchCountHidden: document.getElementById("search-query-count").classList.contains("hidden"),
                };
            }"""
        )

        # Active-tab snapshot renders well under 250ms and before 1500ms /api/system finishes
        self.assertTrue(before_system["clusterActive"])
        self.assertIsNone(
            before_system["systemFinishedAt"],
            "panel-cluster should render before the 1500ms /api/system probe completes",
        )
        self.assertLess(
            before_system["dclToClusterMs"],
            250.0,
            f"Expected panel-cluster hydration under 250ms with 1500ms /api/system delay, got {before_system['dclToClusterMs']:.1f}ms (navStart={before_system['navStartToClusterMs']:.1f}ms)",
        )
        self.assertIsNotNone(before_system["workflowChainReadAt"])
        self.assertIsNotNone(before_system["clusterReadAt"])
        # Search query count label stays synchronized without firing POST /api/preflight
        self.assertFalse(before_system["searchCountHidden"])
        self.assertIn("2", before_system["searchCountText"])
        # Zero boot POST /api/inspect and zero POST /api/preflight while on tab-btn-cluster
        self.assertEqual(recorded_posts, [], f"Expected zero boot POSTs on cluster reload, got {recorded_posts}")

        # Wait for background /api/system to finish and verify telemetry + model dropdown update
        page.wait_for_function("() => window.__bootTiming.systemFinishedAt !== null && document.getElementById('pred-model-select').value === 'snap_model_old'")
        after_system = page.evaluate(
            """() => ({
                workflowChainReadAt: window.__bootTiming.idbGetTimes["workflowChain"],
                systemFinishedAt: window.__bootTiming.systemFinishedAt,
                selectedModel: document.getElementById("pred-model-select").value,
            })"""
        )
        self.assertLess(after_system["workflowChainReadAt"], after_system["systemFinishedAt"])
        self.assertEqual(after_system["selectedModel"], "snap_model_old")
        # Still zero POSTs while panel-train remains hidden
        page.wait_for_timeout(80)
        self.assertEqual(recorded_posts, [])
        self.assertEqual(errors, [])

    def test_deferred_hidden_tab_preflights_fire_once_on_activation(self):
        recorded_posts = []
        models = [
            {
                "name": "snap_model_old",
                "task_type": "regression",
                "engine": "local",
                "n_samples": 40,
                "metrics": {"r2": 0.91},
            }
        ]
        page = self._new_page(extra_routes=self._preflight_and_inspect_routes(recorded_posts, models=models))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        # Omit trainDataset snapshot so only Predict preflight fires on panel-train activation
        snaps = _sample_snapshots()
        snaps.pop("trainDataset", None)
        self._seed_snapshots(page, snaps)
        page.evaluate(
            """() => localStorage.setItem("zao-workbench-state", JSON.stringify({
                activeTab: "tab-btn-cluster",
                searchMode: "new",
                fields: {
                    "pred-model-select": "snap_model_old",
                    "search-query-smiles": "c1ccccc1\\nCCO",
                },
                textareas: {
                    "encode-smiles-input": "c1ccccc1 benzene\\nCCO ethanol",
                    "pred-smiles-input": "c1ccccc1\\nCCO",
                    "scaffold-smiles-input": "c1ccccc1\\nCc1ccccc1",
                },
            }))"""
        )

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => !document.getElementById('cluster-results').classList.contains('hidden')")
        page.wait_for_function("() => document.getElementById('pred-model-select').value === 'snap_model_old'")
        page.wait_for_timeout(120)
        self.assertEqual(recorded_posts, [])

        # 1. Switch to Encode -> triggers POST /api/inspect exactly once
        page.click("#tab-btn-encode")
        page.wait_for_function("() => document.querySelectorAll('#inspect-grid .mol-card').length === 2")
        self.assertEqual(len(recorded_posts), 1)
        self.assertEqual(recorded_posts[0]["path"], "/api/inspect")
        self.assertEqual(recorded_posts[0]["body"]["smiles"], ["c1ccccc1", "CCO"])

        # 2. Switch to Train -> triggers Predict POST /api/preflight once with restored model_name
        page.click("#tab-btn-train")
        page.wait_for_function("() => !document.getElementById('predict-rec-card').classList.contains('hidden')")
        self.assertEqual(len(recorded_posts), 2)
        self.assertEqual(recorded_posts[1]["path"], "/api/preflight")
        self.assertEqual(recorded_posts[1]["body"].get("model_name"), "snap_model_old")

        # 3. Switch to Scaffold -> triggers Scaffold POST /api/preflight once
        page.click("#tab-btn-scaffold")
        page.wait_for_function("() => !document.getElementById('scaffold-rec-card').classList.contains('hidden')")
        self.assertEqual(len(recorded_posts), 3)
        self.assertEqual(recorded_posts[2]["path"], "/api/preflight")
        self.assertEqual(recorded_posts[2]["body"]["smiles"], ["c1ccccc1", "Cc1ccccc1"])

        # 4. Switch to Search -> triggers batch Search POST /api/preflight once
        page.click("#tab-btn-search")
        page.wait_for_function("() => !document.getElementById('search-rec-card').classList.contains('hidden')")
        self.assertEqual(len(recorded_posts), 4)
        self.assertEqual(recorded_posts[3]["path"], "/api/preflight")
        self.assertEqual(recorded_posts[3]["body"].get("scaffolds"), [])

        # Revisiting all four tabs triggers zero additional inspect/preflight requests
        for tab_id in ("#tab-btn-cluster", "#tab-btn-encode", "#tab-btn-train", "#tab-btn-scaffold", "#tab-btn-search"):
            page.click(tab_id)
        page.wait_for_timeout(120)
        self.assertEqual(len(recorded_posts), 4)
        self.assertEqual(errors, [])

    def test_reload_on_encode_dispatches_only_inspect_and_zero_hidden_preflights(self):
        recorded_posts = []
        page = self._new_page(extra_routes=self._preflight_and_inspect_routes(recorded_posts))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())
        page.evaluate(
            """() => localStorage.setItem("zao-workbench-state", JSON.stringify({
                activeTab: "tab-btn-encode",
                searchMode: "new",
                fields: {
                    "search-query-smiles": "c1ccccc1\\nCCO",
                },
                textareas: {
                    "encode-smiles-input": "c1ccccc1 benzene",
                    "pred-smiles-input": "c1ccccc1",
                    "scaffold-smiles-input": "c1ccccc1\\nCc1ccccc1",
                },
            }))"""
        )

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => document.querySelectorAll('#inspect-grid .mol-card').length === 1")
        page.wait_for_timeout(120)

        self.assertEqual([p["path"] for p in recorded_posts], ["/api/inspect"])
        self.assertEqual(errors, [])

    def test_train_tab_reruns_predict_preflight_when_delayed_system_restores_model(self):
        recorded_posts = []
        models = [
            {
                "name": "restored_model",
                "task_type": "regression",
                "engine": "local",
                "n_samples": 60,
                "metrics": {"r2": 0.93},
            }
        ]
        page = self._new_page(extra_routes=self._preflight_and_inspect_routes(recorded_posts, models=models))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        snaps = _sample_snapshots()
        snaps.pop("trainDataset", None)
        self._seed_snapshots(page, snaps)
        page.evaluate(
            """() => localStorage.setItem("zao-workbench-state", JSON.stringify({
                activeTab: "tab-btn-train",
                fields: { "pred-model-select": "restored_model" },
                textareas: {
                    "pred-smiles-input": "c1ccccc1\\nCCO",
                },
            }))"""
        )
        page.add_init_script(
            """
            const origFetch = window.fetch.bind(window);
            window.fetch = function(input, init) {
                const url = typeof input === "string" ? input : (input && input.url) || "";
                if (url.includes("/api/system")) {
                    return new Promise((resolve, reject) => {
                        setTimeout(() => origFetch(input, init).then(resolve, reject), 350);
                    });
                }
                return origFetch(input, init);
            };
            """
        )

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => document.getElementById('pred-model-select').value === 'restored_model'")
        page.wait_for_timeout(120)

        preflight_models = [p["body"].get("model_name") for p in recorded_posts if p["path"] == "/api/preflight"]
        self.assertGreaterEqual(len(preflight_models), 1)
        self.assertEqual(preflight_models[-1], "restored_model")
        self.assertEqual(errors, [])

    def test_session_reset_clears_deferred_preflight_flags(self):
        recorded_posts = []
        page = self._new_page(extra_routes=self._preflight_and_inspect_routes(recorded_posts))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self._seed_snapshots(page, _sample_snapshots())
        page.evaluate(
            """() => localStorage.setItem("zao-workbench-state", JSON.stringify({
                activeTab: "tab-btn-cluster",
                searchMode: "new",
                fields: {
                    "search-query-smiles": "c1ccccc1\\nCCO",
                },
                textareas: {
                    "encode-smiles-input": "c1ccccc1 benzene",
                    "pred-smiles-input": "c1ccccc1",
                    "scaffold-smiles-input": "c1ccccc1\\nCc1ccccc1",
                },
            }))"""
        )

        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function("() => !document.getElementById('cluster-results').classList.contains('hidden')")
        page.on("dialog", lambda d: d.accept())
        page.click("#btn-reset-session")
        page.wait_for_function("() => document.getElementById('encode-smiles-input').value === ''")

        for tab_id in ("#tab-btn-encode", "#tab-btn-train", "#tab-btn-scaffold", "#tab-btn-search"):
            page.click(tab_id)
        page.wait_for_timeout(120)

        self.assertEqual(recorded_posts, [])
        self.assertEqual(errors, [])

    def test_scaffold_targets_persist_and_restore_for_stratified_split_after_reload(self):
        scaffold_requests = []

        def handle_parse_csv(route):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "columns": ["name", "smiles", "bandgap"],
                    "smiles_col": "smiles",
                    "target_candidates": ["bandgap"],
                    "row_count": 3,
                    "rows": [
                        {"name": "m1", "smiles": "c1ccccc1", "bandgap": "1.2"},
                        {"name": "m2", "smiles": "CCO", "bandgap": "2.4"},
                        {"name": "m3", "smiles": "CC(=O)O", "bandgap": "3.6"},
                    ],
                }),
            )

        def handle_scaffold(route):
            body = json.loads(route.request.post_data or "{}")
            scaffold_requests.append(body)
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "total_molecules": len(body.get("smiles") or []),
                    "unique_scaffolds": 2,
                    "max_cluster_count": 2,
                    "max_cluster_pct": 66.7,
                    "output_csv_name": "scaf_strat.csv",
                    "top_scaffolds": [],
                    "rows": [
                        {"index": 0, "name": "m1", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "train", "group_size": 1},
                        {"index": 1, "name": "m2", "smiles": "CCO", "scaffold": "", "split": "train", "group_size": 2},
                        {"index": 2, "name": "m3", "smiles": "CC(=O)O", "scaffold": "", "split": "test", "group_size": 2},
                    ],
                }),
            )

        def handle_presets(route):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "presets": [],
                    "scaffold_preset": [{"name": "preset_1", "smiles": "c1ccccc1"}],
                }),
            )

        page = self._new_page(extra_routes={
            "/api/parse-csv": handle_parse_csv,
            "/api/scaffold": handle_scaffold,
            "/api/presets": handle_presets,
        })
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://workbench.test/", wait_until="load")
        page.click("#tab-btn-scaffold")

        page.set_input_files(
            "#scaffold-file-input",
            {
                "name": "scaf_targets.csv",
                "mimeType": "text/csv",
                "buffer": b"name,smiles,bandgap\nm1,c1ccccc1,1.2\nm2,CCO,2.4\nm3,CC(=O)O,3.6\n",
            },
        )
        page.wait_for_function("() => document.getElementById('scaffold-smiles-input').value.includes('c1ccccc1')")
        page.check("#scaf-stratify")
        page.wait_for_timeout(350)

        # Reload and run stratified scaffold split without re-importing CSV
        page.reload(wait_until="load")
        page.wait_for_function("() => document.getElementById('panel-scaffold').classList.contains('active')")
        page.wait_for_timeout(200)
        self.assertTrue(page.evaluate("() => document.getElementById('scaf-stratify').checked"))
        page.click("#btn-run-scaffold")
        page.wait_for_function("() => !document.getElementById('scaffold-results').classList.contains('hidden')")

        self.assertEqual(len(scaffold_requests), 1)
        self.assertTrue(scaffold_requests[0]["stratify_targets"])
        self.assertEqual(scaffold_requests[0]["target_col"], "bandgap")
        self.assertEqual(scaffold_requests[0]["targets"], ["1.2", "2.4", "3.6"])

        # Loading scaffold preset resets importer and clears scaffoldTargets snapshot in IndexedDB
        page.click("#btn-load-scaffold-preset")
        page.wait_for_timeout(350)
        has_scaffold_targets = page.evaluate(
            """async () => {
                const db = await new Promise((res, rej) => {
                    const r = indexedDB.open("zao-workbench-snapshots", 1);
                    r.onsuccess = () => res(r.result);
                    r.onerror = () => rej(r.error);
                });
                const val = await new Promise((res, rej) => {
                    const tx = db.transaction("snapshots", "readonly");
                    const req = tx.objectStore("snapshots").get("scaffoldTargets");
                    req.onsuccess = () => res(req.result ?? null);
                    req.onerror = () => rej(req.error);
                });
                db.close();
                return val !== null;
            }"""
        )
        self.assertFalse(has_scaffold_targets)
        self.assertEqual(errors, [])

    def test_large_search_query_smiles_spills_to_idb_restores_and_clears_stale_entry(self):
        # Generate a ~500 KB SMILES batch
        batch_lines = [f"c1ccccc1 Mol_{i:05d}" for i in range(28000)]
        batch_text = "\n".join(batch_lines)
        self.assertGreater(len(batch_text), 450 * 1024)
        self.assertLess(len(batch_text), 1024 * 1024)

        page = self._new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://workbench.test/", wait_until="load")
        page.click("#tab-btn-search")
        page.click("#search-mode-new")

        page.evaluate(
            """(text) => {
                const el = document.getElementById("search-query-smiles");
                el.value = text;
                el.dispatchEvent(new Event("input", { bubbles: true }));
            }""",
            batch_text,
        )
        page.wait_for_function(
            """() => {
                const s = JSON.parse(localStorage.getItem("zao-workbench-state") || "{}");
                return Array.isArray(s.spilledTextareas) && s.spilledTextareas.includes("search-query-smiles");
            }"""
        )
        page.wait_for_timeout(300)

        saved_state = page.evaluate("() => JSON.parse(localStorage.getItem('zao-workbench-state') || '{}')")
        status_key = page.evaluate("() => document.getElementById('session-save-text').dataset.i18n")
        self.assertNotIn("search-query-smiles", saved_state.get("fields", {}))
        self.assertNotIn("search-query-smiles", saved_state.get("textareas", {}))
        self.assertIn("search-query-smiles", saved_state.get("spilledTextareas", []))
        self.assertFalse(saved_state.get("draftInputsOmitted"))
        self.assertEqual(status_key, "session.saved")

        # Reload and verify full 500 KB batch restores from IndexedDB
        page.reload(wait_until="load")
        page.wait_for_function("() => document.getElementById('search-query-smiles').value.length > 450000")
        restored = page.evaluate("() => document.getElementById('search-query-smiles').value")
        self.assertEqual(restored, batch_text)

        # Shrink below 200 KB -> moves back to localStorage and deletes stale IDB draft entry
        page.evaluate(
            """() => {
                const el = document.getElementById("search-query-smiles");
                el.value = "CCO ethanol";
                el.dispatchEvent(new Event("input", { bubbles: true }));
            }"""
        )
        page.wait_for_function(
            """() => {
                const s = JSON.parse(localStorage.getItem("zao-workbench-state") || "{}");
                return s.textareas && s.textareas["search-query-smiles"] === "CCO ethanol";
            }"""
        )
        page.wait_for_timeout(300)
        shrunk_state = page.evaluate("() => JSON.parse(localStorage.getItem('zao-workbench-state') || '{}')")
        self.assertEqual(shrunk_state.get("textareas", {}).get("search-query-smiles"), "CCO ethanol")
        self.assertNotIn("search-query-smiles", shrunk_state.get("spilledTextareas", []))
        has_stale_idb = page.evaluate(
            """async () => {
                const db = await new Promise((res, rej) => {
                    const r = indexedDB.open("zao-workbench-snapshots", 1);
                    r.onsuccess = () => res(r.result);
                    r.onerror = () => rej(r.error);
                });
                const val = await new Promise((res, rej) => {
                    const tx = db.transaction("snapshots", "readonly");
                    const req = tx.objectStore("snapshots").get("draft:search-query-smiles");
                    req.onsuccess = () => res(req.result ?? null);
                    req.onerror = () => rej(req.error);
                });
                db.close();
                return val !== null;
            }"""
        )
        self.assertFalse(has_stale_idb)
        self.assertEqual(errors, [])

    def test_quota_exceeded_retries_without_inline_textareas_and_preserves_autosave(self):
        page = self._new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://workbench.test/", wait_until="load")

        # Simulate QuotaExceededError when localStorage payload includes inline textarea text
        page.evaluate(
            """() => {
                window.__quotaAttempts = 0;
                const origSetItem = Storage.prototype.setItem;
                Storage.prototype.setItem = function(key, value) {
                    if (key === "zao-workbench-state" && typeof value === "string") {
                        window.__quotaAttempts += 1;
                        const parsed = JSON.parse(value);
                        if (parsed.textareas && Object.values(parsed.textareas).some((v) => v && v.length > 0)) {
                            throw new DOMException("Simulated quota exceeded", "QuotaExceededError");
                        }
                    }
                    return origSetItem.apply(this, arguments);
                };
                document.getElementById("enc-prefix").value = "quota_preserved_prefix";
                const el = document.getElementById("encode-smiles-input");
                el.value = "c1ccccc1 benzene\\nCCO ethanol";
                el.dispatchEvent(new Event("input", { bubbles: true }));
            }"""
        )
        page.wait_for_function(
            """() => {
                const s = JSON.parse(localStorage.getItem("zao-workbench-state") || "{}");
                return s.fields && s.fields["enc-prefix"] === "quota_preserved_prefix";
            }"""
        )
        page.wait_for_timeout(300)

        after_quota = page.evaluate(
            """() => ({
                attempts: window.__quotaAttempts,
                statusKey: document.getElementById("session-save-text").dataset.i18n,
                saved: JSON.parse(localStorage.getItem("zao-workbench-state") || "{}"),
            })"""
        )
        self.assertGreaterEqual(after_quota["attempts"], 2)
        self.assertEqual(after_quota["statusKey"], "session.saved")
        self.assertEqual(after_quota["saved"].get("fields", {}).get("enc-prefix"), "quota_preserved_prefix")
        self.assertEqual(after_quota["saved"].get("textareas"), {})
        self.assertIn("encode-smiles-input", after_quota["saved"].get("spilledTextareas", []))
        self.assertFalse(after_quota["saved"].get("draftInputsOmitted"))

        # Reload and confirm both settings and spilled textarea restore
        page.reload(wait_until="load")
        page.wait_for_function("() => document.getElementById('encode-smiles-input').value.includes('benzene')")
        self.assertEqual(page.evaluate("() => document.getElementById('enc-prefix').value"), "quota_preserved_prefix")
        self.assertEqual(
            page.evaluate("() => document.getElementById('encode-smiles-input').value"),
            "c1ccccc1 benzene\nCCO ethanol",
        )
        self.assertEqual(errors, [])

    def test_reattach_active_jobs_includes_queue_background_entries(self):
        fetched_jobs = []

        def handle_queue(route):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "running": None,
                    "queued": [],
                    "background": [
                        {
                            "job_id": "job-bg-cif-1",
                            "kind": "egmof_build_cif",
                            "label": "Build MOF CIF",
                            "job_status": "running",
                            "progress": {"percent": 50},
                        }
                    ],
                }),
            )

        def handle_bg_job(route):
            fetched_jobs.append("job-bg-cif-1")
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({
                    "job_id": "job-bg-cif-1",
                    "kind": "egmof_build_cif",
                    "status": "running",
                    "logs": ["Building CIF in background..."],
                    "progress": {"percent": 50},
                }),
            )

        page = self._new_page(extra_routes={
            "/api/queue": handle_queue,
            "/api/jobs/job-bg-cif-1": handle_bg_job,
        })
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://workbench.test/", wait_until="load")
        page.wait_for_function(
            "() => !document.getElementById('egmof-cif-progress-wrap').classList.contains('hidden')"
        )
        self.assertIn("job-bg-cif-1", fetched_jobs)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
