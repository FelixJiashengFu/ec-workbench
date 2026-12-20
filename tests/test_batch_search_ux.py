"""Static wiring and Playwright E2E tests for batch search toolbar, preflight, dedup, and provenance."""

from __future__ import annotations

import csv
import io
import json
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
INDEX_HTML = STATIC / "index.html"
STUDIO_HTML = STATIC / "studio.html"
APP_JS = STATIC / "app.js"
DECIMER_JS = STATIC / "decimer.js"


class BatchSearchStaticWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = INDEX_HTML.read_text(encoding="utf-8")
        cls.studio = STUDIO_HTML.read_text(encoding="utf-8")
        cls.app = APP_JS.read_text(encoding="utf-8")
        cls.decimer = DECIMER_JS.read_text(encoding="utf-8")

    def test_search_toolbar_markup_and_wiring_exist(self):
        for token in (
            'id="search-query-new-wrap"',
            'id="search-file-input"',
            'id="btn-decimer-search"',
            'id="btn-studio-search"',
            'id="search-file-status"',
            'id="search-csv-mapper"',
            'id="search-csv-smiles-col"',
            'id="search-csv-name-col"',
            'id="search-query-smiles"',
            'id="search-query-count"',
            'id="search-clean-bar"',
            'id="btn-clean-search-queries"',
            'id="search-clean-undo-bar"',
            'id="search-triage-bar"',
            'id="search-view-grouped"',
            'id="search-view-union"',
            'id="search-filter-status"',
            'id="search-triage-min-score"',
            'id="search-triage-query"',
            'id="search-page-size"',
            'id="search-pagination"',
        ):
            self.assertIn(token, self.index)

        self.assertIn('<option value="search"', self.studio)
        self.assertIn('search: "history.kind_search"', self.decimer)
        for token in (
            '"panel-search": "btn-studio-search"',
            '"panel-search": "btn-decimer-search"',
            'search: "search-query-smiles"',
            'const studioPanels = ["encode", "pred", "scaffold", "search"];',
        ):
            self.assertIn(token, self.app)


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class BatchSearchBrowserTests(unittest.TestCase):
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
        self.inspect_payloads = []
        self.preflight_payloads = []
        self.search_payloads = []
        self.preflight_handler = None
        self.search_result = None
        self.history_records = []
        self.history_results = {}
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        path = urlsplit(route.request.url).path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path == "/static/space.wasm":
            return route.fulfill(path=STATIC / "space.wasm", content_type="application/wasm")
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
            return route.fulfill(json={
                "stats": {"total": len(self.history_records), "by_status": {}, "by_kind": {}, "total_runtime_sec": 0},
                "records": self.history_records,
            })
        if path.startswith("/api/history/") and path.endswith("/result"):
            job_id = path.split("/")[3]
            if job_id in self.history_results:
                return route.fulfill(json={"ok": True, "result": self.history_results[job_id]})
            return route.fulfill(status=404, json={"detail": "not found"})
        if path == "/api/libraries":
            return route.fulfill(json={
                "libraries": [{"stem": "demo_lib", "valid_count": 20, "total_count": 20, "dim": 2048, "usable": True}],
            })
        if path == "/api/libraries/demo_lib/molecules":
            return route.fulfill(json={
                "library": "demo_lib",
                "total": 2,
                "offset": 0,
                "limit": 50,
                "has_more": False,
                "molecules": [
                    {"index": 0, "name": "LibMol0", "smiles": "CCO", "ok": True},
                    {"index": 1, "name": "LibMol1", "smiles": "CCC", "ok": True},
                ],
            })
        if path == "/api/parse-csv":
            return route.fulfill(json={
                "columns": ["compound", "smiles"],
                "smiles_col": "smiles",
                "name_col": "compound",
                "row_count": 2,
                "rows": [
                    {"compound": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                    {"compound": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
                ],
            })
        if path == "/api/inspect":
            payload = route.request.post_data_json
            self.inspect_payloads.append(payload)
            items = [
                {
                    "index": i,
                    "name": (payload.get("names") or ["Q"])[0],
                    "smiles": smi,
                    "canonical_smiles": None if smi == "INVALID" else smi,
                    "eligible": smi != "INVALID",
                    "reason": "ok" if smi != "INVALID" else "invalid_smiles",
                    "svg": "",
                }
                for i, smi in enumerate(payload.get("smiles") or [])
            ]
            return route.fulfill(json={"summary": {"total": len(items), "eligible": sum(1 for x in items if x["eligible"])}, "items": items})
        if path == "/api/preflight":
            payload = route.request.post_data_json
            self.preflight_payloads.append(payload)
            if self.preflight_handler:
                return route.fulfill(json=self.preflight_handler(payload))
            smiles = payload.get("smiles") or []
            return route.fulfill(json={
                "total_rows": len(smiles),
                "evaluated_rows": len(smiles),
                "sampled": False,
                "eligible_count": len(smiles),
                "unique_parents": len(set(smiles)),
                "salt_collision_groups": 1 if len(set(smiles)) < len(smiles) else 0,
                "salt_collision_rows": len(smiles) - len(set(smiles)),
            })
        if path == "/api/search":
            self.search_payloads.append(route.request.post_data_json)
            return route.fulfill(json={"job_id": "search1"})
        if path == "/api/jobs/search1":
            return route.fulfill(json={"id": "search1", "status": "done", "logs": ["Done"], "result": self.search_result})
        if path == "/api/decimer/status":
            return route.fulfill(json={"available": True, "endpoint": "https://decimer.example", "max_bytes": 10 * 1024 * 1024})
        if path == "/api/decimer/recognize":
            event = {
                "type": "done",
                "pages": 1,
                "pages_processed": 1,
                "truncated": False,
                "structures_dropped": 0,
                "warnings": [],
                "results": [
                    {
                        "index": 0,
                        "page": 1,
                        "smiles": "c1ccccc1",
                        "confidence": 0.96,
                        "valid": True,
                        "incomplete": False,
                        "is_structure": True,
                        "crop": None,
                    }
                ],
            }
            body = '{"type":"progress","stage":"queued","count":0}\n' + json.dumps(event) + "\n"
            return route.fulfill(status=200, content_type="application/x-ndjson", body=body)
        if path == "/api/studio/analyze":
            payload = route.request.post_data_json or {}
            items = payload.get("molecules") or []
            rows = [
                {
                    "index": i,
                    "name": item.get("name") or f"Mol_{i + 1}",
                    "smiles": item.get("smiles") or "CCO",
                    "canonical": item.get("smiles") or "CCO",
                    "valid": True,
                    "formula": "C9H8O4",
                    "mw": 180.16 + i,
                    "exact_mass": 180.04 + i,
                    "logp": 1.2,
                    "tpsa": 63.6,
                    "hbd": 1,
                    "hba": 4,
                    "rotors": 3,
                    "qed": 0.65,
                    "fsp3": 0.2,
                    "charge": 0,
                    "heavy_atoms": 13,
                    "unspecified_stereo": 0,
                    "scaffold": "c1ccccc1",
                    "alerts": [],
                    "lipinski_violations": 0,
                    "inchikey": f"KEY{i}",
                    "inchi": f"InChI=1S/key{i}",
                    "similarity": None,
                    "bits": [0, 12 + i, 63],
                    "duplicate_of": None,
                    "match": None,
                    "matched_atoms": [],
                    "svg": "",
                }
                for i, item in enumerate(items)
            ]
            return route.fulfill(json={"rows": rows})
        if path == "/api/studio/draw":
            return route.fulfill(json={"svg": "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'></svg>"})
        return route.fulfill(status=404, json={"detail": f"unmocked {path}"})

    def _click_and_read_csv(self, selector: str):
        with self.page.expect_download() as dl_info:
            self.page.locator(selector).click()
        dl = dl_info.value
        path = dl.path()
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        return dl.suggested_filename, rows

    def _install_clipboard_spy(self):
        self.page.evaluate(
            """() => {
              window.__copiedTexts = [];
              Object.defineProperty(navigator, 'clipboard', {
                configurable: true,
                value: { writeText: async (text) => { window.__copiedTexts.push(text); } },
              });
            }"""
        )

    def test_search_toolbar_file_import_studio_and_decimer_append(self):
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        expect(self.page.locator("#search-query-new-wrap")).to_be_visible()
        expect(self.page.locator("#btn-studio-search")).to_be_visible()
        expect(self.page.locator("#btn-decimer-search")).to_be_visible()

        # 1. File import (.csv) populates search-query-smiles, shows mapper, and triggers preflight
        self.page.locator("#search-file-input").set_input_files({
            "name": "queries.csv",
            "mimeType": "text/csv",
            "buffer": b"compound,smiles\nAspirin,CC(=O)Oc1ccccc1C(=O)O\nCaffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n",
        })
        expect(self.page.locator("#search-csv-mapper")).to_be_visible()
        expect(self.page.locator("#search-query-smiles")).to_have_value(
            "Aspirin,CC(=O)Oc1ccccc1C(=O)O\nCaffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C"
        )
        expect(self.page.locator("#search-query-count")).to_contain_text("2 query molecules")
        expect(self.page.locator("#search-rec-card")).to_be_visible()
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("Batch preflight: 2 / 2")

        # 2. Launch Molecular Studio from Search -> target is "search" and append writes into search-query-smiles
        self.page.locator("#btn-studio-search").click()
        expect(self.page.locator("#studio-shell")).to_be_visible()
        frame = self.page.frame_locator("#studio-frame")
        expect(frame.locator("#target")).to_have_value("search")
        expect(frame.locator("#rows tr")).to_have_count(2)
        frame.locator("#all").check()
        frame.locator("#send-mode").select_option("append")
        frame.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        lines = self.page.locator("#search-query-smiles").input_value().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[2].startswith("Aspirin_2,"))

        # 3. Launch DECIMER OCR from Search -> review and append into search-query-smiles
        self.page.locator("#btn-decimer-search").click()
        expect(self.page.locator("#decimer-dialog")).to_be_visible()
        expect(self.page.locator("#decimer-endpoint")).to_be_visible()
        self.page.locator("#decimer-file").set_input_files({
            "name": "structure.png",
            "mimeType": "image/png",
            "buffer": b"\x89PNG\r\n\x1a\nfake",
        })
        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()
        row_check = self.page.locator("#decimer-dialog").get_by_role("checkbox", name="Page 1 · Structure 1")
        expect(row_check).to_be_visible()
        row_check.check()
        expect(self.page.locator("#decimer-apply")).to_be_enabled()
        expect(self.page.locator("#decimer-apply")).to_contain_text("Search")
        self.page.locator("#decimer-apply").click()
        expect(self.page.locator("#decimer-dialog")).to_be_hidden()
        self.assertIn("c1ccccc1", self.page.locator("#search-query-smiles").input_value())

    def test_command_palette_resolves_studio_and_decimer_on_search_panel(self):
        self.page.locator("#tab-btn-search").click()
        self.page.evaluate(
            """() => {
              window.__clickedIds = [];
              for (const id of ['btn-studio-search', 'btn-decimer-search', 'btn-studio-encode', 'btn-decimer-encode']) {
                document.getElementById(id).addEventListener('click', (e) => {
                  e.stopImmediatePropagation();
                  window.__clickedIds.push(id);
                }, true);
              }
            }"""
        )

        # Even starting in library mode, Command Palette resolves Studio & DECIMER to Search buttons and switches to new mode
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_be_visible()
        self.page.locator("#command-palette-input").fill("studio")
        self.page.locator("#cmd-wf-studio").click()
        expect(self.page.locator("#search-query-new-wrap")).to_be_visible()

        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_be_visible()
        self.page.locator("#command-palette-input").fill("decimer")
        self.page.locator("#cmd-wf-decimer").click()

        self.assertEqual(
            self.page.evaluate("() => window.__clickedIds"),
            ["btn-studio-search", "btn-decimer-search"],
        )

    def test_batch_preflight_invalid_duplicates_over_limit_and_partial_submit(self):
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()

        # Single-query uses /api/inspect, not /api/preflight
        self.search_result = {
            "ok": True,
            "batch": False,
            "library": "demo_lib",
            "library_size": 20,
            "query_is_new": True,
            "query_label": "CCO",
            "returned": 1,
            "top_score": 0.95,
            "output_csv_name": "single_out.csv",
            "hits": [{"rank": 1, "index": 0, "name": "LibMol0", "smiles": "CCO", "score": 0.95}],
        }
        self.page.locator("#search-query-smiles").fill("CCO")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-results")).to_be_visible()
        self.assertEqual(len(self.inspect_payloads), 1)
        self.assertEqual(len(self.preflight_payloads), 0)

        # Multi-query with invalid + duplicate triggers /api/preflight and displays both warnings in #search-rec-card
        def custom_preflight(payload):
            smiles = payload.get("smiles") or []
            invalid = sum(1 for s in smiles if s.startswith("BAD"))
            eligible = len(smiles) - invalid
            valid_list = [s for s in smiles if not s.startswith("BAD")]
            unique_parents = len(set(valid_list))
            return {
                "total_rows": len(smiles),
                "evaluated_rows": len(smiles),
                "sampled": False,
                "eligible_count": eligible,
                "unique_parents": unique_parents,
                "salt_collision_groups": 1 if unique_parents < eligible else 0,
                "salt_collision_rows": eligible - unique_parents,
            }

        self.preflight_handler = custom_preflight
        self.page.locator("#search-query-smiles").fill("Q1,CCO\nQ2,CCO\nQ3,BAD_SMI")
        expect(self.page.locator("#search-rec-card")).to_be_visible()
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("2 / 3 passed; 1 invalid")
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("1 duplicate query input")

        # Partial invalid (>= 1 eligible) allows submission with warning toast
        self.search_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 20,
            "query_is_new": True,
            "query_count": 3,
            "returned": 1,
            "top_score": 0.91,
            "output_csv_name": "batch_out.csv",
            "queries": [
                {"query_index": 0, "query_name": "Q1", "query_smiles": "CCO", "ok": True, "top_score": 0.91, "hits": [{"rank": 1, "index": 0, "name": "LibMol0", "smiles": "CCO", "score": 0.91}]},
                {"query_index": 1, "query_name": "Q2", "query_smiles": "CCO", "ok": True, "top_score": None, "hits": []},
                {"query_index": 2, "query_name": "Q3", "query_smiles": "BAD_SMI", "ok": False, "error": "invalid_smiles", "hits": []},
            ],
        }
        prev_search_count = len(self.search_payloads)
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-query-strip")).to_contain_text("3 Query Molecules")
        self.assertEqual(len(self.search_payloads), prev_search_count + 1)

        # 0 eligible blocks submission
        self.page.locator("#search-query-smiles").fill("BAD1\nBAD2")
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("All batch query molecules failed")
        prev_search_count = len(self.search_payloads)
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#global-toast")).to_contain_text("All batch query molecules failed")
        self.assertEqual(len(self.search_payloads), prev_search_count)

        # > 50 queries shows limit warning and blocks submission
        over_limit_text = "\n".join(f"M{i},CCO" for i in range(51))
        self.page.locator("#search-query-smiles").fill(over_limit_text)
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("exceeding the batch limit of 50")
        prev_search_count = len(self.search_payloads)
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#global-toast")).to_contain_text("exceeding the batch limit of 50")
        self.assertEqual(len(self.search_payloads), prev_search_count)

    def test_batch_hits_dedup_bridge_meta_handoff_copy_and_provenance_csv(self):
        self._install_clipboard_spy()
        self.search_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 20,
            "query_is_new": True,
            "query_count": 2,
            "returned": 4,
            "top_score": 0.94,
            "output_csv_name": "batch_hits.csv",
            "queries": [
                {
                    "query_index": 0,
                    "query_name": "QueryA",
                    "query_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "query_label": "QueryA",
                    "ok": True,
                    "top_score": 0.85,
                    "hits": [
                        {"rank": 1, "index": 8, "name": "HitUniqueA", "smiles": "CCC", "score": 0.85},
                        {"rank": 2, "index": 5, "name": "SharedLow", "smiles": "CCO", "score": 0.72},
                    ],
                },
                {
                    "query_index": 1,
                    "query_name": "QueryB",
                    "query_smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                    "query_label": "QueryB",
                    "ok": True,
                    "top_score": 0.94,
                    "hits": [
                        {"rank": 1, "index": 5, "name": "SharedHigh", "smiles": "CCO", "score": 0.94},
                        {"rank": 2, "index": 12, "name": "HitUniqueB", "smiles": "CCCC", "score": 0.80},
                    ],
                },
            ],
        }
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("QueryA,CC(=O)Oc1ccccc1C(=O)O\nQueryB,Cn1cnc2c1c(=O)n(C)c(=O)n2C")
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("Batch preflight: 2 / 2")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-bridge-bar")).to_be_visible()

        # Bridge meta shows total selected and unique count when duplicates exist
        expect(self.page.locator("#search-bridge-meta")).to_have_text("4 of 4 hit(s) selected (3 unique)")

        # Copy SMILES deduplicates and notifies user
        self.page.locator("#btn-search-copy-smiles").click()
        self.assertEqual(self.page.evaluate("() => window.__copiedTexts")[-1], "CCC\nCCO\nCCCC")
        expect(self.page.locator("#global-toast")).to_contain_text("Copied 3 unique SMILES (removed 1 duplicate(s))")

        # Export selected CSV includes query provenance columns for batch results
        fname, rows = self._click_and_read_csv("#btn-search-export-csv")
        self.assertEqual(fname, "batch_hits_selected.csv")
        self.assertEqual(
            rows[0],
            ["query_index", "query_name", "query_smiles", "rank", "index", "name", "smiles", "score"],
        )
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[1][:4], ["0", "QueryA", "CC(=O)Oc1ccccc1C(=O)O", "1"])
        self.assertEqual(rows[3][:4], ["1", "QueryB", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "1"])

        # Send to Predict deduplicates, keeping highest-scoring occurrence ("SharedHigh" over "SharedLow")
        self.page.locator("#btn-search-to-predict").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        self.assertEqual(
            self.page.locator("#pred-smiles-input").input_value(),
            "HitUniqueA,CCC\nSharedHigh,CCO\nHitUniqueB,CCCC",
        )
        expect(self.page.locator("#global-toast")).to_contain_text("removed 1 duplicate hit(s)")

        # Return to Search, uncheck one duplicate -> bridge meta drops "(X unique)" suffix
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-hit-grid .search-hit-check").nth(1).uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("3 of 4 hit(s) selected")

    def test_batch_search_svg_by_index_dedup_fallback_and_legacy_reopen(self):
        shared_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="170" height="110"><circle data-mol="shared5" cx="50" cy="50" r="20"/></svg>'
        unique_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="170" height="110"><rect data-mol="unique8" x="10" y="10" width="40" height="40"/></svg>'
        legacy_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="170" height="110"><polygon data-mol="legacy1" points="10,10 50,10 30,45"/></svg>'

        dedup_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 200,
            "query_is_new": True,
            "query_count": 2,
            "returned": 4,
            "top_score": 0.95,
            "svg_cap": 36,
            "svg_rendered_count": 2,
            "svg_by_index": {
                "5": shared_svg,
                "8": unique_svg,
            },
            "output_csv_name": "batch_dedup.csv",
            "queries": [
                {
                    "query_index": 0,
                    "query_name": "QueryA",
                    "query_smiles": "CCO",
                    "query_label": "QueryA",
                    "query_svg": None,
                    "ok": True,
                    "top_score": 0.95,
                    "hits": [
                        {"rank": 1, "index": 8, "name": "UniqueHit", "smiles": "CCC", "score": 0.95},
                        {"rank": 2, "index": 5, "name": "SharedHit", "smiles": "CCO", "score": 0.88},
                    ],
                },
                {
                    "query_index": 1,
                    "query_name": "QueryB",
                    "query_smiles": "CCCC",
                    "query_label": "QueryB",
                    "query_svg": None,
                    "ok": True,
                    "top_score": 0.91,
                    "hits": [
                        {"rank": 1, "index": 5, "name": "SharedHit", "smiles": "CCO", "score": 0.91},
                        {"rank": 2, "index": 99, "name": "BeyondCapHit", "smiles": "CCCCC", "score": 0.70},
                    ],
                },
            ],
        }
        legacy_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 200,
            "query_is_new": True,
            "query_count": 1,
            "returned": 1,
            "top_score": 0.93,
            "output_csv_name": "batch_legacy.csv",
            "queries": [
                {
                    "query_index": 0,
                    "query_name": "LegacyQ",
                    "query_smiles": "CCO",
                    "query_label": "LegacyQ",
                    "query_svg": legacy_svg,
                    "ok": True,
                    "top_score": 0.93,
                    "hits": [
                        {"rank": 1, "index": 1, "name": "LegacyInlineHit", "smiles": "CCO", "score": 0.93, "svg": legacy_svg},
                    ],
                },
            ],
        }

        self.search_result = dedup_result
        self.history_records = [
            {
                "job_id": "hist_dedup",
                "kind": "search",
                "status": "done",
                "label": "Batch dedup",
                "created_at": 1700000001,
                "finished_at": 1700000002,
                "duration_sec": 1.0,
                "has_result": True,
                "params": {"库": "demo_lib", "Top-K": 2},
                "summary": {},
            },
            {
                "job_id": "hist_legacy",
                "kind": "search",
                "status": "done",
                "label": "Batch legacy",
                "created_at": 1700000000,
                "finished_at": 1700000001,
                "duration_sec": 1.0,
                "has_result": True,
                "params": {"库": "demo_lib", "Top-K": 1},
                "summary": {},
            },
        ]
        self.history_results = {
            "hist_dedup": dedup_result,
            "hist_legacy": legacy_result,
        }

        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("QueryA,CCO\nQueryB,CCCC")
        self.page.locator("#btn-run-search").click()

        # Shared library molecule index=5 renders its 2D SVG on both QueryA and QueryB cards.
        expect(self.page.locator('#search-hit-grid svg circle[data-mol="shared5"]')).to_have_count(2)
        expect(self.page.locator('#search-hit-grid svg rect[data-mol="unique8"]')).to_have_count(1)
        # Hit beyond cap (index=99) falls back to the existing t("search.not_rendered") plate.
        cards = self.page.locator("#search-hit-grid .hit-card")
        expect(cards).to_have_count(4)
        expect(cards.nth(3).locator(".paper-plate")).to_contain_text("(not rendered)")

        # Reopen legacy inline-SVG batch sidecar from history tab
        self.page.locator("#tab-btn-history").click()
        self.page.locator('.history-item[data-id="hist_legacy"] summary').click()
        self.page.locator('[data-view-result="hist_legacy"]').click()
        expect(self.page.locator('#search-hit-grid svg polygon[data-mol="legacy1"]')).to_have_count(2)

        # Reopen deduplicated batch sidecar from history tab
        self.page.locator("#tab-btn-history").click()
        self.page.locator('.history-item[data-id="hist_dedup"] summary').click()
        self.page.locator('[data-view-result="hist_dedup"]').click()
        expect(self.page.locator('#search-hit-grid svg circle[data-mol="shared5"]')).to_have_count(2)
        expect(self.page.locator("#search-hit-grid .hit-card").nth(3).locator(".paper-plate")).to_contain_text(
            "(not rendered)"
        )

    def test_search_clean_queries_and_undo_restores_exact_input(self):
        def custom_preflight(payload):
            smiles = payload.get("smiles") or []
            ineligible_indices = [i for i, s in enumerate(smiles) if s.startswith("BAD")]
            seen = set()
            dedup_indices = []
            for i, s in enumerate(smiles):
                if s.startswith("BAD"):
                    continue
                parent = s.split(".")[0]
                if parent not in seen:
                    seen.add(parent)
                    dedup_indices.append(i)
            eligible = len(smiles) - len(ineligible_indices)
            unique_parents = len(dedup_indices)
            res = {
                "total_rows": len(smiles),
                "evaluated_rows": len(smiles),
                "sampled": False,
                "eligible_count": eligible,
                "unique_parents": unique_parents,
                "salt_collision_groups": 1 if unique_parents < eligible else 0,
                "salt_collision_rows": eligible - unique_parents,
            }
            if payload.get("include_indices") or payload.get("include_groups"):
                res["dedup_indices"] = dedup_indices
                res["ineligible_indices"] = ineligible_indices
            return res

        self.preflight_handler = custom_preflight
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()

        noisy_text = "Q1,CCO\nQ2,CCO.Cl\nQ3,BAD_SMI\nQ4,c1ccccc1"
        self.page.locator("#search-query-smiles").fill(noisy_text)
        expect(self.page.locator("#search-rec-card")).to_be_visible()
        expect(self.page.locator("#search-clean-bar")).to_be_visible()
        expect(self.page.locator("#btn-clean-search-queries")).to_be_visible()

        self.preflight_payloads.clear()
        self.page.locator("#btn-clean-search-queries").click()

        expect(self.page.locator("#search-query-smiles")).to_have_value("Q1,CCO\nQ4,c1ccccc1")
        expect(self.page.locator("#search-query-count")).to_contain_text("2 query molecules")
        expect(self.page.locator("#search-clean-undo-bar")).to_be_visible()
        expect(self.page.locator("#btn-undo-search-clean")).to_be_visible()

        # Verify clean request sent include_indices=True, include_groups=False, and full_audit=True
        clean_reqs = [
            p for p in self.preflight_payloads
            if p.get("include_indices") is True and p.get("include_groups") is False and p.get("full_audit") is True
        ]
        self.assertGreaterEqual(len(clean_reqs), 1)
        # Verify post-clean preflight refreshed summary
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("Batch preflight: 2 / 2")

        # Click Undo -> restores exact previous textarea and refreshes preflight warnings
        self.page.locator("#btn-undo-search-clean").click()
        expect(self.page.locator("#search-query-smiles")).to_have_value(noisy_text)
        expect(self.page.locator("#search-clean-undo-bar")).to_be_hidden()
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("3 / 4 passed; 1 invalid")
        expect(self.page.locator("#search-rec-bullets")).to_contain_text("1 duplicate query input")

    def test_large_batch_pagination_and_collapsible_groups_bound_dom(self):
        svg_stub = "<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20'><circle cx='10' cy='10' r='5'/></svg>"
        queries = []
        for q_idx in range(50):
            hits = [
                {
                    "rank": r + 1,
                    "index": q_idx * 200 + r,
                    "name": f"Q{q_idx}_Hit{r}",
                    "smiles": f"C{'C' * (r % 5)}",
                    "score": round(0.99 - r * 0.001, 4),
                    "svg": svg_stub,
                }
                for r in range(200)
            ]
            queries.append({
                "query_index": q_idx,
                "query_name": f"Query_{q_idx + 1}",
                "query_smiles": "CCO",
                "query_label": f"Query_{q_idx + 1}",
                "query_svg": svg_stub,
                "ok": True,
                "top_score": 0.99,
                "hits": hits,
            })
        self.search_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 10000,
            "query_is_new": True,
            "query_count": 50,
            "returned": 10000,
            "top_score": 0.99,
            "output_csv_name": "large_batch.csv",
            "queries": queries,
        }
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("Q1,CCO\nQ2,CCC")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-triage-bar")).to_be_visible()
        expect(self.page.locator("#search-pagination")).to_be_visible()

        # Initial render mounts only 1 page (24 cards) out of 10,000 total hits
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 1 /")
        search_calls_after_run = len(self.search_payloads)

        # Navigate to page 2 -> still bounded to 24 cards
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 2 /")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        expect(self.page.locator("#search-hit-grid .hit-name").first).to_have_text("Q0_Hit24")

        # Return to page 1 and change page size to 12
        self.page.locator("#btn-search-page-prev").click()
        self.page.locator("#search-page-size").select_option("12")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(12)

        # Collapse Query 0 -> 0 hit cards and 0 SVGs mounted inside collapsed group; Query 1's hits appear
        q0_group = self.page.locator('.search-batch-group[data-query-idx="0"]')
        q0_group.locator("[data-query-toggle]").click()
        expect(q0_group).to_have_class("search-batch-group is-collapsed")
        expect(q0_group.locator(".hit-card")).to_have_count(0)
        expect(q0_group.locator("svg")).to_have_count(0)
        expect(self.page.locator('.search-batch-group[data-query-idx="1"] .hit-card')).to_have_count(11)

        # Expand Query 0 again -> Query 0 hits mount back
        q0_group.locator("[data-query-toggle]").click()
        expect(q0_group.locator(".hit-card")).to_have_count(12)

        # No extra /api/search requests were made
        self.assertEqual(len(self.search_payloads), search_calls_after_run)

    def test_batch_triage_filters_per_query_selection_and_union_view(self):
        self._install_clipboard_spy()
        self.search_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 20,
            "query_is_new": True,
            "query_count": 4,
            "returned": 4,
            "top_score": 0.94,
            "output_csv_name": "triage_hits.csv",
            "queries": [
                {
                    "query_index": 0,
                    "query_name": "QueryA",
                    "query_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "query_label": "QueryA",
                    "ok": True,
                    "top_score": 0.85,
                    "hits": [
                        {"rank": 1, "index": 8, "name": "AlphaUnique", "smiles": "CCC", "score": 0.85},
                        {"rank": 2, "index": 5, "name": "SharedMol", "smiles": "CCO", "score": 0.72},
                    ],
                },
                {
                    "query_index": 1,
                    "query_name": "QueryB",
                    "query_smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                    "query_label": "QueryB",
                    "ok": True,
                    "top_score": 0.94,
                    "hits": [
                        {"rank": 1, "index": 5, "name": "SharedMolBest", "smiles": "CCO", "score": 0.94},
                        {"rank": 2, "index": 12, "name": "BetaUnique", "smiles": "CCCC", "score": 0.60},
                    ],
                },
                {
                    "query_index": 2,
                    "query_name": "QueryEmpty",
                    "query_smiles": "c1ccccc1",
                    "query_label": "QueryEmpty",
                    "ok": True,
                    "top_score": None,
                    "hits": [],
                },
                {
                    "query_index": 3,
                    "query_name": "QueryFailed",
                    "query_smiles": "INVALID",
                    "query_label": "QueryFailed",
                    "ok": False,
                    "error": "invalid_smiles",
                    "hits": [],
                },
            ],
        }
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("QueryA,CCO\nQueryB,CCC")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-triage-bar")).to_be_visible()
        search_calls_after_run = len(self.search_payloads)

        # Status filters
        self.page.locator("#search-filter-status").select_option("failed")
        expect(self.page.locator(".search-batch-group")).to_have_count(1)
        expect(self.page.locator('.search-batch-group[data-query-idx="3"]')).to_be_visible()

        self.page.locator("#search-filter-status").select_option("empty")
        expect(self.page.locator(".search-batch-group")).to_have_count(1)
        expect(self.page.locator('.search-batch-group[data-query-idx="2"]')).to_be_visible()

        self.page.locator("#search-filter-status").select_option("matched")
        expect(self.page.locator(".search-batch-group")).to_have_count(2)

        # Min score filter (>= 0.80 -> AlphaUnique 0.85 and SharedMolBest 0.94)
        self.page.locator("#search-triage-min-score").fill("0.80")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(2)
        self.page.locator("#search-triage-min-score").fill("")

        # Text filter by name / SMILES
        self.page.locator("#search-triage-query").fill("BetaUnique")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(1)
        expect(self.page.locator("#search-hit-grid .hit-name")).to_have_text("BetaUnique")
        self.page.locator("#search-triage-query").fill("")
        self.page.locator("#search-filter-status").select_option("all")

        # Per-query Clear and Select all on QueryA
        q0 = self.page.locator('.search-batch-group[data-query-idx="0"]')
        q0.locator('[data-query-action="clear"]').click()
        expect(q0.locator(".search-batch-sel-meta")).to_have_text("0/2 selected")
        expect(self.page.locator("#search-bridge-meta")).to_have_text("2 of 4 hit(s) selected")

        q0.locator('[data-query-action="select-all"]').click()
        expect(q0.locator(".search-batch-sel-meta")).to_have_text("2/2 selected")
        expect(self.page.locator("#search-bridge-meta")).to_have_text("4 of 4 hit(s) selected (3 unique)")

        # Switch to Deduplicated union view: 3 unique hits ranked by highest score descending
        self.page.locator("#search-view-union").click()
        expect(self.page.locator("#search-view-union")).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(3)
        union_names = self.page.locator("#search-hit-grid .hit-name").all_text_contents()
        self.assertEqual(union_names, ["SharedMolBest", "AlphaUnique", "BetaUnique"])
        expect(self.page.locator("#search-hit-grid .hit-union-badge").first).to_have_text("2 query match(es)")

        # Uncheck SharedMolBest in union view -> removes both underlying occurrences from selection
        self.page.locator("#search-hit-grid .search-hit-check").first.uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_have_text("2 of 4 hit(s) selected")

        # Copy SMILES and Send to Predict pass only the 2 selected unique molecules
        self.page.locator("#btn-search-copy-smiles").click()
        self.assertEqual(self.page.evaluate("() => window.__copiedTexts")[-1], "CCC\nCCCC")

        self.page.locator("#btn-search-to-predict").click()
        expect(self.page.locator("#panel-train")).to_have_class("tab-panel active")
        self.assertEqual(
            self.page.locator("#pred-smiles-input").input_value(),
            "AlphaUnique,CCC\nBetaUnique,CCCC",
        )

        # Return to Search and switch back to Grouped view -> selection state preserved
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-view-grouped").click()
        expect(self.page.locator('.search-batch-group[data-query-idx="0"] .search-batch-sel-meta')).to_have_text("1/2 selected")
        expect(self.page.locator('.search-batch-group[data-query-idx="1"] .search-batch-sel-meta')).to_have_text("1/2 selected")

        # Zero extra /api/search calls throughout triage
        self.assertEqual(len(self.search_payloads), search_calls_after_run)

    def test_batch_triage_cached_union_and_grouped_pagination_and_selection_counters(self):
        queries = []
        for q_idx in range(5):
            hits = [
                {
                    "rank": r + 1,
                    "index": (q_idx * 10 + r) % 40,
                    "name": f"Mol_{(q_idx * 10 + r) % 40:02d}",
                    "smiles": f"C{'C' * (((q_idx * 10 + r) % 6) + 1)}O",
                    "score": round(0.99 - r * 0.01 - q_idx * 0.001, 4),
                }
                for r in range(20)
            ]
            queries.append({
                "query_index": q_idx,
                "query_name": f"Query_{q_idx + 1}",
                "query_smiles": "CCO",
                "query_label": f"Query_{q_idx + 1}",
                "ok": True,
                "top_score": round(0.99 - q_idx * 0.001, 4),
                "hits": hits,
            })
        self.search_result = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 1000,
            "query_is_new": True,
            "query_count": 5,
            "returned": 100,
            "top_score": 0.99,
            "output_csv_name": "cached_triage.csv",
            "queries": queries,
        }

        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("Q1,CCO\nQ2,CCC")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-triage-bar")).to_be_visible()

        # Grouped view pagination (100 hits -> 5 pages of 24)
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 1 / 5")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        q0_group = self.page.locator('.search-batch-group[data-query-idx="0"]')
        expect(q0_group.locator(".search-batch-sel-meta")).to_have_text("20/20 selected")

        # Single checkbox toggle and per-query clear/select-all update group selection counters
        q0_group.locator(".search-hit-check").first.uncheck()
        expect(q0_group.locator(".search-batch-sel-meta")).to_have_text("19/20 selected")
        q0_group.locator('[data-query-action="clear"]').click()
        expect(q0_group.locator(".search-batch-sel-meta")).to_have_text("0/20 selected")
        q0_group.locator('[data-query-action="select-all"]').click()
        expect(q0_group.locator(".search-batch-sel-meta")).to_have_text("20/20 selected")

        # Grouped page turn to Page 2 and back
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 2 / 5")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        self.page.locator("#btn-search-page-prev").click()
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 1 / 5")

        # Switch to Union view (40 unique molecules -> 2 pages: 24 + 16)
        self.page.locator("#search-view-union").click()
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 1 / 2")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        page1_first = self.page.locator("#search-hit-grid .hit-name").first.text_content()

        # Union page turn to Page 2 (16 cards) and back to Page 1 (same top hit)
        self.page.locator("#btn-search-page-next").click()
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 2 / 2")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(16)
        self.page.locator("#btn-search-page-prev").click()
        expect(self.page.locator("#search-page-info")).to_contain_text("Page 1 / 2")
        expect(self.page.locator("#search-hit-grid .hit-name").first).to_have_text(page1_first)

        # Checkbox toggle in union mode updates bridge meta cleanly without group elements
        self.page.locator("#search-hit-grid .search-hit-check").first.uncheck()
        expect(self.page.locator("#search-bridge-meta")).to_contain_text("of 100 hit(s) selected")

    def test_batch_triage_debounced_filter_typing_change_flush_and_cache_invalidation(self):
        svg_a = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><circle data-batch="A" cx="10" cy="10" r="5"/></svg>'
        svg_b = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect data-batch="B" x="2" y="2" width="16" height="16"/></svg>'

        batch_a = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 500,
            "query_is_new": True,
            "query_count": 3,
            "returned": 60,
            "top_score": 0.99,
            "svg_by_index": {"1": svg_a},
            "output_csv_name": "batch_a.csv",
            "queries": [
                {
                    "query_index": q_idx,
                    "query_name": f"BatchA_Q{q_idx}",
                    "query_smiles": "CCO",
                    "query_label": f"BatchA_Q{q_idx}",
                    "ok": True,
                    "top_score": 0.99,
                    "hits": [
                        {
                            "rank": r + 1,
                            "index": 1 if (q_idx == 0 and r == 0) else q_idx * 20 + r + 10,
                            "name": "TargetAlpha" if (q_idx == 0 and r == 0) else f"BatchA_Hit_{q_idx}_{r}",
                            "smiles": "CCO",
                            "score": round(0.99 - r * 0.02, 4),
                        }
                        for r in range(20)
                    ],
                }
                for q_idx in range(3)
            ],
        }
        batch_b = {
            "ok": True,
            "batch": True,
            "library": "demo_lib",
            "library_size": 500,
            "query_is_new": True,
            "query_count": 2,
            "returned": 30,
            "top_score": 0.95,
            "svg_by_index": {"2": svg_b},
            "output_csv_name": "batch_b.csv",
            "queries": [
                {
                    "query_index": q_idx,
                    "query_name": f"BatchB_Q{q_idx}",
                    "query_smiles": "CCC",
                    "query_label": f"BatchB_Q{q_idx}",
                    "ok": True,
                    "top_score": 0.95,
                    "hits": [
                        {
                            "rank": r + 1,
                            "index": 2 if (q_idx == 0 and r == 0) else q_idx * 15 + r + 100,
                            "name": "FreshBeta" if (q_idx == 0 and r == 0) else f"BatchB_Hit_{q_idx}_{r}",
                            "smiles": "CCC",
                            "score": round(0.95 - r * 0.02, 4),
                        }
                        for r in range(15)
                    ],
                }
                for q_idx in range(2)
            ],
        }

        self.search_result = batch_a
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("Q1,CCO\nQ2,CCC")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        expect(self.page.locator('#search-hit-grid svg circle[data-batch="A"]')).to_have_count(1)

        # Track DOM mutations on #search-hit-grid to verify rapid typing debounces to a single render
        self.page.evaluate(
            """() => {
              window.__gridRenders = 0;
              const grid = document.getElementById('search-hit-grid');
              window.__gridObserver = new MutationObserver(() => { window.__gridRenders += 1; });
              window.__gridObserver.observe(grid, { childList: true });
            }"""
        )

        # Simulate a burst of rapid input events for "TargetAlpha"
        sync_card_count = self.page.evaluate(
            """() => {
              const input = document.getElementById('search-triage-query');
              const word = 'TargetAlpha';
              for (let i = 1; i <= word.length; i++) {
                input.value = word.slice(0, i);
                input.dispatchEvent(new Event('input', { bubbles: true }));
              }
              return document.querySelectorAll('#search-hit-grid .hit-card').length;
            }"""
        )
        # Debounced: grid has not re-rendered synchronously during the burst
        self.assertEqual(sync_card_count, 24)
        self.assertEqual(self.page.locator("#search-triage-query").input_value(), "TargetAlpha")

        # After the 150 ms debounce window, exactly one filtered render runs
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(1)
        expect(self.page.locator("#search-hit-grid .hit-name")).to_have_text("TargetAlpha")
        self.assertEqual(self.page.evaluate("() => window.__gridRenders"), 1)

        # Clear query and verify `change` flushes min-score immediately without waiting for debounce
        self.page.evaluate(
            """() => {
              const qInput = document.getElementById('search-triage-query');
              qInput.value = '';
              qInput.dispatchEvent(new Event('change', { bubbles: true }));
            }"""
        )
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)

        flushed_count = self.page.evaluate(
            """() => {
              const minInput = document.getElementById('search-triage-min-score');
              minInput.value = '0.98';
              minInput.dispatchEvent(new Event('input', { bubbles: true }));
              minInput.dispatchEvent(new Event('change', { bubbles: true }));
              return document.querySelectorAll('#search-hit-grid .hit-card').length;
            }"""
        )
        self.assertEqual(flushed_count, 3)

        # Trigger a pending debounced filter input, then immediately load a new search result (batch_b)
        self.search_result = batch_b
        self.page.evaluate(
            """() => {
              const qInput = document.getElementById('search-triage-query');
              qInput.value = 'NonExistentStaleFilter';
              qInput.dispatchEvent(new Event('input', { bubbles: true }));
            }"""
        )
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-hit-grid .hit-name").first).to_have_text("FreshBeta")
        expect(self.page.locator('#search-hit-grid svg rect[data-batch="B"]')).to_have_count(1)
        expect(self.page.locator('#search-hit-grid svg circle[data-batch="A"]')).to_have_count(0)

        # Wait past the 150 ms debounce window to ensure the stale timer was canceled and cache invalidated
        self.page.wait_for_timeout(250)
        expect(self.page.locator("#search-triage-query")).to_have_value("")
        expect(self.page.locator("#search-hit-grid .hit-card")).to_have_count(24)
        expect(self.page.locator("#search-hit-grid .hit-name").first).to_have_text("FreshBeta")


if __name__ == "__main__":
    unittest.main()
