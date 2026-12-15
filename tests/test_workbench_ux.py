"""Static & syntax guards for reactive CSV auto-apply, unified uploads, shortcuts, and persistence."""

from __future__ import annotations

import re
import shutil
import subprocess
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
APP_JS = STATIC / "app.js"
STYLES_CSS = STATIC / "styles.css"
GLASS_CSS = STATIC / "glass.css"


class WorkbenchUxWiringTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")
        self.app_js = APP_JS.read_text(encoding="utf-8")
        self.styles_css = STYLES_CSS.read_text(encoding="utf-8")
        self.glass_css = GLASS_CSS.read_text(encoding="utf-8")

    def test_manual_csv_apply_buttons_removed(self):
        self.assertNotIn('id="btn-apply-encode-csv"', self.index)
        self.assertNotIn('id="btn-apply-train-csv"', self.index)
        self.assertNotIn("btn-apply-encode-csv", self.app_js)
        self.assertNotIn("btn-apply-train-csv", self.app_js)

    def test_predict_and_scaffold_have_file_upload_and_mappers(self):
        for el_id in (
            "pred-file-input",
            "pred-file-status",
            "pred-csv-mapper",
            "pred-csv-smiles-col",
            "pred-csv-name-col",
            "scaffold-file-input",
            "scaffold-file-status",
            "scaffold-csv-mapper",
            "scaffold-csv-smiles-col",
            "scaffold-csv-name-col",
        ):
            self.assertIn(f'id="{el_id}"', self.index, f"missing #{el_id} in index.html")

    def test_shared_helpers_and_reactive_train_wiring_exist(self):
        self.assertIn("function attachSmilesFileImport(", self.app_js)
        self.assertIn("function rebuildTrainDataset(", self.app_js)
        self.assertIn('id="tr-task-autodetect"', self.index)
        self.assertIn('$("tr-task-type").addEventListener("change"', self.app_js)
        self.assertIn('$("train-smiles-col").addEventListener("change"', self.app_js)
        self.assertIn('$("train-target-col").addEventListener("change"', self.app_js)

    def test_shortcuts_and_persistence_wiring_exist(self):
        self.assertIn('id="btn-shortcuts-help"', self.index)
        self.assertIn('id="shortcut-popover"', self.index)
        self.assertIn('id="session-save-status"', self.index)
        self.assertIn('STATE_STORAGE_KEY = "zao-workbench-state"', self.app_js)
        self.assertIn("MAX_TEXTAREA_BYTES = 200 * 1024", self.app_js)
        self.assertIn('SNAPSHOT_DB_NAME = "zao-workbench-snapshots"', self.app_js)
        self.assertIn("MAX_SNAPSHOT_BYTES = 10 * 1024 * 1024", self.app_js)
        self.assertIn("function syncTrainScoringOptions(", self.app_js)
        self.assertIn("async function hydrateSnapshots(", self.app_js)
        for control_id in (
            "pred-sort-select",
            "pred-filter-min",
            "pred-filter-max",
            "pred-filter-top-n",
            "pred-filter-exclude-nan",
            "egmof-target",
            "egmof-num-samples",
            "egmof-sampler",
            "egmof-steps",
            "egmof-topk",
            "egmof-wmse-target",
            "egmof-device",
            "egmof-seed",
            "egmof-timeout",
            "egmof-cif-opt",
            "egmof-cap-mode",
            "egmof-dedup",
            "egmof-only-eligible",
            "egmof-mof-input",
            "search-library",
            "search-query-index",
            "search-query-smiles",
            "cluster-library",
        ):
            self.assertIn(f'"{control_id}"', self.app_js, f"{control_id} missing from persisted IDs")
        self.assertIn('document.addEventListener("keydown"', self.app_js)

    def test_ten_tab_shortcuts_and_command_palette_wiring(self):
        match = re.search(r"const WORKFLOW_TAB_IDS = \[(.*?)\];", self.app_js, flags=re.S)
        self.assertIsNotNone(match, "WORKFLOW_TAB_IDS array not found in app.js")
        tab_ids = re.findall(r'"(tab-btn-[a-z]+)"', match.group(1))
        self.assertEqual(
            tab_ids,
            [
                "tab-btn-encode",
                "tab-btn-search",
                "tab-btn-cluster",
                "tab-btn-train",
                "tab-btn-scaffold",
                "tab-btn-egmof",
                "tab-btn-history",
                "tab-btn-theory",
                "tab-btn-system",
                "tab-btn-wavelens",
            ],
        )
        self.assertIn("/^[1-9]$/", self.app_js)
        self.assertIn("/^Digit[1-9]$/", self.app_js)
        self.assertIn('e.code === "Digit0"', self.app_js)
        self.assertIn('id="command-palette"', self.index)
        self.assertIn('id="command-palette-input"', self.index)
        self.assertIn('id="command-palette-list"', self.index)
        self.assertIn('data-i18n="shortcuts.command_palette"', self.index)
        self.assertIn("<kbd>1</kbd>–<kbd>9</kbd>", self.index)
        self.assertIn("function openCommandPalette(", self.app_js)
        self.assertIn("#command-palette", self.styles_css)
        self.assertIn("#command-palette", self.glass_css)

    def test_egmof_focus_aware_ctrl_enter_routing(self):
        self.assertIn('id="card-egmof-linkers"', self.index)
        self.assertIn('case "panel-egmof":', self.app_js)
        self.assertIn('$("btn-egmof-build-cif")', self.app_js)
        self.assertIn('$("btn-extract-linkers")', self.app_js)
        self.assertIn('$("btn-run-egmof-gen")', self.app_js)

    def test_system_table_handoff_buttons_and_delegates(self):
        self.assertIn("data-model-name=", self.app_js)
        self.assertIn("data-library=", self.app_js)
        self.assertIn('data-handoff="search"', self.app_js)
        self.assertIn('data-handoff="cluster"', self.app_js)
        self.assertIn('$("sys-models-tbody")?.addEventListener("click"', self.app_js)
        self.assertIn('$("sys-outputs-tbody")?.addEventListener("click"', self.app_js)
        self.assertIn('handoffToPanel("predict", { modelName, focusInput: true })', self.app_js)

    def test_file_dropzone_helper_and_five_inputs_wired(self):
        self.assertIn("function attachFileDropzone(", self.app_js)
        self.assertIn(".is-drag-over", self.styles_css)
        self.assertIn(".is-drag-over", self.glass_css)
        for input_id in (
            "encode-file-input",
            "train-file-input",
            "pred-file-input",
            "scaffold-file-input",
            "egmof-file-input",
        ):
            self.assertIn(f'id="{input_id}"', self.index)
        # attachSmilesFileImport covers encode, predict, scaffold; train & egmof bind directly
        self.assertIn("attachFileDropzone(labelEl, fileInput, handleSmilesFile)", self.app_js)
        self.assertIn("attachFileDropzone(textarea, fileInput, handleSmilesFile)", self.app_js)
        self.assertIn("attachFileDropzone(trainFileLabel, trainFileInput, handleTrainFile)", self.app_js)
        self.assertIn("attachFileDropzone(egmofFileLabel, egmofFileInput, handleEgmofFile)", self.app_js)
        self.assertIn('attachFileDropzone($("egmof-mof-input"), egmofFileInput, handleEgmofFile)', self.app_js)

    def test_primary_run_buttons_keep_kbd_hint_outside_data_i18n(self):
        for btn_id in ("btn-run-encode", "btn-run-train", "btn-run-predict", "btn-run-scaffold"):
            self.assertIn(f'id="{btn_id}"', self.index)
            self.assertNotIn(f'id="{btn_id}" data-i18n=', self.index)

    def test_js_files_pass_node_syntax_check(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        for js_file in (APP_JS, STATIC / "decimer.js", STATIC / "studio.js", STATIC / "studio-viewer.js", STATIC / "i18n.js", STATIC / "theme.js"):
            proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"syntax error in {js_file.name}:\n{proc.stderr}")


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class WorkbenchUxBrowserTests(unittest.TestCase):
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
        self.parse_csv_calls = 0
        self.egmof_parse_calls = 0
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
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path == "/api/system":
            return route.fulfill(json={
                "workbench_version": "0.6.0",
                "windows": {"zao": "0.1.0", "torch": "2.4.0", "cuda": False, "model_loaded": False},
                "ram": {"avail_gb": 8, "total_gb": 16, "pct": 50},
                "models": [
                    {
                        "name": "esol_rf",
                        "filename": "esol_rf.joblib",
                        "task_type": "regression",
                        "engine": "windows",
                        "metrics": {"R2": 0.91},
                    }
                ],
                "outputs": [
                    {"name": "drugs_lib.npy", "size_kb": 120, "mtime": "2026-12-12 12:00"},
                    {"name": "drugs_lib.csv", "size_kb": 12, "mtime": "2026-12-12 12:00"},
                    {"name": "orphan.npy", "size_kb": 64, "mtime": "2026-12-12 12:01"},
                    {"name": "standalone.csv", "size_kb": 8, "mtime": "2026-12-12 12:02"},
                    {"name": "mofs.zip", "size_kb": 40, "mtime": "2026-12-12 12:03"},
                ],
            })
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/libraries":
            return route.fulfill(json={
                "libraries": [
                    {"stem": "drugs_lib", "usable": True, "rows": 2, "dim": 1024, "shape": [2, 1024]},
                ],
                "usable_count": 1,
            })
        if path == "/api/libraries/drugs_lib/molecules":
            return route.fulfill(json={
                "molecules": [{"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "ok": True}],
                "total": 1,
                "offset": 0,
                "limit": 200,
            })
        if path in ("/api/presets", "/api/egmof/status"):
            return route.fulfill(json={})
        if path == "/api/queue":
            return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
        if path == "/api/history":
            return route.fulfill(json={"stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0}, "records": []})
        if path == "/api/inspect":
            return route.fulfill(json={"summary": {"total": 1, "eligible": 1}, "items": []})
        if path == "/api/parse-csv":
            self.parse_csv_calls += 1
            return route.fulfill(json={
                "columns": ["name", "smiles"],
                "smiles_col": "smiles",
                "target_candidates": [],
                "row_count": 1,
                "rows": [{"name": "DroppedMol", "smiles": "CCO"}],
            })
        if path == "/api/egmof/parse-mof-csv":
            self.egmof_parse_calls += 1
            return route.fulfill(json={"mofs": [{"filename": "pcu+N1+E1", "wmse": 0.1, "pred_value": 24.0}]})
        if path == "/api/egmof/extract-linkers":
            return route.fulfill(json={"linkers": [], "summary": {"mofs": 1, "unique_linkers": 0}})
        return route.fulfill(json={})

    def test_alt_1_to_9_and_command_palette_navigation(self):
        # Alt+6..9 reach the 4 previously unreachable panels
        for key, panel_id in (
            ("Alt+6", "panel-egmof"),
            ("Alt+7", "panel-history"),
            ("Alt+8", "panel-theory"),
            ("Alt+9", "panel-system"),
        ):
            self.page.keyboard.press(key)
            expect(self.page.locator(f"#{panel_id}")).to_have_class(re.compile(r"\bactive\b"))

        # Focus a button, open Ctrl+K palette, press Escape -> restores focus
        self.page.locator("#btn-refresh-system").focus()
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_have_attribute("open", "")
        expect(self.page.locator("#command-palette-input")).to_be_focused()
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#command-palette")).not_to_have_attribute("open", "")
        expect(self.page.locator("#btn-refresh-system")).to_be_focused()

        # Open palette, filter to "Scaffold", press Enter -> switches to panel-scaffold
        self.page.keyboard.press("Control+k")
        self.page.locator("#command-palette-input").fill("Scaffold")
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#command-palette")).not_to_have_attribute("open", "")
        expect(self.page.locator("#panel-scaffold")).to_have_class(re.compile(r"\bactive\b"))

    def test_egmof_ctrl_enter_routes_by_focus(self):
        self.page.locator("#tab-btn-egmof").click()
        # This fixture returns an unconfigured EGMOF. Let the lazy status
        # response finish disabling the controls before installing click spies.
        expect(self.page.locator("#btn-egmof-build-cif")).to_be_disabled()
        expect(self.page.locator("#btn-run-egmof-gen")).to_be_disabled()
        self.page.evaluate("""() => {
          window.__clicked = [];
          for (const id of ['btn-run-egmof-gen', 'btn-extract-linkers', 'btn-egmof-build-cif']) {
            const btn = document.getElementById(id);
            btn.disabled = false;
            btn.addEventListener('click', (e) => {
              e.stopImmediatePropagation();
              window.__clicked.push(id);
            }, true);
          }
          document.getElementById('egmof-mof-results').classList.remove('hidden');
        }""")

        # Focus inside generation parameter -> btn-run-egmof-gen
        self.page.locator("#egmof-target").focus()
        self.page.keyboard.press("Control+Enter")

        # Focus inside #egmof-mof-input -> btn-extract-linkers
        self.page.locator("#egmof-mof-input").focus()
        self.page.keyboard.press("Control+Enter")

        # Focus inside #card-egmof-linkers -> btn-extract-linkers
        self.page.locator("#egmof-cap-mode").focus()
        self.page.keyboard.press("Control+Enter")

        # Focus inside #egmof-mof-results -> btn-egmof-build-cif
        self.page.locator("#egmof-cif-opt").focus()
        self.page.keyboard.press("Control+Enter")

        clicked = self.page.evaluate("() => window.__clicked")
        self.assertEqual(
            clicked,
            [
                "btn-run-egmof-gen",
                "btn-extract-linkers",
                "btn-extract-linkers",
                "btn-egmof-build-cif",
            ],
        )

    def test_system_tables_render_handoffs_and_navigate(self):
        self.page.locator("#tab-btn-system").click()
        # Model row has "Use in Predict" button + download link
        model_btn = self.page.locator('#sys-models-tbody button[data-model-name="esol_rf"]')
        expect(model_btn).to_be_visible()

        # Paired drugs_lib.npy has Search & Cluster buttons; orphan.npy, standalone.csv, mofs.zip do not
        expect(self.page.locator('#sys-outputs-tbody button[data-library="drugs_lib"][data-handoff="search"]')).to_be_visible()
        expect(self.page.locator('#sys-outputs-tbody button[data-library="drugs_lib"][data-handoff="cluster"]')).to_be_visible()
        self.assertEqual(self.page.locator('#sys-outputs-tbody button[data-library="orphan"]').count(), 0)
        self.assertEqual(self.page.locator('#sys-outputs-tbody button[data-library]').count(), 2)

        # Clicking "Use in Predict" switches to panel-train and selects esol_rf
        model_btn.click()
        expect(self.page.locator("#panel-train")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#pred-model-select")).to_have_value("esol_rf")
        expect(self.page.locator("#pred-smiles-input")).to_be_focused()

        # Clicking Search hands off drugs_lib to panel-search
        self.page.locator("#tab-btn-system").click()
        self.page.locator('#sys-outputs-tbody button[data-library="drugs_lib"][data-handoff="search"]').click()
        expect(self.page.locator("#panel-search")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#search-library")).to_have_value("drugs_lib")

        # Clicking Cluster hands off drugs_lib to panel-cluster
        self.page.locator("#tab-btn-system").click()
        self.page.locator('#sys-outputs-tbody button[data-library="drugs_lib"][data-handoff="cluster"]').click()
        expect(self.page.locator("#panel-cluster")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#cluster-library")).to_have_value("drugs_lib")

    def test_file_dropzone_accepts_valid_and_rejects_unsupported_files(self):
        # Drop an unsupported .png onto #encode-smiles-input -> error toast, no API call
        self.page.evaluate("""() => {
          const dt = new DataTransfer();
          dt.items.add(new File(['png'], 'bad.png', { type: 'image/png' }));
          const ta = document.getElementById('encode-smiles-input');
          ta.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
          ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""")
        self.assertEqual(self.parse_csv_calls, 0)
        expect(self.page.locator('[role="alert"]')).to_contain_text("bad.png")

        # Drop a valid .csv onto #encode-smiles-input -> calls /api/parse-csv and populates textarea
        self.page.evaluate("""() => {
          const dt = new DataTransfer();
          dt.items.add(new File(['name,smiles\\nDroppedMol,CCO\\n'], 'mols.csv', { type: 'text/csv' }));
          const ta = document.getElementById('encode-smiles-input');
          ta.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
          ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""")
        expect(self.page.locator("#encode-smiles-input")).to_have_value("DroppedMol,CCO")
        self.assertEqual(self.parse_csv_calls, 1)


if __name__ == "__main__":
    unittest.main()
