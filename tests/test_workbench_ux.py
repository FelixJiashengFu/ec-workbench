"""Static & syntax guards for reactive CSV auto-apply, unified uploads, shortcuts, and persistence."""

from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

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

    def test_deferred_single_pass_json_snapshot_and_train_dedup_guards(self):
        # No legacy recursive deep-clone helper or TextEncoder.encode allocation
        self.assertNotIn("function sanitizeSnapshotValue(", self.app_js)
        utf8_match = re.search(r"function utf8ByteLength\(str\)\s*\{(.*?)\n  \}", self.app_js, flags=re.S)
        self.assertIsNotNone(utf8_match, "utf8ByteLength helper not found")
        self.assertNotIn("TextEncoder", utf8_match.group(1))
        self.assertNotIn(".encode(", utf8_match.group(1))

        # Single-pass sanitizing serializer + JSON string record format + legacy decode
        self.assertIn("function serializeSnapshot(", self.app_js)
        self.assertIn('encoding: "json", json: serialized', self.app_js)
        self.assertIn("function decodeSnapshotRecord(", self.app_js)
        self.assertIn('record.encoding === "json"', self.app_js)
        self.assertIn('"data" in record', self.app_js)

        # Deferred coalesced scheduling via requestIdleCallback with setTimeout fallback + pagehide flush
        self.assertIn("requestIdleCallback", self.app_js)
        self.assertIn("function flushPendingSnapshots(", self.app_js)
        self.assertIn("flushPendingSnapshots();", self.app_js)
        save_match = re.search(r"function saveSnapshot\(key, value\)\s*\{(.*?)\n  \}", self.app_js, flags=re.S)
        self.assertIsNotNone(save_match, "saveSnapshot function not found")
        save_body = save_match.group(1)
        self.assertIn("schedulePendingSnapshotFlush()", save_body)
        self.assertNotIn("JSON.stringify", save_body)
        self.assertNotIn("serializeSnapshot(", save_body)

        # Train dataset deduplication & hydration reconstruction
        self.assertIn("function buildTrainDatasetFromCsv(", self.app_js)
        train_snap_match = re.search(
            r"function saveTrainDatasetSnapshot\(\)\s*\{(.*?)\n  \}", self.app_js, flags=re.S
        )
        self.assertIsNotNone(train_snap_match, "saveTrainDatasetSnapshot not found")
        self.assertIn("if (!canDeriveFromCsv)", train_snap_match.group(1))
        self.assertIn("payload.trainDataset = state.trainDataset;", train_snap_match.group(1))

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

    def test_workspace_aware_command_palette_wiring(self):
        self.assertIn("function getActivePrimaryRunButton(focusEl)", self.app_js)
        self.assertIn("primaryRunButton: null", self.app_js)
        self.assertIn("CMD_ASSET_GROUP_LIMIT =", self.app_js)
        for cmd_id in (
            "cmd-wf-encode",
            "cmd-wf-search",
            "cmd-wf-cluster",
            "cmd-wf-scaffold",
            "cmd-wf-train",
            "cmd-wf-predict",
            "cmd-wf-egmof-gen",
            "cmd-wf-egmof-cif",
            "cmd-wf-egmof-linkers",
            "cmd-wf-wavelens-calc",
            "cmd-wf-wavelens-mode-single",
            "cmd-wf-wavelens-mode-split",
            "cmd-wf-wavelens-mode-diff",
            "cmd-wf-wavelens-mode-slice",
            "cmd-wf-wavelens-mode-map",
            "cmd-preset-wavelens-",
            "cmd-wf-apply-advisor",
            "cmd-wf-studio",
            "cmd-wf-decimer",
            "cmd-wf-cancel-job-",
            "cmd-wf-cancel-chain",
        ):
            self.assertIn(cmd_id, self.app_js, f"missing command id {cmd_id} in app.js")
        self.assertIn('case "panel-wavelens":', self.app_js)
        self.assertIn('"panel-wavelens": ["quantum"]', self.app_js)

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
        for js_file in (APP_JS, STATIC / "decimer.js", STATIC / "focus.js", STATIC / "studio.js", STATIC / "studio-viewer.js", STATIC / "i18n.js", STATIC / "theme.js"):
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
        expect(self.page.locator('#sys-libraries-tbody button[data-library="drugs_lib"][data-handoff="search"]')).to_be_visible()
        expect(self.page.locator('#sys-libraries-tbody button[data-library="drugs_lib"][data-handoff="cluster"]')).to_be_visible()
        self.assertEqual(self.page.locator('#sys-libraries-tbody button[data-library="orphan"]').count(), 0)
        self.assertEqual(self.page.locator('#sys-libraries-tbody button[data-library]').count(), 2)

        # The separate outputs list is for downloads, not library actions.
        expect(self.page.locator('#sys-outputs-tbody a[download]').first).to_be_visible()
        self.assertEqual(self.page.locator('#sys-outputs-tbody button[data-library]').count(), 0)

        # Clicking "Use in Predict" switches to panel-train and selects esol_rf
        model_btn.click()
        expect(self.page.locator("#panel-train")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#pred-model-select")).to_have_value("esol_rf")
        expect(self.page.locator("#pred-smiles-input")).to_be_focused()

        # Clicking Search hands off drugs_lib to panel-search
        self.page.locator("#tab-btn-system").click()
        self.page.locator('#sys-libraries-tbody button[data-library="drugs_lib"][data-handoff="search"]').click()
        expect(self.page.locator("#panel-search")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#search-library")).to_have_value("drugs_lib")

        # Clicking Cluster hands off drugs_lib to panel-cluster
        self.page.locator("#tab-btn-system").click()
        self.page.locator('#sys-libraries-tbody button[data-library="drugs_lib"][data-handoff="cluster"]').click()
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
        expect(self.page.locator('#a11y-alert-announcer[role="alert"]')).to_contain_text("bad.png")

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

    def test_command_palette_preserves_subpanel_focus_for_predict_and_egmof(self):
        # 1) panel-train: focus inside #card-predict -> Ctrl+K runs #btn-run-predict, never #btn-run-train
        self.page.locator("#tab-btn-train").click()
        self.page.evaluate("""() => {
          window.__clicked = [];
          for (const id of ['btn-run-train', 'btn-run-predict']) {
            const btn = document.getElementById(id);
            btn.disabled = false;
            btn.addEventListener('click', (e) => {
              e.stopImmediatePropagation();
              window.__clicked.push(id);
            }, true);
          }
        }""")

        self.page.locator("#pred-smiles-input").focus()
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#cmd-act-run")).to_contain_text("Run Prediction")
        self.page.locator("#cmd-act-run").click()
        expect(self.page.locator("#command-palette")).not_to_have_attribute("open", "")
        self.assertEqual(self.page.evaluate("() => window.__clicked"), ["btn-run-predict"])

        # Focus outside #card-predict -> Ctrl+K runs #btn-run-train
        self.page.locator("#tr-model-name").focus()
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#cmd-act-run")).to_contain_text("Start Training")
        self.page.locator("#cmd-act-run").click()
        self.assertEqual(self.page.evaluate("() => window.__clicked"), ["btn-run-predict", "btn-run-train"])

        # Backdrop click restores focus to pre-open element
        self.page.locator("#pred-smiles-input").focus()
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_have_attribute("open", "")
        self.page.evaluate("""() => {
          const dlg = document.getElementById('command-palette');
          dlg.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
        }""")
        expect(self.page.locator("#command-palette")).not_to_have_attribute("open", "")
        expect(self.page.locator("#pred-smiles-input")).to_be_focused()

        # 2) panel-egmof: focus inside #egmof-mof-results, #egmof-mof-input, #card-egmof-linkers
        with self.page.expect_response(lambda r: urlsplit(r.url).path == "/api/egmof/status"):
            self.page.locator("#tab-btn-egmof").click()
        self.page.evaluate("""() => {
          window.__egClicked = [];
          for (const id of ['btn-run-egmof-gen', 'btn-extract-linkers', 'btn-egmof-build-cif']) {
            const btn = document.getElementById(id);
            btn.disabled = false;
            btn.addEventListener('click', (e) => {
              e.stopImmediatePropagation();
              window.__egClicked.push(id);
            }, true);
          }
          document.getElementById('egmof-mof-results').classList.remove('hidden');
        }""")

        for focus_sel, expected_label in (
            ("#egmof-cif-opt", "Build Selected MOFs"),
            ("#egmof-mof-input", "Extract & Validate Linkers"),
            ("#egmof-cap-mode", "Extract & Validate Linkers"),
            ("#egmof-target", "Generate MOFs"),
        ):
            self.page.locator(focus_sel).focus()
            self.page.keyboard.press("Control+k")
            expect(self.page.locator("#cmd-act-run")).to_contain_text(expected_label)
            self.page.locator("#cmd-act-run").click()

        self.assertEqual(
            self.page.evaluate("() => window.__egClicked"),
            [
                "btn-egmof-build-cif",
                "btn-extract-linkers",
                "btn-extract-linkers",
                "btn-run-egmof-gen",
            ],
        )

    def test_command_palette_workflow_actions_and_cancel_en_zh(self):
        # When idle, Cancel Active Job and hidden Advisor card are omitted
        self.page.keyboard.press("Control+k")
        self.assertEqual(self.page.locator("#cmd-wf-apply-advisor").count(), 0)
        self.assertEqual(self.page.locator("#cmd-wf-cancel-chain").count(), 0)
        self.assertEqual(self.page.locator('[id^="cmd-wf-cancel-job-"]').count(), 0)
        expect(self.page.locator("#cmd-wf-train")).to_be_visible()
        expect(self.page.locator("#cmd-wf-predict")).to_be_visible()
        expect(self.page.locator("#cmd-wf-studio")).to_be_visible()
        expect(self.page.locator("#cmd-wf-decimer")).to_be_visible()
        self.page.keyboard.press("Escape")

        # Show Advisor card and Workflow Chain banner, intercept clicks
        self.page.evaluate("""() => {
          window.__wfClicked = [];
          document.getElementById('encode-rec-card').classList.remove('hidden');
          document.getElementById('workflow-chain-banner').classList.remove('hidden');
          for (const id of ['btn-apply-encode-rec', 'btn-cancel-chain', 'btn-studio-encode', 'btn-decimer-encode']) {
            const btn = document.getElementById(id);
            btn.addEventListener('click', (e) => {
              e.stopImmediatePropagation();
              window.__wfClicked.push(id);
            }, true);
          }
        }""")

        for query, cmd_id in (
            ("Advisor", "#cmd-wf-apply-advisor"),
            ("Cancel", "#cmd-wf-cancel-chain"),
            ("Studio", "#cmd-wf-studio"),
            ("DECIMER", "#cmd-wf-decimer"),
        ):
            self.page.keyboard.press("Control+k")
            self.page.locator("#command-palette-input").fill(query)
            expect(self.page.locator(cmd_id)).to_be_visible()
            self.page.locator(cmd_id).click()

        self.assertEqual(
            self.page.evaluate("() => window.__wfClicked"),
            ["btn-apply-encode-rec", "btn-cancel-chain", "btn-studio-encode", "btn-decimer-encode"],
        )

        # Switch to Chinese UI and verify Chinese search terms surface actions
        self.page.locator("#btn-lang-toggle").click()
        self.page.evaluate("() => document.getElementById('encode-rec-card').classList.remove('hidden')")
        self.page.keyboard.press("Control+k")
        for zh_query, cmd_id in (
            ("预测", "#cmd-wf-predict"),
            ("训练", "#cmd-wf-train"),
            ("智能推荐", "#cmd-wf-apply-advisor"),
            ("分子工作室", "#cmd-wf-studio"),
            ("识别", "#cmd-wf-decimer"),
        ):
            self.page.locator("#command-palette-input").fill(zh_query)
            expect(self.page.locator(cmd_id)).to_be_visible()
        self.page.keyboard.press("Escape")

    def test_command_palette_dynamic_workspace_assets_and_capping(self):
        # Set up a page with rich cached models (8), libraries, presets, and history
        page = self.context.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        api_requests = []
        cancelled_jobs = []

        models = [
            {
                "name": f"model_{i:02d}",
                "filename": f"model_{i:02d}.joblib",
                "task_type": "regression",
                "engine": "windows",
                "metrics": {"R2": 0.8 + i * 0.01},
            }
            for i in range(1, 9)
        ]

        def rich_route(route):
            path = urlsplit(route.request.url).path
            if path.startswith("/api/"):
                api_requests.append(path)
            if path == "/":
                return route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return route.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "torch": "2.4.0", "cuda": False, "model_loaded": False},
                    "ram": {"avail_gb": 8, "total_gb": 16, "pct": 50},
                    "models": models,
                    "outputs": [],
                })
            if path == "/api/libraries":
                return route.fulfill(json={
                    "libraries": [
                        {"stem": "drugs_lib", "usable": True, "rows": 12, "dim": 2048, "shape": [12, 2048]},
                        {"stem": "broken_lib", "usable": False, "rows": 0, "dim": 0, "shape": [0, 0]},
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
            if path == "/api/presets":
                return route.fulfill(json={
                    "encode_presets": {
                        "classic_drugs": {
                            "label": "Classic Drugs",
                            "items": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                        }
                    },
                    "train_demo_esol": [
                        {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": -1.66},
                    ],
                    "scaffold_preset": [
                        {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                    ],
                })
            if path == "/api/history":
                return route.fulfill(json={
                    "stats": {"total": 1, "by_status": {"done": 1}, "by_kind": {"encode": 1}, "total_runtime_sec": 2.5},
                    "records": [
                        {
                            "job_id": "hist_encode_01",
                            "kind": "encode",
                            "status": "done",
                            "finished_text": "2026-12-14 10:00",
                            "duration_sec": 2.5,
                            "replay": {
                                "engine": "windows",
                                "save_prefix": "replayed_prefix",
                                "num_conformers": 10,
                                "smiles": ["CC(=O)Oc1ccccc1C(=O)O"],
                                "names": ["Aspirin"],
                            },
                        }
                    ],
                })
            if path == "/api/queue":
                return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/encode":
                return route.fulfill(json={"job_id": "job_enc_99", "status": "running"})
            if path == "/api/jobs/job_enc_99":
                return route.fulfill(json={"job_id": "job_enc_99", "kind": "encode", "status": "running", "logs": [], "progress": {"percent": 25}})
            if path == "/api/jobs/job_enc_99/cancel":
                cancelled_jobs.append("job_enc_99")
                return route.fulfill(json={"ok": True, "status": "cancelling"})
            if path in ("/api/inspect", "/api/preflight"):
                return route.fulfill(json={"summary": {"total": 1, "eligible": 1}, "items": [], "warnings": []})
            return route.fulfill(json={})

        page.route("http://workbench.test/**", rich_route)
        page.goto("http://workbench.test/")
        expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Populate libraries & history caches via tabs once
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/libraries"):
            page.locator("#tab-btn-search").click()
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            page.locator("#tab-btn-history").click()

        # Typing in Ctrl+K must not trigger any network requests
        api_requests.clear()
        page.keyboard.press("Control+k")
        # 8 models cached -> capped at 6 in default view
        self.assertEqual(page.locator('[id^="cmd-model-"]').count(), 6)
        # Unusable library omitted, usable library shown
        expect(page.locator("#command-palette-list")).to_contain_text("drugs_lib")
        expect(page.locator("#command-palette-list")).not_to_contain_text("broken_lib")
        # Searching for 8th model finds it beyond the cap
        page.locator("#command-palette-input").fill("model_08")
        expect(page.locator("#command-palette-list")).to_contain_text("model_08")
        self.assertEqual(api_requests, [])

        # Select model_08 -> switches to panel-train and selects model_08 in Predict
        page.locator('#command-palette-list .command-palette-item', has_text="model_08").click()
        expect(page.locator("#panel-train")).to_have_class(re.compile(r"\bactive\b"))
        expect(page.locator("#pred-model-select")).to_have_value("model_08")

        # Select drugs_lib -> switches to panel-search and selects drugs_lib
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("drugs_lib")
        page.locator('#command-palette-list .command-palette-item', has_text="drugs_lib").click()
        expect(page.locator("#panel-search")).to_have_class(re.compile(r"\bactive\b"))
        expect(page.locator("#search-library")).to_have_value("drugs_lib")

        # Select ESOL preset -> switches to panel-train and loads ESOL demo
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("ESOL")
        page.locator('#command-palette-list .command-palette-item', has_text="ESOL").click()
        expect(page.locator("#panel-train")).to_have_class(re.compile(r"\bactive\b"))
        expect(page.locator("#tr-model-name")).to_have_value("esol_solubility_model")

        # Select recent history run -> replays without autoRun into panel-encode
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("replayed_prefix")
        page.locator('#command-palette-list .command-palette-item', has_text="replayed_prefix").click()
        expect(page.locator("#panel-encode")).to_have_class(re.compile(r"\bactive\b"))
        expect(page.locator("#enc-prefix")).to_have_value("replayed_prefix")

        # Start an active encode job -> Cancel Active Job appears in Ctrl+K and cancels the job
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/encode"):
            page.locator("#btn-run-encode").click()
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("Cancel active job")
        expect(page.locator("#cmd-wf-cancel-job-0")).to_be_visible()
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/jobs/job_enc_99/cancel"):
            page.locator("#cmd-wf-cancel-job-0").click()
        self.assertEqual(cancelled_jobs, ["job_enc_99"])

        self.assertEqual(errors, [])
        page.close()

    def test_command_palette_fresh_session_hydration_and_warm_cache(self):
        page = self.context.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        api_requests = []
        history_queries = []

        def fresh_route(route):
            parsed = urlsplit(route.request.url)
            path = parsed.path
            if path.startswith("/api/"):
                api_requests.append(path)
            if path == "/":
                return route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return route.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "torch": "2.4.0", "cuda": False, "model_loaded": False},
                    "ram": {"avail_gb": 8, "total_gb": 16, "pct": 50},
                    "models": [],
                    "outputs": [],
                })
            if path == "/api/presets":
                return route.fulfill(json={"encode_presets": {}, "train_demo_esol": [], "scaffold_preset": []})
            if path == "/api/queue":
                return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/libraries":
                return route.fulfill(json={
                    "libraries": [
                        {"stem": "drugs_lib", "usable": True, "rows": 12, "dim": 2048, "shape": [12, 2048]},
                        {"stem": "broken_lib", "usable": False, "rows": 0, "dim": 0, "shape": [0, 0]},
                    ],
                    "usable_count": 1,
                })
            if path == "/api/history":
                history_queries.append(parse_qs(parsed.query))
                return route.fulfill(json={
                    "stats": {"total": 1, "by_status": {"done": 1}, "by_kind": {"encode": 1}, "total_runtime_sec": 1.5},
                    "total": 1,
                    "offset": 0,
                    "limit": 50,
                    "records": [
                        {
                            "job_id": "hist_fresh_01",
                            "kind": "encode",
                            "status": "done",
                            "finished_text": "2026-12-18 10:00",
                            "duration_sec": 1.5,
                            "has_replay": True,
                            "params": {"save_prefix": "fresh_session_run"},
                        }
                    ],
                })
            return route.fulfill(json={})

        page.route("http://workbench.test/**", fresh_route)
        page.goto("http://workbench.test/")
        expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Never visit Search or History tabs; press Ctrl+K directly on a fresh session
        api_requests.clear()
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette")).to_be_visible()
        expect(page.locator("#command-palette-list")).to_contain_text("drugs_lib")
        expect(page.locator("#command-palette-list")).not_to_contain_text("broken_lib")
        expect(page.locator("#command-palette-list")).to_contain_text("fresh_session_run")
        self.assertEqual(api_requests.count("/api/libraries"), 1)
        self.assertEqual(api_requests.count("/api/history"), 1)
        self.assertEqual(history_queries[-1].get("offset"), ["0"])
        self.assertNotIn("status", history_queries[-1])
        self.assertNotIn("kind", history_queries[-1])
        self.assertNotIn("q", history_queries[-1])

        # Close and reopen when warm -> zero network requests on open or typing
        page.keyboard.press("Escape")
        api_requests.clear()
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("fresh_session_run")
        expect(page.locator("#command-palette-list")).to_contain_text("fresh_session_run")
        self.assertEqual(api_requests, [])

        self.assertEqual(errors, [])
        page.close()

    def test_command_palette_isolated_from_history_tab_filters_and_pagination(self):
        page = self.context.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        done_record = {
            "job_id": "hist_done_01",
            "kind": "encode",
            "status": "done",
            "finished_text": "2026-12-18 11:00",
            "duration_sec": 2.0,
            "has_replay": True,
            "params": {"save_prefix": "unfiltered_done_run"},
        }
        page2_record = {
            "job_id": "hist_old_51",
            "kind": "encode",
            "status": "done",
            "finished_text": "2026-12-10 09:00",
            "duration_sec": 1.0,
            "has_replay": True,
            "params": {"save_prefix": "page2_older_run"},
        }

        def history_route(route):
            parsed = urlsplit(route.request.url)
            path = parsed.path
            if path == "/":
                return route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return route.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "torch": "2.4.0", "cuda": False, "model_loaded": False},
                    "ram": {"avail_gb": 8, "total_gb": 16, "pct": 50},
                    "models": [],
                    "outputs": [],
                })
            if path == "/api/presets":
                return route.fulfill(json={"encode_presets": {}, "train_demo_esol": [], "scaffold_preset": []})
            if path == "/api/queue":
                return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/libraries":
                return route.fulfill(json={"libraries": [], "usable_count": 0})
            if path == "/api/history":
                qs = parse_qs(parsed.query)
                status = (qs.get("status") or [""])[0]
                offset = int((qs.get("offset") or ["0"])[0])
                stats = {"total": 60, "by_status": {"done": 60}, "by_kind": {"encode": 60}, "total_runtime_sec": 10.0}
                if status == "error":
                    return route.fulfill(json={"stats": stats, "total": 0, "offset": 0, "limit": 50, "records": []})
                if offset >= 50:
                    return route.fulfill(json={"stats": stats, "total": 60, "offset": offset, "limit": 50, "records": [page2_record]})
                return route.fulfill(json={"stats": stats, "total": 60, "offset": 0, "limit": 50, "records": [done_record]})
            return route.fulfill(json={})

        page.route("http://workbench.test/**", history_route)
        page.goto("http://workbench.test/")
        expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Open History tab (unfiltered page 1)
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            page.locator("#tab-btn-history").click()
        expect(page.locator("#history-list")).to_contain_text("unfiltered_done_run")

        # Navigate to page 2 (offset=50)
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            page.locator("#btn-history-next").click()
        expect(page.locator("#history-list")).to_contain_text("page2_older_run")

        # Open Ctrl+K -> palette still shows unfiltered recent run, History tab stays on page 2
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-list")).to_contain_text("unfiltered_done_run")
        page.keyboard.press("Escape")
        expect(page.locator("#history-list")).to_contain_text("page2_older_run")

        # Apply restrictive status=error filter -> History tab becomes empty
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            page.locator("#history-status").select_option("error")
        expect(page.locator("#history-list .empty-state")).to_be_visible()

        # Open Ctrl+K -> palette still shows unfiltered recent run and preserves History filter
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-list")).to_contain_text("unfiltered_done_run")
        page.keyboard.press("Escape")
        expect(page.locator("#history-status")).to_have_value("error")

        self.assertEqual(errors, [])
        page.close()

    def test_command_palette_refreshes_after_job_completion_and_history_delete(self):
        page = self.context.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        backend_state = {
            "libraries": [
                {"stem": "initial_lib", "usable": True, "rows": 5, "dim": 2048, "shape": [5, 2048]},
            ],
            "history": [
                {
                    "job_id": "hist_init_01",
                    "kind": "encode",
                    "status": "done",
                    "finished_text": "2026-12-18 09:00",
                    "duration_sec": 1.0,
                    "has_replay": True,
                    "params": {"save_prefix": "initial_run"},
                }
            ],
        }

        def lifecycle_route(route):
            parsed = urlsplit(route.request.url)
            path = parsed.path
            method = route.request.method
            if path == "/":
                return route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return route.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "torch": "2.4.0", "cuda": False, "model_loaded": False},
                    "ram": {"avail_gb": 8, "total_gb": 16, "pct": 50},
                    "models": [],
                    "outputs": [],
                })
            if path == "/api/presets":
                return route.fulfill(json={"encode_presets": {}, "train_demo_esol": [], "scaffold_preset": []})
            if path == "/api/queue":
                return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/libraries":
                return route.fulfill(json={"libraries": list(backend_state["libraries"]), "usable_count": len(backend_state["libraries"])})
            if path == "/api/history":
                qs = parse_qs(parsed.query)
                status = (qs.get("status") or [""])[0]
                recs = [r for r in backend_state["history"] if not status or r["status"] == status]
                return route.fulfill(json={
                    "stats": {"total": len(backend_state["history"]), "by_status": {"done": len(backend_state["history"])}, "by_kind": {"encode": len(backend_state["history"])}, "total_runtime_sec": 2.0},
                    "total": len(recs),
                    "offset": 0,
                    "limit": 50,
                    "records": recs,
                })
            if path == "/api/history/hist_new_02" and method == "DELETE":
                backend_state["history"] = [r for r in backend_state["history"] if r["job_id"] != "hist_new_02"]
                return route.fulfill(json={"ok": True})
            if path == "/api/encode":
                # Simulate the encode job completing and adding a new library + history record
                backend_state["libraries"].append(
                    {"stem": "post_job_lib", "usable": True, "rows": 8, "dim": 2048, "shape": [8, 2048]}
                )
                backend_state["history"].insert(0, {
                    "job_id": "hist_new_02",
                    "kind": "encode",
                    "status": "done",
                    "finished_text": "2026-12-18 12:00",
                    "duration_sec": 1.2,
                    "has_replay": True,
                    "params": {"save_prefix": "post_job_run"},
                })
                return route.fulfill(json={"job_id": "job_enc_done_1", "status": "running"})
            if path == "/api/jobs/job_enc_done_1":
                return route.fulfill(json={
                    "job_id": "job_enc_done_1",
                    "kind": "encode",
                    "status": "done",
                    "logs": ["done"],
                    "progress": {"percent": 100},
                    "result": {
                        "n_molecules": 1,
                        "embedding_dim": 2048,
                        "npy_file": "post_job_lib.npy",
                        "csv_file": "post_job_lib.csv",
                        "elapsed_sec": 1.2,
                        "molecules": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "ok": True}],
                    },
                })
            if path in ("/api/inspect", "/api/preflight"):
                return route.fulfill(json={"summary": {"total": 1, "eligible": 1}, "items": [], "warnings": []})
            return route.fulfill(json={})

        page.route("http://workbench.test/**", lifecycle_route)
        page.goto("http://workbench.test/")
        expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Warm command palette caches on initial open
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-list")).to_contain_text("initial_lib")
        expect(page.locator("#command-palette-list")).to_contain_text("initial_run")
        page.keyboard.press("Escape")

        # Run encode job on Encode tab and wait for completion without visiting Search or History
        page.locator("#encode-smiles-input").fill("Aspirin\tCC(=O)Oc1ccccc1C(=O)O")
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/jobs/job_enc_done_1"):
            page.locator("#btn-run-encode").click()
        expect(page.locator("#encode-status-badge")).to_have_class(re.compile(r"\bbadge-ok\b"))

        # Reopen Ctrl+K -> stale flags trigger background refresh surfacing new library & run
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-list")).to_contain_text("post_job_lib")
        expect(page.locator("#command-palette-list")).to_contain_text("post_job_run")
        page.keyboard.press("Escape")

        # Visit History tab, apply a filter (so loadHistory won't directly overwrite paletteHistory),
        # delete hist_new_02, and verify Ctrl+K refreshes and removes post_job_run
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            page.locator("#tab-btn-history").click()
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history"):
            page.locator("#history-status").select_option("done")
        page.locator(".history-item summary").first.click()
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/history/hist_new_02"):
            page.locator('[data-del="hist_new_02"]').click()

        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-list")).to_contain_text("initial_run")
        expect(page.locator("#command-palette-list")).not_to_contain_text("post_job_run")
        page.keyboard.press("Escape")

        self.assertEqual(errors, [])
        page.close()

    def test_command_palette_incremental_arrow_key_selection(self):
        page = self.context.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        def simple_route(route):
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
                    "models": [],
                    "outputs": [],
                })
            if path == "/api/presets":
                return route.fulfill(json={"encode_presets": {}, "train_demo_esol": [], "scaffold_preset": []})
            if path == "/api/queue":
                return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/libraries":
                return route.fulfill(json={"libraries": [], "usable_count": 0})
            if path == "/api/history":
                return route.fulfill(json={"stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0}, "total": 0, "offset": 0, "limit": 50, "records": []})
            return route.fulfill(json={})

        page.route("http://workbench.test/**", simple_route)
        page.goto("http://workbench.test/")
        expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Open palette once so background hydration settles, then test arrow-key selection
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette-list .command-palette-item").first).to_be_visible()
        page.keyboard.press("Escape")

        page.keyboard.press("Control+k")
        expect(page.locator('#command-palette-list [data-cmd-idx="0"]')).to_have_attribute("aria-selected", "true")

        # Install MutationObserver for childList and save node references
        page.evaluate("""() => {
            const list = document.getElementById('command-palette-list');
            window.__cmdChildListMutations = 0;
            window.__cmdSavedNodes = [
                list.querySelector('[data-cmd-idx="0"]'),
                list.querySelector('[data-cmd-idx="1"]'),
                list.querySelector('[data-cmd-idx="2"]'),
            ];
            window.__cmdObserver = new MutationObserver((records) => {
                for (const rec of records) {
                    if (rec.type === 'childList') window.__cmdChildListMutations += 1;
                }
            });
            window.__cmdObserver.observe(list, { childList: true, subtree: true });
        }""")

        # Press ArrowDown twice, then ArrowUp once
        page.keyboard.press("ArrowDown")
        item1_id = page.locator('#command-palette-list [data-cmd-idx="1"]').get_attribute("id")
        expect(page.locator("#command-palette-input")).to_have_attribute("aria-activedescendant", item1_id)
        expect(page.locator('#command-palette-list [data-cmd-idx="0"]')).to_have_attribute("aria-selected", "false")
        expect(page.locator('#command-palette-list [data-cmd-idx="1"]')).to_have_attribute("aria-selected", "true")

        page.keyboard.press("ArrowDown")
        item2_id = page.locator('#command-palette-list [data-cmd-idx="2"]').get_attribute("id")
        expect(page.locator("#command-palette-input")).to_have_attribute("aria-activedescendant", item2_id)
        expect(page.locator('#command-palette-list [data-cmd-idx="1"]')).to_have_attribute("aria-selected", "false")
        expect(page.locator('#command-palette-list [data-cmd-idx="2"]')).to_have_attribute("aria-selected", "true")

        page.keyboard.press("ArrowUp")
        expect(page.locator("#command-palette-input")).to_have_attribute("aria-activedescendant", item1_id)
        expect(page.locator('#command-palette-list [data-cmd-idx="2"]')).to_have_attribute("aria-selected", "false")
        expect(page.locator('#command-palette-list [data-cmd-idx="1"]')).to_have_attribute("aria-selected", "true")

        # Verify zero childList mutations and identical DOM node references
        dom_check = page.evaluate("""() => {
            window.__cmdObserver.disconnect();
            const list = document.getElementById('command-palette-list');
            return {
                childListMutations: window.__cmdChildListMutations,
                sameNode0: window.__cmdSavedNodes[0] === list.querySelector('[data-cmd-idx="0"]'),
                sameNode1: window.__cmdSavedNodes[1] === list.querySelector('[data-cmd-idx="1"]'),
                sameNode2: window.__cmdSavedNodes[2] === list.querySelector('[data-cmd-idx="2"]'),
                activeCount: list.querySelectorAll('.command-palette-item.is-active').length,
            };
        }""")
        self.assertEqual(dom_check["childListMutations"], 0)
        self.assertTrue(dom_check["sameNode0"])
        self.assertTrue(dom_check["sameNode1"])
        self.assertTrue(dom_check["sameNode2"])
        self.assertEqual(dom_check["activeCount"], 1)

        page.keyboard.press("Escape")
        self.assertEqual(errors, [])
        page.close()

    def test_wavelens_command_bridge_ctrl_enter_presets_cancel_and_history(self):
        page = self.context.new_page()
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        cancelled_ids = []
        history_requests = []
        queue_state = {
            "running": None,
            "queued": [],
            "background": [],
            "total": 0,
            "active_total": 0,
        }

        def bridge_route(route):
            parsed = urlsplit(route.request.url)
            path = parsed.path
            if path == "/":
                return route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return route.fulfill(json={
                    "workbench_version": "0.6.0",
                    "windows": {"zao": "0.1.0", "torch": "2.4.0", "cuda": False, "model_loaded": False},
                    "ram": {"avail_gb": 8, "total_gb": 16, "pct": 50},
                    "models": [],
                    "outputs": [],
                })
            if path == "/api/presets":
                return route.fulfill(json={
                    "encode_presets": {
                        "classic_drugs": {"label": "Classic Drugs", "items": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}]}
                    },
                    "train_demo_esol": [{"name": "Water", "smiles": "O", "target": -1.0}],
                    "scaffold_preset": [{"name": "Benzene", "smiles": "c1ccccc1"}],
                })
            if path == "/api/queue":
                return route.fulfill(json=queue_state)
            if path == "/api/quantum/status":
                return route.fulfill(json={
                    "configured": True,
                    "methods": ["HF", "PBE0", "B3LYP"],
                    "bases": ["sto-3g", "6-31g*", "def2-svp"],
                    "max_atoms": 40,
                    "max_electrons": 256,
                    "timeout": 300,
                })
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = path.split("/")[3]
                cancelled_ids.append(job_id)
                if queue_state["running"] and queue_state["running"]["job_id"] == job_id:
                    queue_state["running"] = None
                queue_state["queued"] = [j for j in queue_state["queued"] if j["job_id"] != job_id]
                queue_state["total"] = (1 if queue_state["running"] else 0) + len(queue_state["queued"])
                queue_state["active_total"] = queue_state["total"]
                return route.fulfill(json={"ok": True, "job_id": job_id})
            if path == "/api/libraries":
                return route.fulfill(json={"libraries": [], "usable_count": 0})
            if path == "/api/history":
                history_requests.append(parsed.query)
                return route.fulfill(json={
                    "stats": {"total": 1, "by_status": {"done": 1}, "by_kind": {"quantum": 1}, "total_runtime_sec": 4.2},
                    "total": 1,
                    "offset": 0,
                    "limit": 50,
                    "records": [
                        {
                            "job_id": "qhist-aspirin-01",
                            "kind": "quantum",
                            "status": "done",
                            "finished_text": "12:34",
                            "has_replay": True,
                            "params": {
                                "name": "Aspirin",
                                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                                "method": "B3LYP",
                                "basis": "6-31g*",
                            },
                            "summary": {
                                "model": "RKS",
                                "method": "B3LYP",
                                "basis": "6-31g*",
                            },
                        }
                    ],
                })
            return route.fulfill(json={})

        page.route("http://127.0.0.1:18765/**", bridge_route)
        page.goto("http://127.0.0.1:18765/")
        expect(page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Switch to English for deterministic assertions
        page.locator("#btn-lang-toggle").click()

        # Verify WaveLens iframe has NOT been booted yet
        self.assertIsNone(page.locator("#wavelens-frame").get_attribute("src"))

        # 1. Open Command Palette: verify cross-panel workflows, WaveLens workflows, and all 5 bundled examples
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette")).to_have_attribute("open", "")
        for cmd_id in (
            "#cmd-wf-encode",
            "#cmd-wf-search",
            "#cmd-wf-cluster",
            "#cmd-wf-scaffold",
            "#cmd-wf-wavelens-calc",
            "#cmd-wf-wavelens-mode-single",
            "#cmd-wf-wavelens-mode-split",
            "#cmd-wf-wavelens-mode-diff",
            "#cmd-wf-wavelens-mode-slice",
            "#cmd-wf-wavelens-mode-map",
            "#cmd-preset-wavelens-butadiene",
            "#cmd-preset-wavelens-formaldehyde",
            "#cmd-preset-wavelens-pyridine",
            "#cmd-preset-wavelens-water",
            "#cmd-preset-wavelens-oxygen",
        ):
            expect(page.locator(cmd_id)).to_be_visible()

        # 2. Verify projected quantum history label & search by molecule name, SMILES, method, basis
        expect(page.locator("#cmd-history-0")).to_contain_text("Aspirin")
        expect(page.locator("#cmd-history-0")).to_contain_text("B3LYP/6-31g*")
        self.assertTrue(any("include_replay=false" in q for q in history_requests))
        for query in ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "B3LYP", "6-31g*"):
            page.locator("#command-palette-input").fill(query)
            expect(page.locator("#cmd-history-0")).to_be_visible()

        # 3. Load bundled Pyridine example via Command Palette BEFORE WaveLens iframe was opened
        page.locator("#command-palette-input").fill("Pyridine")
        page.locator("#cmd-preset-wavelens-pyridine").click()
        expect(page.locator("#panel-wavelens")).to_have_class(re.compile(r"\bactive\b"))
        wl = page.frame_locator("#wavelens-frame")
        expect(wl.locator("#formula")).to_contain_text("C₅H₅N", timeout=10000)

        # 4. Press Ctrl+Enter from host document on panel-wavelens -> opens WaveLens Calculate dialog
        page.locator("#tab-btn-wavelens").focus()
        page.keyboard.press("Control+Enter")
        expect(wl.locator("#dialog")).to_have_attribute("open", "")
        wl.locator("#dialog").evaluate("d => d.close()")
        expect(wl.locator("#dialog")).not_to_have_attribute("open", "")

        # 5. Press Ctrl+Enter from INSIDE the WaveLens iframe -> forwards wl-shortcut run & opens Calculate
        wl.locator("#system").focus()
        page.keyboard.press("Control+Enter")
        expect(wl.locator("#dialog")).to_have_attribute("open", "")
        wl.locator("#dialog").evaluate("d => d.close()")
        expect(wl.locator("#dialog")).not_to_have_attribute("open", "")

        # 6. Open Command Palette on WaveLens: primary run action + mode switch + cancel active quantum job
        page.keyboard.press("Control+k")
        expect(page.locator("#command-palette")).to_have_attribute("open", "")
        expect(page.locator("#cmd-act-run")).to_be_visible()
        expect(page.locator("#cmd-act-run")).to_contain_text("WaveLens")

        # Switch to Slice mode via Command Palette
        page.locator("#command-palette-input").fill("Slice")
        page.locator("#cmd-wf-wavelens-mode-slice").click()
        expect(wl.locator('[data-mode="slice"]')).to_have_attribute("aria-pressed", "true")

        # Simulate active running + queued PySCF jobs arriving via wl-queue
        queue_state["running"] = {
            "job_id": "qjob-running-1234",
            "kind": "quantum",
            "label": "WaveLens · B3LYP/6-31g* · 10 e⁻",
            "job_status": "running",
            "cancellable": True,
            "position": 0,
            "running_sec": 3.2,
            "progress": {"phase": "scf", "percent": 40},
        }
        queue_state["queued"] = [
            {
                "job_id": "qjob-queued-5678",
                "kind": "quantum",
                "label": "WaveLens · PBE0/def2-svp · 16 e⁻",
                "job_status": "queued",
                "cancellable": True,
                "position": 1,
                "waiting_sec": 1.5,
            }
        ]
        queue_state["total"] = 2
        queue_state["active_total"] = 2
        wl.locator("body").evaluate("() => parent.postMessage({ kind: 'wl-queue' }, location.origin)")
        expect(page.locator("#queue-pill-count")).to_have_text("+1")

        # Cancel running PySCF job from Command Palette
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("qjob-running-1234")
        expect(page.locator("#cmd-wf-cancel-job-0")).to_be_visible()
        with page.expect_response(lambda r: "/api/jobs/qjob-running-1234/cancel" in r.url):
            page.locator("#cmd-wf-cancel-job-0").click()
        self.assertIn("qjob-running-1234", cancelled_ids)

        # Verify queued quantum job still appears after running job is cancelled
        page.keyboard.press("Control+k")
        page.locator("#command-palette-input").fill("qjob-queued-5678")
        expect(page.locator("#cmd-wf-cancel-job-0")).to_be_visible()
        page.keyboard.press("Escape")

        self.assertEqual(errors, [])
        page.close()


if __name__ == "__main__":
    unittest.main()
