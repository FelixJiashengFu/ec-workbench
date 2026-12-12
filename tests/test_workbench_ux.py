"""Static & syntax guards for reactive CSV auto-apply, unified uploads, shortcuts, and persistence."""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
GLASS_CSS = STATIC / "glass.css"


class WorkbenchUxWiringTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")
        self.app_js = APP_JS.read_text(encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
