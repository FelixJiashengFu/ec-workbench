"""Static and syntax regression guards for frontend pending-action & race guards."""

from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
APP_JS = STATIC / "app.js"
I18N_JS = STATIC / "i18n.js"
STYLES_CSS = STATIC / "styles.css"
INDEX_HTML = STATIC / "index.html"


class FrontendPendingAndRaceGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")
        cls.styles_css = STYLES_CSS.read_text(encoding="utf-8")
        cls.index_html = INDEX_HTML.read_text(encoding="utf-8")

    def test_js_files_pass_node_syntax_check(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        for path in (APP_JS, I18N_JS):
            proc = subprocess.run(
                [node, "--check", str(path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"syntax error in {path.name}:\n{proc.stderr}")

    def test_core_helpers_exist(self):
        for symbol in (
            "function isAbortError(",
            "function setControlBusy(",
            "function runPendingAction(",
            "function createLatestRunner(",
            "function refreshBusyControlsOnLangChange(",
        ):
            self.assertIn(symbol, self.app_js)

    def test_latest_runner_scopes_are_wired(self):
        for scope in (
            '"system"',
            '"inspect"',
            '"extract-linkers"',
            '"libraries"',
            '"library-molecules"',
            '"history"',
            '"train-preflight"',
        ):
            self.assertIn(f"createLatestRunner({scope})", self.app_js)

    def test_job_polling_visibility_and_log_reflow_guards(self):
        self.assertNotIn("trainPreflightSeq", self.app_js)
        self.assertIn("poller.pause()", self.app_js)
        self.assertIn("poller.resume()", self.app_js)
        self.assertIn("let lastLogText = null;", self.app_js)
        self.assertIn("nextText !== lastLogText", self.app_js)

    def test_unguarded_controls_now_use_run_pending_action(self):
        expected_controls = [
            "btn-unload-vram",
            "btn-shutdown",
            "btn-open-outputs",
            "btn-open-outputs-dir",
            "btn-open-models-dir",
            "btn-refresh-system",
            "btn-refresh-models",
            "btn-run-scaffold",
            "btn-egmof-refresh",
            "btn-save-egmof-config",
            "btn-load-egmof-demo",
            "btn-extract-linkers",
            "btn-refresh-libraries",
            "btn-refresh-history",
            "btn-clear-history",
            "encode-file-input",
            "train-file-input",
            "egmof-file-input",
        ]
        for ctrl in expected_controls:
            self.assertIn(ctrl, self.app_js, f"missing handler reference for {ctrl}")
        # Verify openFolderAction catches errors and wraps in runPendingAction
        self.assertIn("function openFolderAction(", self.app_js)
        self.assertRegex(self.app_js, r"refreshEgmofStatus\(\{\s*silent\s*=\s*true\s*\}\s*=\s*\{\}\)")
        self.assertIn("refreshEgmofStatus({ silent: false })", self.app_js)
        self.assertIn("manualSystemRefreshPending", self.app_js)

    def test_preview_loading_markup_and_styles_exist(self):
        self.assertIn('id="inspect-loading"', self.index_html)
        self.assertIn('data-i18n="encode.inspect_loading"', self.index_html)
        self.assertIn('id="btn-reset-session"', self.index_html)
        self.assertIn('data-i18n="btn.reset_session"', self.index_html)
        for css_selector in (
            ".btn-spinner",
            ".btn.is-busy",
            ".inline-loading",
            ".mol-grid.is-loading",
            ".library-match-status.is-checking",
            ".library-match-status.is-error",
        ):
            self.assertIn(css_selector, self.styles_css)
        self.assertIn('"tr-library-select"', self.app_js)
        self.assertIn('"pred-library-select"', self.app_js)
        self.assertIn("btn-reset-session", self.app_js)

    def test_no_unhandled_open_folder_arrow_calls(self):
        # Ensure bare one-liner apiJson("/api/open-folder"...) calls without catch are gone
        bare = re.findall(r'addEventListener\("click",\s*\(\)\s*=>\s*apiJson\("/api/open-folder"', self.app_js)
        self.assertEqual(bare, [])

    def test_busy_focus_restore_and_live_region_wiring(self):
        for symbol in (
            "const pendingCancelFocus = new Map();",
            "const CANCEL_BUTTON_FALLBACK_IDS =",
            "function handlePendingFocusIn(",
            "function syncPendingFocusListener(",
            "function captureControlFocusState(",
            "function restoreControlFocus(",
            'document.addEventListener("focusin", handlePendingFocusIn, true)',
            'document.removeEventListener("focusin", handlePendingFocusIn, true)',
            "el.focus({ preventScroll: true })",
            "ZAO_ANNOUNCE.status(startMsg)",
            "ZAO_ANNOUNCE.status(doneMsg)",
            "function resolveCancelFallback(",
        ):
            self.assertIn(symbol, self.app_js, f"missing focus-restore/live-region symbol: {symbol}")
        for field in ("hadFocus:", "userMovedFocus:", "fallbackFocusEl:"):
            self.assertIn(field, self.app_js, f"missing focus-restore state field: {field}")
        for cancel_id in (
            '"btn-cancel-encode"',
            '"btn-cancel-train"',
            '"btn-cancel-predict"',
            '"btn-cancel-search"',
            '"btn-cancel-cluster"',
            '"btn-cancel-egmof-gen"',
            '"btn-cancel-egmof-cif"',
        ):
            self.assertIn(cancel_id, self.app_js)


if __name__ == "__main__":
    unittest.main()
