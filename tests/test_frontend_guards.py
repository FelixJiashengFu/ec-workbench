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
            "ZAO_ANNOUNCE.status(formatBusyStartAnnouncement(",
            "ZAO_ANNOUNCE.status(formatBusyDoneAnnouncement(",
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

    def test_busy_buttons_use_aria_disabled_capture_guard_and_cancel_fallback(self):
        self.assertIn("function findBusyActivationTarget(", self.app_js)
        self.assertRegex(
            self.app_js,
            r'document\.addEventListener\(\s*"click",\s*\(event\)\s*=>\s*\{\s*if\s*\(findBusyActivationTarget\(event\.target\)\)',
        )
        self.assertIn("function setCancelButtonBusyState(", self.app_js)
        self.assertIn("function focusFallbackAfterCancelHide(", self.app_js)
        self.assertIn("ZAO_ANNOUNCE.status(formatBusyStartAnnouncement(", self.app_js)
        self.assertIn("ZAO_ANNOUNCE.status(formatBusyDoneAnnouncement(", self.app_js)

        busy_block = re.search(r"\.btn\.is-busy\s*,\s*\.file-label\.is-busy\s*\{([^}]*)\}", self.styles_css, flags=re.S)
        self.assertIsNotNone(busy_block, ".btn.is-busy rule missing from styles.css")
        self.assertNotIn("pointer-events: none", busy_block.group(1))
        self.assertIn("cursor: not-allowed", busy_block.group(1))

        glass_css = (STATIC / "glass.css").read_text(encoding="utf-8")
        self.assertIn('.btn[aria-disabled="true"]', self.styles_css)
        self.assertIn(".btn.is-busy", glass_css)

    def test_cluster_drawer_bulk_actions_share_busy_guard_and_abort_feedback(self):
        i18n_js = I18N_JS.read_text(encoding="utf-8")
        for symbol in (
            "bulkActionBusy: false",
            "bulkAbortController: null",
            "CLUSTER_DRAWER_BULK_BUTTON_IDS",
            "function abortClusterDrawerBulkAction(",
            "function runClusterDrawerBulkAction(",
            "async function resolveSelectedClusterMembers({ signal } = {})",
            "cluster.drawer_bulk_aborted",
            "cluster.drawer_copy_retry_notice",
            "cluster.drawer_copy_retry_btn",
        ):
            self.assertIn(symbol, self.app_js)
        for btn_id in (
            "btn-cluster-member-export-csv",
            "btn-cluster-member-copy-smiles",
            "btn-cluster-member-to-predict",
            "btn-cluster-member-to-encode",
            "btn-cluster-member-to-scaffold",
        ):
            self.assertIn(f'"{btn_id}"', self.app_js)
        for key in (
            "cluster.drawer_bulk_aborted",
            "cluster.drawer_copy_retry_notice",
            "cluster.drawer_copy_retry_btn",
        ):
            self.assertEqual(i18n_js.count(f'"{key}"'), 2, f"expected zh+en definitions for {key}")


if __name__ == "__main__":
    unittest.main()
