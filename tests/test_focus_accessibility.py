"""Regression guards for keyboard focus visibility and nested file-label markup."""

from __future__ import annotations

import re
import shutil
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    PlaywrightError = Exception
    expect = None
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
STYLES_CSS = STATIC / "styles.css"
GLASS_CSS = STATIC / "glass.css"
STUDIO_CSS = STATIC / "studio.css"


class _FileLabelParser(HTMLParser):
    """Collect <label class="... file-label"> blocks and their direct/nested children."""

    def __init__(self) -> None:
        super().__init__()
        self.labels: list[dict] = []
        self._current: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "label" and "file-label" in (attr_map.get("class") or "").split():
            self._current = {
                "attrs": attr_map,
                "spans": [],
                "inputs": [],
            }
            return
        if self._current is not None:
            if tag == "span":
                self._current["spans"].append(attr_map)
            elif tag == "input":
                self._current["inputs"].append(attr_map)

    def handle_endtag(self, tag: str) -> None:
        if tag == "label" and self._current is not None:
            self.labels.append(self._current)
            self._current = None


class NestedFileLabelMarkupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.html = INDEX_HTML.read_text(encoding="utf-8")
        parser = _FileLabelParser()
        parser.feed(self.html)
        self.file_labels = parser.labels

    def test_all_file_inputs_are_nested_in_file_labels(self) -> None:
        expected = {
            "encode-file-input": "encode.import_file",
            "train-file-input": "train.import_csv",
            "pred-file-input": "predict.import_file",
            "va-current": "val.choose",
            "va-reference": "val.choose",
            "va-training": "val.choose",
            "scaffold-file-input": "scaffold.import_file",
            "egmof-file-input": "egmof.import_csv",
            "search-file-input": "search.import_file",
        }
        self.assertEqual(len(self.file_labels), len(expected))
        seen: dict[str, str] = {}
        for label in self.file_labels:
            label_attrs = label["attrs"]
            self.assertNotIn(
                "data-i18n",
                label_attrs,
                "data-i18n must live on a child <span> so i18n.applyDom() preserves the nested <input>",
            )
            self.assertEqual(len(label["inputs"]), 1, "each .file-label must wrap one <input type='file'>")
            inp = label["inputs"][0]
            self.assertEqual(inp.get("type"), "file")
            self.assertIn("sr-only", (inp.get("class") or "").split())
            self.assertEqual(label_attrs.get("for"), inp.get("id"))

            i18n_spans = [s for s in label["spans"] if s.get("data-i18n")]
            self.assertEqual(len(i18n_spans), 1, "each .file-label must contain one data-i18n <span>")
            seen[inp["id"]] = i18n_spans[0]["data-i18n"]

        self.assertEqual(seen, expected)


class FocusTokenAndRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.styles = STYLES_CSS.read_text(encoding="utf-8")
        self.glass = GLASS_CSS.read_text(encoding="utf-8")
        self.studio = STUDIO_CSS.read_text(encoding="utf-8")

    def test_no_outline_none_on_focused_form_inputs(self) -> None:
        for name, css in (("styles.css", self.styles), ("glass.css", self.glass)):
            match = re.search(
                r"\.input-text:focus\s*,\s*\.input-select:focus\s*,\s*\.code-textarea:focus\s*\{([^}]*)\}",
                css,
                flags=re.S,
            )
            self.assertIsNotNone(match, f"{name}: missing focused input rule")
            body = match.group(1)
            self.assertNotRegex(body, r"\boutline\s*:\s*none\b", f"{name}: must not set outline: none on inputs")
            self.assertIn("border-color:", body)
            self.assertIn("var(--ring)", body)

    def test_focus_color_tokens_defined(self) -> None:
        theme = (STATIC / "theme.css").read_text(encoding="utf-8")
        self.assertIn("var(--focus-color)", self.styles)
        self.assertIn("--focus-color: #c74733;", theme)
        self.assertIn("--focus-color: #f0715c;", theme)

    def test_shared_focus_visible_includes_summary_and_file_label_with_fallback(self) -> None:
        for name, css in (("styles.css", self.styles), ("glass.css", self.glass)):
            self.assertIn("summary:focus-visible", css, f"{name}: missing summary:focus-visible")
            self.assertIn(
                ".file-label:has(input:focus-visible)",
                css,
                f"{name}: missing .file-label:has(input:focus-visible)",
            )
            self.assertIn(
                "@supports not selector(:has(*))",
                css,
                f"{name}: missing @supports not selector(:has(*)) fallback",
            )
            self.assertIn(".file-label:focus-within", css, f"{name}: missing .file-label:focus-within fallback")
            self.assertIn("outline: 2px solid var(--focus-color);", css, f"{name}: missing 2px --focus-color outline")
            self.assertIn("outline-offset: 2px;", css, f"{name}: missing 2px outline-offset")

    def test_switch_focus_uses_outline_not_shadow_only(self) -> None:
        match = re.search(
            r"\.switch-row\s+input:focus-visible\s*\+\s*\.switch\s*\{([^}]*)\}",
            self.glass,
            flags=re.S,
        )
        self.assertIsNotNone(match, "glass.css: missing .switch-row focus-visible rule")
        body = match.group(1)
        self.assertIn("outline: 2px solid var(--focus-color);", body)
        self.assertIn("outline-offset: 2px;", body)

    def test_forced_colors_rules_present_in_both_stylesheets(self) -> None:
        for name, css in (("styles.css", self.styles), ("glass.css", self.glass)):
            self.assertIn("@media (forced-colors: active)", css, f"{name}: missing forced-colors media query")
            self.assertIn("outline: 2px solid Highlight;", css, f"{name}: missing Highlight outline")

    def test_scrollable_regions_have_focus_visible_rules(self) -> None:
        for name, css in (("styles.css", self.styles), ("glass.css", self.glass)):
            for sel in (
                ".table-wrap:focus-visible",
                ".clf-table-scroll:focus-visible",
                ".sym-table:focus-visible",
                ".eq-math:focus-visible",
                ".log-box:focus-visible",
                ".qn-log-box:focus-visible",
            ):
                self.assertIn(sel, css, f"{name}: missing {sel}")

    def test_theory_containers_use_scroll_wrappers_instead_of_overflow_hidden(self) -> None:
        def block(selector: str) -> str:
            m = re.search(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", self.styles, flags=re.S)
            self.assertIsNotNone(m, f"styles.css: missing {selector}")
            return m.group(1)

        self.assertNotRegex(block(".theory-section"), r"\boverflow\s*:\s*hidden\b")
        self.assertNotRegex(block(".eq-block"), r"\boverflow\s*:\s*hidden\b")
        self.assertRegex(block(".eq-head"), r"\bflex-wrap\s*:\s*wrap\b")
        sym_block = block(".sym-table")
        self.assertNotRegex(sym_block, r"\boverflow\s*:\s*hidden\b")
        self.assertRegex(sym_block, r"\boverflow-x\s*:\s*auto\b")

    def test_studio_footer_stays_in_normal_document_flow(self) -> None:
        footer_blocks = re.findall(r"#studio\s+footer\s*\{([^}]*)\}", self.studio, flags=re.S)
        self.assertGreaterEqual(len(footer_blocks), 1, "studio.css: missing #studio footer rule")
        for body in footer_blocks:
            self.assertNotRegex(
                body,
                r"\bposition\s*:\s*(?:fixed|sticky)\b",
                "studio.css: #studio footer must not use position:fixed or position:sticky (WCAG 2.4.11)",
            )
        base_footer = footer_blocks[0]
        self.assertRegex(base_footer, r"\bposition\s*:\s*static\b")
        self.assertRegex(base_footer, r"\bwidth\s*:\s*100%(?=[;\s]|$)")
        self.assertNotRegex(base_footer, r"\b(?:bottom|left|z-index)\s*:")

    def test_sticky_table_scroll_padding_token_and_opaque_headers(self) -> None:
        theme = (STATIC / "theme.css").read_text(encoding="utf-8")
        self.assertRegex(
            theme,
            r"--table-sticky-clear\s*:\s*\d+px\s*;",
            "theme.css: missing --table-sticky-clear token",
        )

        def rule_body(css: str, pattern: str, label: str) -> str:
            m = re.search(pattern, css, flags=re.S)
            self.assertIsNotNone(m, f"missing CSS rule for {label}")
            return m.group(1)

        for label, css, pattern in (
            ("styles.css .table-wrap", self.styles, r"(?m)^\.table-wrap\s*\{([^}]*)\}"),
            ("styles.css .clean-preview-scroll", self.styles, r"(?m)^\.clean-preview-scroll\s*\{([^}]*)\}"),
            ("glass.css .compare-drawer-body", self.glass, r"(?m)^\.compare-drawer-body\s*\{([^}]*)\}"),
            ("studio.css #studio .grid-scroll", self.studio, r"#studio\s+\.grid-scroll\s*\{([^}]*)\}"),
        ):
            body = rule_body(css, pattern, label)
            self.assertRegex(
                body,
                r"\bscroll-padding-top\s*:\s*var\(--table-sticky-clear\)",
                f"{label} must set scroll-padding-top: var(--table-sticky-clear)",
            )

        for label, css, pattern in (
            ("styles.css .data-table th", self.styles, r"(?m)^\.data-table\s+th\s*\{([^}]*)\}"),
            ("glass.css .data-table th", self.glass, r"(?m)^\.data-table\s+th\s*\{([^}]*)\}"),
            ("glass.css .compare-table thead th", self.glass, r"(?m)^\.compare-table\s+thead\s+th\s*\{([^}]*)\}"),
        ):
            body = rule_body(css, pattern, label)
            self.assertRegex(
                body,
                r"\bbackground\s*:\s*var\(--surface-solid\)",
                f"{label} must use opaque var(--surface-solid) background",
            )
            self.assertRegex(
                body,
                r"\bz-index\s*:\s*[1-9]\d*",
                f"{label} must declare an explicit stacking context z-index",
            )


class ScrollFocusAndShortcutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.html = INDEX_HTML.read_text(encoding="utf-8")
        self.app_js = (STATIC / "app.js").read_text(encoding="utf-8")
        self.theory_js = (STATIC / "theory.js").read_text(encoding="utf-8")
        self.i18n_js = (STATIC / "i18n.js").read_text(encoding="utf-8")

    def test_all_table_wraps_and_log_boxes_have_tabindex_zero(self) -> None:
        table_wraps = re.findall(r'<div\b[^>]*class="[^"]*\btable-wrap\b[^"]*"[^>]*>', self.html)
        self.assertEqual(len(table_wraps), 9)
        for tag in table_wraps:
            self.assertIn('tabindex="0"', tag, f".table-wrap missing tabindex=0: {tag}")

        log_boxes = re.findall(r'<pre\b[^>]*class="[^"]*\blog-box\b[^"]*"[^>]*>', self.html)
        self.assertEqual(len(log_boxes), 8)
        for tag in log_boxes:
            self.assertIn('tabindex="0"', tag, f".log-box missing tabindex=0: {tag}")

        self.assertRegex(
            self.app_js,
            r'<pre id="queue-running-log-box"[^>]*tabindex="0"',
            "dynamic #queue-running-log-box must include tabindex='0'",
        )

        clf_scroll_wraps = re.findall(r'<div\b[^>]*class="[^"]*\bclf-table-scroll\b[^"]*"[^>]*>', self.app_js)
        self.assertEqual(len(clf_scroll_wraps), 2, "expected two .clf-table-scroll wrappers in app.js")
        for tag in clf_scroll_wraps:
            self.assertIn('tabindex="0"', tag, f".clf-table-scroll missing tabindex=0: {tag}")
            self.assertIn('role="region"', tag, f".clf-table-scroll missing role=region: {tag}")
            self.assertIn('aria-label="', tag, f".clf-table-scroll missing aria-label: {tag}")

    def test_zao_focus_helpers_and_wiring_exist(self) -> None:
        focus_js = (STATIC / "focus.js").read_text(encoding="utf-8")
        studio_html = (STATIC / "studio.html").read_text(encoding="utf-8")
        studio_js = (STATIC / "studio.js").read_text(encoding="utf-8")
        studio_viewer_js = (STATIC / "studio-viewer.js").read_text(encoding="utf-8")

        self.assertIn("window.ZaoFocus = ZaoFocus;", focus_js)
        for fn in (
            "isElementVisibleForFocus",
            "getVisibleFocusables",
            "focusProgrammatic",
            "restoreFocusAfterRemoval",
            "guardPanelHide",
            "setControlDisabled",
            "setElementHidden",
            "captureFocusIntent",
            "restoreFocusFromIntent",
            "syncPaginationControls",
            "preserveFocusAcrossUpdate",
            "createRovingListbox",
        ):
            self.assertIn(f"function {fn}(", focus_js)
        self.assertRegex(focus_js, r"const ZaoFocus\s*=\s*\{[^}]*\bsetElementHidden\b", "ZaoFocus must export setElementHidden")
        self.assertRegex(focus_js, r"const ZaoFocus\s*=\s*\{[^}]*\bsyncPaginationControls\b", "ZaoFocus must export syncPaginationControls")
        self.assertRegex(focus_js, r"const ZaoFocus\s*=\s*\{[^}]*\bpreserveFocusAcrossUpdate\b", "ZaoFocus must export preserveFocusAcrossUpdate")

        self.assertLess(self.html.index('src="/static/focus.js"'), self.html.index('src="/static/decimer.js"'))
        self.assertLess(self.html.index('src="/static/focus.js"'), self.html.index('src="/static/app.js"'))
        self.assertLess(studio_html.index('src="/static/focus.js"'), studio_html.index('src="/static/studio-viewer.js"'))
        self.assertLess(studio_html.index('src="/static/focus.js"'), studio_html.index('src="/static/studio.js"'))

        self.assertIn("const ZaoFocus = window.ZaoFocus;", self.app_js)
        self.assertIn('id="shutdown-heading" tabindex="-1"', self.app_js)
        self.assertIn('ZaoFocus.focusProgrammatic($("shutdown-heading"))', self.app_js)
        self.assertIn('<article class="theory-section" id="th-${sec.id}" tabindex="-1">', self.theory_js)
        self.assertIn("window.ZaoFocus.focusProgrammatic(el, { preventScroll: true })", self.theory_js)
        self.assertIn("window.ZaoFocus.setControlDisabled", studio_js)
        self.assertIn("window.ZaoFocus.setElementHidden", studio_js)
        self.assertIn("useAttribute: true", studio_js)
        self.assertIn("opts.useAttribute", focus_js)
        self.assertIn("data-string-action", studio_js)
        self.assertIn("window.ZaoFocus.createRovingListbox", studio_js)
        self.assertIn("window.ZaoFocus.captureFocusIntent", studio_js)
        self.assertIn("window.ZaoFocus.restoreFocusFromIntent", studio_js)
        self.assertIn("window.ZaoFocus.setControlDisabled", studio_viewer_js)

    def test_action_bars_use_zao_focus_and_decimer_filter_empty_live_region(self) -> None:
        decimer_js = (STATIC / "decimer.js").read_text(encoding="utf-8")

        # Workflow chain banner hides banner and retry/dismiss/cancel buttons through ZaoFocus.setElementHidden.
        chain_match = re.search(
            r"function renderWorkflowChainBanner\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(chain_match, "missing renderWorkflowChainBanner in app.js")
        chain_body = chain_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(banner, true", chain_body)
        self.assertIn("ZaoFocus.setElementHidden(retryBtn, true", chain_body)
        self.assertIn('document.querySelector(".tab-panel.active")', chain_body)
        self.assertIn('$("main-content")', chain_body)

        # Library suggestion apply preserves focus across async loads and render functions hide bars/cards via ZaoFocus.setElementHidden.
        apply_lib_match = re.search(
            r"async function applyLibrarySuggestion\(panel\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(apply_lib_match, "missing applyLibrarySuggestion in app.js")
        apply_lib_body = apply_lib_match.group(0)
        self.assertIn("ZaoFocus.captureFocusIntent(", apply_lib_body)
        self.assertIn("ZaoFocus.restoreFocusFromIntent(", apply_lib_body)
        self.assertIn("preferredEl: sel", apply_lib_body)
        self.assertIn("ZaoFocus.setElementHidden(libBar, true", self.app_js)

        # DECIMER updateToolbar disables toolbar buttons through window.ZaoFocus.setControlDisabled
        # and refreshes #decimer-filter-empty text when shown.
        toolbar_match = re.search(
            r"function updateToolbar\(\)\s*\{.*?\n    \}",
            decimer_js,
            flags=re.S,
        )
        self.assertIsNotNone(toolbar_match, "missing updateToolbar in decimer.js")
        toolbar_body = toolbar_match.group(0)
        self.assertIn("window.ZaoFocus.setControlDisabled", toolbar_body)
        self.assertIn("toolbarFallbacks", toolbar_body)
        self.assertNotIn('$("clear-selection").disabled =', toolbar_body)
        self.assertNotIn('$("select-valid").disabled =', toolbar_body)
        self.assertNotIn('$("select-high").disabled =', toolbar_body)
        self.assertIn('t("decimer.flagged_empty")', toolbar_body)

        apply_match = re.search(
            r"function updateApply\(\)\s*\{.*?\n    \}",
            decimer_js,
            flags=re.S,
        )
        self.assertIsNotNone(apply_match, "missing updateApply in decimer.js")
        apply_body = apply_match.group(0)
        self.assertIn("window.ZaoFocus.setControlDisabled(clearAllBtn", apply_body)

        # Predict filter reset button disables through ZaoFocus.setControlDisabled
        # so keyboard focus moves into #pred-filter-bar instead of dropping to body.
        pred_reset_match = re.search(
            r"function updatePredictFilterResetUi\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(pred_reset_match, "missing updatePredictFilterResetUi in app.js")
        pred_reset_body = pred_reset_match.group(0)
        self.assertIn("ZaoFocus.setControlDisabled(resetBtn, count === 0", pred_reset_body)
        self.assertIn('$("pred-sort-select")', pred_reset_body)
        self.assertIn('container: $("pred-filter-bar")', pred_reset_body)
        self.assertIn("preventScroll: true", pred_reset_body)
        self.assertNotIn("resetBtn.disabled =", pred_reset_body)

        # #decimer-filter-empty has polite status live-region attributes in index.html.
        filter_empty_match = re.search(r'<p\b[^>]*id="decimer-filter-empty"[^>]*>', self.html)
        self.assertIsNotNone(filter_empty_match, "missing #decimer-filter-empty in index.html")
        filter_empty_tag = filter_empty_match.group(0)
        self.assertIn('role="status"', filter_empty_tag)
        self.assertIn('aria-live="polite"', filter_empty_tag)
        self.assertIn('aria-atomic="true"', filter_empty_tag)

    def test_inline_clean_undo_bars_markup_and_toast_persistence_wiring(self) -> None:
        for panel, bar_id in (
            ("encode", "encode-clean-undo-bar"),
            ("train", "train-clean-undo-bar"),
            ("predict", "predict-clean-undo-bar"),
            ("scaffold", "scaffold-clean-undo-bar"),
            ("search", "search-clean-undo-bar"),
        ):
            match = re.search(rf'<div\b[^>]*id="{bar_id}"[^>]*>', self.html)
            self.assertIsNotNone(match, f"Missing #{bar_id} in index.html")
            tag = match.group(0)
            self.assertIn(f'data-clean-undo-panel="{panel}"', tag)
            self.assertIn("clean-undo-bar", tag)
            self.assertNotIn("aria-live", tag, f"#{bar_id} must not create a nested aria-live region")
            self.assertNotIn('role="status"', tag, f"#{bar_id} must not duplicate role='status'")

        self.assertIn("function renderCleanUndoBar(", self.app_js)
        self.assertIn("toast-dismiss-btn", self.app_js)
        self.assertIn("pauseToastCountdown", self.app_js)
        self.assertIn("resumeToastCountdown", self.app_js)
        self.assertIn('el.dataset.persistent = "true"', self.app_js)

        for name, css in (
            ("styles.css", STYLES_CSS.read_text(encoding="utf-8")),
            ("glass.css", GLASS_CSS.read_text(encoding="utf-8")),
        ):
            self.assertIn(".clean-undo-bar", css, f"{name}: missing .clean-undo-bar styles")
            self.assertIn(".toast-dismiss-btn:focus-visible", css, f"{name}: missing .toast-dismiss-btn:focus-visible")
            self.assertIn(".clean-undo-bar button:focus-visible", css, f"{name}: missing .clean-undo-bar button:focus-visible")

    def test_shortcut_uses_alt_slash_instead_of_bare_question_mark(self) -> None:
        self.assertNotIn('!e.altKey && e.key === "?"', self.app_js)
        self.assertIn('e.altKey && !e.ctrlKey && !e.metaKey && (e.key === "/" || e.key === "?" || e.code === "Slash")', self.app_js)
        self.assertIn("<kbd>Alt</kbd>+<kbd>/</kbd>", self.html)
        self.assertIn('title="键盘快捷键 (Alt+/)"', self.html)
        self.assertIn('"shortcuts.btn_title": "键盘快捷键 (Alt+/)"', self.i18n_js)
        self.assertIn('"shortcuts.btn_title": "Keyboard shortcuts (Alt+/)"', self.i18n_js)

    def test_history_compare_drawer_uses_native_dialog_outside_panel(self) -> None:
        self.assertRegex(
            self.html,
            r'<dialog\b[^>]*id="history-compare-drawer"[^>]*aria-labelledby="history-compare-title"',
            "#history-compare-drawer must be a native <dialog> element",
        )
        self.assertNotRegex(
            self.html,
            r'<div\b[^>]*id="history-compare-drawer"',
            "#history-compare-drawer must not use a custom <div>",
        )
        panel_match = re.search(
            r'<section\b[^>]*id="panel-history"[^>]*>.*?</section>',
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(panel_match, "missing #panel-history section")
        self.assertNotIn(
            'id="history-compare-drawer"',
            panel_match.group(0),
            "#history-compare-drawer must live outside #panel-history alongside other top-level <dialog> modals",
        )
        self.assertIn('$("history-compare-drawer")?.open', self.app_js)
        self.assertIn('itemSelector: "[data-compare-remove]"', self.app_js)

    def test_cluster_member_drawer_uses_native_dialog_outside_panel(self) -> None:
        self.assertRegex(
            self.html,
            r'<dialog\b[^>]*id="cluster-member-drawer"[^>]*aria-labelledby="cluster-member-drawer-title"',
            "#cluster-member-drawer must be a native <dialog> element",
        )
        self.assertNotRegex(
            self.html,
            r'<div\b[^>]*id="cluster-member-drawer"',
            "#cluster-member-drawer must not use a custom <div>",
        )
        panel_match = re.search(
            r'<section\b[^>]*id="panel-cluster"[^>]*>.*?</section>',
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(panel_match, "missing #panel-cluster section")
        self.assertNotIn(
            'id="cluster-member-drawer"',
            panel_match.group(0),
            "#cluster-member-drawer must live outside #panel-cluster alongside other top-level <dialog> modals",
        )
        self.assertIn('$("cluster-member-drawer")?.open', self.app_js)
        self.assertIn("ZaoFocus.setControlDisabled(prevBtn", self.app_js)
        self.assertIn("ZaoFocus.setControlDisabled(nextBtn", self.app_js)
        glass_css = GLASS_CSS.read_text(encoding="utf-8")
        self.assertIn(".compare-drawer-dialog", glass_css)
        self.assertIn(".cluster-member-drawer-dialog", glass_css)
        self.assertNotIn(".compare-drawer-backdrop", glass_css)

    def test_pagination_controllers_and_dynamic_updates_use_shared_zao_focus_helpers(self) -> None:
        # All five pagination controllers route through ZaoFocus.syncPaginationControls.
        for fn_name in (
            "createPaginationController",
            "renderSystemOutputsTable",
            "updateMoleculePager",
            "updateSearchPaginationBar",
        ):
            match = re.search(rf"function {fn_name}\([^)]*\)\s*\{{.*?\n  \}}", self.app_js, flags=re.S)
            self.assertIsNotNone(match, f"missing {fn_name} in app.js")
            self.assertIn("ZaoFocus.syncPaginationControls(", match.group(0), f"{fn_name} must use ZaoFocus.syncPaginationControls")

        history_pag_match = re.search(
            r'const pagEl = \$\("history-pagination"\);.*?\n    updateHistoryCompareBar\(\);',
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(history_pag_match, "missing history pagination block in app.js")
        self.assertIn("ZaoFocus.syncPaginationControls(", history_pag_match.group(0))

        # Orphan models banner hides via ZaoFocus.setElementHidden before clearing innerHTML,
        # and [data-clean-orphan] wraps cleanup in ZaoFocus.preserveFocusAcrossUpdate.
        orphan_banner_match = re.search(
            r"function renderSystemOrphanModelsBanner\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(orphan_banner_match, "missing renderSystemOrphanModelsBanner in app.js")
        orphan_body = orphan_banner_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(el, true", orphan_body)
        self.assertLess(orphan_body.index("ZaoFocus.setElementHidden(el, true"), orphan_body.index('el.innerHTML = ""'))

        orphan_click_match = re.search(
            r'\$\("sys-models-orphans"\)\?\.addEventListener\("click",.*?\n  \}\);',
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(orphan_click_match, "missing sys-models-orphans click handler")
        self.assertIn("ZaoFocus.preserveFocusAcrossUpdate(", orphan_click_match.group(0))

        # Batch search [data-query-toggle] wraps renderSearchResultsView in ZaoFocus.preserveFocusAcrossUpdate.
        query_toggle_match = re.search(
            r'const toggleBtn = e\.target\.closest\("\[data-query-toggle\]"\);.*?\n      return;\n    \}',
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(query_toggle_match, "missing data-query-toggle handler")
        self.assertIn("ZaoFocus.preserveFocusAcrossUpdate(", query_toggle_match.group(0))
        self.assertIn('button[data-query-toggle="${qIdx}"]', query_toggle_match.group(0))

        # Workflow chain banner hides #chain-pause-toggle-wrap via ZaoFocus.setElementHidden with chainButtonFallbacks.
        chain_match = re.search(
            r"function renderWorkflowChainBanner\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(chain_match, "missing renderWorkflowChainBanner in app.js")
        chain_body = chain_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(pauseToggleWrap, isCompleted, { fallbacks: chainButtonFallbacks })", chain_body)
        self.assertNotIn('pauseToggleWrap.classList.toggle("hidden", isCompleted)', chain_body)

        # Queue inspect log card and History compare bar hide through ZaoFocus.setElementHidden,
        # and #btn-history-delete-selected preserves focus across async loadHistory().
        close_queue_match = re.search(
            r"function closeQueueInspectLogCard\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(close_queue_match, "missing closeQueueInspectLogCard in app.js")
        close_queue_body = close_queue_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(card, true", close_queue_body)
        self.assertNotIn('card.classList.add("hidden")', close_queue_body)
        self.assertIn("[data-queue-inspect]", close_queue_body)
        self.assertIn('$("btn-refresh-history")', close_queue_body)

        compare_bar_match = re.search(
            r"function updateHistoryCompareBar\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(compare_bar_match, "missing updateHistoryCompareBar in app.js")
        compare_bar_body = compare_bar_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(bar, true", compare_bar_body)
        self.assertNotIn('bar.classList.add("hidden")', compare_bar_body)

        delete_selected_match = re.search(
            r'\$\("btn-history-delete-selected"\)\?\.addEventListener\("click",.*?\n  \}\);',
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(delete_selected_match, "missing #btn-history-delete-selected handler in app.js")
        self.assertIn("ZaoFocus.preserveFocusAcrossUpdate(() => loadHistory()", delete_selected_match.group(0))

    def test_studio_async_flows_use_zao_focus_handoff_guards(self) -> None:
        studio_js = (STATIC / "studio.js").read_text(encoding="utf-8")
        studio_viewer_js = (STATIC / "studio-viewer.js").read_text(encoding="utf-8")

        # Flow 1: #inspect-form onsubmit captures focus intent, disables via setDisabled, and restores in finally.
        inspect_match = re.search(
            r'\$\("inspect-form"\)\.onsubmit\s*=\s*async\s+event\s*=>\s*\{.*?\n  \};',
            studio_js,
            flags=re.S,
        )
        self.assertIsNotNone(inspect_match, "missing #inspect-form onsubmit handler in studio.js")
        inspect_body = inspect_match.group(0)
        self.assertIn("window.ZaoFocus.captureFocusIntent(runBtn, inspector)", inspect_body)
        self.assertIn('setDisabled(runBtn, true, { fallbacks: [$("ph-min"), $("inspect-close")], container: inspector })', inspect_body)
        self.assertIn("setDisabled(runBtn, false)", inspect_body)
        self.assertIn("window.ZaoFocus.restoreFocusFromIntent(focusIntent", inspect_body)
        self.assertNotIn('$("inspect-run").disabled = true', inspect_body)

        # Flow 2: status(), setInspectorStatus(), and showInspectError() guard focus before mutating status slots.
        status_match = re.search(r"function status\(text = \"\", error = false\)\s*\{.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(status_match, "missing status() in studio.js")
        status_body = status_match.group(0)
        self.assertIn("guardStatusFocus(slot)", status_body)
        self.assertLess(status_body.index("guardStatusFocus(slot)"), status_body.index("slot.textContent = text"))
        self.assertIn('[$("clear"), $("smarts"), $("find")]', studio_js)
        self.assertIn('slot === $("inspect-status")', studio_js)
        self.assertIn('[$("inspect-run"), $("ph-min"), $("inspect-close")]', studio_js)

        inspector_status_match = re.search(
            r"function setInspectorStatus\(text = \"\", error = false, \{ stale = false \} = \{\}\)\s*\{.*?\n  \}",
            studio_js,
            flags=re.S,
        )
        self.assertIsNotNone(inspector_status_match, "missing setInspectorStatus() in studio.js")
        inspector_status_body = inspector_status_match.group(0)
        self.assertIn("guardStatusFocus(info)", inspector_status_body)
        self.assertLess(
            inspector_status_body.index("guardStatusFocus(info)"),
            inspector_status_body.index('info.textContent = ""'),
        )

        inspect_error_match = re.search(
            r"function showInspectError\(message, retryable = false\)\s*\{.*?\n  \}",
            studio_js,
            flags=re.S,
        )
        self.assertIsNotNone(inspect_error_match, "missing showInspectError() in studio.js")
        inspect_error_body = inspect_error_match.group(0)
        self.assertIn("guardStatusFocus(info)", inspect_error_body)
        self.assertLess(
            inspect_error_body.index("guardStatusFocus(info)"),
            inspect_error_body.index("info.replaceChildren("),
        )

        # Flow 3 & 4: studio-viewer.js guards status.replaceChildren() and every window.ZaoFocus access.
        set_status_match = re.search(
            r"function setStatusMessage\(text\)\s*\{.*?\n    \}",
            studio_viewer_js,
            flags=re.S,
        )
        self.assertIsNotNone(set_status_match, "missing setStatusMessage() in studio-viewer.js")
        set_status_body = set_status_match.group(0)
        self.assertIn("guardStatusFocus()", set_status_body)
        self.assertLess(set_status_body.index("guardStatusFocus()"), set_status_body.index("status.replaceChildren()"))
        self.assertIn("window.ZaoFocus.focusProgrammatic", studio_viewer_js)
        self.assertIn("window.ZaoFocus.isElementVisibleForFocus", studio_viewer_js)
        # Every window.ZaoFocus.<fn> call in studio-viewer.js must sit inside a window.ZaoFocus guard.
        lines = studio_viewer_js.splitlines()
        for idx, line in enumerate(lines):
            if "window.ZaoFocus." in line:
                window_context = "\n".join(lines[max(0, idx - 2) : idx + 1])
                self.assertIn("window.ZaoFocus &&", window_context, f"unguarded window.ZaoFocus call: {line.strip()}")


def _synthetic_conformer(distance: float, energy: float) -> dict:
    block = (
        "\n     Fixture        3D\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        f"{distance:10.4f}    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\nM  END\n"
    )
    return {"molblock": block, "energy": energy, "relative_energy": energy, "converged": energy == 0}


@unittest.skipUnless(sync_playwright, "optional Playwright browser checks")
class StudioAsyncFocusHandoffBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        executable = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = pw.chromium.launch(
                executable_path=executable,
                headless=True,
                args=["--no-sandbox", "--enable-unsafe-swiftshader"],
            )
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"Playwright Chromium unavailable: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def _open_studio_page(self):
        page = self.browser.new_page(viewport={"width": 1280, "height": 900})
        self.addCleanup(page.close)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        self.addCleanup(lambda: self.assertEqual(errors, []))

        def analyze_payload(req_json: dict) -> dict:
            rows = []
            smarts = req_json.get("smarts")
            for i, item in enumerate(req_json["molecules"]):
                smi = item["smiles"]
                matched = ("N" in smi) if smarts else None
                rows.append({
                    **item,
                    "index": i,
                    "valid": True,
                    "canonical": smi,
                    "formula": "C2H6O",
                    "inchi": "",
                    "inchikey": "",
                    "charge": 0,
                    "mw": 46 + i,
                    "exact_mass": 46 + i,
                    "logp": 0.5,
                    "tpsa": 20,
                    "hbd": 1,
                    "hba": 1,
                    "rotors": 0,
                    "fsp3": 1,
                    "heavy_atoms": 3,
                    "scaffold": "",
                    "unspecified_stereo": 0,
                    "alerts": [],
                    "lipinski_violations": 0,
                    "qed": 0.5,
                    "similarity": None,
                    "bits": [0, 1],
                    "duplicate_of": None,
                    "match": matched,
                    "matched_atoms": [0] if matched else [],
                    "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
                })
            return {"rows": rows}

        def serve(route):
            url = urlsplit(route.request.url)
            path = url.path
            if path == "/studio":
                return route.fulfill(path=STATIC / "studio.html")
            if path == "/static/space.wasm":
                return route.fulfill(path=STATIC / "space.wasm", content_type="application/wasm")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/studio/analyze":
                return route.fulfill(json=analyze_payload(route.request.post_data_json))
            if path == "/api/studio/draw":
                return route.fulfill(json={
                    "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
                    "match": None,
                    "matched_atoms": [],
                })
            if path == "/api/studio/match":
                req = route.request.post_data_json
                rows = [
                    {"index": i, "match": "N" in m["smiles"], "matched_atoms": [0] if "N" in m["smiles"] else []}
                    for i, m in enumerate(req["molecules"])
                ]
                return route.fulfill(json={"rows": rows})
            if path == "/api/presets":
                return route.fulfill(json={
                    "encode_presets": {
                        "classic_drugs": {
                            "items": [
                                {"name": "Ethanol", "smiles": "CCO"},
                                {"name": "Ethylamine", "smiles": "CCN"},
                            ],
                        },
                    },
                })
            errors.append(route.request.url)
            return route.abort()

        page.route("**/*", serve)
        page.goto("http://studio.test/studio?lang=en")
        page.locator("#input").click()
        expect(page.locator("#source")).to_be_visible()
        page.locator("#lines").fill("Ethanol,CCO\nEthylamine,CCN")
        page.locator("#load-input").click()
        expect(page.locator("#source")).to_be_hidden()
        expect(page.locator("#rows tr")).to_have_count(2)
        expect(page.locator("#studio")).to_have_attribute("aria-busy", "false")
        return page

    def test_inspector_run_handoff_and_restore_respects_user_focus(self) -> None:
        page = self._open_studio_page()
        held_routes = []

        def handle_inspect(route):
            held_routes.append(route)

        page.route("**/api/studio/inspect", handle_inspect)
        page.locator("#inspect").click()
        expect(page.locator("#chem-inspector")).to_be_visible()
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_routes), 1)
        held_routes.pop().fulfill(json={
            "formula": "C2H6O",
            "ph_min": 6.4,
            "ph_max": 8.4,
            "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
            "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
        })
        expect(page.locator("#inspect-peaks")).to_contain_text("46.041865")

        # Activate #inspect-run with Enter while an uncached request is in flight.
        page.locator("#ph-max").fill("8.5")
        run_btn = page.locator("#inspect-run")
        run_btn.focus()
        run_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_routes), 1)
        expect(run_btn).to_be_disabled()
        active_during = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inDialog: Boolean(document.getElementById("chem-inspector")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_during["inDialog"], active_during)
        self.assertNotEqual(active_during["tag"], "BODY")
        self.assertEqual(active_during["id"], "ph-min")

        held_routes.pop().fulfill(json={
            "formula": "C2H6O",
            "ph_min": 6.4,
            "ph_max": 8.5,
            "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
            "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
        })
        expect(run_btn).to_be_enabled()
        expect(run_btn).to_be_focused()

        # If user manually moves focus to #inspect-close while calculating, focus must not be stolen.
        page.locator("#ph-max").fill("9.0")
        run_btn.focus()
        run_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        page.locator("#inspect-close").focus()
        expect(page.locator("#inspect-close")).to_be_focused()
        held_routes.pop().fulfill(json={
            "formula": "C2H6O",
            "ph_min": 6.4,
            "ph_max": 9.0,
            "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
            "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
        })
        expect(run_btn).to_be_enabled()
        expect(page.locator("#inspect-close")).to_be_focused()

    def test_inspector_retry_keeps_focus_in_dialog_and_restores_run_button(self) -> None:
        page = self._open_studio_page()
        held_routes = []

        def handle_inspect(route):
            held_routes.append(route)

        page.route("**/api/studio/inspect", handle_inspect)
        page.locator("#inspect").click()
        expect(page.locator("#chem-inspector")).to_be_visible()
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_routes), 1)
        # First request fails with HTTP 429 so .inspect-retry renders inside #inspect-status.
        held_routes.pop().fulfill(status=429, json={"detail": "Too many requests"})
        retry_btn = page.locator("#inspect-status .inspect-retry")
        expect(retry_btn).to_be_visible()

        # Activate Retry with Enter: focus must stay inside #chem-inspector while calculating,
        # then return to #inspect-run once the retry finishes.
        run_btn = page.locator("#inspect-run")
        retry_btn.focus()
        expect(retry_btn).to_be_focused()
        retry_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_routes), 1)
        expect(run_btn).to_be_disabled()
        active_during = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inDialog: Boolean(document.getElementById("chem-inspector")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_during["inDialog"], active_during)
        self.assertNotEqual(active_during["tag"], "BODY")
        self.assertEqual(active_during["id"], "ph-min")

        held_routes.pop().fulfill(json={
            "formula": "C2H6O",
            "ph_min": 6.4,
            "ph_max": 8.4,
            "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
            "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
        })
        expect(run_btn).to_be_enabled()
        expect(run_btn).to_be_focused()
        expect(page.locator("#inspect-peaks")).to_contain_text("46.041865")

        # Repeat with a new uncached pH range failing with HTTP 429, then user moves focus
        # to #inspect-close during the retry; focus must not be stolen on completion.
        page.locator("#ph-max").fill("9.2")
        run_btn.click()
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_routes), 1)
        held_routes.pop().fulfill(status=429, json={"detail": "Rate limited"})
        expect(retry_btn).to_be_visible()
        retry_btn.focus()
        retry_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_routes), 1)
        page.locator("#inspect-close").focus()
        expect(page.locator("#inspect-close")).to_be_focused()
        held_routes.pop().fulfill(json={
            "formula": "C2H6O",
            "ph_min": 6.4,
            "ph_max": 9.2,
            "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
            "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
        })
        expect(run_btn).to_be_enabled()
        expect(page.locator("#inspect-close")).to_be_focused()

    def test_status_action_reset_filters_moves_focus_to_filter_toolbar(self) -> None:
        page = self._open_studio_page()
        page.locator("#smarts").fill("[#7]")
        page.locator('#search button[type="submit"]').click()
        expect(page.locator("#matches")).to_be_enabled()
        expect(page.locator("#rows tr")).to_have_count(1)

        # Import a non-matching molecule while SMARTS filter is active to trigger #status .status-action.
        page.locator("#input").click()
        expect(page.locator("#source")).to_be_visible()
        page.locator("#lines").fill("Propane,CCC")
        page.locator("#load-input").click()
        expect(page.locator("#source")).to_be_hidden()

        reset_action = page.locator("#status .status-action")
        expect(reset_action).to_be_visible()
        reset_action.focus()
        expect(reset_action).to_be_focused()
        reset_action.press("Enter")

        expect(page.locator("#status .status-action")).to_have_count(0)
        expect(page.locator("#rows tr")).to_have_count(3)
        active = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
        })""")
        self.assertNotEqual(active["tag"], "BODY")
        self.assertIn(active["id"], ("clear", "smarts", "find"))

    def test_3d_viewer_retry_handoff_and_standalone_fallback(self) -> None:
        for with_focus_js in (True, False):
            with self.subTest(with_focus_js=with_focus_js):
                page = self.browser.new_page(viewport={"width": 420, "height": 860})
                self.addCleanup(page.close)
                errors: list[str] = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                self.addCleanup(lambda errs=errors: self.assertEqual(errs, []))

                held = []
                mode = {"step": 0}
                payload = {"method": "MMFF94s", "conformers": [_synthetic_conformer(1.42, 0)]}

                def serve(route):
                    url = route.request.url
                    if url == "http://viewer.test/":
                        focus_tag = '<script src="/static/focus.js"></script>' if with_focus_js else ""
                        return route.fulfill(
                            content_type="text/html",
                            body=f"""<!doctype html><html lang="en"><meta charset="utf-8">
                            <link rel="stylesheet" href="/static/studio-viewer.css">
                            {focus_tag}
                            <script src="/static/studio-viewer.js"></script><body></body></html>""",
                        )
                    if url.startswith("http://viewer.test/static/"):
                        return route.fulfill(path=STATIC / url.split("/static/")[1])
                    if url == "http://viewer.test/api/studio/conformers":
                        step = mode["step"]
                        mode["step"] += 1
                        if step == 0:
                            if with_focus_js:
                                return route.fulfill(status=429, json={"detail": "Busy, retry shortly."})
                            return route.abort()
                        held.append(route)
                        return None
                    errors.append(url)
                    return route.abort()

                page.route("**/*", serve)
                page.goto("http://viewer.test/")
                self.assertEqual(page.evaluate("Boolean(window.ZaoFocus)"), with_focus_js)

                page.evaluate("void StudioViewer.open3D({smiles:'CO',name:'FocusTest'})")
                dialog = page.locator("#sv-conformers")
                retry_btn = page.locator(".sv-status-actions button", has_text="Retry")
                expect(retry_btn).to_be_visible()

                # Activate Retry via Enter while second error is held in flight.
                retry_btn.focus()
                retry_btn.press("Enter")
                for _ in range(100):
                    if held:
                        break
                    page.wait_for_timeout(10)
                self.assertEqual(len(held), 1)
                active_loading = page.evaluate("""() => ({
                    tag: document.activeElement?.tagName || "",
                    text: document.activeElement?.textContent || "",
                    inDialog: Boolean(document.getElementById("sv-conformers")?.contains(document.activeElement)),
                })""")
                self.assertTrue(active_loading["inDialog"], active_loading)
                self.assertNotEqual(active_loading["tag"], "BODY")

                # Second failure: focus returns to the new Retry button.
                held.pop().fulfill(status=429, json={"detail": "Still busy."})
                expect(retry_btn).to_be_visible()
                expect(retry_btn).to_be_focused()

                # Activate Try 1 conformer via Enter while success is held in flight.
                try_one_btn = page.locator(".sv-status-actions button", has_text="Try 1 conformer")
                expect(try_one_btn).to_be_visible()
                try_one_btn.focus()
                try_one_btn.press("Enter")
                for _ in range(100):
                    if held:
                        break
                    page.wait_for_timeout(10)
                self.assertEqual(len(held), 1)
                self.assertTrue(dialog.evaluate("el => el.contains(document.activeElement)"))
                self.assertNotEqual(page.evaluate("document.activeElement?.tagName"), "BODY")

                # Success: focus moves to the mounted 3D viewer stage.
                held.pop().fulfill(json=payload)
                stage = page.locator(".sv-stage")
                expect(stage).to_be_visible(timeout=15000)
                expect(stage).to_be_focused()
                self.assertTrue(dialog.evaluate("el => el.contains(document.activeElement)"))
                page.keyboard.press("Escape")
                expect(dialog).to_have_count(0)


if __name__ == "__main__":
    unittest.main()
