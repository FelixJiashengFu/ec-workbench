"""Regression guards for keyboard focus visibility and nested file-label markup."""

from __future__ import annotations

import json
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
WAVELENS_WORKBENCH_CSS = STATIC / "wavelens" / "workbench.css"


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


class _AllFileInputLabelParser(HTMLParser):
    """Collect all <label> elements, <input type='file'> elements, and element IDs."""

    def __init__(self) -> None:
        super().__init__()
        self.all_labels: list[dict] = []
        self.file_inputs: dict[str, dict] = {}
        self.elements_by_id: dict[str, list[dict]] = {}
        self._label_stack: list[dict] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.elements_by_id.setdefault(elem_id, []).append({"tag": tag, "attrs": attr_map})
        if tag == "label":
            entry = {"attrs": attr_map, "wrapped_file_ids": []}
            self.all_labels.append(entry)
            self._label_stack.append(entry)
        elif tag == "input" and attr_map.get("type") == "file" and elem_id:
            self.file_inputs[elem_id] = attr_map
            for open_label in self._label_stack:
                open_label["wrapped_file_ids"].append(elem_id)

    def handle_endtag(self, tag: str) -> None:
        if tag == "label" and self._label_stack:
            self._label_stack.pop()


class NestedFileLabelMarkupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.html = INDEX_HTML.read_text(encoding="utf-8")
        parser = _FileLabelParser()
        parser.feed(self.html)
        self.file_labels = parser.labels
        self.doc_parser = _AllFileInputLabelParser()
        self.doc_parser.feed(self.html)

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

    def test_every_file_input_has_exactly_one_label_association(self) -> None:
        self.assertGreaterEqual(len(self.doc_parser.file_inputs), 9)
        for input_id, attrs in self.doc_parser.file_inputs.items():
            associated_labels = [
                lbl
                for lbl in self.doc_parser.all_labels
                if lbl["attrs"].get("for") == input_id or input_id in lbl["wrapped_file_ids"]
            ]
            classes = (attrs.get("class") or "").split()
            if "hidden" in classes:
                self.assertLessEqual(
                    len(associated_labels),
                    1,
                    f"hidden file input #{input_id} must not have duplicate <label> elements",
                )
            else:
                self.assertEqual(
                    len(associated_labels),
                    1,
                    f"file input #{input_id} must be associated with exactly 1 <label>, found {len(associated_labels)}",
                )

    def test_holdout_validation_file_inputs_use_aria_labelledby(self) -> None:
        expected_sources = (
            ("va-current", "va-current-title", "va-current-choose", "va-current-name", "val.current"),
            ("va-reference", "va-reference-title", "va-reference-choose", "va-reference-name", "val.reference"),
            ("va-training", "va-training-title", "va-training-choose", "va-training-name", "val.training"),
        )
        for input_id, title_id, choose_id, name_id, title_i18n in expected_sources:
            inp = self.doc_parser.file_inputs[input_id]
            labelledby_ids = (inp.get("aria-labelledby") or "").split()
            self.assertEqual(
                labelledby_ids,
                [title_id, choose_id],
                f"#{input_id} must reference [{title_id}, {choose_id}] via aria-labelledby",
            )
            self.assertEqual(inp.get("aria-describedby"), name_id)

            for ref_id in labelledby_ids:
                matches = self.doc_parser.elements_by_id.get(ref_id, [])
                self.assertEqual(len(matches), 1, f"referenced id #{ref_id} must exist uniquely in index.html")
                self.assertEqual(matches[0]["tag"], "span", f"referenced id #{ref_id} should be a <span>")

            title_el = self.doc_parser.elements_by_id[title_id][0]
            self.assertIn("va-source-title", (title_el["attrs"].get("class") or "").split())
            self.assertEqual(title_el["attrs"].get("data-i18n"), title_i18n)

            choose_el = self.doc_parser.elements_by_id[choose_id][0]
            self.assertEqual(choose_el["attrs"].get("data-i18n"), "val.choose")

        glass_css = GLASS_CSS.read_text(encoding="utf-8")
        self.assertIn(".va-source-title", glass_css)
        self.assertNotIn(".va-source > label", glass_css)


class FocusTokenAndRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.styles = STYLES_CSS.read_text(encoding="utf-8")
        self.glass = GLASS_CSS.read_text(encoding="utf-8")
        self.studio = STUDIO_CSS.read_text(encoding="utf-8")
        self.wavelens_workbench = WAVELENS_WORKBENCH_CSS.read_text(encoding="utf-8")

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
                ".recipe-review-steps:focus-visible",
            ):
                self.assertIn(sel, css, f"{name}: missing {sel}")

    def test_recipe_review_steps_scrollable_region_markup_and_i18n(self) -> None:
        html = INDEX_HTML.read_text(encoding="utf-8")
        match = re.search(r'<div\b[^>]*\bid="recipe-review-steps"[^>]*>', html)
        self.assertIsNotNone(match, "index.html: missing #recipe-review-steps container")
        tag = match.group(0)
        self.assertIn('tabindex="0"', tag)
        self.assertIn('role="region"', tag)
        self.assertIn('data-i18n-aria-label="chain.review_steps_aria"', tag)
        self.assertRegex(tag, r'\baria-label="[^"]+"')

        i18n_js = (STATIC / "i18n.js").read_text(encoding="utf-8")
        matches = re.findall(r'"chain\.review_steps_aria"\s*:\s*"[^"]+"', i18n_js)
        self.assertEqual(len(matches), 2, "i18n.js: expected zh and en entries for chain.review_steps_aria")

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
            ("wavelens/workbench.css .scroll", self.wavelens_workbench, r"(?m)^\.scroll\s*\{([^}]*)\}"),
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
            ("wavelens/workbench.css th", self.wavelens_workbench, r"(?m)^th\s*\{([^}]*)\}"),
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
            "focusFirstFocusable",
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
        self.assertRegex(focus_js, r"const ZaoFocus\s*=\s*\{[^}]*\bfocusFirstFocusable\b", "ZaoFocus must export focusFirstFocusable")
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

    def test_studio_dynamic_controls_use_zao_focus_preservation(self) -> None:
        studio_js = (STATIC / "studio.js").read_text(encoding="utf-8")

        scaffold_match = re.search(r"function renderScaffoldStrip\(\)\s*\{.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(scaffold_match, "missing renderScaffoldStrip() in studio.js")
        scaffold_body = scaffold_match.group(0)
        self.assertIn("window.ZaoFocus.preserveFocusAcrossUpdate", scaffold_body)
        self.assertIn("data-scaffold", scaffold_body)
        self.assertIn(':scope > summary', scaffold_body)

        legend_match = re.search(r"function renderColorLegend\(scale\)\s*\{.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(legend_match, "missing renderColorLegend() in studio.js")
        legend_body = legend_match.group(0)
        self.assertIn('setHidden(host, true, { useAttribute: true, fallbacks: [$("color-by"), $("plot")] })', legend_body)
        self.assertLess(
            legend_body.index('setHidden(host, true, { useAttribute: true, fallbacks: [$("color-by"), $("plot")] })'),
            legend_body.index("host.replaceChildren()"),
        )
        self.assertIn("window.ZaoFocus.preserveFocusAcrossUpdate", legend_body)
        self.assertIn("data-legend-key", legend_body)

        draw_loading_match = re.search(r"function showDrawLoading\(focusIntent = null\)\s*\{.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(draw_loading_match, "missing showDrawLoading() in studio.js")
        self.assertIn('box.setAttribute("role", "status")', draw_loading_match.group(0))
        self.assertIn("window.ZaoFocus.focusProgrammatic", draw_loading_match.group(0))

        draw_error_match = re.search(r'function showDrawError\(message = "", focusIntent = null\)\s*\{.*?\n  \}', studio_js, flags=re.S)
        self.assertIsNotNone(draw_error_match, "missing showDrawError() in studio.js")
        self.assertIn('box.setAttribute("role", "alert")', draw_error_match.group(0))
        self.assertIn("window.ZaoFocus.captureFocusIntent", draw_error_match.group(0))
        self.assertIn("restoreDrawFocus(focusIntent, { preferredEl: retryBtn })", draw_error_match.group(0))

        restore_draw_match = re.search(r"function restoreDrawFocus\(.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(restore_draw_match, "missing restoreDrawFocus() in studio.js")
        self.assertIn("window.ZaoFocus.restoreFocusFromIntent", restore_draw_match.group(0))

    def test_decimer_reconciles_rows_in_place_and_guards_progress_hiding(self) -> None:
        decimer_js = (STATIC / "decimer.js").read_text(encoding="utf-8")

        apply_sort_match = re.search(r"function applySortOrder\(\)\s*\{.*?\n    \}", decimer_js, flags=re.S)
        self.assertIsNotNone(apply_sort_match, "missing applySortOrder() in decimer.js")
        apply_sort_body = apply_sort_match.group(0)
        self.assertIn("container.children[i]", apply_sort_body)
        self.assertIn("container.insertBefore(targetEl, currentEl)", apply_sort_body)
        self.assertNotIn("container.append(", apply_sort_body)

        progress_helper_match = re.search(
            r"function setProgressElementHidden\(el, hidden\)\s*\{.*?\n    \}",
            decimer_js,
            flags=re.S,
        )
        self.assertIsNotNone(progress_helper_match, "missing setProgressElementHidden() in decimer.js")
        progress_helper_body = progress_helper_match.group(0)
        self.assertIn("window.ZaoFocus.setElementHidden", progress_helper_body)
        self.assertIn('[$("apply"), $("close"), toolbar, dialog]', progress_helper_body)
        self.assertIn("container: dialog", progress_helper_body)

        compact_match = re.search(r"function setProgressCompact\(compact\)\s*\{.*?\n    \}", decimer_js, flags=re.S)
        self.assertIsNotNone(compact_match, "missing setProgressCompact() in decimer.js")
        self.assertIn("setProgressElementHidden(stopRemainingBtn, !compact)", compact_match.group(0))

        stop_match = re.search(r"function stopProgress\(\)\s*\{.*?\n    \}", decimer_js, flags=re.S)
        self.assertIsNotNone(stop_match, "missing stopProgress() in decimer.js")
        stop_body = stop_match.group(0)
        self.assertIn("setProgressElementHidden(stopRemainingBtn, true)", stop_body)
        self.assertIn("setProgressElementHidden(progressBox, true)", stop_body)
        self.assertNotIn('progressBox.classList.add("hidden")', stop_body)
        self.assertNotIn('stopRemainingBtn.classList.add("hidden")', stop_body)

    def test_five_workbench_controls_use_zao_focus_and_busy_button_helpers(self) -> None:
        validation_js = (STATIC / "validation.js").read_text(encoding="utf-8")

        # 1. #btn-pred-multi-clear hides #pred-multi-model-panel through ZaoFocus.setElementHidden.
        multi_clear_match = re.search(
            r'\$\("btn-pred-multi-clear"\)\?\.addEventListener\("click",.*?\n  \}\);',
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(multi_clear_match, "missing #btn-pred-multi-clear click handler")
        multi_clear_body = multi_clear_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(panel, true", multi_clear_body)
        self.assertIn("fallbacks: [btn, $(\"pred-model-select\")]", multi_clear_body)
        self.assertNotIn('panel.classList.add("hidden")', multi_clear_body)

        # 2. renderMultiModelPicker wraps list re-renders in ZaoFocus.preserveFocusAcrossUpdate.
        picker_match = re.search(
            r"function renderMultiModelPicker\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(picker_match, "missing renderMultiModelPicker() in app.js")
        picker_body = picker_match.group(0)
        self.assertIn("ZaoFocus.preserveFocusAcrossUpdate(", picker_body)
        self.assertIn('itemSelector: ".multi-model-item"', picker_body)
        self.assertIn('controlSelector: ".pred-multi-model-check"', picker_body)
        self.assertIn('fallbackEl: $("btn-pred-multi-select-top")', picker_body)

        # 3. renderSessionSelector disables #btn-session-delete via ZaoFocus.setControlDisabled.
        session_match = re.search(
            r"function renderSessionSelector\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(session_match, "missing renderSessionSelector() in app.js")
        session_body = session_match.group(0)
        self.assertIn("ZaoFocus.setControlDisabled(deleteBtn", session_body)
        self.assertIn('fallbacks: [select, $("btn-session-new")]', session_body)
        self.assertNotIn("deleteBtn.disabled =", session_body)

        # 4. deleteCustomRecipe and renderCustomRecipesList preserve focus across row removal/re-render.
        del_recipe_match = re.search(
            r"function deleteCustomRecipe\(.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(del_recipe_match, "missing deleteCustomRecipe() in app.js")
        del_recipe_body = del_recipe_match.group(0)
        self.assertIn("ZaoFocus.preserveFocusAcrossUpdate(", del_recipe_body)
        self.assertIn('itemSelector: ".custom-recipe-row"', del_recipe_body)
        self.assertIn('fallbackEl: $("btn-recipe-save-profile")', del_recipe_body)

        render_recipes_match = re.search(
            r"function renderCustomRecipesList\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(render_recipes_match, "missing renderCustomRecipesList() in app.js")
        render_recipes_body = render_recipes_match.group(0)
        self.assertIn("ZaoFocus.preserveFocusAcrossUpdate(", render_recipes_body)
        self.assertIn('itemSelector: ".custom-recipe-row"', render_recipes_body)
        self.assertIn('fallbackEl: $("btn-recipe-save-profile")', render_recipes_body)

        # 5. renderPredictHoldoutBadge hides #pred-holdout-badge via ZaoFocus.setElementHidden.
        holdout_badge_match = re.search(
            r"function renderPredictHoldoutBadge\(\)\s*\{.*?\n  \}",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(holdout_badge_match, "missing renderPredictHoldoutBadge() in app.js")
        holdout_badge_body = holdout_badge_match.group(0)
        self.assertIn("ZaoFocus.setElementHidden(wrap, true", holdout_badge_body)
        self.assertIn('fallbacks: [$("pred-smiles-input"), $("btn-run-predict")]', holdout_badge_body)
        self.assertNotIn('wrap.classList.add("hidden")', holdout_badge_body)

        # 6. createHoldoutValidation receives setControlBusy and keeps #va-run focusable while pending.
        val_call_match = re.search(
            r"const validationPanel = window\.createHoldoutValidation\?\.\(\{.*?\}\);",
            self.app_js,
            flags=re.S,
        )
        self.assertIsNotNone(val_call_match, "missing createHoldoutValidation() call in app.js")
        self.assertIn("setControlBusy", val_call_match.group(0))

        self.assertIn("setControlBusy", validation_js)
        self.assertIn("window.ZaoFocus.setControlDisabled", validation_js)
        self.assertIn("window.ZaoFocus.setElementHidden", validation_js)
        self.assertIn("setControlBusy(runBtn, true", validation_js)
        self.assertIn("setControlBusy(runBtn, false)", validation_js)
        self.assertNotIn('el("run").disabled =', validation_js)
        self.assertNotIn('el("cancel").classList.toggle("hidden", !pending)', validation_js)
        run_match = re.search(r"async function run\(\)\s*\{.*?\n  \}", validation_js, flags=re.S)
        self.assertIsNotNone(run_match, "missing run() in validation.js")
        self.assertIn("if (pending || !sources.current", run_match.group(0))

    def test_source_dialog_transitions_use_zao_focus_and_live_regions(self) -> None:
        studio_js = (STATIC / "studio.js").read_text(encoding="utf-8")

        self.assertIn("window.ZaoFocus.focusFirstFocusable", studio_js)
        self.assertIn('focusFirstFocusable([$("load-input"), $("file"), $("lines"), $("dismiss")])', studio_js)
        self.assertNotIn('focusElement($("load-input") || $("file"))', studio_js)

        for fn_name in (
            "cancelSource",
            "updateCatalogToolbar",
            "setCatalogBatchBar",
            "clearImportFile",
            "updateImportPreview",
            "populateCsvMapping",
            "handleSelectedImportFile",
        ):
            match = re.search(rf"(?:async\s+)?function {fn_name}\([^)]*\)\s*\{{.*?\n  \}}", studio_js, flags=re.S)
            self.assertIsNotNone(match, f"missing {fn_name}() in studio.js")
            body = match.group(0)
            self.assertIn("setHidden(", body, f"{fn_name} must route container visibility through setHidden")
            self.assertNotRegex(body, r"\.hidden\s*=", f"{fn_name} must not assign .hidden directly")

        enqueue_match = re.search(r"function enqueueCatalogPreview\(.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(enqueue_match, "missing enqueueCatalogPreview() in studio.js")
        enqueue_body = enqueue_match.group(0)
        self.assertIn('statusEl.setAttribute("role", "status")', enqueue_body)
        self.assertIn('statusEl.setAttribute("aria-live", "polite")', enqueue_body)
        self.assertIn("window.ZaoFocus.focusProgrammatic", enqueue_body)

        error_match = re.search(r"function renderCatalogPreviewError\(.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(error_match, "missing renderCatalogPreviewError() in studio.js")
        error_body = error_match.group(0)
        self.assertIn('wrap.setAttribute("role", "alert")', error_body)
        self.assertIn("window.ZaoFocus.captureFocusIntent", error_body)
        self.assertIn("Retry 2D preview for ${targetName}", error_body)
        self.assertIn("restoreCatalogPreviewFocus(focusIntent, container, { preferredEl: retryBtn })", error_body)

        restore_match = re.search(r"function restoreCatalogPreviewFocus\(.*?\n  \}", studio_js, flags=re.S)
        self.assertIsNotNone(restore_match, "missing restoreCatalogPreviewFocus() in studio.js")
        self.assertIn("window.ZaoFocus.restoreFocusFromIntent", restore_match.group(0))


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

    def _open_studio_page(self, *, molecules_text: str = "Ethanol,CCO\nEthylamine,CCN", row_meta: dict | None = None, draw_handler=None):
        page = self.browser.new_page(viewport={"width": 1280, "height": 900})
        self.addCleanup(page.close)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        meta_by_smiles = row_meta or {}

        def analyze_payload(req_json: dict) -> dict:
            rows = []
            smarts = req_json.get("smarts")
            for i, item in enumerate(req_json["molecules"]):
                smi = item["smiles"]
                matched = ("N" in smi) if smarts else None
                extra = meta_by_smiles.get(smi, {})
                rows.append({
                    **item,
                    "index": i,
                    "valid": True,
                    "canonical": smi,
                    "formula": "C2H6O",
                    "inchi": "",
                    "inchikey": "",
                    "charge": 0,
                    "mw": 46 + i * 25,
                    "exact_mass": 46 + i * 25,
                    "logp": 0.5 + i * 0.4,
                    "tpsa": 20 + i * 5,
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
                    **extra,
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
                if draw_handler is not None:
                    return draw_handler(route)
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

        expected_count = len([line for line in molecules_text.splitlines() if line.strip()])
        page.route("**/*", serve)
        page.goto("http://studio.test/studio?lang=en")
        page.locator("#input").click()
        expect(page.locator("#source")).to_be_visible()
        page.locator("#lines").fill(molecules_text)
        page.locator("#load-input").click()
        expect(page.locator("#source")).to_be_hidden()
        expect(page.locator("#rows tr")).to_have_count(expected_count)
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

    def test_scaffold_chips_preserve_focus_across_toggle_and_removal(self) -> None:
        page = self._open_studio_page(
            molecules_text="Benzene,c1ccccc1\nToluene,Cc1ccccc1\nPyridine,c1ccncc1\nEthanol,CCO",
            row_meta={
                "c1ccccc1": {"scaffold": "c1ccccc1", "qed": 0.6},
                "Cc1ccccc1": {"scaffold": "c1ccccc1", "qed": 0.65},
                "c1ccncc1": {"scaffold": "c1ccncc1", "qed": 0.55},
                "CCO": {"scaffold": "", "qed": 0.4},
            },
        )
        strip = page.locator("#scaffold-strip")
        strip.locator(":scope > summary").click()
        expect(page.locator("#scaffold-chips .scaffold-chip")).to_have_count(2)

        benzene_chip = page.locator('#scaffold-chips .scaffold-chip[data-scaffold="c1ccccc1"]')
        pyridine_chip = page.locator('#scaffold-chips .scaffold-chip[data-scaffold="c1ccncc1"]')

        # Enter toggles aria-pressed and keeps focus on the matching data-scaffold chip.
        benzene_chip.focus()
        expect(benzene_chip).to_be_focused()
        benzene_chip.press("Enter")
        expect(benzene_chip).to_have_attribute("aria-pressed", "true")
        expect(benzene_chip).to_be_focused()
        expect(page.locator("#rows tr")).to_have_count(2)

        # Space untoggles aria-pressed and keeps focus on the matching data-scaffold chip.
        benzene_chip.press("Space")
        expect(benzene_chip).to_have_attribute("aria-pressed", "false")
        expect(benzene_chip).to_be_focused()
        expect(page.locator("#rows tr")).to_have_count(4)

        # Removing the focused scaffold moves focus to the nearest remaining chip, not BODY.
        pyridine_chip.focus()
        expect(pyridine_chip).to_be_focused()
        page.evaluate("""() => {
            const btn = document.querySelector('#rows tr[data-index="2"] input[type="checkbox"]');
            if (btn) { btn.checked = true; btn.dispatchEvent(new Event("change", { bubbles: true })); }
        }""")
        # Keep focus on pyridine chip while removing that molecule via the delete-selected handler.
        pyridine_chip.focus()
        expect(pyridine_chip).to_be_focused()
        page.evaluate("""() => {
            document.getElementById("delete-selected").dispatchEvent(new MouseEvent("click", { bubbles: true }));
        }""")
        expect(page.locator("#scaffold-chips .scaffold-chip")).to_have_count(1)
        expect(benzene_chip).to_be_focused()

        # When all scaffolds disappear while a chip is focused, focus moves to #scaffold-strip > summary.
        page.evaluate("""() => {
            for (const idx of [0, 1]) {
                const cb = document.querySelector(`#rows tr[data-index="${idx}"] input[type="checkbox"]`);
                if (cb) { cb.checked = true; cb.dispatchEvent(new Event("change", { bubbles: true })); }
            }
        }""")
        benzene_chip.focus()
        expect(benzene_chip).to_be_focused()
        page.evaluate("""() => {
            document.getElementById("delete-selected").dispatchEvent(new MouseEvent("click", { bubbles: true }));
        }""")
        expect(page.locator("#scaffold-chips .scaffold-chip")).to_have_count(0)
        expect(strip.locator(":scope > summary")).to_be_focused()

    def test_color_legend_buttons_preserve_focus_across_toggle_and_hide(self) -> None:
        page = self._open_studio_page(
            molecules_text="CleanRing,c1ccccc1\nPainsRing,c1ccncc1\nHighRo5,CCCCCCCCCC",
            row_meta={
                "c1ccccc1": {"scaffold": "c1ccccc1", "lipinski_violations": 0, "alerts": []},
                "c1ccncc1": {"scaffold": "c1ccncc1", "lipinski_violations": 1, "alerts": ["PAINS_A"]},
                "CCCCCCCCCC": {"scaffold": "", "lipinski_violations": 2, "alerts": []},
            },
        )
        color_by = page.locator("#color-by")
        color_by.select_option("lipinski")
        ro5_btn = page.locator('#plot-color-legend .legend-cat-btn[data-legend-key="ro5-0"]')
        expect(ro5_btn).to_be_visible()

        # Enter toggles Ro5 filter and keeps focus on the matching data-legend-key button.
        ro5_btn.focus()
        expect(ro5_btn).to_be_focused()
        ro5_btn.press("Enter")
        expect(ro5_btn).to_have_attribute("aria-pressed", "true")
        expect(ro5_btn).to_be_focused()
        expect(page.locator("#rows tr")).to_have_count(1)

        # Space untoggles Ro5 filter and keeps focus on the same button.
        ro5_btn.press("Space")
        expect(ro5_btn).to_have_attribute("aria-pressed", "false")
        expect(ro5_btn).to_be_focused()
        expect(page.locator("#rows tr")).to_have_count(3)

        # PAINS categorical legend button also preserves focus across toggle.
        color_by.select_option("alerts")
        clean_btn = page.locator('#plot-color-legend .legend-cat-btn[data-legend-key="pains-clean"]')
        expect(clean_btn).to_be_visible()
        clean_btn.focus()
        clean_btn.press("Enter")
        expect(clean_btn).to_have_attribute("aria-pressed", "true")
        expect(clean_btn).to_be_focused()
        clean_btn.press("Space")
        expect(clean_btn).to_have_attribute("aria-pressed", "false")
        expect(clean_btn).to_be_focused()

        # Switching to default "state" while a legend button is focused hides the legend
        # via ZaoFocus.setElementHidden and moves focus to #color-by (never BODY).
        color_by.select_option("scaffold")
        scaffold_btn = page.locator('#plot-color-legend .legend-cat-btn[data-legend-key="c1ccncc1"]')
        expect(scaffold_btn).to_be_visible()
        scaffold_btn.focus()
        expect(scaffold_btn).to_be_focused()
        # Removing the focused scaffold category moves focus to an adjacent legend button.
        page.evaluate("""() => {
            const cb = document.querySelector('#rows tr[data-index="1"] input[type="checkbox"]');
            if (cb) { cb.checked = true; cb.dispatchEvent(new Event("change", { bubbles: true })); }
        }""")
        scaffold_btn.focus()
        page.evaluate("""() => {
            document.getElementById("delete-selected").dispatchEvent(new MouseEvent("click", { bubbles: true }));
        }""")
        adjacent_btn = page.locator('#plot-color-legend .legend-cat-btn[data-legend-key="__other__"]')
        expect(adjacent_btn).to_be_focused()

        # Hiding the legend (state scale) moves focus to #color-by instead of dropping to BODY.
        page.evaluate("""() => {
            const sel = document.getElementById("color-by");
            sel.value = "state";
            sel.dispatchEvent(new Event("change", { bubbles: true }));
        }""")
        expect(page.locator("#plot-color-legend")).to_be_hidden()
        expect(color_by).to_be_focused()

    def test_picture_retry_preserves_focus_across_loading_error_success_and_user_tab(self) -> None:
        held_draws = []
        draw_mode = {"mode": "fail"}

        def handle_draw(route):
            if draw_mode["mode"] == "fail":
                return route.fulfill(status=500, json={"detail": "Draw backend unavailable"})
            if draw_mode["mode"] == "hold":
                held_draws.append(route)
                return None
            return route.fulfill(json={
                "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
                "match": None,
                "matched_atoms": [],
            })

        page = self._open_studio_page(
            molecules_text="Ethanol,CCO\nEthylamine,CCN\nPropane,CCC",
            draw_handler=handle_draw,
        )
        retry_btn = page.locator("#picture .picture-retry-btn")
        expect(retry_btn).to_be_visible()
        expect(page.locator('#picture [role="alert"]')).to_be_visible()

        # 1. Activate Retry with Enter while request is held in flight: focus stays anchored on #picture (not BODY).
        draw_mode["mode"] = "hold"
        retry_btn.focus()
        expect(retry_btn).to_be_focused()
        retry_btn.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        expect(page.locator('#picture [role="status"]')).to_be_visible()
        expect(page.locator("#picture")).to_have_attribute("aria-busy", "true")
        active_loading = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
        })""")
        self.assertEqual(active_loading["id"], "picture", active_loading)
        self.assertNotEqual(active_loading["tag"], "BODY")

        # 2. Repeated error: focus returns to the newly rendered .picture-retry-btn.
        held_draws.pop().fulfill(status=500, json={"detail": "Still unavailable"})
        expect(retry_btn).to_be_visible()
        expect(retry_btn).to_be_focused()

        # 3. Retry succeeds: focus moves to the first visible detail action (#edit).
        retry_btn.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        held_draws.pop().fulfill(json={
            "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
            "match": None,
            "matched_atoms": [],
        })
        expect(page.locator("#picture img")).to_be_visible()
        expect(page.locator("#edit")).to_be_focused()

        # 4. User tabs away to #rename while Retry is in flight: focus must NOT be stolen when request settles.
        draw_mode["mode"] = "fail"
        page.locator('#rows tr[data-index="1"] button').click()
        expect(retry_btn).to_be_visible()
        draw_mode["mode"] = "hold"
        retry_btn.focus()
        retry_btn.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        page.locator("#rename").focus()
        expect(page.locator("#rename")).to_be_focused()
        held_draws.pop().fulfill(json={
            "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
            "match": None,
            "matched_atoms": [],
        })
        expect(page.locator("#picture img")).to_be_visible()
        expect(page.locator("#rename")).to_be_focused()

        # 5. Rapid molecule switch while Retry is in flight: stale aborted retry must NOT move focus.
        draw_mode["mode"] = "fail"
        page.locator('#rows tr[data-index="2"] button').click()
        expect(retry_btn).to_be_visible()
        draw_mode["mode"] = "hold"
        retry_btn.focus()
        retry_btn.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        # Switch back to cached molecule 0 (Ethanol) while molecule 2's retry is in flight.
        row0_btn = page.locator('#rows tr[data-index="0"] button')
        row0_btn.focus()
        row0_btn.press("Enter")
        expect(page.locator("#picture img")).to_be_visible()
        held_draws.pop().fulfill(status=500, json={"detail": "Late stale error"})
        expect(row0_btn).to_be_focused()

    def _open_decimer_page(self, *, recognize_handler, inspect_handler=None):
        page = self.browser.new_page(viewport={"width": 1280, "height": 900})
        self.addCleanup(page.close)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        self.addCleanup(lambda: self.assertEqual(errors, []))

        index_html = INDEX_HTML.read_text(encoding="utf-8")
        dialog_match = re.search(r'<dialog\s+id="decimer-dialog"[^>]*>.*?</dialog>', index_html, flags=re.S)
        self.assertIsNotNone(dialog_match, "missing #decimer-dialog in index.html")
        template_match = re.search(r'<template\s+id="decimer-row-template"[^>]*>.*?</template>', index_html, flags=re.S)
        self.assertIsNotNone(template_match, "missing #decimer-row-template in index.html")
        decimer_dialog_html = dialog_match.group(0) + "\n" + template_match.group(0)

        harness_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <link rel="stylesheet" href="/static/theme.css" />
  <link rel="stylesheet" href="/static/styles.css" />
  <link rel="stylesheet" href="/static/glass.css" />
</head>
<body>
  <button type="button" id="btn-decimer-encode">Open DECIMER</button>
  <button type="button" id="btn-decimer-pred">Pred</button>
  <button type="button" id="btn-decimer-scaffold">Scaffold</button>
  <button type="button" id="btn-decimer-search">Search</button>
  {decimer_dialog_html}
  <script src="/static/i18n.js"></script>
  <script src="/static/focus.js"></script>
  <script src="/static/decimer.js"></script>
  <script>
    if (window.ZAO_I18N && typeof window.ZAO_I18N.setLang === "function") {{
      window.ZAO_I18N.setLang("en");
    }}
    window.ZAO_DECIMER.init({{
      apiJson: async (url, opts = {{}}) => {{
        const res = await fetch(url, opts);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "HTTP " + res.status);
        return data;
      }},
      createLatestRunner: () => ({{
        run: async (fn) => ({{ stale: false, result: await fn({{ signal: new AbortController().signal }}) }}),
        abort: () => {{}},
      }}),
      t: (key, vars) => (window.ZAO_I18N && typeof window.ZAO_I18N.t === "function" ? window.ZAO_I18N.t(key, vars) : key),
      tx: (s) => s,
      append: () => {{}},
      openStudio: () => {{}},
    }});
  </script>
</body>
</html>"""

        def default_inspect(route):
            req = route.request.post_data_json
            items = []
            for smi in req.get("smiles", []):
                valid = smi != "INVALID_SMILES"
                items.append({
                    "valid": valid,
                    "eligible": valid,
                    "canonical_smiles": smi if valid else "",
                    "formula": "C2H6O" if valid else "",
                    "mw": 46.07 if valid else None,
                    "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="30"/>' if valid else "",
                    "error": "" if valid else "Invalid SMILES",
                })
            return route.fulfill(json={"items": items})

        def serve(route):
            path = urlsplit(route.request.url).path
            if path == "/":
                return route.fulfill(body=harness_html, content_type="text/html; charset=utf-8")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/decimer/status":
                return route.fulfill(json={
                    "available": True,
                    "endpoint": "https://decimer.example.invalid",
                    "max_bytes": 10 * 1024 * 1024,
                })
            if path == "/api/decimer/recognize":
                return recognize_handler(route)
            if path == "/api/inspect":
                return (inspect_handler or default_inspect)(route)
            errors.append(route.request.url)
            return route.abort()

        page.route("**/*", serve)
        page.goto("http://decimer.test/")
        page.locator("#btn-decimer-encode").click()
        expect(page.locator("#decimer-dialog")).to_be_visible()
        expect(page.locator("#decimer-upload")).to_be_visible()
        return page

    def test_decimer_background_append_preserves_input_focus_and_caret_in_both_sort_modes(self) -> None:
        def ndjson_done(results):
            payload = {"type": "done", "pages": 1, "pages_processed": 1, "results": results}
            return json.dumps(payload) + "\n"

        for sort_mode, second_conf, expected_order in (
            ("order", 0.45, ["CCO", "c1ccccc1"]),
            ("confidence-asc", 0.45, ["c1ccccc1", "CCO"]),
        ):
            with self.subTest(sort_mode=sort_mode):
                held = []
                call_count = {"n": 0}

                def handle_recognize(route):
                    call_count["n"] += 1
                    if call_count["n"] == 1:
                        return route.fulfill(
                            body=ndjson_done([{
                                "smiles": "CCO",
                                "confidence": 0.92,
                                "valid": True,
                                "is_structure": True,
                                "page": 1,
                                "index": 0,
                            }]),
                            content_type="application/x-ndjson",
                        )
                    held.append(route)
                    return None

                page = self._open_decimer_page(recognize_handler=handle_recognize)
                page.locator("#decimer-file").set_input_files([
                    {"name": "page1.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n1"},
                    {"name": "page2.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n2"},
                ])
                page.locator("#decimer-consent").check()
                page.locator("#decimer-start").click()

                expect(page.locator("#decimer-results .decimer-row")).to_have_count(1)
                expect(page.locator("#decimer-stop-remaining")).to_be_visible()
                for _ in range(100):
                    if held:
                        break
                    page.wait_for_timeout(10)
                self.assertEqual(len(held), 1)

                if sort_mode != "order":
                    page.locator("#decimer-sort").select_option(sort_mode)

                # Focus the first row's SMILES input, set a caret selection, and tag the DOM node identity.
                page.evaluate("""() => {
                    const row = document.querySelector("#decimer-results .decimer-row");
                    const smilesInput = row.querySelector(".decimer-smiles-input");
                    window.__trackedRow = row;
                    window.__trackedInput = smilesInput;
                    smilesInput.focus();
                    smilesInput.setSelectionRange(1, 3);
                }""")

                # Background file completes while user is editing.
                held.pop().fulfill(
                    body=ndjson_done([{
                        "smiles": "c1ccccc1",
                        "confidence": second_conf,
                        "valid": True,
                        "is_structure": True,
                        "page": 1,
                        "index": 0,
                    }]),
                    content_type="application/x-ndjson",
                )

                expect(page.locator("#decimer-results .decimer-row")).to_have_count(2)
                expect(page.locator("#decimer-progress")).to_be_hidden()

                state = page.evaluate("""() => {
                    const rows = Array.from(document.querySelectorAll("#decimer-results .decimer-row"));
                    const smilesOrder = rows.map((r) => r.querySelector(".decimer-smiles-input").value);
                    return {
                        smilesOrder,
                        sameRowNode: rows.includes(window.__trackedRow),
                        stillFocused: document.activeElement === window.__trackedInput,
                        selectionStart: window.__trackedInput.selectionStart,
                        selectionEnd: window.__trackedInput.selectionEnd,
                    };
                }""")
                self.assertEqual(state["smilesOrder"], expected_order)
                self.assertTrue(state["sameRowNode"], state)
                self.assertTrue(state["stillFocused"], state)
                self.assertEqual(state["selectionStart"], 1, state)
                self.assertEqual(state["selectionEnd"], 3, state)

    def test_decimer_auto_completion_moves_focus_from_stop_remaining_button(self) -> None:
        def ndjson_done(results):
            payload = {"type": "done", "pages": 1, "pages_processed": 1, "results": results}
            return json.dumps(payload) + "\n"

        for first_smiles, expected_focus_id in (
            ("CCO", "decimer-apply"),
            ("INVALID_SMILES", "decimer-close"),
        ):
            with self.subTest(expected_focus_id=expected_focus_id):
                held = []
                call_count = {"n": 0}

                def handle_recognize(route):
                    call_count["n"] += 1
                    if call_count["n"] == 1:
                        return route.fulfill(
                            body=ndjson_done([{
                                "smiles": first_smiles,
                                "confidence": 0.95 if first_smiles != "INVALID_SMILES" else 0.3,
                                "valid": first_smiles != "INVALID_SMILES",
                                "is_structure": True,
                                "page": 1,
                                "index": 0,
                            }]),
                            content_type="application/x-ndjson",
                        )
                    held.append(route)
                    return None

                page = self._open_decimer_page(recognize_handler=handle_recognize)
                page.locator("#decimer-file").set_input_files([
                    {"name": "page1.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n1"},
                    {"name": "page2.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n2"},
                ])
                page.locator("#decimer-consent").check()
                page.locator("#decimer-start").click()

                expect(page.locator("#decimer-results .decimer-row")).to_have_count(1)
                stop_btn = page.locator("#decimer-stop-remaining")
                expect(stop_btn).to_be_visible()
                if expected_focus_id == "decimer-apply":
                    expect(page.locator("#decimer-apply")).to_be_enabled()
                else:
                    expect(page.locator("#decimer-apply")).to_be_disabled()

                for _ in range(100):
                    if held:
                        break
                    page.wait_for_timeout(10)
                self.assertEqual(len(held), 1)

                stop_btn.focus()
                expect(stop_btn).to_be_focused()

                held.pop().fulfill(
                    body=ndjson_done([{
                        "smiles": "INVALID_SMILES" if expected_focus_id == "decimer-close" else "CCN",
                        "confidence": 0.3 if expected_focus_id == "decimer-close" else 0.9,
                        "valid": expected_focus_id != "decimer-close",
                        "is_structure": True,
                        "page": 1,
                        "index": 0,
                    }]),
                    content_type="application/x-ndjson",
                )

                expect(page.locator("#decimer-progress")).to_be_hidden()
                expect(stop_btn).to_be_hidden()
                expect(page.locator(f"#{expected_focus_id}")).to_be_focused()
                self.assertNotEqual(page.evaluate("document.activeElement?.tagName"), "BODY")


@unittest.skipUnless(sync_playwright, "optional Playwright browser checks")
class WorkbenchFocusStandardizationBrowserTests(unittest.TestCase):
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

    def _open_workbench_page(
        self,
        *,
        init_storage: dict[str, str] | None = None,
        models: list[dict] | None = None,
        validate_handler=None,
    ):
        context = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.addCleanup(context.close)
        storage_items = {"zao-lang": "en", **(init_storage or {})}
        init_lines = [
            f"localStorage.setItem({json.dumps(k)}, {json.dumps(v)});"
            for k, v in storage_items.items()
        ]
        context.add_init_script("\n".join(init_lines))
        page = context.new_page()
        page.set_default_timeout(5000)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        self.addCleanup(lambda: self.assertEqual(errors, []))

        models_state = {"items": list(models) if models is not None else []}

        def serve(route):
            path = urlsplit(route.request.url).path
            if path == "/":
                return route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return route.fulfill(json={
                    "workbench_version": "0.7.0",
                    "windows": {"zao": "0.1.0"},
                    "models": models_state["items"],
                })
            if path == "/api/system/telemetry":
                return route.fulfill(json={"windows": {"zao": "0.1.0"}})
            if path == "/api/queue":
                return route.fulfill(json={
                    "running": None, "queued": [], "background": [], "total": 0, "active_total": 0,
                })
            if path == "/api/history":
                return route.fulfill(json={
                    "stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0},
                    "records": [],
                })
            if path in ("/api/presets", "/api/egmof/status", "/api/libraries"):
                return route.fulfill(json={"libraries": []})
            if path == "/api/parse-csv":
                return route.fulfill(json={
                    "columns": ["name", "smiles", "logS"],
                    "smiles_col": "smiles",
                    "rows": [
                        {"name": "Ethanol", "smiles": "CCO", "logS": "-0.77"},
                        {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": "-1.60"},
                    ],
                })
            if path == "/api/holdout/validate" and validate_handler is not None:
                return validate_handler(route)
            return route.fulfill(json={})

        page.route("http://workbench.test/**", serve)
        page.goto("http://workbench.test/")
        page.wait_for_selector("#tab-btn-train")
        return page, models_state

    def test_predict_multi_model_clear_and_rerender_preserve_focus(self) -> None:
        models = [
            {"name": "model_alpha", "task_type": "regression", "engine": "windows", "metrics": {"r2": 0.91}},
            {"name": "model_beta", "task_type": "regression", "engine": "windows", "metrics": {"r2": 0.88}},
            {"name": "model_gamma", "task_type": "regression", "engine": "windows", "metrics": {"r2": 0.84}},
        ]
        page, _ = self._open_workbench_page(models=models)
        page.locator("#tab-btn-train").click()
        toggle_btn = page.locator("#btn-toggle-multi-model")
        toggle_btn.click()
        expect(page.locator("#pred-multi-model-panel")).to_be_visible()
        expect(page.locator("#pred-multi-model-list .pred-multi-model-check")).to_have_count(3)

        # Focus model_beta checkbox, toggle via Space, and trigger a full re-render via lang change.
        beta_cb = page.locator('#pred-multi-model-list .pred-multi-model-check[value="model_beta"]')
        beta_cb.focus()
        expect(beta_cb).to_be_focused()
        beta_cb.press("Space")
        expect(beta_cb).to_be_checked()
        page.evaluate('window.dispatchEvent(new CustomEvent("zao-lang-change"))')
        expect(beta_cb).to_be_focused()
        expect(beta_cb).to_be_checked()

        # Activate #btn-pred-multi-clear via Enter: panel hides and focus moves to #btn-toggle-multi-model.
        clear_btn = page.locator("#btn-pred-multi-clear")
        clear_btn.focus()
        expect(clear_btn).to_be_focused()
        clear_btn.press("Enter")
        expect(page.locator("#pred-multi-model-panel")).to_be_hidden()
        expect(toggle_btn).to_have_attribute("aria-expanded", "false")
        expect(toggle_btn).to_be_focused()

    def test_session_delete_second_to_last_moves_focus_to_session_select(self) -> None:
        sessions_payload = json.dumps({
            "activeSessionId": "sess_two",
            "sessions": [
                {"id": "default", "name": "Default Session", "createdAt": 1, "updatedAt": 1},
                {"id": "sess_two", "name": "Second Session", "createdAt": 2, "updatedAt": 2},
            ],
        })
        page, _ = self._open_workbench_page(
            init_storage={"zao-workbench-sessions-v1": sessions_payload},
        )
        page.on("dialog", lambda dialog: dialog.accept())
        delete_btn = page.locator("#btn-session-delete")
        expect(delete_btn).to_be_enabled()
        delete_btn.focus()
        expect(delete_btn).to_be_focused()
        delete_btn.press("Enter")

        expect(delete_btn).to_be_disabled()
        expect(page.locator("#session-select")).to_be_focused()
        self.assertEqual(page.evaluate("document.activeElement?.id"), "session-select")

    def test_custom_recipe_delete_moves_focus_to_adjacent_then_save_profile(self) -> None:
        recipes_payload = json.dumps([
            {"id": "rec_1", "name": "Recipe One", "steps": [{"target": "encode", "autoRun": True, "params": {}}]},
            {"id": "rec_2", "name": "Recipe Two", "steps": [{"target": "encode", "autoRun": True, "params": {}}]},
            {"id": "rec_3", "name": "Recipe Three", "steps": [{"target": "encode", "autoRun": True, "params": {}}]},
        ])
        page, _ = self._open_workbench_page(
            init_storage={"zao-workbench-custom-recipes-v1": recipes_payload},
        )
        page.locator("#tab-btn-history").click()
        expect(page.locator("#custom-recipes-list .custom-recipe-row")).to_have_count(3)

        # Delete first recipe: focus moves to the adjacent second recipe's delete button.
        del1 = page.locator('[data-del-custom-recipe="rec_1"]')
        del1.focus()
        expect(del1).to_be_focused()
        del1.press("Enter")
        expect(page.locator("#custom-recipes-list .custom-recipe-row")).to_have_count(2)
        expect(page.locator('[data-del-custom-recipe="rec_2"]')).to_be_focused()

        # Delete second recipe: focus moves to the remaining third recipe's delete button.
        page.keyboard.press("Enter")
        expect(page.locator("#custom-recipes-list .custom-recipe-row")).to_have_count(1)
        expect(page.locator('[data-del-custom-recipe="rec_3"]')).to_be_focused()

        # Delete last recipe: focus falls back to #btn-recipe-save-profile (never BODY).
        page.keyboard.press("Enter")
        expect(page.locator("#custom-recipes-list .custom-recipe-row")).to_have_count(0)
        expect(page.locator("#btn-recipe-save-profile")).to_be_focused()

    def test_predict_clear_holdout_badge_moves_focus_to_smiles_input(self) -> None:
        page, _ = self._open_workbench_page()
        page.locator("#tab-btn-train").click()
        page.locator("#pred-file-input").set_input_files({
            "name": "holdout.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,logS\nEthanol,CCO,-0.77\nAspirin,CC(=O)Oc1ccccc1C(=O)O,-1.60\n",
        })
        badge = page.locator("#pred-holdout-badge")
        expect(badge).to_be_visible()
        clear_btn = page.locator("#btn-pred-clear-holdout")
        clear_btn.focus()
        expect(clear_btn).to_be_focused()
        clear_btn.press("Enter")

        expect(badge).to_be_hidden()
        expect(page.locator("#pred-smiles-input")).to_be_focused()

    def test_holdout_validation_busy_run_blocks_duplicates_and_preserves_focus(self) -> None:
        held_routes = []
        request_count = {"n": 0}

        def handle_validate(route):
            request_count["n"] += 1
            held_routes.append(route)

        report_payload = {
            "task_type": "regression",
            "sha256": {"current": "abc123"},
            "python_version": "3.12",
            "workbench_version": "0.7.0",
            "method": {"min_units": 5},
            "audit": {
                "paired": False,
                "grouping": "murcko",
                "n_input": 2,
                "n_evaluated": 2,
                "n_excluded": 0,
                "n_duplicates": 0,
                "n_acyclic": 0,
                "has_group_column": False,
            },
            "statistics": {
                "seed": 42,
                "resamples": 1000,
                "n_groups": 2,
                "metrics": {
                    "mae": {"estimate": 0.12, "lower": 0.05, "upper": 0.20},
                },
            },
            "training": None,
            "rows": [
                {
                    "row": 1, "name": "Ethanol", "smiles": "CCO", "canonical": "CCO",
                    "scaffold": "", "group": "g1", "actual": "-0.77", "prediction": "-0.65",
                    "residual_a": 0.12, "loss_a": 0.12, "included": True,
                    "overlap": "new_scaffold", "excluded_reason": "",
                },
            ],
        }

        page, _ = self._open_workbench_page(validate_handler=handle_validate)
        page.locator("#tab-btn-train").click()
        page.locator("#holdout-validation > summary").click()
        page.locator("#va-current").set_input_files({
            "name": "current.csv",
            "mimeType": "text/csv",
            "buffer": b"name,smiles,prediction,actual\nEthanol,CCO,-0.65,-0.77\nAspirin,CC(=O)Oc1ccccc1C(=O)O,-1.50,-1.60\n",
        })
        run_btn = page.locator("#va-run")
        cancel_btn = page.locator("#va-cancel")
        status_el = page.locator("#va-status")
        expect(run_btn).to_be_enabled()

        # 1. Start validation via Enter: #va-run stays focused with aria-disabled="true" and aria-busy="true".
        run_btn.focus()
        expect(run_btn).to_be_focused()
        run_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(request_count["n"], 1)
        expect(run_btn).to_be_focused()
        expect(run_btn).to_have_attribute("aria-disabled", "true")
        expect(run_btn).to_have_attribute("aria-busy", "true")
        self.assertFalse(run_btn.evaluate("el => el.disabled"))
        expect(cancel_btn).to_be_visible()
        self.assertTrue((status_el.text_content() or "").strip())

        # Duplicate submissions via Enter or form submit must be blocked while pending.
        run_btn.press("Enter")
        page.evaluate('document.getElementById("va-settings").requestSubmit()')
        page.wait_for_timeout(50)
        self.assertEqual(request_count["n"], 1)
        expect(run_btn).to_be_focused()

        # Completion restores idle state and preserves focus on #va-run.
        held_routes.pop().fulfill(json=report_payload)
        expect(page.locator("#va-results")).to_be_visible()
        expect(cancel_btn).to_be_hidden()
        expect(run_btn).not_to_have_attribute("aria-disabled", "true")
        expect(run_btn).not_to_have_attribute("aria-busy", "true")
        expect(run_btn).to_be_focused()

        # 2. Error path clears busy state and never drops focus to BODY.
        run_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(request_count["n"], 2)
        held_routes.pop().fulfill(status=500, json={"detail": "Validation failed"})
        expect(cancel_btn).to_be_hidden()
        expect(status_el).to_have_class(re.compile(r"\bva-error\b"))
        expect(run_btn).not_to_have_attribute("aria-busy", "true")
        expect(run_btn).to_be_focused()

        # 3. Cancel path via #va-cancel hides cancel button and moves focus to #va-run (never BODY).
        run_btn.press("Enter")
        for _ in range(100):
            if held_routes:
                break
            page.wait_for_timeout(10)
        self.assertEqual(request_count["n"], 3)
        expect(cancel_btn).to_be_visible()
        cancel_btn.focus()
        expect(cancel_btn).to_be_focused()
        cancel_btn.press("Enter")
        held_routes.clear()
        expect(cancel_btn).to_be_hidden()
        expect(run_btn).not_to_have_attribute("aria-busy", "true")
        expect(run_btn).to_be_focused()

    def test_focus_first_focusable_skips_disabled_and_hidden_candidates(self) -> None:
        page = self._open_studio_page()
        result = page.evaluate("""() => {
            const host = document.createElement("div");
            host.innerHTML = `
                <button id="ff-disabled" disabled>Disabled</button>
                <button id="ff-hidden" hidden>Hidden</button>
                <button id="ff-valid">Valid</button>
                <button id="ff-second">Second</button>
            `;
            document.body.appendChild(host);
            const ok = window.ZaoFocus.focusFirstFocusable([
                null,
                document.getElementById("ff-disabled"),
                document.getElementById("ff-hidden"),
                document.getElementById("ff-valid"),
                document.getElementById("ff-second"),
            ]);
            const focusedId = document.activeElement?.id || "";
            const noneOk = window.ZaoFocus.focusFirstFocusable([
                document.getElementById("ff-disabled"),
                document.getElementById("ff-hidden"),
            ]);
            host.remove();
            return { ok, focusedId, noneOk };
        }""")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["focusedId"], "ff-valid", result)
        self.assertFalse(result["noneOk"], result)

    def test_source_catalog_preview_retry_focus_and_live_regions(self) -> None:
        held_draws = []
        draw_mode = {"mode": "ok"}

        def handle_draw(route):
            if draw_mode["mode"] == "hold":
                held_draws.append(route)
                return None
            if draw_mode["mode"] == "fail":
                return route.fulfill(status=500, json={"detail": "Draw backend unavailable"})
            return route.fulfill(json={
                "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
                "match": None,
                "matched_atoms": [],
            })

        page = self._open_studio_page(draw_handler=handle_draw)
        expect(page.locator("#picture img")).to_be_visible()
        draw_mode["mode"] = "hold"

        page.route(
            "**/api/studio/lookup",
            lambda route: route.fulfill(json={
                "molecules": [
                    {
                        "source": "pubchem",
                        "id": "2244",
                        "name": "Aspirin",
                        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                        "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244",
                    },
                    {
                        "source": "pubchem",
                        "id": "702",
                        "name": "",
                        "smiles": "CCCCO",
                        "url": "https://pubchem.ncbi.nlm.nih.gov/compound/702",
                    },
                ],
            }),
        )

        page.locator("#catalog").click()
        expect(page.locator("#source")).to_be_visible()
        page.locator("#keyword").fill("aspirin")
        page.locator("#lookup-form button").click()
        expect(page.locator("#hits .hit")).to_have_count(2)

        first_hit = page.locator("#hits .hit").nth(0)
        first_summary = first_hit.locator(".hit-preview > summary")
        first_box = first_hit.locator(".hit-preview-box")
        first_retry = first_hit.locator(".hit-preview-retry")

        # 1. Open preview: loading status uses role="status" + aria-live="polite" and aria-busy="true".
        first_summary.click()
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        expect(first_box).to_have_attribute("aria-busy", "true")
        loading_status = first_box.locator('.hit-preview-loading[role="status"][aria-live="polite"]')
        expect(loading_status).to_be_visible()

        # 2. First draw fails: error box has role="alert" and retry has compound aria-label.
        held_draws.pop().fulfill(status=500, json={"detail": "Render failed"})
        expect(first_box).to_have_attribute("aria-busy", "false")
        expect(first_hit.locator('.hit-preview-error[role="alert"]')).to_be_visible()
        expect(first_retry).to_have_attribute("aria-label", "Retry 2D preview for Aspirin")

        # 3. Activate Retry via Enter: focus stays anchored on .hit-preview-box inside .hit while loading.
        first_retry.focus()
        expect(first_retry).to_be_focused()
        first_retry.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        expect(first_box).to_have_attribute("aria-busy", "true")
        expect(loading_status).to_be_visible()
        active_loading = page.evaluate("""() => {
            const hit = document.querySelectorAll("#hits .hit")[0];
            return {
                tag: document.activeElement?.tagName || "",
                cls: document.activeElement?.className || "",
                inHit: Boolean(hit?.contains(document.activeElement)),
            };
        }""")
        self.assertTrue(active_loading["inHit"], active_loading)
        self.assertIn("hit-preview-box", active_loading["cls"])
        self.assertNotEqual(active_loading["tag"], "BODY")

        # 4. Repeated failure: focus returns to the rebuilt .hit-preview-retry button.
        held_draws.pop().fulfill(status=500, json={"detail": "Still failing"})
        expect(first_retry).to_be_visible()
        expect(first_retry).to_be_focused()

        # 5. Retry succeeds: focus moves to the card's summary element.
        first_retry.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        held_draws.pop().fulfill(json={
            "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
            "match": None,
            "matched_atoms": [],
        })
        expect(first_box.locator("img")).to_be_visible()
        expect(first_summary).to_be_focused()

        # 6. Second card has empty name -> SMILES fallback in aria-label, and tabbing away during retry is respected.
        second_hit = page.locator("#hits .hit").nth(1)
        second_summary = second_hit.locator(".hit-preview > summary")
        second_retry = second_hit.locator(".hit-preview-retry")
        second_summary.click()
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        held_draws.pop().fulfill(status=500, json={"detail": "Failed"})
        expect(second_retry).to_have_attribute("aria-label", "Retry 2D preview for CCCCO")

        second_retry.focus()
        second_retry.press("Enter")
        for _ in range(100):
            if held_draws:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_draws), 1)
        page.locator("#keyword").focus()
        expect(page.locator("#keyword")).to_be_focused()
        held_draws.pop().fulfill(json={
            "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"/>',
            "match": None,
            "matched_atoms": [],
        })
        expect(second_hit.locator(".hit-preview-box img")).to_be_visible()
        expect(page.locator("#keyword")).to_be_focused()

    def test_source_conflict_clear_lines_and_import_panels_preserve_focus(self) -> None:
        page = self._open_studio_page()
        page.route(
            "**/api/parse-csv",
            lambda route: route.fulfill(json={
                "columns": ["smiles", "name"],
                "smiles_col": "smiles",
                "name_col": "name",
                "rows": [{"smiles": "CCO", "name": "Ethanol"}],
            }),
        )

        page.locator("#input").click()
        expect(page.locator("#source")).to_be_visible()

        # 1. Conflict with an invalid file so #load-input is disabled after clearing pasted text.
        page.locator("#file").set_input_files({
            "name": "bad.txt",
            "mimeType": "text/plain",
            "buffer": b"not a structure file",
        })
        page.locator("#lines").fill("Ethanol,CCO")
        expect(page.locator("#input-conflict")).to_be_visible()

        clear_lines_btn = page.locator("#conflict-clear-lines")
        clear_lines_btn.focus()
        expect(clear_lines_btn).to_be_focused()
        clear_lines_btn.press("Enter")

        expect(page.locator("#input-conflict")).to_be_hidden()
        expect(page.locator("#load-input")).to_be_disabled()
        active_after_conflict = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inSource: Boolean(document.getElementById("source")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_after_conflict["inSource"], active_after_conflict)
        self.assertNotEqual(active_after_conflict["tag"], "BODY")
        self.assertEqual(active_after_conflict["id"], "file")

        # 2. Select a valid CSV file so #file-selected-bar, #csv-mapping, and #import-preview are shown.
        page.locator("#file").set_input_files({
            "name": "sample.csv",
            "mimeType": "text/csv",
            "buffer": b"smiles,name\nCCO,Ethanol\n",
        })
        expect(page.locator("#file-selected-bar")).to_be_visible()
        expect(page.locator("#csv-mapping")).to_be_visible()
        expect(page.locator("#import-preview")).to_be_visible()

        # Focus inside #csv-mapping and clear file via #clear-file: focus stays inside #source-input.
        page.locator("#csv-smiles-col").focus()
        expect(page.locator("#csv-smiles-col")).to_be_focused()
        page.evaluate("""() => {
            document.getElementById("clear-file").dispatchEvent(new MouseEvent("click", { bubbles: true }));
        }""")
        expect(page.locator("#file-selected-bar")).to_be_hidden()
        expect(page.locator("#csv-mapping")).to_be_hidden()
        expect(page.locator("#import-preview")).to_be_hidden()
        expect(page.locator("#file")).to_be_focused()

        # 3. Focus inside #import-preview (#import-dedupe) then clear pasted text: focus moves inside #source-input.
        page.locator("#lines").fill("Ethanol,CCO")
        expect(page.locator("#import-preview")).to_be_visible()
        page.locator("#import-dedupe").focus()
        expect(page.locator("#import-dedupe")).to_be_focused()
        page.evaluate("""() => {
            const ta = document.getElementById("lines");
            ta.value = "";
            ta.dispatchEvent(new Event("input", { bubbles: true }));
        }""")
        expect(page.locator("#import-preview")).to_be_hidden()
        active_after_preview = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inSourceInput: Boolean(document.getElementById("source-input")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_after_preview["inSourceInput"], active_after_preview)
        self.assertNotEqual(active_after_preview["tag"], "BODY")

    def test_source_catalog_batch_bar_and_toolbar_hide_preserve_focus(self) -> None:
        page = self._open_studio_page()
        held_lookups = []

        def handle_lookup(route):
            held_lookups.append(route)

        page.route("**/api/studio/lookup", handle_lookup)
        page.locator("#catalog").click()
        expect(page.locator("#source")).to_be_visible()

        # 1. Cancel a running multi-query batch while focused on #catalog-batch-cancel.
        page.locator("#keyword").fill("aspirin,caffeine")
        page.locator("#keyword").focus()
        page.locator("#lookup-form").evaluate("form => form.requestSubmit()")
        expect(page.locator("#catalog-batch-bar")).to_be_visible()
        for _ in range(100):
            if held_lookups:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_lookups), 1)

        cancel_btn = page.locator("#catalog-batch-cancel")
        cancel_btn.focus()
        expect(cancel_btn).to_be_focused()
        cancel_btn.press("Enter")
        # Release the aborted request cleanly
        if held_lookups:
            held_lookups.pop().abort()

        expect(page.locator("#catalog-batch-bar")).to_be_hidden()
        active_after_cancel = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inSource: Boolean(document.getElementById("source")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_after_cancel["inSource"], active_after_cancel)
        self.assertNotEqual(active_after_cancel["tag"], "BODY")
        self.assertIn(active_after_cancel["id"], ("keyword", "dismiss"))

        # 2. Complete a multi-query batch while focused on #catalog-batch-cancel.
        page.locator("#keyword").fill("ibuprofen,naproxen")
        page.locator("#keyword").focus()
        page.locator("#lookup-form").evaluate("form => form.requestSubmit()")
        expect(page.locator("#catalog-batch-bar")).to_be_visible()
        for _ in range(100):
            if held_lookups:
                break
            page.wait_for_timeout(10)
        self.assertEqual(len(held_lookups), 1)
        cancel_btn.focus()
        expect(cancel_btn).to_be_focused()

        held_lookups.pop().fulfill(json={
            "molecules": [{
                "source": "pubchem",
                "id": "3672",
                "name": "Ibuprofen",
                "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672",
            }],
        })
        for _ in range(200):
            if held_lookups:
                break
            page.wait_for_timeout(20)
        self.assertEqual(len(held_lookups), 1)
        held_lookups.pop().fulfill(json={
            "molecules": [{
                "source": "pubchem",
                "id": "156391",
                "name": "Naproxen",
                "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/156391",
            }],
        })

        expect(page.locator("#catalog-batch-bar")).to_be_hidden()
        expect(page.locator("#catalog-toolbar")).to_be_visible()
        active_after_complete = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inSource: Boolean(document.getElementById("source")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_after_complete["inSource"], active_after_complete)
        self.assertNotEqual(active_after_complete["tag"], "BODY")
        self.assertIn(active_after_complete["id"], ("keyword", "dismiss"))

        # 3. Hiding #catalog-toolbar when a subsequent search returns zero hits moves focus off #catalog-preview-all.
        page.locator("#keyword").fill("nonexistent_compound_xyz")
        page.locator("#catalog-preview-all").focus()
        expect(page.locator("#catalog-preview-all")).to_be_focused()
        page.locator("#lookup-form").evaluate("form => form.requestSubmit()")
        for _ in range(200):
            if held_lookups:
                break
            page.wait_for_timeout(20)
        self.assertEqual(len(held_lookups), 1)
        held_lookups.pop().fulfill(json={"molecules": []})

        expect(page.locator("#catalog-toolbar")).to_be_hidden()
        active_after_toolbar = page.evaluate("""() => ({
            id: document.activeElement?.id || "",
            tag: document.activeElement?.tagName || "",
            inSource: Boolean(document.getElementById("source")?.contains(document.activeElement)),
        })""")
        self.assertTrue(active_after_toolbar["inSource"], active_after_toolbar)
        self.assertNotEqual(active_after_toolbar["tag"], "BODY")


if __name__ == "__main__":
    unittest.main()
