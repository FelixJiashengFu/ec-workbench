"""Dependency-free regression guards for accessible controls and semantic HTML."""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
STUDIO_HTML = STATIC / "studio.html"
STUDIO_JS = STATIC / "studio.js"
STUDIO_CSS = STATIC / "studio.css"
I18N_JS = STATIC / "i18n.js"
APP_JS = STATIC / "app.js"
STYLES_CSS = STATIC / "styles.css"


class _AttrsByIdParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.by_id: dict[str, dict[str, str | None]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get("id")
        if el_id:
            self.by_id[el_id] = attr_map


class AccessibleControlGuardsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = INDEX_HTML.read_text(encoding="utf-8")
        cls.studio_html = STUDIO_HTML.read_text(encoding="utf-8")
        cls.studio_js = STUDIO_JS.read_text(encoding="utf-8")
        cls.studio_css = STUDIO_CSS.read_text(encoding="utf-8")
        cls.i18n = I18N_JS.read_text(encoding="utf-8")
        cls.app = APP_JS.read_text(encoding="utf-8")
        cls.styles = STYLES_CSS.read_text(encoding="utf-8")

    def test_lang_toggle_uses_sr_only_span_without_aria_label(self):
        match = re.search(
            r'<button\b[^>]*id="btn-lang-toggle"[^>]*>(.*?)</button>',
            self.index,
            flags=re.S,
        )
        self.assertIsNotNone(match, "#btn-lang-toggle not found")
        opening_tag = match.group(0).split(">", 1)[0]
        self.assertNotIn("aria-label=", opening_tag)
        self.assertIn('<span class="sr-only" data-i18n="lang.aria">', match.group(1))

        fn_match = re.search(
            r"function updateToggleButton\(\)\s*\{(.*?)\n\s*\}",
            self.i18n,
            flags=re.S,
        )
        self.assertIsNotNone(fn_match, "updateToggleButton not found in i18n.js")
        self.assertNotIn('setAttribute("aria-label"', fn_match.group(1))

    def test_toggle_groups_have_initial_aria_pressed_and_shared_helper(self):
        self.assertIn("function syncToggleGroupPressed(", self.app)
        self.assertRegex(
            self.index,
            r'id="eng-btn-windows"[^>]*aria-pressed="true"',
        )
        self.assertRegex(
            self.index,
            r'id="eng-btn-wsl2"[^>]*aria-pressed="false"',
        )
        self.assertRegex(
            self.index,
            r'id="search-mode-lib"[^>]*aria-pressed="true"',
        )
        self.assertRegex(
            self.index,
            r'id="search-mode-new"[^>]*aria-pressed="false"',
        )
        # Helper is wired in engine switcher, search mode, cluster legend, and history chips.
        calls = re.findall(r"\bsyncToggleGroupPressed\(", self.app)
        self.assertGreaterEqual(len(calls), 5)

    def test_egmof_checkboxes_have_accessible_names(self):
        self.assertRegex(
            self.index,
            r'id="egmof-select-all-mofs"[^>]*aria-label="[^"]+"[^>]*data-i18n-aria-label="egmof\.select_all_title"',
        )
        self.assertIn('t("egmof.select_mof_aria"', self.app)

    def test_search_min_score_sets_aria_valuetext(self):
        self.assertIn("function setRangeValueText(", self.app)
        self.assertRegex(
            self.index,
            r'id="search-min-score"[^>]*aria-valuetext="[^"]+"',
        )
        fn_match = re.search(
            r"function updateSearchMinScoreVal\(\)\s*\{(.*?)\n\s*\}",
            self.app,
            flags=re.S,
        )
        self.assertIsNotNone(fn_match)
        self.assertIn("setRangeValueText(", fn_match.group(1))

    def test_search_exclude_self_has_switch_role_and_label(self):
        self.assertRegex(
            self.index,
            r'<label\b[^>]*for="search-exclude-self"',
        )
        self.assertRegex(
            self.index,
            r'<input\b[^>]*id="search-exclude-self"[^>]*role="switch"',
        )

    def test_search_mode_label_not_orphan_and_linked_via_aria_labelledby(self):
        self.assertNotIn('<label data-i18n="search.mode_label">', self.index)
        self.assertIn(
            '<span id="search-mode-label" class="field-label" data-i18n="search.mode_label">',
            self.index,
        )
        self.assertIn(
            '<div class="segmented" role="group" aria-labelledby="search-mode-label">',
            self.index,
        )

    def test_train_checkboxes_wrapped_in_fieldset_with_sr_only_legend(self):
        match = re.search(
            r'<fieldset class="checkbox-row">(.*?)</fieldset>',
            self.index,
            flags=re.S,
        )
        self.assertIsNotNone(match, "<fieldset class=\"checkbox-row\"> not found")
        body = match.group(1)
        self.assertIn('<legend class="sr-only" data-i18n="train.features_legend">', body)
        for control_id in ("tr-use-zao", "tr-search-blocks", "tr-use-mordred"):
            self.assertIn(f'id="{control_id}"', body)
        self.assertIn("fieldset.checkbox-row", self.styles)

    def test_studio_controls_localize_aria_labels_with_data_aria_en(self):
        parser = _AttrsByIdParser()
        parser.feed(self.studio_html)
        expected = {
            "find": ("名称 / SMILES / InChIKey / 骨架", "Name / SMILES / InChIKey / Scaffold"),
            "all": ("选择全部可见分子", "Select visible"),
            "format": ("导出格式", "Export format"),
            "target": ("追加目标", "Append to"),
            "provider": ("数据库", "Database"),
            "keyword": ("化合物名称或编号", "Compound name or ID"),
            "library-molecules": ("参照分子", "Reference molecule"),
        }
        for control_id, (zh_label, en_label) in expected.items():
            attrs = parser.by_id.get(control_id)
            self.assertIsNotNone(attrs, f"#{control_id} not found in studio.html")
            self.assertEqual(attrs.get("aria-label"), zh_label, f"#{control_id} Chinese default mismatch")
            self.assertEqual(attrs.get("data-aria-en"), en_label, f"#{control_id} English data-aria-en mismatch")
            self.assertRegex(zh_label, r"[\u4e00-\u9fff]")
            self.assertNotRegex(en_label, r"[\u4e00-\u9fff]")

        en_block = re.search(r"if\s*\(english\)\s*\{(.*?)\n\s*\}", self.studio_js, flags=re.S)
        self.assertIsNotNone(en_block, "if (english) block not found in studio.js")
        self.assertIn('document.querySelectorAll("[data-aria-en]")', en_block.group(1))
        self.assertIn('setAttribute("aria-label", el.dataset.ariaEn)', en_block.group(1))

    def test_studio_frame_localizes_title_with_data_i18n_title(self):
        parser = _AttrsByIdParser()
        parser.feed(self.index)
        frame = parser.by_id.get("studio-frame")
        self.assertIsNotNone(frame, "#studio-frame not found in index.html")
        self.assertEqual(frame.get("title"), "ZAO 分子工作室")
        self.assertEqual(frame.get("data-i18n-title"), "studio.frame_title")
        self.assertIn('"studio.frame_title": "ZAO 分子工作室"', self.i18n)
        self.assertIn('"studio.frame_title": "ZAO Molecular Studio"', self.i18n)

    def test_inspector_variant_copy_preserves_label_in_name_and_announces_status(self):
        parser = _AttrsByIdParser()
        parser.feed(self.studio_html)
        inspect_status = parser.by_id.get("inspect-status")
        self.assertIsNotNone(inspect_status, "#inspect-status not found in studio.html")
        self.assertEqual(inspect_status.get("role"), "status")

        loop_match = re.search(
            r'const variants = \$\("inspect-variants"\);(.*?)setInspectStatus\(result\.formula',
            self.studio_js,
            flags=re.S,
        )
        self.assertIsNotNone(loop_match, "#inspect-variants loop not found in studio.js")
        block = loop_match.group(1)
        self.assertIn("const idx = variants.children.length + 1;", block)
        self.assertIn('addBtn.setAttribute("aria-label", t("添加为新行 · 候选 ", "Add row · candidate ") + idx);', block)
        self.assertIn('replaceBtn.setAttribute("aria-label", t("替换当前行 · 候选 ", "Replace row · candidate ") + idx);', block)
        self.assertIn('view3dBtn.setAttribute("aria-label", t("3D 构象 · 候选 ", "3D conformers · candidate ") + idx);', block)
        self.assertIn('wlBtn.setAttribute("aria-label", t("发送到 WaveLens · 候选 ", "WaveLens · candidate ") + idx);', block)
        self.assertIn('copy.setAttribute("aria-label", t("复制候选结构 ","Copy candidate ") + idx);', block)
        self.assertNotIn("copy.textContent =", block)
        self.assertIn('t("已复制候选结构 ","Copied candidate ") + idx', block)
        self.assertIn("setInspectorStatus(", block)
        self.assertIn('t("请手动选择并复制 SMILES。","Select and copy the SMILES manually.")', block)

    def test_divs_with_aria_label_declare_valid_non_generic_role(self):
        prohibited_roles = {"", "generic", "none", "presentation"}

        class _DivAriaParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__(convert_charrefs=True)
                self.invalid_divs: list[tuple[int, str | None, str | None, str | None]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                if tag != "div":
                    return
                attr_map = dict(attrs)
                if "aria-label" not in attr_map:
                    return
                raw_role = (attr_map.get("role") or "").strip().lower()
                primary_role = raw_role.split()[0] if raw_role else ""
                if primary_role in prohibited_roles:
                    self.invalid_divs.append(
                        (
                            self.getpos()[0],
                            attr_map.get("id"),
                            attr_map.get("role"),
                            attr_map.get("aria-label"),
                        )
                    )

        for name, html_text in (("index.html", self.index), ("studio.html", self.studio_html)):
            parser = _DivAriaParser()
            parser.feed(html_text)
            self.assertEqual(
                parser.invalid_divs,
                [],
                f"{name} has <div> element(s) with aria-label but no valid non-generic role: {parser.invalid_divs}",
            )

    def test_grouped_badge_and_scatter_key_containers_expose_group_role_and_i18n(self):
        parser = _AttrsByIdParser()
        parser.feed(self.index)

        expected = {
            "cluster-scatter-key": ("cluster.scatter_key_aria", "特殊标记说明"),
            "clean-preview-badges": ("clean.preview_badges_aria", "原因分布"),
        }
        for el_id, (i18n_key, zh_fallback) in expected.items():
            attrs = parser.by_id.get(el_id)
            self.assertIsNotNone(attrs, f"#{el_id} not found in index.html")
            self.assertEqual(attrs.get("role"), "group", f"#{el_id} must declare role=\"group\"")
            self.assertEqual(attrs.get("aria-label"), zh_fallback, f"#{el_id} Chinese default aria-label mismatch")
            self.assertEqual(
                attrs.get("data-i18n-aria-label"),
                i18n_key,
                f"#{el_id} must bind data-i18n-aria-label={i18n_key!r}",
            )
            self.assertEqual(
                self.i18n.count(f'"{i18n_key}":'),
                2,
                f"{i18n_key} must exist in both zh and en dictionaries in i18n.js",
            )
        self.assertIn('"clean.preview_badges_aria": "原因分布"', self.i18n)
        self.assertIn('"clean.preview_badges_aria": "Reason breakdown"', self.i18n)

    def test_history_chain_card_uses_sibling_disclosure_button_not_nested_summary_buttons(self):
        fn_match = re.search(
            r"function historyChainCard\([^)]*\)\s*\{(.*?)\n  \}\n\n  async function replayHistoryChain",
            self.app,
            flags=re.S,
        )
        self.assertIsNotNone(fn_match, "historyChainCard() not found in app.js")
        body = fn_match.group(1)

        self.assertNotIn("<details", body)
        self.assertNotIn("<summary", body)
        self.assertRegex(
            body,
            r'<button\s+type="button"\s+class="history-chain-toggle"\s+aria-expanded="false"\s+aria-controls="[^"]+"',
        )
        self.assertIn('<span class="history-chain-chevron" aria-hidden="true">', body)
        self.assertRegex(
            body,
            r'<div\s+class="history-chain-steps"\s+id="[^"]+"\s+hidden>',
        )

        # Ensure replay and save-as-recipe buttons are siblings of .history-chain-toggle, not nested inside it.
        toggle_match = re.search(
            r'<button\s+type="button"\s+class="history-chain-toggle"[^>]*>(.*?)</button>',
            body,
            flags=re.S,
        )
        self.assertIsNotNone(toggle_match, ".history-chain-toggle button not found in historyChainCard()")
        self.assertNotIn("data-replay-chain", toggle_match.group(1))
        self.assertNotIn("data-save-chain-recipe", toggle_match.group(1))
        self.assertIn("data-replay-chain=", body)
        self.assertIn("data-save-chain-recipe=", body)

        # Ensure styles.css removes the old details marker rule and hides [hidden] steps panels.
        self.assertNotIn(".history-chain-summary::-webkit-details-marker", self.styles)
        self.assertIn(".history-chain-steps[hidden]", self.styles)
        self.assertIn('.history-chain-toggle[aria-expanded="true"] .history-chain-chevron', self.styles)

    def test_studio_mpo_breakdown_uses_accessible_disclosure_without_title_tooltips(self):
        self.assertIn("function createMpoScoreButton(", self.studio_js)
        self.assertIn('btn.setAttribute("aria-expanded", "false")', self.studio_js)
        self.assertIn('btn.setAttribute("aria-controls", "mpo-breakdown-popover")', self.studio_js)
        self.assertIn('trigger.setAttribute("aria-describedby", popover.id)', self.studio_js)
        self.assertIn('el.id = "mpo-breakdown-popover"', self.studio_js)
        self.assertIn('e.target.closest?.(".mpo-score-btn")', self.studio_js)
        self.assertNotIn("mpoTd.title", self.studio_js)
        self.assertNotIn("pair.title", self.studio_js)
        self.assertRegex(
            self.studio_css,
            r"#studio \.grid-scroll td\.mpo-score\s*\{[^}]*\}",
        )
        mpo_td_rule = re.search(
            r"#studio \.grid-scroll td\.mpo-score\s*\{([^}]*)\}",
            self.studio_css,
        )
        self.assertIsNotNone(mpo_td_rule)
        self.assertNotIn("cursor:help", mpo_td_rule.group(1).replace(" ", ""))
        self.assertIn("#studio button.mpo-score-btn", self.studio_css)
        self.assertIn("#mpo-breakdown-popover", self.studio_css)
        forced_colors = self.studio_css.split("@media (forced-colors: active)", 1)[1]
        self.assertIn("#mpo-breakdown-popover", forced_colors)


if __name__ == "__main__":
    unittest.main()
