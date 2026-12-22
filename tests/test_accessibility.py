"""Dependency-free accessibility guards for SVG labels, charts, and data tables."""

from __future__ import annotations

import ast
import html
from html.parser import HTMLParser
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error as PlaywrightError, sync_playwright
except ImportError:
    PlaywrightError = Exception
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = ROOT / "app" / "server.py"
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
WAVELENS_HTML = STATIC / "wavelens.html"
STUDIO_HTML = STATIC / "studio.html"
I18N_JS = STATIC / "i18n.js"
WAVELENS_UI_MJS = STATIC / "wavelens" / "ui.mjs"
APP_JS = STATIC / "app.js"
STYLES_CSS = STATIC / "styles.css"
GLASS_CSS = STATIC / "glass.css"
THEME_CSS = STATIC / "theme.css"
STUDIO_CSS = STATIC / "studio.css"
THEORY_JS = STATIC / "theory.js"
THEORY_EN_JS = STATIC / "theory_en.js"
ARCH_2D_HTML = ROOT / "docs" / "architecture" / "zao_architecture_2d.html"


def _load_annotate_svg_label():
    """Load annotate_svg_label directly from pure-stdlib app/system_probes.py."""
    from app.system_probes import annotate_svg_label

    return annotate_svg_label


def _node_eval(js_expr: str):
    node = shutil.which("node")
    if node is None:
        raise unittest.SkipTest("node is not installed")
    proc = subprocess.run(
        [node, "-e", js_expr],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"node evaluation failed:\n{proc.stderr}")
    return json.loads(proc.stdout)


class BackendSvgLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.annotate = staticmethod(_load_annotate_svg_label())
        cls.server_src = SERVER_PY.read_text(encoding="utf-8")

    def test_injects_role_aria_label_and_title_with_xml_prolog(self):
        raw = (
            "<?xml version='1.0' encoding='iso-8859-1'?>\n"
            "<svg version='1.1' baseProfile='full'\n"
            "     xmlns='http://www.w3.org/2000/svg' width='190px' height='125px'>\n"
            "<path d='M0,0 L10,10'/></svg>"
        )
        out = self.annotate(raw, 'Aspirin <"A&B">')
        self.assertIn('role="img"', out)
        self.assertIn('aria-label="Aspirin &lt;&quot;A&amp;B&quot;&gt;"', out)
        self.assertIn("<title>Aspirin &lt;&quot;A&amp;B&quot;&gt;</title>", out)
        self.assertTrue(out.startswith("<?xml"))

    def test_leaves_svg_unchanged_when_label_missing(self):
        raw = "<svg width='100' height='100'><rect/></svg>"
        self.assertEqual(self.annotate(raw, None), raw)
        self.assertEqual(self.annotate(raw, "   "), raw)

    def test_replaces_existing_label_and_title_without_duplicates(self):
        raw = '<svg width="100" role="presentation" aria-label="old"><title>old</title><g/></svg>'
        out = self.annotate(raw, "Caffeine")
        self.assertEqual(out.count('role="img"'), 1)
        self.assertEqual(out.count("aria-label="), 1)
        self.assertEqual(out.count("<title>"), 1)
        self.assertIn('aria-label="Caffeine"', out)
        self.assertIn("<title>Caffeine</title>", out)

    def test_mol_to_svg_signature_and_all_callers_pass_label(self):
        self.assertRegex(
            self.server_src,
            r"def mol_to_svg\([^)]*label\s*:\s*str\s*\|\s*None\s*=\s*None",
        )
        calls = re.findall(r"mol_to_svg\(([^)]*)\)", self.server_src)
        # 1 definition + 5 callers (including GET /api/cluster/members)
        caller_args = [c for c in calls if "mol:" not in c]
        self.assertEqual(len(caller_args), 5, f"Expected 5 mol_to_svg callers, found {len(caller_args)}")
        for arg_str in caller_args:
            self.assertIn("label=", arg_str, f"mol_to_svg caller missing label=: {arg_str}")


class TableSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_all_seven_index_tables_have_caption_and_scope_col(self):
        tables = re.findall(r"<table\b[^>]*>.*?</table>", self.index, flags=re.S)
        self.assertEqual(len(tables), 11, f"Expected 11 tables in index.html, found {len(tables)}")
        for idx, table in enumerate(tables, start=1):
            self.assertRegex(
                table,
                r'<caption\s+class="sr-only"\s+data-i18n="[^"]+"',
                f"Table #{idx} in index.html missing localized sr-only caption",
            )
            ths = re.findall(r"<th\b[^>]*>", table)
            self.assertGreater(len(ths), 0, f"Table #{idx} has no <th> headers")
            for th in ths:
                self.assertIn('scope="col"', th, f"Table #{idx} header missing scope='col': {th}")

    def test_theory_symbol_tables_have_caption_and_scope_col(self):
        zh = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(THEORY_JS))}).SECTIONS))")
        en = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(THEORY_EN_JS))}).SECTIONS_EN))")
        for lang, sections in (("zh", zh), ("en", en)):
            tables = []
            for sec in sections:
                tables.extend(re.findall(r"<table\b[^>]*>.*?</table>", sec["html"], flags=re.S))
            self.assertGreaterEqual(len(tables), 3, f"{lang}: expected at least 3 symbol tables")
            for idx, table in enumerate(tables, start=1):
                self.assertIn('<caption class="sr-only">', table, f"{lang} table #{idx} missing sr-only caption")
                ths = re.findall(r"<th\b[^>]*>", table)
                self.assertEqual(len(ths), 3)
                for th in ths:
                    self.assertIn('scope="col"', th, f"{lang} table #{idx} header missing scope='col': {th}")


class ChartAndLiveRegionTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")
        self.app_js = APP_JS.read_text(encoding="utf-8")
        self.styles_css = STYLES_CSS.read_text(encoding="utf-8")
        self.glass_css = GLASS_CSS.read_text(encoding="utf-8")

    def test_all_four_live_readouts_exist_with_polite_and_atomic(self):
        for elem_id in ("cos-hover-info", "pca-hover-info", "parity-hover-info", "cluster-hover-info"):
            match = re.search(rf'<span\b[^>]*id="{elem_id}"[^>]*>', self.index)
            self.assertIsNotNone(match, f"Missing live readout span #{elem_id}")
            tag = match.group(0)
            self.assertIn('aria-live="polite"', tag, f"#{elem_id} missing aria-live='polite'")
            self.assertIn('aria-atomic="true"', tag, f"#{elem_id} missing aria-atomic='true'")

    def test_shared_frontend_helpers_wired_to_all_sites(self):
        self.assertIn("function renderMoleculeSvg(", self.app_js)
        self.assertIn("function setChartSemantics(", self.app_js)
        self.assertIn("function bindAccessibleChart(", self.app_js)
        # 1 def + 6 call sites
        self.assertGreaterEqual(len(re.findall(r"\brenderMoleculeSvg\(", self.app_js)), 7)
        # 1 def + 4 charts
        self.assertGreaterEqual(len(re.findall(r"\bsetChartSemantics\(", self.app_js)), 5)
        self.assertGreaterEqual(len(re.findall(r"\bbindAccessibleChart\(", self.app_js)), 5)

    def test_svg_focus_visible_styles_present(self):
        for name, css in (("styles.css", self.styles_css), ("glass.css", self.glass_css)):
            self.assertIn(".viz-wrap svg rect:focus-visible", css, f"{name} missing rect:focus-visible")
            self.assertIn(".viz-wrap svg circle:focus-visible", css, f"{name} missing circle:focus-visible")
            self.assertIn(".viz-wrap svg .chart-mark.is-focused", css, f"{name} missing .chart-mark.is-focused")


_VOID_HTML_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})


class _RegionAuditParser(HTMLParser):
    """Collect all role='region' elements and ID-indexed text/labels from static HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.regions: list[dict[str, object]] = []
        self.elements_by_id: dict[str, dict[str, object]] = {}
        self._stack: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.elements_by_id[elem_id] = {
                "tag": tag,
                "aria_label": attr_map.get("aria-label"),
                "data_i18n": attr_map.get("data-i18n"),
                "text_parts": [],
            }
        role_tokens = (attr_map.get("role") or "").split()
        if "region" in role_tokens:
            self.regions.append({
                "tag": tag,
                "id": elem_id or "",
                "aria_label": attr_map.get("aria-label"),
                "aria_labelledby": attr_map.get("aria-labelledby"),
                "data_i18n_aria_label": attr_map.get("data-i18n-aria-label"),
                "line": self.getpos()[0],
            })
        if tag not in _VOID_HTML_TAGS:
            self._stack.append((tag, elem_id))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID_HTML_TAGS and self._stack and self._stack[-1][0] == tag:
            self._stack.pop()

    def handle_data(self, data: str) -> None:
        for _, elem_id in self._stack:
            if elem_id and elem_id in self.elements_by_id:
                self.elements_by_id[elem_id]["text_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag:
                del self._stack[idx:]
                break


class RegionLandmarkNamingTests(unittest.TestCase):
    """Static HTML and helper guards ensuring every role='region' has an accessible name."""

    def _parse(self, path: Path) -> _RegionAuditParser:
        parser = _RegionAuditParser()
        parser.feed(path.read_text(encoding="utf-8"))
        parser.close()
        return parser

    def test_all_static_html_regions_have_accessible_names(self):
        for path, require_static_ref_text in (
            (INDEX_HTML, True),
            (WAVELENS_HTML, True),
            (STUDIO_HTML, False),
        ):
            with self.subTest(file=path.name):
                parser = self._parse(path)
                self.assertGreater(len(parser.regions), 0, f"{path.name} expected at least one role='region'")
                for reg in parser.regions:
                    aria_label = (reg["aria_label"] or "").strip()
                    labelledby = (reg["aria_labelledby"] or "").strip()
                    desc = f"{path.name}:{reg['line']} <{reg['tag']} id={reg['id']!r}>"
                    self.assertTrue(
                        aria_label or labelledby,
                        f"{desc} declares role='region' without aria-label or aria-labelledby",
                    )
                    if labelledby:
                        for ref_id in labelledby.split():
                            self.assertIn(
                                ref_id,
                                parser.elements_by_id,
                                f"{desc} aria-labelledby references missing id {ref_id!r}",
                            )
                            if require_static_ref_text:
                                ref = parser.elements_by_id[ref_id]
                                ref_text = "".join(ref["text_parts"]).strip()
                                ref_aria = (ref["aria_label"] or "").strip()
                                self.assertTrue(
                                    ref_text or ref_aria,
                                    f"{desc} aria-labelledby target #{ref_id} has empty accessible name",
                                )

    def test_workbench_advisor_cards_and_history_compare_bar_wiring(self):
        parser = self._parse(INDEX_HTML)
        regions_by_id = {reg["id"]: reg for reg in parser.regions if reg["id"]}
        for prefix in ("encode", "train", "predict", "scaffold", "egmof", "search", "cluster"):
            card_id = f"{prefix}-rec-card"
            title_id = f"{prefix}-rec-title"
            self.assertIn(card_id, regions_by_id, f"Missing region #{card_id}")
            self.assertEqual(
                regions_by_id[card_id]["aria_labelledby"],
                title_id,
                f"#{card_id} must reference #{title_id} via aria-labelledby",
            )
            self.assertIn(title_id, parser.elements_by_id)
            self.assertEqual(parser.elements_by_id[title_id]["data_i18n"], "rec.title")

        compare_bar = regions_by_id.get("history-compare-bar")
        self.assertIsNotNone(compare_bar, "Missing region #history-compare-bar")
        self.assertEqual(compare_bar["data_i18n_aria_label"], "history.compare_region_aria")
        self.assertTrue((compare_bar["aria_label"] or "").strip())

        dicts = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(I18N_JS))}).DICTS))")
        zh_label = dicts["zh"].get("history.compare_region_aria", "").strip()
        en_label = dicts["en"].get("history.compare_region_aria", "").strip()
        self.assertTrue(zh_label, "zh missing history.compare_region_aria")
        self.assertTrue(en_label, "en missing history.compare_region_aria")
        self.assertEqual(compare_bar["aria_label"], zh_label)
        self.assertNotRegex(en_label, r"[\u4e00-\u9fff]")

    def test_wavelens_scrollbox_omits_region_role_when_label_missing(self):
        ui_src = WAVELENS_UI_MJS.read_text(encoding="utf-8")
        match = re.search(r"export function scrollBox\([^)]*\)\s*\{[^}]*\}", ui_src, flags=re.S)
        self.assertIsNotNone(match, "Missing scrollBox in wavelens/ui.mjs")
        body = match.group(0)
        # Ensure setAttribute("role", "region") is guarded by the trimmed label check, not unconditional.
        self.assertRegex(
            body,
            r"if\s*\(\s*ariaLabel\s*\)\s*\{[^}]*setAttribute\(\"role\",\s*\"region\"\)[^}]*setAttribute\(\"aria-label\",\s*ariaLabel\)",
        )


def _parse_rgb_or_hex(color: str) -> tuple[float, float, float, float]:
    color = color.strip().lower()
    if color.startswith("#"):
        hex_str = color[1:]
        if len(hex_str) == 3:
            hex_str = "".join(ch * 2 for ch in hex_str)
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        return (float(r), float(g), float(b), 1.0)
    match = re.match(
        r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)",
        color,
    )
    if match:
        r, g, b = float(match.group(1)), float(match.group(2)), float(match.group(3))
        a = float(match.group(4)) if match.group(4) is not None else 1.0
        return (r, g, b, a)
    srgb_match = re.match(
        r"color\(\s*srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(?:\s*/\s*([\d.]+))?\s*\)",
        color,
    )
    if srgb_match:
        r = float(srgb_match.group(1)) * 255.0
        g = float(srgb_match.group(2)) * 255.0
        b = float(srgb_match.group(3)) * 255.0
        a = float(srgb_match.group(4)) if srgb_match.group(4) is not None else 1.0
        return (r, g, b, a)
    raise ValueError(f"Unsupported color format: {color!r}")


def _composite(fg: tuple[float, float, float, float], bg: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b, a = fg
    br, bg_g, bb = bg
    return (r * a + br * (1.0 - a), g * a + bg_g * (1.0 - a), b * a + bb * (1.0 - a))


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def _channel(c: float) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def _contrast_ratio(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


class ContrastTokenRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.styles_css = STYLES_CSS.read_text(encoding="utf-8")
        cls.theme_css = THEME_CSS.read_text(encoding="utf-8")
        cls.glass_css = GLASS_CSS.read_text(encoding="utf-8")
        cls.studio_css = STUDIO_CSS.read_text(encoding="utf-8")

    def _extract_block(self, css: str, selector: str) -> str:
        pattern = rf"{re.escape(selector)}\s*\{{([^}}]*)\}}"
        match = re.search(pattern, css, flags=re.S)
        self.assertIsNotNone(match, f"Missing CSS block for {selector}")
        return match.group(1)

    def test_semantic_contrast_tokens_defined_in_light_and_dark_themes(self):
        for selector in (":root", ':root[data-theme="dark"]'):
            block = self._extract_block(self.theme_css, selector)
            self.assertRegex(block, r"--text-on-accent:\s*#ffffff\s*;")
            self.assertRegex(block, r"--text-placeholder:\s*var\(--text-muted\)\s*;")
            self.assertRegex(block, r"--text-counter:\s*var\(--text-muted\)\s*;")

    def test_theory_no_uses_text_on_accent_in_both_stylesheets(self):
        dark_styles = self._extract_block(self.styles_css, '[data-theme="dark"] .theory-no')
        self.assertNotIn("#04302c", dark_styles)
        self.assertIn("var(--text-on-accent, #ffffff)", dark_styles)
        self.assertRegex(
            self.glass_css,
            r'\[data-theme="dark"\]\s+\.theory-no\s*\{[^}]*color:\s*var\(--text-on-accent,\s*#ffffff\)',
        )

    def test_toc_no_and_chip_small_remove_opacity_dimming_and_inherit_active(self):
        toc_block = self._extract_block(self.styles_css, ".toc-no")
        self.assertNotIn("opacity", toc_block)
        self.assertIn("var(--text-counter", toc_block)
        toc_active = self._extract_block(self.styles_css, ".toc-item.active .toc-no")
        self.assertRegex(toc_active, r"color:\s*inherit\s*;")

        chip_block = self._extract_block(self.glass_css, ".chip small")
        self.assertNotIn("opacity", chip_block)
        self.assertIn("var(--text-counter)", chip_block)
        chip_active = self._extract_block(self.glass_css, ".chip.active small")
        self.assertRegex(chip_active, r"color:\s*inherit\s*;")

    def test_input_placeholders_have_explicit_color_and_full_opacity(self):
        match = re.search(
            r"\.input-text::placeholder\s*,\s*\.input-select::placeholder\s*,\s*\.code-textarea::placeholder\s*\{([^}]*)\}",
            self.glass_css,
            flags=re.S,
        )
        self.assertIsNotNone(match, "Missing explicit ::placeholder rule in glass.css")
        block = match.group(1)
        self.assertRegex(block, r"color:\s*var\(--text-placeholder\)\s*;")
        self.assertRegex(block, r"opacity:\s*1\s*;")

    def test_forced_colors_overrides_preserved(self):
        self.assertIn("@media (forced-colors: active)", self.glass_css)
        self.assertIn("@media (prefers-contrast: more)", self.theme_css)

    def test_control_border_and_track_tokens_applied_to_interactive_controls(self):
        for selector in (
            ".engine-btn.active",
            ".queue-pill",
            ".nav-item.active",
            ".btn",
            ".segmented",
            ".segmented button.active",
            ".chip",
            ".result-filter-bar",
            ".card-select-wrap",
            ".compare-col-btn",
        ):
            block = self._extract_block(self.glass_css, selector)
            self.assertIn("var(--control-border)", block, f"{selector} should use --control-border")
            self.assertNotIn("var(--border-strong)", block, f"{selector} should not use --border-strong")

        studio_option_block = self._extract_block(self.styles_css, ".studio-entry-option")
        self.assertIn("var(--control-border)", studio_option_block)
        self.assertNotIn("var(--border-strong)", studio_option_block)

        for selector in (".library-picker-list", "#studio button.filter-chip"):
            block = self._extract_block(self.studio_css, selector)
            self.assertIn("var(--control-border)", block, f"{selector} should use --control-border")
            self.assertNotIn("var(--border-strong)", block, f"{selector} should not use --border-strong")

        for selector in (".queue-progress", ".job-progress-track"):
            block = self._extract_block(self.glass_css, selector)
            self.assertIn("var(--control-track)", block, f"{selector} should use --control-track")
            self.assertNotIn("color-mix(", block, f"{selector} should not rely on color-mix()")

    def test_target_min_token_btn_xs_and_compare_target_dimensions(self):
        root_block = self._extract_block(self.theme_css, ":root")
        self.assertRegex(root_block, r"--target-min:\s*24px\s*;")

        actions_block = self._extract_block(self.glass_css, ".compare-col-actions")
        self.assertRegex(actions_block, r"gap:\s*6px\s*;")

        for selector in (".btn-xs", ".compare-col-btn", ".compare-remove-btn"):
            block = self._extract_block(self.glass_css, selector)
            self.assertRegex(block, r"display:\s*inline-flex\s*;", f"{selector} must use inline-flex")
            self.assertRegex(block, r"align-items:\s*center\s*;", f"{selector} must center vertically")
            self.assertRegex(block, r"justify-content:\s*center\s*;", f"{selector} must center horizontally")
            self.assertRegex(block, r"min-height:\s*var\(--target-min\)\s*;", f"{selector} missing min-height")
            self.assertRegex(block, r"min-width:\s*var\(--target-min\)\s*;", f"{selector} missing min-width")

        self.assertIn(".compare-col-btn:focus-visible", self.glass_css)
        self.assertIn(".compare-remove-btn:focus-visible", self.glass_css)
        self.assertIn(".studio-entry-option:focus-visible", self.glass_css)
        self.assertIn(".library-picker-list:focus-visible", self.studio_css)
        self.assertIn("@media (forced-colors: active)", self.studio_css)

    def test_chem_inspector_table_isolation_scroll_padding_and_peak_bar_tokens(self):
        # Main Studio molecule table rules must stay scoped to #studio .grid-scroll.
        self.assertNotRegex(self.studio_css, r"(?m)^#studio\s+(?:table|th|td|tbody|tr|:is\(td,th\))\b")
        self.assertRegex(self.studio_css, r"#studio\s+\.grid-scroll\s+th\s*\{[^}]*position\s*:\s*sticky")
        self.assertRegex(self.studio_css, r"#studio\s+\.grid-scroll\s+td:last-child\s*\{[^}]*color\s*:\s*var\(--warn\)")

        inspector_block = self._extract_block(self.studio_css, "#chem-inspector")
        self.assertRegex(inspector_block, r"scroll-padding-top:\s*var\(--table-sticky-clear\)\s*;")

        th_block = self._extract_block(self.studio_css, "#chem-inspector th")
        self.assertRegex(th_block, r"font-weight:\s*600\s*;")
        self.assertNotRegex(th_block, r"position:\s*sticky")

        last_td_block = self._extract_block(self.studio_css, "#chem-inspector td:last-child")
        self.assertRegex(last_td_block, r"color:\s*var\(--text-primary\)\s*;")

        peak_block = self._extract_block(self.studio_css, "#chem-inspector .peak-bar")
        self.assertRegex(peak_block, r"border:\s*1px\s+solid\s+var\(--control-border\)\s*;")
        self.assertRegex(peak_block, r"border-left:\s*2px\s+solid\s+var\(--accent\)\s*;")

        forced_block = _extract_media_block(self.studio_css, "forced-colors: active")
        self.assertRegex(forced_block, r"#chem-inspector\s+\.peak-bar\s*\{[^}]*border:\s*1px\s+solid\s+CanvasText\s*;")

    def test_chart_categorical_tokens_meet_3_to_1_in_both_themes(self):
        cat_keys = [f"--cat-{i}" for i in range(8)] + ["--cat-other"]
        themes = [
            (":root", (244.0, 248.0, 251.0)),  # light surface #f4f8fb
            (':root[data-theme="dark"]', (19.0, 33.0, 58.0)),  # dark surface #13213a
        ]
        for selector, surface in themes:
            block = self._extract_block(self.theme_css, selector)
            for key in cat_keys:
                match = re.search(rf"{re.escape(key)}:\s*(#[0-9a-fA-F]{{6}})\s*;", block)
                self.assertIsNotNone(match, f"{selector} missing solid hex token {key}")
                rgb = _parse_rgb_or_hex(match.group(1))[:3]
                ratio = _contrast_ratio(rgb, surface)
                self.assertGreaterEqual(ratio, 3.0, f"{selector} {key} ({match.group(1)}) ratio {ratio:.2f} < 3.0")

    def test_bridge_bar_accent_uses_opaque_light_surface_with_wcag_aa_contrast(self):
        root_block = self._extract_block(self.theme_css, ":root")
        self.assertRegex(root_block, r"--bridge-accent-bg:\s*#f9efed\s*;")

        bridge_block = self._extract_block(self.glass_css, ".bridge-bar.bridge-bar-accent")
        self.assertRegex(bridge_block, r"background:\s*#f9efed\s*;")
        self.assertRegex(
            bridge_block,
            r"background:\s*var\(--bridge-accent-bg,\s*color-mix\(in srgb,\s*var\(--accent\)\s*8%,\s*#ffffff\)\)\s*;",
        )

        dark_bridge_block = self._extract_block(
            self.glass_css, ':root[data-theme="dark"] .bridge-bar.bridge-bar-accent'
        )
        self.assertRegex(
            dark_bridge_block,
            r"background:\s*color-mix\(in srgb,\s*var\(--accent\)\s*14%,\s*var\(--bg-subtle\)\)\s*;",
        )

        surface = _parse_rgb_or_hex("#f9efed")[:3]
        for token in ("--accent", "--text-secondary", "--text-primary"):
            m = re.search(rf"{re.escape(token)}:\s*(#[0-9a-fA-F]{{6}})\s*;", root_block)
            self.assertIsNotNone(m, f"Missing {token} hex value in :root")
            ratio = _contrast_ratio(_parse_rgb_or_hex(m.group(1))[:3], surface)
            self.assertGreaterEqual(ratio, 4.5, f"light {token} on --bridge-accent-bg: {ratio:.2f}")


def _extract_media_block(css: str, query: str) -> str:
    """Extract the full body of a @media (...) { ... } block, handling nested braces."""
    marker = f"@media ({query})"
    start = css.find(marker)
    if start == -1:
        raise AssertionError(f"Missing {marker} block")
    brace_open = css.find("{", start)
    depth = 0
    for idx in range(brace_open, len(css)):
        ch = css[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return css[brace_open + 1 : idx]
    raise AssertionError(f"Unclosed {marker} block")


class ReducedMotionRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.styles_css = STYLES_CSS.read_text(encoding="utf-8")
        cls.glass_css = GLASS_CSS.read_text(encoding="utf-8")
        cls.arch_2d_html = ARCH_2D_HTML.read_text(encoding="utf-8")

    def test_styles_css_disables_btn_spinner_under_reduced_motion(self):
        block = _extract_media_block(self.styles_css, "prefers-reduced-motion: reduce")
        self.assertRegex(
            block,
            r"\.btn-spinner[^{]*\{[^}]*animation:\s*none\s*;",
            "styles.css reduced-motion block must disable .btn-spinner animation",
        )

    def test_glass_css_disables_progress_and_queue_dot_under_reduced_motion(self):
        block = _extract_media_block(self.glass_css, "prefers-reduced-motion: reduce")
        for selector in (
            r"\.queue-progress\.active::after",
            r"\.queue-pill\.busy\s+\.q-dot",
            r"\.job-progress-fill\.indeterminate",
            r"\.queue-now\s+\.qn-dot",
            r"\.nav-item\s+\.tab-status-badge\.is-running",
        ):
            self.assertRegex(
                block,
                rf"{selector}[^{{]*\{{[^}}]*animation:\s*none\s*;",
                f"glass.css reduced-motion block must disable {selector}",
            )

    def test_arch_2d_html_pauses_flow_edges_and_syncs_toggle_under_reduced_motion(self):
        block = _extract_media_block(self.arch_2d_html, "prefers-reduced-motion: reduce")
        self.assertRegex(block, r"\.flow-edge\s*\{[^}]*animation-play-state:\s*paused\s*;")
        self.assertRegex(block, r"\.flow-force-run\s+\.flow-edge\s*\{[^}]*animation-play-state:\s*running\s*;")
        self.assertRegex(block, r"\.zoom-wrap[^{]*\{[^}]*transition:\s*none\s*;")
        self.assertRegex(block, r"\.node-group[^{]*\{[^}]*transition:\s*none\s*;")
        self.assertIn('window.matchMedia("(prefers-reduced-motion: reduce)")', self.arch_2d_html)
        self.assertIn('addEventListener("change"', self.arch_2d_html)


@unittest.skipUnless(sync_playwright, "install Playwright to run computed-style contrast regressions")
class ContrastComputedStyleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = (
            shutil.which("chromium")
            or shutil.which("chromium-browser")
            or shutil.which("google-chrome")
        )
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def _open_page(
        self,
        theme: str,
        *,
        route_path: str = "/",
        contrast: str = "no-preference",
        forced_colors: str = "none",
        reduced_motion: str = "no-preference",
    ):
        context = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.addCleanup(context.close)
        context.add_init_script(
            f"localStorage.setItem('zao-lang', 'en'); localStorage.setItem('zao-theme', {json.dumps(theme)});"
        )
        page = context.new_page()
        page.set_default_timeout(5000)
        if contrast != "no-preference" or forced_colors != "none" or reduced_motion != "no-preference":
            page.emulate_media(
                contrast=contrast,
                forced_colors=forced_colors,
                reduced_motion=reduced_motion,
            )

        def route(req_route):
            path = urlsplit(req_route.request.url).path
            if path == "/":
                return req_route.fulfill(path=STATIC / "index.html")
            if path == "/studio.html":
                return req_route.fulfill(path=STATIC / "studio.html")
            if path.startswith("/static/"):
                return req_route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return req_route.fulfill(json={"workbench_version": "0.7.0", "windows": {"zao": "0.1.0"}})
            if path == "/api/system/telemetry":
                return req_route.fulfill(json={"windows": {"zao": "0.1.0"}})
            if path == "/api/queue":
                return req_route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
            if path == "/api/history":
                return req_route.fulfill(json={
                    "stats": {"total": 2, "by_status": {"done": 2}, "by_kind": {"encode": 1, "train": 1}, "total_runtime_sec": 12},
                    "records": [],
                })
            if path in ("/api/presets", "/api/egmof/status", "/api/libraries"):
                return req_route.fulfill(json={"libraries": []})
            return req_route.fulfill(json={})

        page.route("http://workbench.test/**", route)
        page.goto(f"http://workbench.test{route_path}")
        page.evaluate(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)})")
        return page

    def test_theory_badges_toc_chips_and_placeholders_meet_wcag_aa_in_both_themes(self):
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                page = self._open_page(theme)

                # Resolve theme surfaces & gradient stops from computed styles.
                tokens = page.evaluate("""() => {
                    const cs = getComputedStyle(document.documentElement);
                    return {
                        sky0: cs.getPropertyValue('--sky-0').trim(),
                        glass: cs.getPropertyValue('--glass').trim(),
                        glassInset: cs.getPropertyValue('--glass-inset').trim(),
                        bgSubtle: cs.getPropertyValue('--bg-subtle').trim(),
                        accentSoft: cs.getPropertyValue('--accent-soft').trim(),
                        accentGrad: cs.getPropertyValue('--accent-grad').trim(),
                        textMuted: cs.getPropertyValue('--text-muted').trim(),
                    };
                }""")
                sky_rgb = _parse_rgb_or_hex(tokens["sky0"])[:3]
                card_bg = _composite(_parse_rgb_or_hex(tokens["glass"]), sky_rgb)
                hover_bg = _composite(_parse_rgb_or_hex(tokens["bgSubtle"]), card_bg)
                active_bg = _composite(_parse_rgb_or_hex(tokens["accentSoft"]), card_bg)
                input_bg = _composite(_parse_rgb_or_hex(tokens["glassInset"]), card_bg)
                grad_stops = re.findall(r"#[0-9a-fA-F]{6}", tokens["accentGrad"])
                self.assertGreaterEqual(len(grad_stops), 2)

                # 1. Theory badges (.theory-no) and TOC numerals (.toc-no)
                page.locator("#tab-btn-theory").click()
                page.wait_for_selector(".theory-no")

                theory_styles = page.evaluate("""() => Array.from(document.querySelectorAll('.theory-no')).map(el => {
                    const cs = getComputedStyle(el);
                    return { color: cs.color, opacity: cs.opacity };
                })""")
                self.assertEqual(len(theory_styles), 17)
                for idx, st in enumerate(theory_styles, start=1):
                    self.assertEqual(st["color"], "rgb(255, 255, 255)", f"{theme} .theory-no #{idx}")
                    self.assertEqual(st["opacity"], "1", f"{theme} .theory-no #{idx}")
                    fg = _parse_rgb_or_hex(st["color"])[:3]
                    for stop in grad_stops:
                        ratio = _contrast_ratio(fg, _parse_rgb_or_hex(stop)[:3])
                        self.assertGreaterEqual(ratio, 4.5, f"{theme} .theory-no #{idx} vs {stop}: {ratio:.2f}")

                toc_styles = page.evaluate("""() => Array.from(document.querySelectorAll('.toc-item')).map(item => {
                    const no = item.querySelector('.toc-no');
                    const cs = getComputedStyle(no);
                    return { active: item.classList.contains('active'), color: cs.color, opacity: cs.opacity };
                })""")
                self.assertGreaterEqual(len(toc_styles), 17)
                for st in toc_styles:
                    self.assertEqual(st["opacity"], "1")
                    bg = active_bg if st["active"] else card_bg
                    ratio = _contrast_ratio(_parse_rgb_or_hex(st["color"])[:3], bg)
                    self.assertGreaterEqual(ratio, 4.5, f"{theme} .toc-no active={st['active']}: {ratio:.2f}")
                    if not st["active"]:
                        hover_ratio = _contrast_ratio(_parse_rgb_or_hex(st["color"])[:3], hover_bg)
                        self.assertGreaterEqual(hover_ratio, 4.5, f"{theme} .toc-no hover: {hover_ratio:.2f}")

                # 2. History filter chip counters (.chip small)
                page.locator("#tab-btn-history").click()
                page.wait_for_selector(".chip small")
                chip_styles = page.evaluate("""() => Array.from(document.querySelectorAll('.chip')).map(chip => {
                    const sm = chip.querySelector('small');
                    if (!sm) return null;
                    const cs = getComputedStyle(sm);
                    return { active: chip.classList.contains('active'), color: cs.color, opacity: cs.opacity };
                }).filter(Boolean)""")
                self.assertGreater(len(chip_styles), 0)
                for st in chip_styles:
                    self.assertEqual(st["opacity"], "1")
                    bg = active_bg if st["active"] else card_bg
                    ratio = _contrast_ratio(_parse_rgb_or_hex(st["color"])[:3], bg)
                    self.assertGreaterEqual(ratio, 4.5, f"{theme} .chip small active={st['active']}: {ratio:.2f}")
                    if not st["active"]:
                        hover_ratio = _contrast_ratio(_parse_rgb_or_hex(st["color"])[:3], hover_bg)
                        self.assertGreaterEqual(hover_ratio, 4.5, f"{theme} .chip small hover: {hover_ratio:.2f}")

                # 3. Input and textarea ::placeholder styles
                placeholders = page.evaluate("""() => Array.from(
                    document.querySelectorAll('.input-text[placeholder], .input-select[placeholder], .code-textarea[placeholder]')
                ).map(el => {
                    const cs = getComputedStyle(el, '::placeholder');
                    return { id: el.id, color: cs.color, opacity: cs.opacity };
                })""")
                self.assertGreaterEqual(len(placeholders), 10)
                expected_ph_rgb = _parse_rgb_or_hex(tokens["textMuted"])[:3]
                for ph in placeholders:
                    self.assertEqual(ph["opacity"], "1", f"{theme} #{ph['id']} ::placeholder opacity")
                    ph_rgb = _parse_rgb_or_hex(ph["color"])[:3]
                    self.assertEqual(ph_rgb, expected_ph_rgb, f"{theme} #{ph['id']} ::placeholder color")
                    ratio = _contrast_ratio(ph_rgb, input_bg)
                    self.assertGreaterEqual(ratio, 4.5, f"{theme} #{ph['id']} ::placeholder ratio: {ratio:.2f}")

    def test_cluster_bridge_bar_accent_text_meets_wcag_aa_in_both_themes(self):
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                page = self._open_page(theme)
                page.locator("#tab-btn-cluster").click()
                page.evaluate("""() => {
                    const results = document.getElementById('cluster-results');
                    if (results) results.classList.remove('hidden');
                    const meta = document.getElementById('cluster-bridge-meta');
                    if (meta && !meta.textContent.trim()) {
                        meta.textContent = '12 of 12 MaxMin pick(s) selected';
                    }
                }""")
                page.wait_for_selector("#cluster-bridge-bar", state="visible")

                styles = page.evaluate("""() => {
                    const rootCs = getComputedStyle(document.documentElement);
                    const bar = document.getElementById('cluster-bridge-bar');
                    const meta = document.getElementById('cluster-bridge-meta');
                    const selectAll = document.getElementById('btn-cluster-select-all');
                    return {
                        sky0: rootCs.getPropertyValue('--sky-0').trim(),
                        sky1: rootCs.getPropertyValue('--sky-1').trim(),
                        glass: rootCs.getPropertyValue('--glass').trim(),
                        barBg: getComputedStyle(bar).backgroundColor,
                        metaColor: getComputedStyle(meta).color,
                        selectAllColor: getComputedStyle(selectAll).color,
                    };
                }""")

                bar_rgba = _parse_rgb_or_hex(styles["barBg"])
                sky0_rgb = _parse_rgb_or_hex(styles["sky0"])[:3]
                sky1_rgb = _parse_rgb_or_hex(styles["sky1"])[:3]
                card_bg = _composite(_parse_rgb_or_hex(styles["glass"]), sky0_rgb)

                if theme == "light":
                    self.assertEqual(bar_rgba[3], 1.0, "light .bridge-bar-accent must be opaque")
                    self.assertEqual(bar_rgba[:3], (249.0, 239.0, 237.0))

                surfaces = {
                    "sky0": _composite(bar_rgba, sky0_rgb),
                    "sky1": _composite(bar_rgba, sky1_rgb),
                    "card": _composite(bar_rgba, card_bg),
                }
                for label, color_str in (
                    ("#cluster-bridge-meta", styles["metaColor"]),
                    ("#btn-cluster-select-all", styles["selectAllColor"]),
                ):
                    fg_rgb = _parse_rgb_or_hex(color_str)[:3]
                    for surf_name, bg_rgb in surfaces.items():
                        ratio = _contrast_ratio(fg_rgb, bg_rgb)
                        self.assertGreaterEqual(
                            ratio,
                            4.5,
                            f"{theme} {label} on {surf_name}: {ratio:.2f}",
                        )
    def test_controls_tracks_and_chart_palette_meet_wcag_non_text_contrast_in_both_themes(self):
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                page = self._open_page(theme)

                tokens = page.evaluate("""() => {
                    const cs = getComputedStyle(document.documentElement);
                    const out = {
                        sky0: cs.getPropertyValue('--sky-0').trim(),
                        glass: cs.getPropertyValue('--glass').trim(),
                        glassStrong: cs.getPropertyValue('--glass-strong').trim(),
                        chartFrame: cs.getPropertyValue('--chart-frame').trim(),
                        controlBorder: cs.getPropertyValue('--control-border').trim(),
                        controlTrack: cs.getPropertyValue('--control-track').trim(),
                        focusColor: cs.getPropertyValue('--focus-color').trim(),
                        focusRing: cs.getPropertyValue('--focus-ring').trim(),
                    };
                    for (let i = 0; i < 8; i++) {
                        out[`cat${i}`] = cs.getPropertyValue(`--cat-${i}`).trim();
                    }
                    out.catOther = cs.getPropertyValue('--cat-other').trim();
                    return out;
                }""")

                sky_rgb = _parse_rgb_or_hex(tokens["sky0"])[:3]
                card_bg = _composite(_parse_rgb_or_hex(tokens["glass"]), sky_rgb)
                strong_bg = _composite(_parse_rgb_or_hex(tokens["glassStrong"]), sky_rgb)
                chart_canvas = _composite(_parse_rgb_or_hex(tokens["chartFrame"]), card_bg)

                # Focus ring tokens remain distinct from control border token.
                cb_rgb = _parse_rgb_or_hex(tokens["controlBorder"])[:3]
                self.assertNotEqual(cb_rgb, _parse_rgb_or_hex(tokens["focusColor"])[:3])
                self.assertNotEqual(cb_rgb, _parse_rgb_or_hex(tokens["focusRing"])[:3])

                # Check computed borders on interactive controls across tabs.
                page.locator("#tab-btn-search").click()
                page.wait_for_selector(".segmented button.active")
                page.locator("#tab-btn-history").click()
                page.wait_for_selector(".chip")

                control_borders = page.evaluate("""() => {
                    const selectors = [
                        '.btn:not(.btn-primary):not(.btn-danger-outline)',
                        '.chip:not(.active)',
                        '.queue-pill',
                        '.engine-btn.active',
                        '.nav-item.active',
                        '.segmented',
                        '.segmented button.active',
                    ];
                    return selectors.map(sel => {
                        const el = document.querySelector(sel);
                        if (!el) return { sel, missing: true };
                        const cs = getComputedStyle(el);
                        return { sel, borderColor: cs.borderTopColor, borderWidth: cs.borderTopWidth };
                    });
                }""")
                for item in control_borders:
                    self.assertFalse(item.get("missing"), f"{theme} missing element for {item['sel']}")
                    self.assertNotEqual(item["borderWidth"], "0px", f"{theme} {item['sel']} has 0px border")
                    border_rgb = _parse_rgb_or_hex(item["borderColor"])[:3]
                    for surface_name, bg in (("sky", sky_rgb), ("card", card_bg), ("glass-strong", strong_bg)):
                        ratio = _contrast_ratio(border_rgb, bg)
                        self.assertGreaterEqual(
                            ratio, 3.0,
                            f"{theme} {item['sel']} border {item['borderColor']} vs {surface_name}: {ratio:.2f}",
                        )

                # Check progress track backgrounds (.queue-progress and .job-progress-track).
                track_bgs = page.evaluate("""() => {
                    const results = [];
                    const qp = document.querySelector('.queue-progress');
                    if (qp) results.push({ sel: '.queue-progress', bg: getComputedStyle(qp).backgroundColor });
                    const track = document.createElement('div');
                    track.className = 'job-progress-track';
                    document.body.appendChild(track);
                    results.push({ sel: '.job-progress-track', bg: getComputedStyle(track).backgroundColor });
                    track.remove();
                    return results;
                }""")
                self.assertEqual(len(track_bgs), 2)
                for item in track_bgs:
                    bg_rgba = _parse_rgb_or_hex(item["bg"])
                    self.assertEqual(bg_rgba[3], 1.0, f"{theme} {item['sel']} track should be opaque")
                    for surface_name, bg in (("sky", sky_rgb), ("card", card_bg)):
                        ratio = _contrast_ratio(bg_rgba[:3], bg)
                        self.assertGreaterEqual(
                            ratio, 3.0,
                            f"{theme} {item['sel']} track {item['bg']} vs {surface_name}: {ratio:.2f}",
                        )

                # Check all 9 categorical chart tokens against chart canvas.
                for key in [f"cat{i}" for i in range(8)] + ["catOther"]:
                    cat_rgb = _parse_rgb_or_hex(tokens[key])[:3]
                    ratio = _contrast_ratio(cat_rgb, chart_canvas)
                    self.assertGreaterEqual(
                        ratio, 3.0,
                        f"{theme} {key} ({tokens[key]}) vs chart canvas: {ratio:.2f}",
                    )

    def test_compare_controls_studio_dialogs_and_library_picker_contrast_and_targets(self):
        for theme, contrast in (
            ("light", "no-preference"),
            ("dark", "no-preference"),
            ("light", "more"),
            ("dark", "more"),
        ):
            with self.subTest(theme=theme, contrast=contrast):
                page = self._open_page(theme, contrast=contrast)
                workbench_data = page.evaluate("""() => {
                    const cs = getComputedStyle(document.documentElement);
                    const tokens = {
                        sky0: cs.getPropertyValue('--sky-0').trim(),
                        glass: cs.getPropertyValue('--glass').trim(),
                        glassStrong: cs.getPropertyValue('--glass-strong').trim(),
                        bgSubtle: cs.getPropertyValue('--bg-subtle').trim(),
                        controlBorder: cs.getPropertyValue('--control-border').trim(),
                        targetMin: cs.getPropertyValue('--target-min').trim(),
                    };

                    // Mount a narrow compare column header (148px) so actions wrap into 2 rows.
                    const host = document.createElement('div');
                    host.id = 'test-compare-host';
                    host.style.width = '148px';
                    host.innerHTML = `
                      <div class="compare-col-head">
                        <div class="compare-col-head-top">
                          <span class="compare-col-id-wrap"><code>job-002</code></span>
                          <button type="button" class="compare-remove-btn" aria-label="Remove">×</button>
                        </div>
                        <div class="compare-col-actions">
                          <button type="button" class="compare-col-btn">Set as baseline</button>
                          <button type="button" class="compare-col-btn">View results</button>
                          <button type="button" class="compare-col-btn">Load parameters</button>
                        </div>
                      </div>
                    `;
                    document.body.appendChild(host);

                    const actions = host.querySelector('.compare-col-actions');
                    const actionsCs = getComputedStyle(actions);
                    const rowGap = actionsCs.rowGap;
                    const columnGap = actionsCs.columnGap;
                    const colBtns = Array.from(host.querySelectorAll('.compare-col-btn')).map(el => {
                        const r = el.getBoundingClientRect();
                        const bcs = getComputedStyle(el);
                        return {
                            text: el.textContent,
                            width: r.width,
                            height: r.height,
                            top: Math.round(r.top),
                            borderColor: bcs.borderTopColor,
                            borderWidth: bcs.borderTopWidth,
                        };
                    });
                    const removeBtn = host.querySelector('.compare-remove-btn');
                    const removeRect = removeBtn.getBoundingClientRect();

                    const dialog = document.getElementById('studio-entry-dialog');
                    dialog.showModal();
                    const opt = dialog.querySelector('.studio-entry-option');
                    const optCs = getComputedStyle(opt);
                    const optionBorder = {
                        borderColor: optCs.borderTopColor,
                        borderWidth: optCs.borderTopWidth,
                    };
                    dialog.close();
                    host.remove();

                    return {
                        tokens,
                        rowGap,
                        columnGap,
                        colBtns,
                        removeBtn: { width: removeRect.width, height: removeRect.height },
                        optionBorder,
                    };
                }""")

                tokens = workbench_data["tokens"]
                self.assertEqual(tokens["targetMin"], "24px")
                self.assertEqual(workbench_data["rowGap"], "6px")
                self.assertEqual(workbench_data["columnGap"], "6px")

                sky_rgb = _parse_rgb_or_hex(tokens["sky0"])[:3]
                card_bg = _composite(_parse_rgb_or_hex(tokens["glass"]), sky_rgb)
                strong_bg = _composite(_parse_rgb_or_hex(tokens["glassStrong"]), sky_rgb)
                subtle_bg = _composite(_parse_rgb_or_hex(tokens["bgSubtle"]), strong_bg)
                expected_border = _parse_rgb_or_hex(tokens["controlBorder"])[:3]

                # Verify wrapped rows and >= 24x24 target size on every compare button.
                self.assertEqual(len(workbench_data["colBtns"]), 3)
                row_tops = {btn["top"] for btn in workbench_data["colBtns"]}
                self.assertGreaterEqual(len(row_tops), 2, "compare-col-actions should wrap into >= 2 rows at 148px")
                for btn in workbench_data["colBtns"]:
                    self.assertGreaterEqual(btn["width"], 24.0, f"{btn['text']} width < 24px")
                    self.assertGreaterEqual(btn["height"], 24.0, f"{btn['text']} height < 24px")
                    self.assertNotEqual(btn["borderWidth"], "0px")
                    border_rgb = _parse_rgb_or_hex(btn["borderColor"])[:3]
                    self.assertEqual(border_rgb, expected_border)
                    for surf_name, bg in (("card", card_bg), ("glass-strong", strong_bg), ("subtle", subtle_bg)):
                        ratio = _contrast_ratio(border_rgb, bg)
                        self.assertGreaterEqual(ratio, 3.0, f"{theme}/{contrast} .compare-col-btn vs {surf_name}: {ratio:.2f}")

                self.assertGreaterEqual(workbench_data["removeBtn"]["width"], 24.0)
                self.assertGreaterEqual(workbench_data["removeBtn"]["height"], 24.0)

                opt_border = workbench_data["optionBorder"]
                self.assertNotEqual(opt_border["borderWidth"], "0px")
                opt_rgb = _parse_rgb_or_hex(opt_border["borderColor"])[:3]
                self.assertEqual(opt_rgb, expected_border)
                for surf_name, bg in (("sky", sky_rgb), ("card", card_bg), ("glass-strong", strong_bg)):
                    ratio = _contrast_ratio(opt_rgb, bg)
                    self.assertGreaterEqual(ratio, 3.0, f"{theme}/{contrast} .studio-entry-option vs {surf_name}: {ratio:.2f}")

                # Verify .library-picker-list and preset .filter-chip buttons in Studio.
                studio_page = self._open_page(theme, route_path="/studio.html", contrast=contrast)
                studio_data = studio_page.evaluate("""() => {
                    const studio = document.getElementById('studio');
                    if (studio) studio.classList.add('has-qm');
                    const chips = ['#preset-druglike', '#preset-wavelens', '#preset-has-qm'].map(sel => {
                        const el = document.querySelector(sel);
                        const cs = getComputedStyle(el);
                        return {
                            selector: sel,
                            pressed: el.getAttribute('aria-pressed'),
                            display: cs.display,
                            borderColor: cs.borderTopColor,
                            borderWidth: cs.borderTopWidth,
                        };
                    });
                    const dialog = document.getElementById('source');
                    if (dialog && !dialog.open) dialog.showModal();
                    const libSec = document.getElementById('source-library');
                    if (libSec) libSec.hidden = false;
                    const picker = document.getElementById('library-molecules');
                    const cs = getComputedStyle(picker);
                    return {
                        chips,
                        picker: { borderColor: cs.borderTopColor, borderWidth: cs.borderTopWidth },
                    };
                }""")
                picker_data = studio_data["picker"]
                self.assertNotEqual(picker_data["borderWidth"], "0px")
                picker_rgb = _parse_rgb_or_hex(picker_data["borderColor"])[:3]
                self.assertEqual(picker_rgb, expected_border)
                for surf_name, bg in (("sky", sky_rgb), ("card", card_bg), ("glass-strong", strong_bg)):
                    ratio = _contrast_ratio(picker_rgb, bg)
                    self.assertGreaterEqual(ratio, 3.0, f"{theme}/{contrast} .library-picker-list vs {surf_name}: {ratio:.2f}")

                for chip in studio_data["chips"]:
                    self.assertEqual(chip["pressed"], "false", f"{chip['selector']} should default to unselected")
                    self.assertNotEqual(chip["display"], "none", f"{chip['selector']} should be visible")
                    self.assertNotEqual(chip["borderWidth"], "0px", f"{chip['selector']} missing border")
                    chip_rgb = _parse_rgb_or_hex(chip["borderColor"])[:3]
                    self.assertEqual(chip_rgb, expected_border, f"{theme}/{contrast} {chip['selector']} border token mismatch")
                    for surf_name, bg in (("sky", sky_rgb), ("card", card_bg), ("glass-strong", strong_bg)):
                        ratio = _contrast_ratio(chip_rgb, bg)
                        self.assertGreaterEqual(ratio, 3.0, f"{theme}/{contrast} {chip['selector']} vs {surf_name}: {ratio:.2f}")

    def test_updated_controls_preserve_focus_visible_and_forced_colors(self):
        for forced_colors in ("none", "active"):
            with self.subTest(forced_colors=forced_colors):
                page = self._open_page("light", forced_colors=forced_colors)
                page.evaluate("""() => {
                    const host = document.createElement('div');
                    host.id = 'test-focus-host';
                    host.innerHTML = `
                      <button type="button" id="t-col-btn" class="compare-col-btn">View results</button>
                      <button type="button" id="t-rem-btn" class="compare-remove-btn">×</button>
                    `;
                    document.body.appendChild(host);
                }""")
                for selector in ("#t-col-btn", "#t-rem-btn"):
                    page.locator(selector).focus()
                    # Trigger keyboard focus-visible heuristic by pressing Tab from a preceding element or Shift+Tab.
                    page.keyboard.press("Tab")
                    page.keyboard.press("Shift+Tab")
                    page.locator(selector).focus()
                    info = page.evaluate("""(sel) => {
                        const el = document.querySelector(sel);
                        const cs = getComputedStyle(el);
                        return {
                            borderWidth: cs.borderTopWidth,
                            outlineStyle: cs.outlineStyle,
                            outlineWidth: cs.outlineWidth,
                        };
                    }""", selector)
                    if forced_colors == "active":
                        self.assertNotEqual(info["borderWidth"], "0px", f"{selector} missing border in forced-colors")
                    self.assertNotEqual(info["outlineStyle"], "none", f"{selector} missing focus outline")
                    self.assertNotEqual(info["outlineWidth"], "0px", f"{selector} 0px focus outline")

                page.evaluate("document.getElementById('studio-entry-dialog').showModal()")
                page.keyboard.press("Tab")
                opt_info = page.evaluate("""() => {
                    const el = document.getElementById('studio-entry-slice');
                    el.focus();
                    const cs = getComputedStyle(el);
                    return {
                        borderWidth: cs.borderTopWidth,
                        outlineStyle: cs.outlineStyle,
                        outlineWidth: cs.outlineWidth,
                    };
                }""")
                self.assertNotEqual(opt_info["borderWidth"], "0px")
                self.assertNotEqual(opt_info["outlineStyle"], "none")
                self.assertNotEqual(opt_info["outlineWidth"], "0px")

                studio_page = self._open_page("light", route_path="/studio.html", forced_colors=forced_colors)
                studio_page.evaluate("""() => {
                    const studio = document.getElementById('studio');
                    if (studio) studio.classList.add('has-qm');
                }""")
                for selector in ("#preset-druglike", "#preset-wavelens", "#preset-has-qm"):
                    studio_page.locator(selector).focus()
                    studio_page.keyboard.press("Tab")
                    studio_page.keyboard.press("Shift+Tab")
                    studio_page.locator(selector).focus()
                    chip_info = studio_page.evaluate("""(sel) => {
                        const el = document.querySelector(sel);
                        const cs = getComputedStyle(el);
                        return {
                            borderWidth: cs.borderTopWidth,
                            outlineStyle: cs.outlineStyle,
                            outlineWidth: cs.outlineWidth,
                        };
                    }""", selector)
                    self.assertNotEqual(chip_info["borderWidth"], "0px", f"{selector} missing border ({forced_colors})")
                    self.assertNotEqual(chip_info["outlineStyle"], "none", f"{selector} missing focus outline ({forced_colors})")
                    self.assertNotEqual(chip_info["outlineWidth"], "0px", f"{selector} 0px focus outline ({forced_colors})")

                studio_page.evaluate("""() => {
                    const dialog = document.getElementById('source');
                    if (dialog && !dialog.open) dialog.showModal();
                    const libSec = document.getElementById('source-library');
                    if (libSec) libSec.hidden = false;
                    const picker = document.getElementById('library-molecules');
                    picker.setAttribute('tabindex', '0');
                }""")
                studio_page.keyboard.press("Tab")
                picker_info = studio_page.evaluate("""() => {
                    const el = document.getElementById('library-molecules');
                    el.focus();
                    const cs = getComputedStyle(el);
                    return {
                        borderWidth: cs.borderTopWidth,
                        outlineStyle: cs.outlineStyle,
                        outlineWidth: cs.outlineWidth,
                    };
                }""")
                self.assertNotEqual(picker_info["borderWidth"], "0px")
                self.assertNotEqual(picker_info["outlineStyle"], "none")
                self.assertNotEqual(picker_info["outlineWidth"], "0px")

    def test_running_tab_badge_disables_pulse_under_reduced_motion(self):
        reduced_page = self._open_page("light", reduced_motion="reduce")
        reduced_styles = reduced_page.evaluate("""() => {
            const badge = document.getElementById('tab-badge-encode');
            badge.classList.remove('hidden');
            badge.classList.add('is-running');
            const cs = getComputedStyle(badge);
            return {
                animationName: cs.animationName,
                opacity: cs.opacity,
                transform: cs.transform,
            };
        }""")
        self.assertEqual(reduced_styles["animationName"], "none")
        self.assertEqual(reduced_styles["opacity"], "1")
        self.assertEqual(reduced_styles["transform"], "none")

        default_page = self._open_page("light", reduced_motion="no-preference")
        default_anim = default_page.evaluate("""() => {
            const badge = document.getElementById('tab-badge-encode');
            badge.classList.remove('hidden');
            badge.classList.add('is-running');
            return getComputedStyle(badge).animationName;
        }""")
        self.assertEqual(default_anim, "tab-badge-pulse")

    def test_workflow_chain_pending_and_muted_chips_meet_wcag_aa_in_both_themes(self):
        banner_variants = (
            ("default", "workflow-chain-banner"),
            ("paused", "workflow-chain-banner is-paused"),
            ("completed", "workflow-chain-banner is-completed"),
        )
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                page = self._open_page(theme)
                for variant_name, banner_class in banner_variants:
                    with self.subTest(banner=variant_name):
                        styles = page.evaluate(
                            """(bannerClass) => {
                                const rootCs = getComputedStyle(document.documentElement);
                                const banner = document.getElementById('workflow-chain-banner');
                                const steps = document.getElementById('workflow-chain-steps');
                                banner.className = bannerClass;
                                steps.classList.remove('hidden');
                                steps.innerHTML = `
                                    <span class="workflow-chain-step-chip is-muted">1. Encode</span>
                                    <span class="workflow-chain-step-chip is-current is-running" aria-current="step">
                                        <span>2. Train</span>
                                        <span class="workflow-chain-step-state">· Running</span>
                                    </span>
                                    <span class="workflow-chain-step-chip is-pending">
                                        <span>3. Cluster</span>
                                        <span class="workflow-chain-step-state">· Pending</span>
                                    </span>
                                `;
                                const pendingChip = steps.querySelector('.workflow-chain-step-chip.is-pending');
                                const pendingState = pendingChip.querySelector('.workflow-chain-step-state');
                                const mutedChip = steps.querySelector('.workflow-chain-step-chip.is-muted');
                                const pendingCs = getComputedStyle(pendingChip);
                                const pendingStateCs = getComputedStyle(pendingState);
                                const mutedCs = getComputedStyle(mutedChip);
                                return {
                                    sky0: rootCs.getPropertyValue('--sky-0').trim(),
                                    sky1: rootCs.getPropertyValue('--sky-1').trim(),
                                    controlBorder: rootCs.getPropertyValue('--control-border').trim(),
                                    bannerBg: getComputedStyle(banner).backgroundColor,
                                    pending: {
                                        bg: pendingCs.backgroundColor,
                                        color: pendingCs.color,
                                        borderStyle: pendingCs.borderTopStyle,
                                        borderColor: pendingCs.borderTopColor,
                                    },
                                    pendingState: {
                                        color: pendingStateCs.color,
                                    },
                                    muted: {
                                        bg: mutedCs.backgroundColor,
                                        color: mutedCs.color,
                                        borderStyle: mutedCs.borderTopStyle,
                                        borderColor: mutedCs.borderTopColor,
                                    },
                                };
                            }""",
                            banner_class,
                        )

                        sky0_rgb = _parse_rgb_or_hex(styles["sky0"])[:3]
                        sky1_rgb = _parse_rgb_or_hex(styles["sky1"])[:3]
                        expected_border_rgb = _parse_rgb_or_hex(styles["controlBorder"])[:3]
                        banner_rgba = _parse_rgb_or_hex(styles["bannerBg"])

                        for chip_name in ("pending", "muted"):
                            chip = styles[chip_name]
                            self.assertEqual(
                                chip["borderStyle"],
                                "dashed",
                                f"{theme}/{variant_name} .{chip_name} border-style",
                            )
                            self.assertEqual(
                                _parse_rgb_or_hex(chip["borderColor"])[:3],
                                expected_border_rgb,
                                f"{theme}/{variant_name} .{chip_name} border-color",
                            )

                        pending_bg_rgba = _parse_rgb_or_hex(styles["pending"]["bg"])
                        muted_bg_rgba = _parse_rgb_or_hex(styles["muted"]["bg"])

                        checks = (
                            (".is-pending", styles["pending"]["color"], pending_bg_rgba),
                            (".is-pending .workflow-chain-step-state", styles["pendingState"]["color"], pending_bg_rgba),
                            (".is-muted", styles["muted"]["color"], muted_bg_rgba),
                        )
                        for sky_name, sky_rgb in (("sky0", sky0_rgb), ("sky1", sky1_rgb)):
                            banner_surface = _composite(banner_rgba, sky_rgb)
                            for label, fg_color, chip_bg_rgba in checks:
                                chip_surface = _composite(chip_bg_rgba, banner_surface)
                                ratio = _contrast_ratio(_parse_rgb_or_hex(fg_color)[:3], chip_surface)
                                self.assertGreaterEqual(
                                    ratio,
                                    4.5,
                                    f"{theme}/{variant_name}/{sky_name} {label}: {ratio:.2f}",
                                )

    def test_workflow_chain_badge_meets_wcag_aa_in_both_themes(self):
        badge_states = (
            ("running", "workflow-chain-banner", "badge badge-info"),
            ("checkpoint", "workflow-chain-banner is-checkpoint", "badge badge-info"),
            ("paused", "workflow-chain-banner is-paused", "badge badge-warn"),
            ("completed", "workflow-chain-banner is-completed", "badge badge-ok"),
        )
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                page = self._open_page(theme)
                for state_name, banner_class, badge_class in badge_states:
                    with self.subTest(state=state_name):
                        styles = page.evaluate(
                            """([bannerClass, badgeClass]) => {
                                const rootCs = getComputedStyle(document.documentElement);
                                const banner = document.getElementById('workflow-chain-banner');
                                const badge = document.getElementById('workflow-chain-badge');
                                banner.className = bannerClass;
                                badge.className = badgeClass;
                                const bannerCs = getComputedStyle(banner);
                                const badgeCs = getComputedStyle(badge);
                                return {
                                    sky0: rootCs.getPropertyValue('--sky-0').trim(),
                                    sky1: rootCs.getPropertyValue('--sky-1').trim(),
                                    glassStrong: rootCs.getPropertyValue('--glass-strong').trim(),
                                    bannerBg: bannerCs.backgroundColor,
                                    badgeBg: badgeCs.backgroundColor,
                                    badgeColor: badgeCs.color,
                                    borderStyle: badgeCs.borderTopStyle,
                                    borderWidth: badgeCs.borderTopWidth,
                                };
                            }""",
                            [banner_class, badge_class],
                        )

                        sky0_rgb = _parse_rgb_or_hex(styles["sky0"])[:3]
                        sky1_rgb = _parse_rgb_or_hex(styles["sky1"])[:3]
                        glass_strong_rgba = _parse_rgb_or_hex(styles["glassStrong"])
                        banner_rgba = _parse_rgb_or_hex(styles["bannerBg"])
                        badge_bg_rgba = _parse_rgb_or_hex(styles["badgeBg"])
                        badge_fg_rgb = _parse_rgb_or_hex(styles["badgeColor"])[:3]

                        self.assertEqual(
                            styles["borderStyle"],
                            "solid",
                            f"{theme}/{state_name} badge border-style",
                        )
                        self.assertEqual(
                            styles["borderWidth"],
                            "1px",
                            f"{theme}/{state_name} badge border-width",
                        )
                        self.assertEqual(
                            badge_bg_rgba[:3],
                            glass_strong_rgba[:3],
                            f"{theme}/{state_name} badge background RGB should use --glass-strong",
                        )
                        self.assertAlmostEqual(
                            badge_bg_rgba[3],
                            glass_strong_rgba[3],
                            places=2,
                            msg=f"{theme}/{state_name} badge background alpha should use --glass-strong",
                        )

                        for sky_name, sky_rgb in (("sky0", sky0_rgb), ("sky1", sky1_rgb)):
                            banner_surface = _composite(banner_rgba, sky_rgb)
                            badge_surface = _composite(badge_bg_rgba, banner_surface)
                            ratio = _contrast_ratio(badge_fg_rgb, badge_surface)
                            self.assertGreaterEqual(
                                ratio,
                                4.5,
                                f"{theme}/{state_name}/{sky_name} #workflow-chain-badge: {ratio:.2f}",
                            )

    def test_chem_inspector_table_isolation_scroll_padding_and_peak_bar_contrast(self):
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                page = self._open_page(theme, route_path="/studio.html")
                data = page.evaluate("""() => {
                    const rootCs = getComputedStyle(document.documentElement);
                    const tokens = {
                        sky0: rootCs.getPropertyValue('--sky-0').trim(),
                        glassStrong: rootCs.getPropertyValue('--glass-strong').trim(),
                        bgSubtle: rootCs.getPropertyValue('--bg-subtle').trim(),
                        controlBorder: rootCs.getPropertyValue('--control-border').trim(),
                        accent: rootCs.getPropertyValue('--accent').trim(),
                        accentSoft: rootCs.getPropertyValue('--accent-soft').trim(),
                        textPrimary: rootCs.getPropertyValue('--text-primary').trim(),
                        textSecondary: rootCs.getPropertyValue('--text-secondary').trim(),
                        warn: rootCs.getPropertyValue('--warn').trim(),
                        warnSoft: rootCs.getPropertyValue('--warn-soft').trim(),
                        stickyClear: rootCs.getPropertyValue('--table-sticky-clear').trim(),
                    };

                    // Populate a row in the main molecule table to verify .grid-scroll styling stays intact.
                    const mainRows = document.getElementById('rows');
                    const mainTr = document.createElement('tr');
                    for (let i = 0; i < 13; i++) {
                        const td = document.createElement('td');
                        td.textContent = i === 12 ? 'PAINS' : String(i);
                        mainTr.appendChild(td);
                    }
                    mainRows.appendChild(mainTr);

                    const mainTh = document.querySelector('#studio .grid-scroll th');
                    const mainThCs = getComputedStyle(mainTh);
                    const mainLastTd = mainTr.querySelector('td:last-child');
                    const mainLastTdCs = getComputedStyle(mainLastTd);

                    // Open #chem-inspector and populate realistic isotope peaks and protonation variants.
                    const dialog = document.getElementById('chem-inspector');
                    if (!dialog.open) dialog.showModal();
                    const results = document.getElementById('inspect-results');
                    results.hidden = false;
                    const tbody = document.getElementById('inspect-peaks');
                    tbody.innerHTML = '';
                    for (const [nominal, mass, intensity] of [
                        [50, '49.992330', 100],
                        [52, '51.989380', 31.98],
                        [53, '52.992735', 0.35],
                    ]) {
                        const tr = document.createElement('tr');
                        const td0 = document.createElement('td');
                        td0.textContent = String(nominal);
                        const td1 = document.createElement('td');
                        td1.textContent = mass;
                        const td2 = document.createElement('td');
                        const bar = document.createElement('span');
                        bar.className = 'peak-bar';
                        bar.style.width = intensity + '%';
                        bar.setAttribute('aria-hidden', 'true');
                        td2.append(bar, intensity.toFixed(2) + '%');
                        tr.append(td0, td1, td2);
                        tbody.appendChild(tr);
                    }
                    const variants = document.getElementById('inspect-variants');
                    variants.innerHTML = '<li><strong>#1</strong><span>Charge 0</span><code>CC(=O)Oc1ccccc1C(=O)O</code></li>';

                    const dialogCs = getComputedStyle(dialog);
                    const inspTh = dialog.querySelector('th');
                    const inspThCs = getComputedStyle(inspTh);
                    const firstTd = tbody.querySelector('tr td:first-child');
                    const firstTdCs = getComputedStyle(firstTd);
                    const lastTd = tbody.querySelector('tr td:last-child');
                    const lastTdCs = getComputedStyle(lastTd);
                    const bar = tbody.querySelector('.peak-bar');
                    const barCs = getComputedStyle(bar);

                    const freshRect = results.getBoundingClientRect();
                    results.classList.add('is-stale');
                    results.getAnimations().forEach(a => a.finish());
                    const staleRect = results.getBoundingClientRect();
                    const staleCs = getComputedStyle(results);
                    const staleP = results.querySelector('p');
                    const stalePCs = getComputedStyle(staleP);
                    const staleCode = variants.querySelector('code');
                    const staleCodeCs = getComputedStyle(staleCode);

                    return {
                        tokens,
                        mainTable: {
                            thPosition: mainThCs.position,
                            thBg: mainThCs.backgroundColor,
                            lastTdColor: mainLastTdCs.color,
                        },
                        inspector: {
                            scrollPaddingTop: dialogCs.scrollPaddingTop,
                            thPosition: inspThCs.position,
                            thFontWeight: inspThCs.fontWeight,
                            thBg: inspThCs.backgroundColor,
                            firstTdColor: firstTdCs.color,
                            firstTdFontSize: firstTdCs.fontSize,
                            lastTdColor: lastTdCs.color,
                            lastTdFontSize: lastTdCs.fontSize,
                            barBorderTopWidth: barCs.borderTopWidth,
                            barBorderRightWidth: barCs.borderRightWidth,
                            barBorderBottomWidth: barCs.borderBottomWidth,
                            barBorderLeftWidth: barCs.borderLeftWidth,
                            barBorderTopColor: barCs.borderTopColor,
                            barBorderLeftColor: barCs.borderLeftColor,
                            staleOpacity: staleCs.opacity,
                            staleBorderStyle: staleCs.borderTopStyle,
                            staleBorderWidth: staleCs.borderTopWidth,
                            staleBorderColor: staleCs.borderTopColor,
                            staleBg: staleCs.backgroundColor,
                            stalePColor: stalePCs.color,
                            staleCodeColor: staleCodeCs.color,
                            staleCodeBg: staleCodeCs.backgroundColor,
                            widthDelta: Math.abs(staleRect.width - freshRect.width),
                            heightDelta: Math.abs(staleRect.height - freshRect.height),
                        },
                    };
                }""")

                tokens = data["tokens"]
                sky_rgb = _parse_rgb_or_hex(tokens["sky0"])[:3]
                dialog_bg = _composite(_parse_rgb_or_hex(tokens["glassStrong"]), sky_rgb)
                expected_control_border = _parse_rgb_or_hex(tokens["controlBorder"])[:3]
                expected_accent = _parse_rgb_or_hex(tokens["accent"])[:3]
                expected_text = _parse_rgb_or_hex(tokens["textPrimary"])[:3]
                expected_warn = _parse_rgb_or_hex(tokens["warn"])[:3]

                # Main molecule table retains sticky header and warning notes color.
                main_table = data["mainTable"]
                self.assertEqual(main_table["thPosition"], "sticky")
                self.assertEqual(_parse_rgb_or_hex(main_table["thBg"])[:3], sky_rgb)
                self.assertEqual(_parse_rgb_or_hex(main_table["lastTdColor"])[:3], expected_warn)

                # #chem-inspector has safe scroll-padding-top, non-sticky th, and neutral td:last-child.
                insp = data["inspector"]
                self.assertEqual(insp["scrollPaddingTop"], tokens["stickyClear"])
                self.assertEqual(insp["thPosition"], "static")
                self.assertEqual(insp["thFontWeight"], "600")
                self.assertEqual(_parse_rgb_or_hex(insp["thBg"])[3], 0.0)
                self.assertEqual(insp["lastTdColor"], insp["firstTdColor"])
                self.assertEqual(insp["lastTdFontSize"], insp["firstTdFontSize"])
                self.assertEqual(_parse_rgb_or_hex(insp["lastTdColor"])[:3], expected_text)

                # .peak-bar outline uses 1px --control-border + 2px --accent left edge with >= 3:1 contrast.
                self.assertEqual(insp["barBorderTopWidth"], "1px")
                self.assertEqual(insp["barBorderRightWidth"], "1px")
                self.assertEqual(insp["barBorderBottomWidth"], "1px")
                self.assertEqual(insp["barBorderLeftWidth"], "2px")
                border_rgb = _parse_rgb_or_hex(insp["barBorderTopColor"])[:3]
                accent_rgb = _parse_rgb_or_hex(insp["barBorderLeftColor"])[:3]
                self.assertEqual(border_rgb, expected_control_border)
                self.assertEqual(accent_rgb, expected_accent)

                border_ratio = _contrast_ratio(border_rgb, dialog_bg)
                self.assertGreaterEqual(
                    border_ratio,
                    3.0,
                    f"{theme} .peak-bar border vs --dialog-background: {border_ratio:.2f}",
                )
                accent_ratio = _contrast_ratio(accent_rgb, dialog_bg)
                self.assertGreaterEqual(
                    accent_ratio,
                    3.0,
                    f"{theme} .peak-bar left border vs --dialog-background: {accent_ratio:.2f}",
                )
                bar_fill_bg = _composite(_parse_rgb_or_hex(tokens["accentSoft"]), dialog_bg)
                text_ratio = _contrast_ratio(expected_text, bar_fill_bg)
                self.assertGreaterEqual(
                    text_ratio,
                    4.5,
                    f"{theme} #chem-inspector td:last-child text over .peak-bar fill: {text_ratio:.2f}",
                )

                # #inspect-results.is-stale uses dashed --warn border and --warn-soft tint with full opacity.
                self.assertEqual(insp["staleOpacity"], "1")
                self.assertEqual(insp["staleBorderStyle"], "dashed")
                self.assertEqual(insp["staleBorderWidth"], "1px")
                self.assertLessEqual(insp["widthDelta"], 0.5)
                self.assertLessEqual(insp["heightDelta"], 0.5)
                stale_border_rgb = _parse_rgb_or_hex(insp["staleBorderColor"])[:3]
                self.assertEqual(stale_border_rgb, expected_warn)
                stale_border_ratio = _contrast_ratio(stale_border_rgb, dialog_bg)
                self.assertGreaterEqual(
                    stale_border_ratio,
                    3.0,
                    f"{theme} #inspect-results.is-stale dashed border vs --dialog-background: {stale_border_ratio:.2f}",
                )

                stale_container_bg = _composite(_parse_rgb_or_hex(insp["staleBg"]), dialog_bg)
                stale_p_rgb = _parse_rgb_or_hex(insp["stalePColor"])[:3]
                stale_p_ratio = _contrast_ratio(stale_p_rgb, stale_container_bg)
                self.assertGreaterEqual(
                    stale_p_ratio,
                    4.5,
                    f"{theme} #inspect-results.is-stale p contrast: {stale_p_ratio:.2f}",
                )

                stale_code_bg = _composite(_parse_rgb_or_hex(insp["staleCodeBg"]), stale_container_bg)
                stale_code_rgb = _parse_rgb_or_hex(insp["staleCodeColor"])[:3]
                stale_code_ratio = _contrast_ratio(stale_code_rgb, stale_code_bg)
                self.assertGreaterEqual(
                    stale_code_ratio,
                    4.5,
                    f"{theme} #inspect-results.is-stale #inspect-variants code contrast: {stale_code_ratio:.2f}",
                )

        # In forced-colors mode, .peak-bar and #inspect-results.is-stale keep visible borders.
        fc_page = self._open_page("light", route_path="/studio.html", forced_colors="active")
        fc_styles = fc_page.evaluate("""() => {
            const dialog = document.getElementById('chem-inspector');
            if (!dialog.open) dialog.showModal();
            const results = document.getElementById('inspect-results');
            results.hidden = false;
            results.classList.add('is-stale');
            const tbody = document.getElementById('inspect-peaks');
            tbody.innerHTML = '<tr><td>50</td><td>49.992330</td><td><span class="peak-bar" style="width:100%" aria-hidden="true"></span>100.00%</td></tr>';
            const barCs = getComputedStyle(tbody.querySelector('.peak-bar'));
            const staleCs = getComputedStyle(results);
            return {
                barTopWidth: barCs.borderTopWidth,
                barTopStyle: barCs.borderTopStyle,
                staleTopWidth: staleCs.borderTopWidth,
                staleTopStyle: staleCs.borderTopStyle,
            };
        }""")
        self.assertEqual(fc_styles["barTopWidth"], "1px")
        self.assertEqual(fc_styles["barTopStyle"], "solid")
        self.assertEqual(fc_styles["staleTopWidth"], "1px")
        self.assertEqual(fc_styles["staleTopStyle"], "dashed")

        # In prefers-reduced-motion: reduce, #inspect-results disables border/background transitions.
        rm_page = self._open_page("light", route_path="/studio.html", reduced_motion="reduce")
        rm_transition_prop = rm_page.evaluate("""() => {
            const dialog = document.getElementById('chem-inspector');
            if (!dialog.open) dialog.showModal();
            const results = document.getElementById('inspect-results');
            results.hidden = false;
            return getComputedStyle(results).transitionProperty;
        }""")
        self.assertEqual(rm_transition_prop, "none")

    def test_workbench_region_landmarks_have_localized_names_in_both_locales(self):
        page = self._open_page("light")

        def audit_regions():
            return page.evaluate("""() => {
                const unnamed = [];
                const named = {};
                for (const el of document.querySelectorAll('[role="region"]')) {
                    const ariaLabel = (el.getAttribute('aria-label') || '').trim();
                    const labelledBy = (el.getAttribute('aria-labelledby') || '').trim();
                    let resolvedName = ariaLabel;
                    if (!resolvedName && labelledBy) {
                        const parts = [];
                        for (const id of labelledBy.split(/\\s+/)) {
                            const ref = document.getElementById(id);
                            if (!ref) { parts.length = 0; break; }
                            const text = (ref.textContent || '').trim() || (ref.getAttribute('aria-label') || '').trim();
                            if (!text) { parts.length = 0; break; }
                            parts.push(text);
                        }
                        resolvedName = parts.join(' ').trim();
                    }
                    if (!resolvedName) {
                        unnamed.push({ id: el.id || '', className: el.className || '' });
                    } else if (el.id) {
                        named[el.id] = resolvedName;
                    }
                }
                return { unnamed, named };
            }""")

        en_res = audit_regions()
        self.assertEqual(en_res["unnamed"], [], f"English locale unnamed regions: {en_res['unnamed']}")
        for card_id in ("predict-rec-card", "scaffold-rec-card", "egmof-rec-card", "search-rec-card"):
            self.assertTrue(en_res["named"].get(card_id), f"en missing name for #{card_id}")
            self.assertNotRegex(en_res["named"][card_id], r"[\u4e00-\u9fff]")
        self.assertEqual(en_res["named"].get("history-compare-bar"), "Run comparison bar")

        # Toggle to Chinese and verify all regions remain named and localized.
        page.locator("#btn-lang-toggle").click()
        zh_res = audit_regions()
        self.assertEqual(zh_res["unnamed"], [], f"Chinese locale unnamed regions: {zh_res['unnamed']}")
        for card_id in ("predict-rec-card", "scaffold-rec-card", "egmof-rec-card", "search-rec-card"):
            self.assertRegex(zh_res["named"].get(card_id, ""), r"[\u4e00-\u9fff]")
        self.assertEqual(zh_res["named"].get("history-compare-bar"), "任务对比栏")


if __name__ == "__main__":
    unittest.main()
