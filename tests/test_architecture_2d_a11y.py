"""Regression tests for WCAG 1.4.3 contrast and WCAG 1.4.12 text spacing on zao_architecture_2d.html."""

from __future__ import annotations

import re
import shutil
import unittest
from pathlib import Path

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    PlaywrightError = Exception
    expect = None
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
ARCH_2D_HTML = ROOT / "docs" / "architecture" / "zao_architecture_2d.html"

WCAG_TEXT_SPACING_CSS = """
* {
  line-height: 1.5 !important;
  letter-spacing: 0.12em !important;
  word-spacing: 0.16em !important;
}
p {
  margin-bottom: 2em !important;
}
"""


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    cleaned = value.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _blend(fg: tuple[int, int, int], bg: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return tuple(round(fg[i] * alpha + bg[i] * (1.0 - alpha)) for i in range(3))


def _parse_css_vars(html_text: str, selector: str) -> dict[str, str]:
    match = re.search(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", html_text, flags=re.S)
    if not match:
        raise AssertionError(f"CSS block {selector!r} not found")
    return {
        name: val.strip()
        for name, val in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", match.group(1))
    }


def _find_chromium_executable() -> str | None:
    for candidate in ("chromium", "chromium-browser", "google-chrome"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


class Architecture2DContrastAndLayoutStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = ARCH_2D_HTML.read_text(encoding="utf-8")

    def test_no_inline_node_opacity_dimming_and_contrast_safe_classes_present(self) -> None:
        self.assertNotIn("g.style.opacity", self.html)
        self.assertIn("is-dimmed", self.html)
        self.assertIn("is-highlighted", self.html)

        dimmed_rule = re.search(
            r"\.node-group\.is-dimmed\s+\.node-rect\s*\{([^}]*)\}",
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(dimmed_rule)
        rule_body = dimmed_rule.group(1)
        self.assertIn("fill: var(--secondary)", rule_body)
        self.assertIn("stroke: var(--border-dimmed)", rule_body)
        self.assertRegex(rule_body, r"stroke-dasharray\s*:")
        self.assertIn("stroke-width: 1.5px", rule_body)

    def test_dimmed_stroke_tokens_and_arrow_marker_meet_wcag_non_text_contrast(self) -> None:
        light = _parse_css_vars(self.html, ":root")
        dark = _parse_css_vars(self.html, "html.dark")

        self.assertEqual(light["--border"].lower(), "#cfdae4")
        self.assertEqual(dark["--border"].lower(), "#31415b")
        self.assertEqual(light["--border-dimmed"].lower(), "#6b798c")
        self.assertEqual(light["--edge-dimmed"].lower(), "#6b798c")
        self.assertEqual(dark["--border-dimmed"].lower(), "#6e809b")
        self.assertEqual(dark["--edge-dimmed"].lower(), "#6e809b")

        self.assertRegex(
            self.html,
            re.compile(r'<marker[^>]*id="arrow-dimmed"[^>]*>.*?fill="var\(--edge-dimmed\)"', re.S),
        )
        self.assertNotIn('edge.setAttribute("opacity", "0.28")', self.html)
        self.assertNotIn('"0.35"', self.html)

        light_expectations = [
            ("--background", 3.73),
            ("--secondary", 3.93),
            ("--card", 4.15),
        ]
        for token_name in ("--border-dimmed", "--edge-dimmed"):
            fg = _hex_to_rgb(light[token_name])
            for surface, min_ratio in light_expectations:
                cr = _contrast_ratio(fg, _hex_to_rgb(light[surface]))
                self.assertGreaterEqual(
                    round(cr, 2),
                    min_ratio,
                    f"light {token_name} on {surface} contrast {cr:.2f} < {min_ratio}",
                )

        dark_expectations = [
            ("--background", 4.55),
            ("--secondary", 3.59),
            ("--card", 4.00),
        ]
        for token_name in ("--border-dimmed", "--edge-dimmed"):
            fg = _hex_to_rgb(dark[token_name])
            for surface, min_ratio in dark_expectations:
                cr = _contrast_ratio(fg, _hex_to_rgb(dark[surface]))
                self.assertGreaterEqual(
                    round(cr, 2),
                    min_ratio,
                    f"dark {token_name} on {surface} contrast {cr:.2f} < {min_ratio}",
                )

    def test_ensemble_banner_tokens_and_theme_contrast_meet_wcag_aa(self) -> None:
        light = _parse_css_vars(self.html, ":root")
        dark = _parse_css_vars(self.html, "html.dark")

        self.assertEqual(light["--chart-3"].lower(), "#6d28d9")
        banner_match = re.search(
            r'<rect[^>]*class="node-banner-rect"[^>]*fill-opacity="([0-9.]+)"',
            self.html,
        )
        self.assertIsNotNone(banner_match, "Expected .node-banner-rect with fill-opacity")
        banner_alpha = float(banner_match.group(1))
        self.assertLessEqual(banner_alpha, 0.12)

        for theme_name, tokens in (("light", light), ("dark", dark)):
            c3 = _hex_to_rgb(tokens["--chart-3"])
            for surface in ("--card", "--background", "--secondary"):
                bg = _hex_to_rgb(tokens[surface])
                cr = _contrast_ratio(c3, bg)
                self.assertGreaterEqual(
                    cr,
                    4.5,
                    f"{theme_name} --chart-3 on {surface} contrast {cr:.2f} < 4.5",
                )
            for surface in ("--card", "--secondary"):
                bg = _hex_to_rgb(tokens[surface])
                tinted = _blend(c3, bg, banner_alpha)
                cr = _contrast_ratio(c3, tinted)
                self.assertGreaterEqual(
                    cr,
                    4.5,
                    f"{theme_name} --chart-3 on {banner_alpha} tinted {surface} contrast {cr:.2f} < 4.5",
                )

            for fg_token in (
                "--foreground",
                "--muted-foreground",
                "--primary",
                "--chart-1",
                "--chart-2",
                "--chart-4",
                "--chart-5",
            ):
                fg = _hex_to_rgb(tokens[fg_token])
                for surface in ("--card", "--background", "--secondary"):
                    bg = _hex_to_rgb(tokens[surface])
                    cr = _contrast_ratio(fg, bg)
                    self.assertGreaterEqual(
                        cr,
                        4.5,
                        f"{theme_name} {fg_token} on {surface} contrast {cr:.2f} < 4.5",
                    )

    def test_wrapping_foreign_object_and_layout_sync_hooks_exist(self) -> None:
        self.assertIn("<foreignObject", self.html)
        self.assertIn("class=\"node-content", self.html)
        self.assertIn("class=\"node-head\"", self.html)
        self.assertIn("function syncLayout()", self.html)
        self.assertIn("ResizeObserver", self.html)
        self.assertIn('g.querySelector(".node-content")', self.html)


@unittest.skipUnless(sync_playwright, "install Playwright to run browser accessibility regressions")
class Architecture2DA11yBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        executable = _find_chromium_executable()
        try:
            cls.browser = cls.playwright.chromium.launch(
                executable_path=executable,
                headless=True,
                args=["--no-sandbox"],
            )
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def _open_page(self, query: str = ""):
        context = self.browser.new_context(viewport={"width": 1440, "height": 960})
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(5000)
        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        page.goto(f"{ARCH_2D_HTML.resolve().as_uri()}{query}")
        page.wait_for_load_state("load")
        return page

    def _assert_all_nodes_full_opacity_and_contrast(self, page, state_label: str) -> None:
        result = page.evaluate(
            """() => {
              function parseRgb(str) {
                const m = str && str.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
                if (!m) return null;
                return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
              }
              function blend(fg, bg, alpha) {
                return [
                  Math.round(fg[0] * alpha + bg[0] * (1 - alpha)),
                  Math.round(fg[1] * alpha + bg[1] * (1 - alpha)),
                  Math.round(fg[2] * alpha + bg[2] * (1 - alpha)),
                ];
              }
              function lum(rgb) {
                const f = (c) => {
                  const s = c / 255;
                  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
                };
                return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]);
              }
              function contrast(c1, c2) {
                const l1 = lum(c1), l2 = lum(c2);
                return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
              }

              const opacityFailures = [];
              const contrastFailures = [];
              const dimmedCount = document.querySelectorAll('.node-group.is-dimmed').length;

              document.querySelectorAll('.node-group').forEach((g) => {
                const id = g.dataset.id;
                const gOpacity = Number(getComputedStyle(g).opacity);
                if (gOpacity < 0.999) {
                  opacityFailures.push({ id, opacity: gOpacity });
                }
                const rect = g.querySelector('.node-rect');
                const cardBg = parseRgb(getComputedStyle(rect).fill);
                if (!cardBg) return;

                if (g.classList.contains('is-dimmed')) {
                  const dash = getComputedStyle(rect).strokeDasharray;
                  if (!dash || dash === 'none') {
                    opacityFailures.push({ id, issue: 'dimmed-missing-dashed-stroke' });
                  }
                }

                const bannerRect = g.querySelector('.node-banner-rect');
                let bannerBg = null;
                if (bannerRect) {
                  const bFill = parseRgb(getComputedStyle(bannerRect).fill);
                  const bAlpha = Number(bannerRect.getAttribute('fill-opacity') || getComputedStyle(bannerRect).fillOpacity || 1);
                  if (bFill) bannerBg = blend(bFill, cardBg, bAlpha);
                }

                g.querySelectorAll('.node-content *').forEach((el) => {
                  const directText = Array.from(el.childNodes)
                    .filter((n) => n.nodeType === Node.TEXT_NODE)
                    .map((n) => n.textContent.trim())
                    .join('');
                  if (!directText) return;
                  const cs = getComputedStyle(el);
                  const elOpacity = Number(cs.opacity);
                  if (elOpacity < 0.999) {
                    opacityFailures.push({ id, text: directText, opacity: elOpacity });
                  }
                  const fg = parseRgb(cs.color);
                  if (!fg) return;
                  let bg = cardBg;
                  if (el.classList.contains('node-banner') && bannerBg) {
                    bg = bannerBg;
                  } else {
                    const codeBox = el.closest('.node-code');
                    if (codeBox) {
                      const codeBg = parseRgb(getComputedStyle(codeBox).backgroundColor);
                      if (codeBg && codeBg[3] > 0) bg = blend(codeBg, cardBg, codeBg[3]);
                    }
                  }
                  const cr = contrast(fg, bg);
                  if (cr < 4.5) {
                    contrastFailures.push({ id, text: directText, contrast: Number(cr.toFixed(2)) });
                  }
                });
              });

              return { opacityFailures, contrastFailures, dimmedCount };
            }"""
        )
        self.assertEqual(
            result["opacityFailures"],
            [],
            f"Opacity/dimmed-style failures in {state_label}: {result['opacityFailures']}",
        )
        self.assertEqual(
            result["contrastFailures"],
            [],
            f"Contrast failures (<4.5:1) in {state_label}: {result['contrastFailures']}",
        )
        return result["dimmedCount"]

    def test_no_opacity_dimming_and_contrast_safe_states_light_and_dark(self) -> None:
        page = self._open_page("?lang=en")

        for theme in ("light", "dark"):
            if theme == "dark":
                page.locator("#toggle-theme").click()
                page.wait_for_timeout(250)

            self._assert_all_nodes_full_opacity_and_contrast(page, f"{theme}/default")

            # Click ensemble_tx to trigger neighbor highlighting and non-neighbor dimming
            page.locator('.node-group[data-id="ensemble_tx"]').click()
            page.wait_for_timeout(250)
            dimmed = self._assert_all_nodes_full_opacity_and_contrast(page, f"{theme}/selected-ensemble_tx")
            self.assertGreater(dimmed, 0)

            # Click stage filter 'prep' to dim backbone + downstream (including ensemble_tx banner)
            page.locator('.stage-filter[data-filter="prep"]').click()
            page.wait_for_timeout(250)
            dimmed = self._assert_all_nodes_full_opacity_and_contrast(page, f"{theme}/filter-prep")
            self.assertGreater(dimmed, 0)

            # Reset stage filter to 'all'
            page.locator('.stage-filter[data-filter="all"]').click()
            page.wait_for_timeout(250)
            dimmed = self._assert_all_nodes_full_opacity_and_contrast(page, f"{theme}/filter-all")
            self.assertEqual(dimmed, 0)

    def test_dimmed_nodes_edges_focus_and_decorative_borders_in_both_themes(self) -> None:
        page = self._open_page("?lang=en")

        for theme in ("light", "dark"):
            if theme == "dark":
                page.locator("#toggle-theme").click()
                page.wait_for_timeout(200)

            expected_border = "#cfdae4" if theme == "light" else "#31415b"
            expected_dimmed = "#6b798c" if theme == "light" else "#6e809b"

            # Select a node to dim unconnected nodes and edges
            page.locator('.node-group[data-id="ensemble_tx"]').click()
            page.wait_for_timeout(200)

            sel_report = page.evaluate("""() => {
                const cs = getComputedStyle(document.documentElement);
                const dimmedRect = document.querySelector('.node-group.is-dimmed .node-rect');
                const dimmedNode = document.querySelector('.node-group.is-dimmed');
                const activeEdge = Array.from(document.querySelectorAll('#edges-layer .edge'))
                    .find((e) => e.getAttribute('marker-end') === 'url(#arrow-active)');
                const dimmedEdges = Array.from(document.querySelectorAll('#edges-layer .edge'))
                    .filter((e) => e.getAttribute('marker-end') === 'url(#arrow-dimmed)');
                const arrowDimmedPath = document.querySelector('#arrow-dimmed path');
                const cardBorder = getComputedStyle(document.querySelector('.card')).borderTopColor;
                const pillBorder = getComputedStyle(document.querySelector('.pill')).borderTopColor;
                const laneStroke = getComputedStyle(document.querySelector('.lane-rect')).stroke;
                return {
                    borderToken: cs.getPropertyValue('--border').trim(),
                    borderDimmedToken: cs.getPropertyValue('--border-dimmed').trim(),
                    edgeDimmedToken: cs.getPropertyValue('--edge-dimmed').trim(),
                    focusRingToken: cs.getPropertyValue('--focus-ring').trim(),
                    dimmedNodeId: dimmedNode ? dimmedNode.dataset.id : null,
                    dimmedRectStroke: dimmedRect ? getComputedStyle(dimmedRect).stroke : null,
                    dimmedRectDash: dimmedRect ? getComputedStyle(dimmedRect).strokeDasharray : null,
                    activeEdgeStrokeWidth: activeEdge ? activeEdge.getAttribute('stroke-width') : null,
                    activeEdgeOpacity: activeEdge ? activeEdge.getAttribute('opacity') : null,
                    dimmedEdgeCount: dimmedEdges.length,
                    dimmedEdgeOpacities: [...new Set(dimmedEdges.map((e) => e.getAttribute('opacity')))],
                    dimmedEdgeWidths: [...new Set(dimmedEdges.map((e) => e.getAttribute('stroke-width')))],
                    dimmedEdgeStrokes: [...new Set(dimmedEdges.map((e) => getComputedStyle(e).stroke))],
                    arrowDimmedFill: arrowDimmedPath ? getComputedStyle(arrowDimmedPath).fill : null,
                    cardBorder,
                    pillBorder,
                    laneStroke,
                };
            }""")

            self.assertEqual(sel_report["borderToken"].lower(), expected_border)
            self.assertEqual(sel_report["borderDimmedToken"].lower(), expected_dimmed)
            self.assertEqual(sel_report["edgeDimmedToken"].lower(), expected_dimmed)
            self.assertGreater(sel_report["dimmedEdgeCount"], 0)
            self.assertEqual(sel_report["dimmedEdgeOpacities"], ["1"])
            self.assertEqual(sel_report["dimmedEdgeWidths"], ["1.2"])
            self.assertEqual(sel_report["activeEdgeStrokeWidth"], "2.6")
            self.assertEqual(sel_report["activeEdgeOpacity"], "1")

            expected_dimmed_rgb = _hex_to_rgb(expected_dimmed)
            expected_border_rgb = _hex_to_rgb(expected_border)
            for rgb_str in (
                sel_report["dimmedRectStroke"],
                sel_report["arrowDimmedFill"],
                *sel_report["dimmedEdgeStrokes"],
            ):
                m = re.match(r"rgb\(\s*(\d+),\s*(\d+),\s*(\d+)\)", rgb_str or "")
                self.assertIsNotNone(m, f"Unexpected color string: {rgb_str}")
                self.assertEqual(tuple(int(x) for x in m.groups()), expected_dimmed_rgb)

            for decorative_str in (
                sel_report["cardBorder"],
                sel_report["pillBorder"],
                sel_report["laneStroke"],
            ):
                m = re.match(r"rgb\(\s*(\d+),\s*(\d+),\s*(\d+)\)", decorative_str or "")
                self.assertIsNotNone(m, f"Unexpected decorative color string: {decorative_str}")
                self.assertEqual(tuple(int(x) for x in m.groups()), expected_border_rgb)

            # Keyboard focus on a dimmed node displays --focus-ring (:focus-visible)
            page.locator("#zoom-reset").focus()
            page.keyboard.press("Tab")
            page.wait_for_timeout(250)
            focused_info = page.evaluate("""() => {
                const el = document.activeElement;
                const rect = el && el.querySelector('.node-rect');
                return {
                    isDimmed: el ? el.classList.contains('is-dimmed') : false,
                    matchesFocusVisible: el ? el.matches(':focus-visible') : false,
                    outlineColor: el ? getComputedStyle(el).outlineColor : null,
                    rectStroke: rect ? getComputedStyle(rect).stroke : null,
                };
            }""")
            self.assertTrue(focused_info["isDimmed"], "Expected Tab after #zoom-reset to focus a dimmed node")
            self.assertTrue(focused_info["matchesFocusVisible"])
            for focus_color in (focused_info["outlineColor"], focused_info["rectStroke"]):
                fm = re.match(r"rgb\(\s*(\d+),\s*(\d+),\s*(\d+)\)", focus_color or "")
                self.assertIsNotNone(fm, f"Unexpected focus color: {focus_color}")
                self.assertEqual(
                    tuple(int(x) for x in fm.groups()),
                    _hex_to_rgb(sel_report["focusRingToken"]),
                )

            # Stage filter 'prep' uses full-opacity dimmed edges and #arrow-dimmed
            page.locator('.stage-filter[data-filter="prep"]').click()
            page.wait_for_timeout(150)
            filter_report = page.evaluate("""() => {
                const edges = Array.from(document.querySelectorAll('#edges-layer .edge'));
                return {
                    count: edges.length,
                    opacities: [...new Set(edges.map((e) => e.getAttribute('opacity')))],
                    widths: [...new Set(edges.map((e) => e.getAttribute('stroke-width')))],
                    markers: [...new Set(edges.map((e) => e.getAttribute('marker-end')))],
                    strokes: [...new Set(edges.map((e) => getComputedStyle(e).stroke))],
                };
            }""")
            self.assertGreater(filter_report["count"], 0)
            self.assertEqual(filter_report["opacities"], ["1"])
            self.assertEqual(filter_report["widths"], ["1.2"])
            self.assertEqual(filter_report["markers"], ["url(#arrow-dimmed)"])
            for rgb_str in filter_report["strokes"]:
                m = re.match(r"rgb\(\s*(\d+),\s*(\d+),\s*(\d+)\)", rgb_str or "")
                self.assertIsNotNone(m)
                self.assertEqual(tuple(int(x) for x in m.groups()), expected_dimmed_rgb)

            # Reset stage filter to 'all' restores default --muted-foreground edges and #arrow
            page.locator('.stage-filter[data-filter="all"]').click()
            page.wait_for_timeout(150)
            reset_report = page.evaluate("""() => {
                const edges = Array.from(document.querySelectorAll('#edges-layer .edge'));
                return {
                    opacities: [...new Set(edges.map((e) => e.getAttribute('opacity')))],
                    widths: [...new Set(edges.map((e) => e.getAttribute('stroke-width')))],
                    markers: [...new Set(edges.map((e) => e.getAttribute('marker-end')))],
                };
            }""")
            self.assertEqual(reset_report["opacities"], ["1"])
            self.assertEqual(reset_report["widths"], ["1.8"])
            self.assertEqual(reset_report["markers"], ["url(#arrow)"])

    def _assert_zero_overflows_and_clean_layout(self, page, label: str) -> None:
        report = page.evaluate(
            """() => {
              if (window.__syncLayout) window.__syncLayout();
              const svg = document.getElementById('arch-svg');
              const vb = svg.getAttribute('viewBox').split(/\\s+/).map(Number);
              const vbHeight = vb[3];
              const overflows = [];
              const overlaps = [];

              document.querySelectorAll('.lane-header-fo').forEach((fo) => {
                const div = fo.querySelector('.lane-header');
                const foW = Number(fo.getAttribute('width'));
                const foH = Number(fo.getAttribute('height'));
                if (div.scrollWidth > div.clientWidth + 1.5 || div.scrollWidth > foW + 1.5) {
                  overflows.push({ type: 'lane-header-x', lane: fo.dataset.lane, scrollW: div.scrollWidth, clientW: div.clientWidth, foW });
                }
                if (div.scrollHeight > foH + 1.5) {
                  overflows.push({ type: 'lane-header-y', lane: fo.dataset.lane, scrollH: div.scrollHeight, foH });
                }
              });

              const nodeRects = [];
              document.querySelectorAll('.node-group').forEach((g) => {
                const id = g.dataset.id;
                const rect = g.querySelector('.node-rect');
                const fo = g.querySelector('.node-fo');
                const content = g.querySelector('.node-content');
                const x = Number(rect.getAttribute('x'));
                const y = Number(rect.getAttribute('y'));
                const w = Number(rect.getAttribute('width'));
                const h = Number(rect.getAttribute('height'));
                nodeRects.push({ id, x, y, w, h, right: x + w, bottom: y + h });

                if (y + h > vbHeight) {
                  overflows.push({ type: 'node-past-viewbox', id, bottom: y + h, vbHeight });
                }
                if (content.scrollWidth > content.clientWidth + 1.5 || content.scrollWidth > w + 1.5) {
                  overflows.push({ type: 'node-x', id, scrollW: content.scrollWidth, clientW: content.clientWidth, w });
                }
                if (content.scrollHeight > h + 1.5 || Number(fo.getAttribute('height')) < content.scrollHeight - 1.5) {
                  overflows.push({ type: 'node-y', id, scrollH: content.scrollHeight, h });
                }

                const head = content.querySelector('.node-head');
                if (head) {
                  const title = head.querySelector('.node-title');
                  const param = head.querySelector('.node-param');
                  if (title && param) {
                    const tr = title.getBoundingClientRect();
                    const pr = param.getBoundingClientRect();
                    const horizOverlap = tr.left < pr.right - 1 && pr.left < tr.right - 1;
                    const vertOverlap = tr.top < pr.bottom - 1 && pr.top < tr.bottom - 1;
                    if (horizOverlap && vertOverlap) {
                      overlaps.push({ type: 'head-collision', id });
                    }
                  }
                }
              });

              for (let i = 0; i < nodeRects.length; i++) {
                for (let j = i + 1; j < nodeRects.length; j++) {
                  const a = nodeRects[i], b = nodeRects[j];
                  if (a.x < b.right && b.x < a.right && a.y < b.bottom && b.y < a.bottom) {
                    overlaps.push({ type: 'node-overlap', a: a.id, b: b.id });
                  }
                }
              }

              return { overflows, overlaps, vbHeight };
            }"""
        )
        self.assertEqual(report["overflows"], [], f"Text/viewBox overflows in {label}: {report['overflows']}")
        self.assertEqual(report["overlaps"], [], f"Element overlaps in {label}: {report['overlaps']}")
        return report["vbHeight"]

    def test_no_text_overflow_in_zh_and_en_default_and_wcag_text_spacing(self) -> None:
        for lang in ("zh", "en"):
            page = self._open_page(f"?lang={lang}")
            default_h = self._assert_zero_overflows_and_clean_layout(page, f"{lang}/default")

            page.add_style_tag(content=WCAG_TEXT_SPACING_CSS)
            page.wait_for_timeout(120)
            spaced_h = self._assert_zero_overflows_and_clean_layout(page, f"{lang}/wcag-1.4.12")
            self.assertGreaterEqual(spaced_h, default_h)

    def test_no_text_overflow_at_200_percent_root_font_size_in_zh_and_en(self) -> None:
        for lang in ("zh", "en"):
            page = self._open_page(f"?lang={lang}")
            default_h = self._assert_zero_overflows_and_clean_layout(page, f"{lang}/16px")

            page.evaluate("document.documentElement.style.fontSize = '32px'")
            page.wait_for_timeout(180)
            enlarged_h = self._assert_zero_overflows_and_clean_layout(page, f"{lang}/32px")
            self.assertGreater(enlarged_h, default_h, f"{lang}: expected viewBox height to grow at 200% text size")

    def test_interactions_keyboard_activation_and_accessible_names(self) -> None:
        page = self._open_page("?lang=en")

        egnn = page.locator('.node-group[data-id="egnn"]')
        aria_label = egnn.get_attribute("aria-label") or ""
        self.assertIn("STAGE 1", aria_label)
        self.assertIn("3D Branch: 3-Layer EGNN", aria_label)
        self.assertIn("2.48M (1.11%)", aria_label)

        # Keyboard activation with Enter and Space
        egnn.focus()
        page.keyboard.press("Enter")
        expect(egnn).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#insp-title")).to_contain_text("EGNN_Network")
        expect(page.locator("#live-status")).to_contain_text("Selected module:")

        boltzmann = page.locator('.node-group[data-id="boltzmann"]')
        boltzmann.focus()
        page.keyboard.press("Space")
        expect(boltzmann).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#insp-title")).to_contain_text("Boltzmann Energy Weighting")

        # Switch language to Chinese and confirm accessible name updates from .node-content
        page.locator("#toggle-lang").click()
        zh_label = egnn.get_attribute("aria-label") or ""
        self.assertIn("3D 几何分支：3 层 EGNN", zh_label)


if __name__ == "__main__":
    unittest.main()
