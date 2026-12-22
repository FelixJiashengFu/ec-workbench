"""Regression guards for WCAG 2.2 accessibility on standalone 3D and 2D architecture pages."""

from __future__ import annotations

import re
import shutil
import unittest
from html.parser import HTMLParser
from pathlib import Path

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    PlaywrightError = Exception
    expect = None
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
ARCH_DIR = ROOT / "docs" / "architecture"
ARCH_3D_HTML = ARCH_DIR / "zao_architecture_3d.html"
ARCH_2D_HTML = ARCH_DIR / "zao_architecture_2d.html"


class _StructureParser(HTMLParser):
    """Collects elements by id and tracks parent-child nesting for semantic checks."""

    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, dict] = {}
        self.stack: list[dict] = []
        self.navs: list[dict] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        node = {
            "tag": tag,
            "attrs": attr_map,
            "parent": self.stack[-1] if self.stack else None,
            "children": [],
        }
        if self.stack:
            self.stack[-1]["children"].append(node)
        el_id = attr_map.get("id")
        if el_id:
            self.by_id[el_id] = node
        if tag == "nav":
            self.navs.append(node)
        self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx]["tag"] == tag:
                del self.stack[idx:]
                break


def _extract_css_block(html_text: str, selector: str) -> str:
    match = re.search(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", html_text, flags=re.S)
    if not match:
        raise AssertionError(f"CSS rule {selector!r} not found")
    return match.group(1)


def _extract_ui_text_section(html_text: str, lang: str) -> str:
    match = re.search(
        rf"const\s+UI_TEXT\s*=\s*\{{.*?{lang}\s*:\s*\{{(.*?)\n\s*\}},",
        html_text,
        flags=re.S,
    )
    if not match:
        raise AssertionError(f"UI_TEXT.{lang} block not found")
    return match.group(1)


class Architecture3DAccessibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = ARCH_3D_HTML.read_text(encoding="utf-8")
        cls.parsed = _StructureParser()
        cls.parsed.feed(cls.html)

    def test_scene3d_canvas_exposes_interactive_application_role_and_roledescription(self) -> None:
        self.assertIn("scene3d", self.parsed.by_id)
        canvas = self.parsed.by_id["scene3d"]
        self.assertEqual(canvas["tag"], "canvas")
        attrs = canvas["attrs"]
        self.assertEqual(attrs.get("role"), "application")
        self.assertNotEqual(attrs.get("role"), "img")
        self.assertEqual(attrs.get("tabindex"), "0")
        self.assertTrue(attrs.get("aria-roledescription"))
        self.assertTrue(attrs.get("aria-label"))

        for lang in ("zh", "en"):
            section = _extract_ui_text_section(self.html, lang)
            self.assertRegex(section, r'canvas_roledescription\s*:\s*"[^"]+"')
        self.assertIn('canvas.setAttribute("aria-roledescription", dict.canvas_roledescription)', self.html)

    def test_hover_pill_is_hoverable_tooltip_with_escape_dismissal(self) -> None:
        css_block = _extract_css_block(self.html, ".hover-pill")
        self.assertRegex(css_block, r"pointer-events\s*:\s*auto")
        self.assertNotRegex(css_block, r"pointer-events\s*:\s*none")

        self.assertIn("hover-pill", self.parsed.by_id)
        pill_attrs = self.parsed.by_id["hover-pill"]["attrs"]
        self.assertEqual(pill_attrs.get("role"), "tooltip")
        self.assertNotIn("aria-hidden", pill_attrs)

        self.assertIn("hoverPill.contains(e.relatedTarget)", self.html)
        self.assertIn('hoverPill.addEventListener("pointerleave"', self.html)
        self.assertRegex(
            self.html,
            r'document\.addEventListener\("keydown",\s*\(e\)\s*=>\s*\{[^}]*e\.key\s*===\s*"Escape"',
        )
        self.assertIn("dismissedHoverId", self.html)

    def test_quick_jump_uses_semantic_nav_heading_and_list(self) -> None:
        self.assertIn("quick-jump-heading", self.parsed.by_id)
        heading = self.parsed.by_id["quick-jump-heading"]
        self.assertEqual(heading["tag"], "h2")

        self.assertIn("module-jump-list", self.parsed.by_id)
        jump_list = self.parsed.by_id["module-jump-list"]
        self.assertEqual(jump_list["tag"], "ul")

        parent_nav = heading["parent"]
        self.assertIsNotNone(parent_nav)
        self.assertEqual(parent_nav["tag"], "nav")
        self.assertEqual(parent_nav["attrs"].get("aria-labelledby"), "quick-jump-heading")
        self.assertIs(jump_list["parent"], parent_nav)

        jump_css = _extract_css_block(self.html, ".jump-list")
        self.assertRegex(jump_css, r"list-style\s*:\s*none")

        render_match = re.search(r"function\s+renderJumpList\(\)\s*\{(.*?)\n\s{6}\}", self.html, flags=re.S)
        self.assertIsNotNone(render_match)
        render_body = render_match.group(1)
        self.assertIn('document.createElement("li")', render_body)
        self.assertIn("li.appendChild(btn)", render_body)
        self.assertIn("jumpList.appendChild(li)", render_body)

    def test_camera_controls_announce_status_without_startup_or_loop_noise(self) -> None:
        for lang in ("zh", "en"):
            section = _extract_ui_text_section(self.html, lang)
            for key in ("status_orbit", "status_zoom", "status_reset", "status_preset"):
                self.assertRegex(section, rf'{key}\s*:\s*"[^"]+"')

        self.assertRegex(self.html, r"function\s+announceStatus\(")
        self.assertIn("setTimeout(", self.html)

        for fn_name in ("orbitCamera", "zoomCamera", "resetCamera"):
            fn_match = re.search(rf"function\s+{fn_name}\([^)]*\)\s*\{{(.*?)\n\s*\}}", self.html, flags=re.S)
            self.assertIsNotNone(fn_match, f"Missing {fn_name}")
            self.assertIn("announceStatus(", fn_match.group(1))

        preset_match = re.search(
            r'querySelectorAll\("\.cam-preset"\)\.forEach\(\(btn\)\s*=>\s*\{(.*?)\n\s{6}\}\);',
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(preset_match)
        self.assertIn("announceStatus(", preset_match.group(1))

        loop_match = re.search(r"function\s+loop\(\)\s*\{(.*?)\n\s{6}\}", self.html, flags=re.S)
        self.assertIsNotNone(loop_match)
        self.assertNotIn("announceStatus(", loop_match.group(1))
        self.assertNotIn("orbitCamera(", loop_match.group(1))

        apply_lang_match = re.search(r"function\s+applyLang\(lang\)\s*\{(.*?)\n\s{6}\}", self.html, flags=re.S)
        self.assertIsNotNone(apply_lang_match)
        self.assertIn("selectModule(selectedId, false, false)", apply_lang_match.group(1))

    def test_control_border_token_applied_to_3d_interactive_controls(self) -> None:
        for selector in (":root", "html.dark"):
            block = _extract_css_block(self.html, selector)
            self.assertRegex(block, r"--control-border:\s*#[0-9a-fA-F]{6}\s*;")
        for selector in (".seg", "button", ".chk-pill", ".cam-toolbar button"):
            block = _extract_css_block(self.html, selector)
            self.assertIn("var(--control-border)", block, f"3D {selector} should use --control-border")

    def test_conduit_stroke_token_exposed_and_used_at_full_opacity_in_3d(self) -> None:
        light_block = _extract_css_block(self.html, ":root")
        dark_block = _extract_css_block(self.html, "html.dark")
        self.assertRegex(light_block, r"--conduit-stroke:\s*#5b6a7e\s*;")
        self.assertRegex(dark_block, r"--conduit-stroke:\s*#7f92ad\s*;")
        self.assertRegex(light_block, r"--border:\s*#cfdae4\s*;")
        self.assertRegex(dark_block, r"--border:\s*#31415b\s*;")

        theme_fn = re.search(r"function\s+getThemeColors\(\)\s*\{(.*?)\n\s{6}\}", self.html, flags=re.S)
        self.assertIsNotNone(theme_fn)
        self.assertIn('conduitStroke: get("--conduit-stroke"', theme_fn.group(1))

        draw_fn = re.search(r"function\s+drawFrame\([^)]*\)\s*\{(.*?)const faces\s*=", self.html, flags=re.S)
        self.assertIsNotNone(draw_fn)
        self.assertIn("ctx.strokeStyle = theme.conduitStroke;", draw_fn.group(1))
        self.assertNotIn("hexToRgba(theme.muted, 0.55)", draw_fn.group(1))
        self.assertIn("hexToRgba(theme.border, 0.55)", draw_fn.group(1))
    def test_segmented_toolbar_wraps_and_reduces_mobile_padding(self) -> None:
        seg_css = _extract_css_block(self.html, ".seg")
        self.assertRegex(seg_css, r"flex-wrap\s*:\s*wrap")
        self.assertRegex(seg_css, r"max-width\s*:\s*100%")
        self.assertIn("@media (max-width: 480px)", self.html)


class Architecture2DAccessibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = ARCH_2D_HTML.read_text(encoding="utf-8")

    def test_zoom_and_stage_filters_announce_bilingual_status(self) -> None:
        for lang in ("zh", "en"):
            section = _extract_ui_text_section(self.html, lang)
            for key in ("status_zoom", "status_filter"):
                self.assertRegex(section, rf'{key}\s*:\s*"[^"]+"')

        zoom_match = re.search(r"function\s+setZoom\(val\)\s*\{(.*?)\n\s*\}", self.html, flags=re.S)
        self.assertIsNotNone(zoom_match)
        self.assertIn("liveStatus.textContent", zoom_match.group(1))
        self.assertIn("status_zoom", zoom_match.group(1))

        filter_match = re.search(
            r'querySelectorAll\("\.stage-filter"\)\.forEach\(\(btn\)\s*=>\s*\{(.*?)\n\s{6}\}\);',
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(filter_match)
        self.assertIn("liveStatus.textContent", filter_match.group(1))
        self.assertIn("status_filter", filter_match.group(1))

        apply_lang_match = re.search(r"function\s+applyLang\(lang\)\s*\{(.*?)\n\s{6}\}", self.html, flags=re.S)
        self.assertIsNotNone(apply_lang_match)
        self.assertIn("selectNode(selectedId, false, false)", apply_lang_match.group(1))

    def test_control_border_token_applied_to_2d_controls_and_rdkit_node(self) -> None:
        for selector in (":root", "html.dark"):
            block = _extract_css_block(self.html, selector)
            self.assertRegex(block, r"--control-border:\s*#[0-9a-fA-F]{6}\s*;")
        for selector in (".seg", "button"):
            block = _extract_css_block(self.html, selector)
            self.assertIn("var(--control-border)", block, f"2D {selector} should use --control-border")
        self.assertRegex(
            self.html,
            r'data-id="rdkit"[^>]*>\s*<rect\b[^>]*stroke="var\(--control-border\)"',
        )

    def test_segmented_toolbar_wraps_and_reduces_mobile_padding(self) -> None:
        seg_css = _extract_css_block(self.html, ".seg")
        self.assertRegex(seg_css, r"flex-wrap\s*:\s*wrap")
        self.assertRegex(seg_css, r"max-width\s*:\s*100%")
        self.assertIn("@media (max-width: 480px)", self.html)

    def test_flow_toggle_action_button_omits_aria_pressed_and_announces_status(self) -> None:
        flow_btn_match = re.search(r'<button\b[^>]*id="toggle-flow"[^>]*>', self.html)
        self.assertIsNotNone(flow_btn_match)
        self.assertNotIn("aria-pressed", flow_btn_match.group(0))

        for lang in ("zh", "en"):
            section = _extract_ui_text_section(self.html, lang)
            for key in ("status_flow_paused", "status_flow_resumed"):
                self.assertRegex(section, rf'{key}\s*:\s*"[^"]+"')

        apply_lang_match = re.search(r"function\s+applyLang\(lang\)\s*\{(.*?)\n\s{6}\}", self.html, flags=re.S)
        self.assertIsNotNone(apply_lang_match)
        self.assertNotIn("aria-pressed", apply_lang_match.group(1))

        set_flow_match = re.search(
            r"function\s+setFlowPaused\(paused,\s*announce\s*=\s*false\)\s*\{(.*?)\n\s{6}\}",
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(set_flow_match)
        self.assertNotIn("aria-pressed", set_flow_match.group(1))
        self.assertIn("status_flow_paused", set_flow_match.group(1))
        self.assertIn("status_flow_resumed", set_flow_match.group(1))
        self.assertIn("liveStatus.textContent", set_flow_match.group(1))

        click_match = re.search(
            r'getElementById\("toggle-flow"\)\.addEventListener\("click",\s*\(\)\s*=>\s*\{(.*?)\n\s{6}\}\);',
            self.html,
            flags=re.S,
        )
        self.assertIsNotNone(click_match)
        self.assertIn("setFlowPaused(!flowPaused, true)", click_match.group(1))


def _find_chromium_executable() -> str | None:
    for candidate in ("chromium", "chromium-browser", "google-chrome"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


@unittest.skipUnless(sync_playwright, "install Playwright to run browser accessibility regressions")
class ArchitecturePagesBrowserTests(unittest.TestCase):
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

    def _open_page(self, html_path: Path, query: str = ""):
        context = self.browser.new_context(viewport={"width": 1280, "height": 860})
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(5000)
        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        page.goto(f"{html_path.resolve().as_uri()}{query}")
        return page

    def test_3d_canvas_role_focus_quick_jump_tooltip_and_live_status(self) -> None:
        page = self._open_page(ARCH_3D_HTML)

        # Initial hydration should not emit startup noise
        expect(page.locator("#live-status")).to_have_text("")

        # Canvas role, roledescription, and clean Tab / Shift+Tab focus movement
        canvas = page.locator("#scene3d")
        expect(canvas).to_have_attribute("role", "application")
        expect(canvas).to_have_attribute("tabindex", "0")
        expect(canvas).to_have_attribute("aria-roledescription", "3D 交互画布")

        canvas.focus()
        page.keyboard.press("Tab")
        self.assertEqual(page.evaluate("document.activeElement.id"), "cam-rot-left")
        page.keyboard.press("Shift+Tab")
        self.assertEqual(page.evaluate("document.activeElement.id"), "scene3d")

        # Quick Jump semantic landmark, heading, and list items
        nav = page.locator('nav[aria-labelledby="quick-jump-heading"]')
        expect(nav).to_have_count(1)
        expect(nav.locator("h2#quick-jump-heading")).to_have_text("快速定位 3D 模块")
        expect(nav.locator("ul#module-jump-list > li > button.jump-btn")).to_have_count(11)

        # Camera announcements in zh
        page.locator("#cam-rot-right").click()
        expect(page.locator("#live-status")).to_contain_text("视角已旋转")
        page.locator("#cam-zoom-in").click()
        expect(page.locator("#live-status")).to_contain_text("3D 视图缩放")
        page.locator('.cam-preset[data-cam="top"]').click()
        expect(page.locator("#live-status")).to_contain_text("已切换相机预设：俯视拓扑")
        page.locator("#cam-reset").click()
        expect(page.locator("#live-status")).to_have_text("3D 视角已重置为等轴测全景")

        # Switch to English and verify roledescription and announcements
        page.locator("#toggle-lang").click()
        expect(canvas).to_have_attribute("aria-roledescription", "3D interactive canvas")
        page.locator("#cam-zoom-out").click()
        expect(page.locator("#live-status")).to_contain_text("3D view zoom:")
        page.locator('.cam-preset[data-cam="front"]').click()
        expect(page.locator("#live-status")).to_have_text("Camera preset: Front Flow")
        page.locator("#cam-reset").click()
        expect(page.locator("#live-status")).to_have_text("3D view reset to isometric preset")

        # Hover tooltip: hoverable, persistent on #hover-pill, and Escape-dismissible
        pill = page.locator("#hover-pill")
        expect(pill).to_have_attribute("role", "tooltip")
        self.assertEqual(pill.evaluate("el => getComputedStyle(el).pointerEvents"), "auto")

        # Pause loop at a deterministic view and find a rendered module center to hover
        page.evaluate("window.__setOrbitCapture({ yaw: -0.46, pitch: 0.32, dist: 1090, targetX: 15, targetY: -8, stepParticles: 1 })")
        box = canvas.bounding_box()
        self.assertIsNotNone(box)
        # Ensemble transformer sits near center-right of the canvas
        hit_pos = None
        for frac_x in (0.62, 0.58, 0.66, 0.55, 0.50, 0.40):
            for frac_y in (0.50, 0.45, 0.55):
                x = box["x"] + box["width"] * frac_x
                y = box["y"] + box["height"] * frac_y
                page.mouse.move(x, y)
                if pill.is_visible():
                    hit_pos = (x, y)
                    break
            if hit_pos:
                break
        self.assertIsNotNone(hit_pos, "Expected hovering a 3D module to reveal #hover-pill")
        expect(canvas).to_have_attribute("aria-describedby", "hover-pill")

        # Move across the real hit-test surface, as a person would.
        tooltip_text = pill.inner_text()
        pill_box = pill.bounding_box()
        self.assertIsNotNone(pill_box)
        page.mouse.move(
            pill_box["x"] + pill_box["width"] / 2,
            pill_box["y"] + pill_box["height"] / 2,
            steps=30,
        )
        expect(pill).to_be_visible()
        expect(pill).to_have_text(tooltip_text)
        self.assertTrue(pill.evaluate("el => el.matches(':hover')"))

        # Pressing Escape dismisses tooltip and suppresses re-show on same module
        page.keyboard.press("Escape")
        expect(pill).to_be_hidden()
        self.assertIsNone(canvas.get_attribute("aria-describedby"))
        page.mouse.move(hit_pos[0] + 1, hit_pos[1] + 1)
        expect(pill).to_be_hidden()
        page.mouse.move(box["x"] + 2, box["y"] + 2)
        page.mouse.move(*hit_pos)
        expect(pill).to_have_text(tooltip_text)
        expect(pill).to_be_visible()

    def test_2d_zoom_and_stage_filter_bilingual_live_status(self) -> None:
        page = self._open_page(ARCH_2D_HTML)

        # Initial hydration should not emit startup noise
        expect(page.locator("#live-status")).to_have_text("")

        # Zoom announcements in zh
        page.locator("#zoom-in").click()
        expect(page.locator("#live-status")).to_have_text("视图缩放：110%")
        page.locator("#zoom-out").click()
        expect(page.locator("#live-status")).to_have_text("视图缩放：100%")
        page.locator("#zoom-reset").click()
        expect(page.locator("#live-status")).to_have_text("视图缩放：100%")

        # Stage filter announcements in zh
        page.locator('.stage-filter[data-filter="prep"]').click()
        expect(page.locator("#live-status")).to_have_text("已筛选阶段：预处理与构象")

        # Switch to English and verify zoom + stage filter announcements
        page.locator("#toggle-lang").click()
        page.locator("#zoom-in").click()
        expect(page.locator("#live-status")).to_have_text("Diagram zoom: 110%")
        page.locator('.stage-filter[data-filter="backbone"]').click()
        expect(page.locator("#live-status")).to_have_text("Stage filter: 223M Backbone")

    def test_2d_flow_button_omits_aria_pressed_and_announces_toggles(self) -> None:
        page = self._open_page(ARCH_2D_HTML)
        flow_btn = page.locator("#toggle-flow")
        live = page.locator("#live-status")

        # Initial load (no reduced motion): action label in zh, no aria-pressed, silent status
        expect(flow_btn).to_have_text("暂停流动")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))
        expect(live).to_have_text("")

        # Click to pause -> action label swaps to Resume, announces paused in zh, still no aria-pressed
        flow_btn.click()
        expect(flow_btn).to_have_text("恢复流动")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))
        expect(live).to_have_text("已暂停张量流动动画")

        # Language switch while paused updates label without emitting a spurious announcement
        page.evaluate('() => { document.getElementById("live-status").textContent = ""; }')
        page.locator("#toggle-lang").click()
        expect(flow_btn).to_have_text("Resume Flow")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))
        expect(live).to_have_text("")

        # Click to resume in English -> action label swaps to Pause Flow, announces resumed in en
        flow_btn.click()
        expect(flow_btn).to_have_text("Pause Flow")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))
        expect(live).to_have_text("Tensor flow animation resumed")

        # Click to pause in English -> action label swaps to Resume Flow, announces paused in en
        flow_btn.click()
        expect(flow_btn).to_have_text("Resume Flow")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))
        expect(live).to_have_text("Tensor flow animation paused")

        # Language switch while running updates label silently
        flow_btn.click()
        expect(flow_btn).to_have_text("Pause Flow")
        page.evaluate('() => { document.getElementById("live-status").textContent = ""; }')
        page.locator("#toggle-lang").click()
        expect(flow_btn).to_have_text("暂停流动")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))
        expect(live).to_have_text("")

        # Click to resume in zh after pausing
        flow_btn.click()
        expect(live).to_have_text("已暂停张量流动动画")
        flow_btn.click()
        expect(live).to_have_text("已恢复张量流动动画")
        self.assertIsNone(flow_btn.get_attribute("aria-pressed"))

        # Initial load under prefers-reduced-motion: reduce starts paused silently without aria-pressed
        for query, expected_label in (("", "恢复流动"), ("?lang=en", "Resume Flow")):
            rm_ctx = self.browser.new_context(
                viewport={"width": 1280, "height": 860},
                reduced_motion="reduce",
            )
            self.addCleanup(rm_ctx.close)
            rm_page = rm_ctx.new_page()
            rm_page.set_default_timeout(5000)
            rm_errors: list[str] = []
            rm_page.on("pageerror", lambda err, bucket=rm_errors: bucket.append(str(err)))
            rm_page.goto(f"{ARCH_2D_HTML.resolve().as_uri()}{query}")

            rm_flow = rm_page.locator("#toggle-flow")
            expect(rm_flow).to_have_text(expected_label)
            self.assertIsNone(rm_flow.get_attribute("aria-pressed"))
            expect(rm_page.locator("#arch-svg")).to_have_class(re.compile(r"\bflow-paused\b"))
            expect(rm_page.locator("#live-status")).to_have_text("")
            self.assertEqual(rm_errors, [])

    @staticmethod
    def _parse_rgb(color: str) -> tuple[float, float, float]:
        color = color.strip().lower()
        if color.startswith("#"):
            h = color[1:]
            return (float(int(h[0:2], 16)), float(int(h[2:4], 16)), float(int(h[4:6], 16)))
        m = re.match(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)", color)
        if not m:
            raise ValueError(f"Unsupported color: {color!r}")
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))

    @classmethod
    def _contrast(cls, c1: str, c2: str) -> float:
        def _lum(rgb: tuple[float, float, float]) -> float:
            def _ch(v: float) -> float:
                s = v / 255.0
                return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4
            return 0.2126 * _ch(rgb[0]) + 0.7152 * _ch(rgb[1]) + 0.0722 * _ch(rgb[2])
        l1, l2 = _lum(cls._parse_rgb(c1)), _lum(cls._parse_rgb(c2))
        hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
        return (hi + 0.05) / (lo + 0.05)

    def test_architecture_pages_control_borders_and_rdkit_stroke_meet_3_to_1_in_both_themes(self) -> None:
        cases = [
            ("2d", ARCH_2D_HTML, [
                ("button", "#toggle-theme", "borderTopColor"),
                (".seg", ".seg", "borderTopColor"),
                ("rdkit SVG node", '[data-id="rdkit"] .node-rect', "stroke"),
            ]),
            ("3d", ARCH_3D_HTML, [
                ("button", "#toggle-theme", "borderTopColor"),
                (".seg", ".seg", "borderTopColor"),
                (".chk-pill", ".chk-pill", "borderTopColor"),
                (".cam-toolbar button", ".cam-toolbar button", "borderTopColor"),
            ]),
        ]
        for label, html_path, checks in cases:
            page = self._open_page(html_path)
            for theme in ("light", "dark"):
                if theme == "dark":
                    page.locator("#toggle-theme").click()
                surfaces = page.evaluate("""() => {
                    const cs = getComputedStyle(document.documentElement);
                    return {
                        card: cs.getPropertyValue('--card').trim(),
                        background: cs.getPropertyValue('--background').trim(),
                        focusRing: cs.getPropertyValue('--focus-ring').trim(),
                    };
                }""")
                for name, selector, prop in checks:
                    color = page.evaluate(
                        "([sel, p]) => getComputedStyle(document.querySelector(sel))[p]",
                        [selector, prop],
                    )
                    self.assertNotEqual(self._parse_rgb(color), self._parse_rgb(surfaces["focusRing"]))
                    for surface_name in ("card", "background"):
                        ratio = self._contrast(color, surfaces[surface_name])
                        self.assertGreaterEqual(
                            ratio, 3.0,
                            f"{label} {theme} {name} ({color}) vs --{surface_name} ({surfaces[surface_name]}): {ratio:.2f}",
                        )

    def test_3d_conduit_stroke_meets_contrast_and_updates_on_theme_change(self) -> None:
        page = self._open_page(ARCH_3D_HTML)

        for theme, expected_conduit, min_ratio, expected_border in (
            ("light", "#5b6a7e", 5.16, "#cfdae4"),
            ("dark", "#7f92ad", 5.07, "#31415b"),
        ):
            if theme == "dark":
                page.locator("#toggle-theme").click()
            info = page.evaluate("""() => {
                const cs = getComputedStyle(document.documentElement);
                return {
                    conduitStroke: cs.getPropertyValue('--conduit-stroke').trim(),
                    card: cs.getPropertyValue('--card').trim(),
                    border: cs.getPropertyValue('--border').trim(),
                    cardBorder: getComputedStyle(document.querySelector('.card')).borderTopColor,
                    pillBorder: getComputedStyle(document.querySelector('.pill')).borderTopColor,
                };
            }""")
            self.assertEqual(info["conduitStroke"].lower(), expected_conduit)
            self.assertEqual(info["border"].lower(), expected_border)
            self.assertEqual(self._parse_rgb(info["cardBorder"]), self._parse_rgb(expected_border))
            self.assertEqual(self._parse_rgb(info["pillBorder"]), self._parse_rgb(expected_border))
            ratio = self._contrast(info["conduitStroke"], info["card"])
            self.assertGreaterEqual(
                round(ratio, 2),
                min_ratio,
                f"3D {theme} --conduit-stroke ({info['conduitStroke']}) vs --card ({info['card']}): {ratio:.2f}",
            )
    def test_architecture_pages_reflow_at_320px_in_zh_and_en(self) -> None:
        for html_path in (ARCH_2D_HTML, ARCH_3D_HTML):
            for lang, query in (("zh", ""), ("en", "?lang=en")):
                context = self.browser.new_context(viewport={"width": 320, "height": 800})
                self.addCleanup(context.close)
                page = context.new_page()
                page.set_default_timeout(5000)
                errors: list[str] = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.goto(f"{html_path.resolve().as_uri()}{query}")
                metrics = page.evaluate("""() => {
                    const docScrollWidth = document.documentElement.scrollWidth;
                    const header = document.querySelector('header.card');
                    const hr = header.getBoundingClientRect();
                    const overflowBtns = [];
                    document.querySelectorAll('.seg button').forEach((btn) => {
                        const br = btn.getBoundingClientRect();
                        if (br.left < hr.left - 1 || br.right > hr.right + 1) {
                            overflowBtns.push(btn.textContent.trim());
                        }
                    });
                    return { docScrollWidth, overflowBtns };
                }""")
                self.assertEqual(errors, [], f"{html_path.name} ({lang}): page errors")
                self.assertEqual(
                    metrics["docScrollWidth"],
                    320,
                    f"{html_path.name} ({lang}): expected scrollWidth 320, got {metrics['docScrollWidth']}",
                )
                self.assertEqual(
                    metrics["overflowBtns"],
                    [],
                    f"{html_path.name} ({lang}): .seg buttons overflowed header card: {metrics['overflowBtns']}",
                )


if __name__ == "__main__":
    unittest.main()
