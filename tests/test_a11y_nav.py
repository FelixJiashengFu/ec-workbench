"""Regression guards for WCAG 2.2 skip link and vertical tablist accessibility."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
THEORY_JS = STATIC / "theory.js"
STYLES_CSS = STATIC / "styles.css"
GLASS_CSS = STATIC / "glass.css"


class SkipLinkAndTablistMarkupTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_skip_link_is_first_focusable_element_in_body(self):
        body_start = self.index.index("<body>")
        after_body = self.index[body_start:]
        skip_match = re.search(
            r'<a\s+class="skip-link"\s+href="#main-content"\s+data-i18n="nav\.skip_to_main"[^>]*>',
            after_body,
        )
        self.assertIsNotNone(skip_match, "skip link targeting #main-content is missing")
        # Ensure skip link appears before topbar / first button or link
        first_button = after_body.index("<button")
        self.assertLess(skip_match.start(), first_button)

    def test_main_content_landmark_is_programmatically_focusable(self):
        self.assertRegex(
            self.index,
            r'<main\s+id="main-content"\s+class="main-content"\s+tabindex="-1">',
        )

    def test_sidebar_tablist_declares_vertical_orientation_and_roving_tabindex(self):
        self.assertRegex(
            self.index,
            r'<nav\s+class="nav-list"\s+role="tablist"\s+aria-orientation="vertical"\s+aria-label="[^"]+"\s+data-i18n-aria-label="nav\.aria">',
        )
        tabs = re.findall(r'<button\b[^>]*class="nav-item[^"]*"[^>]*>', self.index)
        self.assertEqual(len(tabs), 10, "expected 10 sidebar tab buttons")
        self.assertEqual(len([t for t in tabs if 'aria-controls="panel-wavelens"' in t]), 1)
        tabindex_zero = [t for t in tabs if 'tabindex="0"' in t]
        tabindex_neg = [t for t in tabs if 'tabindex="-1"' in t]
        self.assertEqual(len(tabindex_zero), 1, "only the initially active tab should have tabindex=0")
        self.assertIn('id="tab-btn-encode"', tabindex_zero[0])
        self.assertEqual(len(tabindex_neg), 9, "the 9 inactive tabs should have tabindex=-1")

    def test_all_ten_tabpanels_have_negative_tabindex(self):
        panels = re.findall(r'<section\b[^>]*role="tabpanel"[^>]*>', self.index)
        self.assertEqual(len(panels), 10, "expected 10 tabpanel sections")
        self.assertEqual(len([p for p in panels if 'aria-labelledby="tab-btn-wavelens"' in p]), 1)
        for panel in panels:
            self.assertIn('tabindex="-1"', panel, f"tabpanel missing tabindex=-1: {panel}")


class SharedNavControllerWiringTests(unittest.TestCase):
    def test_app_js_exposes_zao_nav_and_handles_vertical_keys(self):
        text = APP_JS.read_text(encoding="utf-8")
        self.assertIn("window.ZaoNav = { activateTab }", text)
        for key in ("ArrowDown", "ArrowUp", "Home", "End"):
            self.assertIn(f'"{key}"', text, f"missing keyboard handler for {key}")
        self.assertIn('focusTarget: "panel"', text)
        self.assertIn('focusTarget: "tab"', text)

    def test_theory_js_uses_zao_nav_for_jumps_and_hash_deep_links(self):
        text = THEORY_JS.read_text(encoding="utf-8")
        self.assertIn('window.ZaoNav.activateTab(targetId, { focusTarget: "panel" })', text)
        self.assertIn('const focusTarget = m[1] === "theory" ? "panel" : "none";', text)
        self.assertIn('window.ZaoNav.activateTab("tab-btn-theory", { focusTarget })', text)

    def test_skip_link_styles_present_in_base_and_glass_css(self):
        for css_path in (STYLES_CSS, GLASS_CSS):
            text = css_path.read_text(encoding="utf-8")
            self.assertIn(".skip-link", text, f"{css_path.name} missing .skip-link rule")
            self.assertIn(".skip-link:focus", text, f"{css_path.name} missing .skip-link:focus rule")


if __name__ == "__main__":
    unittest.main()
