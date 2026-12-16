"""Verify the pinned browser tools and exercise them without remote services."""

import hashlib
import shutil
import unittest
from pathlib import Path

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
VENDOR = STATIC / "vendor"
FILES = {
    "3dmol-3.0.0.js": "94e3349c01a2529908714bfc5dd3176a328d941f952df320845adcaaeaa04a82",
    "openchemlib-9.26.0.js": "2d7fb693bc4ee83dbc8d3a2fd3cd7edcc0195ac2af3b5daac948b4f99cede4b3",
}


class ViewerAssetTests(unittest.TestCase):
    def test_bundles_match_the_published_files_and_ship_with_notices(self):
        for name, digest in FILES.items():
            self.assertEqual(hashlib.sha256((VENDOR / name).read_bytes()).hexdigest(), digest, name)
        notices = (VENDOR / "LICENSES.txt").read_text(encoding="utf-8")
        for author in ("University of Pittsburgh", "cheminfo", "Actelion Pharmaceuticals"):
            self.assertIn(author, notices)


def _conformer(distance, energy):
    # A synthetic pair with known separation to test measurement across frame switches.
    block = (
        "\n     Fixture        3D\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        f"{distance:10.4f}    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\nM  END\n"
    )
    return {"molblock": block, "energy": energy, "relative_energy": energy, "converged": energy == 0}


@unittest.skipUnless(sync_playwright, "optional Playwright browser checks")
class ViewerBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = sync_playwright().start()
        cls.addClassCleanup(playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = playwright.chromium.launch(
                executable_path=chromium, headless=True, args=["--enable-unsafe-swiftshader"]
            )
        except Error as exc:
            raise unittest.SkipTest(f"Playwright-compatible Chromium required: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(viewport={"width": 390, "height": 860})
        self.addCleanup(self.page.close)
        self.errors = []
        self.page.on("pageerror", lambda exc: self.errors.append(str(exc)))
        self.page.route("**/*", self.serve)
        self.page.goto("http://studio.test/")

    def serve(self, route):
        source = route.request.url
        if source == "http://studio.test/":
            return route.fulfill(content_type="text/html", body="""<!doctype html><html lang="en"><meta charset="utf-8">
                <link rel="stylesheet" href="/static/studio-viewer.css">
                <script src="/static/focus.js"></script>
                <script src="/static/studio-viewer.js"></script><body></body></html>""")
        if source.startswith("http://studio.test/static/"):
            return route.fulfill(path=STATIC / source.split("/static/")[1])
        if source == "http://studio.test/api/studio/conformers":
            return route.fulfill(json={
                "method": "MMFF94s", "conformers": [_conformer(1.42, 0), _conformer(1.47, 1.1)]
            })
        self.errors.append(source)
        return route.abort()

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def test_drawing_changes_smiles_and_pending_typed_edits_block_apply(self):
        self.page.evaluate("StudioViewer.draw({onApply: result => window.result = result})")
        apply = self.page.get_by_role("button", name="Use structure")
        expect(apply).to_be_disabled()
        self.page.locator(".sv-sketch canvas").last.click(position={"x": 100, "y": 150})
        text = self.page.get_by_role("textbox", name="SMILES")
        expect(text).to_have_value("CC")
        text.fill("N[C@@H](C)C(=O)O")
        expect(apply).to_be_disabled()
        text.press("Enter")
        apply.click()
        self.assertEqual(self.page.evaluate("window.result"), "N[C@@H](C)C(=O)O")
        expect(self.page.locator("#sv-draw")).to_have_count(0)

    def test_switch_conformer_remeasures_the_same_pair_and_exports_both(self):
        self.page.evaluate("StudioViewer.open3D({smiles:'CO',name:'Fixture'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.get_by_label("Atom A").select_option("0")
        self.page.get_by_label("Atom B").select_option("1")
        value = self.page.locator(".sv-distance output")
        expect(value).to_have_text("1.420 Å")
        self.page.get_by_label("Style").select_option("space")
        self.page.get_by_label("Conformer", exact=True).select_option("1")
        expect(value).to_have_text("1.470 Å")
        expect(self.page.locator(".sv-energy")).to_contain_text("Unconverged")
        with self.page.expect_download() as download:
            self.page.get_by_role("button", name="Export all as SDF").click()
        text = download.value.path().read_text(encoding="utf-8")
        self.assertEqual(text.count("$$$$\n"), 2)
        self.assertIn("Fixture 2\n", text)
        self.assertIn("<RelativeEnergy_kcal_mol>\n1.1\n", text)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_load_button_keyboard_activation_keeps_focus_inside_draw_dialog(self):
        self.page.evaluate("StudioViewer.draw({onApply: result => window.result = result})")
        dialog = self.page.locator("#sv-draw")
        text = self.page.get_by_role("textbox", name="SMILES")
        load_btn = self.page.get_by_role("button", name="Load")
        apply_btn = self.page.get_by_role("button", name="Use structure")
        expect(text).to_be_enabled()

        # Valid SMILES: activating Load via Enter moves focus to enabled "Use structure"
        text.fill("CCO")
        expect(load_btn).to_be_enabled()
        load_btn.focus()
        load_btn.press("Enter")
        expect(load_btn).to_be_disabled()
        expect(apply_btn).to_be_enabled()
        expect(apply_btn).to_be_focused()
        self.assertTrue(dialog.evaluate("el => el.contains(document.activeElement)"))

        # Empty SMILES: apply stays disabled, so activating Load via Enter moves focus back to SMILES input
        text.fill("")
        expect(load_btn).to_be_enabled()
        load_btn.focus()
        load_btn.press("Enter")
        expect(load_btn).to_be_disabled()
        expect(apply_btn).to_be_disabled()
        expect(text).to_be_focused()
        self.assertTrue(dialog.evaluate("el => el.contains(document.activeElement)"))

    def test_open3d_loads_3dmol_in_parallel_with_conformers(self):
        bundle_requested = False
        held_conformers = []
        payload = {"method": "MMFF94s", "conformers": [_conformer(1.42, 0), _conformer(1.47, 1.1)]}

        def handle_conformers(route):
            if bundle_requested:
                route.fulfill(json=payload)
            else:
                held_conformers.append(route)

        def handle_bundle(route):
            nonlocal bundle_requested
            bundle_requested = True
            route.fulfill(path=VENDOR / "3dmol-3.0.0.js")
            while held_conformers:
                held_conformers.pop().fulfill(json=payload)

        self.page.route("**/api/studio/conformers", handle_conformers)
        self.page.route("**/static/vendor/3dmol-3.0.0.js", handle_bundle)
        self.page.evaluate("StudioViewer.open3D({smiles:'CO',name:'Parallel'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.assertTrue(bundle_requested)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_open3d_close_during_concurrent_loading_aborts_cleanly(self):
        held_conformers = []
        held_bundle = []

        self.page.evaluate("""() => {
            const origFetch = window.fetch;
            window._conformerSignalAborted = false;
            window.fetch = (url, opts) => {
                if (url === "/api/studio/conformers" && opts?.signal) {
                    opts.signal.addEventListener("abort", () => { window._conformerSignalAborted = true; });
                }
                return origFetch(url, opts);
            };
        }""")
        self.page.route("**/api/studio/conformers", lambda route: held_conformers.append(route))
        self.page.route("**/static/vendor/3dmol-3.0.0.js", lambda route: held_bundle.append(route))
        self.page.evaluate("void StudioViewer.open3D({smiles:'CO',name:'Aborted'})")
        for _ in range(200):
            if held_conformers and held_bundle:
                break
            self.page.wait_for_timeout(10)
        self.assertEqual(len(held_conformers), 1)
        self.assertEqual(len(held_bundle), 1)

        self.page.get_by_role("button", name="Close").click()
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertTrue(self.page.evaluate("window._conformerSignalAborted"))
        # Release any held routes (late rejection of the module import must not emit a pageerror).
        for route in held_conformers + held_bundle:
            try:
                route.abort()
            except Error:
                pass
        self.page.wait_for_timeout(100)
        expect(self.page.locator(".sv-stage")).to_have_count(0)

    def test_open3d_conformer_api_failure_exits_without_waiting_for_3dmol_or_pageerror(self):
        held_bundle = []

        self.page.route(
            "**/api/studio/conformers",
            lambda route: route.fulfill(status=400, json={"detail": "Invalid SMILES"}),
        )
        self.page.route("**/static/vendor/3dmol-3.0.0.js", lambda route: held_bundle.append(route))
        self.page.evaluate("StudioViewer.open3D({smiles:'bad',name:'Broken'})")
        # Error appears immediately while 3dmol-3.0.0.js is still in flight.
        expect(self.page.locator(".sv-status")).to_have_text("Invalid SMILES")
        self.assertEqual(len(held_bundle), 1)
        # A subsequent bundle failure must not cause an unhandled rejection / pageerror.
        held_bundle.pop().abort()
        self.page.wait_for_timeout(100)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_open3d_module_import_failure_preserves_sdf_export_fallback(self):
        self.page.route("**/static/vendor/3dmol-3.0.0.js", lambda route: route.abort())
        self.page.evaluate("StudioViewer.open3D({smiles:'CO',name:'Fallback'})")
        expect(self.page.locator(".sv-status")).to_contain_text("WebGL preview unavailable")
        expect(self.page.locator(".sv-stage")).to_have_count(0)
        expect(self.page.locator(".sv-controls")).to_have_count(0)
        with self.page.expect_download() as download:
            self.page.get_by_role("button", name="Export all as SDF").click()
        text = download.value.path().read_text(encoding="utf-8")
        self.assertEqual(text.count("$$$$\n"), 2)
        self.assertIn("Fallback 1\n", text)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_3d_stage_has_application_role_bilingual_roledescription_and_hidden_canvas(self):
        for lang, expected_desc, expected_label in (
            ("en", "3D molecular viewer", "3D molecular model"),
            ("zh-CN", "三维分子模型查看器", "三维分子模型"),
        ):
            self.page.evaluate("lang => { document.documentElement.lang = lang; }", lang)
            self.page.evaluate("StudioViewer.open3D({smiles:'CO',name:'Fixture'})")
            stage = self.page.locator(".sv-stage")
            canvas = self.page.locator(".sv-stage canvas")
            expect(canvas).to_be_visible(timeout=15000)
            expect(stage).to_have_attribute("role", "application")
            expect(stage).to_have_attribute("aria-roledescription", expected_desc)
            expect(stage).to_have_attribute("aria-label", expected_label)
            expect(stage).to_have_attribute("aria-describedby", "sv-hint")
            expect(stage).to_have_attribute("tabindex", "0")
            expect(self.page.locator("#sv-hint")).to_be_visible()
            expect(canvas).to_have_attribute("aria-hidden", "true")
            expect(canvas).to_have_attribute("tabindex", "-1")
            self.assertNotEqual(canvas.get_attribute("id"), "undefined")
            stage.focus()
            self.page.keyboard.press("ArrowRight")
            self.page.keyboard.press("+")
            self.page.keyboard.press("-")
            self.page.keyboard.press("Escape")
            expect(self.page.locator("#sv-conformers")).to_have_count(0)
