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

    def _wrap_3dmol_with_spy(self):
        proxy_js = (
            'import * as real from "/static/vendor/3dmol-3.0.0.js?raw=1";\n'
            'export * from "/static/vendor/3dmol-3.0.0.js?raw=1";\n'
            "export function createViewer(el, cfg) {\n"
            "  const v = real.createViewer(el, cfg);\n"
            "  window.__viewerSpy = { viewer: v, labels: 0, shapes: 0, removeLabels: 0, removeShapes: 0 };\n"
            "  const _addLabel = v.addLabel.bind(v);\n"
            "  const _addCylinder = v.addCylinder.bind(v);\n"
            "  const _remLabels = v.removeAllLabels.bind(v);\n"
            "  const _remShapes = v.removeAllShapes.bind(v);\n"
            "  v.addLabel = (...args) => { window.__viewerSpy.labels++; return _addLabel(...args); };\n"
            "  v.addCylinder = (...args) => { window.__viewerSpy.shapes++; return _addCylinder(...args); };\n"
            "  v.removeAllLabels = (...args) => { window.__viewerSpy.labels = 0; window.__viewerSpy.removeLabels++; return _remLabels(...args); };\n"
            "  v.removeAllShapes = (...args) => { window.__viewerSpy.shapes = 0; window.__viewerSpy.removeShapes++; return _remShapes(...args); };\n"
            "  return v;\n"
            "}\n"
        )

        def handle_bundle(route):
            if route.request.url.endswith("?raw=1"):
                route.fulfill(path=VENDOR / "3dmol-3.0.0.js")
            else:
                route.fulfill(content_type="application/javascript", body=proxy_js)

        self.page.route("**/static/vendor/3dmol-3.0.0.js*", handle_bundle)

    def test_default_count_4_and_conformer_picker_shows_delta_e_and_convergence_bilingual(self):
        requests = []

        def handle_conformers(route):
            body = route.request.post_data_json
            requests.append(body)
            route.fulfill(json={
                "method": "MMFF94s",
                "conformers": [
                    _conformer(1.42, 0.0),
                    _conformer(1.45, 0.75),
                    _conformer(1.47, 1.25),
                    _conformer(1.50, 2.5),
                ],
            })

        self.page.route("**/api/studio/conformers", handle_conformers)
        for lang, smiles, expected_first, expected_unconverged in (
            ("en", "CCO", "Conformer 1 / 4 · ΔE 0.00 kcal/mol", "Conformer 3 / 4 · ΔE 1.25 kcal/mol · Unconverged"),
            ("zh-CN", "CCCO", "构象 1 / 4 · ΔE 0.00 kcal/mol", "构象 3 / 4 · ΔE 1.25 kcal/mol · 未收敛"),
        ):
            self.page.evaluate("lang => { document.documentElement.lang = lang; }", lang)
            self.page.evaluate("s => StudioViewer.open3D({smiles: s, name: 'Energy'})", smiles)
            expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
            picker_label = "Conformer" if lang == "en" else "构象"
            options = self.page.get_by_label(picker_label, exact=True).locator("option").all_text_contents()
            self.assertEqual(len(options), 4)
            self.assertEqual(options[0], expected_first)
            self.assertEqual(options[2], expected_unconverged)
            self.page.keyboard.press("Escape")
            expect(self.page.locator("#sv-conformers")).to_have_count(0)

        self.assertEqual([r["count"] for r in requests], [4, 4])

    def test_lru_cache_reuses_same_molecule_and_evicts_least_recently_used(self):
        requests = []

        def handle_conformers(route):
            body = route.request.post_data_json
            requests.append(body)
            route.fulfill(json={
                "method": "MMFF94s",
                "conformers": [_conformer(1.42, 0.0), _conformer(1.47, 1.1)],
            })

        self.page.route("**/api/studio/conformers", handle_conformers)

        # Canonical SMILES keying: different raw SMILES with same canonical reuses cache.
        self.page.evaluate("StudioViewer.open3D({smiles:'OCC', canonical:'CCO', name:'Ethanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

        self.page.evaluate("StudioViewer.open3D({smiles:'CCO', canonical:'CCO', name:'Ethanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 1)

        # Fallback to trimmed SMILES when canonical is absent.
        self.page.evaluate("StudioViewer.open3D({smiles:' CO ', name:'Methanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

        self.page.evaluate("StudioViewer.open3D({smiles:'CO', name:'Methanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 2)

        # Strictly in-memory: nothing written to localStorage or sessionStorage.
        storage_counts = self.page.evaluate("() => [localStorage.length, sessionStorage.length]")
        self.assertEqual(storage_counts, [0, 0])

        # Fill the remaining 14 slots to reach 16 entries (CCO, CO, M3..M16).
        for idx in range(3, 17):
            self.page.evaluate(f"StudioViewer.open3D({{smiles:'M{idx}', name:'M{idx}'}})")
            expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
            self.page.keyboard.press("Escape")
            expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 16)

        # Touch CCO so it becomes most-recently-used; CO is now the LRU entry.
        self.page.evaluate("StudioViewer.open3D({smiles:'CCO', canonical:'CCO', name:'Ethanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 16)

        # Insert 17th entry -> evicts CO, keeps CCO.
        self.page.evaluate("StudioViewer.open3D({smiles:'M17', name:'M17'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 17)

        # CCO is still cached (0 extra requests).
        self.page.evaluate("StudioViewer.open3D({smiles:'CCO', canonical:'CCO', name:'Ethanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 17)

        # CO was evicted -> triggers a fresh POST.
        self.page.evaluate("StudioViewer.open3D({smiles:'CO', name:'Methanol'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.assertEqual(len(requests), 18)

    def test_count_selector_fetches_caches_and_updates_export_and_wavelens(self):
        requests = []

        def handle_conformers(route):
            body = route.request.post_data_json
            requests.append(body)
            count = body["count"]
            route.fulfill(json={
                "method": "MMFF94s",
                "conformers": [_conformer(1.40 + 0.02 * i, round(0.5 * i, 2)) for i in range(count)],
            })

        self.page.route("**/api/studio/conformers", handle_conformers)
        self.page.evaluate("StudioViewer.open3D({smiles:'CCCC', canonical:'CCCC', name:'Butane', onQuantum: d => window._q = d})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)

        picker = self.page.get_by_label("Conformer", exact=True)
        count_select = self.page.get_by_label("Conformer count", exact=True)
        expect(count_select).to_have_value("4")
        expect(picker.locator("option")).to_have_count(4)

        # Switch to 8 conformers without closing modal.
        count_select.select_option("8")
        expect(picker.locator("option")).to_have_count(8)
        self.assertEqual([r["count"] for r in requests], [4, 8])

        # Select conformer #3 (index 2) and hand off to WaveLens.
        picker.select_option("2")
        self.page.get_by_role("button", name="Use this conformer in WaveLens").click()
        quantum = self.page.evaluate("window._q")
        self.assertEqual(len(quantum["conformers"]), 8)
        self.assertEqual(quantum["selected"], 2)

        # Export SDF includes all 8 conformers with metadata intact.
        with self.page.expect_download() as download:
            self.page.get_by_role("button", name="Export all as SDF").click()
        sdf = download.value.path().read_text(encoding="utf-8")
        self.assertEqual(sdf.count("$$$$\n"), 8)
        self.assertIn("Butane 8\n", sdf)

        # Switch back to 4 conformers -> served from cache (no new POST).
        count_select.select_option("4")
        expect(picker.locator("option")).to_have_count(4)
        self.assertEqual([r["count"] for r in requests], [4, 8])

        # Switch to 1 conformer -> fetches 1.
        count_select.select_option("1")
        expect(picker.locator("option")).to_have_count(1)
        self.assertEqual([r["count"] for r in requests], [4, 8, 1])

        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_camera_view_preserved_across_switches_and_reset_view_restores_initial(self):
        self._wrap_3dmol_with_spy()
        self.page.route(
            "**/api/studio/conformers",
            lambda route: route.fulfill(json={
                "method": "MMFF94s",
                "conformers": [_conformer(1.42, 0.0), _conformer(1.47, 0.8), _conformer(1.52, 1.6)],
            }),
        )
        self.page.evaluate("StudioViewer.open3D({smiles:'CO', name:'Camera'})")
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)

        initial_view = self.page.evaluate("window.__viewerSpy.viewer.getView()")
        stage = self.page.locator(".sv-stage")
        stage.focus()
        for _ in range(3):
            self.page.keyboard.press("ArrowRight")
        self.page.keyboard.press("+")
        moved_view = self.page.evaluate("window.__viewerSpy.viewer.getView()")
        self.assertNotEqual(moved_view, initial_view)

        # Switching via dropdown preserves the user camera view.
        picker = self.page.get_by_label("Conformer", exact=True)
        picker.select_option("1")
        after_dropdown = self.page.evaluate("window.__viewerSpy.viewer.getView()")
        for a, b in zip(moved_view, after_dropdown):
            self.assertAlmostEqual(a, b, places=4)

        # Switching via ] and [ keyboard shortcuts preserves camera view and steps conformers.
        stage.focus()
        self.page.keyboard.press("]")
        expect(picker).to_have_value("2")
        after_next = self.page.evaluate("window.__viewerSpy.viewer.getView()")
        for a, b in zip(moved_view, after_next):
            self.assertAlmostEqual(a, b, places=4)

        self.page.keyboard.press("[")
        expect(picker).to_have_value("1")
        after_prev = self.page.evaluate("window.__viewerSpy.viewer.getView()")
        for a, b in zip(moved_view, after_prev):
            self.assertAlmostEqual(a, b, places=4)

        # Hint documents [ / ] in English.
        expect(self.page.locator("#sv-hint")).to_contain_text("[ / ]")

        # Clicking Reset view restores the post-load initial view.
        self.page.get_by_role("button", name="Reset view").click()
        reset_view = self.page.evaluate("window.__viewerSpy.viewer.getView()")
        for a, b in zip(initial_view, reset_view):
            self.assertAlmostEqual(a, b, places=4)

        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_retry_and_lower_count_fallback_recover_from_429_408_and_network_errors_bilingual(self):
        # 1. HTTP 429 in English -> Retry recovers without closing modal.
        calls_429 = []

        def handle_429(route):
            calls_429.append(route.request.post_data_json)
            if len(calls_429) == 1:
                route.fulfill(status=429, json={"detail": "Molecular studio is busy. Please try again shortly."})
            else:
                route.fulfill(json={"method": "MMFF94s", "conformers": [_conformer(1.42, 0.0), _conformer(1.47, 1.1)]})

        self.page.route("**/api/studio/conformers", handle_429)
        self.page.evaluate("StudioViewer.open3D({smiles:'CC', name:'Busy'})")
        status = self.page.locator(".sv-status")
        expect(status).to_contain_text("Molecular studio is busy")
        expect(status.get_by_role("button", name="Retry")).to_be_visible()
        expect(status.get_by_role("button", name="Try 1 conformer")).to_be_visible()
        status.get_by_role("button", name="Retry").click()
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.assertEqual([c["count"] for c in calls_429], [4, 4])
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

        # 2. HTTP 408 in Chinese -> lower-count fallback ("尝试 1 个构象") recovers with count: 1.
        calls_408 = []

        def handle_408(route):
            calls_408.append(route.request.post_data_json)
            if route.request.post_data_json["count"] > 1:
                route.fulfill(status=408, json={"detail": "Calculation timed out."})
            else:
                route.fulfill(json={"method": "MMFF94s", "conformers": [_conformer(1.42, 0.0)]})

        self.page.unroute("**/api/studio/conformers")
        self.page.route("**/api/studio/conformers", handle_408)
        self.page.evaluate("document.documentElement.lang = 'zh-CN'")
        self.page.evaluate("StudioViewer.open3D({smiles:'CCC', name:'Timeout'})")
        expect(status).to_contain_text("Calculation timed out.")
        expect(status.get_by_role("button", name="重试")).to_be_visible()
        expect(status.get_by_role("button", name="尝试 1 个构象")).to_be_visible()
        status.get_by_role("button", name="尝试 1 个构象").click()
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        expect(self.page.get_by_label("构象数量", exact=True)).to_have_value("1")
        expect(self.page.locator("#sv-hint")).to_contain_text("[ / ]")
        self.assertEqual([c["count"] for c in calls_408], [4, 1])

        # 3. Network error on count=1 -> Retry shown, no lower-count fallback button.
        calls_net = []

        def handle_net(route):
            calls_net.append(route.request.post_data_json)
            if len(calls_net) == 1:
                route.abort("failed")
            else:
                route.fulfill(json={"method": "MMFF94s", "conformers": [_conformer(1.42, 0.0)]})

        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)
        self.page.unroute("**/api/studio/conformers")
        self.page.route("**/api/studio/conformers", handle_net)
        self.page.evaluate("document.documentElement.lang = 'en'")
        self.page.evaluate("StudioViewer.open3D({smiles:'CCCCO', name:'Offline'})")
        expect(status.get_by_role("button", name="Try 1 conformer")).to_be_visible()
        # Trigger a count=1 network failure directly by clicking Try 1 conformer while route aborts once more.
        calls_net.clear()
        status.get_by_role("button", name="Try 1 conformer").click()
        expect(status.get_by_role("button", name="Retry")).to_be_visible()
        expect(status.get_by_role("button", name="Try 1 conformer")).to_have_count(0)
        status.get_by_role("button", name="Retry").click()
        expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)
        self.assertEqual([c["count"] for c in calls_net], [1, 1])
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_distance_clear_button_resets_selects_output_and_viewer_overlays(self):
        self._wrap_3dmol_with_spy()
        for lang, clear_label, atom_a_label, atom_b_label in (
            ("en", "Clear", "Atom A", "Atom B"),
            ("zh-CN", "清除", "原子 A", "原子 B"),
        ):
            self.page.evaluate("lang => { document.documentElement.lang = lang; }", lang)
            self.page.evaluate("StudioViewer.open3D({smiles:'CO', name:'Measure'})")
            expect(self.page.locator(".sv-stage canvas")).to_be_visible(timeout=15000)

            atom_a = self.page.get_by_label(atom_a_label)
            atom_b = self.page.get_by_label(atom_b_label)
            output = self.page.locator(".sv-distance output")
            atom_a.select_option("0")
            atom_b.select_option("1")
            expect(output).to_have_text("1.420 Å")
            self.assertEqual(self.page.evaluate("[window.__viewerSpy.labels, window.__viewerSpy.shapes]"), [2, 1])

            self.page.locator(".sv-distance").get_by_role("button", name=clear_label).click()
            expect(atom_a).to_have_value("")
            expect(atom_b).to_have_value("")
            expect(output).to_have_text("")
            self.assertEqual(self.page.evaluate("[window.__viewerSpy.labels, window.__viewerSpy.shapes]"), [0, 0])

            self.page.keyboard.press("Escape")
            expect(self.page.locator("#sv-conformers")).to_have_count(0)

    def test_debounced_smiles_auto_loads_without_locking_canvas_and_preserves_valid_smiles_on_invalid_valence(self):
        self.page.evaluate("StudioViewer.draw({smiles:'CCO', onApply: result => window.result = result})")
        dialog = self.page.locator("#sv-draw")
        text = self.page.get_by_role("textbox", name="SMILES")
        apply_btn = self.page.get_by_role("button", name="Use structure")
        load_btn = self.page.get_by_role("button", name="Load")
        status = self.page.locator(".sv-status")
        expect(text).to_be_enabled(timeout=15000)
        expect(apply_btn).to_be_enabled()

        # Typing a valid SMILES keeps the canvas interactive (not inert) and auto-loads after debounce
        text.fill("c1ccccc1")
        self.assertFalse(self.page.locator(".sv-sketch").evaluate("el => el.inert"))
        expect(apply_btn).to_be_enabled(timeout=3000)
        expect(load_btn).to_be_disabled()
        expect(text).to_have_value("c1ccccc1")

        # Transient invalid valence disables Use structure with inline warning without clearing draft.value
        self.page.evaluate("""async () => {
            const ocl = await import("/static/vendor/openchemlib-9.26.0.js");
            const origValidate = ocl.Molecule.prototype.validate;
            window.__failValidate = true;
            ocl.Molecule.prototype.validate = function(...args) {
                if (window.__failValidate) throw new Error("Invalid valence");
                return origValidate.apply(this, args);
            };
        }""")
        # Click on the canvas to trigger a real user molecule change event while validate() throws
        self.page.locator(".sv-sketch canvas").last.click(position={"x": 120, "y": 150})
        expect(apply_btn).to_be_disabled()
        expect(status).to_contain_text("Check valence")
        expect(text).to_have_value("c1ccccc1")

        # Clearing the transient invalid valence restores Apply
        self.page.evaluate("() => { window.__failValidate = false; }")
        self.page.locator(".sv-sketch canvas").last.click(position={"x": 140, "y": 160})
        expect(apply_btn).to_be_enabled()
        expect(status).to_have_text("")
        dialog.get_by_role("button", name="Close").click()
        expect(dialog).to_have_count(0)
