"""Real WebGL and CPU-worker regressions against the exact GitHub Pages artifact."""

from __future__ import annotations

import csv
import functools
import json
import os
import re
import shutil
import tempfile
import threading
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

from scripts.build_wavelens import STATIC, package
from tests.test_studio_browser import analysis_fixture, draw_fixture

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None

REQUIRED = os.environ.get("ZAO_REQUIRE_WAVELENS_BROWSER") == "1"


class StaticServer(ThreadingHTTPServer):
    # Chromium requests the entire ESM graph concurrently. The default listen
    # backlog of five on Python 3.12 can reset a socket before accept() on macOS.
    request_queue_size = 64


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map: ClassVar = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def log_message(self, *args):
        pass


@unittest.skipUnless(sync_playwright or REQUIRED, "optional Playwright browser checks")
class BrowserCase(unittest.TestCase):
    desktop = False

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        if cls.desktop:
            shutil.copytree(STATIC, root / "static")
            shutil.copyfile(STATIC / "index.html", root / "index.html")
            shutil.copyfile(STATIC.parent / "zao.ico", root / "favicon.ico")
        else:
            package(root / "zao-workbench")
        server = StaticServer(("127.0.0.1", 0), functools.partial(Handler, directory=tmp.name))
        cls.addClassCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.shutdown)
        cls.base = f"http://127.0.0.1:{server.server_port}/" + ("" if cls.desktop else "zao-workbench/")
        p = sync_playwright().start()
        cls.addClassCleanup(p.stop)
        path = None if REQUIRED else shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = p.chromium.launch(executable_path=path, args=["--enable-unsafe-swiftshader"], headless=True)
        except Error as exc:
            if REQUIRED:
                raise
            raise unittest.SkipTest(f"Playwright-compatible Chromium required: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = p = self.browser.new_page(viewport={"width": 1280, "height": 920})
        self.addCleanup(self.page.close)
        self.issues = []
        self.requests = []
        p.on("pageerror", lambda exc: self.issues.append(str(exc)))
        p.on("console", lambda msg: self.issues.append(msg.text) if "INVALID_OPERATION" in msg.text else None)
        p.on("request", lambda r: self.requests.append(r.url) if urlsplit(r.url).scheme in ("http", "https") else None)
        p.on("response", lambda r: self.issues.append(str(r.status) + " " + r.url) if r.status >= 400 else None)
        p.on("requestfailed", lambda r: self.issues.append(f"{r.url} · {r.failure}") if "/api/" not in r.url else None)
        p.set_default_timeout(30000)

    def tearDown(self):
        self.assertEqual(self.issues, [])
        self.assertTrue(all(url.startswith(self.base) for url in self.requests), self.requests)


class WaveLensBrowserTests(BrowserCase):
    def setUp(self):
        super().setUp()
        self.page.goto(self.base + "?lang=en&theme=light")
        self.assertEqual(self.issues, [], "The initial module graph must load without failed requests")
        expect(self.page.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(self.page.locator("#busy")).to_be_hidden()

    def ready(self):
        expect(self.page.locator("#busy")).to_be_hidden(timeout=30000)
        expect(self.page.locator("#stage-note")).to_be_hidden()

    def mode(self, mode):
        self.page.locator(f'[data-mode="{mode}"]').click()
        self.ready()

    def test_modes_spin_data_and_exports(self):
        p = self.page
        expect(p.locator("#gap")).to_contain_text("5.785")
        self.mode("split")
        expect(p.locator("#canvas-b canvas")).to_be_visible()
        p.locator("#canvas-a").press("ArrowRight")
        self.mode("diff")
        expect(p.locator("#reads")).to_contain_text("0.2904")
        p.locator("#export").click()
        with p.expect_download() as saving:
            p.locator("#dialog-body button").filter(has_text="Gaussian CUBE").click()
        self.assertIn("OUTER LOOP", saving.value.path().read_text(encoding="utf-8")[:260])
        p.locator("#export").click()
        with p.expect_download() as saving:
            p.locator("#dialog-body button").filter(has_text="OBJ / Å").click()
        mesh = saving.value.path().read_text(encoding="utf-8")
        self.assertIn("\no positive_", mesh)
        self.assertIn("\no negative_", mesh)
        self.assertIn("\nf ", mesh)
        self.mode("slice")
        p.locator("#plane").select_option("XZ")
        before = p.locator("#probe").text_content()
        p.locator("#slice").press("ArrowRight")
        self.assertNotEqual(before, p.locator("#probe").text_content())
        with p.expect_download() as saving:
            p.locator("#slice-csv").click()
        self.assertIn("x_A", saving.value.path().read_text(encoding="utf-8")[:80])
        self.mode("map")
        expect(p.locator("#field-a")).to_have_value("rho")
        expect(p.locator("#field-b")).to_have_value("esp")
        expect(p.locator("#reads")).to_contain_text("kcal")
        with p.expect_download() as saving:
            p.locator("#snapshot").click()
        self.assertTrue(saving.value.path().read_bytes().startswith(b"\x89PNG"))
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Triplet oxygen").click()
        self.ready()
        gap = p.locator("#gap").text_content()
        p.locator("#spin").select_option("β")
        self.ready()
        self.assertNotEqual(p.locator("#gap").text_content(), gap)
        expect(p.locator("#caption-a")).to_contain_text("β")
        p.locator('[data-panel="charges"]').click()
        expect(p.locator("#charges")).to_contain_text("1.8629")

    def test_upload_private_xyz_solve_and_export_without_http(self):
        p = self.page
        original = set(self.requests)
        p.locator("#files").set_input_files(
            {
                "name": "private.xyz",
                "mimeType": "text/plain",
                "buffer": b"3\nWater\nO 0 0 0\nH -.75695 .58588 0\nH .75695 .58588 0\n",
            }
        )
        expect(p.locator("#system option:checked")).to_have_text("private.xyz")
        self.ready()
        p.locator("#compute").click()
        p.get_by_role("button", name="Run in browser").click()
        expect(p.locator("#system option:checked")).to_have_text(re.compile("RHF"))
        self.ready()
        p.locator('[data-panel="summary"]').click()
        expect(p.locator("#summary")).to_contain_text("-74.96292795")
        p.locator("#export").click()
        with p.expect_download() as saving:
            p.locator("#dialog-body button").filter(has_text="WaveLens JSON").click()
        result = json.loads(saving.value.path().read_bytes())
        self.assertAlmostEqual(result["energy"], -74.96292794775, places=7)
        self.assertNotIn("1,3-Butadiene", result["name"])
        self.assertTrue(all(url.endswith(".mjs") for url in set(self.requests) - original))
        self.assertFalse(any("private" in url for url in self.requests))

    def test_no_horizontal_page_overflow_and_recoverable_errors(self):
        p = self.page
        for width in (320, 390, 768, 1024, 1440):
            p.set_viewport_size({"width": width, "height": 810})
            self.assertLessEqual(p.evaluate("document.documentElement.scrollWidth"), width)
        p.locator("#files").set_input_files({"name": "bad.cube", "mimeType": "text/plain", "buffer": b"truncated"})
        expect(p.locator("#notice")).to_contain_text("bad.cube")
        expect(p.locator("#system option:checked")).to_have_text("1,3-Butadiene")
        p.locator("#notice button").click()
        p.locator("#lang").click()
        expect(p.locator("#formula")).to_be_visible()
        expect(p.locator("#system option:checked")).to_have_text("1,3-丁二烯")
        # The initial preview is temporary. Explicit choices survive a new visit.
        self.assertIsNone(p.evaluate("localStorage.getItem('zao-theme')"))
        expect(p.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        p.locator("#theme").click()
        expect(p.locator("html")).to_have_attribute("data-theme", "dark")
        expect(p.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
        expect(p.locator("#theme")).to_have_attribute("aria-pressed", "true")
        self.assertEqual(p.evaluate("localStorage.getItem('zao-theme')"), "dark")
        p.goto(self.base + "?lang=en")
        expect(p.locator("html")).to_have_attribute("data-theme", "dark")

    def test_progress_cancel_debounce_lru_cache_and_inplace_viewer(self):
        p = self.page
        p.add_init_script(
            """(() => {
            window.__wlStats = {
                renderPosts: 0,
                cancelPosts: 0,
                progressEvents: [],
                removeAllModels: 0,
                removeAllShapes: 0,
                updateStyleCalls: 0,
                setStyleCalls: 0,
            };
            const OrigWorker = window.Worker;
            window.Worker = function(...args) {
                const w = new OrigWorker(...args);
                const origPost = w.postMessage.bind(w);
                w.postMessage = (msg, ...rest) => {
                    if (msg && msg.op === "render") window.__wlStats.renderPosts++;
                    if (msg && msg.op === "cancel") window.__wlStats.cancelPosts++;
                    return origPost(msg, ...rest);
                };
                w.addEventListener("message", (e) => {
                    if (e.data && e.data.ratio != null) {
                        window.__wlStats.progressEvents.push({ id: e.data.id, ratio: e.data.ratio });
                    }
                });
                return w;
            };
        })()"""
        )
        p.goto(self.base + "?lang=en&theme=light")
        expect(p.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        self.ready()

        # Load Pyridine (11 atoms, 94 AOs) from Examples.
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Pyridine").click()
        self.ready()
        expect(p.locator("#system option:checked")).to_have_text("Pyridine")
        before_reads = p.locator("#reads").text_content()
        self.assertTrue(before_reads)

        # 1. Start High · 128 evaluation on Density ρ and verify live progress bar, percentage, and Cancel button.
        p.evaluate("() => { window.__wlStats.progressEvents = []; window.__wlStats.cancelPosts = 0; }")
        p.locator("#field-a").select_option("rho")
        self.ready()
        before_rho_reads = p.locator("#reads").text_content()
        p.evaluate("() => { window.__wlStats.progressEvents = []; window.__wlStats.cancelPosts = 0; }")
        p.locator("#resolution").select_option("128")
        expect(p.locator("#busy")).to_be_visible(timeout=10000)
        expect(p.locator("#busy-progress")).to_be_visible()
        expect(p.locator("#cancel-render")).to_be_visible()
        # Wait for at least one progress event > 0% before clicking Cancel.
        p.wait_for_function("() => window.__wlStats.progressEvents.some(e => e.ratio > 0)", timeout=15000)
        busy_text = p.locator("#busy-text").text_content()
        self.assertRegex(busy_text, r"\d+%")
        progress_val = p.evaluate("() => document.getElementById('busy-progress').value")
        self.assertGreater(progress_val, 0)
        self.assertEqual(p.locator("#busy").evaluate("el => getComputedStyle(el).pointerEvents"), "auto")

        # Click Cancel and verify prompt halt, previous valid frame/readings preserved, and controls re-enabled.
        events_at_cancel = p.evaluate("() => window.__wlStats.progressEvents.length")
        p.locator("#cancel-render").click()
        expect(p.locator("#busy")).to_be_hidden(timeout=10000)
        expect(p.locator("#stage-note")).to_be_hidden()
        expect(p.locator("#export")).to_be_enabled()
        expect(p.locator("#snapshot")).to_be_enabled()
        self.assertEqual(p.locator("#reads").text_content(), before_rho_reads)
        events_after_cancel = p.evaluate("() => window.__wlStats.progressEvents.length")
        self.assertGreaterEqual(p.evaluate("() => window.__wlStats.cancelPosts"), 1)
        # Worker halted within at most 1-2 slice batches after cancel.
        self.assertLessEqual(events_after_cancel - events_at_cancel, 2)

        # Reset resolution to 40 for fast LRU cache, debounce, and in-place viewer verification.
        p.locator("#resolution").select_option("40")
        self.ready()

        # 2. Rapid #iso slider input (10 events) updates #iso-value every time but triggers at most 1 render after settle.
        p.evaluate("() => { window.__wlStats.renderPosts = 0; }")
        seen_values = p.evaluate(
            """() => {
            const slider = document.getElementById("iso");
            const readout = document.getElementById("iso-value");
            const vals = [];
            for (let i = 0; i < 10; i++) {
                slider.value = String(-2.4 + i * 0.08);
                slider.dispatchEvent(new Event("input", { bubbles: true }));
                vals.push(readout.value);
            }
            return vals;
        }"""
        )
        self.assertEqual(len(set(seen_values)), 10)
        p.wait_for_timeout(350)
        self.ready()
        self.assertEqual(p.evaluate("() => window.__wlStats.renderPosts"), 1)

        # 3. Toggling among HOMO, LUMO, Density, and ESP on pyridine hits LRU cache with zero recomputation on revisit.
        homo_val, lumo_val = p.evaluate(
            """() => {
            const opts = [...document.getElementById("field-a").options];
            const homo = opts.find(o => o.textContent.includes("HOMO"))?.value;
            const lumo = opts.find(o => o.textContent.includes("LUMO"))?.value;
            return [homo, lumo];
        }"""
        )
        self.assertIsNotNone(homo_val)
        self.assertIsNotNone(lumo_val)
        for key in (homo_val, lumo_val, "rho", "esp"):
            p.locator("#field-a").select_option(key)
            self.ready()
        # Revisit all 4 fields: zero progress events should be emitted because all 4 are cached.
        p.evaluate("() => { window.__wlStats.progressEvents = []; }")
        for key in (homo_val, lumo_val, "rho", "esp", homo_val):
            p.locator("#field-a").select_option(key)
            self.ready()
        self.assertEqual(p.evaluate("() => window.__wlStats.progressEvents.length"), 0)

        # 4. In-place viewer updates: opacity, wireframe, style, and map-limit preserve camera & picks without teardown.
        # Enable measurement and pick two atoms via the measurement dropdowns.
        p.locator("#measure").click()
        p.locator("#measurements select").nth(0).select_option("0")
        p.locator("#measurements select").nth(1).select_option("1")
        measure_before = p.locator("#measurements output").text_content()
        self.assertIn("Å", measure_before)

        # Rotate camera slightly via keyboard so it differs from default orientation.
        p.locator("#canvas-a").press("ArrowRight")
        p.locator("#canvas-a").press("ArrowUp")

        # Wrap GLViewer prototype methods to verify removeAllModels/removeAllShapes are NOT called on display tweaks.
        p.evaluate(
            """async () => {
            const lib = await import("./vendor/3dmol-3.0.0.js");
            const proto = lib.GLViewer.prototype;
            const origRmModels = proto.removeAllModels;
            const origRmShapes = proto.removeAllShapes;
            const origSetStyle = proto.setStyle;
            proto.removeAllModels = function(...a) { window.__wlStats.removeAllModels++; return origRmModels.apply(this, a); };
            proto.removeAllShapes = function(...a) { window.__wlStats.removeAllShapes++; return origRmShapes.apply(this, a); };
            proto.setStyle = function(...a) { window.__wlStats.setStyleCalls++; return origSetStyle.apply(this, a); };
            const sProto = lib.GLShape.prototype;
            const origUpd = sProto.updateStyle;
            sProto.updateStyle = function(...a) { window.__wlStats.updateStyleCalls++; return origUpd.apply(this, a); };
        }"""
        )
        p.evaluate(
            """() => {
            window.__wlStats.removeAllModels = 0;
            window.__wlStats.removeAllShapes = 0;
            window.__wlStats.setStyleCalls = 0;
            window.__wlStats.updateStyleCalls = 0;
        }"""
        )
        p.locator("#opacity").evaluate("el => { el.value = '45'; el.dispatchEvent(new Event('input', { bubbles: true })); }")
        p.locator("#wire").check()
        p.locator("#style").select_option("stick")
        p.locator("#style").select_option("atoms")
        p.locator("#style").select_option("ball")
        p.wait_for_timeout(120)
        stats = p.evaluate("() => window.__wlStats")
        self.assertEqual(stats["removeAllModels"], 0)
        self.assertEqual(stats["removeAllShapes"], 0)
        self.assertGreater(stats["setStyleCalls"], 0)
        self.assertGreater(stats["updateStyleCalls"], 0)
        self.assertEqual(p.locator("#measurements output").text_content(), measure_before)
        self.assertEqual(p.locator("#opacity-value").text_content(), "45%")

        # Verify map-limit recoloring in map mode also avoids model/shape teardown.
        self.mode("map")
        p.evaluate("() => { window.__wlStats.removeAllModels = 0; window.__wlStats.removeAllShapes = 0; window.__wlStats.updateStyleCalls = 0; }")
        p.locator("#map-limit").fill("0.08")
        p.wait_for_timeout(120)
        map_stats = p.evaluate("() => window.__wlStats")
        self.assertEqual(map_stats["removeAllModels"], 0)
        self.assertEqual(map_stats["removeAllShapes"], 0)
        self.assertGreater(map_stats["updateStyleCalls"], 0)
        expect(p.locator("#legend")).to_contain_text("+0.08")


class WaveLensStudioTests(BrowserCase):
    """Use the real sidebar, nested dialogs and worker. Stub only the HTTP chemistry services."""

    desktop = True

    def serve(self, route):
        req = route.request
        path = urlsplit(req.url).path
        if path in ("/api/system", "/api/system/telemetry"):
            return route.fulfill(
                json={"workbench_version": "test", "windows": {}, "ram": {"avail_gb": 8, "total_gb": 16}}
            )
        if path == "/api/queue":
            return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
        if path == "/api/studio/analyze":
            return route.fulfill(json=analysis_fixture(req.post_data_json))
        if path == "/api/studio/draw":
            return route.fulfill(json=draw_fixture(req.post_data_json))
        if path == "/api/studio/conformers":
            # Rigid translations let the test distinguish exactly which geometry was sent.
            def conformer(x):
                block = (
                    "\n     Fixture        3D\n\n  3  2  0  0  0  0  0  0  0  0  0999 V2000\n"
                    f"{x:10.4f}    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
                    f"{x - 0.757:10.4f}    0.5859    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
                    f"{x + 0.757:10.4f}    0.5859    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
                    "  1  2  1  0\n  1  3  1  0\nM  END\n"
                )
                return {"molblock": block, "energy": 0.0, "relative_energy": 0.0, "converged": True}

            return route.fulfill(
                json={
                    "canonical": "O",
                    "charge": 0,
                    "radical_electrons": 0,
                    "method": "UFF",
                    "conformers": [conformer(1), conformer(0)],
                }
            )
        if path == "/api/quantum/status":
            return route.fulfill(json={"configured": True})
        if path == "/api/quantum/calculate":
            self.submitted.append(req.post_data_json)
            return route.fulfill(status=202, json={"job_id": "water-" + str(len(self.submitted))})
        if path.startswith("/api/jobs/water-"):
            data = json.loads((STATIC / "wavelens/samples/water.json").read_bytes())
            return route.fulfill(json={"status": "done", "result": data})
        if path == "/api/inspect":
            return route.fulfill(json={"items": [], "inspected": 0, "total_received": 0})
        if path in {"/api/libraries", "/api/presets", "/api/preflight"}:
            return route.fulfill(json={})
        self.issues.append(path)
        return route.abort()

    def setUp(self):
        super().setUp()
        self.submitted = []
        p = self.page
        p.route("**/api/**", self.serve)
        p.goto(self.base + "?lang=en&theme=light")
        expect(p.locator("#wavelens-frame")).not_to_have_attribute("src", re.compile(".+"))
        self.draft = p.locator("#encode-smiles-input")
        self.draft.fill("Water,O\nRepeat,O")
        p.locator("#btn-studio-encode").click()
        self.studio = p.frame_locator("#studio-frame")
        self.lens = p.frame_locator("#wavelens-frame")
        expect(self.studio.locator("#rows tr")).to_have_count(2)

    def test_shared_theme_survives_studio_and_wavelens_handoffs(self):
        p, st, wl = self.page, self.studio, self.lens
        for icon in ("moon", "sun"):
            visible = st.locator(f"#btn-theme-toggle .icon-{icon}")
            expect(visible).to_be_visible()
            self.assertGreaterEqual(visible.bounding_box()["width"], 16)
            if icon == "moon":
                st.locator("#btn-theme-toggle").press("Enter")
        for context in (p, st):
            expect(context.locator("html")).to_have_attribute("data-theme", "dark")
            expect(context.locator("#btn-theme-toggle")).to_have_attribute("aria-pressed", "true")
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        expect(wl.locator("html")).to_have_attribute("data-theme", "dark")
        p.locator("#btn-theme-toggle").click()
        for context in (p, wl, st):
            expect(context.locator("html")).to_have_attribute("data-theme", "light")
        # Changing theme must keep the pending calculation and the original selections.
        expect(wl.locator("#start-batch")).to_be_enabled()
        wl.locator("#dismiss").click()
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#all")).to_be_checked()
        self.assertEqual(self.submitted, [])

    def test_selected_geometry_round_trip_and_no_implicit_calculation(self):
        st, wl = self.studio, self.lens
        st.locator("#view").click()
        selector = st.get_by_label("Conformer", exact=True)
        selector.select_option("1")
        st.get_by_role("button", name="Use this conformer in WaveLens").click()
        run = wl.get_by_role("button", name="Run PySCF")
        expect(run).to_be_enabled(timeout=60000)
        self.assertEqual(self.submitted, [])
        run.click()
        expect(wl.locator("#system option:checked")).to_have_text("Water", timeout=60000)
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(self.submitted[0]["atoms"][0], ["O", 0, 0, 0])
        self.assertIn("#2", self.submitted[0]["geometry"])
        self.assertNotIn("Water", self.page.locator("#wavelens-frame").get_attribute("src"))
        wl.locator("#back-studio").click()
        # The same iframe survives while parked. A value assertion alone
        # can succeed before its asynchronous resume message is delivered.
        expect(self.page.locator("#studio-shell")).to_be_visible()
        expect(selector).to_be_visible()
        expect(selector).to_have_value("1")
        selector.press("Escape")
        expect(st.locator("#sv-conformers")).to_have_count(0)
        st.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        wl.locator("#send").click()
        wl.get_by_role("button", name="Encode", exact=True).click()
        expect(self.draft).to_have_value("Water,O\nRepeat,O\nWater_2,O")

    def test_batch_deduplication_and_property_readback(self):
        st, wl = self.studio, self.lens
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        self.assertEqual(self.submitted, [])
        wl.locator("#dialog select[aria-label=Method]").select_option("PBE0")
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").click(timeout=60000)
        self.assertEqual(len(self.submitted), 1)
        expect(st.locator("#axis-y")).to_have_value("qm_gap")
        expect(st.locator("#plot circle")).to_have_count(2)
        with self.page.expect_download() as event:
            st.locator("#download").click()
        with event.value.path().open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["qm_gap"], rows[1]["qm_gap"])
        self.assertAlmostEqual(float(rows[0]["qm_gap"]), 10.6413, places=4)
