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
import time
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

    def _assert_all_regions_named(self, context: str, page=None):
        target = page or self.page
        unnamed = target.evaluate(
            """() => {
                const failures = [];
                for (const el of document.querySelectorAll('[role="region"]')) {
                    const ariaLabel = (el.getAttribute("aria-label") || "").trim();
                    const labelledBy = (el.getAttribute("aria-labelledby") || "").trim();
                    let hasValidLabelledBy = false;
                    if (labelledBy) {
                        const ids = labelledBy.split(/\\s+/);
                        hasValidLabelledBy = ids.every((id) => {
                            const ref = document.getElementById(id);
                            if (!ref) return false;
                            return Boolean(
                                (ref.textContent || "").trim() || (ref.getAttribute("aria-label") || "").trim()
                            );
                        });
                    }
                    if (!ariaLabel && !hasValidLabelledBy) {
                        failures.push({
                            tag: el.tagName,
                            id: el.id || "",
                            className: el.className || "",
                            ariaLabel: el.getAttribute("aria-label"),
                            ariaLabelledBy: el.getAttribute("aria-labelledby"),
                        });
                    }
                }
                return failures;
            }"""
        )
        self.assertEqual(unnamed, [], f"{context}: unnamed role='region' elements found: {unnamed}")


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

        def assert_no_320_header_overlap(locale: str):
            p.set_viewport_size({"width": 320, "height": 568})
            self.assertLessEqual(p.evaluate("document.documentElement.scrollWidth"), 320)
            rects = p.evaluate(
                """() => {
                    const pick = (sel) => {
                        const r = document.querySelector(sel).getBoundingClientRect();
                        return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height };
                    };
                    return {
                        brand: pick(".top .brand"),
                        help: pick("#help"),
                        theme: pick("#theme"),
                        lang: pick("#lang"),
                    };
                }"""
            )
            brand = rects["brand"]
            for name in ("help", "theme", "lang"):
                btn = rects[name]
                overlap_x = min(brand["right"], btn["right"]) - max(brand["left"], btn["left"])
                overlap_y = min(brand["bottom"], btn["bottom"]) - max(brand["top"], btn["top"])
                self.assertFalse(
                    overlap_x > 0 and overlap_y > 0,
                    f"{locale}: #{name} {btn} overlaps .brand {brand}",
                )
            self.assertGreaterEqual(rects["help"]["width"], 34, rects["help"])
            self.assertGreaterEqual(rects["help"]["height"], 34, rects["help"])

        for width in (320, 390, 768, 1024, 1440):
            p.set_viewport_size({"width": width, "height": 810})
            self.assertLessEqual(p.evaluate("document.documentElement.scrollWidth"), width)
        assert_no_320_header_overlap("en")
        p.set_viewport_size({"width": 1440, "height": 810})
        p.locator("#files").set_input_files({"name": "bad.cube", "mimeType": "text/plain", "buffer": b"truncated"})
        expect(p.locator("#notice")).to_contain_text("bad.cube")
        expect(p.locator("#system option:checked")).to_have_text("1,3-Butadiene")
        p.locator("#notice button").click()
        p.locator("#lang").click()
        expect(p.locator("#formula")).to_be_visible()
        expect(p.locator("#system option:checked")).to_have_text("1,3-丁二烯")
        assert_no_320_header_overlap("zh-CN")
        p.set_viewport_size({"width": 1440, "height": 810})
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

    def test_keyboard_focus_preserved_across_rebuilds_and_actions(self):
        p = self.page

        def active_info():
            return p.evaluate(
                """() => {
                    const el = document.activeElement;
                    return {
                        tag: el?.tagName || "",
                        id: el?.id || "",
                        focusKey: el?.dataset?.focusKey || "",
                        inEnergyList: Boolean(el && document.getElementById("energy-list")?.contains(el)),
                        inLedger: Boolean(el && document.getElementById("ledger")?.contains(el)),
                        inMeasurements: Boolean(el && document.getElementById("measurements")?.contains(el)),
                        focusVisible: Boolean(el && el.matches(":focus-visible")),
                    };
                }"""
            )

        # 1. Orbital selection in #energy-list keeps focus on the activated orbital button.
        orbital = p.locator('#energy-list button[aria-pressed="false"]').first
        orbital_key = orbital.get_attribute("data-focus-key")
        self.assertTrue(orbital_key and orbital_key.startswith("mo:"))
        orbital.focus()
        p.keyboard.press("Enter")
        self.ready()
        info = active_info()
        self.assertTrue(info["inEnergyList"], info)
        self.assertEqual(info["focusKey"], orbital_key)
        self.assertTrue(info["focusVisible"], info)
        expect(p.locator(f'#energy-list button[data-focus-key="{orbital_key}"]')).to_have_attribute(
            "aria-pressed", "true"
        )

        # Toggling #all-levels keeps focus on #all-levels, and selecting an orbital in full list preserves focus.
        all_levels = p.locator("#all-levels")
        all_levels.focus()
        p.keyboard.press("Enter")
        self.assertEqual(active_info()["id"], "all-levels")
        full_orbital = p.locator('#energy-list button[aria-pressed="false"]').first
        full_key = full_orbital.get_attribute("data-focus-key")
        full_orbital.focus()
        p.keyboard.press("Enter")
        self.ready()
        info = active_info()
        self.assertTrue(info["inEnergyList"], info)
        self.assertEqual(info["focusKey"], full_key)
        self.assertTrue(info["focusVisible"], info)

        # 2. Switching systems in #ledger keeps focus on the activated system row button.
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Water").click()
        self.ready()
        row_btn = p.locator("#ledger button").filter(has_text="1,3-Butadiene").first
        row_key = row_btn.get_attribute("data-focus-key")
        self.assertTrue(row_key and row_key.startswith("row:"))
        row_btn.focus()
        p.keyboard.press("Enter")
        self.ready()
        info = active_info()
        self.assertTrue(info["inLedger"], info)
        self.assertEqual(info["focusKey"], row_key)
        self.assertTrue(info["focusVisible"], info)

        # 3. Removing the second-to-last dataset with #remove moves focus to #system instead of BODY.
        remove_btn = p.locator("#remove")
        expect(remove_btn).to_be_enabled()
        remove_btn.focus()
        p.keyboard.press("Enter")
        self.ready()
        expect(remove_btn).to_be_disabled()
        info = active_info()
        self.assertEqual(info["id"], "system", info)
        self.assertTrue(info["focusVisible"], info)

        # 4. #measurements atom selects and Clear button preserve focus inside #measurements.
        p.locator("#measure").click()
        sel0 = p.locator('#measurements select[data-focus-key="pick:0"]')
        sel0.focus()
        sel0.select_option("0")
        info = active_info()
        self.assertTrue(info["inMeasurements"], info)
        self.assertEqual(info["focusKey"], "pick:0")

        sel1 = p.locator('#measurements select[data-focus-key="pick:1"]')
        sel1.focus()
        sel1.select_option("1")
        expect(p.locator("#measurements output")).to_contain_text("Å")
        info = active_info()
        self.assertTrue(info["inMeasurements"], info)
        self.assertEqual(info["focusKey"], "pick:1")

        clear_btn = p.locator('#measurements button[data-focus-key="clear"]')
        clear_btn.focus()
        p.keyboard.press("Enter")
        expect(p.locator("#measurements output")).to_have_text("")
        info = active_info()
        self.assertTrue(info["inMeasurements"], info)
        self.assertEqual(info["focusKey"], "clear")
        self.assertTrue(info["focusVisible"], info)

        # 5. Toolbar #snapshot and #export modal actions never drop focus to document.body.
        snapshot_btn = p.locator("#snapshot")
        snapshot_btn.focus()
        with p.expect_download():
            p.keyboard.press("Enter")
        self.assertEqual(active_info()["id"], "snapshot")

        export_btn = p.locator("#export")
        export_btn.focus()
        p.keyboard.press("Enter")
        coords_btn = p.locator("#dialog-body button").filter(has_text="Coordinates")
        coords_btn.focus()
        with p.expect_download():
            p.keyboard.press("Enter")
        expect(p.locator("#dialog")).not_to_be_visible()
        self.assertNotEqual(active_info()["tag"], "BODY")

    def test_expanded_stage_inert_containment_sticky_footer_and_dialog_labels(self):
        p = self.page
        p.set_viewport_size({"width": 1280, "height": 800})
        expand = p.locator("#expand")
        regions = [
            "header.top",
            "#notice",
            "#job",
            "#batch-status",
            ".ribbon",
            ".modes",
            ".controls",
            "aside.inspector",
            ".ledger",
            "footer",
        ]

        # 1. Expanded stage sets aria-pressed/label/title, marks all background regions inert, and contains Tab/Shift+Tab.
        expect(expand).to_have_attribute("aria-pressed", "false")
        expect(expand).to_have_attribute("aria-label", "Expand view")
        expect(expand).to_have_attribute("title", "Expand view")
        expand.click()
        expect(expand).to_have_attribute("aria-pressed", "true")
        expect(expand).to_have_attribute("aria-label", "Collapse view")
        expect(expand).to_have_attribute("title", "Collapse view")
        inert_on = p.evaluate("(sels) => sels.map((s) => [s, Boolean(document.querySelector(s)?.inert)])", regions)
        self.assertTrue(all(flag for _, flag in inert_on), inert_on)

        for key in ("Tab",) * 8 + ("Shift+Tab",) * 8:
            p.keyboard.press(key)
            inside = p.evaluate("() => Boolean(document.getElementById('stage')?.contains(document.activeElement))")
            self.assertTrue(inside, f"Focus left #stage on {key}")

        # 2. Escape collapses stage, removes inert, resets aria-pressed/label, and restores focus to #expand.
        p.keyboard.press("Escape")
        expect(expand).to_have_attribute("aria-pressed", "false")
        expect(expand).to_have_attribute("aria-label", "Expand view")
        expect(expand).to_be_focused()
        inert_off = p.evaluate("(sels) => sels.map((s) => [s, Boolean(document.querySelector(s)?.inert)])", regions)
        self.assertTrue(all(not flag for _, flag in inert_off), inert_off)

        # Language switch updates #expand accessible name and title in both collapsed and expanded states.
        p.locator("#lang").click()
        expect(expand).to_have_attribute("aria-label", "放大视图")
        expect(expand).to_have_attribute("title", "放大视图")
        expand.click()
        expect(expand).to_have_attribute("aria-label", "退出放大视图")
        expect(expand).to_have_attribute("title", "退出放大视图")
        p.keyboard.press("Escape")
        expect(expand).to_have_attribute("aria-label", "放大视图")
        p.locator("#lang").click()

        # 3. At 320x568, Calculate dialog has visible associated labels and zero sticky-footer overlap on Tab.
        p.set_viewport_size({"width": 320, "height": 568})
        p.locator("#compute").click()
        expect(p.locator("#dialog")).to_be_visible()
        body = p.locator("#dialog-body")
        for label_text in ("Engine", "Name", "XYZ · Å", "Method", "Basis", "Charge", "Multiplicity"):
            ctrl = body.get_by_label(label_text)
            expect(ctrl).to_be_visible()
            self.assertEqual(
                ctrl.evaluate("(el) => Boolean(el.labels?.length && el.labels[0].getBoundingClientRect().height > 0)"),
                True,
                f"Expected visible <label> for {label_text}",
            )

        p.locator("#dismiss").focus()
        for _ in range(16):
            p.keyboard.press("Tab")
            overlap = p.evaluate(
                """() => {
                    const el = document.activeElement;
                    const body = document.getElementById("dialog-body");
                    const bar = document.querySelector("#dialog-body .actions.end");
                    if (!el || !body || !body.contains(el) || !bar || bar.contains(el)) return 0;
                    const r = el.getBoundingClientRect();
                    const b = bar.getBoundingClientRect();
                    return Math.max(0, Math.min(r.bottom, b.bottom) - Math.max(r.top, b.top));
                }"""
            )
            self.assertEqual(overlap, 0, "Sticky dialog footer overlapped focused control")
        p.locator("#dismiss").click()

        # 4. Regression Targets dialog exposes visible associated labels in both English and Chinese modes.
        p.set_viewport_size({"width": 1280, "height": 800})
        p.evaluate("() => { document.getElementById('batch-send').hidden = false; document.getElementById('batch-send').click(); }")
        expect(p.locator("#dialog")).to_be_visible()
        expect(body.get_by_label("Method", exact=True)).to_be_visible()
        expect(body.get_by_label("Target", exact=True)).to_be_visible()
        p.locator("#dismiss").click()

        p.locator("#lang").click()
        p.evaluate("() => { document.getElementById('batch-send').hidden = false; document.getElementById('batch-send').click(); }")
        expect(p.locator("#dialog")).to_be_visible()
        expect(body.get_by_label("计算方法")).to_be_visible()
        expect(body.get_by_label("目标性质")).to_be_visible()
        p.locator("#dismiss").click()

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

    def test_slice_palette_and_manual_stage_contrast(self):
        p = self.page
        self.mode("slice")
        sample_corner = """() => {
            const c = document.getElementById("slice");
            const ctx = c.getContext("2d");
            return Array.from(ctx.getImageData(12, 12, 1, 1).data);
        }"""
        # Initial light theme uses paper stage and light neutral slice pixels.
        expect(p.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        light_rgb = p.evaluate(sample_corner)
        self.assertGreater(light_rgb[0], 220, light_rgb)
        self.assertGreater(light_rgb[1], 220, light_rgb)
        self.assertGreater(light_rgb[2], 220, light_rgb)
        # Before manual toggle, switching theme updates stage and redraws slice to dark.
        p.locator("#theme").click()
        expect(p.locator("html")).to_have_attribute("data-theme", "dark")
        expect(p.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
        dark_rgb = p.evaluate(sample_corner)
        self.assertLess(dark_rgb[0], 50, dark_rgb)
        self.assertLess(dark_rgb[1], 65, dark_rgb)
        self.assertLess(dark_rgb[2], 85, dark_rgb)
        # Manual #background click in 3D mode flips stage to paper and persists across theme toggles.
        self.mode("single")
        p.locator("#background").click()
        expect(p.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        expect(p.locator("#background")).to_have_attribute("aria-pressed", "true")
        p.locator("#theme").click()
        expect(p.locator("html")).to_have_attribute("data-theme", "light")
        p.locator("#theme").click()
        expect(p.locator("html")).to_have_attribute("data-theme", "dark")
        expect(p.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        # Switching to 2D slice reflects the preserved paper stage.
        self.mode("slice")
        persisted_rgb = p.evaluate(sample_corner)
        self.assertGreater(persisted_rgb[0], 220, persisted_rgb)

    def test_stage_focus_and_accent_tokens_keep_contrast_across_polarity_combinations(self):
        p = self.page

        def parse_color(value: str) -> tuple[float, float, float, float]:
            s = value.strip().lower()
            if s.startswith("#"):
                h = s[1:]
                if len(h) == 3:
                    h = "".join(c * 2 for c in h)
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                a = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
                return (float(r), float(g), float(b), a)
            m = re.match(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)", s)
            self.assertIsNotNone(m, f"Unsupported CSS color: {value!r}")
            return (
                float(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)) if m.group(4) is not None else 1.0,
            )

        def composite(fg: tuple[float, float, float, float], bg: tuple[float, float, float]) -> tuple[float, float, float]:
            r, g, b, a = fg
            return (r * a + bg[0] * (1.0 - a), g * a + bg[1] * (1.0 - a), b * a + bg[2] * (1.0 - a))

        def rel_luminance(rgb: tuple[float, float, float]) -> float:
            def ch(v: float) -> float:
                s = v / 255.0
                return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

            return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

        def contrast(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
            l1, l2 = rel_luminance(fg), rel_luminance(bg)
            hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
            return (hi + 0.05) / (lo + 0.05)

        read_stage = """() => {
            const stage = document.getElementById("stage");
            const cs = getComputedStyle(stage);
            const btn = document.getElementById("background");
            const btnCs = getComputedStyle(btn);
            return {
                theme: document.documentElement.dataset.theme,
                paper: stage.classList.contains("paper"),
                focusRing: cs.getPropertyValue("--focus-ring").trim(),
                accent: cs.getPropertyValue("--accent").trim(),
                stageBg: cs.getPropertyValue("--stage-bg").trim(),
                panel: cs.getPropertyValue("--panel").trim(),
                outlineColor: btnCs.outlineColor,
            };
        }"""

        for theme in ("light", "dark"):
            p.goto(f"{self.base}?lang=en&theme={theme}")
            expect(p.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
            self.ready()
            expect(p.locator("html")).to_have_attribute("data-theme", theme)

            for toggled in (False, True):
                if toggled:
                    p.locator("#background").click()
                # Focus via keyboard so :focus-visible outline is active on a stage control
                p.locator("#background").focus()
                p.keyboard.press("Tab")
                p.keyboard.press("Shift+Tab")

                for contrast_mode in ("no-preference", "more"):
                    p.emulate_media(contrast=contrast_mode)
                    info = p.evaluate(read_stage)
                    stage_bg = parse_color(info["stageBg"])[:3]
                    panel_bg = composite(parse_color(info["panel"]), stage_bg)
                    focus_rgb = parse_color(info["focusRing"])[:3]
                    accent_rgb = parse_color(info["accent"])[:3]
                    outline_rgb = parse_color(info["outlineColor"])[:3]

                    self.assertEqual(outline_rgb, focus_rgb, info)
                    for token_name, fg_rgb in (("--focus-ring", focus_rgb), ("--accent", accent_rgb)):
                        for surface_name, bg_rgb in (("--stage-bg", stage_bg), ("--panel", panel_bg)):
                            ratio = contrast(fg_rgb, bg_rgb)
                            self.assertGreaterEqual(
                                ratio,
                                3.0,
                                f"{theme=} paper={info['paper']} {contrast_mode=} {token_name} on {surface_name}: {ratio:.2f}:1 ({info})",
                            )
                p.emulate_media(contrast="no-preference")

    def test_stage_overlay_button_contrast(self):
        p = self.page

        def parse_color(value: str) -> tuple[float, float, float, float]:
            s = value.strip().lower()
            if s.startswith("#"):
                h = s[1:]
                if len(h) == 3:
                    h = "".join(c * 2 for c in h)
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                a = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
                return (float(r), float(g), float(b), a)
            m = re.match(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)", s)
            self.assertIsNotNone(m, f"Unsupported CSS color: {value!r}")
            return (
                float(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)) if m.group(4) is not None else 1.0,
            )

        def composite(fg: tuple[float, float, float, float], bg: tuple[float, float, float]) -> tuple[float, float, float]:
            r, g, b, a = fg
            return (r * a + bg[0] * (1.0 - a), g * a + bg[1] * (1.0 - a), b * a + bg[2] * (1.0 - a))

        def rel_luminance(rgb: tuple[float, float, float]) -> float:
            def ch(v: float) -> float:
                s = v / 255.0
                return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

            return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

        def contrast(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
            l1, l2 = rel_luminance(fg), rel_luminance(bg)
            hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
            return (hi + 0.05) / (lo + 0.05)

        read_buttons = """(selector) => {
            const stage = document.getElementById("stage");
            const stageCs = getComputedStyle(stage);
            const panel = document.querySelector(selector)?.closest(".stage-message");
            const panelCs = panel ? getComputedStyle(panel) : null;
            return [...document.querySelectorAll(selector)].map((btn) => {
                const cs = getComputedStyle(btn);
                return {
                    text: btn.textContent.trim(),
                    paper: stage.classList.contains("paper"),
                    stageBg: stageCs.getPropertyValue("--stage-bg").trim(),
                    panelBg: panelCs ? panelCs.backgroundColor : stageCs.getPropertyValue("--panel").trim(),
                    borderColor: cs.borderTopColor,
                    bgColor: cs.backgroundColor,
                    textColor: cs.color,
                };
            });
        }"""

        def assert_overlay_buttons_contrast(selector: str, expected_count: int):
            for contrast_mode in ("no-preference", "more"):
                p.emulate_media(contrast=contrast_mode)
                samples = p.evaluate(read_buttons, selector)
                self.assertEqual(len(samples), expected_count, (selector, contrast_mode, samples))
                for sample in samples:
                    stage_bg = parse_color(sample["stageBg"])[:3]
                    panel_bg = composite(parse_color(sample["panelBg"]), stage_bg)
                    border_rgb = composite(parse_color(sample["borderColor"]), panel_bg)
                    btn_bg = composite(parse_color(sample["bgColor"]), panel_bg)
                    text_rgb = composite(parse_color(sample["textColor"]), btn_bg)

                    border_ratio = contrast(border_rgb, panel_bg)
                    text_ratio = contrast(text_rgb, btn_bg)
                    self.assertGreaterEqual(
                        border_ratio,
                        3.0,
                        f"{selector} ({sample['text']}) paper={sample['paper']} {contrast_mode=} border contrast {border_ratio:.2f}:1 < 3.0 ({sample})",
                    )
                    self.assertGreaterEqual(
                        text_ratio,
                        4.5,
                        f"{selector} ({sample['text']}) paper={sample['paper']} {contrast_mode=} text contrast {text_ratio:.2f}:1 < 4.5 ({sample})",
                    )
            p.emulate_media(contrast="no-preference")

        # 1. #stage-note recovery buttons in both .stage.paper (light) and .stage (dark).
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Water").click()
        self.ready()
        butadiene_id = p.evaluate(
            """() => [...document.getElementById("system-b").options].find(o => o.textContent === "1,3-Butadiene")?.value"""
        )
        self.assertIsNotNone(butadiene_id)
        self.mode("split")
        p.locator("#system-b").select_option(butadiene_id)
        self.ready()
        p.locator('[data-mode="diff"]').click()
        expect(p.locator("#busy")).to_be_hidden(timeout=30000)
        expect(p.locator("#stage-note")).to_be_visible()
        expect(p.locator("#stage-note button")).to_have_count(2)

        expect(p.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        assert_overlay_buttons_contrast("#stage-note button", 2)

        p.locator("#background").click()
        expect(p.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
        assert_overlay_buttons_contrast("#stage-note button", 2)

        # Resolve #stage-note before testing #busy #cancel-render.
        p.locator("#stage-note").get_by_role("button", name="Switch to Compare").click()
        self.ready()
        self.mode("single")

        # 2. #busy #cancel-render button in both .stage (dark) and .stage.paper (light).
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Pyridine").click()
        self.ready()
        p.locator("#field-a").select_option("rho")
        self.ready()

        for expected_paper in (False, True):
            if expected_paper:
                p.locator("#background").click()
                expect(p.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
            else:
                expect(p.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
            p.locator("#resolution").select_option("128")
            expect(p.locator("#busy")).to_be_visible(timeout=10000)
            expect(p.locator("#cancel-render")).to_be_visible()
            assert_overlay_buttons_contrast("#busy #cancel-render", 1)
            p.locator("#cancel-render").click()
            expect(p.locator("#busy")).to_be_hidden(timeout=10000)
            p.locator("#resolution").select_option("40")
            self.ready()

    def test_advisor_limits_and_bulk_cleanup_controls(self):
        p = self.page
        # Load all 5 examples -> toolbar Clear inactive and per-row remove become active
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(p.locator("#total")).to_have_text("· 5", timeout=30000)
        expect(p.locator("#clear-inactive")).to_be_visible()
        expect(p.locator("#clear-inactive")).to_be_enabled()
        # Remove one inactive row via the comparison table per-row button
        p.locator("#ledger tbody tr:not(.active) .row-remove").first.click()
        expect(p.locator("#total")).to_have_text("· 4")
        # Clear all remaining inactive datasets in one click
        p.locator("#clear-inactive").click()
        expect(p.locator("#total")).to_have_text("· 1")
        expect(p.locator("#clear-inactive")).to_be_hidden()

        # Open single-point dialog (standalone browser mode) and verify live advisor checks
        p.locator("#compute").click()
        run = p.get_by_role("button", name="Run in browser")
        # 1,3-Butadiene has 26 STO-3G AOs -> valid in browser RHF
        expect(run).to_be_enabled()
        expect(p.locator("#dialog-body")).to_contain_text("26 AO (sto-3g)")
        # Multiplicity > 1 disables Browser RHF and recommends deck export
        p.locator('#dialog select[aria-label="Multiplicity"]').select_option("3")
        expect(run).to_be_disabled()
        expect(p.locator("#calc-advisor")).to_contain_text("closed-shell singlet")
        expect(p.locator("#calc-advisor")).to_contain_text("ORCA")
        p.locator('#dialog select[aria-label="Multiplicity"]').select_option("1")
        expect(run).to_be_enabled()
        # Element above Ne (S) disables Browser RHF
        p.locator("#dialog textarea").fill("3\nH2S\nS 0 0 0\nH 0 1 0\nH 1 0 0\n")
        expect(run).to_be_disabled()
        expect(p.locator("#calc-advisor")).to_contain_text("H–Ne")
        # >36 STO-3G AOs (8 carbons = 40 AOs) disables Browser RHF
        lines = ["8", "C8"] + [f"C {i * 1.5:.2f} 0 0" for i in range(8)]
        p.locator("#dialog textarea").fill("\n".join(lines) + "\n")
        expect(run).to_be_disabled()
        expect(p.locator("#calc-advisor")).to_contain_text("40")
        expect(p.locator("#calc-advisor")).to_contain_text("36")
        p.locator("#dismiss").click()

    def test_live_announcers_progress_names_and_standalone_focus_helpers(self):
        p = self.page
        # 1. Permanent .sr-only live regions exist at initial load and never use hidden / display: none.
        for sel, expected_role, expected_live in (
            ("#wl-status-announcer", "status", "polite"),
            ("#wl-alert-announcer", "alert", "assertive"),
            ("#dialog > #wl-dialog-status-announcer", "status", "polite"),
            ("#dialog > #wl-dialog-alert-announcer", "alert", "assertive"),
        ):
            el = p.locator(sel)
            expect(el).to_have_count(1)
            expect(el).to_have_attribute("role", expected_role)
            expect(el).to_have_attribute("aria-live", expected_live)
            expect(el).to_have_attribute("aria-atomic", "true")
            info = el.evaluate("e => ({ hidden: e.hidden, display: getComputedStyle(e).display, inBody: Boolean(e.closest('#dialog-body')) })")
            self.assertFalse(info["hidden"])
            self.assertNotEqual(info["display"], "none")
            self.assertFalse(info["inBody"])

        # 2. Visual containers that toggle hidden or wrap buttons do not carry live roles.
        for sel in ("#notice", "#job", "#busy", "#stage-note", "#analysis-note", "#batch-status"):
            role = p.locator(sel).get_attribute("role")
            self.assertNotIn(role, ("status", "alert"), f"{sel} must not have role={role!r}")

        # 3. Both <progress> bars expose non-empty accessible names in English and Chinese modes.
        def progress_names():
            return p.evaluate(
                """() => {
                    const nameOf = (el) => {
                        const labelledBy = el.getAttribute("aria-labelledby");
                        if (labelledBy) {
                            return labelledBy.split(/\\s+/).map(id => document.getElementById(id)?.textContent?.trim() || "").join(" ").trim();
                        }
                        return (el.getAttribute("aria-label") || "").trim();
                    };
                    return {
                        job: nameOf(document.querySelector("#job progress")),
                        busy: nameOf(document.getElementById("busy-progress")),
                    };
                }"""
            )

        en_names = progress_names()
        self.assertTrue(en_names["job"], en_names)
        self.assertTrue(en_names["busy"], en_names)
        self.assertIn("Calculation", en_names["job"])
        p.locator("#lang").click()
        zh_names = progress_names()
        self.assertTrue(zh_names["job"], zh_names)
        self.assertTrue(zh_names["busy"], zh_names)
        self.assertNotEqual(zh_names["job"], en_names["job"])
        p.locator("#lang").click()

        # 4. Dismissing #notice announces via #wl-alert-announcer and restores focus (never document.body).
        p.locator("#open").focus()
        p.locator("#files").set_input_files({"name": "bad.cube", "mimeType": "text/plain", "buffer": b"truncated"})
        expect(p.locator("#notice")).to_be_visible()
        expect(p.locator("#wl-alert-announcer")).to_contain_text("bad.cube")
        dismiss_btn = p.locator("#notice button")
        dismiss_btn.focus()
        p.keyboard.press("Enter")
        expect(p.locator("#notice")).to_be_hidden()
        active_after_notice = p.evaluate("() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id })")
        self.assertNotEqual(active_after_notice["tag"], "BODY", active_after_notice)
        self.assertIn(active_after_notice["id"], ("open", "system"), active_after_notice)

        # 5. Cancelling #cancel-render in slice mode (where #iso-options is hidden) falls back to #system
        #    and renderBusy() throttles polite status announcements instead of announcing every 1% tick.
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Pyridine").click()
        expect(p.locator("#system option:checked")).to_have_text("Pyridine")
        self.ready()
        self.mode("slice")
        expect(p.locator("#iso-options")).to_be_hidden()

        p.evaluate(
            """() => {
                window.__wlStatusLog = [];
                const el = document.getElementById("wl-status-announcer");
                const obs = new MutationObserver(() => {
                    const txt = el.textContent.trim();
                    if (txt) window.__wlStatusLog.push(txt);
                });
                obs.observe(el, { childList: true, characterData: true, subtree: true });
                window.__wlStatusObs = obs;
            }"""
        )
        p.locator("#field-a").select_option("rho")
        self.ready()
        p.evaluate("() => { window.__wlStatusLog = []; }")
        p.locator("#resolution").select_option("128")
        cancel_btn = p.locator("#cancel-render")
        expect(cancel_btn).to_be_visible(timeout=10000)
        p.wait_for_function("() => document.getElementById('busy-progress').value > 0", timeout=15000)
        cancel_btn.focus()
        p.keyboard.press("Enter")
        expect(p.locator("#busy")).to_be_hidden(timeout=15000)
        active_after_cancel = p.evaluate("() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id })")
        self.assertEqual(active_after_cancel["id"], "system", active_after_cancel)
        expect(p.locator("#wl-status-announcer")).to_contain_text("Render cancelled")
        log = p.evaluate("() => { window.__wlStatusObs?.disconnect(); return window.__wlStatusLog; }")
        eval_msgs = [m for m in log if m.startswith("Evaluating")]
        self.assertLessEqual(len(eval_msgs), 5, f"Expected throttled quartile announcements, got: {log}")
        self.assertTrue(any("Cancelling" in m or "Render cancelled" in m for m in log), log)

        # 6. Opening <dialog id="dialog"> via showModal() exposes dialog-scoped announcers in the AX tree,
        #    routes modal parse errors to #wl-dialog-alert-announcer, clears on Escape/#dismiss, and restores routing.
        alert_before_modal = p.locator("#wl-alert-announcer").text_content() or ""
        p.locator("#compute").click()
        expect(p.locator("#dialog")).to_be_visible()
        cdp = p.context.new_cdp_session(p)
        try:
            doc = cdp.send("DOM.getDocument", {"depth": -1})["root"]
            ax_nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
            ax_by_backend = {n["backendDOMNodeId"]: n for n in ax_nodes if "backendDOMNodeId" in n}

            def ax_info(selector):
                node_id = cdp.send("DOM.querySelector", {"nodeId": doc["nodeId"], "selector": selector})["nodeId"]
                backend_id = cdp.send("DOM.describeNode", {"nodeId": node_id})["node"]["backendNodeId"]
                ax = ax_by_backend.get(backend_id)
                if ax is None:
                    partial = cdp.send(
                        "Accessibility.getPartialAXTree",
                        {"backendNodeId": backend_id, "fetchRelatives": False},
                    ).get("nodes", [])
                    ax = partial[0] if partial else {}
                return {"role": ax.get("role", {}).get("value"), "ignored": ax.get("ignored")}

            dlg_status_ax = ax_info("#wl-dialog-status-announcer")
            dlg_alert_ax = ax_info("#wl-dialog-alert-announcer")
            body_status_ax = ax_info("#wl-status-announcer")
            body_alert_ax = ax_info("#wl-alert-announcer")
            self.assertEqual(dlg_status_ax["role"], "status", dlg_status_ax)
            self.assertFalse(dlg_status_ax["ignored"], dlg_status_ax)
            self.assertEqual(dlg_alert_ax["role"], "alert", dlg_alert_ax)
            self.assertFalse(dlg_alert_ax["ignored"], dlg_alert_ax)
            self.assertTrue(body_status_ax["ignored"], body_status_ax)
            self.assertTrue(body_alert_ax["ignored"], body_alert_ax)
        finally:
            cdp.detach()

        # Invalid XYZ text writes parse error to #wl-dialog-alert-announcer while #wl-alert-announcer stays untouched.
        p.locator("#dialog textarea").fill("not a valid xyz block\n")
        expect(p.locator("#wl-dialog-alert-announcer")).not_to_have_text("")
        self.assertEqual(p.locator("#wl-alert-announcer").text_content() or "", alert_before_modal)

        # Escape dismissal clears dialog announcers.
        p.keyboard.press("Escape")
        expect(p.locator("#dialog")).to_be_hidden()
        expect(p.locator("#wl-dialog-status-announcer")).to_have_text("")
        expect(p.locator("#wl-dialog-alert-announcer")).to_have_text("")

        # Re-opening and clicking #dismiss also clears dialog announcers, and subsequent notices route to body-level.
        p.locator("#compute").click()
        expect(p.locator("#dialog")).to_be_visible()
        p.locator("#dialog textarea").fill("still invalid xyz\n")
        expect(p.locator("#wl-dialog-alert-announcer")).not_to_have_text("")
        p.locator("#dismiss").click()
        expect(p.locator("#dialog")).to_be_hidden()
        expect(p.locator("#wl-dialog-status-announcer")).to_have_text("")
        expect(p.locator("#wl-dialog-alert-announcer")).to_have_text("")
        p.locator("#files").set_input_files({"name": "bad2.cube", "mimeType": "text/plain", "buffer": b"truncated"})
        expect(p.locator("#wl-alert-announcer")).to_contain_text("bad2.cube")
        expect(p.locator("#wl-dialog-alert-announcer")).to_have_text("")
        p.locator("#notice button").click()
        expect(p.locator("#notice")).to_be_hidden()

    def test_localized_aria_labels_across_language_toggles(self):
        p = self.page
        expected_pairs = {
            "#help": ("使用说明", "Guide"),
            'section.ribbon': ("当前体系", "System"),
            "#system": ("当前体系", "Active system"),
            "#remove": ("移除当前数据", "Remove active dataset"),
            'div.modes[role="group"]': ("显示", "Display"),
            "#canvas-a": ("三维视图 A", "3D view A"),
            "#canvas-b": ("三维视图 B", "3D view B"),
            "#slice": ("场切片，方向键移动探针", "Field slice, use arrow keys to probe"),
            "#fit": ("重置视角", "Reset view"),
            "#rotate": ("旋转", "Spin"),
            "#background": ("切换背景", "Contrast"),
            "#snapshot": ("下载 PNG", "Save PNG"),
            "#expand": ("放大视图", "Expand view"),
            "#field-a": ("场 A", "Field A"),
            "#swap": ("交换 A 和 B", "Swap"),
            "#system-b": ("体系 B", "System B"),
            "#field-b": ("场 B", "Field B"),
            "#operation": ("差分算法", "Operation"),
            "#plane": ("平面", "Plane"),
            "#map-limit": ("色标", "Scale"),
            "#iso-value": ("等值数值", "Isovalue"),
            "#style": ("结构样式", "Molecular style"),
            'div.tabs[role="tablist"]': ("数据", "Inspector"),
            "#spin": ("自旋", "Spin"),
            "#assign": ("赋值", "Assign"),
            "#dismiss": ("关闭", "Close"),
        }
        icon_buttons = {"#help", "#remove", "#fit", "#rotate", "#background", "#snapshot", "#expand", "#swap", "#dismiss"}

        # All 27 static localized elements carry data-i18n-aria-label (26 above + #theme).
        self.assertEqual(p.locator("[data-i18n-aria-label]").count(), 27)

        def assert_language(lang):
            idx = 1 if lang == "en" else 0
            expect(p.locator("html")).to_have_attribute("lang", lang)
            for selector, pair in expected_pairs.items():
                el = p.locator(selector)
                expected_label = pair[idx]
                expect(el).to_have_attribute("aria-label", expected_label)
                self.assertNotIn(" / ", el.get_attribute("aria-label") or "")
                if selector in icon_buttons:
                    expect(el).to_have_attribute("title", expected_label)
                else:
                    self.assertIsNone(el.get_attribute("title"), f"{selector} should not receive a title tooltip")
            # #lang keeps its dedicated switch-language label and matching title.
            expected_lang_label = "中文 · 切换为中文" if lang == "en" else "EN · Switch to English"
            expect(p.locator("#lang")).to_have_attribute("aria-label", expected_lang_label)
            expect(p.locator("#lang")).to_have_attribute("title", expected_lang_label)
            # #sigma stays DOS σ.
            expect(p.locator("#sigma")).to_have_attribute("aria-label", "DOS σ")
            # #theme stays single-language via theme.js (no CJK in en, CJK in zh-CN).
            theme_aria = p.locator("#theme").get_attribute("aria-label") or ""
            if lang == "en":
                self.assertNotRegex(theme_aria, r"[\u4e00-\u9fff]")
            else:
                self.assertRegex(theme_aria, r"[\u4e00-\u9fff]")

        # Initial load (?lang=en), then toggle zh-CN -> en -> zh-CN.
        assert_language("en")
        p.locator("#lang").click()
        assert_language("zh-CN")
        p.locator("#lang").click()
        assert_language("en")
        p.locator("#lang").click()
        assert_language("zh-CN")

    def test_aria_semantics_tables_tabs_scroll_and_canvases(self):
        p = self.page

        # 1. WAI-ARIA Tabs semantics and keyboard navigation (ArrowRight, ArrowLeft, Home, End)
        tablist = p.locator(".tabs")
        expect(tablist).to_have_attribute("role", "tablist")
        tab_levels = p.locator("#tab-levels")
        tab_charges = p.locator("#tab-charges")
        tab_summary = p.locator("#tab-summary")
        for tab, panel_id, selected, tabindex in [
            (tab_levels, "levels", "true", "0"),
            (tab_charges, "charges", "false", "-1"),
            (tab_summary, "summary", "false", "-1"),
        ]:
            expect(tab).to_have_attribute("role", "tab")
            expect(tab).to_have_attribute("aria-controls", panel_id)
            expect(tab).to_have_attribute("aria-selected", selected)
            expect(tab).to_have_attribute("tabindex", tabindex)
            panel_el = p.locator(f"#{panel_id}")
            expect(panel_el).to_have_attribute("role", "tabpanel")
            expect(panel_el).to_have_attribute("aria-labelledby", f"tab-{panel_id}")

        tab_levels.focus()
        p.keyboard.press("ArrowRight")
        expect(tab_charges).to_be_focused()
        expect(tab_charges).to_have_attribute("aria-selected", "true")
        expect(tab_charges).to_have_attribute("tabindex", "0")
        expect(tab_levels).to_have_attribute("aria-selected", "false")
        expect(tab_levels).to_have_attribute("tabindex", "-1")
        expect(p.locator("#charges")).to_be_visible()
        expect(p.locator("#levels")).to_be_hidden()

        # 2. #charges heading hierarchy (h1 -> h2 -> h3, no skipped levels), tables, and .scroll regions
        headings = p.evaluate(
            """() => {
                const h1 = document.querySelector("h1");
                const charges = [...document.querySelectorAll("#charges h2, #charges h3")];
                return [h1?.tagName, ...charges.map((el) => el.tagName)];
            }"""
        )
        self.assertEqual(headings, ["H1", "H2", "H3"])
        expect(p.locator("#charges h2")).to_have_text("Population charges")

        for panel_id, expected_tables in [("charges", 2), ("summary", 1)]:
            if panel_id == "summary":
                p.keyboard.press("End")
                expect(tab_summary).to_be_focused()
                expect(tab_summary).to_have_attribute("aria-selected", "true")
                expect(p.locator("#summary")).to_be_visible()
            audit = p.evaluate(
                """(id) => {
                    const root = document.getElementById(id);
                    const tables = [...root.querySelectorAll("table")].map((tbl) => ({
                        caption: tbl.querySelector("caption")?.textContent?.trim() || "",
                        captionSrOnly: Boolean(tbl.querySelector("caption")?.classList.contains("sr-only")),
                        ths: [...tbl.querySelectorAll("th")].map((th) => th.getAttribute("scope")),
                    }));
                    const scrolls = [...root.querySelectorAll(".scroll")].map((el) => ({
                        tabindex: el.getAttribute("tabindex"),
                        role: el.getAttribute("role"),
                        ariaLabel: el.getAttribute("aria-label") || "",
                    }));
                    return { tables, scrolls };
                }""",
                panel_id,
            )
            self.assertEqual(len(audit["tables"]), expected_tables, audit)
            for tbl in audit["tables"]:
                self.assertTrue(tbl["caption"], tbl)
                self.assertTrue(tbl["captionSrOnly"], tbl)
                self.assertTrue(tbl["ths"] and all(s == "col" for s in tbl["ths"]), tbl)
            self.assertEqual(len(audit["scrolls"]), expected_tables, audit)
            for box in audit["scrolls"]:
                self.assertEqual(box["tabindex"], "0")
                self.assertEqual(box["role"], "region")
                self.assertTrue(box["ariaLabel"], box)

        # Wrap around with ArrowRight -> tab-levels, ArrowLeft -> tab-summary, Home -> tab-levels
        p.keyboard.press("ArrowRight")
        expect(tab_levels).to_be_focused()
        expect(tab_levels).to_have_attribute("aria-selected", "true")
        p.keyboard.press("ArrowLeft")
        expect(tab_summary).to_be_focused()
        p.keyboard.press("Home")
        expect(tab_levels).to_be_focused()

        # Verify keyboard focus on a .scroll container produces a visible outline
        p.locator("#summary").evaluate("el => el")
        ledger_scroll = p.locator(".ledger .scroll")
        expect(ledger_scroll).to_have_attribute("tabindex", "0")
        expect(ledger_scroll).to_have_attribute("role", "region")
        expect(ledger_scroll).to_have_attribute("aria-label", "Comparison table")
        ledger_scroll.focus()
        outline_style = ledger_scroll.evaluate("el => getComputedStyle(el).outlineStyle")
        self.assertNotEqual(outline_style, "none")

        # 3. #ledger table caption, scope="col", and aria-current="true" on active row only
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Water").click()
        self.ready()
        expect(p.locator("#ledger caption.sr-only")).to_have_text("System comparison table")
        ledger_ths = p.evaluate('() => [...document.querySelectorAll("#ledger th")].map((th) => th.getAttribute("scope"))')
        self.assertTrue(ledger_ths and all(s == "col" for s in ledger_ths), ledger_ths)
        active_btns = p.locator('#ledger tbody tr.active td:first-child button')
        inactive_btns = p.locator('#ledger tbody tr:not(.active) td:first-child button')
        expect(active_btns).to_have_count(1)
        expect(active_btns).to_have_attribute("aria-current", "true")
        expect(inactive_btns).to_have_count(1)
        self.assertIsNone(inactive_btns.first.get_attribute("aria-current"))
        inactive_btns.first.click()
        self.ready()
        expect(p.locator('#ledger tbody button[aria-current="true"]')).to_have_count(1)
        expect(p.locator('#ledger tbody tr.active td:first-child button')).to_have_attribute("aria-current", "true")

        # 4. #b-ref is a div[role="group"] (not a <label>) and #canvas-a/#canvas-b have role="application"
        self.mode("split")
        b_ref_info = p.evaluate(
            """() => {
                const el = document.getElementById("b-ref");
                return {
                    tag: el.tagName,
                    role: el.getAttribute("role"),
                    ariaLabel: el.getAttribute("aria-label"),
                    systemBLabel: document.getElementById("system-b").getAttribute("aria-label"),
                    fieldBLabel: document.getElementById("field-b").getAttribute("aria-label"),
                };
            }"""
        )
        self.assertEqual(b_ref_info["tag"], "DIV")
        self.assertEqual(b_ref_info["role"], "group")
        self.assertTrue(b_ref_info["ariaLabel"])
        self.assertTrue(b_ref_info["systemBLabel"])
        self.assertTrue(b_ref_info["fieldBLabel"])

        for cid in ("canvas-a", "canvas-b"):
            canvas = p.locator(f"#{cid}")
            expect(canvas).to_have_attribute("role", "application")
            expect(canvas).to_have_attribute("aria-roledescription", "3D molecular viewer")
            expect(canvas).to_have_attribute("aria-describedby", "viewer-keys")
        expect(p.locator("#viewer-keys")).to_contain_text("arrow keys")
        p.locator("#canvas-a").focus()
        p.keyboard.press("ArrowRight")
        p.keyboard.press("+")
        p.keyboard.press("Home")

        # 5. #slice has role="application", localized aria-roledescription, aria-describedby, and live #probe
        self.mode("slice")
        slice_el = p.locator("#slice")
        expect(slice_el).to_have_attribute("role", "application")
        expect(slice_el).to_have_attribute("aria-roledescription", "2D field slice probe")
        expect(slice_el).to_have_attribute("aria-describedby", "slice-keys")
        expect(p.locator("#slice-keys")).to_contain_text("arrow keys")
        before_probe = p.locator("#probe").text_content()
        slice_el.focus()
        p.keyboard.press("ArrowRight")
        self.assertNotEqual(before_probe, p.locator("#probe").text_content())

        # 6. Bilingual switch updates localized ARIA attributes, captions, scroll labels, and hints
        self._assert_all_regions_named("en:main")
        p.evaluate("() => { document.getElementById('batch-send').hidden = false; document.getElementById('batch-send').click(); }")
        expect(p.locator("#dialog")).to_be_visible()
        en_confirm = p.locator("#targets-overwrite-confirm")
        expect(en_confirm).to_have_attribute("role", "region")
        en_confirm_label = (en_confirm.get_attribute("aria-label") or "").strip()
        self.assertTrue(en_confirm_label, "en: #targets-overwrite-confirm missing aria-label")
        self.assertNotRegex(en_confirm_label, r"[\u4e00-\u9fff]")
        self._assert_all_regions_named("en:targets-dialog")
        p.locator("#dismiss").click()
        expect(p.locator("#dialog")).to_be_hidden()

        # scrollBox omits role="region" when label is omitted or blank, and sets both when provided.
        scrollbox_audit = p.evaluate(
            """async () => {
                const { scrollBox } = await import("./wavelens/ui.mjs");
                const unlabeled = scrollBox(null);
                const blank = scrollBox(null, "   ");
                const labeled = scrollBox(null, "Preview table");
                return {
                    unlabeled: {
                        role: unlabeled.getAttribute("role"),
                        ariaLabel: unlabeled.getAttribute("aria-label"),
                        tabIndex: unlabeled.tabIndex,
                    },
                    blank: {
                        role: blank.getAttribute("role"),
                        ariaLabel: blank.getAttribute("aria-label"),
                    },
                    labeled: {
                        role: labeled.getAttribute("role"),
                        ariaLabel: labeled.getAttribute("aria-label"),
                    },
                };
            }"""
        )
        self.assertIsNone(scrollbox_audit["unlabeled"]["role"])
        self.assertIsNone(scrollbox_audit["unlabeled"]["ariaLabel"])
        self.assertEqual(scrollbox_audit["unlabeled"]["tabIndex"], 0)
        self.assertIsNone(scrollbox_audit["blank"]["role"])
        self.assertIsNone(scrollbox_audit["blank"]["ariaLabel"])
        self.assertEqual(scrollbox_audit["labeled"]["role"], "region")
        self.assertEqual(scrollbox_audit["labeled"]["ariaLabel"], "Preview table")

        p.locator("#lang").click()
        expect(p.locator("#canvas-a")).to_have_attribute("aria-roledescription", "三维分子模型查看器")
        expect(p.locator("#canvas-b")).to_have_attribute("aria-roledescription", "三维分子模型查看器")
        expect(p.locator("#slice")).to_have_attribute("aria-roledescription", "二维场切片探针")
        expect(p.locator("#viewer-keys")).to_contain_text("方向键")
        expect(p.locator("#slice-keys")).to_contain_text("方向键")
        expect(ledger_scroll).to_have_attribute("aria-label", "体系对照表")
        expect(p.locator("#ledger caption.sr-only")).to_have_text("体系对照表")
        tab_charges.click()
        expect(p.locator("#charges h2")).to_have_text("布居电荷")
        expect(p.locator("#charges .scroll").first).to_have_attribute("aria-label", "原子电荷表")
        expect(p.locator("#charges table caption.sr-only").first).to_have_text("Mulliken 与 Löwdin 原子电荷")
        self._assert_all_regions_named("zh-CN:main")
        p.evaluate("() => { document.getElementById('batch-send').hidden = false; document.getElementById('batch-send').click(); }")
        expect(p.locator("#dialog")).to_be_visible()
        zh_confirm = p.locator("#targets-overwrite-confirm")
        expect(zh_confirm).to_have_attribute("role", "region")
        zh_confirm_label = (zh_confirm.get_attribute("aria-label") or "").strip()
        self.assertTrue(zh_confirm_label, "zh-CN: #targets-overwrite-confirm missing aria-label")
        self.assertRegex(zh_confirm_label, r"[\u4e00-\u9fff]")
        self._assert_all_regions_named("zh-CN:targets-dialog")
        p.locator("#dismiss").click()
        expect(p.locator("#dialog")).to_be_hidden()

    def test_sticky_view_preferences_semantic_fields_and_swap(self):
        p = self.page
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(p.locator("#total")).to_have_text("· 5", timeout=30000)

        # Configure sticky preferences on 1,3-Butadiene: Sticks, Wireframe, Quick 40, Opacity 55, LUMO, locked iso, Population tab
        p.locator("#resolution").select_option("40")
        self.ready()
        p.locator("#style").select_option("stick")
        p.locator("#wire").check()
        p.locator("#opacity").evaluate("el => { el.value = '55'; el.dispatchEvent(new Event('input', { bubbles: true })); }")
        lumo_val = p.evaluate(
            """() => [...document.getElementById("field-a").options].find(o => o.textContent.startsWith("LUMO"))?.value"""
        )
        self.assertIsNotNone(lumo_val)
        p.locator("#field-a").select_option(lumo_val)
        self.ready()
        p.locator("#iso-value").fill("0.03")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        p.locator('[data-panel="charges"]').click()
        expect(p.locator('[data-panel="charges"]')).to_have_attribute("aria-selected", "true")

        # Switch molecule via #system dropdown to Pyridine
        pyridine_id = p.evaluate(
            """() => [...document.getElementById("system").options].find(o => o.textContent === "Pyridine")?.value"""
        )
        self.assertIsNotNone(pyridine_id)
        p.locator("#system").select_option(pyridine_id)
        self.ready()
        expect(p.locator("#system option:checked")).to_have_text("Pyridine")
        expect(p.locator("#style")).to_have_value("stick")
        expect(p.locator("#wire")).to_be_checked()
        expect(p.locator("#resolution")).to_have_value("40")
        expect(p.locator("#opacity")).to_have_value("55")
        expect(p.locator("#iso-value")).to_have_value("0.03")
        expect(p.locator("#field-a option:checked")).to_contain_text("LUMO")
        expect(p.locator('[data-panel="charges"]')).to_have_attribute("aria-selected", "true")

        # Switch molecule via #ledger row button to Water
        p.locator("#ledger tbody button").filter(has_text="Water").first.click()
        self.ready()
        expect(p.locator("#system option:checked")).to_have_text("Water")
        expect(p.locator("#style")).to_have_value("stick")
        expect(p.locator("#wire")).to_be_checked()
        expect(p.locator("#resolution")).to_have_value("40")
        expect(p.locator("#iso-value")).to_have_value("0.03")
        expect(p.locator("#field-a option:checked")).to_contain_text("LUMO")
        expect(p.locator('[data-panel="charges"]')).to_have_attribute("aria-selected", "true")

        # Enter split mode and click #swap: active inspector tab (Population) stays active
        self.mode("split")
        p.locator("#swap").click()
        self.ready()
        expect(p.locator('[data-panel="charges"]')).to_have_attribute("aria-selected", "true")

        # Switch to Orbitals tab and load an orbital-less XYZ -> falls back to Details (summary) and single mode
        p.locator('[data-panel="levels"]').click()
        expect(p.locator('[data-panel="levels"]')).to_have_attribute("aria-selected", "true")
        p.locator("#files").set_input_files(
            {
                "name": "bare.xyz",
                "mimeType": "text/plain",
                "buffer": b"2\nH2\nH 0 0 0\nH 0 0 0.74\n",
            }
        )
        self.ready()
        expect(p.locator("#system option:checked")).to_have_text("bare.xyz")
        expect(p.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true")
        expect(p.locator('[data-panel="summary"]')).to_have_attribute("aria-selected", "true")

    def test_ledger_sorting_and_direct_row_compare(self):
        p = self.page
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(p.locator("#total")).to_have_text("· 5", timeout=30000)

        # Also add an orbital-less XYZ (null HOMO/LUMO/gap) and return to 1,3-Butadiene
        p.locator("#files").set_input_files(
            {
                "name": "bare.xyz",
                "mimeType": "text/plain",
                "buffer": b"2\nH2\nH 0 0 0\nH 0 0 0.74\n",
            }
        )
        self.ready()
        p.locator("#ledger tbody button").filter(has_text="1,3-Butadiene").first.click()
        self.ready()
        expect(p.locator("#total")).to_have_text("· 6")

        # Capture default row order before sorting
        default_names = p.evaluate(
            """() => [...document.querySelectorAll("#ledger tbody tr td:first-child button")].map(b => b.textContent)"""
        )

        # Click Δε / eV header -> ascending, null row last, focus preserved
        gap_btn = p.locator('#ledger thead button[data-sort-key="gap"]')
        gap_btn.focus()
        p.keyboard.press("Enter")
        expect(p.locator('#ledger thead th[aria-sort="ascending"]')).to_have_count(1)
        self.assertEqual(p.evaluate("() => document.activeElement?.dataset?.focusKey"), "sort:gap")
        asc_rows = p.evaluate(
            """() => [...document.querySelectorAll("#ledger tbody tr")].map(tr => ({
                name: tr.children[0].textContent.trim(),
                gap: tr.children[5].textContent.trim(),
            }))"""
        )
        self.assertEqual(asc_rows[-1]["name"], "bare.xyz")
        self.assertEqual(asc_rows[-1]["gap"], "—")
        numeric_asc = [float(r["gap"]) for r in asc_rows[:-1]]
        self.assertEqual(numeric_asc, sorted(numeric_asc))

        # Click Δε / eV header again -> descending, null row STILL last
        p.keyboard.press("Enter")
        expect(p.locator('#ledger thead th[aria-sort="descending"]')).to_have_count(1)
        self.assertEqual(p.evaluate("() => document.activeElement?.dataset?.focusKey"), "sort:gap")
        desc_rows = p.evaluate(
            """() => [...document.querySelectorAll("#ledger tbody tr")].map(tr => ({
                name: tr.children[0].textContent.trim(),
                gap: tr.children[5].textContent.trim(),
            }))"""
        )
        self.assertEqual(desc_rows[-1]["name"], "bare.xyz")
        numeric_desc = [float(r["gap"]) for r in desc_rows[:-1]]
        self.assertEqual(numeric_desc, sorted(numeric_desc, reverse=True))

        # Third click resets to default insertion order
        p.keyboard.press("Enter")
        expect(p.locator('#ledger thead th[aria-sort="ascending"]')).to_have_count(0)
        expect(p.locator('#ledger thead th[aria-sort="descending"]')).to_have_count(0)
        reset_names = p.evaluate(
            """() => [...document.querySelectorAll("#ledger tbody tr td:first-child button")].map(b => b.textContent)"""
        )
        self.assertEqual(reset_names, default_names)

        # Active row Compare button is disabled; orbital-less bare.xyz Compare button is disabled
        expect(p.locator("#ledger tbody tr.active .row-compare")).to_be_disabled()
        bare_row = p.locator("#ledger tbody tr").filter(has_text="bare.xyz")
        expect(bare_row.locator(".row-compare")).to_be_disabled()

        # WCAG 2.2 SC 2.5.3 Label in Name: every Compare button aria-label starts with its visible text
        # and unrestricted spin rows keep the system name + (α)/(β) suffix in both en and zh-CN
        def check_compare_aria_labels(expected_label):
            rows = p.evaluate(
                """() => [...document.querySelectorAll("#ledger tbody tr")].map(tr => {
                    const btn = tr.querySelector(".row-compare");
                    return {
                        name: tr.children[0].textContent.trim(),
                        spin: tr.children[2].textContent.trim(),
                        text: btn ? btn.textContent.trim() : "",
                        aria: btn ? btn.getAttribute("aria-label") || "" : "",
                    };
                })"""
            )
            self.assertGreater(len(rows), 0)
            spin_rows = [r for r in rows if r["spin"] in ("α", "β")]
            self.assertEqual({r["spin"] for r in spin_rows}, {"α", "β"})
            for r in rows:
                self.assertEqual(r["text"], expected_label)
                self.assertTrue(r["aria"].startswith(r["text"]), r)
                self.assertIn(r["name"], r["aria"])
                if r["spin"] in ("α", "β"):
                    self.assertIn(f"({r['spin']})", r["aria"])

        check_compare_aria_labels("Compare")
        p.locator("#lang").click()
        expect(p.locator("#ledger tbody .row-compare").first).to_have_text("对照")
        check_compare_aria_labels("对照")
        p.locator("#lang").click()
        expect(p.locator("#ledger tbody .row-compare").first).to_have_text("Compare")

        # Set sticky style + Population tab + LUMO on A, then click Compare on Pyridine row
        p.locator("#resolution").select_option("40")
        self.ready()
        p.locator("#style").select_option("stick")
        lumo_val = p.evaluate(
            """() => [...document.getElementById("field-a").options].find(o => o.textContent.startsWith("LUMO"))?.value"""
        )
        p.locator("#field-a").select_option(lumo_val)
        self.ready()
        p.locator('[data-panel="charges"]').click()

        pyridine_row = p.locator("#ledger tbody tr").filter(has_text="Pyridine")
        expect(pyridine_row.locator(".row-compare")).to_be_enabled()
        pyridine_row.locator(".row-compare").click()
        self.ready()
        expect(p.locator('[data-mode="split"]')).to_have_attribute("aria-pressed", "true")
        expect(p.locator("#system option:checked")).to_have_text("1,3-Butadiene")
        expect(p.locator("#system-b option:checked")).to_have_text("Pyridine")
        expect(p.locator("#field-b option:checked")).to_contain_text("LUMO")
        expect(p.locator("#style")).to_have_value("stick")
        expect(p.locator('[data-panel="charges"]')).to_have_attribute("aria-selected", "true")

    def test_sticky_isovalue_lock_indicator_and_auto_reset(self):
        p = self.page
        p.locator("#resolution").select_option("40")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_hidden()

        # Locking #iso-value displays the bilingual lock badge and Auto button
        p.locator("#iso-value").fill("0.02")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_visible()
        expect(p.locator(".iso-lock-badge")).to_have_text("Locked")
        expect(p.locator("#iso-auto")).to_have_text("Auto")

        # Bilingual toggle updates badge and button
        p.locator("#lang").click()
        expect(p.locator(".iso-lock-badge")).to_have_text("已锁定")
        expect(p.locator("#iso-auto")).to_have_text("自动")
        p.locator("#lang").click()
        expect(p.locator(".iso-lock-badge")).to_have_text("Locked")

        # Switching orbitals via #energy-list preserves locked isovalue
        other_orbital = p.locator('#energy-list button[aria-pressed="false"]').first
        other_orbital.click()
        self.ready()
        expect(p.locator("#iso-value")).to_have_value("0.02")
        expect(p.locator("#iso-lock")).to_be_visible()

        # Switching orbitals via #field-a preserves locked isovalue
        lumo_val = p.evaluate(
            """() => [...document.getElementById("field-a").options].find(o => o.textContent.startsWith("LUMO"))?.value"""
        )
        p.locator("#field-a").select_option(lumo_val)
        self.ready()
        expect(p.locator("#iso-value")).to_have_value("0.02")
        expect(p.locator("#iso-lock")).to_be_visible()

        # Swapping A and B with matching fieldKind preserves locked isovalue
        self.mode("split")
        p.locator("#swap").click()
        self.ready()
        expect(p.locator("#iso-value")).to_have_value("0.02")
        expect(p.locator("#iso-lock")).to_be_visible()
        self.mode("single")

        # Switching spin channel on unrestricted Triplet oxygen preserves locked isovalue
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Triplet oxygen").click()
        self.ready()
        expect(p.locator("#iso-value")).to_have_value("0.02")
        p.locator("#spin").select_option("β")
        self.ready()
        expect(p.locator("#iso-value")).to_have_value("0.02")
        expect(p.locator("#iso-lock")).to_be_visible()

        # Switching to a different field kind (rho) clears isoLocked and recalculates
        p.locator("#field-a").select_option("rho")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_hidden()
        self.assertNotEqual(p.locator("#iso-value").input_value(), "0.02")

        # Re-lock and click Auto button -> clears lock, recalculates, and announces reset
        p.locator("#iso-value").fill("0.02")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_visible()
        p.locator("#iso-auto").click()
        self.ready()
        expect(p.locator("#iso-lock")).to_be_hidden()
        self.assertNotEqual(p.locator("#iso-value").input_value(), "0.02")

    def test_interactive_dos_shortcuts_and_inline_recovery(self):
        p = self.page
        p.locator("#resolution").select_option("40")
        self.ready()

        # 1. Interactive DOS ticks: active marker, hover tooltip, click and keyboard Enter selection
        active_tick = p.locator('#dos g.dos-tick[aria-pressed="true"]')
        expect(active_tick).to_have_count(1)
        expect(active_tick.locator(".dos-active-marker")).to_have_count(1)

        def dos_tick_order():
            return p.evaluate(
                """() => [...document.querySelectorAll('#dos svg g.dos-tick')].map((g) => {
                    const d = g.querySelector('path.dos-line')?.getAttribute('d') || '';
                    const match = d.match(/^M([0-9.-]+)/);
                    return {
                        moIndex: g.getAttribute('data-mo-index'),
                        x: match ? Number(match[1]) : NaN,
                        active: g.getAttribute('aria-pressed') === 'true',
                    };
                })"""
            )

        initial_ticks = dos_tick_order()
        self.assertGreaterEqual(len(initial_ticks), 3)
        initial_xs = [tick["x"] for tick in initial_ticks]
        self.assertEqual(initial_xs, sorted(initial_xs))
        overlay = p.locator("#dos svg g.dos-active-overlay")
        expect(overlay).to_have_count(1)
        expect(overlay).to_have_attribute("aria-hidden", "true")
        expect(overlay).to_have_attribute("pointer-events", "none")
        self.assertTrue(
            p.evaluate(
                "() => document.querySelector('#dos svg')?.lastElementChild?.classList.contains('dos-active-overlay')"
            )
        )
        self.assertEqual(
            overlay.locator(".dos-active-marker").get_attribute("cx"),
            active_tick.locator(".dos-active-marker").get_attribute("cx"),
        )

        inactive_tick = p.locator('#dos g.dos-tick[aria-pressed="false"]').first
        target_idx = inactive_tick.get_attribute("data-mo-index")
        self.assertIsNotNone(target_idx)
        expect(p.locator("#dos .dos-tick title")).to_have_count(0)
        inactive_tick.hover()
        tooltip = p.locator("#dos .dos-tooltip")
        expect(tooltip).to_be_visible()
        expect(tooltip).to_have_attribute("role", "tooltip")
        expect(tooltip).to_contain_text("eV")
        expect(tooltip).to_contain_text("occ.")
        self.assertEqual(tooltip.evaluate("el => getComputedStyle(el).pointerEvents"), "auto")
        # Moving pointer from the tick onto the tooltip keeps it visible past the leave delay
        tooltip.hover()
        p.wait_for_timeout(250)
        expect(tooltip).to_be_visible()
        inactive_tick.click()
        self.ready()
        expect(p.locator("#field-a")).to_have_value(target_idx)
        expect(p.locator(f'#dos g.dos-tick[data-mo-index="{target_idx}"]')).to_have_attribute("aria-pressed", "true")

        # Focusing a tick shows the tooltip; pressing Escape dismisses it while keeping focus on the tick
        next_tick = p.locator('#dos g.dos-tick[aria-pressed="false"]').last
        next_idx = next_tick.get_attribute("data-mo-index")
        next_tick.focus()
        expect(tooltip).to_be_visible()
        p.keyboard.press("Escape")
        expect(tooltip).to_be_hidden()
        self.assertEqual(
            p.evaluate("() => document.activeElement?.getAttribute('data-mo-index')"),
            next_idx,
        )

        # Keyboard Enter on another DOS tick selects it and preserves focus
        p.keyboard.press("Enter")
        self.ready()
        expect(p.locator("#field-a")).to_have_value(next_idx)
        self.assertEqual(
            p.evaluate("() => document.activeElement?.getAttribute('data-mo-index')"),
            next_idx,
        )

        # Activating an intermediate tick preserves monotonic DOM order and Tab moves to the next higher-energy tick
        ordered_before = dos_tick_order()
        mid_pos = next(
            i for i in range(1, len(ordered_before) - 1) if not ordered_before[i]["active"]
        )
        mid_idx = ordered_before[mid_pos]["moIndex"]
        expected_next_idx = ordered_before[mid_pos + 1]["moIndex"]
        p.locator(f'#dos g.dos-tick[data-mo-index="{mid_idx}"]').focus()
        p.keyboard.press("Enter")
        self.ready()
        expect(p.locator("#field-a")).to_have_value(mid_idx)
        self.assertEqual(
            p.evaluate("() => document.activeElement?.getAttribute('data-mo-index')"),
            mid_idx,
        )
        ordered_after = dos_tick_order()
        self.assertEqual(
            [tick["moIndex"] for tick in ordered_after],
            [tick["moIndex"] for tick in ordered_before],
        )
        self.assertEqual(
            [tick["x"] for tick in ordered_after],
            sorted(tick["x"] for tick in ordered_after),
        )
        p.keyboard.press("Tab")
        self.assertEqual(
            p.evaluate("() => document.activeElement?.getAttribute('data-mo-index')"),
            expected_next_idx,
        )
        self.assertNotEqual(p.evaluate("() => document.activeElement?.id"), "csv")

        # 2. Global keyboard shortcuts: H, L, [, ], 1-5, A, plus guards in inputs and dialogs
        p.locator("#canvas-a").focus()
        p.keyboard.press("h")
        self.ready()
        expect(p.locator("#field-a option:checked")).to_contain_text("HOMO")
        homo_val = p.locator("#field-a").input_value()

        p.keyboard.press("l")
        self.ready()
        expect(p.locator("#field-a option:checked")).to_contain_text("LUMO")
        lumo_val = p.locator("#field-a").input_value()

        p.keyboard.press("[")
        self.ready()
        expect(p.locator("#field-a")).to_have_value(homo_val)

        p.keyboard.press("]")
        self.ready()
        expect(p.locator("#field-a")).to_have_value(lumo_val)

        # Mode shortcuts 1-5
        p.keyboard.press("2")
        self.ready()
        expect(p.locator('[data-mode="split"]')).to_have_attribute("aria-pressed", "true")

        # DOS tick assigns to B when #assign is B
        p.locator("#assign").select_option("B")
        b_tick = p.locator('#dos g.dos-tick[aria-pressed="false"]').first
        b_idx = b_tick.get_attribute("data-mo-index")
        b_tick.click()
        self.ready()
        expect(p.locator("#field-b")).to_have_value(b_idx)
        p.locator("#assign").select_option("A")

        p.keyboard.press("4")
        self.ready()
        expect(p.locator('[data-mode="slice"]')).to_have_attribute("aria-pressed", "true")
        p.keyboard.press("1")
        self.ready()
        expect(p.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true")

        # Shortcut A auto-fits locked isovalue
        p.locator("#iso-value").fill("0.02")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_visible()
        p.locator("#canvas-a").focus()
        p.keyboard.press("a")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_hidden()

        # Shortcuts ignored inside form inputs and open #dialog
        p.locator("#iso-value").focus()
        p.keyboard.press("2")
        expect(p.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true")

        p.locator("#help").click()
        expect(p.locator("#dialog")).to_be_visible()
        expect(p.locator("#dialog-body")).to_contain_text("Keyboard shortcuts")
        p.keyboard.press("2")
        expect(p.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true")

        # Disable single-character shortcuts via Help dialog toggle
        shortcut_toggle = p.locator("#shortcuts-enabled")
        expect(shortcut_toggle).to_be_visible()
        expect(shortcut_toggle).to_be_checked()
        shortcut_toggle.uncheck()
        expect(shortcut_toggle).not_to_be_checked()
        expect(p.locator("#wl-dialog-status-announcer")).to_contain_text("Single-character shortcuts disabled.")
        p.locator("#dismiss").click()
        expect(p.locator("#dialog")).not_to_be_visible()

        # Lock isovalue so we can verify 'a' does not auto-fit when shortcuts are disabled
        p.locator("#iso-value").fill("0.02")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_visible()
        locked_orbital = p.locator("#field-a").input_value()

        # Pressing [, ], h, l, 1-5, and a must neither fire shortcuts nor call preventDefault()
        p.locator("#help").focus()
        prevented = p.evaluate(
            """() => {
                const results = {};
                const target = document.getElementById("help");
                for (const key of ["[", "]", "h", "l", "1", "2", "3", "4", "5", "a"]) {
                    const ev = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true });
                    target.dispatchEvent(ev);
                    results[key] = ev.defaultPrevented;
                }
                return results;
            }"""
        )
        self.assertTrue(all(not flag for flag in prevented.values()), prevented)
        for key in ("[", "]", "h", "l", "2", "3", "4", "5", "a"):
            p.keyboard.press(key)
        expect(p.locator("#field-a")).to_have_value(locked_orbital)
        expect(p.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true")
        expect(p.locator("#iso-lock")).to_be_visible()

        # Disabled preference persists across page reload
        p.reload()
        expect(p.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        self.ready()
        p.locator("#resolution").select_option("40")
        self.ready()
        initial_after_reload = p.locator("#field-a").input_value()
        p.locator("#help").focus()
        for key in ("[", "]", "h", "l", "2", "4", "a"):
            p.keyboard.press(key)
        expect(p.locator("#field-a")).to_have_value(initial_after_reload)
        expect(p.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true")

        # Re-enable in Help dialog -> toggle reflects persisted state and restores shortcuts
        p.locator("#help").click()
        expect(p.locator("#dialog")).to_be_visible()
        shortcut_toggle = p.locator("#shortcuts-enabled")
        expect(shortcut_toggle).not_to_be_checked()
        shortcut_toggle.check()
        expect(shortcut_toggle).to_be_checked()
        expect(p.locator("#wl-dialog-status-announcer")).to_contain_text("Single-character shortcuts enabled.")
        p.locator("#dismiss").click()
        expect(p.locator("#dialog")).not_to_be_visible()

        p.locator("#canvas-a").focus()
        p.keyboard.press("l")
        self.ready()
        expect(p.locator("#field-a option:checked")).to_contain_text("LUMO")

        # 3. Empty-isosurface inline Auto-fit isovalue recovery button in #analysis-note
        p.locator("#iso-value").fill("5")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        note = p.locator("#analysis-note")
        expect(note).to_be_visible()
        fit_btn = note.get_by_role("button", name="Auto-fit isovalue")
        expect(fit_btn).to_be_visible()
        fit_btn.click()
        self.ready()
        expect(note).to_be_hidden()
        expect(p.locator("#iso-lock")).to_be_hidden()
        expect(p.locator("#reads")).to_contain_text("Å²")

        # 4. Diff-mode grid mismatch inline recovery buttons in #stage-note
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Water").click()
        self.ready()
        butadiene_id = p.evaluate(
            """() => [...document.getElementById("system-b").options].find(o => o.textContent === "1,3-Butadiene")?.value"""
        )
        self.assertIsNotNone(butadiene_id)
        self.mode("split")
        p.locator("#system-b").select_option(butadiene_id)
        self.ready()

        # Enter diff mode without interpolation -> grid mismatch error + two recovery buttons
        p.locator('[data-mode="diff"]').click()
        expect(p.locator("#busy")).to_be_hidden(timeout=30000)
        stage_note = p.locator("#stage-note")
        expect(stage_note).to_be_visible()
        expect(stage_note).to_contain_text("Grid mismatch")
        interp_btn = stage_note.get_by_role("button", name="Enable interpolation")
        compare_btn = stage_note.get_by_role("button", name="Switch to Compare")
        expect(interp_btn).to_be_visible()
        expect(compare_btn).to_be_visible()

        # Switch to Compare resolves blank stage in one click
        compare_btn.click()
        self.ready()
        expect(p.locator('[data-mode="split"]')).to_have_attribute("aria-pressed", "true")
        expect(stage_note).to_be_hidden()

        # Trigger diff mismatch again and click Enable interpolation -> resolves in one click
        p.locator('[data-mode="diff"]').click()
        expect(p.locator("#busy")).to_be_hidden(timeout=30000)
        expect(stage_note).to_be_visible()
        stage_note.get_by_role("button", name="Enable interpolation").click()
        self.ready()
        expect(p.locator("#interpolate")).to_be_checked()
        expect(stage_note).to_be_hidden()
        expect(p.locator("#reads")).to_contain_text("Positive")

    def test_mode_snapshots_system_b_role_map_auto_and_unified_exports(self):
        p = self.page
        p.locator("#resolution").select_option("40")
        self.ready()

        # Load Water and Formaldehyde so we can switch #system-b across molecules
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Water").click()
        self.ready()
        p.locator("#examples").click()
        p.locator("#dialog-body button").filter(has_text="Formaldehyde").click()
        self.ready()

        # Enter Split mode on Formaldehyde, select LUMO on Field A, and lock isovalue at 0.03
        self.mode("split")
        lumo_a = p.evaluate(
            """() => [...document.getElementById("field-a").options].find(o => o.textContent.startsWith("LUMO"))?.value"""
        )
        self.assertIsNotNone(lumo_a)
        p.locator("#field-a").select_option(lumo_a)
        self.ready()
        p.locator("#iso-value").fill("0.03")
        p.locator("#iso-value").dispatch_event("change")
        self.ready()
        expect(p.locator("#iso-lock")).to_be_visible()

        # Requirement 1: Switching #system-b to Water matches Field A's LUMO role and keeps locked 0.03 isovalue
        water_id = p.evaluate(
            """() => [...document.getElementById("system-b").options].find(o => o.textContent === "Water")?.value"""
        )
        self.assertIsNotNone(water_id)
        p.locator("#system-b").select_option(water_id)
        self.ready()
        expect(p.locator("#field-b option:checked")).to_contain_text("LUMO")
        expect(p.locator("#iso-value")).to_have_value("0.03")
        expect(p.locator("#iso-lock")).to_be_visible()

        saved_field_a = p.locator("#field-a").input_value()
        saved_system_b = p.locator("#system-b").input_value()
        saved_field_b = p.locator("#field-b").input_value()

        # Requirement 2 & 3: Enter Map mode, click Auto beside #map-limit, and verify symmetric scale fit
        self.mode("map")
        expect(p.locator("#field-a")).to_have_value("rho")
        expect(p.locator("#field-b")).to_have_value("esp")
        expect(p.locator("#map-auto")).to_be_visible()
        expect(p.locator("#map-auto")).to_have_text("Auto")
        p.locator("#map-auto").click()
        fitted_limit = float(p.locator("#map-limit").input_value())
        self.assertGreater(fitted_limit, 0)
        self.assertNotAlmostEqual(fitted_limit, 0.04, places=4)
        expect(p.locator("#legend")).to_contain_text(f"+{p.locator('#map-limit').input_value()}")

        # Leaving Map mode back to Split restores field-a, system-b, field-b, iso, and iso-lock
        self.mode("split")
        expect(p.locator("#field-a")).to_have_value(saved_field_a)
        expect(p.locator("#system-b")).to_have_value(saved_system_b)
        expect(p.locator("#field-b")).to_have_value(saved_field_b)
        expect(p.locator("#iso-value")).to_have_value("0.03")
        expect(p.locator("#iso-lock")).to_be_visible()

        # Requirement 5: Split mode Export menu exposes Field A and Field B CUBE and OBJ downloads
        p.locator("#export").click()
        expect(p.locator("#dialog-body button").filter(has_text="Field A")).to_have_count(1)
        expect(p.locator("#dialog-body button").filter(has_text="Field B")).to_have_count(1)
        expect(p.locator("#dialog-body button").filter(has_text="Surface A")).to_have_count(1)
        expect(p.locator("#dialog-body button").filter(has_text="Surface B")).to_have_count(1)
        with p.expect_download() as saving_a:
            p.locator("#dialog-body button").filter(has_text="Field A").click()
        cube_a = saving_a.value.path().read_text(encoding="utf-8")
        p.locator("#export").click()
        with p.expect_download() as saving_b:
            p.locator("#dialog-body button").filter(has_text="Field B").click()
        cube_b = saving_b.value.path().read_text(encoding="utf-8")
        self.assertIn("OUTER LOOP", cube_a[:260])
        self.assertIn("OUTER LOOP", cube_b[:260])
        self.assertNotEqual(cube_a, cube_b)

        p.locator("#export").click()
        with p.expect_download() as saving_obj_b:
            p.locator("#dialog-body button").filter(has_text="Surface B").click()
        obj_b = saving_obj_b.value.path().read_text(encoding="utf-8")
        self.assertIn("\nf ", obj_b)

        # Requirement 6: Saved Split PNG includes both panel headings (bold 15px) and legend/grid-info footer
        with p.expect_download() as saving_split_png:
            p.locator("#snapshot").click()
        split_png = saving_split_png.value.path().read_bytes()
        self.assertTrue(split_png.startswith(b"\x89PNG"))
        split_w = int.from_bytes(split_png[16:20], "big")
        split_h = int.from_bytes(split_png[20:24], "big")
        self.assertGreater(split_w, 400)
        self.assertGreater(split_h, 200)

        # Requirement 6: Saved Slice PNG is composited with header caption and footer scale (taller than raw #slice)
        self.mode("slice")
        raw_slice_h = p.evaluate("() => document.getElementById('slice').height")
        with p.expect_download() as saving_slice_png:
            p.locator("#snapshot").click()
        slice_png = saving_slice_png.value.path().read_bytes()
        self.assertTrue(slice_png.startswith(b"\x89PNG"))
        slice_h = int.from_bytes(slice_png[20:24], "big")
        self.assertEqual(slice_h, raw_slice_h + 56 + 38)

        # Guardrail: Removing snapshotted System B while in Map mode falls back safely on Map exit
        self.mode("split")
        self.mode("map")
        water_row = p.locator("#ledger tbody tr").filter(has_text="Water")
        water_row.locator(".row-remove").click()
        self.ready()
        self.mode("split")
        expect(p.locator("#field-a")).not_to_have_value("")
        expect(p.locator("#field-b")).not_to_have_value("")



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
            return route.fulfill(
                json=self.queue_payload
                if self.queue_payload is not None
                else {"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}
            )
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
        if path == "/api/studio/preflight":
            body = req.post_data_json or {}
            basis = body.get("basis", "6-31g*")
            rows = []
            for idx, m in enumerate(body.get("molecules", [])):
                smi = m.get("smiles", "")
                if smi == "CC(Cl)F":
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", f"Mol_{idx + 1}"),
                            "smiles": smi,
                            "canonical": smi,
                            "eligible": False,
                            "atoms": 8,
                            "electrons": 42,
                            "charge": 0,
                            "radical_electrons": 0,
                            "unspecified_stereo": 1,
                            "unsupported_elements": [],
                            "ao_count": 56,
                            "ao_by_basis": {"sto-3g": 23, "6-31g*": 56, "def2-svp": 68},
                            "reasons": ["unspecified_stereo"],
                            "error": None,
                        }
                    )
                elif smi == "CCCCCCCCCCCCCCCCCCCC":
                    ao_map = {"sto-3g": 180, "6-31g*": 420, "def2-svp": 460}
                    ao_count = ao_map.get(basis, 420)
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", f"Mol_{idx + 1}"),
                            "smiles": smi,
                            "canonical": smi,
                            "eligible": ao_count <= 400,
                            "atoms": 42,
                            "electrons": 150,
                            "charge": 0,
                            "radical_electrons": 0,
                            "unspecified_stereo": 0,
                            "unsupported_elements": [],
                            "ao_count": ao_count,
                            "ao_by_basis": ao_map,
                            "reasons": [] if ao_count <= 400 else ["ao_limit"],
                            "error": None,
                        }
                    )
                else:
                    ao_map = {"sto-3g": 7, "6-31g*": 18, "def2-svp": 24}
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", f"Mol_{idx + 1}"),
                            "smiles": smi,
                            "canonical": smi,
                            "eligible": True,
                            "atoms": 3,
                            "electrons": 10,
                            "charge": 0,
                            "radical_electrons": 0,
                            "unspecified_stereo": 0,
                            "unsupported_elements": [],
                            "ao_count": ao_map.get(basis, 18),
                            "ao_by_basis": ao_map,
                            "reasons": [],
                            "error": None,
                        }
                    )
            return route.fulfill(json={"basis": basis, "rows": rows})
        if path == "/api/quantum/status":
            self.status_calls += 1
            return route.fulfill(json={"configured": True})
        if path == "/api/quantum/calculate":
            self.submitted.append(req.post_data_json)
            return route.fulfill(status=202, json={"job_id": "water-" + str(len(self.submitted))})
        if path.startswith("/api/jobs/water-") and path.endswith("/cancel"):
            self.cancelled.append(path)
            return route.fulfill(json={"status": "cancelled"})
        if path.startswith("/api/jobs/water-"):
            if isinstance(self.job_status, dict):
                return route.fulfill(json=self.job_status)
            if self.job_status == "running":
                return route.fulfill(
                    json={
                        "status": "running",
                        "progress": {"phase": self.job_phase, "percent": 40},
                        "logs": list(self.job_logs),
                        "started_at": self.job_started_at,
                    }
                )
            if self.job_status == "cancelled":
                return route.fulfill(json={"status": "cancelled"})
            data = json.loads((STATIC / "wavelens/samples/water.json").read_bytes())
            return route.fulfill(json={"status": "done", "result": data})
        if path == "/api/inspect":
            return route.fulfill(json={"items": [], "inspected": 0, "total_received": 0})
        if path == "/api/history":
            records = list(self.history_records)
            by_status = {}
            by_kind = {}
            for rec in records:
                by_status[rec.get("status", "done")] = by_status.get(rec.get("status", "done"), 0) + 1
                by_kind[rec.get("kind", "quantum")] = by_kind.get(rec.get("kind", "quantum"), 0) + 1
            return route.fulfill(
                json={
                    "records": records,
                    "total": len(records),
                    "offset": 0,
                    "limit": 50,
                    "stats": {
                        "total": len(records),
                        "by_status": by_status,
                        "by_kind": by_kind,
                        "total_runtime_sec": sum(rec.get("duration_sec", 0) for rec in records),
                    },
                }
            )
        if path.startswith("/api/history/") and path.endswith("/result"):
            job_id = path.split("/")[3]
            if job_id in self.history_results:
                return route.fulfill(json=self.history_results[job_id])
        if path.startswith("/api/history/"):
            job_id = path.split("/")[3]
            for rec in self.history_records:
                if rec.get("job_id") == job_id:
                    return route.fulfill(json=rec)
        if path in {"/api/libraries", "/api/presets", "/api/preflight"}:
            return route.fulfill(json={})
        self.issues.append(path)
        return route.abort()

    def setUp(self):
        super().setUp()
        self.submitted = []
        self.cancelled = []
        self.job_status = "done"
        self.job_phase = "scf"
        self.job_logs = []
        self.job_started_at = None
        self.queue_payload = None
        self.history_records = []
        self.history_results = {}
        self.status_calls = 0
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
        # Batch modal defaults to PBE0 and 6-31g* via accessible <label> wrappers
        expect(wl.locator("#dialog").get_by_label("Method")).to_have_value("PBE0")
        expect(wl.locator("#dialog").get_by_label("Basis")).to_have_value("6-31g*")
        expect(wl.locator("#dialog-body")).to_contain_text("Ready")
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").click(timeout=60000)
        self.assertEqual(len(self.submitted), 1)
        expect(st.locator("#axis-y")).to_have_value("qm_gap")
        expect(st.locator("#plot [data-index]")).to_have_count(2)
        with self.page.expect_download() as event:
            st.locator("#download").click()
        with event.value.path().open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["qm_gap"], rows[1]["qm_gap"])
        self.assertAlmostEqual(float(rows[0]["qm_gap"]), 10.6413, places=4)

    def test_keyboard_focus_preserved_for_async_calculate_and_cancel(self):
        st, wl = self.studio, self.lens
        st.locator("#view").click()
        st.get_by_role("button", name="Use this conformer in WaveLens").click()
        run = wl.get_by_role("button", name="Run PySCF")
        expect(run).to_be_enabled(timeout=60000)

        frame = self.page.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)

        # Install a controllable fetch gate inside WaveLens to verify in-flight aria-disabled focus & dedupe.
        frame.evaluate(
            """() => {
                const orig = window.fetch.bind(window);
                window.__gate = {
                    counts: { conformers: 0, calculate: 0, cancel: 0 },
                    pending: {},
                    failNextCalculate: false,
                    pause(kind) {
                        let release;
                        const promise = new Promise((r) => { release = r; });
                        this.pending[kind] = { promise, release };
                    },
                    release(kind) {
                        this.pending[kind]?.release();
                        delete this.pending[kind];
                    },
                };
                window.fetch = async (url, opts) => {
                    const s = String(url);
                    if (s.includes("/api/studio/conformers")) {
                        window.__gate.counts.conformers++;
                        if (window.__gate.pending.conformers) await window.__gate.pending.conformers.promise;
                    } else if (s.includes("/api/quantum/calculate")) {
                        window.__gate.counts.calculate++;
                        if (window.__gate.pending.calculate) await window.__gate.pending.calculate.promise;
                        if (window.__gate.failNextCalculate) {
                            window.__gate.failNextCalculate = false;
                            throw new Error("Simulated PySCF failure");
                        }
                    } else if (s.includes("/cancel")) {
                        window.__gate.counts.cancel++;
                        if (window.__gate.pending.cancel) await window.__gate.pending.cancel.promise;
                    }
                    return orig(url, opts);
                };
            }"""
        )

        # 1. Build conformers keeps focus during in-flight request, blocks duplicates, and retains focus after.
        embed = wl.get_by_role("button", name="Build conformers")
        frame.evaluate("() => window.__gate.pause('conformers')")
        embed.focus()
        self.page.keyboard.press("Enter")
        expect(embed).to_have_attribute("aria-disabled", "true")
        self.assertTrue(frame.evaluate("() => document.activeElement?.textContent === 'Build conformers'"))
        self.page.keyboard.press("Enter")
        self.assertEqual(frame.evaluate("() => window.__gate.counts.conformers"), 1)
        frame.evaluate("() => window.__gate.release('conformers')")
        expect(embed).not_to_have_attribute("aria-disabled", "true")
        self.assertTrue(frame.evaluate("() => document.activeElement?.textContent === 'Build conformers'"))

        # 2. Run PySCF keeps focus during in-flight request, blocks duplicates, and retains focus on error.
        frame.evaluate("() => { window.__gate.failNextCalculate = true; window.__gate.pause('calculate'); }")
        run.focus()
        self.page.keyboard.press("Enter")
        expect(run).to_have_attribute("aria-disabled", "true")
        self.assertTrue(frame.evaluate("() => document.activeElement?.textContent === 'Run PySCF'"))
        self.page.keyboard.press("Enter")
        self.assertEqual(frame.evaluate("() => window.__gate.counts.calculate"), 1)
        frame.evaluate("() => window.__gate.release('calculate')")
        expect(run).not_to_have_attribute("aria-disabled", "true")
        expect(wl.locator("#dialog-body .error")).to_contain_text("Simulated PySCF failure")
        self.assertTrue(frame.evaluate("() => document.activeElement?.textContent === 'Run PySCF'"))

        # 3. Submitting a running PySCF job and cancelling via #cancel-job uses aria-disabled then falls back to #compute.
        self.job_status = "running"
        run.focus()
        self.page.keyboard.press("Enter")
        cancel_btn = wl.locator("#cancel-job")
        expect(cancel_btn).to_be_visible()
        frame.evaluate("() => window.__gate.pause('cancel')")
        cancel_btn.focus()
        self.page.keyboard.press("Enter")
        expect(cancel_btn).to_have_attribute("aria-disabled", "true")
        self.assertEqual(frame.evaluate("() => document.activeElement?.id"), "cancel-job")
        self.page.keyboard.press("Enter")
        self.assertEqual(frame.evaluate("() => window.__gate.counts.cancel"), 1)
        self.job_status = "cancelled"
        frame.evaluate("() => window.__gate.release('cancel')")
        expect(wl.locator("#job")).to_be_hidden(timeout=15000)
        self.assertEqual(frame.evaluate("() => document.activeElement?.id"), "compute")

    def test_embedded_shortcuts_and_manual_stage_contrast(self):
        p, st, wl = self.page, self.studio, self.lens
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        # Ctrl+K inside WaveLens opens the parent command palette.
        wl.locator("#canvas-a").focus()
        p.keyboard.press("Control+k")
        expect(p.locator("#command-palette")).to_be_visible()
        p.keyboard.press("Escape")
        expect(p.locator("#command-palette")).to_be_hidden()

        # Alt+/ inside WaveLens toggles the parent shortcut help popover.
        wl.locator("#canvas-a").focus()
        p.keyboard.press("Alt+/")
        expect(p.locator("#shortcut-popover")).to_be_visible()
        wl.locator("#canvas-a").focus()
        p.keyboard.press("Alt+/")
        expect(p.locator("#shortcut-popover")).to_be_hidden()

        # Text-input and modifier guards prevent unintended forwarding.
        wl.locator("#iso-value").focus()
        p.keyboard.press("Alt+/")
        expect(p.locator("#shortcut-popover")).to_be_hidden()
        p.keyboard.press("Alt+1")
        expect(p.locator("#tab-btn-wavelens")).to_have_attribute("aria-selected", "true")
        wl.locator("#canvas-a").focus()
        p.keyboard.press("Control+Alt+1")
        expect(p.locator("#tab-btn-wavelens")).to_have_attribute("aria-selected", "true")

        # Dialog-open guard suppresses forwarding while #dialog is open.
        wl.locator("#help").click()
        expect(wl.locator("#dialog")).to_be_visible()
        p.keyboard.press("Control+k")
        expect(p.locator("#command-palette")).to_be_hidden()
        p.keyboard.press("Alt+1")
        expect(p.locator("#tab-btn-wavelens")).to_have_attribute("aria-selected", "true")
        wl.locator("#dismiss").click()
        expect(wl.locator("#dialog")).to_be_hidden()

        # 2D slice initially matches light paper stage and redraws on workspace theme toggles.
        slice_red = "(el) => Array.from(el.getContext('2d').getImageData(12, 12, 1, 1).data)[0]"
        wl.locator('[data-mode="slice"]').click()
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        expect(wl.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        self.assertGreater(wl.locator("#slice").evaluate(slice_red), 220)
        p.locator("#btn-theme-toggle").click()
        expect(wl.locator("html")).to_have_attribute("data-theme", "dark")
        expect(wl.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
        self.assertLess(wl.locator("#slice").evaluate(slice_red), 50)
        p.locator("#btn-theme-toggle").click()
        expect(wl.locator("html")).to_have_attribute("data-theme", "light")
        expect(wl.locator("#stage")).to_have_class(re.compile(r"\bpaper\b"))
        self.assertGreater(wl.locator("#slice").evaluate(slice_red), 220)

        # Manual #background contrast in 3D mode persists across parent #btn-theme-toggle clicks.
        wl.locator('[data-mode="single"]').click()
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        wl.locator("#background").click()
        expect(wl.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
        expect(wl.locator("#background")).to_have_attribute("aria-pressed", "false")
        p.locator("#btn-theme-toggle").click()
        expect(wl.locator("html")).to_have_attribute("data-theme", "dark")
        p.locator("#btn-theme-toggle").click()
        expect(wl.locator("html")).to_have_attribute("data-theme", "light")
        expect(wl.locator("#stage")).not_to_have_class(re.compile(r"\bpaper\b"))
        wl.locator('[data-mode="slice"]').click()
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        self.assertLess(wl.locator("#slice").evaluate(slice_red), 50)

        # Guarded Alt+1 switches back to the Encode tab.
        wl.locator("#slice").focus()
        p.keyboard.press("Alt+1")
        expect(p.locator("#tab-btn-encode")).to_have_attribute("aria-selected", "true")

    def test_cached_status_no_flash_and_pyscf_advisor_limits(self):
        st, wl = self.studio, self.lens
        st.locator("#view").click()
        st.get_by_role("button", name="Use this conformer in WaveLens").click()
        run = wl.get_by_role("button", name="Run PySCF")
        expect(run).to_be_enabled(timeout=60000)
        for label_text in ("Engine", "Name", "SMILES", "Conformer", "XYZ · Å", "Method", "Basis", "Charge", "Multiplicity"):
            expect(wl.locator("#dialog-body").get_by_label(label_text)).to_be_visible()
        self.assertEqual(self.status_calls, 1)
        # Re-opening single-point dialog reuses cached quantum/status without extra request or unavailable flash
        wl.locator("#dismiss").click()
        wl.locator("#compute").click()
        expect(run).to_be_enabled()
        expect(wl.locator("#dialog-body")).not_to_contain_text("PySCF unavailable")
        self.assertEqual(self.status_calls, 1)
        # Element above Ar (Br) disables PySCF submission
        wl.locator("#dialog textarea").fill("2\nHBr\nBr 0 0 0\nH 1.4 0 0\n")
        expect(run).to_be_disabled()
        expect(wl.locator("#calc-advisor")).to_contain_text("H–Ar")
        # >48 atoms disables PySCF submission
        lines = ["50", "H50"] + [f"H {i * 1.0:.2f} 0 0" for i in range(50)]
        wl.locator("#dialog textarea").fill("\n".join(lines) + "\n")
        expect(run).to_be_disabled()
        expect(wl.locator("#calc-advisor")).to_contain_text("48")
        wl.locator("#dismiss").click()

    def test_batch_preflight_skips_flagged_rows_and_inline_cleanup_unblocks_capacity(self):
        p, st, wl = self.page, self.studio, self.lens
        # Close initial studio and open with a mixed valid + flagged batch (1 valid + 1 unspecified stereo)
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        self.draft.fill("Water,O\nChiral,CC(Cl)F")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows")).to_contain_text("Chiral")
        expect(st.locator("#rows tr")).to_have_count(2)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        expect(wl.locator("#dialog-body")).to_contain_text("Ready")
        expect(wl.locator("#dialog-body")).to_contain_text("Skip")
        expect(wl.locator("#dialog-body")).to_contain_text("Unspecified stereochemistry")
        expect(wl.locator("#dialog-body .scroll")).to_have_attribute("tabindex", "0")
        expect(wl.locator("#dialog-body .scroll")).to_have_attribute("role", "region")
        expect(wl.locator("#dialog-body table caption.sr-only")).to_have_text("Batch preflight status")
        expect(wl.locator('#dialog-body table th[scope="col"]')).to_have_count(5)
        # Launch runs only the 1 eligible row
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").wait_for(state="visible", timeout=60000)
        expect(wl.locator("#batch-status .scroll")).to_have_attribute("tabindex", "0")
        expect(wl.locator("#batch-status .scroll")).to_have_attribute("role", "region")
        expect(wl.locator("#batch-status table caption.sr-only")).to_have_text("Batch calculation row results")
        expect(wl.locator('#batch-status table th[scope="col"]')).to_have_count(4)
        wl.locator("#plot-in-studio").click()
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(self.submitted[0]["smiles"], "O")

        # Now load 5 examples into WaveLens (total 6) and open a 12-row batch (6 + 12 = 18 > 16)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-wavelens").click()
        wl.locator("#examples").click()
        wl.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(wl.locator("#total")).to_have_text("· 6", timeout=30000)
        # Switch back to Encode -> Studio with 12 unique valid SMILES
        p.locator("#tab-btn-encode").click()
        twelve = "\n".join(f"M{i},{'C' * (i + 1)}" for i in range(12))
        self.draft.fill(twelve)
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(12)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        # Capacity exceeded -> Start batch is disabled and inline Clear inactive datasets button is visible
        expect(wl.locator("#clear-inactive-batch")).to_be_visible(timeout=60000)
        expect(wl.locator("#start-batch")).to_be_disabled()
        wl.locator("#clear-inactive-batch").click()
        # After clearing inactive datasets (leaving 1 active + 12 batch = 13 <= 16), Start batch is enabled!
        expect(wl.locator("#start-batch")).to_be_enabled()
        expect(wl.locator("#total")).to_have_text("· 1")
        wl.locator("#dismiss").click()

    def test_advisor_batch_inplace_and_embedded_focus_helpers(self):
        p, st, wl = self.page, self.studio, self.lens
        frame = None

        # 1. Open single-point dialog and verify #calc-advisor has no role="status" and action buttons restore focus.
        st.locator("#view").click()
        st.get_by_role("button", name="Use this conformer in WaveLens").click()
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        frame = self.page.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)
        self.assertNotIn(wl.locator("#calc-advisor").get_attribute("role"), ("status", "alert"))

        # Switch to Browser RHF on an 8-carbon chain (40 STO-3G AOs > 36) -> "Switch to Desktop PySCF" button appears.
        engine_sel = wl.locator('#dialog select[aria-label="Engine"]')
        basis_sel = wl.locator('#dialog select[aria-label="Basis"]')
        engine_sel.select_option("browser")
        c8_xyz = "\n".join(["8", "C8"] + [f"C {i * 1.5:.2f} 0 0" for i in range(8)]) + "\n"
        wl.locator("#dialog textarea").fill(c8_xyz)
        switch_btn = wl.locator("#calc-advisor button").filter(has_text="Switch to Desktop PySCF")
        expect(switch_btn).to_be_visible()
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("Desktop PySCF")
        switch_btn.focus()
        p.keyboard.press("Enter")
        expect(engine_sel).to_have_value("local")
        active_engine = frame.evaluate("() => ({ tag: document.activeElement?.tagName, label: document.activeElement?.getAttribute('aria-label') })")
        self.assertEqual(active_engine["tag"], "SELECT", active_engine)
        self.assertEqual(active_engine["label"], "Engine", active_engine)

        # 30 boron atoms (150 e <= 160) at 6-31g* exceeds 400 AOs (420 > 400) -> "Use sto-3g" button appears.
        b30_xyz = "\n".join(["30", "B30"] + [f"B {i * 1.5:.2f} 0 0" for i in range(30)]) + "\n"
        wl.locator("#dialog textarea").fill(b30_xyz)
        use_sto_btn = wl.locator("#calc-advisor button").filter(has_text="Use sto-3g")
        expect(use_sto_btn).to_be_visible()
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("sto-3g")
        use_sto_btn.focus()
        p.keyboard.press("Enter")
        expect(basis_sel).to_have_value("sto-3g")
        active_basis = frame.evaluate("() => ({ tag: document.activeElement?.tagName, label: document.activeElement?.getAttribute('aria-label') })")
        self.assertEqual(active_basis["tag"], "SELECT", active_basis)
        self.assertEqual(active_basis["label"], "Basis", active_basis)
        wl.locator("#dismiss").click()
        expect(wl.locator("#wl-dialog-status-announcer")).to_have_text("")
        expect(wl.locator("#wl-dialog-alert-announcer")).to_have_text("")

        # 2. Batch preflight: #batch-hint has no role="status", and #clear-inactive-batch restores focus to #start-batch.
        wl.locator("#examples").click()
        wl.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(wl.locator("#total")).to_have_text("· 5", timeout=30000)
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#sv-conformers").press("Escape")
        expect(st.locator("#sv-conformers")).to_have_count(0)
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-encode").click()
        twelve = "\n".join(f"M{i},{'C' * (i + 1)}" for i in range(12))
        self.draft.fill(twelve)
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(12)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        clear_btn = wl.locator("#clear-inactive-batch")
        expect(clear_btn).to_be_visible(timeout=60000)
        self.assertNotIn(wl.locator("#batch-hint").get_attribute("role"), ("status", "alert"))
        clear_btn.focus()
        p.keyboard.press("Enter")
        expect(wl.locator("#start-batch")).to_be_enabled()
        active_after_clear = frame.evaluate("() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id })")
        self.assertEqual(active_after_clear["id"], "start-batch", active_after_clear)
        wl.locator("#dismiss").click()
        expect(wl.locator("#wl-dialog-status-announcer")).to_have_text("")

        # 2b. Batch review with ready rows + smaller-basis warning writes ONE combined announcement to #wl-dialog-status-announcer.
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-encode").click()
        self.draft.fill("Water,O\nLargeChain,CCCCCCCCCCCCCCCCCCCC")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        # The previous advisor action saved sto-3g. Choose the larger basis to exercise the AO warning.
        batch_basis = wl.locator("#dialog").get_by_role("combobox", name="Basis", exact=True)
        expect(batch_basis).to_have_value("sto-3g")
        batch_basis.select_option("6-31g*")
        use_basis_btn = wl.locator("#batch-use-basis")
        expect(use_basis_btn).to_be_visible(timeout=60000)
        expect(wl.locator("#start-batch")).to_be_enabled()
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("1 ready, 1 skipped")
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("400 AOs")
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("sto-3g")
        use_basis_btn.click()
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("2 ready")
        wl.locator("#dismiss").click()
        expect(wl.locator("#wl-dialog-status-announcer")).to_have_text("")

        # 3. Batch run updates #batch-status in place without collapsing <details> or dropping focus,
        #    and wl-settings removing #plot-in-studio + Dismiss button both restore focus cleanly.
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-encode").click()
        self.draft.fill("Water,O\nMethane,C")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        # Gate the second job poll so we can open <details> and focus <summary> mid-batch.
        frame.evaluate(
            """() => {
                const orig = window.fetch.bind(window);
                let jobPolls = 0;
                let releaseSecond;
                window.__batchSecondPoll = new Promise((r) => { releaseSecond = r; });
                window.__releaseBatchSecond = () => releaseSecond();
                window.fetch = async (url, opts) => {
                    const s = String(url);
                    if (s.includes("/api/jobs/")) {
                        jobPolls++;
                        if (jobPolls === 2) await window.__batchSecondPoll;
                    }
                    return orig(url, opts);
                };
            }"""
        )
        wl.locator("#start-batch").click()
        summary_el = wl.locator("#batch-status details summary")
        expect(summary_el).to_be_visible(timeout=15000)
        summary_el.click()
        summary_el.focus()
        self.assertTrue(frame.evaluate("() => document.querySelector('#batch-status details').open"))
        self.assertEqual(frame.evaluate("() => document.activeElement?.tagName"), "SUMMARY")

        # Release the second row; batch completes and updates #batch-status in place.
        frame.evaluate("() => window.__releaseBatchSecond()")
        plot_btn = wl.locator("#plot-in-studio")
        expect(plot_btn).to_be_visible(timeout=60000)
        expect(wl.locator("#wl-status-announcer")).to_contain_text("Batch complete")
        self.assertTrue(frame.evaluate("() => document.querySelector('#batch-status details').open"))
        self.assertEqual(frame.evaluate("() => document.activeElement?.tagName"), "SUMMARY")

        # Focusing #back-studio and receiving wl-settings { studioParked: false } hides it without dropping to BODY.
        back_btn = wl.locator("#back-studio")
        back_btn.focus()
        self.assertEqual(frame.evaluate("() => document.activeElement?.id"), "back-studio")
        p.evaluate(
            """() => {
                const f = document.getElementById("wavelens-frame");
                f.contentWindow.postMessage({ kind: "wl-settings", studioParked: false }, location.origin);
            }"""
        )
        expect(back_btn).to_be_hidden()
        expect(plot_btn).to_be_visible()
        active_after_hide = frame.evaluate("() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id })")
        self.assertNotEqual(active_after_hide["tag"], "BODY", active_after_hide)
        self.assertEqual(active_after_hide["id"], "system", active_after_hide)

        # Pressing Enter on #batch-status Dismiss hides #batch-status and restores focus (never BODY).
        dismiss_batch = wl.locator("#batch-status button").filter(has_text="Dismiss")
        dismiss_batch.focus()
        p.keyboard.press("Enter")
        expect(wl.locator("#batch-status")).to_be_hidden()
        active_after_dismiss = frame.evaluate("() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id })")
        self.assertNotEqual(active_after_dismiss["tag"], "BODY", active_after_dismiss)
        self.assertEqual(active_after_dismiss["id"], "system", active_after_dismiss)

    def test_localized_iframe_title_and_modal_select_labels(self):
        p, st, wl = self.page, self.studio, self.lens
        # Host #wavelens-frame starts with English title in ?lang=en mode.
        expect(p.locator("#wavelens-frame")).to_have_attribute("title", "ZAO WaveLens · Wavefunction Analysis")

        # Open batch modal in English mode: Method and Basis compute names from <label>, not aria-label.
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        en_method = wl.locator("#dialog").get_by_label("Method")
        en_basis = wl.locator("#dialog").get_by_label("Basis")
        expect(en_method).to_have_value("PBE0")
        expect(en_basis).to_have_value("6-31g*")
        self.assertIsNone(en_method.get_attribute("aria-label"))
        self.assertIsNone(en_basis.get_attribute("aria-label"))

        # Run batch so #batch-send becomes available, then inspect regression targets dialog in English.
        wl.locator("#start-batch").click()
        expect(wl.locator("#plot-in-studio")).to_be_visible(timeout=60000)
        expect(wl.locator("#batch-send")).to_be_visible()
        wl.locator("#batch-send").click()
        expect(wl.locator('#dialog select[aria-label="Target"]')).to_be_visible()
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_be_visible()
        wl.locator("#dismiss").click()

        # Toggle host language to Chinese: #wavelens-frame title and embedded WaveLens controls switch to zh-CN.
        p.locator("#btn-lang-toggle").click()
        expect(p.locator("html")).to_have_attribute("lang", "zh-CN")
        expect(p.locator("#wavelens-frame")).to_have_attribute("title", "ZAO WaveLens · 波函数分析")
        expect(wl.locator("html")).to_have_attribute("lang", "zh-CN")
        expect(wl.locator("#canvas-a")).to_have_attribute("aria-label", "三维视图 A")
        expect(wl.locator("#slice")).to_have_attribute("aria-label", "场切片，方向键移动探针")
        expect(wl.locator("#help")).to_have_attribute("aria-label", "使用说明")
        expect(wl.locator("#help")).to_have_attribute("title", "使用说明")

        # Open regression targets dialog in Chinese mode: selects expose localized aria-labels.
        wl.locator("#batch-send").click()
        expect(wl.locator('#dialog select[aria-label="目标性质"]')).to_be_visible()
        expect(wl.locator('#dialog select[aria-label="计算方法"]')).to_be_visible()
        wl.locator("#dismiss").click()

        # Re-open batch dialog from Studio in Chinese mode: selects compute names "方法" and "基组" from <label>.
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        zh_method = wl.locator("#dialog").get_by_label("方法")
        zh_basis = wl.locator("#dialog").get_by_label("基组")
        expect(zh_method).to_have_value("PBE0")
        expect(zh_basis).to_have_value("6-31g*")
        self.assertIsNone(zh_method.get_attribute("aria-label"))
        self.assertIsNone(zh_basis.get_attribute("aria-label"))
        wl.locator("#dismiss").click()

    def test_silent_batch_ingestion_and_inspect_action(self):
        p, st, wl = self.page, self.studio, self.lens
        # Open WaveLens first and wait for initial 1,3-Butadiene render to complete
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        expect(wl.locator("#system option:checked")).to_have_text("1,3-Butadiene")

        # Instrument WaveLens worker posts to count renders triggered during batch ingestion
        frame = p.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)
        frame.evaluate(
            """() => {
                window.__batchRenderCount = 0;
                const origPost = Worker.prototype.postMessage;
                Worker.prototype.postMessage = function(msg, ...rest) {
                    if (msg && msg.op === "render") window.__batchRenderCount++;
                    return origPost.call(this, msg, ...rest);
                };
            }"""
        )

        # Send a 2-molecule batch from Studio to WaveLens
        p.locator("#tab-btn-encode").click()
        self.draft.fill("WaterA,O\nWaterB,CO")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        frame.evaluate("() => { window.__batchRenderCount = 0; }")
        wl.locator("#start-batch").click()
        expect(wl.locator("#plot-in-studio")).to_be_visible(timeout=60000)

        # Batch ingestion does zero intermediate 3D renders, then auto-focuses the first finished dataset once complete
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        expect(wl.locator("#system option:checked")).to_have_text("Water")
        self.assertEqual(frame.evaluate("() => window.__batchRenderCount"), 1)
        # Comparison table and system selector gained both batch molecules immediately
        expect(wl.locator("#total")).to_have_text("· 3")
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(2)

        # Clicking Inspect in #batch-status jumps to a finished batch molecule on demand
        wl.locator("#batch-status .batch-inspect").last.click()
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        expect(wl.locator("#system option:checked")).to_have_text("Water")
        self.assertGreaterEqual(frame.evaluate("() => window.__batchRenderCount"), 2)

    def test_calc_prefs_smiles_ux_advisor_fixes_batch_esp_and_map_guidance(self):
        p, st, wl = self.page, self.studio, self.lens
        # Open WaveLens tab directly
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        frame = p.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)

        # 1. Open single-point dialog, change method, basis, engine, and esp, then verify persistence after reload
        wl.locator("#compute").click()
        run = wl.get_by_role("button", name="Run PySCF")
        expect(run).to_be_enabled(timeout=60000)
        wl.locator('#dialog select[aria-label="Method"]').select_option("B3LYP")
        wl.locator('#dialog select[aria-label="Basis"]').select_option("def2-svp")
        wl.locator('#dialog input[type="checkbox"]').check()
        wl.locator("#dismiss").click()

        # Reload host page and reopen WaveLens dialog -> exact settings restored
        p.reload()
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        wl.locator("#compute").click()
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value("B3LYP")
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value("def2-svp")
        expect(wl.locator('#dialog select[aria-label="Engine"]')).to_have_value("local")
        expect(wl.locator('#dialog input[type="checkbox"]')).to_be_checked()

        # 2. Custom molecule name survives SMILES edit, and pressing Enter builds conformers
        name_input = wl.locator('#dialog input[aria-label="Name"]')
        smiles_input = wl.locator('#dialog input[aria-label="SMILES"]')
        name_input.fill("My Custom Water")
        smiles_input.fill("O")
        expect(name_input).to_have_value("My Custom Water")
        smiles_input.press("Enter")
        expect(wl.locator('#dialog select[aria-label="Conformer"]')).to_be_visible(timeout=30000)
        expect(name_input).to_have_value("My Custom Water")
        expect(wl.locator("#dialog textarea")).to_have_value(re.compile("My Custom Water"))

        # 3. Advisor quick fix for spin_mismatch (OH radical: 9 e-, M=1 -> Set M = 2)
        wl.locator("#dialog textarea").fill("2\nOH\nO 0 0 0\nH 0.97 0 0\n")
        mult_sel = wl.locator('#dialog select[aria-label="Multiplicity"]')
        mult_sel.select_option("1")
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_disabled()
        fix_mult = wl.locator("#calc-advisor button").filter(has_text="Set M = 2")
        expect(fix_mult).to_be_visible()
        expect(wl.locator("#calc-advisor")).not_to_contain_text("ORCA")
        fix_mult.click()
        expect(mult_sel).to_have_value("2")
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled()
        active_mult = p.frame(name=None, url=re.compile(r"/static/wavelens\.html")).evaluate(
            "() => document.activeElement?.getAttribute('aria-label')"
        )
        self.assertEqual(active_mult, "Multiplicity")

        # 4. Advisor quick fix for no_virtual_orbitals (He on sto-3g -> Use 6-31g*)
        basis_sel = wl.locator('#dialog select[aria-label="Basis"]')
        basis_sel.select_option("sto-3g")
        mult_sel.select_option("1")
        wl.locator("#dialog textarea").fill("1\nHelium\nHe 0 0 0\n")
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_disabled()
        fix_basis = wl.locator("#calc-advisor button").filter(has_text="Use 6-31g*")
        expect(fix_basis).to_be_visible()
        expect(wl.locator("#calc-advisor")).not_to_contain_text("ORCA")
        fix_basis.click()
        expect(basis_sel).to_have_value("6-31g*")
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled()
        active_basis = p.frame(name=None, url=re.compile(r"/static/wavelens\.html")).evaluate(
            "() => document.activeElement?.getAttribute('aria-label')"
        )
        self.assertEqual(active_basis, "Basis")
        expect(wl.locator("#wl-dialog-status-announcer")).to_contain_text("6-31g*")
        wl.locator("#dismiss").click()

        # 5. Batch review restores persisted method, basis, esp and sends esp in quantum/calculate payload
        p.locator("#tab-btn-encode").click()
        self.draft.fill("WaterBatch,O")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(1)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        expect(wl.locator("#dialog").get_by_label("Method")).to_have_value("B3LYP")
        expect(wl.locator("#dialog").get_by_label("Basis")).to_have_value("6-31g*")
        expect(wl.locator("#batch-esp")).to_be_checked()
        wl.locator("#start-batch").click()
        expect(wl.locator("#plot-in-studio")).to_be_visible(timeout=60000)
        self.assertEqual(len(self.submitted), 1)
        self.assertIs(self.submitted[0].get("esp"), True)
        self.assertEqual(self.submitted[0].get("method"), "B3LYP")
        self.assertEqual(self.submitted[0].get("basis"), "6-31g*")

        # 6. Map mode on an ESP-less dataset shows notice without overwriting field-a/field-b and opens ESP-checked dialog
        wl.locator("#files").set_input_files(
            {
                "name": "no_esp_water.xyz",
                "mimeType": "text/plain",
                "buffer": b"3\nWater\nO 0 0 0\nH -.75695 .58588 0\nH .75695 .58588 0\n",
            }
        )
        expect(wl.locator("#system option:checked")).to_have_text("no_esp_water.xyz")
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        # Run a quick browser RHF (which produces orbitals without ESP)
        wl.locator("#compute").click()
        wl.locator('#dialog select[aria-label="Engine"]').select_option("browser")
        wl.get_by_role("button", name="Run in browser").click()
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("RHF"), timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        # Uncheck saved ESP preference first so we prove Map's "Compute with ESP" forces it checked
        wl.locator("#compute").click()
        wl.locator('#dialog select[aria-label="Engine"]').select_option("local")
        wl.locator('#dialog input[type="checkbox"]').uncheck()
        wl.locator("#dismiss").click()

        before_a = wl.locator("#field-a").input_value()
        before_b = wl.locator("#field-b").input_value()
        wl.locator('[data-mode="map"]').click()
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        expect(wl.locator("#map-esp-notice")).to_be_visible()
        expect(wl.locator("#map-esp-notice")).to_contain_text("no ESP grid")
        # User's field-a and field-b choices were not overwritten
        expect(wl.locator("#field-a")).to_have_value(before_a)
        expect(wl.locator("#field-b")).to_have_value(before_b)

        # Clicking Compute with ESP opens dialog with active molecule pre-filled, ESP checked, and dataset method/basis
        wl.locator("#map-compute-esp").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator('#dialog select[aria-label="Engine"]')).to_have_value("local")
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value("HF")
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value("sto-3g")
        expect(wl.locator('#dialog input[type="checkbox"]')).to_be_checked()
        expect(wl.locator("#dialog textarea")).to_have_value(re.compile(r"O\s+"))
        wl.locator("#dismiss").click()

    def test_quantum_history_replay_live_logs_and_acknowledged_reopen(self):
        p, st, wl = self.page, self.studio, self.lens
        # Close Studio modal opened in setUp so we can interact with History and Queue directly.
        st.locator("#close").click()
        expect(p.locator("#studio-dialog")).to_be_hidden()

        water_result = json.loads((STATIC / "wavelens/samples/water.json").read_bytes())
        saved_atoms = [
            ["O", 0.0, 0.0, 0.1173],
            ["H", 0.0, 0.7572, -0.4692],
            ["H", 0.0, -0.7572, -0.4692],
        ]
        replay_payload = {
            "name": "SavedWater",
            "smiles": "O",
            "geometry": "Saved XYZ · Å",
            "atoms": saved_atoms,
            "charge": 0,
            "multiplicity": 1,
            "method": "B3LYP",
            "basis": "def2-svp",
            "esp": True,
        }
        self.history_records = [
            {
                "job_id": "q-saved-1",
                "kind": "quantum",
                "status": "done",
                "engine": "PySCF",
                "finished_text": "2026-12-19 10:00:00",
                "duration_sec": 3.4,
                "params": {"method": "B3LYP", "basis": "def2-svp", "charge": 0, "multiplicity": 1, "esp": True},
                "summary": {"method": "B3LYP/def2-svp"},
                "outputs": [],
                "has_replay": True,
                "replay": replay_payload,
            },
            {
                "job_id": "q-legacy-1",
                "kind": "quantum",
                "status": "done",
                "engine": "PySCF",
                "finished_text": "2026-12-18 09:00:00",
                "duration_sec": 1.2,
                "params": {"method": "HF", "basis": "sto-3g"},
                "summary": {"method": "HF/sto-3g"},
                "outputs": [],
                "has_replay": False,
            },
        ]
        self.history_results = {
            "q-saved-1": {"kind": "quantum", "result": water_result, "missing_files": []},
            "q-legacy-1": {"kind": "quantum", "result": water_result, "missing_files": []},
        }

        # 1. History renders Load parameters & Re-run only for records with has_replay: true.
        p.locator("#tab-btn-history").click()
        saved_item = p.locator('.history-item[data-id="q-saved-1"]')
        legacy_item = p.locator('.history-item[data-id="q-legacy-1"]')
        expect(saved_item).to_be_visible()
        expect(legacy_item).to_be_visible()
        saved_item.locator("summary").click()
        legacy_item.locator("summary").click()
        expect(saved_item.locator('[data-replay-load="q-saved-1"]')).to_be_visible()
        expect(saved_item.locator('[data-replay-run="q-saved-1"]')).to_be_visible()
        expect(legacy_item.locator('[data-replay-load="q-legacy-1"]')).to_have_count(0)
        expect(legacy_item.locator('[data-replay-run="q-legacy-1"]')).to_have_count(0)

        # 2. Load parameters opens WaveLens Calculate modal with exact saved coordinates and parameters.
        saved_item.locator('[data-replay-load="q-saved-1"]').click()
        expect(p.locator("#panel-wavelens")).to_have_class(re.compile(r"\bactive\b"))
        expect(wl.locator("#dialog")).to_be_visible(timeout=30000)
        expect(wl.locator('#dialog select[aria-label="Engine"]')).to_have_value("local")
        expect(wl.locator('#dialog input[aria-label="Name"]')).to_have_value("SavedWater")
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value("B3LYP")
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value("def2-svp")
        expect(wl.locator('#dialog select[aria-label="Charge"]')).to_have_value("0")
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("1")
        expect(wl.locator('#dialog input[type="checkbox"]')).to_be_checked()
        expect(wl.locator("#dialog textarea")).to_have_value(re.compile(r"0\.1173"))
        expect(wl.locator("#dialog textarea")).to_have_value(re.compile(r"-0\.4692"))
        wl.locator("#dismiss").click()

        # 3. Re-run submits directly and tracks live PySCF job with localized phase, elapsed timer, and log drawer.
        self.job_status = "running"
        self.job_phase = "scf"
        self.job_logs = ["PySCF · starting", "PySCF · scf · cycle 1 E=-75.1234"]
        self.job_started_at = time.time() - 5
        p.locator("#tab-btn-history").click()
        expect(saved_item).to_be_visible()
        saved_item.locator("summary").click()
        saved_item.locator('[data-replay-run="q-saved-1"]').click()
        expect(p.locator("#panel-wavelens")).to_have_class(re.compile(r"\bactive\b"))
        expect(wl.locator("#job")).to_be_visible(timeout=15000)
        expect(wl.locator("#job-text")).to_contain_text("SCF")
        expect(wl.locator("#job-elapsed")).to_be_visible()
        expect(wl.locator("#job-elapsed")).to_have_text(re.compile(r"^\d+:\d{2}$"))
        expect(wl.locator("#toggle-job-logs")).to_be_visible()
        expect(wl.locator("#job-logs")).to_be_hidden()
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(self.submitted[0]["name"], "SavedWater")
        self.assertEqual(self.submitted[0]["method"], "B3LYP")
        self.assertEqual(self.submitted[0]["basis"], "def2-svp")
        self.assertIs(self.submitted[0]["esp"], True)
        self.assertEqual(self.submitted[0]["atoms"], saved_atoms)

        # 4. Clicking Logs in Queue expands and focuses #job-logs even when WaveLens is already tracking water-1.
        self.queue_payload = {
            "running": None,
            "queued": [],
            "background": [
                {
                    "job_id": "water-1",
                    "kind": "quantum",
                    "label": "WaveLens · B3LYP/def2-svp · 10 e⁻",
                    "job_status": "running",
                    "progress": {"phase": "scf", "percent": 40},
                }
            ],
            "total": 1,
            "active_total": 1,
        }
        p.evaluate("window.dispatchEvent(new MessageEvent('message', { origin: location.origin, data: { kind: 'wl-queue' } }))")
        # Open Queue panel via pill (which also refreshes /api/queue) and click Logs on the running quantum job.
        p.locator("#btn-queue-pill").click()
        queue_log_btn = p.locator('[data-queue-inspect="water-1"]')
        expect(queue_log_btn).to_be_visible(timeout=10000)
        queue_log_btn.click()
        expect(p.locator("#panel-wavelens")).to_have_class(re.compile(r"\bactive\b"))
        expect(wl.locator("#job-logs")).to_be_visible(timeout=10000)
        expect(wl.locator("#job-logs")).to_contain_text("PySCF · scf · cycle 1 E=-75.1234")
        expect(wl.locator("#toggle-job-logs")).to_have_attribute("aria-expanded", "true")

        # Complete the job so WaveLens is idle for the reopen ack tests.
        self.job_status = "done"
        expect(wl.locator("#job")).to_be_hidden(timeout=15000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        # 5. Reopen History result shows success toast only after WaveLens acknowledges load.
        p.locator("#tab-btn-history").click()
        expect(saved_item).to_be_visible()
        saved_item.locator("summary").click()
        saved_item.locator('[data-view-result="q-saved-1"]').click()
        expect(p.locator("#global-toast")).to_contain_text("Reopened saved results", timeout=15000)
        expect(p.locator("#global-toast")).not_to_have_class(re.compile(r"\berror\b"))

        # 6. Fill WaveLens to the 16-file workspace limit and verify View results shows an error toast (not false success).
        current_count = wl.locator("#system option").count()
        needed = max(0, 16 - current_count)
        if needed > 0:
            files = [
                {
                    "name": f"fill_{i}.xyz",
                    "mimeType": "text/plain",
                    "buffer": b"3\nWater\nO 0 0 0\nH -.75695 .58588 0\nH .75695 .58588 0\n",
                }
                for i in range(needed)
            ]
            wl.locator("#files").set_input_files(files)
            expect(wl.locator("#system option")).to_have_count(16, timeout=30000)
            expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        p.locator("#tab-btn-history").click()
        expect(legacy_item).to_be_visible()
        legacy_item.locator("summary").click()
        legacy_item.locator('[data-view-result="q-legacy-1"]').click()
        expect(p.locator("#global-toast")).to_contain_text("Workspace limit: 16 files", timeout=15000)
        expect(p.locator("#global-toast")).to_have_class(re.compile(r"\btoast-error\b|\berror\b"))

    def test_batch_preflight_triage_editable_retry_toggle_and_pending_queue(self):
        p, st, wl = self.page, self.studio, self.lens
        # 1. Load 5 examples into WaveLens (5 loaded) and send a 12-row batch (5 + 12 = 17 > 16)
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        wl.locator("#examples").click()
        wl.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(wl.locator("#total")).to_have_text("· 5", timeout=30000)
        frame = p.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)

        p.locator("#tab-btn-encode").click()
        twelve = "\n".join(f"M{i},{'C' * (i + 1)}" for i in range(12))
        self.draft.fill(twelve)
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(12)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#batch-trim-fit")).to_be_enabled(timeout=60000)
        expect(wl.locator("#start-batch")).to_be_disabled()

        # Clicking Trim to fit unchecks 1 row (11 checked + 5 loaded = 16 <= 16) and unblocks Start batch
        wl.locator("#batch-trim-fit").click()
        expect(wl.locator("#start-batch")).to_be_enabled()
        expect(wl.locator("#dialog-body")).to_contain_text("11 ready, 1 excluded")
        expect(wl.locator("#batch-select-all")).to_be_enabled()

        # Clicking Select all re-checks all 12 and restores the over-capacity block
        wl.locator("#batch-select-all").click()
        expect(wl.locator("#start-batch")).to_be_disabled()
        wl.locator("#dismiss").click()

        # 2. Send a 3-molecule batch, uncheck 1 row, fail 1 row on first attempt, then test Dismiss/reopen,
        #    Open in Calculate prefill, and editable retry settings
        wl.locator("#clear-inactive").click()
        expect(wl.locator("#total")).to_have_text("· 1", timeout=30000)
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-encode").click()
        self.draft.fill("WaterA,O\nMethaneB,C\nEthaneC,CC")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(3)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        # Uncheck EthaneC so only WaterA and MethaneB launch
        wl.locator('#dialog-body input[aria-label="Include EthaneC"]').uncheck()
        expect(wl.locator("#dialog-body")).to_contain_text("2 ready, 1 excluded")
        expect(wl.locator("#start-batch")).to_contain_text("2/3")

        # Intercept /api/quantum/calculate so MethaneB fails on first attempt
        frame.evaluate(
            """() => {
                const orig = window.fetch.bind(window);
                window.__failMethaneOnce = true;
                window.__gateNextJobPoll = false;
                window.__releaseGatedPoll = null;
                window.fetch = async (url, opts) => {
                    const s = String(url);
                    if (s.includes("/api/quantum/calculate") && opts?.body && window.__failMethaneOnce) {
                        const body = JSON.parse(opts.body);
                        if (body.name === "MethaneB") {
                            window.__failMethaneOnce = false;
                            return new Response(JSON.stringify({ detail: "Simulated SCF failure" }), {
                                status: 500,
                                headers: { "Content-Type": "application/json" },
                            });
                        }
                    }
                    if (s.includes("/api/jobs/") && window.__gateNextJobPoll) {
                        window.__gateNextJobPoll = false;
                        await new Promise((resolve) => { window.__releaseGatedPoll = resolve; });
                    }
                    return orig(url, opts);
                };
            }"""
        )

        self.submitted.clear()
        wl.locator("#start-batch").click()
        expect(wl.locator("#retry-batch")).to_be_visible(timeout=60000)
        # Only WaterA and MethaneB were attempted; EthaneC was omitted
        self.assertEqual([r["name"] for r in self.submitted], ["WaterA"])
        expect(wl.locator("#batch-status")).to_contain_text("Simulated SCF failure")
        expect(wl.locator("#batch-status")).not_to_contain_text("EthaneC")

        # Dismiss #batch-status and reopen it via the header #batch-status-toggle pill
        toggle = wl.locator("#batch-status-toggle")
        expect(toggle).to_be_visible()
        expect(toggle).to_have_attribute("aria-expanded", "true")
        wl.locator("#batch-status button").filter(has_text="Dismiss").click()
        expect(wl.locator("#batch-status")).to_be_hidden()
        expect(toggle).to_be_visible()
        expect(toggle).to_have_attribute("aria-expanded", "false")
        toggle.click()
        expect(wl.locator("#batch-status")).to_be_visible()
        expect(toggle).to_have_attribute("aria-expanded", "true")

        # Edit method, basis, and ESP in #batch-status, verify Open in Calculate prefill
        wl.locator("#batch-retry-method").select_option("B3LYP")
        wl.locator("#batch-retry-basis").select_option("sto-3g")
        wl.locator("#batch-retry-esp").check()
        wl.locator("#batch-status .batch-open-calc").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator('#dialog input[aria-label="Name"]')).to_have_value("MethaneB")
        expect(wl.locator('#dialog input[aria-label="SMILES"]')).to_have_value("C")
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value("B3LYP")
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value("sto-3g")
        expect(wl.locator('#dialog input[type="checkbox"]')).to_be_checked()
        wl.locator("#dismiss").click()

        # 3. Retry MethaneB with edited settings while gating its poll, then send another batch while busy
        frame.evaluate("() => { window.__gateNextJobPoll = true; }")
        wl.locator("#batch-status .batch-retry").click()
        expect(wl.locator("#job")).to_be_visible(timeout=15000)

        # Send a second batch from Studio while WaveLens is busy -> parent toasts queued & WaveLens buffers it
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#quantum-batch").click()
        expect(p.locator(".toast")).to_contain_text("queued", timeout=15000)
        expect(wl.locator("#batch-pending")).to_be_visible(timeout=15000)
        expect(wl.locator("#clear-pending-batch")).to_be_visible()

        # Release the active retry job -> retry completes with edited settings and Review queued batch appears
        frame.evaluate("() => window.__releaseGatedPoll && window.__releaseGatedPoll()")
        expect(wl.locator("#review-pending-batch")).to_be_visible(timeout=60000)
        self.assertEqual(self.submitted[-1]["name"], "MethaneB")
        self.assertEqual(self.submitted[-1]["method"], "B3LYP")
        self.assertEqual(self.submitted[-1]["basis"], "sto-3g")
        self.assertIs(self.submitted[-1]["esp"], True)

        # Clicking Review queued batch opens the preflight modal for the buffered batch
        wl.locator("#review-pending-batch").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator("#batch-pending")).to_be_hidden()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        wl.locator("#dismiss").click()

    def test_advisor_presets_ledger_spin_followup_and_single_pending_handoff(self):
        p, st, wl = self.page, self.studio, self.lens
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)
        frame = p.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)

        # 1. Load all samples and activate unrestricted Triplet Oxygen (O2, M=3)
        wl.locator("#examples").click()
        wl.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(wl.locator("#total")).to_have_text("· 5", timeout=30000)
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        o2_rows = wl.locator("#ledger tbody tr").filter(has_text="Triplet oxygen")
        expect(o2_rows).to_have_count(2)
        o2_rows.first.locator("td:first-child button").click()
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("Triplet oxygen"))
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        # Opposite spin (β) row has Compare enabled; clicking opens α vs β split view
        alpha_row = wl.locator("#ledger tbody tr").filter(has_text="Triplet oxygen").filter(has_text="α").first
        beta_row = wl.locator("#ledger tbody tr").filter(has_text="Triplet oxygen").filter(has_text="β").first
        expect(alpha_row.locator(".row-compare")).to_be_disabled()
        expect(beta_row.locator(".row-compare")).to_be_enabled()
        beta_row.locator(".row-compare").click()
        expect(wl.locator('[data-mode="split"]')).to_have_attribute("aria-pressed", "true")
        expect(wl.locator("#system-b option:checked")).to_have_text(re.compile("Triplet oxygen"))
        expect(wl.locator("#field-a option:checked")).to_contain_text("α")
        expect(wl.locator("#field-b option:checked")).to_contain_text("β")
        expect(wl.locator("#busy")).to_be_hidden(timeout=30000)

        # 2. Clicking ledger follow-up button opens Calculate pre-filled with that row's geometry, M=3, and follow-up setting
        followup_btn = alpha_row.locator(".row-followup")
        expect(followup_btn).to_be_visible()
        followup_btn.click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("3")
        expect(wl.locator("#dialog textarea")).to_have_value(re.compile(r"O\s+"))
        # Open-shell preset chips are shown and clicking one updates Method/Basis immediately
        open_shell_chip = wl.locator('#calc-advisor button.preset-chip[data-preset="open_shell_b3lyp"]')
        expect(open_shell_chip).to_be_visible()
        open_shell_chip.click()
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value("B3LYP")
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value("6-31g*")

        # Large-AO (>250 AOs) geometry shows fast screening preset chip and applies HF / sto-3g on click
        wl.locator('#dialog select[aria-label="Multiplicity"]').select_option("1")
        wl.locator('#dialog select[aria-label="Basis"]').select_option("def2-svp")
        c16h16_lines = ["32", "C16H16"] + [f"C {i * 1.5:.2f} 0 0" for i in range(16)] + [f"H {i * 1.5:.2f} 1.1 0" for i in range(16)]
        wl.locator("#dialog textarea").fill("\n".join(c16h16_lines) + "\n")
        fast_chip = wl.locator('#calc-advisor button.preset-chip[data-preset="fast_screening"]')
        expect(fast_chip).to_be_visible()
        fast_chip.click()
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value("HF")
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value("sto-3g")
        wl.locator("#dismiss").click()

        # 3. Busy single-molecule handoff from Studio queues immediately with toast & pending banner
        # Install a fetch gate on /api/jobs/ so the single-point PySCF job stays active while we test handoff
        frame.evaluate(
            """() => {
                const orig = window.fetch.bind(window);
                window.__gateNextJobPoll = true;
                window.__releaseGatedPoll = null;
                window.fetch = async (url, opts) => {
                    if (String(url).includes("/api/jobs/") && window.__gateNextJobPoll) {
                        window.__gateNextJobPoll = false;
                        await new Promise((resolve) => { window.__releaseGatedPoll = resolve; });
                    }
                    return orig(url, opts);
                };
            }"""
        )
        wl.locator("#compute").click()
        expect(wl.locator("#dialog")).to_be_visible()
        wl.locator('#dialog input[aria-label="Name"]').fill("BusyJobMol")
        wl.locator("#dialog textarea").fill("3\nWater\nO 0 0 0\nH 0.757 0.586 0\nH -0.757 0.586 0\n")
        wl.locator('#dialog select[aria-label="Multiplicity"]').select_option("1")
        wl.get_by_role("button", name="Run PySCF").click()
        expect(wl.locator("#job")).to_be_visible(timeout=15000)

        # Trigger a single-molecule handoff from Workbench while job is running
        p.locator("#tab-btn-encode").click()
        self.draft.fill("QueuedMethane,C")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(1)
        st.locator("#view").click()
        st.get_by_role("button", name="Use this conformer in WaveLens").click()
        expect(p.locator(".toast")).to_contain_text("queued", timeout=15000)
        expect(wl.locator("#dialog")).to_be_hidden()
        expect(wl.locator("#batch-pending")).to_be_visible(timeout=15000)
        expect(wl.locator("#batch-pending")).to_contain_text("QueuedMethane")

        # Release the active job -> pending banner activates one-click Open queued molecule button
        frame.evaluate("() => window.__releaseGatedPoll && window.__releaseGatedPoll()")
        expect(wl.locator("#open-pending-handoff")).to_be_visible(timeout=60000)
        wl.locator("#open-pending-handoff").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator("#batch-pending")).to_be_hidden()
        expect(wl.locator('#dialog input[aria-label="Name"]')).to_have_value("QueuedMethane")
        wl.locator("#dismiss").click()

    def test_focus_continuity_modal_handoff_pending_banner_and_notice_actions(self):
        p, st, wl = self.page, self.studio, self.lens
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        p.locator("#tab-btn-encode").click()
        self.draft.fill("WaterA,O\nChiralSkip,CC(Cl)F")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()

        expect(wl.locator("#dialog")).to_be_visible(timeout=60000)
        expect(wl.locator("#dialog-body .pf-open-calc")).to_have_count(1, timeout=60000)
        frame = p.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)

        def active_info():
            return frame.evaluate(
                """() => {
                    const el = document.activeElement;
                    const dialog = document.getElementById("dialog");
                    const dialogBody = document.getElementById("dialog-body");
                    const pending = document.getElementById("batch-pending");
                    const notice = document.getElementById("notice");
                    const noticeActions = notice?.querySelector(".notice-actions");
                    return {
                        tag: el?.tagName || "",
                        id: el?.id || "",
                        focusKey: el?.dataset?.focusKey || "",
                        inDialog: Boolean(el && dialog?.contains(el)),
                        inDialogBody: Boolean(el && dialogBody?.contains(el)),
                        inPending: Boolean(el && pending?.contains(el)),
                        inNotice: Boolean(el && notice?.contains(el)),
                        inNoticeActions: Boolean(el && noticeActions?.contains(el)),
                        isNoticeDismiss: Boolean(el && notice && el === notice.lastElementChild),
                        focusVisible: Boolean(el && el.matches(":focus-visible")),
                    };
                }"""
            )

        # 1. Modal-to-modal handoff: activating .pf-open-calc via keyboard moves focus into
        #    the new Calculate dialog controls and never drops to document.body.
        open_calc_btn = wl.locator("#dialog-body .pf-open-calc").first
        open_calc_btn.focus()
        p.keyboard.press("Enter")
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator("#dialog-title")).to_have_text("Molecular single point")
        expect(wl.locator('#dialog input[aria-label="Name"]')).to_have_value("ChiralSkip")
        info = active_info()
        self.assertNotEqual(info["tag"], "BODY", info)
        self.assertTrue(info["inDialog"], info)
        self.assertTrue(info["inDialogBody"], info)
        self.assertTrue(info["focusVisible"], info)

        # Start a running PySCF job from this Calculate dialog so we can test #batch-pending live refreshes.
        self.job_status = "running"
        wl.locator("#dialog textarea").fill("3\nWater\nO 0 0 0\nH 0.757 0.586 0\nH -0.757 0.586 0\n")
        wl.get_by_role("button", name="Run PySCF").click()
        expect(wl.locator("#job")).to_be_visible(timeout=15000)

        # 2. Pending handoff banner (#batch-pending): queue a batch while busy, focus #clear-pending-batch
        #    with keyboard modality, then trigger queueSingle(), review(), refreshLanguage(), and onIdle() refreshes.
        p.evaluate(
            """() => {
                document.getElementById("wavelens-frame").contentWindow.postMessage(
                    {
                        kind: "wl-geometry",
                        batch: [{ name: "WaterA", smiles: "O" }],
                    },
                    window.location.origin,
                );
            }"""
        )
        expect(wl.locator("#batch-pending")).to_be_visible(timeout=15000)
        clear_btn = wl.locator("#clear-pending-batch")
        expect(clear_btn).to_have_attribute("data-focus-key", "pending-clear")
        # Establish keyboard modality so Chromium applies :focus-visible on focus restoration.
        clear_btn.focus()
        p.keyboard.press("Shift+Tab")
        p.keyboard.press("Tab")
        info = active_info()
        self.assertEqual(info["id"], "clear-pending-batch", info)
        self.assertEqual(info["focusKey"], "pending-clear", info)
        self.assertTrue(info["focusVisible"], info)

        # Replace queued batch with a queued single handoff (queueSingle) while #clear-pending-batch is focused.
        p.evaluate(
            """() => {
                document.getElementById("wavelens-frame").contentWindow.postMessage(
                    {
                        kind: "wl-geometry",
                        name: "QueuedEthane",
                        smiles: "CC",
                    },
                    window.location.origin,
                );
            }"""
        )
        expect(wl.locator("#batch-pending")).to_contain_text("QueuedEthane")
        info = active_info()
        self.assertEqual(info["id"], "clear-pending-batch", info)
        self.assertEqual(info["focusKey"], "pending-clear", info)
        self.assertTrue(info["focusVisible"], info)

        # Trigger refreshLanguage() while #clear-pending-batch is focused.
        p.evaluate(
            """() => {
                document.getElementById("wavelens-frame").contentWindow.postMessage(
                    { kind: "wl-settings", lang: "zh", studioParked: true },
                    window.location.origin,
                );
            }"""
        )
        expect(wl.locator("#clear-pending-batch")).to_have_text("清除暂存")
        info = active_info()
        self.assertEqual(info["id"], "clear-pending-batch", info)
        self.assertEqual(info["focusKey"], "pending-clear", info)
        self.assertTrue(info["focusVisible"], info)

        p.evaluate(
            """() => {
                document.getElementById("wavelens-frame").contentWindow.postMessage(
                    { kind: "wl-settings", lang: "en", studioParked: true },
                    window.location.origin,
                );
            }"""
        )
        expect(wl.locator("#clear-pending-batch")).to_have_text("Clear queued")
        info = active_info()
        self.assertEqual(info["id"], "clear-pending-batch", info)
        self.assertEqual(info["focusKey"], "pending-clear", info)
        self.assertTrue(info["focusVisible"], info)

        # Replace queued single handoff back with a queued batch (review) while #clear-pending-batch is focused.
        p.evaluate(
            """() => {
                document.getElementById("wavelens-frame").contentWindow.postMessage(
                    {
                        kind: "wl-geometry",
                        batch: [{ name: "WaterA", smiles: "O" }, { name: "MethaneB", smiles: "C" }],
                    },
                    window.location.origin,
                );
            }"""
        )
        expect(wl.locator("#batch-pending")).to_contain_text("2 molecule(s)")
        info = active_info()
        self.assertEqual(info["id"], "clear-pending-batch", info)
        self.assertEqual(info["focusKey"], "pending-clear", info)
        self.assertTrue(info["focusVisible"], info)

        # Complete the active job -> onIdle() re-renders #batch-pending with #review-pending-batch + #clear-pending-batch.
        self.job_status = "done"
        expect(wl.locator("#review-pending-batch")).to_be_visible(timeout=30000)
        expect(wl.locator("#review-pending-batch")).to_have_attribute("data-focus-key", "pending-review")
        info = active_info()
        self.assertEqual(info["id"], "clear-pending-batch", info)
        self.assertEqual(info["focusKey"], "pending-clear", info)
        self.assertTrue(info["focusVisible"], info)

        # Clear queued batch cleanly via Enter on #clear-pending-batch.
        p.keyboard.press("Enter")
        expect(wl.locator("#batch-pending")).to_be_hidden()
        self.assertNotEqual(active_info()["tag"], "BODY")

        # 3. Live updates of SCF recovery actions in #notice:
        #    Run a PySCF job that returns an SCF convergence failure so buildRecoveryActions() renders buttons.
        self.job_status = {
            "status": "error",
            "error": "SCF did not converge",
            "diagnostics": {"scf_not_converged": True, "max_cycle": 50},
        }
        wl.locator("#compute").click()
        expect(wl.locator("#dialog")).to_be_visible()
        wl.locator("#dialog textarea").fill("3\nWater\nO 0 0 0\nH 0.757 0.586 0\nH -0.757 0.586 0\n")
        wl.get_by_role("button", name="Run PySCF").click()
        expect(wl.locator("#notice")).to_be_visible(timeout=30000)
        expect(wl.locator("#notice .notice-actions button")).to_have_count(3)

        keys = frame.evaluate(
            """() => [...document.querySelectorAll('#notice .notice-actions button')].map((b) => b.dataset.focusKey)"""
        )
        self.assertEqual(keys, ["recovery-damped", "recovery-second-order", "recovery-reopen"])

        # Focus recovery-second-order with keyboard modality.
        damped_btn = wl.locator('#notice .notice-actions button[data-focus-key="recovery-damped"]')
        damped_btn.focus()
        p.keyboard.press("Tab")
        info = active_info()
        self.assertTrue(info["inNoticeActions"], info)
        self.assertEqual(info["focusKey"], "recovery-second-order", info)
        self.assertTrue(info["focusVisible"], info)

        # Update #notice with a fresh set of actions still containing recovery-second-order -> focus stays on matching key.
        frame.evaluate(
            """async () => {
                const { notice, button } = await import("./wavelens/ui.mjs");
                const b1 = button("Retry with Damped SCF", () => {}, "notice-action primary");
                b1.dataset.focusKey = "recovery-damped";
                const b2 = button("Retry with Second-Order SCF", () => {}, "notice-action");
                b2.dataset.focusKey = "recovery-second-order";
                const b3 = button("Reopen dialog", () => {}, "notice-action");
                b3.dataset.focusKey = "recovery-reopen";
                notice("Updated SCF status with matching actions.", { actions: [b1, b2, b3] });
            }"""
        )
        info = active_info()
        self.assertTrue(info["inNoticeActions"], info)
        self.assertEqual(info["focusKey"], "recovery-second-order", info)
        self.assertTrue(info["focusVisible"], info)

        # Update #notice omitting recovery-second-order -> focus falls back to the first remaining action.
        frame.evaluate(
            """async () => {
                const { notice, button } = await import("./wavelens/ui.mjs");
                const b1 = button("Reopen dialog", () => {}, "notice-action");
                b1.dataset.focusKey = "recovery-reopen";
                notice("Updated SCF status with fewer actions.", { actions: [b1] });
            }"""
        )
        info = active_info()
        self.assertTrue(info["inNoticeActions"], info)
        self.assertEqual(info["focusKey"], "recovery-reopen", info)
        self.assertTrue(info["focusVisible"], info)

        # Update #notice with empty actions -> focus falls back to the notice Dismiss button.
        frame.evaluate(
            """async () => {
                const { notice } = await import("./wavelens/ui.mjs");
                notice("Plain error notice without recovery actions.");
            }"""
        )
        expect(wl.locator("#notice .notice-actions")).to_be_hidden()
        info = active_info()
        self.assertTrue(info["inNotice"], info)
        self.assertTrue(info["isNoticeDismiss"], info)
        self.assertTrue(info["focusVisible"], info)


