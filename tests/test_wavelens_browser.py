"""Real WebGL and CPU-worker regressions against the exact GitHub Pages artifact."""

from __future__ import annotations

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

from scripts.build_wavelens import package

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None

REQUIRED = os.environ.get("ZAO_REQUIRE_WAVELENS_BROWSER") == "1"


class Handler(SimpleHTTPRequestHandler):
    extensions_map: ClassVar = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def log_message(self, *args):
        pass


@unittest.skipUnless(sync_playwright or REQUIRED, "optional Playwright browser checks")
class WaveLensBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        package(Path(tmp.name) / "zao-workbench")
        server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=tmp.name))
        cls.addClassCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.shutdown)
        cls.base = f"http://127.0.0.1:{server.server_port}/zao-workbench/"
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
        p.set_default_timeout(30000)
        p.goto(self.base + "?lang=en&theme=light")
        expect(p.locator("#canvas-a canvas")).to_be_visible(timeout=60000)
        expect(p.locator("#busy")).to_be_hidden()

    def tearDown(self):
        self.assertEqual(self.issues, [])
        self.assertTrue(all(url.startswith(self.base) for url in self.requests), self.requests)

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
        p.locator("#theme").click()
        expect(p.locator("html")).to_have_attribute("data-theme", "dark")
