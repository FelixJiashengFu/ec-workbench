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
        # Batch modal defaults to PBE0 and 6-31g*
        expect(wl.locator("#dialog select[aria-label=Method]")).to_have_value("PBE0")
        expect(wl.locator("#dialog select[aria-label=Basis]")).to_have_value("6-31g*")
        expect(wl.locator("#dialog-body")).to_contain_text("Ready")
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

    def test_cached_status_no_flash_and_pyscf_advisor_limits(self):
        st, wl = self.studio, self.lens
        st.locator("#view").click()
        st.get_by_role("button", name="Use this conformer in WaveLens").click()
        run = wl.get_by_role("button", name="Run PySCF")
        expect(run).to_be_enabled(timeout=60000)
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
        # Launch runs only the 1 eligible row
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").click(timeout=60000)
        self.assertEqual(len(self.submitted), 1)
        self.assertEqual(self.submitted[0]["smiles"], "O")

        # Now load 5 examples into WaveLens (total 6) and open a 12-row batch (6 + 12 = 18 > 16)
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
