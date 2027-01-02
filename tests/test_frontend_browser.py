"""Optional Chromium interaction regressions using the real UI and controlled API responses."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
ARCH_2D_HTML = Path(__file__).resolve().parents[1] / "docs" / "architecture" / "zao_architecture_2d.html"


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class FrontendBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except Error as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context()
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(5000)
        self.errors = []
        self.requested_paths = []
        self.aborted_paths = []
        self.inspect_inputs = []
        self.preflight_inputs = []
        self.scaffold_inputs = []
        self.search_inputs = []
        self.predict_inputs = []
        self.match_inputs = []
        self.inspect_handler = None
        self.parse_csv_handler = None
        self.preflight_handler = None
        self.scaffold_handler = None
        self.predict_handler = None
        self.match_handler = None
        self.system_handler = None
        self.encode_handler = None
        self.job_handler = None
        self.cancel_handler = None
        self.system_models = []
        self.presets_response = {}
        self.libraries_response = None
        self.queue = {"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}
        self.records = []
        self.hold_molecule_page = False
        self.held_molecule_page = None
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("requestfailed", lambda req: self.aborted_paths.append(urlsplit(req.url).path))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path.startswith("/api/"):
            self.requested_paths.append(path + (("?" + url.query) if url.query else ""))
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path == "/api/system":
            if self.system_handler:
                return self.system_handler(route)
            return route.fulfill(json={"workbench_version": "0.6.0", "windows": {"zao": "0.1.0"},
                                       "ram": {"avail_gb": 8, "total_gb": 16}, "models": self.system_models})
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/presets":
            return route.fulfill(json=self.presets_response)
        if path == "/api/egmof/status":
            return route.fulfill(json={})
        if path == "/api/queue":
            return route.fulfill(json=self.queue)
        if path == "/api/history":
            stats = {"total": len(self.records), "by_status": {}, "by_kind": {}, "total_runtime_sec": 0}
            return route.fulfill(json={"stats": stats, "records": self.records})
        if path.startswith("/api/history/") and route.request.method == "DELETE":
            job_id = path.removeprefix("/api/history/")
            self.records = [r for r in self.records if r.get("job_id") != job_id]
            return route.fulfill(json={"removed": True})
        if path == "/api/shutdown" and route.request.method == "POST":
            return route.fulfill(json={"ok": True})
        if path == "/api/parse-csv":
            if self.parse_csv_handler:
                return self.parse_csv_handler(route)
            return route.fulfill(json={
                "columns": ["name", "smiles"], "smiles_col": "smiles", "row_count": 2,
                "rows": [{"name": '#Label, "A"', "smiles": "CC"}, {"name": "Plain", "smiles": "CO"}],
            })
        if path == "/api/inspect":
            payload = route.request.post_data_json
            self.inspect_inputs.append(payload)
            if self.inspect_handler:
                return self.inspect_handler(route, payload)
            return route.fulfill(status=503, json={"detail": "Preview response controlled by test"})
        if path == "/api/preflight":
            payload = route.request.post_data_json
            self.preflight_inputs.append(payload)
            if self.preflight_handler:
                return self.preflight_handler(route, payload)
            return route.fulfill(status=404, json={"detail": "Absent in browser test"})
        if path == "/api/scaffold":
            payload = route.request.post_data_json
            self.scaffold_inputs.append(payload)
            if self.scaffold_handler:
                return self.scaffold_handler(route, payload)
            return route.fulfill(status=404, json={"detail": "Absent in browser test"})
        if path == "/api/libraries":
            if self.libraries_response is not None:
                return route.fulfill(json={"libraries": self.libraries_response})
            return route.fulfill(json={"libraries": [
                {"stem": stem, "usable": True, "n_molecules": 401, "dim": 2, "size_kb": 1, "mtime": ""}
                for stem in ("first", "second")
            ]})
        if path.endswith("/molecules"):
            stem = path.split("/")[-2]
            offset = int(parse_qs(url.query).get("offset", [0])[0])
            count = {0: 1, 200: 1}.get(offset, 0)
            response = {
                "library": stem, "offset": offset, "total": 401, "filtered_total": 401, "has_more": offset < 400,
                "molecules": [{"index": offset, "name": f"{stem} {offset}", "ok": True}] if count else [],
            }
            if self.hold_molecule_page:
                self.held_molecule_page = (route, response)
                return
            return route.fulfill(json=response)
        if path.endswith("/match") and path.startswith("/api/libraries/"):
            stem = path.split("/")[-2]
            payload = route.request.post_data_json
            self.match_inputs.append((stem, payload))
            if self.match_handler:
                return self.match_handler(route, stem, payload)
            smiles = (payload or {}).get("smiles") or []
            return route.fulfill(json={"matched": len(smiles), "total": len(smiles), "unmatched": 0})
        if path == "/api/predict":
            payload = route.request.post_data_json
            self.predict_inputs.append(payload)
            if self.predict_handler:
                return self.predict_handler(route, payload)
            return route.fulfill(status=409, json={"detail": "Predict submission recorded by test"})
        if path == "/api/search":
            self.search_inputs.append(route.request.post_data_json)
            return route.fulfill(status=409, json={"detail": "Search submission recorded by test"})
        if path == "/api/encode":
            payload = route.request.post_data_json
            if self.encode_handler:
                return self.encode_handler(route, payload)
            return route.fulfill(status=404, json={"detail": "Absent in browser test"})
        if path.startswith("/api/jobs/") and path.endswith("/cancel") and route.request.method == "POST":
            job_id = path.removeprefix("/api/jobs/").removesuffix("/cancel")
            if self.cancel_handler:
                return self.cancel_handler(route, job_id)
            return route.fulfill(json={"ok": True, "job_id": job_id, "status": "cancelling"})
        if path.startswith("/api/jobs/") and self.job_handler:
            job_id = path.removeprefix("/api/jobs/")
            handled = self.job_handler(route, job_id)
            if handled is not False:
                return handled
        if path == "/api/jobs/fifo":
            return route.fulfill(json={"kind": "encode", "status": "running", "logs": ["One log line"]})
        if path == "/api/jobs/background":
            return route.fulfill(json={"kind": "cluster", "status": "running", "logs": ["Background log line"]})
        return route.fulfill(status=404, json={"detail": "Absent in browser test"})

    def test_theme_follows_system_until_overridden_and_syncs_same_origin_tabs(self):
        p = self.page
        root = p.locator("html")
        p.emulate_media(color_scheme="dark")
        expect(root).to_have_attribute("data-theme", "dark")
        p.emulate_media(color_scheme="light")
        expect(root).to_have_attribute("data-theme", "light")
        p.locator("#btn-theme-toggle").click()
        expect(root).to_have_attribute("data-theme", "dark")
        other = self.context.new_page()
        self.addCleanup(other.close)
        other.route("http://workbench.test/**", self.route)
        other.goto("http://workbench.test/?theme=light")
        expect(other.locator("html")).to_have_attribute("data-theme", "light")
        self.assertEqual(other.evaluate("localStorage.getItem('zao-theme')"), "dark")
        other.goto("http://workbench.test/")
        expect(other.locator("html")).to_have_attribute("data-theme", "dark")
        other.locator("#btn-theme-toggle").press("Enter")
        expect(root).to_have_attribute("data-theme", "light")
        p.emulate_media(color_scheme="dark")
        expect(root).to_have_attribute("data-theme", "light")
        other.evaluate("localStorage.removeItem('zao-theme')")
        expect(root).to_have_attribute("data-theme", "dark")

    def test_narrow_tab_strip_supports_horizontal_keyboard_navigation(self):
        p = self.page
        p.set_viewport_size({"width": 320, "height": 800})
        expect(p.locator(".nav-list")).to_have_attribute("aria-orientation", "horizontal")
        p.locator("#tab-btn-encode").press("ArrowLeft")
        expect(p.locator("#tab-btn-system")).to_be_focused()
        expect(p.locator("#tab-btn-system")).to_be_in_viewport()
        p.locator("#tab-btn-system").press("ArrowRight")
        expect(p.locator("#tab-btn-encode")).to_be_focused()
        p.set_viewport_size({"width": 1440, "height": 900})
        expect(p.locator(".nav-list")).to_have_attribute("aria-orientation", "vertical")
        p.locator("#tab-btn-encode").press("ArrowDown")
        expect(p.locator("#tab-btn-search")).to_be_focused()

    def test_quoted_import_round_trips_and_draft_flushes_on_reload(self):
        with self.page.expect_response(lambda response: response.url.endswith("/api/inspect")):
            self.page.locator("#encode-file-input").set_input_files({
                "name": "labels.csv", "mimeType": "text/csv", "buffer": b'name,smiles\n"#Label, ""A""",CC\nPlain,CO\n',
            })
        draft = self.page.locator("#encode-smiles-input")
        expect(draft).to_have_value('"#Label, ""A""",CC\nPlain,CO')
        self.assertEqual(self.inspect_inputs[-1], {"names": ['#Label, "A"', "Plain"], "smiles": ["CC", "CO"]})
        draft.fill("New draft,CC")
        self.page.reload()
        expect(draft).to_have_value("New draft,CC")
        large_draft = "é" * (100 * 1024 + 1)
        draft.fill(large_draft)
        expect(self.page.locator("#session-save-text")).to_have_text("Draft autosave on")
        self.page.reload()
        expect(draft).to_have_value(large_draft)

    def _mock_decimer(self):
        # The browser only contacts the workbench. Even a stray external image URL must stay offline.
        self.context.route("**/*", lambda route: route.abort())
        self.endpoint = "http://127.0.0.1:8090"
        self.page.route("**/api/decimer/status", lambda route: route.fulfill(json={
            "available": True, "endpoint": self.endpoint, "reason": None, "max_bytes": 100 * 1024**2, "build_command": "",
        }))
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {"smiles": smi, "canonical_smiles": None if smi == "BAD" else smi,
                 "eligible": smi != "BAD", "reason": "Invalid" if smi == "BAD" else "OK", "svg": ""}
                for smi in payload["smiles"]
            ],
        })
        crop = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
                "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
        result = {"index": 0, "page": 1, "smiles": "OC(=O)c1ccccc1", "confidence": 0.98,
                  "valid": True, "incomplete": False, "is_structure": True, "crop": crop}
        self.decimer_event = {
            "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
            "warnings": [], "results": [result, {**result, "index": 1, "incomplete": True, "crop": None}],
        }
        self.uploads = []

        def recognize(route):
            self.uploads.append(route.request)
            body = '{"type":"progress","stage":"queued","count":0}\n' + json.dumps(self.decimer_event) + "\n"
            route.fulfill(content_type="application/x-ndjson", body=body)

        self.page.route("**/api/decimer/recognize", recognize)

    def _start_decimer(self, panel):
        self.page.locator(f"#btn-decimer-{panel}").click()
        destination = self.page.locator("#decimer-endpoint")
        expect(destination).to_be_visible()
        expect(destination).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files({
            "name": "paper.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        start = self.page.locator("#decimer-start")
        expect(start).to_be_disabled()
        consent = self.page.locator("#decimer-consent")
        expect(consent).not_to_be_checked()
        consent.check()
        self.assertEqual(self.uploads, [])
        start.click()
        return self.page.locator("#decimer-results .decimer-row")

    def test_decimer_reviews_crops_and_checks_edits_before_appending(self):
        self._mock_decimer()
        draft = self.page.locator("#encode-smiles-input")
        draft.fill("Existing,CCO")
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(2)
        self.page.keyboard.press("Alt+5")
        expect(self.page.locator("#tab-btn-encode")).to_have_attribute("aria-selected", "true")
        self.assertEqual(len(self.uploads), 1)
        self.assertEqual(self.uploads[0].headers["x-zao-decimer-consent"], self.endpoint)
        self.assertEqual(self.uploads[0].post_data_buffer, b"%PDF-1.4\n%%EOF")
        expect(rows.first.locator("img.crop")).to_be_visible()
        expect(rows.last.get_by_role("checkbox")).to_be_disabled()  # Incomplete, despite upstream valid=True.
        last_input = rows.last.locator('input[type="text"]')
        last_check_id = rows.last.locator(".decimer-check").get_attribute("id")
        self.assertTrue(last_check_id)
        expect(last_input).to_have_attribute("aria-invalid", "true")
        expect(last_input).to_have_attribute("aria-describedby", last_check_id)
        choose = rows.first.get_by_role("checkbox")
        expect(choose).to_be_checked()
        editor = rows.first.locator('input[type="text"]')
        first_check_id = rows.first.locator(".decimer-check").get_attribute("id")
        self.assertTrue(first_check_id)
        self.assertNotEqual(first_check_id, last_check_id)
        expect(editor).not_to_have_attribute("aria-invalid", "true")
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/inspect") and "BAD" in r.request.post_data_json["smiles"]
        ):
            editor.fill("BAD")
        expect(choose).not_to_be_checked()
        expect(choose).to_be_disabled()
        expect(rows.first.locator(".decimer-check")).to_have_class(re.compile(r"\berror\b"))
        expect(editor).to_have_attribute("aria-invalid", "true")
        expect(editor).to_have_attribute("aria-describedby", first_check_id)
        expect(self.page.locator("#decimer-apply")).to_be_disabled()
        expect(draft).to_have_value("Existing,CCO")
        editor.fill("CC(=O)Oc1ccccc1C(=O)O")
        expect(choose).to_be_enabled()
        expect(choose).to_be_checked()
        expect(editor).not_to_have_attribute("aria-invalid", "true")
        expect(editor).not_to_have_attribute("aria-describedby", re.compile(r".+"))
        self.page.locator("#decimer-apply").click()
        expect(draft).to_have_value("Existing,CCO\npaper_p1_1,CC(=O)Oc1ccccc1C(=O)O")
        self.assertEqual(len(self.uploads), 1)  # All edits are local.

    def test_decimer_file_and_row_validation_exposes_aria_errors_and_clears(self):
        self._mock_decimer()
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_be_visible()

        file_input = self.page.locator("#decimer-file")
        dropzone = self.page.locator("#decimer-dropzone")
        status = self.page.locator("#decimer-status")

        # Rejected file marks #decimer-file invalid, links #decimer-status, and styles dropzone.
        file_input.set_input_files({
            "name": "notes.txt", "mimeType": "text/plain", "buffer": b"not an image",
        })
        expect(file_input).to_have_attribute("aria-invalid", "true")
        expect(file_input).to_have_attribute("aria-describedby", "decimer-drop-hint decimer-limits decimer-status")
        expect(dropzone).to_have_class(re.compile(r"\bis-invalid\b"))
        expect(status).to_have_class(re.compile(r"\berror\b"))

        # Repeated invalid file selection keeps aria-invalid and dropzone invalid styling.
        file_input.set_input_files({
            "name": "second.csv", "mimeType": "text/csv", "buffer": b"a,b\n1,2\n",
        })
        expect(file_input).to_have_attribute("aria-invalid", "true")
        expect(file_input).to_have_attribute("aria-describedby", "decimer-drop-hint decimer-limits decimer-status")
        expect(dropzone).to_have_class(re.compile(r"\bis-invalid\b"))

        # Valid file clears ARIA error state while preserving #decimer-status and static hints.
        file_input.set_input_files({
            "name": "paper.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        expect(file_input).not_to_have_attribute("aria-invalid", "true")
        expect(file_input).to_have_attribute("aria-describedby", "decimer-drop-hint decimer-limits")
        expect(dropzone).not_to_have_class(re.compile(r"\bis-invalid\b"))
        expect(status).to_be_attached()

        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()
        rows = self.page.locator("#decimer-results .decimer-row")
        expect(rows).to_have_count(2)

        editor = rows.first.locator('input[type="text"]')
        check = rows.first.locator(".decimer-check")
        check_id = check.get_attribute("id")
        self.assertTrue(check_id)

        # Client-side invalid SMILES (whitespace) sets aria-invalid and links .decimer-check.
        editor.fill("bad smiles")
        expect(editor).to_have_attribute("aria-invalid", "true")
        expect(editor).to_have_attribute("aria-describedby", check_id)
        editor.blur()
        expect(editor).to_have_attribute("aria-invalid", "true")

        # Non-blocking warning (eligible=False, valid canonical_smiles) clears aria-invalid.
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {"smiles": smi, "canonical_smiles": smi, "eligible": False, "reason": "Heavy metal", "svg": ""}
                for smi in payload["smiles"]
            ],
        })
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            editor.fill("CC")
        expect(check).to_have_class(re.compile(r"\bwarning\b"))
        expect(editor).not_to_have_attribute("aria-invalid", "true")
        expect(editor).not_to_have_attribute("aria-describedby", re.compile(r".+"))

        # Request failure (/api/inspect HTTP 500) sets aria-invalid and links .decimer-check.
        self.inspect_handler = lambda route, payload: route.fulfill(
            status=500, json={"detail": "RDKit busy"}
        )
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            editor.fill("CCC")
        expect(check).to_have_class(re.compile(r"\berror\b"))
        expect(editor).to_have_attribute("aria-invalid", "true")
        expect(editor).to_have_attribute("aria-describedby", check_id)
        expect(self.page.locator("#decimer-retry")).to_be_visible()

        # Recovery clears error and preserves persistent .decimer-check element.
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {"smiles": smi, "canonical_smiles": smi, "eligible": True, "reason": "OK", "svg": ""}
                for smi in payload["smiles"]
            ],
        })
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            self.page.locator("#decimer-retry").click()
        expect(check).to_have_class(re.compile(r"\beligible\b"))
        expect(check).to_be_attached()
        expect(editor).not_to_have_attribute("aria-invalid", "true")
        expect(editor).not_to_have_attribute("aria-describedby", re.compile(r".+"))

    def test_decimer_missing_helper_preserves_manual_import(self):
        self.page.route("**/api/decimer/status", lambda route: route.fulfill(json={
            "available": False, "endpoint": "", "reason": "missing", "max_bytes": 100 * 1024**2,
            "build_command": "cargo build --locked",
        }))
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-command")).to_have_text("cargo build --locked")
        expect(self.page.locator("#decimer-file")).to_be_hidden()
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#btn-decimer-encode")).to_be_focused()
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            self.page.locator("#encode-smiles-input").fill("Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.assertEqual(self.inspect_inputs[-1]["smiles"], ["CC(=O)Oc1ccccc1C(=O)O"])

    def test_decimer_appends_to_scaffold_without_dropping_or_inventing_targets(self):
        self._mock_decimer()
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["name", "smiles", "logS"], "smiles_col": "smiles", "row_count": 1,
            "rows": [{"name": "Known", "smiles": "COc1ccccc1", "logS": "-1.2"}],
        })
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-file-input").set_input_files({
            "name": "known.csv", "mimeType": "text/csv", "buffer": b"name,smiles,logS\nKnown,COc1ccccc1,-1.2\n",
        })
        expect(self.page.locator("#scaffold-csv-target-col")).to_have_value("logS")
        self._start_decimer("scaffold").first.get_by_role("checkbox").check()
        self.page.locator("#decimer-apply").click()
        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()
        self.assertEqual(self.scaffold_inputs[-1]["smiles"], ["COc1ccccc1", "OC(=O)c1ccccc1"])
        self.assertEqual(self.scaffold_inputs[-1]["targets"], ["-1.2", ""])
        self.assertEqual(self.scaffold_inputs[-1]["target_col"], "logS")

    def test_decimer_error_leaves_prediction_draft_intact_and_preserves_consent(self):
        self._mock_decimer()
        self.decimer_event = {"type": "error", "message": "Recognition unavailable"}
        self.page.locator("#tab-btn-train").click()
        draft = self.page.locator("#pred-smiles-input")
        draft.fill("Keep,CCO")
        rows = self._start_decimer("pred")
        expect(self.page.locator("#decimer-status")).to_contain_text("Recognition unavailable")
        expect(rows).to_have_count(0)
        expect(self.page.locator("#decimer-consent")).to_be_checked()
        expect(self.page.locator("#decimer-start")).to_be_enabled()
        expect(self.page.locator("#decimer-apply")).to_be_disabled()
        self.page.locator("#decimer-close").click()
        expect(draft).to_have_value("Keep,CCO")

    def test_decimer_cancel_preserves_consent_and_aborts_the_request(self):
        self._mock_decimer()
        held = []
        self.page.route("**/api/decimer/recognize", lambda route: held.append(route))
        with self.page.expect_request("**/api/decimer/recognize"):
            rows = self._start_decimer("encode")
        with self.page.expect_event("requestfailed", predicate=lambda r: r.url.endswith("/api/decimer/recognize")):
            self.page.locator("#decimer-cancel").click()
        held[0].abort()
        expect(self.page.locator("#decimer-dialog")).to_be_visible()
        expect(self.page.locator("#decimer-consent")).to_be_checked()
        expect(self.page.locator("#decimer-start")).to_be_enabled()
        expect(rows).to_have_count(0)

    def test_decimer_drop_and_paste_upload_without_auto_sending(self):
        self._mock_decimer()
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)

        # Drop a PDF file onto the dropzone.
        self.page.evaluate("""() => {
            const dt = new DataTransfer();
            dt.items.add(new File(["%PDF-1.4\\n%%EOF"], "dropped.pdf", { type: "application/pdf" }));
            const ev = new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt });
            document.getElementById("decimer-dropzone").dispatchEvent(ev);
        }""")
        expect(self.page.locator("#decimer-picked")).to_contain_text("dropped.pdf")
        expect(self.page.locator("#decimer-consent")).to_be_enabled()
        expect(self.page.locator("#decimer-consent")).not_to_be_checked()
        expect(self.page.locator("#decimer-start")).to_be_disabled()
        self.assertEqual(self.uploads, [])

        # Check consent, then paste a PNG screenshot: consent persists for the same endpoint
        # in the current session, the pasted file appends to the queue, and upload still waits for Start.
        self.page.locator("#decimer-consent").check()
        expect(self.page.locator("#decimer-start")).to_be_enabled()
        self.page.evaluate("""() => {
            const dt = new DataTransfer();
            const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
            dt.items.add(new File([png], "", { type: "image/png" }));
            const ev = new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: dt });
            document.dispatchEvent(ev);
        }""")
        expect(self.page.locator("#decimer-picked")).to_contain_text("Queued 2 files")
        expect(self.page.locator("#decimer-preview .decimer-file-badge")).to_have_count(2)
        expect(self.page.locator("#decimer-consent")).to_be_checked()
        expect(self.page.locator("#decimer-start")).to_be_enabled()
        self.assertEqual(self.uploads, [])

        # Remove the first queued PDF badge so only the pasted PNG remains, then start.
        self.page.locator("#decimer-preview .decimer-file-badge-remove").first.click()
        expect(self.page.locator("#decimer-picked")).to_contain_text("8 B")
        self.page.locator("#decimer-start").click()
        expect(self.page.locator("#decimer-results .decimer-row")).to_have_count(2)
        self.assertEqual(len(self.uploads), 1)
        self.assertEqual(self.uploads[0].post_data_buffer, bytes([137, 80, 78, 71, 13, 10, 26, 10]))

    def test_decimer_triage_toolbar_and_discard_guards(self):
        self._mock_decimer()
        crop = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
                "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
        self.decimer_event = {
            "type": "done", "pages": 2, "pages_processed": 2, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": 0, "page": 1, "smiles": "CC(=O)Oc1ccccc1C(=O)O", "confidence": 0.96,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": crop},
                {"index": 1, "page": 1, "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "confidence": 0.62,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": crop},
                {"index": 0, "page": 2, "smiles": "c1ccccc1", "confidence": 0.91,
                 "valid": True, "incomplete": False, "is_structure": False, "crop": crop},
                {"index": 1, "page": 2, "smiles": "OC(=O)c1ccccc1", "confidence": 0.95,
                 "valid": True, "incomplete": True, "is_structure": True, "crop": None},
            ],
        }
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(4)
        expect(self.page.locator("#decimer-toolbar")).to_be_visible()
        expect(self.page.locator("#decimer-filter-flagged")).to_contain_text("(3)")

        # Select high-confidence: only row 0 qualifies (conf >= 0.8, valid, complete, is_structure !== false).
        self.page.locator("#decimer-select-high").click()
        expect(rows.nth(0).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(1).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(2).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(3).get_by_role("checkbox")).to_be_disabled()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(1)")

        # Toggle Flagged only: clean row 0 is hidden, but its checked state and apply count are preserved.
        flagged_btn = self.page.locator("#decimer-filter-flagged")
        flagged_btn.click()
        expect(flagged_btn).to_have_attribute("aria-pressed", "true")
        expect(rows.nth(0)).to_be_hidden()
        expect(rows.nth(1)).to_be_visible()
        expect(rows.nth(2)).to_be_visible()
        expect(rows.nth(3)).to_be_visible()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(1)")

        # Toggle back and verify Select all valid & Clear selection.
        flagged_btn.click()
        expect(flagged_btn).to_have_attribute("aria-pressed", "false")
        expect(rows.nth(0)).to_be_visible()
        expect(rows.nth(0).get_by_role("checkbox")).to_be_checked()

        self.page.locator("#decimer-select-valid").click()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(3)")
        self.page.locator("#decimer-clear-selection").click()
        expect(self.page.locator("#decimer-apply")).to_be_disabled()

        # Discard confirmation guards: dismissing keeps rows open on Esc, Close, and Choose another file.
        prompts = []
        accept_next = [False]

        def handle_dialog(dlg):
            prompts.append(dlg.message)
            if accept_next[0]:
                dlg.accept()
            else:
                dlg.dismiss()

        self.page.on("dialog", handle_dialog)
        self.page.keyboard.press("Escape")
        self.page.locator("#decimer-close").click()
        self.page.locator("#decimer-reset").click()
        self.assertEqual(len(prompts), 3)
        expect(self.page.locator("#decimer-dialog")).to_be_visible()
        expect(rows).to_have_count(4)

        accept_next[0] = True
        self.page.locator("#decimer-close").click()
        expect(self.page.locator("#decimer-dialog")).to_be_hidden()

    def test_decimer_sends_selected_molecules_to_molecular_studio(self):
        self._mock_decimer()
        self.page.route("**/static/studio.html*", lambda route: route.fulfill(
            content_type="text/html",
            body="""<!doctype html><html><body><script>
                window.addEventListener("message", (ev) => {
                    if (ev.data && ev.data.kind === "studio-start") {
                        window.__studioStart = ev.data;
                        parent.postMessage({
                            kind: "studio-import",
                            target: ev.data.target,
                            molecules: ev.data.molecules,
                        }, location.origin);
                    }
                });
                parent.postMessage({ kind: "studio-ready" }, location.origin);
            </script></body></html>""",
        ))
        self.page.locator("#tab-btn-scaffold").click()
        rows = self._start_decimer("scaffold")
        expect(rows).to_have_count(2)
        expect(self.page.locator("#decimer-studio")).to_be_enabled()
        rows.first.locator(".decimer-name-input").fill("StudioBenzoic")
        self.page.locator("#decimer-studio").click()
        expect(self.page.locator("#decimer-dialog")).to_be_hidden()
        expect(self.page.locator("#scaffold-smiles-input")).to_have_value("StudioBenzoic,OC(=O)c1ccccc1")

    def test_decimer_preview_thumbnail_pdf_badge_and_object_url_revocation(self):
        self._mock_decimer()
        self.page.evaluate("""() => {
            window.__createdUrls = [];
            window.__revokedUrls = [];
            const origCreate = URL.createObjectURL.bind(URL);
            const origRevoke = URL.revokeObjectURL.bind(URL);
            URL.createObjectURL = (blob) => {
                const url = origCreate(blob);
                window.__createdUrls.push(url);
                return url;
            };
            URL.revokeObjectURL = (url) => {
                window.__revokedUrls.push(url);
                return origRevoke(url);
            };
        }""")
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)

        png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        self.page.evaluate("""(b64) => {
            const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const dt = new DataTransfer();
            dt.items.add(new File([bytes], "mol1.png", { type: "image/png" }));
            document.dispatchEvent(new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: dt }));
        }""", png_b64)
        thumb = self.page.locator("#decimer-preview img.decimer-preview-thumb")
        expect(thumb).to_be_visible()
        self.assertGreater(thumb.evaluate("el => el.naturalWidth"), 0)
        thumb_box = thumb.bounding_box()
        privacy_box = self.page.locator('#decimer-upload [data-i18n="decimer.privacy"]').bounding_box()
        self.assertIsNotNone(thumb_box)
        self.assertIsNotNone(privacy_box)
        self.assertLess(thumb_box["y"], privacy_box["y"])
        self.assertEqual(self.page.evaluate("window.__createdUrls.length"), 1)
        self.assertEqual(self.page.evaluate("window.__revokedUrls.length"), 0)

        # Appending a PDF switches from single-image thumbnail to compact queue badges and revokes the object URL.
        self.page.locator("#decimer-file").set_input_files({
            "name": "patent.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        expect(thumb).to_have_count(0)
        badges = self.page.locator("#decimer-preview .decimer-file-badge")
        expect(badges).to_have_count(2)
        expect(badges.nth(1)).to_contain_text("PDF")
        expect(badges.nth(1)).to_contain_text("patent.pdf")
        self.assertEqual(
            self.page.evaluate("window.__revokedUrls"),
            self.page.evaluate("window.__createdUrls"),
        )

        # Clearing queue, dropping another PNG, and closing the dialog revokes the new object URL.
        self.page.locator("#decimer-clear-queue").click()
        self.page.evaluate("""(b64) => {
            const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
            const dt = new DataTransfer();
            dt.items.add(new File([bytes], "mol2.png", { type: "image/png" }));
            document.getElementById("decimer-dropzone").dispatchEvent(
                new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt })
            );
        }""", png_b64)
        expect(thumb).to_be_visible()
        self.assertEqual(self.page.evaluate("window.__createdUrls.length"), 2)
        self.page.locator("#decimer-close").click()
        expect(self.page.locator("#decimer-dialog")).to_be_hidden()
        self.assertEqual(
            self.page.evaluate("window.__revokedUrls"),
            self.page.evaluate("window.__createdUrls"),
        )

    def test_decimer_sticky_consent_resets_on_uncheck_and_endpoint_change(self):
        self._mock_decimer()
        current_endpoint = [self.endpoint]
        self.page.route("**/api/decimer/status", lambda route: route.fulfill(json={
            "available": True, "endpoint": current_endpoint[0], "reason": None,
            "max_bytes": 100 * 1024**2, "build_command": "",
        }))

        # First file: consent starts unchecked, checking persists in sessionStorage for endpoint A.
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files({
            "name": "a.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        consent = self.page.locator("#decimer-consent")
        start = self.page.locator("#decimer-start")
        expect(consent).not_to_be_checked()
        expect(start).to_be_disabled()
        consent.check()
        expect(start).to_be_enabled()
        self.assertEqual(self.uploads, [])

        # Closing and reopening for the same endpoint keeps consent checked on the next file.
        self.page.locator("#decimer-close").click()
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files({
            "name": "b.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        expect(consent).to_be_checked()
        expect(start).to_be_enabled()
        self.assertEqual(self.uploads, [])

        # Unchecking clears persisted consent.
        consent.uncheck()
        expect(start).to_be_disabled()
        self.page.locator("#decimer-close").click()
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files({
            "name": "c.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        expect(consent).not_to_be_checked()
        consent.check()
        self.page.locator("#decimer-close").click()

        # Changing config.endpoint clears stored consent.
        current_endpoint[0] = "http://127.0.0.1:9999"
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text("http://127.0.0.1:9999")
        self.page.locator("#decimer-file").set_input_files({
            "name": "d.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        expect(consent).not_to_be_checked()
        expect(start).to_be_disabled()

    def test_decimer_multipage_duplicates_page_filter_and_inline_naming(self):
        self._mock_decimer()
        canon_map = {"CCO": "CCO", "OCC": "CCO", "CC(=O)O": "CC(=O)O", "c1ccccc1": "c1ccccc1", "CCC": "CCC"}
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {
                    "smiles": smi,
                    "canonical_smiles": canon_map.get(smi, smi),
                    "eligible": True,
                    "reason": "OK",
                    "svg": "",
                }
                for smi in payload["smiles"]
            ],
        })
        self.decimer_event = {
            "type": "done", "pages": 2, "pages_processed": 2, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": 0, "page": 1, "smiles": "CCO", "confidence": 0.96,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 1, "page": 1, "smiles": "CC(=O)O", "confidence": 0.65,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 0, "page": 2, "smiles": "OCC", "confidence": 0.94,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 1, "page": 2, "smiles": "c1ccccc1", "confidence": 0.92,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
            ],
        }
        draft = self.page.locator("#encode-smiles-input")
        draft.fill("Ethanol,CO")
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(4)

        # Clean high-confidence non-duplicate rows (0 and 3) are auto-checked; flagged (1) and duplicate (2) are unchecked.
        expect(rows.nth(0).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(1).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(2).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(3).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(2).locator(".decimer-dup-badge")).to_contain_text("Page 1 · Structure 1")
        expect(self.page.locator("#decimer-apply")).to_contain_text("(2)")

        # Page filter composes with Flagged only and updates counts & empty state.
        page_filter = self.page.locator("#decimer-page-filter")
        flagged_btn = self.page.locator("#decimer-filter-flagged")
        filter_empty = self.page.locator("#decimer-filter-empty")
        expect(page_filter).to_be_visible()
        page_filter.select_option("2")
        expect(rows.nth(0)).to_be_hidden()
        expect(rows.nth(1)).to_be_hidden()
        expect(rows.nth(2)).to_be_visible()
        expect(rows.nth(3)).to_be_visible()
        expect(flagged_btn).to_contain_text("(0)")
        flagged_btn.click()
        expect(rows.nth(2)).to_be_hidden()
        expect(rows.nth(3)).to_be_hidden()
        expect(filter_empty).to_be_visible()
        expect(filter_empty).to_contain_text("No flagged structures on page 2.")
        page_filter.select_option("1")
        expect(filter_empty).to_be_hidden()
        expect(rows.nth(0)).to_be_hidden()
        expect(rows.nth(1)).to_be_visible()
        flagged_btn.click()
        page_filter.select_option("all")

        # Editing the duplicate row's SMILES recomputes duplicate badges and auto-checks the edited row.
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            rows.nth(2).locator(".decimer-smiles-input").fill("CCC")
        expect(rows.nth(2).locator(".decimer-dup-badge")).to_have_count(0)
        expect(rows.nth(2).get_by_role("checkbox")).to_be_checked()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(3)")

        # Inline names forward to appendReviewed (with collision suffixing and blank fallback to default ID).
        rows.nth(0).locator(".decimer-name-input").fill("Ethanol")
        rows.nth(3).locator(".decimer-name-input").fill("   ")
        self.page.locator("#decimer-apply").click()
        expect(draft).to_have_value("Ethanol,CO\nEthanol_2,CCO\npaper_p2_1,CCC\npaper_p2_2,c1ccccc1")

    def test_decimer_scoped_visible_batch_selection_and_hidden_selection_summary(self):
        self._mock_decimer()
        canon_map = {
            "CCO": "CCO",
            "OCC": "CCO",
            "CC(=O)O": "CC(=O)O",
            "c1ccccc1": "c1ccccc1",
            "[Na+].[Cl-]": "[Cl-].[Na+]",
            "CCC": "CCC",
        }
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {
                    "smiles": smi,
                    "canonical_smiles": canon_map.get(smi, smi),
                    "eligible": smi != "[Na+].[Cl-]",
                    "reason": "OK" if smi != "[Na+].[Cl-]" else "Unsupported element",
                    "svg": "",
                }
                for smi in payload["smiles"]
            ],
        })
        self.decimer_event = {
            "type": "done", "pages": 2, "pages_processed": 2, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": 0, "page": 1, "smiles": "CCO", "confidence": 0.96,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 1, "page": 1, "smiles": "CC(=O)O", "confidence": 0.65,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 0, "page": 2, "smiles": "OCC", "confidence": 0.95,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 1, "page": 2, "smiles": "c1ccccc1", "confidence": 0.92,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 2, "page": 2, "smiles": "[Na+].[Cl-]", "confidence": 0.95,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 3, "page": 2, "smiles": "CCC", "confidence": 0.60,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
            ],
        }
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(6)

        summary = self.page.locator("#decimer-selection-summary")
        summary_count = self.page.locator("#decimer-selection-count")
        clear_all_btn = self.page.locator("#decimer-clear-all")
        select_valid_btn = self.page.locator("#decimer-select-valid")
        select_high_btn = self.page.locator("#decimer-select-high")
        clear_sel_btn = self.page.locator("#decimer-clear-selection")
        page_filter = self.page.locator("#decimer-page-filter")
        flagged_btn = self.page.locator("#decimer-filter-flagged")
        apply_btn = self.page.locator("#decimer-apply")

        # Initial auto-selection: clean non-duplicate eligible rows (0 and 3) checked; no hidden selections yet.
        expect(rows.nth(0).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(1).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(2).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(3).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(4).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(5).get_by_role("checkbox")).not_to_be_checked()
        expect(summary).to_be_hidden()

        # Check row 1 on page 1 manually -> 2 selected on page 1, 1 on page 2 (total 3).
        rows.nth(1).get_by_role("checkbox").check()
        expect(apply_btn).to_contain_text("(3)")

        # Filter to page 2: footer immediately displays total and visible selected counts + Clear all.
        page_filter.select_option("2")
        expect(summary).to_be_visible()
        expect(summary_count).to_have_text("Selected 3 (1 / 4 visible)")
        expect(clear_all_btn).to_be_visible()
        expect(clear_all_btn).to_be_enabled()

        # Select high-confidence on page 2: only row 3 qualifies (excludes duplicate row 2 and warning row 4);
        # page 1 rows 0 and 1 stay checked.
        select_high_btn.click()
        expect(rows.nth(2).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(3).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(4).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(5).get_by_role("checkbox")).not_to_be_checked()
        expect(summary_count).to_have_text("Selected 3 (1 / 4 visible)")
        expect(apply_btn).to_contain_text("(3)")

        # Select all valid on page 2: selects all 4 visible rows while keeping page 1 intact (total 6).
        select_valid_btn.click()
        expect(rows.nth(2).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(3).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(4).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(5).get_by_role("checkbox")).to_be_checked()
        expect(summary_count).to_have_text("Selected 6 (4 / 4 visible)")
        expect(apply_btn).to_contain_text("(6)")

        # Clear selection on page 2: clears only visible page 2 rows; page 1 rows 0 and 1 remain checked.
        clear_sel_btn.click()
        expect(rows.nth(2).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(3).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(4).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(5).get_by_role("checkbox")).not_to_be_checked()
        expect(clear_sel_btn).to_be_disabled()
        expect(summary_count).to_have_text("Selected 2 (0 / 4 visible)")
        expect(apply_btn).to_be_enabled()
        expect(apply_btn).to_contain_text("(2)")

        # Manual per-row override still allows checking a duplicate row on page 2.
        rows.nth(2).get_by_role("checkbox").check()
        expect(summary_count).to_have_text("Selected 3 (1 / 4 visible)")

        # Filter to Flagged only on page 2: only warning row 4 and low-conf row 5 are visible.
        # Select high-confidence and Clear selection must both disable even though hidden rows satisfy them.
        flagged_btn.click()
        expect(select_valid_btn).to_be_enabled()
        expect(select_high_btn).to_be_disabled()
        expect(clear_sel_btn).to_be_disabled()
        expect(summary_count).to_have_text("Selected 3 (0 / 2 visible)")

        # Activating Clear all via keyboard clears all pages and preserves focus via ZaoFocus.
        clear_all_btn.focus()
        expect(clear_all_btn).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(summary).to_be_hidden()
        expect(clear_all_btn).to_be_disabled()
        expect(apply_btn).to_be_disabled()
        active_id = self.page.evaluate("document.activeElement?.id || document.activeElement?.tagName")
        self.assertNotEqual(active_id, "BODY")
        self.assertIn(active_id, ("decimer-reset", "decimer-select-valid", "decimer-filter-flagged", "decimer-page-filter", "decimer-close"))

        # Confirm page 1 rows are now unchecked after Clear all.
        flagged_btn.click()
        page_filter.select_option("1")
        expect(rows.nth(0).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(1).get_by_role("checkbox")).not_to_be_checked()

    def test_decimer_edit_to_duplicate_stays_unchecked_with_badge(self):
        self._mock_decimer()
        canon_map = {"CCO": "CCO", "OCC": "CCO", "CCC": "CCC"}
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {
                    "smiles": smi,
                    "canonical_smiles": canon_map.get(smi, smi),
                    "eligible": True,
                    "reason": "OK",
                    "svg": "",
                }
                for smi in payload["smiles"]
            ],
        })
        self.decimer_event = {
            "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": 0, "page": 1, "smiles": "CCO", "confidence": 0.96,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 1, "page": 1, "smiles": "CCC", "confidence": 0.65,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
            ],
        }
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(2)
        expect(rows.nth(0).get_by_role("checkbox")).to_be_checked()
        expect(rows.nth(1).get_by_role("checkbox")).not_to_be_checked()

        # Editing row 1 into a canonical duplicate of row 0 shows its duplicate badge and leaves it unchecked.
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            rows.nth(1).locator(".decimer-smiles-input").fill("OCC")
        expect(rows.nth(1).locator(".decimer-dup-badge")).to_contain_text("Page 1 · Structure 1")
        expect(rows.nth(1).get_by_role("checkbox")).not_to_be_checked()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(1)")

        # Chemist can still manually check the duplicate row if desired.
        rows.nth(1).get_by_role("checkbox").check()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(2)")

    def test_decimer_edit_in_2d_opens_openchemlib_syncs_row_and_restores_focus(self):
        self._mock_decimer()
        # Allow local static vendor bundle for offline OpenChemLib 2D editor.
        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        self.context.route(
            "**/static/vendor/openchemlib-9.26.0.js",
            lambda route: route.fulfill(path=static_dir / "vendor" / "openchemlib-9.26.0.js"),
        )
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(2)
        edit_btn = rows.first.locator(".decimer-edit-2d")
        edit_btn.focus()
        edit_btn.click()

        sv_dialog = self.page.locator("#sv-draw")
        expect(sv_dialog).to_be_visible()
        smiles_input = sv_dialog.get_by_role("textbox", name="SMILES")
        name_input = sv_dialog.get_by_role("textbox", name="Molecule name")
        expect(smiles_input).to_be_enabled(timeout=15000)
        expect(smiles_input).to_have_value("OC(=O)c1ccccc1")
        expect(name_input).to_have_value("paper_p1_1")

        name_input.fill("RepairedAcid")
        smiles_input.fill("CCN")
        smiles_input.press("Enter")
        apply_btn = sv_dialog.get_by_role("button", name="Use structure")
        expect(apply_btn).to_be_enabled()
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/inspect") and "CCN" in r.request.post_data_json["smiles"]
        ):
            apply_btn.click()

        expect(sv_dialog).to_have_count(0)
        expect(self.page.locator("#decimer-dialog")).to_be_visible()
        expect(edit_btn).to_be_focused()
        expect(rows.first.locator(".decimer-name-input")).to_have_value("RepairedAcid")
        expect(rows.first.locator(".decimer-smiles-input")).to_have_value("CCN")
        expect(rows.first.get_by_role("checkbox")).to_be_checked()

        # Re-open and press Escape: only #sv-draw closes and focus returns to the triggering Edit in 2D button.
        edit_btn.click()
        expect(sv_dialog).to_be_visible()
        self.page.keyboard.press("Escape")
        expect(sv_dialog).to_have_count(0)
        expect(self.page.locator("#decimer-dialog")).to_be_visible()
        expect(edit_btn).to_be_focused()

    def test_decimer_multifile_queue_sequential_upload_source_tags_and_add_more_files(self):
        self._mock_decimer()
        in_flight = [0]
        max_concurrent = [0]
        call_index = [0]
        smiles_by_call = ["CCO", "CCC", "CCCC", "c1ccccc1"]

        def sequential_recognize(route):
            in_flight[0] += 1
            max_concurrent[0] = max(max_concurrent[0], in_flight[0])
            idx = call_index[0]
            call_index[0] += 1
            self.uploads.append(route.request)
            smi = smiles_by_call[idx]
            event = {
                "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
                "warnings": [],
                "results": [
                    {"index": 0, "page": 1, "smiles": smi, "confidence": 0.95,
                     "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                ],
            }
            body = '{"type":"progress","stage":"recognise","count":1}\n' + json.dumps(event) + "\n"
            in_flight[0] -= 1
            route.fulfill(content_type="application/x-ndjson", body=body)

        self.page.route("**/api/decimer/recognize", sequential_recognize)
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)

        file_input = self.page.locator("#decimer-file")
        expect(file_input).to_have_attribute("multiple", "")

        # Select 3 supported files plus 1 unsupported text file: valid files enqueue and rejected file is reported.
        file_input.set_input_files([
            {"name": "fig1.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n1"},
            {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"ignore me"},
            {"name": "fig2.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n2"},
            {"name": "paper3.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF"},
        ])
        expect(self.page.locator("#decimer-picked")).to_contain_text("Queued 3 files")
        expect(self.page.locator("#decimer-status")).to_contain_text("notes.txt")
        self.assertEqual(self.uploads, [])

        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()

        rows = self.page.locator("#decimer-results .decimer-row")
        expect(rows).to_have_count(3)
        self.assertEqual(len(self.uploads), 3)
        self.assertEqual(max_concurrent[0], 1)
        expect(rows.nth(0).locator(".decimer-source-badge")).to_have_text("fig1.png")
        expect(rows.nth(1).locator(".decimer-source-badge")).to_have_text("fig2.png")
        expect(rows.nth(2).locator(".decimer-source-badge")).to_have_text("paper3.pdf")

        # Edit row 0, then click Add more files -> prior rows and edits are preserved while file 4 appends.
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            rows.nth(0).locator(".decimer-smiles-input").fill("CCN")
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_have_value("CCN")

        self.page.locator("#decimer-add-files").click()
        expect(self.page.locator("#decimer-upload")).to_be_visible()
        expect(self.page.locator("#decimer-back-to-review")).to_be_visible()

        # Back to review returns without clearing rows.
        self.page.locator("#decimer-back-to-review").click()
        expect(rows).to_have_count(3)
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_have_value("CCN")

        # Add a 4th file and verify append preserves prior rows + edits.
        self.page.locator("#decimer-add-files").click()
        file_input.set_input_files([
            {"name": "fig4.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n4"},
        ])
        expect(self.page.locator("#decimer-consent")).to_be_checked()
        self.page.locator("#decimer-start").click()
        expect(rows).to_have_count(4)
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_have_value("CCN")
        expect(rows.nth(3).locator(".decimer-source-badge")).to_have_text("fig4.png")
        expect(rows.nth(3).locator(".decimer-smiles-input")).to_have_value("c1ccccc1")

    def test_decimer_multifile_queue_cancel_stops_remaining_files(self):
        self._mock_decimer()
        held = []
        calls = [0]

        def recognize(route):
            calls[0] += 1
            if calls[0] == 1:
                event = {
                    "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
                    "warnings": [],
                    "results": [
                        {"index": 0, "page": 1, "smiles": "CCO", "confidence": 0.96,
                         "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                    ],
                }
                route.fulfill(content_type="application/x-ndjson", body=json.dumps(event) + "\n")
            else:
                held.append(route)

        self.page.route("**/api/decimer/recognize", recognize)
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files([
            {"name": "first.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n1"},
            {"name": "second.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n2"},
            {"name": "third.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n3"},
        ])
        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()

        # Review opens as soon as file 1 completes while file 2 is in flight with compact progress banner.
        rows = self.page.locator("#decimer-results .decimer-row")
        expect(rows).to_have_count(1)
        expect(self.page.locator("#decimer-progress")).to_have_class(re.compile(r"\bis-compact\b"))
        expect(self.page.locator("#decimer-progress-queue")).to_contain_text("File 2 / 3")
        stop_btn = self.page.locator("#decimer-stop-remaining")
        expect(stop_btn).to_be_visible()
        with self.page.expect_event("requestfailed", predicate=lambda r: r.url.endswith("/api/decimer/recognize")):
            stop_btn.click()
        held[0].abort()
        self.assertEqual(calls[0], 2)
        expect(rows).to_have_count(1)
        expect(rows.first.locator(".decimer-source-badge")).to_have_text("first.png")
        expect(self.page.locator("#decimer-status")).to_contain_text("Cancelled remaining queue")
        expect(self.page.locator("#decimer-progress")).to_be_hidden()

    def test_decimer_chunks_local_inspect_requests_at_36_smiles(self):
        self._mock_decimer()
        inspect_chunk_sizes = []

        def tracking_inspect(route, payload):
            inspect_chunk_sizes.append(len(payload["smiles"]))
            route.fulfill(json={
                "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
                "items": [
                    {"smiles": smi, "canonical_smiles": smi, "eligible": True, "reason": "OK", "svg": ""}
                    for smi in payload["smiles"]
                ],
            })

        self.inspect_handler = tracking_inspect
        self.decimer_event = {
            "type": "done", "pages": 2, "pages_processed": 2, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": i, "page": 1 if i < 20 else 2, "smiles": "C" * (i + 1), "confidence": 0.95,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None}
                for i in range(40)
            ],
        }
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(40)
        expect(self.page.locator("#decimer-apply")).to_contain_text("(40)")
        self.assertEqual(inspect_chunk_sizes, [36, 4])

    def test_decimer_2d_edit_shows_reference_crop_zoom_and_rejects_non_png(self):
        self._mock_decimer()
        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        self.context.route(
            "**/static/vendor/openchemlib-9.26.0.js",
            lambda route: route.fulfill(path=static_dir / "vendor" / "openchemlib-9.26.0.js"),
        )
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(2)
        rows.first.locator(".decimer-edit-2d").click()

        sv_dialog = self.page.locator("#sv-draw")
        expect(sv_dialog).to_be_visible()
        expect(sv_dialog).to_have_class(re.compile(r"\bsv-dialog-wide\b"))
        expect(sv_dialog.locator("input[aria-label='SMILES']")).to_be_enabled()
        ref_pane = sv_dialog.locator(".sv-reference-pane")
        ref_viewport = sv_dialog.locator(".sv-reference-viewport")
        ref_img = sv_dialog.locator("img.sv-reference-img")
        zoom_btn = sv_dialog.locator(".sv-reference-zoom")
        expect(ref_pane).to_be_visible()
        expect(ref_viewport).to_be_visible()
        expect(ref_viewport).to_have_attribute("tabindex", "0")
        expect(ref_viewport).to_have_attribute("role", "region")
        expect(ref_viewport).to_have_attribute("aria-labelledby", "sv-reference-title")
        expect(sv_dialog.locator("#sv-reference-title")).to_be_visible()
        expect(ref_img).to_be_visible()
        expect(zoom_btn).to_have_attribute("aria-pressed", "false")
        initial_zoom_label = zoom_btn.text_content()

        zoom_btn.click()
        expect(zoom_btn).to_have_attribute("aria-pressed", "true")
        expect(zoom_btn).to_have_text(initial_zoom_label)
        expect(ref_pane).to_have_class(re.compile(r"\bis-zoomed\b"))

        self.page.wait_for_function(
            "() => { const el = document.querySelector('#sv-draw .sv-reference-viewport');"
            " return !!el && el.scrollWidth > el.clientWidth && el.scrollHeight > el.clientHeight; }",
            timeout=3000,
        )
        self.page.keyboard.press("Tab")
        expect(ref_viewport).to_be_focused()
        for key, prop in (("ArrowRight", "scrollLeft"), ("ArrowDown", "scrollTop")):
            for _ in range(5):
                self.page.keyboard.press(key)
                self.page.wait_for_timeout(120)
                if ref_viewport.evaluate(f"el => el.{prop}") > 0:
                    break
        scrolled = ref_viewport.evaluate("el => ({ left: el.scrollLeft, top: el.scrollTop })")
        self.assertGreater(scrolled["left"], 0)
        self.assertGreater(scrolled["top"], 0)

        zoom_btn.click()
        expect(zoom_btn).to_have_attribute("aria-pressed", "false")
        expect(zoom_btn).to_have_text(initial_zoom_label)
        reset_scroll = ref_viewport.evaluate("el => ({ left: el.scrollLeft, top: el.scrollTop })")
        self.assertEqual(reset_scroll, {"left": 0, "top": 0})

        self.page.keyboard.press("Escape")
        expect(sv_dialog).to_have_count(0)

        # Non-PNG data URLs must be rejected by StudioViewer.draw().
        self.page.evaluate("""() => {
            window.StudioViewer.draw({
                smiles: "CCO",
                name: "Test",
                referenceImage: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
                onApply: () => {},
            });
        }""")
        expect(sv_dialog).to_be_visible()
        expect(sv_dialog.locator(".sv-reference-pane")).to_have_count(0)
        self.page.keyboard.press("Escape")
        expect(sv_dialog).to_have_count(0)

    def test_decimer_sort_next_flagged_revert_ocr_and_panel_duplicates(self):
        self._mock_decimer()
        canon_map = {"CCO": "CCO", "OCC": "CCO", "c1ccccc1": "c1ccccc1", "CC(=O)O": "CC(=O)O", "CCC": "CCC", "CCN": "CCN"}
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "inspected": len(payload["smiles"]), "total_received": len(payload["smiles"]),
            "items": [
                {"smiles": smi, "canonical_smiles": canon_map.get(smi, smi), "eligible": True, "reason": "OK", "svg": ""}
                for smi in payload["smiles"]
            ],
        })
        self.decimer_event = {
            "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": 0, "page": 1, "smiles": "OCC", "confidence": 0.96,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 1, "page": 1, "smiles": "c1ccccc1", "confidence": 0.92,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 2, "page": 1, "smiles": "CC(=O)O", "confidence": 0.55,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                {"index": 3, "page": 1, "smiles": "CCC", "confidence": 0.72,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
            ],
        }
        draft = self.page.locator("#encode-smiles-input")
        draft.fill("Existing,CCO")
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(4)

        # Row 0 (OCC -> CCO) matches existing target-panel molecule: badge shown and unchecked by default.
        expect(rows.nth(0).locator(".decimer-panel-dup-badge")).to_contain_text("Already in Encode")
        expect(rows.nth(0).get_by_role("checkbox")).not_to_be_checked()
        expect(rows.nth(1).get_by_role("checkbox")).to_be_checked()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(1)")

        # Sort by lowest confidence first: order becomes 0.55 (CC(=O)O), 0.72 (CCC), 0.92 (c1ccccc1), 0.96 (OCC).
        self.page.locator("#decimer-sort").select_option("confidence-asc")
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_have_value("CC(=O)O")
        expect(rows.nth(1).locator(".decimer-smiles-input")).to_have_value("CCC")
        expect(rows.nth(2).locator(".decimer-smiles-input")).to_have_value("c1ccccc1")
        expect(rows.nth(3).locator(".decimer-smiles-input")).to_have_value("OCC")

        # Next flagged cycles focus through visible flagged rows (rows 0 and 1 in sorted order).
        next_flagged = self.page.locator("#decimer-next-flagged")
        expect(next_flagged).to_be_enabled()
        next_flagged.click()
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_be_focused()
        next_flagged.click()
        expect(rows.nth(1).locator(".decimer-smiles-input")).to_be_focused()
        next_flagged.click()
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_be_focused()

        # Editing SMILES reveals Revert to OCR; clicking restores original OCR SMILES and re-validates.
        revert_btn = rows.nth(0).locator(".decimer-revert")
        expect(revert_btn).to_be_hidden()
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect") and "CCN" in r.request.post_data_json["smiles"]):
            rows.nth(0).locator(".decimer-smiles-input").fill("CCN")
        expect(revert_btn).to_be_visible()
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect") and "CC(=O)O" in r.request.post_data_json["smiles"]):
            revert_btn.click()
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_have_value("CC(=O)O")
        expect(revert_btn).to_be_hidden()
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_be_focused()

    def test_decimer_progress_7_stages_count_queue_and_elapsed_timer(self):
        self._mock_decimer()
        self.page.evaluate("""() => {
            const origFetch = window.fetch.bind(window);
            const enc = new TextEncoder();
            window.__decimerStream = null;
            window.fetch = (input, init) => {
                const url = typeof input === "string" ? input : input.url;
                if (url && url.includes("/api/decimer/recognize")) {
                    let controllerRef = null;
                    const stream = new ReadableStream({
                        start(controller) { controllerRef = controller; },
                    });
                    window.__decimerStream = {
                        push(text) { controllerRef.enqueue(enc.encode(text)); },
                        close() { controllerRef.close(); },
                    };
                    return Promise.resolve(new Response(stream, {
                        status: 200,
                        headers: { "Content-Type": "application/x-ndjson" },
                    }));
                }
                return origFetch(input, init);
            };
        }""")

        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files({
            "name": "large.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n%%EOF",
        })
        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()

        progress = self.page.locator("#decimer-progress")
        expect(progress).to_be_visible()
        expect(self.page.locator("#decimer-stages li")).to_have_count(7)
        upload_li = self.page.locator('#decimer-stages li[data-stage="upload"]')
        expect(upload_li).to_have_attribute("aria-current", "step")
        expect(upload_li.locator(".decimer-stage-state")).to_have_text("")
        expect(self.page.locator("#decimer-progress-queue")).to_contain_text("File 1 / 1 · large.pdf")

        # Elapsed timer ticks past 0:00 while waiting.
        expect(self.page.locator("#decimer-progress-elapsed")).not_to_have_text("0:00", timeout=3000)

        # Advance to segment so upload/queued/render become .is-done with ✓ marker and localized sr-only text.
        mid_chunk = "\n".join([
            '{"type":"progress","stage":"queued","count":0}',
            '{"type":"progress","stage":"render","count":0}',
            '{"type":"progress","stage":"segment","count":2}',
        ]) + "\n"
        self.page.evaluate("chunk => window.__decimerStream.push(chunk)", mid_chunk)

        segment_li = self.page.locator('#decimer-stages li[data-stage="segment"]')
        expect(segment_li).to_have_attribute("aria-current", "step")
        expect(segment_li).to_have_class(re.compile(r"\bis-active\b"))
        expect(segment_li.locator(".decimer-stage-state")).to_have_text("")
        self.assertIsNone(segment_li.locator(".decimer-stage-state").get_attribute("data-i18n"))

        for done_stage in ("upload", "queued", "render"):
            li = self.page.locator(f'#decimer-stages li[data-stage="{done_stage}"]')
            expect(li).to_have_class(re.compile(r"\bis-done\b"))
            self.assertIsNone(li.get_attribute("aria-current"))
            marker_info = li.locator(".decimer-stage-marker").evaluate("""el => ({
                ariaHidden: el.getAttribute("aria-hidden"),
                display: getComputedStyle(el).display,
                beforeContent: getComputedStyle(el, "::before").content,
            })""")
            self.assertEqual(marker_info["ariaHidden"], "true")
            self.assertNotEqual(marker_info["display"], "none")
            self.assertIn("✓", marker_info["beforeContent"])
            state_el = li.locator(".decimer-stage-state")
            expect(state_el).to_have_attribute("data-i18n", "decimer.stage_done")
            expect(state_el).to_have_text(" (Completed)")

        # Mid-run language switch preserves child spans and re-translates labels + active completion text.
        self.page.evaluate('() => window.ZAO_I18N.setLang("zh", false)')
        expect(self.page.locator("#decimer-stages .decimer-stage-marker")).to_have_count(7)
        expect(self.page.locator("#decimer-stages .decimer-stage-state")).to_have_count(7)
        expect(upload_li.locator(".decimer-stage-label")).to_have_text("上传")
        expect(upload_li.locator(".decimer-stage-state")).to_have_text("（已完成）")
        expect(segment_li.locator(".decimer-stage-label")).to_have_text("分割")
        expect(segment_li.locator(".decimer-stage-state")).to_have_text("")
        self.assertIsNone(segment_li.locator(".decimer-stage-state").get_attribute("data-i18n"))

        self.page.evaluate('() => window.ZAO_I18N.setLang("en", false)')
        expect(upload_li.locator(".decimer-stage-label")).to_have_text("Upload")
        expect(upload_li.locator(".decimer-stage-state")).to_have_text(" (Completed)")

        # Finish remaining stages and emit done event; stopProgress() clears state classes and sr-only text.
        end_chunk = "\n".join([
            '{"type":"progress","stage":"recognise","count":2}',
            '{"type":"progress","stage":"check","count":2}',
            '{"type":"progress","stage":"crops","count":2}',
            json.dumps(self.decimer_event),
        ]) + "\n"
        self.page.evaluate("""chunk => {
            window.__decimerStream.push(chunk);
            window.__decimerStream.close();
        }""", end_chunk)
        expect(self.page.locator("#decimer-results .decimer-row")).to_have_count(2)
        expect(progress).to_be_hidden()

        cleared = self.page.locator("#decimer-stages li").evaluate_all("""items => items.map(li => {
            const st = li.querySelector(".decimer-stage-state");
            return {
                done: li.classList.contains("is-done"),
                active: li.classList.contains("is-active"),
                ariaCurrent: li.getAttribute("aria-current"),
                stateText: st ? st.textContent : null,
                stateI18n: st ? st.getAttribute("data-i18n") : null,
            };
        })""")
        for item in cleared:
            self.assertFalse(item["done"])
            self.assertFalse(item["active"])
            self.assertIsNone(item["ariaCurrent"])
            self.assertEqual(item["stateText"], "")
            self.assertIsNone(item["stateI18n"])

    def test_decimer_progressive_queue_append_remove_and_clear(self):
        self._mock_decimer()
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)

        # 1) Drop a PDF
        self.page.evaluate("""() => {
            const dt = new DataTransfer();
            dt.items.add(new File(["%PDF-1.4\\n%%EOF"], "doc1.pdf", { type: "application/pdf" }));
            document.getElementById("decimer-dropzone").dispatchEvent(
                new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt })
            );
        }""")
        expect(self.page.locator("#decimer-picked")).to_contain_text("doc1.pdf")
        expect(self.page.locator("#decimer-preview .decimer-file-badge")).to_have_count(1)

        # 2) Pick a PNG -> appends to 2
        self.page.locator("#decimer-file").set_input_files({
            "name": "fig2.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n2",
        })
        expect(self.page.locator("#decimer-picked")).to_contain_text("Queued 2 files")
        expect(self.page.locator("#decimer-preview .decimer-file-badge")).to_have_count(2)

        # 3) Paste a screenshot -> appends to 3
        self.page.evaluate("""() => {
            const dt = new DataTransfer();
            const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
            dt.items.add(new File([png], "clip3.png", { type: "image/png" }));
            document.dispatchEvent(new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: dt }));
        }""")
        expect(self.page.locator("#decimer-picked")).to_contain_text("Queued 3 files")
        badges = self.page.locator("#decimer-preview .decimer-file-badge")
        expect(badges).to_have_count(3)

        self.page.locator("#decimer-consent").check()
        expect(self.page.locator("#decimer-start")).to_be_enabled()

        # Remove middle badge (fig2.png) -> drops to 2 and keeps consent/start enabled.
        badges.nth(1).locator(".decimer-file-badge-remove").click()
        expect(self.page.locator("#decimer-picked")).to_contain_text("Queued 2 files")
        expect(badges).to_have_count(2)
        expect(badges.nth(0)).to_contain_text("doc1.pdf")
        expect(badges.nth(1)).to_contain_text("clip3.png")
        expect(self.page.locator("#decimer-start")).to_be_enabled()

        # Clear queue -> empties queue and disables start & consent.
        self.page.locator("#decimer-clear-queue").click()
        expect(self.page.locator("#decimer-picked")).to_be_hidden()
        expect(badges).to_have_count(0)
        expect(self.page.locator("#decimer-start")).to_be_disabled()
        expect(self.page.locator("#decimer-consent")).to_be_disabled()

    def test_decimer_multifile_unique_source_prefixed_names_in_panel_and_studio(self):
        self._mock_decimer()
        calls = [0]
        smiles_by_call = ["CCO", "CCC", "CCCC"]

        def multi_recognize(route):
            idx = calls[0]
            calls[0] += 1
            event = {
                "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
                "warnings": [],
                "results": [
                    {"index": 0, "page": 1, "smiles": smiles_by_call[idx], "confidence": 0.96,
                     "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                ],
            }
            route.fulfill(content_type="application/x-ndjson", body=json.dumps(event) + "\n")

        self.page.route("**/api/decimer/recognize", multi_recognize)
        self.page.route("**/static/studio.html*", lambda route: route.fulfill(
            content_type="text/html",
            body="""<!doctype html><html><body><script>
                window.addEventListener("message", (ev) => {
                    if (ev.data && ev.data.kind === "studio-start") {
                        parent.postMessage({
                            kind: "studio-import",
                            target: ev.data.target,
                            molecules: ev.data.molecules,
                        }, location.origin);
                    }
                });
                parent.postMessage({ kind: "studio-ready" }, location.origin);
            </script></body></html>""",
        ))

        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files([
            {"name": "alpha.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n1"},
            {"name": "beta (final).png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n2"},
            {"name": "alpha.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n3"},
        ])
        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()

        rows = self.page.locator("#decimer-results .decimer-row")
        expect(rows).to_have_count(3)
        expect(rows.nth(0).locator(".decimer-name-input")).to_have_value("alpha_p1_1")
        expect(rows.nth(1).locator(".decimer-name-input")).to_have_value("beta_final_p1_1")
        expect(rows.nth(2).locator(".decimer-name-input")).to_have_value("alpha_2_p1_1")
        expect(self.page.locator("#decimer-apply")).to_contain_text("(3)")

        # Send to Studio and verify distinct names arrive without collisions.
        self.page.locator("#decimer-studio").click()
        expect(self.page.locator("#decimer-dialog")).to_be_hidden()
        expect(self.page.locator("#encode-smiles-input")).to_have_value(
            "alpha_p1_1,CCO\nbeta_final_p1_1,CCC\nalpha_2_p1_1,CCCC"
        )

    def test_decimer_source_filter_multi_image_and_source_scoped_page_filter_multi_pdf(self):
        self._mock_decimer()
        events = [
            {
                "type": "done", "pages": 2, "pages_processed": 2, "truncated": False, "structures_dropped": 0,
                "warnings": [],
                "results": [
                    {"index": 0, "page": 1, "smiles": "CCO", "confidence": 0.96, "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                    {"index": 0, "page": 2, "smiles": "CCC", "confidence": 0.62, "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                ],
            },
            {
                "type": "done", "pages": 3, "pages_processed": 3, "truncated": False, "structures_dropped": 0,
                "warnings": [],
                "results": [
                    {"index": 0, "page": 1, "smiles": "CCCC", "confidence": 0.95, "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                    {"index": 0, "page": 3, "smiles": "CCCCC", "confidence": 0.95, "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                ],
            },
            {
                "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
                "warnings": [],
                "results": [
                    {"index": 0, "page": 1, "smiles": "c1ccccc1", "confidence": 0.95, "valid": True, "incomplete": False, "is_structure": True, "crop": None},
                ],
            },
        ]
        call_idx = [0]

        def recognize(route):
            ev = events[call_idx[0]]
            call_idx[0] += 1
            route.fulfill(content_type="application/x-ndjson", body=json.dumps(ev) + "\n")

        self.page.route("**/api/decimer/recognize", recognize)
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files([
            {"name": "docA.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\nA"},
            {"name": "docB.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\nB"},
            {"name": "imgC.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\nC"},
        ])
        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()

        rows = self.page.locator("#decimer-results .decimer-row")
        expect(rows).to_have_count(5)
        source_filter = self.page.locator("#decimer-source-filter")
        page_filter = self.page.locator("#decimer-page-filter")
        expect(source_filter).to_be_visible()
        expect(page_filter).to_be_visible()

        # Select docB.pdf -> page options scope strictly to pages 1 and 3 (no page 2).
        source_options = source_filter.locator("option").evaluate_all("opts => opts.map(o => ({ value: o.value, text: o.textContent }))")
        doc_b_val = next(o["value"] for o in source_options if "docB.pdf" in o["text"])
        img_c_val = next(o["value"] for o in source_options if "imgC.png" in o["text"])

        source_filter.select_option(doc_b_val)
        expect(rows.nth(0)).to_be_hidden()
        expect(rows.nth(1)).to_be_hidden()
        expect(rows.nth(2)).to_be_visible()
        expect(rows.nth(3)).to_be_visible()
        expect(rows.nth(4)).to_be_hidden()
        page_vals = page_filter.locator("option").evaluate_all("opts => opts.map(o => o.value)")
        self.assertEqual(page_vals, ["all", "1", "3"])

        page_filter.select_option("3")
        expect(rows.nth(2)).to_be_hidden()
        expect(rows.nth(3)).to_be_visible()

        # Select single-page imgC.png -> page filter hides automatically and only imgC row is visible.
        source_filter.select_option(img_c_val)
        expect(page_filter).to_be_hidden()
        expect(rows.nth(4)).to_be_visible()
        expect(rows.nth(3)).to_be_hidden()

    def test_decimer_streaming_inspect_chunks_and_isolated_row_edit_validation(self):
        self._mock_decimer()
        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        self.context.route(
            "**/static/vendor/openchemlib-9.26.0.js",
            lambda route: route.fulfill(path=static_dir / "vendor" / "openchemlib-9.26.0.js"),
        )
        svg_markup = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="40" height="40"/></svg>'
        held_inspect_chunks = []
        held_recognize_routes = []
        aborted_urls = []
        self.page.on("requestfailed", lambda req: aborted_urls.append(req.url))

        def streaming_inspect(route, payload):
            smiles = payload["smiles"]
            if len(smiles) == 4:
                held_inspect_chunks.append((route, payload))
                return
            route.fulfill(json={
                "inspected": len(smiles), "total_received": len(smiles),
                "items": [
                    {"smiles": smi, "canonical_smiles": smi, "eligible": True, "reason": "OK", "svg": svg_markup}
                    for smi in smiles
                ],
            })

        self.inspect_handler = streaming_inspect
        rec_calls = [0]

        def streaming_recognize(route):
            rec_calls[0] += 1
            if rec_calls[0] == 1:
                event = {
                    "type": "done", "pages": 2, "pages_processed": 2, "truncated": False, "structures_dropped": 0,
                    "warnings": [],
                    "results": [
                        {"index": i, "page": 1 if i < 20 else 2, "smiles": "C" * (i + 1), "confidence": 0.95,
                         "valid": True, "incomplete": False, "is_structure": True, "crop": None}
                        for i in range(40)
                    ],
                }
                route.fulfill(content_type="application/x-ndjson", body=json.dumps(event) + "\n")
            else:
                held_recognize_routes.append(route)

        self.page.route("**/api/decimer/recognize", streaming_recognize)
        self.page.locator("#btn-decimer-encode").click()
        expect(self.page.locator("#decimer-endpoint")).to_have_text(self.endpoint)
        self.page.locator("#decimer-file").set_input_files([
            {"name": "batch1.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n1"},
            {"name": "batch2.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4\n2"},
        ])
        self.page.locator("#decimer-consent").check()
        self.page.locator("#decimer-start").click()

        rows = self.page.locator("#decimer-results .decimer-row")
        expect(rows).to_have_count(40)

        # Chunk 1 (36 items) renders statuses + SVG previews immediately while chunk 2 (4 items) and file 2 are still held.
        expect(rows.nth(0).locator(".decimer-check")).to_have_class(re.compile(r"\beligible\b"))
        expect(rows.nth(0).locator("img.drawing")).to_be_visible()
        expect(rows.nth(35).locator(".decimer-check")).to_have_class(re.compile(r"\beligible\b"))
        expect(rows.nth(36).locator(".decimer-check")).to_contain_text("Checking locally")
        expect(self.page.locator("#decimer-apply")).to_contain_text("(36)")
        expect(self.page.locator("#decimer-progress")).to_be_visible()
        self.assertEqual(len(held_inspect_chunks), 1)
        self.assertEqual(len(held_recognize_routes), 1)

        # Edit row 0 SMILES while chunk 2 and file 2 are in flight: neither chunk 2 nor file 2 may abort.
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/inspect") and r.request.post_data_json["smiles"] == ["CCN"]
        ):
            rows.nth(0).locator(".decimer-smiles-input").fill("CCN")
        expect(rows.nth(0).locator(".decimer-check")).to_have_class(re.compile(r"\beligible\b"))
        expect(rows.nth(0).get_by_role("checkbox")).to_be_checked()

        # Revert row 0 to OCR: re-validates only row 0 without aborting chunk 2 or file 2.
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/inspect") and r.request.post_data_json["smiles"] == ["C"]
        ):
            rows.nth(0).locator(".decimer-revert").click()
        expect(rows.nth(0).locator(".decimer-smiles-input")).to_have_value("C")
        self.assertEqual(aborted_urls, [])

        # Fulfill chunk 2 and file 2: remaining 4 rows + file 2 row render cleanly.
        chunk2_route, chunk2_payload = held_inspect_chunks[0]
        chunk2_route.fulfill(json={
            "inspected": len(chunk2_payload["smiles"]), "total_received": len(chunk2_payload["smiles"]),
            "items": [
                {"smiles": smi, "canonical_smiles": smi, "eligible": True, "reason": "OK", "svg": svg_markup}
                for smi in chunk2_payload["smiles"]
            ],
        })
        expect(rows.nth(39).locator(".decimer-check")).to_have_class(re.compile(r"\beligible\b"))
        expect(self.page.locator("#decimer-apply")).to_contain_text("(40)")

        file2_event = {
            "type": "done", "pages": 1, "pages_processed": 1, "truncated": False, "structures_dropped": 0,
            "warnings": [],
            "results": [
                {"index": 0, "page": 1, "smiles": "c1ccccc1", "confidence": 0.96,
                 "valid": True, "incomplete": False, "is_structure": True, "crop": None},
            ],
        }
        held_recognize_routes[0].fulfill(content_type="application/x-ndjson", body=json.dumps(file2_event) + "\n")
        expect(rows).to_have_count(41)
        expect(self.page.locator("#decimer-progress")).to_be_hidden()
        expect(self.page.locator("#decimer-source-filter")).to_be_visible()
        expect(self.page.locator("#decimer-apply")).to_contain_text("(41)")

    def test_library_switch_blocks_a_stale_query_and_replay_loads_exact_page(self):
        self.page.locator("#tab-btn-search").click()
        select = self.page.locator("#search-query-index")
        expect(select).to_have_value("0")
        self.hold_molecule_page = True
        self.page.locator("#search-library").select_option("second")
        expect(select).to_be_disabled()
        self.page.locator("#btn-run-search").click()
        self.assertEqual(self.search_inputs, [])
        route, response = self.held_molecule_page
        self.hold_molecule_page = False
        route.fulfill(json=response)
        expect(select).to_have_value("0")

        self.records = [{
            "job_id": "stored-search", "kind": "search", "status": "done",
            "replay": {"library": "second", "query_mode": "library", "query_index": 200},
        }]
        self.page.locator("#tab-btn-history").click()
        self.page.locator(".history-item[data-id='stored-search'] summary").click()
        with self.page.expect_response(lambda response: response.url.endswith("/api/search")):
            self.page.locator("[data-replay-run='stored-search']").click()
        expect(select).to_have_value("200")
        self.assertEqual(self.search_inputs[-1]["query_index"], 200)

        self.records[0]["replay"]["library"] = "removed"
        self.page.locator("#tab-btn-history").click()
        self.page.locator(".history-item[data-id='stored-search'] summary").click()
        self.page.locator("[data-replay-run='stored-search']").click()
        expect(self.page.locator("#global-toast")).to_have_text("Library unavailable: removed")
        self.assertEqual(len(self.search_inputs), 1)

    def test_queue_updates_progress_without_replacing_focused_log_button(self):
        self.queue = {
            "running": {"job_id": "fifo", "kind": "encode", "label": "FIFO task", "job_status": "running", "progress": {"percent": 4}, "running_sec": 2},
            "queued": [],
            "background": [{"job_id": "background", "kind": "cluster", "label": "Background task", "job_status": "running"}],
            "total": 1, "active_total": 2,
        }
        self.page.locator("#tab-btn-history").click()
        toggle = self.page.locator("#btn-queue-toggle-log")
        toggle.focus()
        self.page.keyboard.press("Enter")
        expect(toggle).to_have_attribute("aria-expanded", "true")
        expect(self.page.locator("#queue-running-log-box")).to_have_text("One log line")
        expect(self.page.locator("#queue-background-list")).to_contain_text("Background task")
        expect(self.page.locator("#nav-queue-badge")).to_have_text("2")
        self.queue["running"]["progress"]["percent"] = 15
        self.page.locator("#btn-refresh-history").evaluate("button => button.click()")
        expect(self.page.locator("#queue-now-caption")).to_have_text("15%")
        expect(toggle).to_be_focused()

    def test_shortcut_help_moves_focus_and_restores_it(self):
        popover = self.page.locator("#shortcut-popover")
        help_btn = self.page.locator("#btn-shortcuts-help")
        close_btn = self.page.locator("#btn-close-shortcuts")
        palette = self.page.locator("#command-palette")

        # Pressing bare '?' while focused on a button, link, or tab must NOT open #shortcut-popover
        self.page.locator("#btn-run-encode").focus()
        self.page.keyboard.press("?")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        self.page.locator("#tab-btn-encode").focus()
        self.page.keyboard.press("?")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))

        # Alt+/ opens and closes #shortcut-popover reliably
        self.page.keyboard.press("Alt+/")
        expect(popover).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "true")
        expect(close_btn).to_be_focused()
        self.page.keyboard.press("Alt+/")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "false")
        expect(help_btn).to_be_focused()

        # Click open + click #btn-shortcuts-help again closes cleanly without reopening
        help_btn.click()
        expect(popover).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(close_btn).to_be_focused()
        help_btn.click()
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "false")

        # Click open + Escape closes and returns focus to #btn-shortcuts-help
        help_btn.click()
        expect(close_btn).to_be_focused()
        self.page.keyboard.press("Escape")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_be_focused()

        # Tab from #btn-close-shortcuts dismisses #shortcut-popover, keeps focus on next control, and re-enables Ctrl+K
        self.page.keyboard.press("Alt+/")
        expect(popover).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(close_btn).to_be_focused()
        self.page.keyboard.press("Tab")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "false")
        expect(self.page.locator("#tab-btn-encode")).to_be_focused()
        self.page.keyboard.press("Control+k")
        expect(palette).to_be_visible()
        palette.evaluate("dlg => { window.__paletteClosed = new Promise(r => dlg.addEventListener('close', () => r(true), { once: true })); }")
        self.page.keyboard.press("Escape")
        self.page.evaluate("() => window.__paletteClosed")
        expect(palette).not_to_be_visible()
        expect(self.page.locator("#tab-btn-encode")).to_be_focused()

        # Shift+Tab from #btn-close-shortcuts dismisses #shortcut-popover, keeps focus on previous control, and re-enables Ctrl+K
        self.page.keyboard.press("Alt+/")
        expect(popover).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(close_btn).to_be_focused()
        self.page.keyboard.press("Shift+Tab")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "false")
        expect(self.page.locator("#btn-shutdown")).to_be_focused()
        self.page.keyboard.press("Control+k")
        expect(palette).to_be_visible()
        palette.evaluate("dlg => { window.__paletteClosed = new Promise(r => dlg.addEventListener('close', () => r(true), { once: true })); }")
        self.page.keyboard.press("Escape")
        self.page.evaluate("() => window.__paletteClosed")
        expect(palette).not_to_be_visible()
        expect(self.page.locator("#btn-shutdown")).to_be_focused()

        self.page.keyboard.press("Alt+5")
        expect(self.page.locator("#tab-btn-scaffold")).to_be_focused()

    def test_shortcut_popover_stays_open_on_non_focusable_text_click_and_dismisses_on_tab(self):
        popover = self.page.locator("#shortcut-popover")
        help_btn = self.page.locator("#btn-shortcuts-help")

        help_btn.click()
        expect(popover).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "true")

        # Clicking non-focusable text inside the popover keeps it open for reading/copying
        self.page.locator("#shortcut-popover .shortcut-list li").first.click()
        expect(popover).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "true")

        # A subsequent Tab moves focus into page controls and dismisses the popover
        self.page.keyboard.press("Tab")
        expect(popover).to_have_class(re.compile(r"\bhidden\b"))
        expect(help_btn).to_have_attribute("aria-expanded", "false")

    def test_scrollable_regions_are_focusable(self):
        self.queue = {
            "running": {"job_id": "fifo", "kind": "encode", "label": "FIFO task", "job_status": "running", "progress": {"percent": 4}, "running_sec": 2},
            "queued": [],
            "background": [],
            "total": 1, "active_total": 1,
        }
        counts = self.page.evaluate("""() => {
            const wraps = Array.from(document.querySelectorAll('.table-wrap'));
            const logs = Array.from(document.querySelectorAll('.log-box'));
            return {
                wrapCount: wraps.length,
                wrapAllZero: wraps.every(el => el.getAttribute('tabindex') === '0'),
                logCount: logs.length,
                logAllZero: logs.every(el => el.getAttribute('tabindex') === '0'),
            };
        }""")
        self.assertEqual(counts, {"wrapCount": 9, "wrapAllZero": True, "logCount": 7, "logAllZero": True})

        self.page.locator("#tab-btn-history").click()
        self.page.locator("#btn-queue-toggle-log").click()
        qlog = self.page.locator("#queue-running-log-box")
        expect(qlog).to_have_attribute("tabindex", "0")
        qlog.focus()
        expect(qlog).to_be_focused()

    def test_recommendation_dismiss_restores_focus_inside_panel(self):
        cases = [
            ("tab-btn-encode", "panel-encode", "encode-rec-card", "btn-dismiss-encode-rec"),
            ("tab-btn-train", "panel-train", "train-rec-card", "btn-dismiss-train-rec"),
            ("tab-btn-cluster", "panel-cluster", "cluster-rec-card", "btn-dismiss-cluster-rec"),
        ]
        for tab_id, panel_id, card_id, dismiss_id in cases:
            with self.subTest(card=card_id):
                self.page.locator(f"#{tab_id}").click()
                self.page.evaluate(f"document.getElementById('{card_id}').classList.remove('hidden')")
                btn = self.page.locator(f"#{dismiss_id}")
                btn.focus()
                self.page.keyboard.press("Enter")
                expect(self.page.locator(f"#{card_id}")).to_have_class(re.compile(r"\bhidden\b"))
                state = self.page.evaluate(f"""() => {{
                    const panel = document.getElementById('{panel_id}');
                    const active = document.activeElement;
                    return {{
                        isBody: active === document.body,
                        inPanel: Boolean(active && panel && panel.contains(active)),
                        tag: active ? active.tagName : null,
                    }};
                }}""")
                self.assertFalse(state["isBody"], f"Focus dropped to BODY after dismissing {card_id}")
                self.assertTrue(state["inPanel"], f"Focus not inside {panel_id} after dismissing {card_id}: {state}")

    def test_history_replay_and_queue_inspect_focus_destination_panel(self):
        replay_cases = [
            ("rec-enc", "encode", {"save_prefix": "demo"}, "panel-encode"),
            ("rec-scaf", "scaffold", {"scaffold_type": "bemis_murcko"}, "panel-scaffold"),
            ("rec-eggen", "egmof_generate", {"num_samples": 4}, "panel-egmof"),
            ("rec-egcif", "egmof_cif", {"opt_engine": "uff"}, "panel-egmof"),
        ]
        self.records = [
            {"job_id": jid, "kind": kind, "status": "done", "replay": replay}
            for jid, kind, replay, _ in replay_cases
        ]
        for jid, _, _, expected_panel in replay_cases:
            with self.subTest(job_id=jid):
                self.page.locator("#tab-btn-history").click()
                self.page.locator(f".history-item[data-id='{jid}'] summary").click()
                self.page.locator(f"[data-replay-load='{jid}']").click()
                expect(self.page.locator(f"#{expected_panel}")).to_be_focused()

        # inspectQueueJobLog focuses destination panel
        self.queue = {
            "running": None,
            "queued": [],
            "background": [{"job_id": "background", "kind": "cluster", "label": "Background task", "job_status": "running"}],
            "total": 0, "active_total": 1,
        }
        self.page.locator("#tab-btn-history").click()
        self.page.locator("#btn-refresh-history").click()
        self.page.locator("[data-queue-inspect='background']").click()
        expect(self.page.locator("#panel-cluster")).to_be_focused()

    def test_history_row_deletion_restores_focus_deterministically(self):
        self.records = [
            {"job_id": "row-1", "kind": "encode", "status": "done", "replay": {"save_prefix": "a"}},
            {"job_id": "row-2", "kind": "encode", "status": "done", "replay": {"save_prefix": "b"}},
            {"job_id": "row-3", "kind": "encode", "status": "done", "replay": {"save_prefix": "c"}},
        ]
        self.page.locator("#tab-btn-history").click()

        # Delete first row -> focus moves to replacement row at index 0 (row-2)
        self.page.locator(".history-item[data-id='row-1'] summary").click()
        self.page.locator("[data-del='row-1']").click()
        expect(self.page.locator("[data-del='row-2']")).to_be_focused()

        # Delete last row (row-3) -> focus moves to previous remaining row (row-2)
        self.page.locator(".history-item[data-id='row-3'] summary").click()
        self.page.locator("[data-del='row-3']").click()
        expect(self.page.locator("[data-del='row-2']")).to_be_focused()

        # Delete final remaining row (row-2) -> focus moves to #panel-history
        self.page.locator("[data-del='row-2']").click()
        expect(self.page.locator("#panel-history")).to_be_focused()

    def test_theory_toc_and_anchor_focus_target_article(self):
        self.page.locator("#tab-btn-theory").click()
        toc_link = self.page.locator("#theory-toc .toc-item").nth(2)
        target_id = "th-" + toc_link.get_attribute("data-toc")
        toc_link.click()
        expect(self.page.locator(f"#{target_id}")).to_be_focused()

        internal_link = self.page.locator('#theory-body a[href^="#th-"]').first
        if internal_link.count() > 0:
            anchor_id = internal_link.get_attribute("href").lstrip("#")
            internal_link.click()
            expect(self.page.locator(f"#{anchor_id}")).to_be_focused()

    def test_shutdown_focuses_shutdown_heading(self):
        self.page.on("dialog", lambda dialog: dialog.accept())
        self.page.locator("#btn-shutdown").click()
        heading = self.page.locator("#shutdown-heading")
        expect(heading).to_be_visible()
        expect(heading).to_be_focused()

    def test_main_panels_fit_narrow_viewport(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        tab_ids = self.page.get_by_role("tab").evaluate_all("elements => elements.map(element => element.id)")
        for tab_id in tab_ids:
            with self.subTest(tab=tab_id):
                self.page.locator(f"#{tab_id}").click()
                self.assertTrue(self.page.evaluate("""() => {
                    const main = document.querySelector('main');
                    return document.documentElement.scrollWidth <= innerWidth && main.scrollWidth <= main.clientWidth;
                }"""))

    def _mock_preflight_eval(self, payload):
        smiles = payload.get("smiles") or []
        names = payload.get("names") or []
        mode = payload.get("mode") or "zao"
        ineligible = []
        rdkit_invalid = []
        removal_preview = []
        duplicate_preview = []
        dedup = []
        dedup_parents = []
        seen = {}
        collisions = {}
        breakdown = {}
        for idx, smi in enumerate(smiles):
            nm = (names[idx] if idx < len(names) and names[idx] else f"Mol_{idx + 1}")
            reason = None
            if not (smi or "").strip():
                reason = "empty_smiles"
            elif smi.startswith("BAD"):
                reason = "invalid_smiles"
            elif mode != "rdkit_only" and smi.startswith("SMALL_MW"):
                reason = "mw_out_of_range"
            elif mode != "rdkit_only" and smi.startswith("NO_MMFF94"):
                reason = "missing_mmff94"
            if reason is not None:
                ineligible.append(idx)
                breakdown[reason] = breakdown.get(reason, 0) + 1
                if reason in ("empty_smiles", "invalid_smiles"):
                    rdkit_invalid.append(idx)
                if len(removal_preview) < 200:
                    removal_preview.append({"index": idx, "name": nm, "smiles": smi, "reason": reason})
                continue
            parent = smi.split(".")[0]
            collisions.setdefault(parent, []).append(idx)
            if parent not in seen:
                seen[parent] = nm
                dedup.append(idx)
                dedup_parents.append(parent)
            elif len(duplicate_preview) < 200:
                duplicate_preview.append({
                    "index": idx,
                    "name": nm,
                    "smiles": smi,
                    "parent_smiles": parent,
                    "kept_name": seen[parent],
                })
        coll_groups = {p: idxs for p, idxs in collisions.items() if len(idxs) > 1}
        eligible = len(smiles) - len(ineligible)
        scaffolds = payload.get("scaffolds")
        if scaffolds is None:
            scaffolds = ["generic", "murcko"]
        gen_scaf = min(5, len(dedup)) if "generic" in scaffolds else 0
        mur_scaf = min(5, len(dedup)) if "murcko" in scaffolds else 0
        res = {
            "total_rows": len(smiles),
            "evaluated_rows": len(smiles),
            "sampled": False,
            "valid_rdkit": len(smiles) - len(rdkit_invalid),
            "eligible_count": eligible,
            "pass_rate": round(100.0 * eligible / len(smiles), 1) if smiles else 0.0,
            "failure_breakdown": breakdown,
            "unique_parents": len(dedup),
            "salt_collision_groups": len(coll_groups),
            "salt_collision_rows": sum(len(v) for v in coll_groups.values()),
            "salt_collision_examples": [],
            "target_conflicts": 1 if coll_groups else 0,
            "generic_scaffolds": gen_scaf,
            "murcko_scaffolds": mur_scaf,
            "max_scaffold_count": (1 if dedup else 0) if "generic" in scaffolds else 0,
            "max_scaffold_pct": (round(100.0 / len(dedup), 1) if dedup else 0.0) if "generic" in scaffolds else 0.0,
            "dominant_scaffold_warning": False,
            "recommended_cv": gen_scaf,
            "cv_feasible": gen_scaf >= 2,
            "elapsed_ms": 1.0,
        }
        if payload.get("include_indices") or payload.get("include_groups"):
            res["dedup_indices"] = dedup
            res["ineligible_indices"] = ineligible
            res["rdkit_invalid_indices"] = rdkit_invalid
        if payload.get("include_indices"):
            res["removal_preview"] = removal_preview
            res["duplicate_preview"] = duplicate_preview
        if payload.get("include_groups"):
            res["dedup_parents"] = dedup_parents
            res["gen_groups"] = [f"G{i}" for i in range(len(dedup))] if "generic" in scaffolds else []
            res["mur_groups"] = [f"M{i}" for i in range(len(dedup))] if "murcko" in scaffolds else []
        return res

    def test_training_table_review_and_frozen_validation_copy(self):
        from app.table_import import parse_molecule_table

        raw = ("name\tsmiles\tlogS\tid\nFirst\tO\t-1.3\tA\n=bad\tN\tNA\tB\n"
               "\tCC\t-2.4\tC\nLast\t\t-5.3\tD\n").encode("utf-16")
        data = parse_molecule_table(raw, "lab.tsv")
        self.parse_csv_handler = lambda route: route.fulfill(json=data)
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))
        loc = self.page.locator
        loc("#tab-btn-train").click()
        with self.page.expect_response("**/api/preflight"):
            loc("#train-file-input").set_input_files({"name": "lab.tsv", "mimeType": "text/plain", "buffer": raw})
        expect(loc("#train-name-col")).to_have_value("name")
        expect(loc("#train-target-col")).to_have_value("logS")
        expect(loc("#train-mapping-status")).to_contain_text("Skipped 2")
        self.assertEqual(self.preflight_inputs[-1]["names"], ["First", "Row_3"])
        self.assertEqual(self.preflight_inputs[-1]["smiles"], ["O", "CC"])
        loc("#train-import-details > summary").click()
        loc("#train-skips-only").check()
        expect(loc("#train-import-preview tbody tr")).to_have_count(2)
        expect(loc("#train-import-preview")).to_contain_text("Missing label")
        with self.page.expect_download() as download:
            loc("#train-skips-export").click()
        rows = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
        self.assertEqual([r["source_row"] for r in rows], ["2", "4"])
        self.assertEqual(rows[0]["name"], "'=bad")
        loc("#holdout-validation > summary").click()
        loc("#va-training-copy").click()
        expect(loc("#va-copy-note")).to_be_visible()
        with self.page.expect_response("**/api/preflight"):
            loc("#train-name-col").select_option("id")
        self.assertEqual(self.preflight_inputs[-1]["names"], ["A", "C"])
        loc("#train-target-col").select_option("smiles")
        expect(loc("#train-target-col")).to_have_attribute("aria-invalid", "true")
        expect(loc("#va-training-copy")).to_be_hidden()
        loc("#va-current").set_input_files({
            "name": "test.csv", "mimeType": "text/csv", "buffer": b"smiles,actual,prediction\nC,0,1",
        })
        with self.page.expect_request("**/api/holdout/validate") as request:
            loc("#va-run").click()
        snapshot = request.value.post_data_json["training_csv"]
        self.assertEqual(snapshot.lstrip("\ufeff").strip().splitlines(), ["smiles", "O", "CC"])
        loc("#va-training-clear").click()
        expect(loc("#va-copy-note")).to_be_hidden()

    def test_classic_preset_is_reversible_and_keeps_other_parameters(self):
        loc = self.page.locator
        loc("#tab-btn-train").click()
        loc("#tr-use-zao").check()
        loc("#tr-search-blocks").uncheck()
        loc("#tr-use-mordred").check()
        loc("#tr-cv").fill("3")
        loc("#tr-model-name").fill("local_trial")
        loc("#btn-train-classic").click()
        for option in ("tr-use-zao", "tr-search-blocks", "tr-use-mordred"):
            expect(loc("#" + option)).not_to_be_checked()
        expect(loc("#tr-library-select")).to_be_disabled()
        expect(loc("#tr-cv")).to_have_value("3")
        expect(loc("#tr-model-name")).to_have_value("local_trial")
        loc("#btn-train-restore-features").click()
        expect(loc("#tr-use-zao")).to_be_checked()
        expect(loc("#tr-search-blocks")).not_to_be_checked()
        expect(loc("#tr-use-mordred")).to_be_checked()
        expect(loc("#tr-library-select")).to_be_enabled()
        loc("#btn-train-classic").click()
        loc("#tr-use-zao").check()
        expect(loc("#btn-train-restore-features")).to_be_hidden()
        self.assertNotIn("/api/train", self.requested_paths)

    def test_train_clean_deduplicate_and_undo(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "logS"],
            "smiles_col": "smiles",
            "target_candidates": ["logS"],
            "target_profiles": {"logS": {"inferred_task": "regression", "non_empty_count": 5, "unique_count": 5, "recommended_scoring": "r2"}},
            "row_count": 5,
            "rows": [
                {"smiles": "BAD_1", "logS": "-1.0"},
                {"smiles": "CCO.Cl", "logS": "-1.2"},
                {"smiles": "CCO.Na", "logS": "-1.5"},
                {"smiles": "CCC", "logS": "-2.0"},
                {"smiles": "CCCC", "logS": "-2.5"},
            ],
        })
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))

        self.page.locator("#tab-btn-train").click()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            self.page.locator("#train-file-input").set_input_files({
                "name": "noisy.csv",
                "mimeType": "text/csv",
                "buffer": b"smiles,logS\nBAD_1,-1.0\nCCO.Cl,-1.2\nCCO.Na,-1.5\nCCC,-2.0\nCCCC,-2.5\n",
            })

        clean_bar = self.page.locator("#train-clean-bar")
        clean_btn = self.page.locator("#btn-clean-train-dataset")
        expect(clean_bar).to_be_visible()
        expect(clean_btn).to_be_enabled()
        expect(self.page.locator("#train-clean-summary")).to_contain_text("1 ineligible")
        expect(self.page.locator("#train-dataset-status")).to_contain_text("5 valid")

        self.assertEqual(len(self.preflight_inputs), 1)
        self.assertEqual(self.preflight_inputs[0].get("scaffolds"), ["generic"])

        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            clean_btn.click()

        preview = self.page.locator("#clean-preview-dialog")
        expect(preview).to_be_visible()
        expect(self.page.locator("#clean-preview-removal-section")).to_be_visible()
        expect(self.page.locator("#clean-preview-duplicate-section")).to_be_visible()
        expect(self.page.locator("#train-dataset-status")).to_contain_text("5 valid")
        self.page.locator("#clean-preview-confirm").click()
        expect(preview).to_be_hidden()

        # Train Clean reuses full-audit generic scaffold stats without firing a second /api/preflight.
        self.assertEqual(len(self.preflight_inputs), 2)
        clean_call = self.preflight_inputs[-1]
        self.assertTrue(clean_call.get("full_audit"))
        self.assertTrue(clean_call.get("include_indices"))
        self.assertFalse(clean_call.get("include_groups"))
        self.assertEqual(clean_call.get("scaffolds"), ["generic"])
        expect(self.page.locator("#train-dataset-status")).to_contain_text("3 valid")
        expect(clean_bar).to_be_hidden()
        expect(clean_btn).to_be_disabled()
        expect(self.page.locator("#train-rec-bullets")).to_contain_text("3")

        toast = self.page.locator("#global-toast")
        expect(toast).to_contain_text("1 invalid")
        expect(toast.locator(".toast-action-btn")).to_have_count(0)
        undo_btn = self.page.locator("#btn-undo-train-clean")
        expect(undo_btn).to_be_visible()
        undo_btn.click()

        expect(self.page.locator("#train-dataset-status")).to_contain_text("5 valid")
        expect(clean_bar).to_be_visible()
        expect(clean_btn).to_be_enabled()
        expect(self.page.locator("#train-clean-undo-bar")).to_be_hidden()

    def test_encode_remove_ineligible_beyond_36_and_undo(self):
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "total_received": len(payload["smiles"]),
            "inspected": min(36, len(payload["smiles"])),
            "items": [
                {
                    "name": (payload.get("names") or [])[i] if i < len(payload.get("names") or []) else f"Mol_{i+1}",
                    "smiles": smi,
                    "eligible": not smi.startswith("BAD"),
                    "mw": None if smi.startswith("BAD") else 180.0,
                    "atoms_with_h": 0 if smi.startswith("BAD") else 21,
                    "reason": "无效 SMILES" if smi.startswith("BAD") else "通过",
                    "svg": "",
                }
                for i, smi in enumerate(payload["smiles"][:36])
            ],
        })
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))

        lines = [f"Mol_{i+1},{'BAD_SMI' if i in (1, 38) else f'CCC{i}'}" for i in range(40)]
        original_text = "\n".join(lines)
        textarea = self.page.locator("#encode-smiles-input")
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            textarea.fill(original_text)

        clean_btn = self.page.locator("#btn-clean-encode")
        expect(clean_btn).to_be_visible()

        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            clean_btn.click()

        preview = self.page.locator("#clean-preview-dialog")
        expect(preview).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(preview).to_be_hidden()

        self.assertTrue(self.preflight_inputs[-1].get("full_audit"))
        self.assertTrue(self.preflight_inputs[-1].get("include_indices"))
        self.assertFalse(self.preflight_inputs[-1].get("include_groups"))
        self.assertEqual(self.preflight_inputs[-1].get("scaffolds"), [])
        cleaned_lines = textarea.input_value().splitlines()
        self.assertEqual(len(cleaned_lines), 38)
        self.assertNotIn("Mol_2,BAD_SMI", cleaned_lines)
        self.assertNotIn("Mol_39,BAD_SMI", cleaned_lines)

        undo_btn = self.page.locator("#btn-undo-encode-clean")
        expect(undo_btn).to_be_visible()
        undo_btn.click()
        expect(textarea).to_have_value(original_text)
        expect(self.page.locator("#encode-clean-undo-bar")).to_be_hidden()

    def test_scaffold_clean_recovery_undo_and_zero_eligible_guard(self):
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))

        def is_cleanup_audit(response):
            # Distinguish the explicit cleanup from the debounced preview that
            # also posts to /api/preflight after typing or restoring a draft.
            return (response.url.endswith("/api/preflight")
                    and response.request.method == "POST"
                    and response.request.post_data_json.get("full_audit") is True)

        def handle_scaffold(route, payload):
            if any(s.startswith("BAD") for s in payload["smiles"]):
                return route.fulfill(status=400, json={"detail": "SMILES parse failed"})
            return route.fulfill(json={
                "total_molecules": len(payload["smiles"]),
                "unique_scaffolds": len(payload["smiles"]),
                "max_cluster_count": 1,
                "max_cluster_pct": 50.0,
                "top_scaffolds": [],
                "rows": [],
                "csv_download": "",
            })

        self.scaffold_handler = handle_scaffold

        self.page.locator("#tab-btn-scaffold").click()
        textarea = self.page.locator("#scaffold-smiles-input")
        original = "Good1,CCO\nBad1,BAD_1\nGood2,CCC"
        textarea.fill(original)

        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()

        # Error toast offers one-click recovery
        recovery_btn = self.page.locator("#global-toast .toast-action-btn")
        expect(recovery_btn).to_be_visible()
        with self.page.expect_response(is_cleanup_audit) as audit:
            recovery_btn.click()

        preview = self.page.locator("#clean-preview-dialog")
        expect(preview).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(preview).to_be_hidden()

        request = audit.value.request.post_data_json
        self.assertEqual(request.get("mode"), "rdkit_only")
        self.assertTrue(request.get("full_audit"))
        self.assertTrue(request.get("include_indices"))
        self.assertFalse(request.get("include_groups"))
        self.assertEqual(request.get("scaffolds"), [])
        self.assertEqual(request["smiles"], ["CCO", "BAD_1", "CCC"])
        expect(textarea).to_have_value("Good1,CCO\nGood2,CCC")

        # Now split succeeds
        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        # Undo restores original textarea when triggered right after clean
        textarea.fill(original)
        with self.page.expect_response(is_cleanup_audit):
            self.page.locator("#btn-clean-scaffold").click()
        expect(preview).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(preview).to_be_hidden()
        expect(textarea).to_have_value("Good1,CCO\nGood2,CCC")
        undo_btn = self.page.locator("#btn-undo-scaffold-clean")
        expect(undo_btn).to_be_visible()
        undo_btn.click()
        expect(textarea).to_have_value(original)
        expect(self.page.locator("#scaffold-clean-undo-bar")).to_be_hidden()

        # Guardrail: zero eligible molecules blocks cleaning without opening modal
        all_bad = "Bad1,BAD_1\nBad2,BAD_2"
        textarea.fill(all_bad)
        with self.page.expect_response(is_cleanup_audit):
            self.page.locator("#btn-clean-scaffold").click()
        expect(preview).to_be_hidden()
        expect(textarea).to_have_value(all_bad)
        expect(self.page.locator("#global-toast")).to_contain_text("zero eligible")

    def test_clean_buttons_restore_focus_and_inline_undo_persists_across_panels(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "logS"],
            "smiles_col": "smiles",
            "target_candidates": ["logS"],
            "target_profiles": {"logS": {"inferred_task": "regression", "non_empty_count": 5, "unique_count": 5, "recommended_scoring": "r2"}},
            "row_count": 5,
            "rows": [
                {"smiles": "BAD_1", "logS": "-1.0"},
                {"smiles": "CCO.Cl", "logS": "-1.2"},
                {"smiles": "CCO.Na", "logS": "-1.5"},
                {"smiles": "CCC", "logS": "-2.0"},
                {"smiles": "CCCC", "logS": "-2.5"},
            ],
        })
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "total_received": len(payload["smiles"]),
            "inspected": len(payload["smiles"]),
            "items": [
                {
                    "name": (payload.get("names") or [])[i] if i < len(payload.get("names") or []) else f"Mol_{i+1}",
                    "smiles": smi,
                    "eligible": not smi.startswith("BAD"),
                    "mw": None if smi.startswith("BAD") else 180.0,
                    "atoms_with_h": 0 if smi.startswith("BAD") else 21,
                    "reason": "无效 SMILES" if smi.startswith("BAD") else "通过",
                    "svg": "",
                }
                for i, smi in enumerate(payload["smiles"])
            ],
        })

        # 1. Encode: keyboard Enter on #btn-clean-encode moves focus to #btn-undo-encode-clean
        encode_ta = self.page.locator("#encode-smiles-input")
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            encode_ta.fill("Good1,CCO\nBad1,BAD_1\nGood2,CCC")
        clean_encode = self.page.locator("#btn-clean-encode")
        expect(clean_encode).to_be_visible()
        clean_encode.focus()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            self.page.keyboard.press("Enter")
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()

        encode_undo = self.page.locator("#btn-undo-encode-clean")
        expect(encode_undo).to_be_visible()
        expect(clean_encode).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement && document.activeElement.id")
        self.assertEqual(active_id, "btn-undo-encode-clean")

        # Inline Undo survives unrelated toasts
        self.page.evaluate("document.getElementById('global-toast').classList.add('hidden')")
        self.page.locator("#btn-load-encode-preset").focus()
        expect(encode_undo).to_be_visible()

        # Activating Undo restores rows, hides bar, and moves focus back to #btn-clean-encode
        encode_undo.focus()
        self.page.keyboard.press("Enter")
        expect(encode_ta).to_have_value("Good1,CCO\nBad1,BAD_1\nGood2,CCC")
        expect(self.page.locator("#encode-clean-undo-bar")).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement && document.activeElement.id")
        self.assertEqual(active_id, "btn-clean-encode")

        # Manual textarea edit clears inline Undo bar
        clean_encode.focus()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            self.page.keyboard.press("Enter")
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(encode_undo).to_be_visible()
        encode_ta.fill("Good1,CCO")
        expect(self.page.locator("#encode-clean-undo-bar")).to_be_hidden()

        # 2. Train: keyboard Enter on #btn-clean-train-dataset moves focus to #btn-undo-train-clean
        self.page.locator("#tab-btn-train").click()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            self.page.locator("#train-file-input").set_input_files({
                "name": "noisy.csv",
                "mimeType": "text/csv",
                "buffer": b"smiles,logS\nBAD_1,-1.0\nCCO.Cl,-1.2\nCCO.Na,-1.5\nCCC,-2.0\nCCCC,-2.5\n",
            })
        clean_train = self.page.locator("#btn-clean-train-dataset")
        expect(clean_train).to_be_visible()
        clean_train.focus()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            self.page.keyboard.press("Enter")
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()

        train_undo = self.page.locator("#btn-undo-train-clean")
        expect(train_undo).to_be_visible()
        expect(self.page.locator("#train-clean-bar")).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement && document.activeElement.id")
        self.assertEqual(active_id, "btn-undo-train-clean")

        # Dismiss hides inline Undo bar and restores focus within #train-rec-card (never document.body)
        train_dismiss = self.page.locator("#btn-dismiss-train-clean-undo")
        train_dismiss.focus()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#train-clean-undo-bar")).to_be_hidden()
        active_tag = self.page.evaluate("document.activeElement && document.activeElement.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 3. Predict: keyboard Enter on #btn-exclude-pred-ineligible moves focus to #btn-undo-predict-clean
        pred_ta = self.page.locator("#pred-smiles-input")
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            pred_ta.fill("Good1,CCO\nBad1,BAD_1\nGood2,CCC")
        exclude_btn = self.page.locator("#btn-exclude-pred-ineligible")
        expect(exclude_btn).to_be_visible()
        exclude_btn.focus()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            self.page.keyboard.press("Enter")
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()

        pred_undo = self.page.locator("#btn-undo-predict-clean")
        expect(pred_undo).to_be_visible()
        active_id = self.page.evaluate("document.activeElement && document.activeElement.id")
        self.assertEqual(active_id, "btn-undo-predict-clean")

        # Activating Undo restores rows and moves focus back to #btn-exclude-pred-ineligible
        self.page.keyboard.press("Enter")
        expect(pred_ta).to_have_value("Good1,CCO\nBad1,BAD_1\nGood2,CCC")
        expect(self.page.locator("#predict-clean-undo-bar")).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement && document.activeElement.id")
        self.assertEqual(active_id, "btn-exclude-pred-ineligible")

        # 4. Scaffold: keyboard Enter on #btn-clean-scaffold moves focus to #btn-undo-scaffold-clean
        self.page.locator("#tab-btn-scaffold").click()
        scaf_ta = self.page.locator("#scaffold-smiles-input")
        scaf_ta.fill("Good1,CCO\nBad1,BAD_1\nGood2,CCC")
        clean_scaf = self.page.locator("#btn-clean-scaffold")
        clean_scaf.focus()
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/preflight") and r.request.post_data_json.get("full_audit") is True
        ):
            self.page.keyboard.press("Enter")
        expect(self.page.locator("#clean-preview-dialog")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()

        scaf_undo = self.page.locator("#btn-undo-scaffold-clean")
        expect(scaf_undo).to_be_visible()
        active_id = self.page.evaluate("document.activeElement && document.activeElement.id")
        self.assertEqual(active_id, "btn-undo-scaffold-clean")

        # Language toggle re-renders inline Undo bar labels
        self.page.locator("#btn-lang-toggle").click()
        expect(scaf_undo).to_have_text("撤销")
        expect(self.page.locator("#btn-dismiss-scaffold-clean-undo")).to_have_text("关闭")

    def test_clean_preview_modal_cancel_escape_xss_and_truncation(self):
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "total_received": len(payload["smiles"]),
            "inspected": min(36, len(payload["smiles"])),
            "items": [
                {
                    "name": (payload.get("names") or [])[i] if i < len(payload.get("names") or []) else f"Mol_{i+1}",
                    "smiles": smi,
                    "eligible": not smi.startswith("BAD"),
                    "mw": None if smi.startswith("BAD") else 180.0,
                    "atoms_with_h": 0 if smi.startswith("BAD") else 21,
                    "reason": "无效 SMILES" if smi.startswith("BAD") else "通过",
                    "svg": "",
                }
                for i, smi in enumerate(payload["smiles"][:36])
            ],
        })

        # 1. XSS safety + Cancel button + Escape key preserve data and restore focus
        xss_name = '<img src=x onerror="window.__xss=1">'
        xss_smi = "BAD_<script>window.__xss=2</script>"
        original = f"Good1,CCO\n{xss_name},{xss_smi}\nGood2,CCC"
        encode_ta = self.page.locator("#encode-smiles-input")
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            encode_ta.fill(original)
        clean_btn = self.page.locator("#btn-clean-encode")
        expect(clean_btn).to_be_visible()

        clean_btn.focus()
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            clean_btn.click()
        dialog = self.page.locator("#clean-preview-dialog")
        expect(dialog).to_be_visible()
        # No HTML injection inside preview table
        self.assertEqual(dialog.locator("img").count(), 0)
        self.assertEqual(dialog.locator("script").count(), 0)
        self.assertIsNone(self.page.evaluate("window.__xss || null"))
        expect(self.page.locator("#clean-preview-removal-tbody")).to_contain_text(xss_name)
        expect(self.page.locator("#clean-preview-removal-tbody")).to_contain_text(xss_smi)

        # Cancel leaves textarea untouched and restores focus to trigger button
        self.page.locator("#clean-preview-cancel").click()
        expect(dialog).to_be_hidden()
        expect(encode_ta).to_have_value(original)
        expect(self.page.locator("#encode-clean-undo-bar")).to_be_hidden()
        self.assertEqual(self.page.evaluate("document.activeElement && document.activeElement.id"), "btn-clean-encode")

        # Escape also leaves textarea untouched and restores focus to trigger button
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            clean_btn.click()
        expect(dialog).to_be_visible()
        self.page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        expect(encode_ta).to_have_value(original)
        self.assertEqual(self.page.evaluate("document.activeElement && document.activeElement.id"), "btn-clean-encode")

        # 2. Truncation notice when >200 rows are affected
        big_lines = [f"Bad_{i},BAD_{i}" for i in range(215)] + ["Good_0,CCO", "Good_1,CCC"]
        with self.page.expect_response(lambda r: r.url.endswith("/api/inspect")):
            encode_ta.fill("\n".join(big_lines))
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            clean_btn.click()
        expect(dialog).to_be_visible()
        self.assertEqual(self.page.locator("#clean-preview-removal-tbody tr").count(), 200)
        expect(self.page.locator("#clean-preview-removal-truncated")).to_be_visible()
        expect(self.page.locator("#clean-preview-removal-truncated")).to_contain_text("200")
        expect(self.page.locator("#clean-preview-removal-truncated")).to_contain_text("215")
        self.page.locator("#clean-preview-cancel").click()
        expect(dialog).to_be_hidden()

    def test_scaffold_clean_rdkit_only_preserves_non_zao_molecules(self):
        self.preflight_handler = lambda route, payload: route.fulfill(json=self._mock_preflight_eval(payload))

        def handle_scaffold(route, payload):
            if any(s.startswith("BAD") for s in payload["smiles"]):
                return route.fulfill(status=400, json={"detail": "SMILES parse failed"})
            return route.fulfill(json={
                "total_molecules": len(payload["smiles"]),
                "unique_scaffolds": len(payload["smiles"]),
                "max_cluster_count": 1,
                "max_cluster_pct": 25.0,
                "top_scaffolds": [],
                "rows": [],
                "csv_download": "",
            })

        self.scaffold_handler = handle_scaffold
        self.page.locator("#tab-btn-scaffold").click()
        scaf_ta = self.page.locator("#scaffold-smiles-input")
        mixed = "SmallMol,SMALL_MW_1\nBoronMol,NO_MMFF94_1\nBroken,BAD_1\nAspirin,CC(=O)Oc1ccccc1C(=O)O"
        scaf_ta.fill(mixed)

        with self.page.expect_response(
            lambda r: r.url.endswith("/api/preflight") and r.request.post_data_json.get("full_audit") is True
        ) as audit:
            self.page.locator("#btn-clean-scaffold").click()

        req = audit.value.request.post_data_json
        self.assertEqual(req.get("mode"), "rdkit_only")
        self.assertTrue(req.get("include_indices"))

        dialog = self.page.locator("#clean-preview-dialog")
        expect(dialog).to_be_visible()
        expect(self.page.locator("#clean-preview-scope-note")).to_be_visible()
        # Only the 1 invalid SMILES row is previewed; SMALL_MW and NO_MMFF94 are preserved
        self.assertEqual(self.page.locator("#clean-preview-removal-tbody tr").count(), 1)
        expect(self.page.locator("#clean-preview-removal-tbody")).to_contain_text("Broken")
        expect(self.page.locator("#clean-preview-removal-tbody")).not_to_contain_text("SmallMol")
        expect(self.page.locator("#clean-preview-removal-tbody")).not_to_contain_text("BoronMol")

        self.page.locator("#clean-preview-confirm").click()
        expect(dialog).to_be_hidden()
        expect(scaf_ta).to_have_value("SmallMol,SMALL_MW_1\nBoronMol,NO_MMFF94_1\nAspirin,CC(=O)Oc1ccccc1C(=O)O")
        expect(self.page.locator("#btn-undo-scaffold-clean")).to_be_visible()

        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        self.assertEqual(
            self.scaffold_inputs[-1]["smiles"],
            ["SMALL_MW_1", "NO_MMFF94_1", "CC(=O)Oc1ccccc1C(=O)O"],
        )

    def test_actionable_toast_persists_with_dismiss_and_escape(self):
        self.scaffold_handler = lambda route, payload: route.fulfill(
            status=400, json={"detail": "SMILES parse failed"}
        )
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("Good1,CCO\nBad1,BAD_1")

        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()

        toast = self.page.locator("#global-toast")
        expect(toast).to_be_visible()
        self.assertEqual(toast.get_attribute("data-persistent"), "true")
        self.assertIsNone(self.page.evaluate("document.getElementById('global-toast')._hideTimer"))
        expect(toast.locator(".toast-action-btn")).to_be_visible()
        dismiss_btn = toast.locator(".toast-dismiss-btn")
        expect(dismiss_btn).to_be_visible()
        expect(dismiss_btn).to_have_text("Dismiss")

        # Escape dismisses persistent actionable toast
        self.page.keyboard.press("Escape")
        expect(toast).to_be_hidden()

        # Re-trigger and verify Dismiss button click dismisses it and restores focus
        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()
        expect(toast).to_be_visible()
        dismiss_btn.focus()
        self.page.keyboard.press("Enter")
        expect(toast).to_be_hidden()
        active_tag = self.page.evaluate("document.activeElement && document.activeElement.tagName")
        self.assertNotEqual(active_tag, "BODY")

    def test_reduced_motion_disables_workbench_infinite_animations(self):
        self.queue = {
            "running": {
                "job_id": "fifo",
                "kind": "encode",
                "label": "FIFO task",
                "job_status": "running",
                "progress": {},
                "running_sec": 3,
            },
            "queued": [],
            "background": [],
            "total": 1,
            "active_total": 1,
        }

        def measure_animations(page):
            page.locator("#tab-btn-history").click()
            expect(page.locator("#queue-now-fill")).to_have_class(re.compile(r"\bindeterminate\b"))
            return page.evaluate("""() => {
                const loading = document.getElementById('history-loading');
                loading.classList.remove('hidden');
                const spinner = loading.querySelector('.btn-spinner');
                const fill = document.getElementById('queue-now-fill');
                const dot = document.querySelector('.queue-now .qn-dot');
                const sStyle = getComputedStyle(spinner);
                const fStyle = getComputedStyle(fill);
                const dStyle = getComputedStyle(dot);
                return {
                    spinnerAnim: sStyle.animationName,
                    spinnerBorderWidth: sStyle.borderTopWidth,
                    fillAnim: fStyle.animationName,
                    fillWidthPx: fill.getBoundingClientRect().width,
                    dotAnim: dStyle.animationName,
                    dotWidth: dStyle.width,
                };
            }""")

        # Default motion preference preserves existing animations.
        default_metrics = measure_animations(self.page)
        self.assertEqual(default_metrics["spinnerAnim"], "zao-spin")
        self.assertEqual(default_metrics["fillAnim"], "job-progress-slide")
        self.assertEqual(default_metrics["dotAnim"], "pulse")

        # Reduced motion disables all three workbench infinite animations while keeping static indicators visible.
        rm_context = self.browser.new_context(reduced_motion="reduce")
        self.addCleanup(rm_context.close)
        rm_context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        rm_page = rm_context.new_page()
        rm_page.set_default_timeout(5000)
        rm_errors = []
        rm_page.on("pageerror", lambda error: rm_errors.append(str(error)))
        rm_page.route("http://workbench.test/**", self.route)
        rm_page.goto("http://workbench.test/")
        expect(rm_page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        reduced_metrics = measure_animations(rm_page)
        self.assertEqual(rm_errors, [])
        self.assertEqual(reduced_metrics["spinnerAnim"], "none")
        self.assertEqual(reduced_metrics["spinnerBorderWidth"], "2px")
        self.assertEqual(reduced_metrics["fillAnim"], "none")
        self.assertGreater(reduced_metrics["fillWidthPx"], 0)
        self.assertEqual(reduced_metrics["dotAnim"], "none")
        self.assertEqual(reduced_metrics["dotWidth"], "8px")

    def test_reduced_motion_pauses_2d_architecture_flow_and_allows_manual_resume(self):
        # Under prefers-reduced-motion: reduce, diagram starts paused with the Resume Flow action label and no aria-pressed.
        rm_context = self.browser.new_context(reduced_motion="reduce")
        self.addCleanup(rm_context.close)
        rm_page = rm_context.new_page()
        rm_page.set_default_timeout(5000)
        rm_errors = []
        rm_page.on("pageerror", lambda error: rm_errors.append(str(error)))
        rm_page.goto(f"{ARCH_2D_HTML.as_uri()}?lang=en")

        toggle = rm_page.locator("#toggle-flow")
        svg = rm_page.locator("#arch-svg")
        expect(toggle).to_have_text("Resume Flow")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(svg).to_have_class(re.compile(r"\bflow-paused\b"))

        initial = rm_page.evaluate("""() => ({
            edgePlayState: getComputedStyle(document.querySelector('.flow-edge')).animationPlayState,
            zoomTransition: getComputedStyle(document.querySelector('.zoom-wrap')).transitionProperty,
            nodeTransition: getComputedStyle(document.querySelector('.node-group')).transitionProperty,
        })""")
        self.assertEqual(initial["edgePlayState"], "paused")
        self.assertEqual(initial["zoomTransition"], "none")
        self.assertEqual(initial["nodeTransition"], "none")

        # Explicit user click resumes edge flow even under reduced motion.
        toggle.click()
        expect(toggle).to_have_text("Pause Flow")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(svg).to_have_class(re.compile(r"\bflow-force-run\b"))
        resumed_state = rm_page.evaluate(
            "() => getComputedStyle(document.querySelector('.flow-edge')).animationPlayState"
        )
        self.assertEqual(resumed_state, "running")

        # Clicking again pauses it back.
        toggle.click()
        expect(toggle).to_have_text("Resume Flow")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(svg).to_have_class(re.compile(r"\bflow-paused\b"))
        repaused_state = rm_page.evaluate(
            "() => getComputedStyle(document.querySelector('.flow-edge')).animationPlayState"
        )
        self.assertEqual(repaused_state, "paused")
        self.assertEqual(rm_errors, [])

        # Under no-preference, flow runs by default and auto-pauses if reduced motion turns on.
        normal_context = self.browser.new_context(reduced_motion="no-preference")
        self.addCleanup(normal_context.close)
        normal_page = normal_context.new_page()
        normal_page.set_default_timeout(5000)
        normal_page.goto(f"{ARCH_2D_HTML.as_uri()}?lang=en")

        normal_toggle = normal_page.locator("#toggle-flow")
        normal_svg = normal_page.locator("#arch-svg")
        expect(normal_toggle).to_have_text("Pause Flow")
        self.assertIsNone(normal_toggle.get_attribute("aria-pressed"))
        self.assertEqual(
            normal_page.evaluate("() => getComputedStyle(document.querySelector('.flow-edge')).animationPlayState"),
            "running",
        )

        normal_page.emulate_media(reduced_motion="reduce")
        expect(normal_toggle).to_have_text("Resume Flow")
        self.assertIsNone(normal_toggle.get_attribute("aria-pressed"))
        expect(normal_svg).to_have_class(re.compile(r"\bflow-paused\b"))
        self.assertEqual(
            normal_page.evaluate("() => getComputedStyle(document.querySelector('.flow-edge')).animationPlayState"),
            "paused",
        )
    def test_cold_boot_defers_egmof_status_until_egmof_tab_opened(self):
        self.assertEqual([p for p in self.requested_paths if p == "/api/egmof/status"], [])

        with self.page.expect_response(lambda r: r.url.endswith("/api/egmof/status")):
            self.page.locator("#tab-btn-egmof").click()
        self.assertEqual([p for p in self.requested_paths if p == "/api/egmof/status"], ["/api/egmof/status"])

        self.page.locator("#tab-btn-encode").click()
        self.page.locator("#tab-btn-egmof").click()
        self.assertEqual([p for p in self.requested_paths if p == "/api/egmof/status"], ["/api/egmof/status"])

        self.requested_paths.clear()
        with self.page.expect_response(lambda r: r.url.endswith("/api/egmof/status")):
            self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        self.assertEqual([p for p in self.requested_paths if p == "/api/egmof/status"], ["/api/egmof/status"])

    def test_search_replay_and_cluster_handoff_deduplicate_library_fetches(self):
        self.records = [
            {
                "job_id": "replay-search-200",
                "kind": "search",
                "status": "done",
                "replay": {"library": "second", "query_mode": "library", "query_index": 200},
            },
            {
                "job_id": "replay-cluster-lib",
                "kind": "cluster",
                "status": "done",
                "replay": {"library": "second", "k": 3},
            },
        ]
        self.page.locator("#tab-btn-history").click()
        self.page.locator(".history-item[data-id='replay-search-200'] summary").click()

        self.requested_paths.clear()
        self.aborted_paths.clear()
        with self.page.expect_response(lambda r: "/molecules" in r.url):
            self.page.locator("[data-replay-load='replay-search-200']").click()
        expect(self.page.locator("#search-query-index")).to_have_value("200")
        self.assertEqual([p for p in self.requested_paths if p == "/api/libraries"], ["/api/libraries"])
        mol_calls = [p for p in self.requested_paths if "/molecules" in p]
        self.assertEqual(len(mol_calls), 1)
        self.assertIn("offset=200", mol_calls[0])
        self.assertNotIn("offset=0", mol_calls[0])
        self.assertEqual(self.aborted_paths, [])

        self.page.locator("#tab-btn-history").click()
        self.page.locator(".history-item[data-id='replay-cluster-lib'] summary").click()

        self.requested_paths.clear()
        self.aborted_paths.clear()
        with self.page.expect_response(lambda r: r.url.endswith("/api/libraries")):
            self.page.locator("[data-replay-load='replay-cluster-lib']").click()
        expect(self.page.locator("#cluster-library")).to_have_value("second")
        self.assertEqual([p for p in self.requested_paths if p == "/api/libraries"], ["/api/libraries"])
        self.assertEqual([p for p in self.requested_paths if "/molecules" in p], [])
        self.assertEqual(self.aborted_paths, [])
    def test_job_polling_pauses_while_hidden_and_resumes_immediately(self):
        poll_count = 0
        finish_on_next = False

        def handle_encode(route):
            return route.fulfill(json={"job_id": "job-vis"})

        def handle_job(route):
            nonlocal poll_count
            poll_count += 1
            if finish_on_next:
                return route.fulfill(json={
                    "kind": "encode",
                    "status": "done",
                    "logs": ["tick", "finished"],
                    "result": {
                        "valid_count": 1,
                        "total_count": 1,
                        "embedding_dim": 2,
                        "elapsed_sec": 0.1,
                        "preview": [],
                        "outputs": {},
                    },
                })
            return route.fulfill(json={
                "kind": "encode",
                "status": "running",
                "logs": ["tick"],
            })

        self.page.route("http://workbench.test/api/encode", handle_encode)
        self.page.route("http://workbench.test/api/jobs/job-vis", handle_job)
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "total_received": len(payload["smiles"]),
            "inspected": len(payload["smiles"]),
            "items": [],
        })

        self.page.locator("#encode-smiles-input").fill("Ethanol,CCO")
        with self.page.expect_response(lambda r: r.url.endswith("/api/jobs/job-vis")):
            self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-log-box")).to_have_text("tick")

        self.page.evaluate("""() => {
            Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
        self.page.wait_for_timeout(100)
        count_when_hidden = poll_count
        self.page.wait_for_timeout(1500)
        self.assertEqual(poll_count, count_when_hidden, "Job polling must pause while document.hidden is true")

        finish_on_next = True
        with self.page.expect_response(lambda r: r.url.endswith("/api/jobs/job-vis"), timeout=1500):
            self.page.evaluate("""() => {
                Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });
                document.dispatchEvent(new Event('visibilitychange'));
            }""")
        self.assertEqual(poll_count, count_when_hidden + 1)
        expect(self.page.locator("#encode-log-box")).to_have_text("tick\nfinished")

    def test_job_polling_skips_redundant_log_dom_writes_and_scroll_reads(self):
        ticks = 0

        def handle_encode(route):
            return route.fulfill(json={"job_id": "job-log"})

        def handle_job(route):
            nonlocal ticks
            ticks += 1
            if ticks <= 3:
                return route.fulfill(json={
                    "kind": "encode",
                    "status": "running",
                    "logs": ["line 1", "line 2"],
                })
            if ticks == 4:
                return route.fulfill(json={
                    "kind": "encode",
                    "status": "running",
                    "logs": ["line 1", "line 2", "line 3"],
                })
            return route.fulfill(json={
                "kind": "encode",
                "status": "done",
                "logs": ["line 1", "line 2", "line 3"],
                "result": {
                    "valid_count": 1,
                    "total_count": 1,
                    "embedding_dim": 2,
                    "elapsed_sec": 0.1,
                    "preview": [],
                    "outputs": {},
                },
            })

        self.page.route("http://workbench.test/api/encode", handle_encode)
        self.page.route("http://workbench.test/api/jobs/job-log", handle_job)
        self.inspect_handler = lambda route, payload: route.fulfill(json={
            "total_received": len(payload["smiles"]),
            "inspected": len(payload["smiles"]),
            "items": [],
        })

        self.page.evaluate("""() => {
            const box = document.getElementById('encode-log-box');
            const textDesc = Object.getOwnPropertyDescriptor(Node.prototype, 'textContent');
            const scrollDesc = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollHeight');
            window.__logMetrics = { writes: [], scrollReads: 0 };
            Object.defineProperty(box, 'textContent', {
                configurable: true,
                get() { return textDesc.get.call(this); },
                set(v) {
                    window.__logMetrics.writes.push(String(v));
                    return textDesc.set.call(this, v);
                },
            });
            Object.defineProperty(box, 'scrollHeight', {
                configurable: true,
                get() {
                    window.__logMetrics.scrollReads += 1;
                    return scrollDesc.get.call(this);
                },
            });
        }""")

        self.page.locator("#encode-smiles-input").fill("Ethanol,CCO")
        self.page.locator("#btn-run-encode").click()
        expect(self.page.locator("#encode-log-box")).to_have_text("line 1\nline 2\nline 3", timeout=6000)
        expect(self.page.locator("#btn-run-encode")).to_be_enabled(timeout=6000)
        self.assertEqual(ticks, 5)

        metrics = self.page.evaluate("() => window.__logMetrics")
        poll_writes = [w for w in metrics["writes"] if w.startswith("line 1")]
        self.assertEqual(poll_writes, ["line 1\nline 2", "line 1\nline 2\nline 3"])
        self.assertEqual(metrics["scrollReads"], 2)

    def test_train_preflight_aborts_superseded_requests_on_rapid_column_changes(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles_a", "smiles_b", "smiles_c", "logS"],
            "smiles_col": "smiles_a",
            "target_candidates": ["logS"],
            "target_profiles": {
                "logS": {"inferred_task": "regression", "non_empty_count": 3, "unique_count": 3, "recommended_scoring": "r2"},
            },
            "row_count": 3,
            "rows": [
                {"smiles_a": "CCO", "smiles_b": "CCC", "smiles_c": "CCCC", "logS": "-1.0"},
                {"smiles_a": "CCN", "smiles_b": "CCCN", "smiles_c": "CCCCN", "logS": "-1.5"},
                {"smiles_a": "CCS", "smiles_b": "CCCS", "smiles_c": "CCCCS", "logS": "-2.0"},
            ],
        })

        held_routes = []
        failed_requests = []
        self.page.on(
            "requestfailed",
            lambda req: failed_requests.append(req.post_data_json) if req.url.endswith("/api/preflight") else None,
        )

        def hold_preflight(route, payload):
            held_routes.append((route, payload))

        self.preflight_handler = hold_preflight

        def wait_for_routes(expected):
            for _ in range(100):
                if len(held_routes) >= expected:
                    return
                self.page.wait_for_timeout(20)

        self.page.locator("#tab-btn-train").click()
        with self.page.expect_request("**/api/preflight"):
            self.page.locator("#train-file-input").set_input_files({
                "name": "multi.csv",
                "mimeType": "text/csv",
                "buffer": b"smiles_a,smiles_b,smiles_c,logS\nCCO,CCC,CCCC,-1.0\n",
            })
        wait_for_routes(1)

        with self.page.expect_event("requestfailed", predicate=lambda r: r.url.endswith("/api/preflight")):
            with self.page.expect_request("**/api/preflight"):
                self.page.locator("#train-smiles-col").select_option("smiles_b")
        wait_for_routes(2)

        with self.page.expect_event("requestfailed", predicate=lambda r: r.url.endswith("/api/preflight")):
            with self.page.expect_request("**/api/preflight"):
                self.page.locator("#train-smiles-col").select_option("smiles_c")
        wait_for_routes(3)

        self.assertEqual(len(held_routes), 3)
        self.assertEqual(len(failed_requests), 2)
        self.assertEqual(failed_requests[0]["smiles"], ["CCO", "CCN", "CCS"])
        self.assertEqual(failed_requests[1]["smiles"], ["CCC", "CCCN", "CCCS"])

        # Release aborted routes cleanly and fulfill only the latest request.
        for route, _ in held_routes[:-1]:
            route.abort()
        latest_route, latest_payload = held_routes[-1]
        self.assertEqual(latest_payload["smiles"], ["CCCC", "CCCCN", "CCCCS"])
        with self.page.expect_response(lambda r: r.url.endswith("/api/preflight")):
            latest_route.fulfill(json=self._mock_preflight_eval(latest_payload))

        expect(self.page.locator("#train-rec-card")).to_be_visible()
        expect(self.page.locator("#train-rec-card")).not_to_contain_text("Preflight failed")
    def test_inline_field_validation_all_panels_and_hint_linking(self):
        # Reload with presets available and empty libraries so all 7 panels can hit empty-state validation
        self.presets_response = {
            "encode_presets": {
                "classic_drugs": {
                    "label": "Classic Drugs",
                    "items": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                }
            },
            "train_demo_esol": [
                {"name": "Ethanol", "smiles": "CCO", "logS": 0.4},
                {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": -1.6},
            ],
            "scaffold_preset": [{"name": "Benzene", "smiles": "c1ccccc1"}],
        }
        self.libraries_response = []
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # 1. Encode: empty SMILES -> inline error, aria-invalid, focus, single alert, no duplicate toast
        encode_input = self.page.locator("#encode-smiles-input")
        encode_input.fill("")
        self.page.locator("#btn-run-encode").click()
        encode_err = self.page.locator("#encode-smiles-input-error")
        expect(encode_err).to_be_visible()
        expect(encode_err).to_contain_text("Please enter at least one SMILES first")
        expect(encode_input).to_have_attribute("aria-invalid", "true")
        expect(encode_input).to_have_attribute("aria-describedby", "encode-smiles-input-error")
        expect(encode_input).to_be_focused()
        expect(self.page.locator("#a11y-alert-announcer")).to_contain_text("Please enter at least one SMILES first")
        expect(self.page.locator("#global-toast")).to_have_class(re.compile(r"\bhidden\b"))

        # Language switch EN -> ZH -> EN updates visible inline error without stale strings
        self.page.locator("#btn-lang-toggle").click()
        expect(encode_err).to_contain_text("请先输入至少一个 SMILES")
        self.page.locator("#btn-lang-toggle").click()
        expect(encode_err).to_contain_text("Please enter at least one SMILES first")

        # Typing clears the inline error
        encode_input.fill("CCO")
        expect(encode_err).to_have_count(0)
        self.assertIsNone(encode_input.get_attribute("aria-invalid"))
        self.assertIsNone(encode_input.get_attribute("aria-describedby"))

        # Preset loader also clears the inline error
        encode_input.fill("")
        self.page.locator("#btn-run-encode").click()
        expect(encode_err).to_be_visible()
        self.page.locator("#btn-load-encode-preset").click()
        expect(encode_err).to_have_count(0)
        self.assertIsNone(encode_input.get_attribute("aria-invalid"))

        # 2. Train: missing dataset -> flags #train-file-input, import label, and #train-dataset-status
        self.page.locator("#tab-btn-train").click()
        train_input = self.page.locator("#train-file-input")
        self.page.locator("#btn-run-train").click()
        train_err = self.page.locator("#train-file-input-error")
        expect(train_err).to_be_visible()
        expect(train_err).to_contain_text("Load the ESOL demo or import a training CSV first")
        expect(train_input).to_have_attribute("aria-invalid", "true")
        expect(train_input).to_have_attribute("aria-describedby", "train-file-input-error")
        expect(train_input).to_be_focused()
        expect(self.page.locator('label[for="train-file-input"]')).to_have_class(re.compile(r"\bis-invalid\b"))
        expect(self.page.locator("#train-dataset-status")).to_have_class(re.compile(r"\bfield-status-invalid\b"))

        # Loading ESOL demo clears Train error
        self.page.locator("#btn-load-esol-demo").click()
        expect(train_err).to_have_count(0)
        self.assertIsNone(train_input.get_attribute("aria-invalid"))
        expect(self.page.locator('label[for="train-file-input"]')).not_to_have_class(re.compile(r"\bis-invalid\b"))

        # 3. Predict: missing model then missing SMILES
        pred_model = self.page.locator("#pred-model-select")
        pred_smiles = self.page.locator("#pred-smiles-input")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-model-select-error")).to_be_visible()
        expect(pred_model).to_have_attribute("aria-invalid", "true")
        expect(pred_model).to_be_focused()

        # Select a model -> clears model error, then empty SMILES flags #pred-smiles-input
        self.page.evaluate(
            """() => {
                const sel = document.getElementById('pred-model-select');
                sel.innerHTML = '<option value="demo_model">demo_model</option>';
                sel.value = 'demo_model';
                sel.dispatchEvent(new Event('change', { bubbles: true }));
            }"""
        )
        expect(self.page.locator("#pred-model-select-error")).to_have_count(0)
        pred_smiles.fill("")
        self.page.locator("#btn-run-predict").click()
        expect(self.page.locator("#pred-smiles-input-error")).to_be_visible()
        expect(pred_smiles).to_have_attribute("aria-invalid", "true")
        expect(pred_smiles).to_be_focused()
        pred_smiles.fill("CCO")
        expect(self.page.locator("#pred-smiles-input-error")).to_have_count(0)

        # 4. Scaffold: empty SMILES
        self.page.locator("#tab-btn-scaffold").click()
        scaf_input = self.page.locator("#scaffold-smiles-input")
        scaf_input.fill("")
        self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-smiles-input-error")).to_be_visible()
        expect(scaf_input).to_have_attribute("aria-invalid", "true")
        expect(scaf_input).to_be_focused()
        scaf_input.fill("c1ccccc1")
        expect(self.page.locator("#scaffold-smiles-input-error")).to_have_count(0)

        # 5. EG-MOF: empty MOF list
        self.page.locator("#tab-btn-egmof").click()
        egmof_input = self.page.locator("#egmof-mof-input")
        egmof_input.fill("")
        self.page.locator("#btn-extract-linkers").click()
        expect(self.page.locator("#egmof-mof-input-error")).to_be_visible()
        expect(egmof_input).to_have_attribute("aria-invalid", "true")
        expect(egmof_input).to_be_focused()
        egmof_input.fill("pcu+N1+E1")
        expect(self.page.locator("#egmof-mof-input-error")).to_have_count(0)

        # 6. Search: empty library preserves search-library-meta in aria-describedby
        self.page.locator("#tab-btn-search").click()
        search_lib = self.page.locator("#search-library")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-library-error")).to_be_visible()
        expect(search_lib).to_have_attribute("aria-invalid", "true")
        expect(search_lib).to_have_attribute("aria-describedby", "search-library-meta search-library-error")
        expect(search_lib).to_be_focused()

        # Selecting a library clears error while keeping search-library-meta
        self.libraries_response = [
            {"stem": "first", "usable": True, "n_molecules": 10, "dim": 2, "size_kb": 1, "mtime": ""}
        ]
        self.page.locator("#btn-refresh-libraries").click()
        expect(self.page.locator("#search-library-error")).to_have_count(0)
        self.assertIsNone(search_lib.get_attribute("aria-invalid"))
        expect(search_lib).to_have_attribute("aria-describedby", "search-library-meta")

        # Search: new SMILES mode empty submit
        self.page.locator("#search-mode-new").click()
        search_smi = self.page.locator("#search-query-smiles")
        search_smi.fill("")
        self.page.locator("#btn-run-search").click()
        expect(self.page.locator("#search-query-smiles-error")).to_be_visible()
        expect(search_smi).to_have_attribute("aria-invalid", "true")
        expect(search_smi).to_be_focused()
        search_smi.fill("CCO")
        expect(self.page.locator("#search-query-smiles-error")).to_have_count(0)

        # 7. Cluster: empty library preserves cluster-library-meta in aria-describedby
        self.page.locator("#tab-btn-cluster").click()
        cluster_lib = self.page.locator("#cluster-library")
        self.page.evaluate(
            """() => {
                const sel = document.getElementById('cluster-library');
                sel.innerHTML = '<option value="">None</option>';
                sel.value = '';
            }"""
        )
        self.page.locator("#btn-run-cluster").click()
        expect(self.page.locator("#cluster-library-error")).to_be_visible()
        expect(cluster_lib).to_have_attribute("aria-invalid", "true")
        expect(cluster_lib).to_have_attribute("aria-describedby", "cluster-library-meta cluster-library-error")
        expect(cluster_lib).to_be_focused()

        # Verify all five hint aria-describedby links resolve to DOM elements
        hint_pairs = [
            ("btn-save-egmof-config", "egmof-config-hint"),
            ("btn-run-egmof-gen", "egmof-gen-note"),
            ("egmof-timeout", "egmof-gen-note"),
            ("search-library", "search-library-meta"),
            ("cluster-library", "cluster-library-meta"),
            ("btn-run-cluster", "cluster-kmeans-hint"),
        ]
        for control_id, hint_id in hint_pairs:
            tokens = (self.page.locator(f"#{control_id}").get_attribute("aria-describedby") or "").split()
            self.assertIn(hint_id, tokens, f"#{control_id} missing #{hint_id} in aria-describedby")
            expect(self.page.locator(f"#{hint_id}")).to_have_count(1)
    def test_reload_restores_egmof_search_cluster_and_predict_controls(self):
        # Configure Predict filter controls (unhide results container to interact with filter bar)
        self.page.locator("#tab-btn-train").click()
        self.page.evaluate("document.getElementById('pred-results').classList.remove('hidden')")
        self.page.locator("#pred-sort-select").select_option("pred_desc")
        self.page.locator("#pred-filter-exclude-nan").check()
        self.page.locator("#pred-filter-min").fill("-2.5")
        self.page.locator("#pred-filter-max").fill("4.5")
        self.page.locator("#pred-filter-top-n").fill("15")

        # Configure all 14 EG-MOF controls
        self.page.locator("#tab-btn-egmof").click()
        self.page.evaluate(
            """
            document.getElementById('egmof-mof-results').classList.remove('hidden');
            document.getElementById('egmof-linker-results').classList.remove('hidden');
            """
        )
        self.page.locator("#egmof-target").fill("32.5")
        self.page.locator("#egmof-num-samples").fill("128")
        self.page.locator("#egmof-sampler").select_option("ddpm")
        self.page.locator("#egmof-steps").fill("80")
        self.page.locator("#egmof-topk").fill("7")
        self.page.locator("#egmof-wmse-target").fill("0.35")
        self.page.locator("#egmof-device").select_option("cpu")
        self.page.locator("#egmof-seed").fill("777")
        self.page.locator("#egmof-timeout").fill("2400")
        self.page.locator("#egmof-cif-opt").select_option("uff")
        self.page.locator("#egmof-cap-mode").select_option("cooh")
        self.page.locator("#egmof-dedup").uncheck()
        self.page.locator("#egmof-only-eligible").uncheck()
        self.page.locator("#egmof-mof-input").fill("pcu+N1+E1,0.12,28.4")

        # Configure Cluster async library dropdown & params
        self.page.locator("#tab-btn-cluster").click()
        expect(self.page.locator("#cluster-library")).to_have_value("first")
        self.page.locator("#cluster-library").select_option("second")
        self.page.locator("#cluster-k").fill("8")

        # Configure Search async library, molecule index (page 2), mode, and query SMILES
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-library").select_option("second")
        expect(self.page.locator("#search-mol-next")).to_be_enabled()
        self.page.locator("#search-mol-next").click()
        expect(self.page.locator("#search-query-index")).to_have_value("200")
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("CC(=O)Oc1ccccc1C(=O)O")

        # Reload and verify everything restores
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#tab-btn-search")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#search-mode-new")).to_have_class(re.compile(r"\bactive\b"))
        expect(self.page.locator("#search-query-smiles")).to_have_value("CC(=O)Oc1ccccc1C(=O)O")
        expect(self.page.locator("#search-library")).to_have_value("second")
        expect(self.page.locator("#search-query-index")).to_have_value("200")

        self.page.locator("#tab-btn-cluster").click()
        expect(self.page.locator("#cluster-library")).to_have_value("second")
        expect(self.page.locator("#cluster-k")).to_have_value("8")

        self.page.locator("#tab-btn-egmof").click()
        expect(self.page.locator("#egmof-target")).to_have_value("32.5")
        expect(self.page.locator("#egmof-num-samples")).to_have_value("128")
        expect(self.page.locator("#egmof-sampler")).to_have_value("ddpm")
        expect(self.page.locator("#egmof-steps")).to_have_value("80")
        expect(self.page.locator("#egmof-topk")).to_have_value("7")
        expect(self.page.locator("#egmof-wmse-target")).to_have_value("0.35")
        expect(self.page.locator("#egmof-device")).to_have_value("cpu")
        expect(self.page.locator("#egmof-seed")).to_have_value("777")
        expect(self.page.locator("#egmof-timeout")).to_have_value("2400")
        expect(self.page.locator("#egmof-cif-opt")).to_have_value("uff")
        expect(self.page.locator("#egmof-cap-mode")).to_have_value("cooh")
        expect(self.page.locator("#egmof-dedup")).not_to_be_checked()
        expect(self.page.locator("#egmof-only-eligible")).not_to_be_checked()
        expect(self.page.locator("#egmof-mof-input")).to_have_value("pcu+N1+E1,0.12,28.4")

        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#pred-sort-select")).to_have_value("pred_desc")
        expect(self.page.locator("#pred-filter-exclude-nan")).to_be_checked()
        expect(self.page.locator("#pred-filter-min")).to_have_value("-2.5")
        expect(self.page.locator("#pred-filter-max")).to_have_value("4.5")
        expect(self.page.locator("#pred-filter-top-n")).to_have_value("15")

    def test_indexeddb_snapshots_restore_train_dataset_and_panel_results_without_clobbering_active_job(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "solubility", "label"],
            "smiles_col": "smiles",
            "target_candidates": ["solubility", "label"],
            "row_count": 3,
            "rows": [
                {"smiles": "CCO", "solubility": "-0.5", "label": "active"},
                {"smiles": "c1ccccc1", "solubility": "-2.1", "label": "inactive"},
                {"smiles": "CC(=O)O", "solubility": "0.1", "label": "active"},
            ],
        })
        self.scaffold_handler = lambda route, payload: route.fulfill(json={
            "total_molecules": 2,
            "unique_scaffolds": 2,
            "max_cluster_count": 1,
            "max_cluster_pct": 50.0,
            "output_csv_name": "scaf_test.csv",
            "top_scaffolds": [],
            "rows": [
                {"index": 0, "name": "MolA", "smiles": "CCO", "scaffold": "", "cluster_id": 0, "split": "train"},
                {"index": 1, "name": "MolB", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "cluster_id": 1, "split": "test"},
            ],
        })

        # Load training CSV and select custom target column
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files(
            {"name": "train.csv", "mimeType": "text/csv", "buffer": b"smiles,solubility,label\nCCO,-0.5,active\n"}
        )
        expect(self.page.locator("#train-csv-mapper")).to_be_visible()
        expect(self.page.locator("#train-dataset-status")).to_contain_text("3")

        # Run scaffold split to produce a completed panel result
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("MolA,CCO\nMolB,c1ccccc1")
        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaf-stat-total")).to_have_text("2")

        # Reload and verify both train dataset + mapper and scaffold results are hydrated from IndexedDB
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaf-stat-total")).to_have_text("2")

        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#train-csv-mapper")).to_be_visible()
        expect(self.page.locator("#train-smiles-col")).to_have_value("smiles")
        expect(self.page.locator("#train-target-col")).to_have_value("solubility")
        expect(self.page.locator("#train-dataset-status")).to_contain_text("3")

    def test_train_scoring_filters_and_resets_across_task_switches(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "activity"],
            "smiles_col": "smiles",
            "target_candidates": ["activity"],
            "row_count": 2,
            "rows": [
                {"smiles": "CCO", "activity": "active"},
                {"smiles": "c1ccccc1", "activity": "inactive"},
            ],
        })

        self.page.locator("#tab-btn-train").click()
        # Default is regression: regression options enabled, classification options disabled
        expect(self.page.locator("#tr-task-type")).to_have_value("regression")
        self.assertTrue(self.page.locator("#tr-scoring option[value='roc_auc']").is_disabled())
        self.assertFalse(self.page.locator("#tr-scoring option[value='r2']").is_disabled())

        # Pick r2, then manually switch to classification -> resets to auto & disables r2
        self.page.locator("#tr-scoring").select_option("r2")
        self.page.locator("#tr-task-type").select_option("classification")
        expect(self.page.locator("#tr-scoring")).to_have_value("auto")
        self.assertTrue(self.page.locator("#tr-scoring option[value='r2']").is_disabled())
        self.assertFalse(self.page.locator("#tr-scoring option[value='roc_auc']").is_disabled())
        expect(self.page.locator("#global-toast")).to_contain_text("r2")

        # Switch back to regression, choose r2, then upload classification CSV -> auto-detect resets to auto
        self.page.locator("#tr-task-type").select_option("regression")
        self.page.locator("#tr-scoring").select_option("r2")
        self.page.locator("#train-file-input").set_input_files(
            {"name": "clf.csv", "mimeType": "text/csv", "buffer": b"smiles,activity\nCCO,active\nc1ccccc1,inactive\n"}
        )
        expect(self.page.locator("#tr-task-type")).to_have_value("classification")
        expect(self.page.locator("#tr-scoring")).to_have_value("auto")
        self.assertTrue(self.page.locator("#tr-scoring option[value='r2']").is_disabled())

    def test_session_status_reflects_blocked_indexeddb_in_en_and_zh(self):
        ctx = self.browser.new_context()
        self.addCleanup(ctx.close)
        ctx.add_init_script(
            """
            localStorage.setItem('zao-lang', 'en');
            Object.defineProperty(window, 'indexedDB', {
              get() { throw new DOMException('Blocked', 'SecurityError'); }
            });
            """
        )
        page = ctx.new_page()
        page.set_default_timeout(5000)
        page.route("http://workbench.test/**", self.route)
        page.goto("http://workbench.test/")
        expect(page.locator("#session-save-status")).to_have_class(re.compile(r"\bunavailable\b"))
        expect(page.locator("#session-save-text")).to_contain_text("Snapshot storage unavailable")

        # Switch to Chinese and verify localized status updates too
        page.locator("#btn-lang-toggle").click()
        expect(page.locator("#session-save-text")).to_contain_text("结果快照存储不可用")

    def test_search_single_query_double_click_guards_inspect_and_releases_on_invalid(self):
        held = []

        def hold_inspect(route, payload):
            held.append((route, payload))

        self.inspect_handler = hold_inspect
        self.page.locator("#tab-btn-search").click()
        expect(self.page.locator("#search-library")).to_have_value("first")
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("INVALID_SMI")

        btn = self.page.locator("#btn-run-search")
        btn.click()
        expect(btn).to_be_disabled()
        expect(btn).to_have_attribute("aria-busy", "true")
        expect(btn).to_contain_text("Checking")
        # Attempt a second programmatic click while inspect is still in flight
        self.page.evaluate("document.getElementById('btn-run-search').click()")
        self.assertEqual(len(held), 1)
        self.assertEqual(len(self.inspect_inputs), 1)

        # Resolve inspect as ineligible -> button re-enables and no /api/search call is made
        route, _ = held.pop()
        route.fulfill(json={
            "inspected": 1,
            "total_received": 1,
            "items": [{"smiles": "INVALID_SMI", "canonical_smiles": None, "eligible": False, "reason": "invalid_smiles"}],
        })
        expect(btn).to_be_enabled()
        expect(btn).not_to_have_attribute("aria-busy", "true")
        self.assertEqual(self.search_inputs, [])

    def test_predict_double_click_guards_preflight_and_blocks_on_null(self):
        self.system_models = [{"name": "solubility_v1", "task_type": "regression", "size_kb": 12}]
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#pred-model-select")).to_have_value("solubility_v1")

        held = []

        def hold_preflight(route, payload):
            held.append((route, payload))

        self.preflight_handler = hold_preflight
        # Set value directly to avoid waiting for the 450ms debounce before clicking Run
        self.page.evaluate("document.getElementById('pred-smiles-input').value = 'CCO'")

        btn = self.page.locator("#btn-run-predict")
        btn.click()
        expect(btn).to_be_disabled()
        expect(btn).to_have_attribute("aria-busy", "true")
        expect(btn).to_contain_text("Checking")
        self.page.evaluate("document.getElementById('btn-run-predict').click()")
        self.assertEqual(len(held), 1)
        self.assertEqual(len(self.preflight_inputs), 1)

        # Fail preflight (runPredictPreflight returns null) -> must block submission and release busy
        route, _ = held.pop()
        route.fulfill(status=500, json={"detail": "Preflight service unavailable"})
        expect(btn).to_be_enabled()
        expect(btn).not_to_have_attribute("aria-busy", "true")
        self.assertEqual(self.predict_inputs, [])
        expect(self.page.locator("#global-toast")).to_contain_text("Preflight service unavailable")

    def test_library_match_shows_checking_error_and_switches_language(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "y"],
            "smiles_col": "smiles",
            "target_candidates": ["y"],
            "row_count": 2,
            "rows": [{"smiles": "CCO", "y": "1.0"}, {"smiles": "CCC", "y": "2.0"}],
        })
        self.preflight_handler = lambda route, payload: route.fulfill(json={
            "evaluated_rows": len(payload["smiles"]),
            "eligible_count": len(payload["smiles"]),
            "ineligible_count": 0,
            "items": [],
        })
        held_matches = []

        def hold_match(route, stem, payload):
            held_matches.append((route, stem, payload))

        self.match_handler = hold_match
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#tr-library-select option[value='first']")).to_have_count(1)

        self.page.locator("#train-file-input").set_input_files(
            {"name": "train.csv", "mimeType": "text/csv", "buffer": b"smiles,y\nCCO,1.0\nCCC,2.0\n"}
        )
        expect(self.page.locator("#train-dataset-status")).to_contain_text("2")
        self.page.locator("#tr-library-select").select_option("first")

        tr_status = self.page.locator("#tr-library-match-status")
        expect(tr_status).to_have_class(re.compile(r"\bis-checking\b"))
        expect(tr_status).to_contain_text("Checking saved embedding library matches")

        # Switch language while checking -> label updates immediately without resetting
        self.page.locator("#btn-lang-toggle").click()
        expect(tr_status).to_contain_text("正在匹配已保存的表征库")
        self.page.locator("#btn-lang-toggle").click()
        expect(tr_status).to_contain_text("Checking saved embedding library matches")

        # Fail Train match request -> visible error class & message (not generic hint)
        route, _, _ = held_matches.pop(0)
        route.fulfill(status=500, json={"detail": "Disk read error"})
        expect(tr_status).to_have_class(re.compile(r"\bis-error\b"))
        expect(tr_status).to_contain_text("Library match check failed: Disk read error")

        # Test Predict match checking + failure + language switch
        self.page.evaluate("document.getElementById('pred-smiles-input').value = 'CCO'")
        self.page.locator("#pred-library-select").select_option("second")
        pred_status = self.page.locator("#pred-library-match-status")
        expect(pred_status).to_have_class(re.compile(r"\bis-checking\b"))
        expect(pred_status).to_contain_text("Checking saved embedding library matches")

        route, _, _ = held_matches.pop(0)
        route.fulfill(status=503, json={"detail": "Library corrupt"})
        expect(pred_status).to_have_class(re.compile(r"\bis-error\b"))
        expect(pred_status).to_contain_text("Library match check failed: Library corrupt")

        self.page.locator("#btn-lang-toggle").click()
        expect(tr_status).to_contain_text("表征库匹配检查失败：Disk read error")
        expect(pred_status).to_contain_text("表征库匹配检查失败：Library corrupt")

    def test_reload_restores_reuse_libraries_and_runs_advisor_preflights(self):
        self.system_models = [{"name": "solubility_v1", "task_type": "regression", "size_kb": 12}]
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "solubility"],
            "smiles_col": "smiles",
            "target_candidates": ["solubility"],
            "row_count": 3,
            "rows": [
                {"smiles": "CCO", "solubility": "-0.7"},
                {"smiles": "c1ccccc1", "solubility": "-2.1"},
                {"smiles": "CC(=O)O", "solubility": "0.1"},
            ],
        })
        self.preflight_handler = lambda route, payload: route.fulfill(json={
            "evaluated_rows": len(payload["smiles"]),
            "eligible_count": len(payload["smiles"]),
            "ineligible_count": 0,
            "generic_scaffolds": 2,
            "murcko_scaffolds": 2,
            "items": [],
        })

        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Populate Train dataset + Train/Predict reuse libraries + Predict & Scaffold SMILES
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#tr-library-select option[value='second']")).to_have_count(1)
        self.page.locator("#train-file-input").set_input_files(
            {"name": "esol.csv", "mimeType": "text/csv", "buffer": b"smiles,solubility\nCCO,-0.7\nc1ccccc1,-2.1\nCC(=O)O,0.1\n"}
        )
        expect(self.page.locator("#train-dataset-status")).to_contain_text("3")
        self.page.locator("#tr-library-select").select_option("second")
        self.page.locator("#pred-library-select").select_option("first")
        self.page.locator("#pred-smiles-input").fill("MolP,CCO\nMolQ,CCC")
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("MolS1,CCO\nMolS2,c1ccccc1")
        # Flush debounced draft save before reloading
        self.page.wait_for_timeout(350)

        self.preflight_inputs.clear()
        self.match_inputs.clear()

        # Reload page
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Wait for restored libraries and automatic preflights + matches
        expect(self.page.locator("#tr-library-select")).to_have_value("second")
        expect(self.page.locator("#pred-library-select")).to_have_value("first")
        expect(self.page.locator("#scaffold-rec-card")).to_be_visible()

        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#tr-library-match-status")).to_have_class(re.compile(r"\bis-matched\b"))
        expect(self.page.locator("#pred-library-match-status")).to_have_class(re.compile(r"\bis-matched\b"))
        expect(self.page.locator("#train-rec-card")).to_be_visible()
        # Verify preflights were triggered for Train, Predict, and Scaffold inputs on reload
        self.assertGreaterEqual(len(self.preflight_inputs), 3)
        matched_stems = {stem for stem, _ in self.match_inputs}
        self.assertIn("second", matched_stems)
        self.assertIn("first", matched_stems)

    def test_reset_session_drafts_requires_confirmation_clears_state_and_preserves_jobs(self):
        self.queue = {
            "running": {"job_id": "fifo", "kind": "encode", "status": "running"},
            "queued": [],
            "background": [],
            "total": 1,
            "active_total": 1,
        }
        self.page.locator("#encode-smiles-input").fill("MolA,CCO")
        self.page.wait_for_timeout(350)
        self.assertIsNotNone(self.page.evaluate("localStorage.getItem('zao-workbench-state')"))

        # Dismiss confirmation -> draft must stay intact
        self.page.once("dialog", lambda dialog: dialog.dismiss())
        self.page.locator("#btn-reset-session").click()
        expect(self.page.locator("#encode-smiles-input")).to_have_value("MolA,CCO")
        self.assertIsNotNone(self.page.evaluate("localStorage.getItem('zao-workbench-state')"))

        # Accept confirmation -> clears localStorage, IndexedDB, drafts, updates status, preserves server jobs
        before_paths = list(self.requested_paths)
        self.page.once("dialog", lambda dialog: dialog.accept())
        self.page.locator("#btn-reset-session").click()

        expect(self.page.locator("#encode-smiles-input")).to_have_value("")
        expect(self.page.locator("#session-save-text")).to_contain_text("Session drafts and snapshots cleared")
        self.assertIsNone(self.page.evaluate("localStorage.getItem('zao-workbench-state')"))

        # Language switch updates the reset status text cleanly
        self.page.locator("#btn-lang-toggle").click()
        expect(self.page.locator("#session-save-text")).to_contain_text("会话草稿与快照已重置")
        expect(self.page.locator("#btn-reset-session")).to_have_text("重置会话草稿")

        # Verify no cancel or delete job API calls were triggered
        new_paths = self.requested_paths[len(before_paths):]
        self.assertFalse(any("cancel" in p or "/api/history/" in p for p in new_paths))

    def test_busy_buttons_stay_focusable_with_aria_disabled_click_guard_and_announcements(self):
        # 1. System refresh button activated with Enter stays focused, blocks re-activation, announces status
        self.page.locator("#tab-btn-system").click()
        held_system = []
        self.system_handler = lambda route: held_system.append(route)

        refresh_btn = self.page.locator("#btn-refresh-system")
        refresh_btn.focus()
        self.page.keyboard.press("Enter")

        expect(refresh_btn).to_have_attribute("aria-disabled", "true")
        expect(refresh_btn).to_have_attribute("aria-busy", "true")
        self.assertEqual(len(held_system), 1)

        busy_state = self.page.evaluate(
            """() => {
                const btn = document.getElementById('btn-refresh-system');
                const cs = getComputedStyle(btn);
                return {
                    activeId: document.activeElement?.id || null,
                    nativeDisabled: btn.disabled,
                    cursor: cs.cursor,
                    pointerEvents: cs.pointerEvents,
                    outlineStyle: cs.outlineStyle,
                    outlineWidth: cs.outlineWidth,
                };
            }"""
        )
        self.assertEqual(busy_state["activeId"], "btn-refresh-system")
        self.assertFalse(busy_state["nativeDisabled"])
        self.assertEqual(busy_state["cursor"], "not-allowed")
        self.assertNotEqual(busy_state["pointerEvents"], "none")
        self.assertNotEqual(busy_state["outlineStyle"], "none")

        # Capture-phase click guard blocks Enter, Space, and pointer/programmatic clicks
        self.page.keyboard.press("Enter")
        self.page.keyboard.press("Space")
        self.page.evaluate("document.getElementById('btn-refresh-system').click()")
        self.assertEqual(len(held_system), 1)

        # Polite live region announced busy start without stealing focus
        self.page.wait_for_function(
            "() => (document.getElementById('a11y-status-announcer')?.textContent || '').trim().length > 0"
        )
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-refresh-system")

        # Complete refresh -> button stays focused, aria-disabled & aria-busy cleared, completion announced
        held_system.pop().fulfill(
            json={
                "workbench_version": "0.6.0",
                "windows": {"zao": "0.1.0"},
                "ram": {"avail_gb": 8, "total_gb": 16},
                "models": self.system_models,
            }
        )
        expect(refresh_btn).not_to_have_attribute("aria-busy", "true")
        expect(refresh_btn).not_to_have_attribute("aria-disabled", "true")
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-refresh-system")
        self.page.wait_for_function(
            "() => { const txt = (document.getElementById('a11y-status-announcer')?.textContent || ''); return txt.includes('finished') || txt.includes('已完成'); }"
        )
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-refresh-system")

        # 2. Scaffold analyze button activated with Space stays focused and preserves aria-disabled on #btn-scaffold-to-train
        held_scaffold = []
        self.scaffold_handler = lambda route, payload: held_scaffold.append((route, payload))
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("MolA,CCO\nMolB,c1ccccc1")

        scaffold_btn = self.page.locator("#btn-run-scaffold")
        scaffold_btn.focus()
        self.page.keyboard.press("Space")

        expect(scaffold_btn).to_have_attribute("aria-disabled", "true")
        expect(scaffold_btn).to_have_attribute("aria-busy", "true")
        self.assertEqual(len(held_scaffold), 1)
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-run-scaffold")

        self.page.keyboard.press("Space")
        self.page.keyboard.press("Enter")
        self.page.evaluate("document.getElementById('btn-run-scaffold').click()")
        self.assertEqual(len(held_scaffold), 1)

        route, _ = held_scaffold.pop()
        route.fulfill(
            json={
                "total_molecules": 2,
                "unique_scaffolds": 2,
                "max_cluster_count": 1,
                "max_cluster_pct": 50.0,
                "output_csv_name": "scaffold_test.csv",
                "split_counts": {"train": 2},
                "top_scaffolds": [
                    {"label": "c1ccccc1", "count": 1, "svg": ""},
                ],
                "rows": [
                    {"index": 0, "name": "MolA", "smiles": "CCO", "scaffold": "", "cluster_size": 1, "split": "train", "target": None},
                    {"index": 1, "name": "MolB", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "cluster_size": 1, "split": "train", "target": None},
                ],
            }
        )
        expect(scaffold_btn).not_to_have_attribute("aria-busy", "true")
        expect(scaffold_btn).not_to_have_attribute("aria-disabled", "true")
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-run-scaffold")
        # Precondition unmet (no targets) -> #btn-scaffold-to-train stays aria-disabled="true"
        expect(self.page.locator("#btn-scaffold-to-train")).to_have_attribute("aria-disabled", "true")

    def test_cancel_button_stays_focusable_while_cancelling_and_restores_focus_when_hidden(self):
        encode_posts = []
        cancel_posts = []
        held_cancel = []
        job_state = {"status": "running", "logs": ["Encoding started"]}

        def on_encode(route, payload):
            encode_posts.append(payload)
            return route.fulfill(json={"job_id": "enc-job-1"})

        def on_job(route, job_id):
            if job_id != "enc-job-1":
                return False
            return route.fulfill(
                json={
                    "job_id": job_id,
                    "kind": "encode",
                    "status": job_state["status"],
                    "logs": job_state["logs"],
                    "error": "Job cancelled" if job_state["status"] == "cancelled" else None,
                }
            )

        def on_cancel(route, job_id):
            cancel_posts.append(job_id)
            held_cancel.append(route)

        self.encode_handler = on_encode
        self.job_handler = on_job
        self.cancel_handler = on_cancel

        self.page.locator("#encode-smiles-input").fill("MolA,CCO")
        run_btn = self.page.locator("#btn-run-encode")
        run_btn.focus()
        self.page.keyboard.press("Enter")

        expect(run_btn).to_have_attribute("aria-disabled", "true")
        expect(run_btn).to_have_attribute("aria-busy", "true")
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-run-encode")
        self.assertEqual(len(encode_posts), 1)

        # Pressing Enter again on busy #btn-run-encode triggers no duplicate request
        self.page.keyboard.press("Enter")
        self.page.keyboard.press("Space")
        self.page.evaluate("document.getElementById('btn-run-encode').click()")
        self.assertEqual(len(encode_posts), 1)

        # Focus #btn-cancel-encode and press Enter -> stays focusable with aria-disabled="true" & aria-busy="true"
        cancel_btn = self.page.locator("#btn-cancel-encode")
        expect(cancel_btn).to_be_visible()
        cancel_btn.focus()
        self.page.keyboard.press("Enter")

        expect(cancel_btn).to_have_attribute("aria-disabled", "true")
        expect(cancel_btn).to_have_attribute("aria-busy", "true")
        self.assertEqual(len(cancel_posts), 1)
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-cancel-encode")
        self.assertFalse(self.page.evaluate("document.getElementById('btn-cancel-encode').disabled"))

        # Second Enter / Space / click while cancelling triggers no duplicate cancel request
        self.page.keyboard.press("Enter")
        self.page.keyboard.press("Space")
        self.page.evaluate("document.getElementById('btn-cancel-encode').click()")
        self.assertEqual(len(cancel_posts), 1)

        # Complete cancellation -> cancel button hides and moves focus to #btn-run-encode (not BODY)
        job_state["status"] = "cancelled"
        held_cancel.pop().fulfill(json={"ok": True, "job_id": "enc-job-1", "status": "cancelling"})

        expect(cancel_btn).to_be_hidden()
        expect(run_btn).not_to_have_attribute("aria-busy", "true")
        expect(run_btn).not_to_have_attribute("aria-disabled", "true")
        self.assertEqual(self.page.evaluate("document.activeElement?.id"), "btn-run-encode")

    def test_queue_board_reflows_without_horizontal_overflow_at_320px(self):
        p = self.page
        running_id = "20261215-encode-very-long-unbroken-job-identifier-0000123456789abcdef"
        queued_id = "20261215-train-queued-job-9876543210"
        bg_id = "20261215-cluster-background-job-abcdef123456"
        self.queue = {
            "running": {
                "job_id": running_id,
                "kind": "encode",
                "label": "Encode_SuperLongUnbrokenBatchNameForReflowVerification_ESOL_Dataset_2026",
                "job_status": "running",
                "running_sec": 42,
                "cancellable": True,
                "progress": {"current": 48, "total": 120, "unit": "molecules"},
            },
            "queued": [
                {
                    "job_id": queued_id,
                    "kind": "train",
                    "position": 1,
                    "label": "Train Ridge Solubility Regression Model On Extended Screening Library",
                    "job_status": "queued",
                    "waiting_sec": 18,
                    "cancellable": True,
                },
            ],
            "background": [
                {
                    "job_id": bg_id,
                    "kind": "cluster",
                    "label": "Cluster 12000 Molecules With Hierarchical Scaffold Similarity Analysis",
                    "job_status": "running",
                    "cancellable": True,
                    "progress": {"current": 3, "total": 10, "unit": "batches"},
                },
            ],
            "total": 3,
            "active_total": 3,
        }
        p.route(
            f"**/api/jobs/{running_id}",
            lambda route: route.fulfill(json={
                "kind": "encode",
                "status": "running",
                "logs": [
                    "[info] encoding batch 1/3 with unbroken_token_" + ("x" * 90),
                    "[info] completed 48/120 molecules",
                ],
            }),
        )

        p.set_viewport_size({"width": 320, "height": 640})
        p.locator("#tab-btn-history").click()
        expect(p.locator("#btn-queue-cancel-running")).to_be_visible()
        expect(p.locator(f'[data-queue-inspect="{queued_id}"]')).to_be_visible()
        expect(p.locator(f'[data-queue-cancel="{queued_id}"]')).to_be_visible()
        expect(p.locator(f'[data-queue-inspect="{bg_id}"]')).to_be_visible()
        expect(p.locator(f'[data-queue-cancel="{bg_id}"]')).to_be_visible()

        def assert_no_overflow_and_controls_in_viewport(locale_label):
            scroll_width = p.evaluate("document.documentElement.scrollWidth")
            self.assertLessEqual(
                scroll_width,
                320,
                f"{locale_label}: documentElement.scrollWidth={scroll_width} exceeded 320px",
            )
            selectors = [
                "#btn-queue-toggle-log",
                "#btn-queue-cancel-running",
                f'[data-queue-inspect="{queued_id}"]',
                f'[data-queue-cancel="{queued_id}"]',
                f'[data-queue-inspect="{bg_id}"]',
                f'[data-queue-cancel="{bg_id}"]',
            ]
            for sel in selectors:
                box = p.locator(sel).bounding_box()
                self.assertIsNotNone(box, f"{locale_label}: missing bounding box for {sel}")
                self.assertGreater(box["width"], 0, f"{locale_label}: zero width for {sel}")
                self.assertGreater(box["height"], 0, f"{locale_label}: zero height for {sel}")
                self.assertGreaterEqual(box["x"], 0, f"{locale_label}: {sel} clipped left ({box})")
                self.assertLessEqual(
                    box["x"] + box["width"],
                    320.5,
                    f"{locale_label}: {sel} overflowed right ({box})",
                )

        # Verify EN locale with log collapsed and expanded
        assert_no_overflow_and_controls_in_viewport("en-collapsed")
        p.locator("#btn-queue-toggle-log").click()
        expect(p.locator("#queue-running-log-box")).to_be_visible()
        expect(p.locator("#queue-running-log-box")).to_contain_text("completed 48/120 molecules")
        assert_no_overflow_and_controls_in_viewport("en-expanded")

        # Switch to zh-CN and verify both expanded and collapsed states
        p.locator("#btn-lang-toggle").click()
        expect(p.locator("html")).to_have_attribute("lang", "zh-CN")
        assert_no_overflow_and_controls_in_viewport("zh-expanded")
        p.locator("#btn-queue-toggle-log").click()
        expect(p.locator("#queue-running-log-box")).to_be_hidden()
        assert_no_overflow_and_controls_in_viewport("zh-collapsed")

        # Verify desktop layout preserves two-column .queue-board
        p.set_viewport_size({"width": 1280, "height": 800})
        now_box = p.locator("#queue-now").bounding_box()
        list_box = p.locator("#queue-list").bounding_box()
        self.assertIsNotNone(now_box)
        self.assertIsNotNone(list_box)
        self.assertLess(now_box["x"] + now_box["width"], list_box["x"] + 1)

    def test_decimer_toolbar_focus_and_empty_filter_live_region(self):
        self._mock_decimer()
        self.decimer_event = {
            "type": "done",
            "pages": 1,
            "pages_processed": 1,
            "truncated": False,
            "structures_dropped": 0,
            "warnings": [],
            "results": [
                {
                    "page": 1,
                    "index": 0,
                    "smiles": "OC(=O)c1ccccc1",
                    "confidence": 0.96,
                    "is_structure": True,
                    "incomplete": False,
                    "valid": True,
                    "crop": None,
                }
            ],
        }
        rows = self._start_decimer("encode")
        expect(rows).to_have_count(1)
        expect(self.page.locator("#decimer-toolbar")).to_be_visible()

        # Select valid molecule so #decimer-clear-selection is enabled, then activate Clear selection.
        self.page.locator("#decimer-select-valid").click()
        clear_btn = self.page.locator("#decimer-clear-selection")
        expect(clear_btn).to_be_enabled()
        clear_btn.focus()
        expect(clear_btn).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(clear_btn).to_be_disabled()
        # Focus must move to an enabled sibling inside #decimer-toolbar, never document.body.
        active_id = self.page.evaluate("document.activeElement?.id || document.activeElement?.tagName")
        self.assertIn(active_id, ("decimer-select-valid", "decimer-select-high", "decimer-filter-flagged", "decimer-toolbar"))
        expect(self.page.locator("#decimer-select-valid")).to_be_focused()

        # Toggle #decimer-filter-flagged with 0 flagged rows: live region announces empty state and focus stays on button.
        flagged_btn = self.page.locator("#decimer-filter-flagged")
        filter_empty = self.page.locator("#decimer-filter-empty")
        expect(filter_empty).to_have_attribute("role", "status")
        expect(filter_empty).to_have_attribute("aria-live", "polite")
        expect(filter_empty).to_have_attribute("aria-atomic", "true")
        expect(filter_empty).to_be_hidden()

        flagged_btn.focus()
        self.page.keyboard.press("Enter")
        expect(flagged_btn).to_have_attribute("aria-pressed", "true")
        expect(flagged_btn).to_be_focused()
        expect(filter_empty).to_be_visible()
        expect(filter_empty).to_contain_text("No flagged structures need manual review.")

        # Toggling off hides and clears text; toggling back on refreshes text for re-announcement.
        self.page.keyboard.press("Enter")
        expect(filter_empty).to_be_hidden()
        self.assertEqual(self.page.evaluate("document.getElementById('decimer-filter-empty').textContent"), "")
        self.page.keyboard.press("Enter")
        expect(filter_empty).to_be_visible()
        expect(filter_empty).to_contain_text("No flagged structures need manual review.")
        expect(flagged_btn).to_be_focused()

    def test_workflow_chain_banner_focus_on_retry_cancel_and_dismiss(self):
        paused_snapshot = {
            "chainId": "chain_focus_1",
            "steps": [{"target": "cluster", "payload": {"library": "first", "validCount": 4}}],
            "currentIndex": 0,
            "waitingForSlot": "cluster",
            "activeJobId": None,
            "pendingSubmission": False,
            "status": "paused",
            "pauseReason": "Cluster slot busy",
            "pauseReasonI18n": None,
        }

        def seed_paused_chain():
            self.page.evaluate(
                """(snap) => new Promise((resolve, reject) => {
                    const req = indexedDB.open('zao-workbench-snapshots', 1);
                    req.onupgradeneeded = () => {
                        if (!req.result.objectStoreNames.contains('snapshots')) {
                            req.result.createObjectStore('snapshots');
                        }
                    };
                    req.onsuccess = () => {
                        const db = req.result;
                        const tx = db.transaction('snapshots', 'readwrite');
                        tx.objectStore('snapshots').put({ updatedAt: Date.now(), data: snap }, 'workflowChain');
                        tx.oncomplete = () => { db.close(); resolve(); };
                        tx.onerror = () => reject(tx.error);
                    };
                    req.onerror = () => reject(req.error);
                })""",
                paused_snapshot,
            )

        seed_paused_chain()
        self.page.route("**/api/cluster", lambda route: route.fulfill(json={"job_id": "job_cluster_1"}))
        self.page.route(
            "**/api/jobs/job_cluster_1",
            lambda route: route.fulfill(
                json={"job_id": "job_cluster_1", "kind": "cluster", "status": "running", "progress": 0.5, "logs": []}
            ),
        )
        self.page.route("**/api/jobs/job_cluster_1/cancel", lambda route: route.fulfill(json={"cancelled": True}))
        self.page.reload()
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()

        # Activating #btn-retry-chain moves focus to #btn-cancel-chain before #btn-retry-chain hides (never BODY).
        self.page.evaluate("""() => {
            window.__focusTrail = [];
            document.addEventListener('focusin', (e) => {
                window.__focusTrail.push(e.target?.id || e.target?.tagName);
            });
        }""")
        self.page.locator("#btn-retry-chain").focus()
        expect(self.page.locator("#btn-retry-chain")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#btn-retry-chain")).to_be_hidden()
        expect(self.page.locator("#btn-cancel-chain")).to_be_visible()
        trail = self.page.evaluate("window.__focusTrail")
        self.assertIn("btn-cancel-chain", trail, f"expected focus to move to #btn-cancel-chain, got {trail}")
        self.assertNotIn("BODY", trail)

        # Activating #btn-cancel-chain hides #workflow-chain-banner and moves focus to active tab panel or #main-content.
        self.page.locator("#btn-cancel-chain").focus()
        expect(self.page.locator("#btn-cancel-chain")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement?.id || document.activeElement?.tagName")
        self.assertIn(active_id, ("panel-cluster", "panel-encode", "main-content"))
        self.assertNotEqual(active_id, "BODY")

        # Seed paused chain again and activate #btn-dismiss-chain -> focus moves to active tab panel or #main-content.
        seed_paused_chain()
        self.page.reload()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_visible()
        self.page.locator("#btn-dismiss-chain").focus()
        expect(self.page.locator("#btn-dismiss-chain")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement?.id || document.activeElement?.tagName")
        self.assertIn(active_id, ("panel-cluster", "panel-encode", "main-content"))
        self.assertNotEqual(active_id, "BODY")

    def test_library_recommendation_bars_focus_on_apply_and_dismiss(self):
        self.presets_response = {
            "train_demo_esol": [
                {"name": "Ethanol", "smiles": "CCO", "logS": -0.5},
                {"name": "Methanol", "smiles": "CO", "logS": -0.2},
            ]
        }
        self.page.route(
            "**/api/libraries/best-match",
            lambda route: route.fulfill(
                json={
                    "library": "first",
                    "matched": 2,
                    "total": 2,
                    "coverage": 1.0,
                }
            ),
        )
        self.page.reload()
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#tr-library-select option[value='first']")).to_have_count(1)

        # Predict: paste SMILES so #predict-lib-rec-bar is the only content in #predict-rec-card.
        self.page.fill("#pred-smiles-input", "Ethanol,CCO\nMethanol,CO")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_visible()

        # Dismissing #predict-lib-rec-bar when card hides moves focus to enclosing #panel-train (not BODY).
        self.page.locator("#btn-dismiss-predict-lib-rec").focus()
        expect(self.page.locator("#btn-dismiss-predict-lib-rec")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#predict-rec-card")).to_be_hidden()
        active_id = self.page.evaluate("document.activeElement?.id || document.activeElement?.tagName")
        self.assertEqual(active_id, "panel-train")

        # Change Predict input to surface #predict-lib-rec-bar again, then Apply -> focus moves to #pred-library-select.
        self.page.fill("#pred-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O\nCaffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_visible()
        self.page.locator("#btn-apply-predict-lib-rec").focus()
        expect(self.page.locator("#btn-apply-predict-lib-rec")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#pred-library-select")).to_have_value("first")
        expect(self.page.locator("#predict-lib-rec-bar")).to_be_hidden()
        expect(self.page.locator("#pred-library-select")).to_be_focused()

        # Train: load ESOL demo so #train-rec-card has bullets + #train-lib-rec-bar.
        with self.page.expect_response("**/api/libraries/best-match"):
            self.page.locator("#btn-load-esol-demo").click()
        expect(self.page.locator("#train-lib-rec-bar")).to_be_visible()

        # Dismissing #train-lib-rec-bar while #train-rec-card stays visible keeps focus inside #train-rec-card.
        self.page.locator("#btn-dismiss-train-lib-rec").focus()
        expect(self.page.locator("#btn-dismiss-train-lib-rec")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#train-lib-rec-bar")).to_be_hidden()
        expect(self.page.locator("#train-rec-card")).to_be_visible()
        in_card = self.page.evaluate(
            "Boolean(document.getElementById('train-rec-card')?.contains(document.activeElement))"
        )
        self.assertTrue(in_card, "focus must remain inside #train-rec-card when lib bar hides")

        # Reload with a clean snapshot and different Train preset to re-surface #train-lib-rec-bar, then Apply -> focus moves to #tr-library-select.
        self.presets_response = {
            "train_demo_esol": [
                {"name": "Benzene", "smiles": "c1ccccc1", "logS": -2.1},
                {"name": "Toluene", "smiles": "Cc1ccccc1", "logS": -2.5},
            ]
        }
        self.page.evaluate("""async () => {
            localStorage.removeItem('zao-workbench-state');
            await new Promise((resolve) => {
                const req = indexedDB.deleteDatabase('zao-workbench-snapshots');
                req.onsuccess = req.onerror = req.onblocked = () => resolve();
            });
        }""")
        with self.page.expect_response("**/api/presets"):
            self.page.reload()
        self.page.locator("#tab-btn-train").click()
        expect(self.page.locator("#tr-library-select option[value='first']")).to_have_count(1)
        with self.page.expect_response("**/api/libraries/best-match"):
            self.page.locator("#btn-load-esol-demo").click()
        expect(self.page.locator("#train-lib-rec-bar")).to_be_visible()
        self.page.locator("#btn-apply-train-lib-rec").focus()
        expect(self.page.locator("#btn-apply-train-lib-rec")).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#tr-library-select")).to_have_value("first")
        expect(self.page.locator("#train-lib-rec-bar")).to_be_hidden()
        expect(self.page.locator("#tr-library-select")).to_be_focused()

    def _read_raw_snapshot_record(self, key):
        return self.page.evaluate(
            """async (snapKey) => {
              const db = await new Promise((resolve, reject) => {
                const req = indexedDB.open("zao-workbench-snapshots", 1);
                req.onsuccess = () => resolve(req.result);
                req.onerror = () => reject(req.error);
              });
              try {
                return await new Promise((resolve, reject) => {
                  const tx = db.transaction("snapshots", "readonly");
                  const req = tx.objectStore("snapshots").get(snapKey);
                  req.onsuccess = () => resolve(req.result ?? null);
                  req.onerror = () => reject(req.error);
                });
              } finally {
                db.close();
              }
            }""",
            key,
        )

    def _wait_for_snapshot_record(self, key, predicate=None, timeout_sec=5.0):
        import time
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            rec = self._read_raw_snapshot_record(key)
            if rec is not None and (predicate is None or predicate(rec)):
                return rec
            self.page.wait_for_timeout(50)
        return self._read_raw_snapshot_record(key)

    def test_deferred_json_snapshots_strip_paths_and_support_legacy_records(self):
        self.scaffold_handler = lambda route, payload: route.fulfill(json={
            "total_molecules": 2,
            "unique_scaffolds": 2,
            "max_cluster_count": 1,
            "max_cluster_pct": 50.0,
            "output_csv_name": "scaf_test.csv",
            "output_path": "/secret/local/scaf_test.csv",
            "path": "/secret/root/path",
            "nested": {"model_path": "/secret/model.joblib", "path": 42, "keep": "ok"},
            "top_scaffolds": [],
            "rows": [
                {"index": 0, "name": "MolA", "smiles": "CCO", "scaffold": "", "cluster_id": 0, "split": "train"},
                {"index": 1, "name": "MolB", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "cluster_id": 1, "split": "test"},
            ],
        })

        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("MolA,CCO\nMolB,c1ccccc1")
        with self.page.expect_response(lambda r: r.url.endswith("/api/scaffold")):
            self.page.locator("#btn-run-scaffold").click()
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        # Wait for the deferred idle write to commit and verify the flat JSON-string record shape
        raw = self._wait_for_snapshot_record("scaffoldResult", lambda rec: rec.get("encoding") == "json")
        self.assertIsNotNone(raw)
        self.assertEqual(raw["encoding"], "json")
        self.assertIsInstance(raw["json"], str)
        self.assertNotIn("data", raw)
        parsed = json.loads(raw["json"])
        self.assertNotIn("output_path", parsed)
        self.assertNotIn("path", parsed)
        self.assertNotIn("model_path", parsed["nested"])
        self.assertEqual(parsed["nested"]["path"], 42)
        self.assertEqual(parsed["nested"]["keep"], "ok")

        # Also seed a legacy { updatedAt, data } snapshot record and verify both formats hydrate on reload
        self.page.evaluate(
            """async () => {
              const db = await new Promise((res, rej) => {
                const r = indexedDB.open("zao-workbench-snapshots", 1);
                r.onsuccess = () => res(r.result);
                r.onerror = () => rej(r.error);
              });
              await new Promise((res, rej) => {
                const tx = db.transaction("snapshots", "readwrite");
                tx.objectStore("snapshots").put({
                  updatedAt: Date.now(),
                  data: {
                    total_molecules: 1,
                    unique_scaffolds: 1,
                    max_cluster_count: 1,
                    max_cluster_pct: 100.0,
                    output_csv_name: "legacy.csv",
                    top_scaffolds: [],
                    rows: [
                      { index: 0, name: "LegacyMol", smiles: "CCO", scaffold: "", cluster_id: 0, split: "train" },
                    ],
                  },
                }, "scaffoldResult");
                tx.oncomplete = () => res();
                tx.onerror = () => rej(tx.error);
              });
              db.close();
            }"""
        )
        self.page.reload()
        expect(self.page.locator("#scaffold-results")).to_be_visible()
        expect(self.page.locator("#scaf-stat-total")).to_have_text("1")

    def test_train_dataset_snapshot_deduplicates_unmodified_csv_and_preserves_cleaned_rows(self):
        self.parse_csv_handler = lambda route: route.fulfill(json={
            "columns": ["smiles", "solubility"],
            "smiles_col": "smiles",
            "target_candidates": ["solubility"],
            "row_count": 3,
            "rows": [
                {"smiles": "CCO", "solubility": "-0.5"},
                {"smiles": "c1ccccc1", "solubility": "-2.1"},
                {"smiles": "BAD_SMI", "solubility": "0.1"},
            ],
        })
        self.preflight_handler = lambda route, payload: route.fulfill(json={
            "total_rows": len(payload["smiles"]),
            "evaluated_rows": len(payload["smiles"]),
            "sampled": False,
            "valid_rdkit": 2,
            "eligible_count": 2,
            "pass_rate": 66.7,
            "failure_breakdown": {"invalid_smiles": 1},
            "unique_parents": 2,
            "salt_collision_groups": 0,
            "salt_collision_rows": 0,
            "salt_collision_examples": [],
            "target_conflicts": 0,
            "dedup_indices": [0, 1],
            "ineligible_indices": [2],
            "generic_scaffolds": 2,
            "murcko_scaffolds": 2,
            "max_scaffold_count": 1,
            "max_scaffold_pct": 50.0,
            "dominant_scaffold_warning": False,
            "recommended_cv": 2,
            "cv_feasible": True,
            "elapsed_ms": 1,
        })

        self.page.locator("#tab-btn-train").click()
        self.page.locator("#train-file-input").set_input_files(
            {"name": "train.csv", "mimeType": "text/csv", "buffer": b"smiles,solubility\nCCO,-0.5\nc1ccccc1,-2.1\nBAD_SMI,0.1\n"}
        )
        expect(self.page.locator("#train-dataset-status")).to_contain_text("3")

        # Wait for deferred snapshot commit and verify trainDataset is omitted for unmodified CSV
        raw_unmodified = self._wait_for_snapshot_record("trainDataset", lambda rec: rec.get("encoding") == "json")
        self.assertIsNotNone(raw_unmodified)
        parsed_unmodified = json.loads(raw_unmodified["json"])
        self.assertNotIn("trainDataset", parsed_unmodified)
        self.assertEqual(len(parsed_unmodified["trainCsvData"]["rows"]), 3)
        self.assertFalse(parsed_unmodified["trainDatasetCleaned"])

        # Reload and confirm the 3 rows reconstruct from trainCsvData without re-adding trainDataset
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#train-dataset-status")).to_contain_text("3")

        # Clean the dataset -> now trainDataset MUST be persisted directly
        expect(self.page.locator("#btn-clean-train-dataset")).to_be_visible()
        self.page.locator("#btn-clean-train-dataset").click()
        expect(self.page.locator("#clean-preview-confirm")).to_be_visible()
        self.page.locator("#clean-preview-confirm").click()
        expect(self.page.locator("#train-dataset-status")).to_contain_text("2")
        raw_cleaned = self._wait_for_snapshot_record(
            "trainDataset",
            lambda rec: rec.get("encoding") == "json"
            and json.loads(rec["json"]).get("trainDatasetCleaned") is True,
        )
        self.assertIsNotNone(raw_cleaned)
        parsed_cleaned = json.loads(raw_cleaned["json"])
        self.assertIn("trainDataset", parsed_cleaned)
        self.assertEqual(len(parsed_cleaned["trainDataset"]["smiles"]), 2)

        # Reload and verify the exact 2 cleaned rows persist
        self.page.reload()
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")
        expect(self.page.locator("#train-dataset-status")).to_contain_text("2")

    def test_sticky_table_scroll_padding_prevents_reverse_tab_obscuration(self):
        # Populate 30 rows with checkboxes inside #encode-results .table-wrap > .data-table
        setup = self.page.evaluate("""() => {
            const results = document.getElementById('encode-results');
            results.classList.remove('hidden');
            const wrap = results.querySelector('.table-wrap');
            const tbody = wrap.querySelector('.data-table tbody');
            tbody.innerHTML = Array.from({ length: 30 }, (_, i) => `
                <tr>
                    <td class="col-check"><input type="checkbox" id="chk-${i}" aria-label="Select row ${i}"></td>
                    <td>${i + 1}</td>
                    <td>Mol-${i}</td>
                    <td class="mono-cell">CCO${'C'.repeat(i % 6)}</td>
                    <td>2048</td>
                </tr>
            `).join('');

            // Ensure compare-drawer-body and clean-preview-scroll exist in DOM for computed style checks
            const compareBody = document.querySelector('.compare-drawer-body');
            let cleanScroll = document.querySelector('.clean-preview-scroll');
            let createdClean = false;
            if (!cleanScroll) {
                cleanScroll = document.createElement('div');
                cleanScroll.className = 'clean-preview-scroll';
                cleanScroll.innerHTML = '<table class="clean-preview-table"><thead><tr><th>Row</th><th>Name</th></tr></thead><tbody><tr><td>1</td><td>Mol</td></tr></tbody></table>';
                document.body.appendChild(cleanScroll);
                createdClean = true;
            }
            const th = wrap.querySelector('.data-table thead th');
            return {
                wrapScrollPaddingTop: parseFloat(getComputedStyle(wrap).scrollPaddingTop),
                thHeight: th.getBoundingClientRect().height,
                compareScrollPaddingTop: compareBody ? parseFloat(getComputedStyle(compareBody).scrollPaddingTop) : null,
                cleanScrollPaddingTop: parseFloat(getComputedStyle(cleanScroll).scrollPaddingTop),
                createdClean,
            };
        }""")
        self.assertGreaterEqual(setup["wrapScrollPaddingTop"], setup["thHeight"])
        self.assertGreaterEqual(setup["wrapScrollPaddingTop"], 44.0)
        self.assertEqual(setup["compareScrollPaddingTop"], setup["wrapScrollPaddingTop"])
        self.assertEqual(setup["cleanScrollPaddingTop"], setup["wrapScrollPaddingTop"])

        # Focus row 29 checkbox and Shift+Tab upward all the way to row 0
        self.page.locator("#chk-29").focus()
        obscured = []
        for expected_idx in range(29, -1, -1):
            metrics = self.page.evaluate("""() => {
                const active = document.activeElement;
                const wrap = document.querySelector('#encode-results .table-wrap');
                const th = wrap.querySelector('.data-table thead th');
                const aRect = active.getBoundingClientRect();
                const thRect = th.getBoundingClientRect();
                const wRect = wrap.getBoundingClientRect();
                return {
                    id: active.id,
                    top: aRect.top,
                    bottom: aRect.bottom,
                    thBottom: thRect.bottom,
                    wrapBottom: wRect.bottom,
                };
            }""")
            self.assertEqual(metrics["id"], f"chk-{expected_idx}")
            if metrics["top"] < metrics["thBottom"]:
                obscured.append(metrics)
            self.assertLessEqual(metrics["bottom"], metrics["wrapBottom"] + 1)
            if expected_idx > 0:
                self.page.keyboard.press("Shift+Tab")
        self.assertEqual(obscured, [], f"Checkboxes obscured behind sticky thead: {obscured}")

        # Verify opaque sticky header background and explicit z-index in both light and dark themes
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                header_styles = self.page.evaluate("""(theme) => {
                    if (theme === 'dark') {
                        document.documentElement.setAttribute('data-theme', 'dark');
                    } else {
                        document.documentElement.removeAttribute('data-theme');
                    }
                    const parseAlpha = (bg) => {
                        const m = bg.match(/rgba?\\([^,]+,[^,]+,[^,]+(?:,\\s*([\\d.]+))?\\)/);
                        if (!m) return 0;
                        return m[1] === undefined ? 1 : parseFloat(m[1]);
                    };
                    const dataTh = document.querySelector('#encode-results .data-table thead th');
                    const compareTh = document.querySelector('.compare-table thead th');
                    const cleanTh = document.querySelector('.clean-preview-table thead th');
                    const read = (el) => {
                        if (!el) return null;
                        const cs = getComputedStyle(el);
                        return {
                            bg: cs.backgroundColor,
                            alpha: parseAlpha(cs.backgroundColor),
                            zIndex: Number(cs.zIndex),
                        };
                    };
                    return {
                        dataTh: read(dataTh),
                        compareTh: read(compareTh),
                        cleanTh: read(cleanTh),
                    };
                }""", theme)
                for key in ("dataTh", "compareTh", "cleanTh"):
                    info = header_styles[key]
                    if info is not None:
                        self.assertEqual(info["alpha"], 1.0, f"{theme} {key} background not opaque: {info}")
                        self.assertGreaterEqual(info["zIndex"], 1, f"{theme} {key} missing z-index: {info}")

    def test_wavelens_sticky_table_scroll_padding_prevents_reverse_tab_obscuration(self):
        # Stub start.mjs so WaveLens loads its real HTML + theme.css + wavelens/workbench.css
        # without launching WebGL/3Dmol workers in the lightweight frontend test harness.
        self.page.route(
            "http://workbench.test/static/wavelens/start.mjs",
            lambda route: route.fulfill(body="export {};", content_type="text/javascript"),
        )
        self.page.goto("http://workbench.test/static/wavelens.html?lang=en&theme=light")
        expect(self.page.locator("#ledger")).to_be_attached()

        setup = self.page.evaluate("""() => {
            const ledger = document.getElementById('ledger');
            ledger.innerHTML = `
                <thead>
                    <tr><th>System</th><th>Method</th><th>Gap (eV)</th><th>Action</th></tr>
                </thead>
                <tbody>
                    ${Array.from({ length: 30 }, (_, i) => `
                        <tr>
                            <td>Mol-${i}</td>
                            <td>B3LYP/6-31G*</td>
                            <td>${(3.5 + i * 0.05).toFixed(2)}</td>
                            <td><button type="button" id="wl-ledger-btn-${i}">Inspect ${i}</button></td>
                        </tr>
                    `).join('')}
                </tbody>
            `;

            let batchStatus = document.getElementById('batch-status');
            if (!batchStatus) {
                batchStatus = document.createElement('section');
                batchStatus.id = 'batch-status';
                batchStatus.className = 'pane';
                document.querySelector('main').prepend(batchStatus);
            }
            batchStatus.hidden = false;
            batchStatus.innerHTML = `
                <div class="scroll" tabindex="0" role="region" aria-label="Batch status">
                    <table>
                        <thead>
                            <tr><th>#</th><th>Molecule</th><th>Status</th><th>Action</th></tr>
                        </thead>
                        <tbody>
                            ${Array.from({ length: 30 }, (_, i) => `
                                <tr>
                                    <td>${i + 1}</td>
                                    <td>BatchMol-${i}</td>
                                    <td>Done</td>
                                    <td><button type="button" id="wl-batch-btn-${i}">Open ${i}</button></td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
            `;

            const dialog = document.getElementById('dialog');
            const dialogBody = document.getElementById('dialog-body');
            dialogBody.innerHTML = `
                <div class="scroll" tabindex="0" role="region" aria-label="Preflight">
                    <table>
                        <thead>
                            <tr><th>Include</th><th>Molecule</th><th>Atoms</th></tr>
                        </thead>
                        <tbody>
                            ${Array.from({ length: 30 }, (_, i) => `
                                <tr>
                                    <td><input type="checkbox" class="pf-check" id="wl-pf-chk-${i}" aria-label="Include Mol ${i}" checked></td>
                                    <td>PreflightMol-${i}</td>
                                    <td>${12 + (i % 10)}</td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
                <div class="actions end"><button type="button" id="wl-pf-start">Start</button></div>
            `;

            const ledgerScroll = ledger.closest('.scroll');
            const batchScroll = batchStatus.querySelector('.scroll');
            const dialogScroll = dialogBody.querySelector('.scroll');
            const ledgerTh = ledger.querySelector('thead th');
            const batchTh = batchScroll.querySelector('thead th');
            dialog.showModal();
            const dialogMetrics = {
                scrollPaddingTop: parseFloat(getComputedStyle(dialogScroll).scrollPaddingTop),
                thHeight: dialogScroll.querySelector('thead th').getBoundingClientRect().height,
            };
            dialog.close();

            return {
                ledgerScrollPaddingTop: parseFloat(getComputedStyle(ledgerScroll).scrollPaddingTop),
                ledgerThHeight: ledgerTh.getBoundingClientRect().height,
                batchScrollPaddingTop: parseFloat(getComputedStyle(batchScroll).scrollPaddingTop),
                batchThHeight: batchTh.getBoundingClientRect().height,
                dialogScrollPaddingTop: dialogMetrics.scrollPaddingTop,
                dialogThHeight: dialogMetrics.thHeight,
            };
        }""")

        for prefix in ("ledger", "batch", "dialog"):
            self.assertGreaterEqual(setup[f"{prefix}ScrollPaddingTop"], 44.0)
            self.assertGreaterEqual(setup[f"{prefix}ScrollPaddingTop"], setup[f"{prefix}ThHeight"])

        def assert_reverse_tab_clear(scroll_selector: str, id_prefix: str) -> None:
            self.page.locator(f"#{id_prefix}-29").focus()
            obscured = []
            for expected_idx in range(29, -1, -1):
                metrics = self.page.evaluate(
                    """(scrollSel) => {
                        const active = document.activeElement;
                        const wrap = document.querySelector(scrollSel);
                        const th = wrap.querySelector('thead th');
                        const aRect = active.getBoundingClientRect();
                        const thRect = th.getBoundingClientRect();
                        const wRect = wrap.getBoundingClientRect();
                        return {
                            id: active.id,
                            top: aRect.top,
                            bottom: aRect.bottom,
                            thBottom: thRect.bottom,
                            wrapBottom: wRect.bottom,
                        };
                    }""",
                    scroll_selector,
                )
                self.assertEqual(metrics["id"], f"{id_prefix}-{expected_idx}")
                if metrics["top"] < metrics["thBottom"]:
                    obscured.append(metrics)
                self.assertLessEqual(metrics["bottom"], metrics["wrapBottom"] + 1)
                if expected_idx > 0:
                    self.page.keyboard.press("Shift+Tab")
            self.assertEqual(obscured, [], f"Controls obscured behind sticky thead in {scroll_selector}: {obscured}")

        assert_reverse_tab_clear(".ledger .scroll", "wl-ledger-btn")
        assert_reverse_tab_clear("#batch-status .scroll", "wl-batch-btn")

        self.page.evaluate("() => document.getElementById('dialog').showModal()")
        try:
            assert_reverse_tab_clear("#dialog-body .scroll", "wl-pf-chk")
        finally:
            self.page.evaluate("() => document.getElementById('dialog').close()")

        # Verify opaque sticky header background and explicit z-index in both light and dark themes
        for theme in ("light", "dark"):
            with self.subTest(theme=theme):
                header_styles = self.page.evaluate("""(theme) => {
                    if (theme === 'dark') {
                        document.documentElement.setAttribute('data-theme', 'dark');
                    } else {
                        document.documentElement.removeAttribute('data-theme');
                    }
                    const parseAlpha = (bg) => {
                        const m = bg.match(/rgba?\\([^,]+,[^,]+,[^,]+(?:,\\s*([\\d.]+))?\\)/);
                        if (!m) return 0;
                        return m[1] === undefined ? 1 : parseFloat(m[1]);
                    };
                    const dialog = document.getElementById('dialog');
                    dialog.showModal();
                    const read = (sel) => {
                        const el = document.querySelector(sel);
                        if (!el) return null;
                        const cs = getComputedStyle(el);
                        return {
                            bg: cs.backgroundColor,
                            alpha: parseAlpha(cs.backgroundColor),
                            zIndex: Number(cs.zIndex),
                        };
                    };
                    const result = {
                        ledgerTh: read('#ledger thead th'),
                        batchTh: read('#batch-status .scroll thead th'),
                        dialogTh: read('#dialog-body .scroll thead th'),
                    };
                    dialog.close();
                    return result;
                }""", theme)
                for key in ("ledgerTh", "batchTh", "dialogTh"):
                    info = header_styles[key]
                    self.assertIsNotNone(info, f"{theme} {key} missing")
                    self.assertEqual(info["alpha"], 1.0, f"{theme} {key} background not opaque: {info}")
                    self.assertGreaterEqual(info["zIndex"], 1, f"{theme} {key} missing z-index: {info}")

    def test_pagination_focus_boundaries_and_background_refresh_guard(self):
        p = self.page
        # 1. System outputs pagination (#sys-outputs-next -> #sys-outputs-prev) + background refresh guard.
        outputs_page_calls = []

        def handle_outputs(route):
            url = urlsplit(route.request.url)
            offset = int(parse_qs(url.query).get("offset", ["0"])[0])
            limit = int(parse_qs(url.query).get("limit", ["20"])[0])
            outputs_page_calls.append(offset)
            total = limit + 2
            if offset == 0:
                files = [{"name": f"out_{i}.csv", "size_kb": 1, "mtime": "2026-01-01"} for i in range(limit)]
                return route.fulfill(json={"files": files, "total": total, "offset": 0, "has_more": True})
            files = [{"name": f"out_{i}.csv", "size_kb": 1, "mtime": "2026-01-01"} for i in range(limit, total)]
            return route.fulfill(json={"files": files, "total": total, "offset": offset, "has_more": False})

        p.route("**/api/outputs*", handle_outputs)
        p.route("**/api/models", lambda route: route.fulfill(json={"models": [], "orphaned_files": []}))
        p.locator("#tab-btn-system").click()
        expect(p.locator("#sys-outputs-pager")).to_be_visible()
        expect(p.locator("#sys-outputs-next")).to_be_enabled()
        expect(p.locator("#sys-outputs-prev")).to_be_disabled()

        p.locator("#sys-outputs-next").focus()
        expect(p.locator("#sys-outputs-next")).to_be_focused()
        p.keyboard.press("Enter")
        expect(p.locator("#sys-outputs-next")).to_be_disabled()
        expect(p.locator("#sys-outputs-prev")).to_be_enabled()
        expect(p.locator("#sys-outputs-prev")).to_be_focused()

        # Going back to page 1 disables #sys-outputs-prev and moves focus back to #sys-outputs-next.
        p.keyboard.press("Enter")
        expect(p.locator("#sys-outputs-prev")).to_be_disabled()
        expect(p.locator("#sys-outputs-next")).to_be_enabled()
        expect(p.locator("#sys-outputs-next")).to_be_focused()

        # Background refresh while focused elsewhere must NOT steal focus.
        p.locator("#sys-outputs-search").focus()
        expect(p.locator("#sys-outputs-search")).to_be_focused()
        p.evaluate(
            """() => window.ZaoFocus.syncPaginationControls({
                bar: document.getElementById('sys-outputs-pager'),
                hidden: true,
                prevBtn: document.getElementById('sys-outputs-prev'),
                nextBtn: document.getElementById('sys-outputs-next'),
                prevDisabled: true,
                nextDisabled: true,
                fallbacks: [document.getElementById('btn-open-outputs-dir')],
            })"""
        )
        expect(p.locator("#sys-outputs-search")).to_be_focused()

        # 2. History pagination (#btn-history-next -> #btn-history-prev).
        def handle_history(route):
            url = urlsplit(route.request.url)
            offset = int(parse_qs(url.query).get("offset", ["0"])[0])
            limit = int(parse_qs(url.query).get("limit", ["20"])[0])
            total = limit + 2
            count = limit if offset == 0 else 2
            recs = [
                {
                    "job_id": f"job_{offset + i}",
                    "kind": "encode",
                    "status": "done",
                    "created_at": "2026-01-01T00:00:00Z",
                    "runtime_sec": 1.0,
                    "summary": f"Job {offset + i}",
                }
                for i in range(count)
            ]
            stats = {"total": total, "by_status": {"done": total}, "by_kind": {"encode": total}, "total_runtime_sec": total}
            return route.fulfill(json={"stats": stats, "records": recs, "total": total, "offset": offset, "limit": limit})

        p.route("**/api/history*", handle_history)
        p.locator("#tab-btn-history").click()
        expect(p.locator("#history-pagination")).to_be_visible()
        expect(p.locator("#btn-history-next")).to_be_enabled()
        p.locator("#btn-history-next").focus()
        expect(p.locator("#btn-history-next")).to_be_focused()
        p.keyboard.press("Enter")
        expect(p.locator("#btn-history-next")).to_be_disabled()
        expect(p.locator("#btn-history-prev")).to_be_enabled()
        expect(p.locator("#btn-history-prev")).to_be_focused()

        # 3. Molecule pager (#search-mol-next -> sibling or container fallback, never BODY).
        p.locator("#tab-btn-search").click()
        expect(p.locator("#search-mol-next")).to_be_enabled()
        p.locator("#search-mol-next").focus()
        expect(p.locator("#search-mol-next")).to_be_focused()
        p.keyboard.press("Enter")
        expect(p.locator("#search-query-index")).to_have_value("200")
        active_tag = p.evaluate("document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 4. Search results pagination (#btn-search-page-next -> #btn-search-page-prev)
        #    and createPaginationController (#btn-encode-next -> #btn-encode-prev).
        search_result = {
            "library": "first",
            "batch": False,
            "query_name": "Q1",
            "query_smiles": "CCO",
            "top_k": 25,
            "hits": [
                {"rank": i + 1, "name": f"Mol {i + 1}", "smiles": "CCO", "score": 0.99 - i * 0.01, "ok": True}
                for i in range(25)
            ],
        }
        encode_result = {
            "count": 105,
            "n_total": 105,
            "valid_count": 105,
            "nan_count": 0,
            "dim": 2,
            "elapsed_sec": 0.4,
            "peak_vram_mib": 128,
            "engine": "local",
            "conformer_backend": "rdkit",
            "output_npy_name": "enc_test.npy",
            "output_csv_name": "enc_test.csv",
            "rows": [
                {"index": i, "name": f"Row {i + 1}", "smiles": "CCO", "ok": True, "norm": 1.0, "preview": [0.1, 0.2, 0.3, 0.4]}
                for i in range(105)
            ],
        }
        p.evaluate(
            """([searchRes, encodeRes]) => new Promise((resolve, reject) => {
                const req = indexedDB.open('zao-workbench-snapshots', 1);
                req.onupgradeneeded = () => {
                    if (!req.result.objectStoreNames.contains('snapshots')) {
                        req.result.createObjectStore('snapshots');
                    }
                };
                req.onsuccess = () => {
                    const db = req.result;
                    const tx = db.transaction('snapshots', 'readwrite');
                    tx.objectStore('snapshots').put({ updatedAt: Date.now(), data: searchRes }, 'searchResult');
                    tx.objectStore('snapshots').put({ updatedAt: Date.now(), data: encodeRes }, 'encodeResult');
                    tx.oncomplete = () => { db.close(); resolve(); };
                    tx.onerror = () => reject(tx.error);
                };
                req.onerror = () => reject(req.error);
            })""",
            [search_result, encode_result],
        )
        p.reload()
        expect(p.locator("#zao-version-pill")).to_have_text("v0.6.0")

        # Encode pagination (createPaginationController): 105 rows with TABLE_PAGE_SIZE 100 -> 2 pages.
        p.locator("#tab-btn-encode").click()
        expect(p.locator("#encode-pagination")).to_be_visible()
        expect(p.locator("#btn-encode-next")).to_be_enabled()
        p.locator("#btn-encode-next").focus()
        p.keyboard.press("Enter")
        expect(p.locator("#btn-encode-next")).to_be_disabled()
        expect(p.locator("#btn-encode-prev")).to_be_enabled()
        expect(p.locator("#btn-encode-prev")).to_be_focused()

        # Search results pagination: 25 hits with SEARCH_DEFAULT_PAGE_SIZE 24 -> 2 pages; advance to last page.
        p.locator("#tab-btn-search").click()
        expect(p.locator("#search-pagination")).to_be_visible()
        expect(p.locator("#btn-search-page-next")).to_be_enabled()
        p.locator("#btn-search-page-next").focus()
        p.keyboard.press("Enter")
        expect(p.locator("#btn-search-page-next")).to_be_disabled()
        expect(p.locator("#btn-search-page-prev")).to_be_enabled()
        expect(p.locator("#btn-search-page-prev")).to_be_focused()

    def test_dynamic_list_and_banner_focus_preservation(self):
        p = self.page
        # 1. Orphan models cleanup: focus moves to next orphan chip, then to #panel-system fallback when banner hides.
        orphans = [
            {"stem": "orphan_a", "name": "orphan_a.joblib"},
            {"stem": "orphan_b", "name": "orphan_b.joblib"},
        ]

        def handle_models(route):
            if route.request.method == "DELETE":
                stem = route.request.url.rstrip("/").split("/")[-1]
                orphans[:] = [o for o in orphans if o["stem"] != stem]
                return route.fulfill(json={"removed": True})
            return route.fulfill(json={"models": [], "orphaned_files": list(orphans)})

        p.route(re.compile(r".*/api/models(/.*)?$"), handle_models)
        p.route("**/api/outputs*", lambda route: route.fulfill(json={"files": [], "total": 0, "offset": 0, "has_more": False}))
        p.locator("#tab-btn-system").click()
        expect(p.locator("#sys-models-orphans")).to_be_visible()
        first_clean = p.locator('#sys-models-orphans button[data-clean-orphan="orphan_a"]')
        expect(first_clean).to_be_visible()
        first_clean.focus()
        expect(first_clean).to_be_focused()
        p.keyboard.press("Enter")

        second_clean = p.locator('#sys-models-orphans button[data-clean-orphan="orphan_b"]')
        expect(second_clean).to_be_visible()
        expect(second_clean).to_be_focused()

        # Cleaning the last orphan hides #sys-models-orphans and moves focus to a visible fallback in #panel-system.
        p.keyboard.press("Enter")
        expect(p.locator("#sys-models-orphans")).to_be_hidden()
        active_info = p.evaluate(
            """() => ({
                id: document.activeElement?.id || '',
                tag: document.activeElement?.tagName || '',
                inSystem: Boolean(document.getElementById('panel-system')?.contains(document.activeElement)),
            })"""
        )
        self.assertNotEqual(active_info["tag"], "BODY")
        self.assertTrue(active_info["inSystem"], f"expected focus inside #panel-system, got {active_info}")

        # 2. Batch search query group toggle keeps focus on the same button[data-query-toggle].
        batch_search_result = {
            "library": "first",
            "batch": True,
            "top_k": 2,
            "queries": [
                {
                    "query_index": 0,
                    "query_name": "Query A",
                    "query_smiles": "CCO",
                    "ok": True,
                    "top_score": 0.95,
                    "hits": [{"rank": 1, "name": "Hit A1", "smiles": "CCO", "score": 0.95, "ok": True}],
                },
                {
                    "query_index": 1,
                    "query_name": "Query B",
                    "query_smiles": "CCC",
                    "ok": True,
                    "top_score": 0.88,
                    "hits": [{"rank": 1, "name": "Hit B1", "smiles": "CCC", "score": 0.88, "ok": True}],
                },
            ],
        }
        p.evaluate(
            """(res) => new Promise((resolve, reject) => {
                const req = indexedDB.open('zao-workbench-snapshots', 1);
                req.onupgradeneeded = () => {
                    if (!req.result.objectStoreNames.contains('snapshots')) {
                        req.result.createObjectStore('snapshots');
                    }
                };
                req.onsuccess = () => {
                    const db = req.result;
                    const tx = db.transaction('snapshots', 'readwrite');
                    tx.objectStore('snapshots').put({ updatedAt: Date.now(), data: res }, 'searchResult');
                    tx.oncomplete = () => { db.close(); resolve(); };
                    tx.onerror = () => reject(tx.error);
                };
                req.onerror = () => reject(req.error);
            })""",
            batch_search_result,
        )
        p.reload()
        expect(p.locator("#zao-version-pill")).to_have_text("v0.6.0")
        p.locator("#tab-btn-search").click()
        toggle_q1 = p.locator('#search-hit-grid button[data-query-toggle="1"]')
        expect(toggle_q1).to_be_visible()
        expect(toggle_q1).to_have_attribute("aria-expanded", "true")
        toggle_q1.focus()
        expect(toggle_q1).to_be_focused()
        p.keyboard.press("Enter")
        expect(toggle_q1).to_have_attribute("aria-expanded", "false")
        expect(toggle_q1).to_be_focused()

        # 3. Workflow chain completion while #chain-pause-toggle has focus moves focus to visible chain button.
        running_chain = {
            "chainId": "chain_complete_focus",
            "steps": [{"target": "cluster", "payload": {"library": "first", "validCount": 4}}],
            "currentIndex": 0,
            "waitingForSlot": None,
            "activeJobId": "job_chain_done",
            "pendingSubmission": False,
            "status": "running",
            "pauseBetweenSteps": False,
            "stepResults": [],
        }
        job_status = {"done": False}

        def handle_chain_job(route):
            if not job_status["done"]:
                return route.fulfill(json={"job_id": "job_chain_done", "kind": "cluster", "status": "running", "progress": 0.5, "logs": []})
            return route.fulfill(
                json={
                    "job_id": "job_chain_done",
                    "kind": "cluster",
                    "status": "done",
                    "progress": 1.0,
                    "logs": [],
                    "result": {"n_clusters": 1, "clusters": [], "points": []},
                }
            )

        p.route("**/api/jobs/job_chain_done", handle_chain_job)
        p.evaluate(
            """(snap) => new Promise((resolve, reject) => {
                const req = indexedDB.open('zao-workbench-snapshots', 1);
                req.onupgradeneeded = () => {
                    if (!req.result.objectStoreNames.contains('snapshots')) {
                        req.result.createObjectStore('snapshots');
                    }
                };
                req.onsuccess = () => {
                    const db = req.result;
                    const tx = db.transaction('snapshots', 'readwrite');
                    tx.objectStore('snapshots').put({ updatedAt: Date.now(), data: snap }, 'workflowChain');
                    tx.oncomplete = () => { db.close(); resolve(); };
                    tx.onerror = () => reject(tx.error);
                };
                req.onerror = () => reject(req.error);
            })""",
            running_chain,
        )
        p.reload()
        expect(p.locator("#workflow-chain-banner")).to_be_visible()
        expect(p.locator("#chain-pause-toggle-wrap")).to_be_visible()
        p.locator("#chain-pause-toggle").focus()
        expect(p.locator("#chain-pause-toggle")).to_be_focused()

        job_status["done"] = True
        expect(p.locator("#chain-pause-toggle-wrap")).to_be_hidden()
        expect(p.locator("#btn-dismiss-chain")).to_be_visible()
        expect(p.locator("#btn-dismiss-chain")).to_be_focused()


if __name__ == "__main__":
    unittest.main()
