"""Exercise the real Studio iframe, Rust WebAssembly and panel handoffs offline."""

import csv
import os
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
DRAFT = "Seed,CCO\nRepeat,OCC\nNear,CCN\nRing,c1ccccc1\nBroken,BAD"


def analysis_fixture(request):
    # Synthetic fingerprints make MaxMin deterministic. Ring has no bits in
    # common with Seed, while Near shares two and Repeat is a canonical duplicate.
    bits = {"CCO": [0, 63, 2047], "CCN": [0, 64, 2047], "c1ccccc1": [12, 21]}
    rows = []
    first = {}
    for i, item in enumerate(request["molecules"]):
        row = {**item, "index": i, "valid": False}
        rows.append(row)
        canonical = "CCO" if item["smiles"] == "OCC" else item["smiles"]
        if canonical == "BAD":
            row["error"] = "Invalid structure."
            continue
        row.update(
            valid=True, canonical=canonical, formula="Test", inchi="", inchikey="", charge=0,
            mw=46 + i, exact_mass=46 + i, logp=i / 2, tpsa=20, hbd=1, hba=1, rotors=0, fsp3=1,
            heavy_atoms=3, scaffold="", unspecified_stereo=0, alerts=[], lipinski_violations=0,
            qed=0.5, similarity=None, bits=bits.get(canonical, [32]), duplicate_of=first.get(canonical),
            match="N" in canonical if request.get("smarts") else None, matched_atoms=[2] if request.get("smarts") and "N" in canonical else [],
            svg="" if request.get("draw") is False else '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
        )
        first.setdefault(canonical, i)
    return {"rows": rows}


def draw_fixture(request):
    smiles = request["smiles"]
    smarts = request.get("smarts")
    matched = ("N" in smiles) if smarts else None
    atoms = [2] if matched else []
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="190" '
        f'data-smiles="{smiles}" data-smarts="{smarts or ""}"/>'
    )
    return {"svg": svg, "match": matched, "matched_atoms": atoms}


def match_fixture(request):
    rows = []
    for i, item in enumerate(request["molecules"]):
        canonical = "CCO" if item["smiles"] == "OCC" else item["smiles"]
        if canonical == "BAD":
            rows.append({"index": i, "match": None, "matched_atoms": []})
        else:
            matched = "N" in canonical
            rows.append({"index": i, "match": matched, "matched_atoms": [2] if matched else []})
    return {"rows": rows}


def largest_fragment_fixture(request):
    rows = []
    for i, item in enumerate(request["molecules"]):
        smiles = item["smiles"]
        if smiles == "BAD":
            rows.append({"index": i, "name": item.get("name", ""), "smiles": smiles, "valid": False, "changed": False, "error": "Invalid structure."})
            continue
        parts = [p for p in smiles.split(".") if p]
        largest = max(parts, key=len) if len(parts) > 1 else smiles
        rows.append({
            "index": i,
            "name": item.get("name", ""),
            "smiles": largest,
            "canonical": largest,
            "valid": True,
            "changed": largest != smiles,
        })
    return {"rows": rows}


def standardize_fixture(request):
    strip_salts = request.get("strip_salts", True)
    neutralize = request.get("neutralize", True)
    neutral_map = {
        "CC(=O)[O-]": ("CC(=O)O", -1, 0),
        "CC[NH3+]": ("CCN", 1, 0),
        "[NH4+]": ("N", 1, 0),
    }
    rows = []
    for i, item in enumerate(request["molecules"]):
        smiles = item["smiles"]
        if smiles == "BAD":
            rows.append({
                "index": i, "name": item.get("name", ""), "smiles": smiles, "valid": False,
                "changed": False, "charge_before": None, "charge_after": None,
                "neutralized": False, "permanently_charged": False, "error": "Invalid structure.",
            })
            continue
        mol = smiles
        if strip_salts and "." in mol:
            parts = [p for p in mol.split(".") if p]
            mol = max(parts, key=len)
        frag_charge = -1 if "[O-]" in mol else (1 if "[N+]" in mol or "[NH3+]" in mol or "[NH4+]" in mol else 0)
        charge_before = 0 if "." in smiles else frag_charge
        charge_after = frag_charge
        if neutralize and mol in neutral_map:
            mol, _, charge_after = neutral_map[mol]
        rows.append({
            "index": i,
            "name": item.get("name", ""),
            "smiles": mol,
            "canonical": mol,
            "valid": True,
            "changed": mol != smiles,
            "charge_before": charge_before,
            "charge_after": charge_after,
            "neutralized": bool(neutralize and frag_charge != 0 and charge_after == 0),
            "permanently_charged": bool(neutralize and charge_after != 0),
        })
    return {"rows": rows}


@unittest.skipUnless(sync_playwright, "install Playwright to run Studio interactions")
class StudioBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        executable = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = pw.chromium.launch(executable_path=executable, headless=True)
        except Error as exc:
            raise unittest.SkipTest(f"Playwright Chromium unavailable: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.errors = []
        self.batches = []
        self.draws = []
        self.matches = []
        self.largest_fragments = []
        self.standardizations = []
        self.lookups = []
        self.import_calls = []
        self.parse_csv_calls = []
        self.neighbors_calls = []
        self.library_mol_calls = []
        self.lookup_hits = [{
            "source": "chembl", "id": "CHEMBL25", "name": "Aspirin", "inchikey": "",
            "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL25",
        }]
        self.wasm_requests = 0
        self.ocl_requests = 0
        self.analyze_hook = None
        self.analyze_route_hook = None
        self.draw_hook = None
        self.match_hook = None
        self.largest_fragment_hook = None
        self.standardize_hook = None
        self.lookup_hook = None
        self.import_hook = None
        self.parse_csv_hook = None
        self.presets_hook = None
        self.neighbors_override = None
        self.libraries_override = None
        self.library_mol_hook = None
        self.page = self.browser.new_page(viewport={"width": 1400, "height": 1000})
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(6000)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.route("**/*", self.serve)
        self.page.goto("http://workbench.test/?lang=en")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
        self.draft = self.page.locator("#encode-smiles-input")
        self.draft.fill(DRAFT)
        self.page.locator("#btn-studio-encode").click()
        self.studio = self.page.frame_locator("#studio-frame")
        self.rows = self.studio.locator("#rows tr")
        expect(self.rows).to_have_count(5)
        expect(self.studio.locator("#picture img")).to_have_count(1)
        self.assertTrue(self.batches[0]["fingerprints"])
        self.assertIs(self.batches[0].get("draw"), False)
        self.assertEqual(self.draws, [{"smiles": "CCO", "smarts": None}])
        self.assertEqual(self.ocl_requests, 0)
        self.assertNotIn("Seed", self.page.locator("#studio-frame").get_attribute("src"))
        self.assertEqual(self.batches[0]["molecules"], [
            dict(zip(("name", "smiles"), line.split(","))) for line in DRAFT.splitlines()
        ])

    def test_inspector_recalculates_exports_and_preserves_the_current_structure(self):
        import json

        calls = []

        def inspect(route):
            data = route.request.post_data_json
            calls.append(data)
            route.fulfill(json={
                "formula": "C2H6O", "ph_min": data["ph_min"], "ph_max": data["ph_max"],
                "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
                "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
            })

        self.page.route("**/api/studio/inspect", inspect)
        st = self.studio
        st.locator("#inspect").click()
        expect(st.locator("#inspect-peaks")).to_contain_text("46.041865")
        self.assertEqual(calls, [{"smiles": "CCO", "ph_min": 6.4, "ph_max": 8.4}])
        st.locator("#ph-min").fill("10")
        st.locator("#inspect-run").click()
        expect(st.locator("#inspect-results")).to_be_hidden()
        expect(st.locator("#inspect-status")).to_contain_text("must not exceed")
        st.locator("#ph-max").fill("11")
        st.locator("#inspect-run").click()
        expect(st.locator("#inspect-variants code")).to_have_text("CCO")
        with self.page.expect_download() as download:
            st.locator("#inspect-export").click()
        result = json.loads(download.value.path().read_text(encoding="utf-8"))
        self.assertEqual((result["smiles"], result["ph_min"], result["ph_max"]), ("CCO", 10, 11))
        self.assertEqual(len(calls), 2)
        self.page.keyboard.press("Escape")
        expect(st.locator("#inspect")).to_be_focused()
        expect(self.rows).to_have_count(5)
        expect(self.draft).to_have_value(DRAFT)

    def test_inspector_variant_copy_preserves_label_in_name_and_updates_status(self):
        def inspect(route):
            data = route.request.post_data_json
            route.fulfill(json={
                "formula": "C2H4O2", "ph_min": data["ph_min"], "ph_max": data["ph_max"],
                "peaks": [{"nominal": 60, "mass": 60.021129, "intensity": 100}],
                "variants": [
                    {"smiles": "CC(=O)O", "formula": "C2H4O2", "charge": 0},
                    {"smiles": "CC(=O)[O-]", "formula": "C2H3O2-", "charge": -1},
                ],
            })

        self.page.route("**/api/studio/inspect", inspect)

        cases = [
            ("en", "Copy", "Copy candidate ", "Copied candidate ", "Select and copy the SMILES manually."),
            ("zh", "复制", "复制候选结构 ", "已复制候选结构 ", "请手动选择并复制 SMILES。"),
        ]
        for lang, btn_text, aria_prefix, status_prefix, error_text in cases:
            with self.subTest(lang=lang):
                if lang == "zh":
                    self.page.goto("http://workbench.test/?lang=zh")
                    expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
                    self.page.locator("#encode-smiles-input").fill(DRAFT)
                    self.page.locator("#btn-studio-encode").click()
                    expect(self.studio.locator("#rows tr")).to_have_count(5)

                st = self.studio
                st.locator("#inspect").click()
                buttons = st.locator('#inspect-variants button[data-inspect-action="copy"]')
                expect(buttons).to_have_count(2)

                # Install clipboard spy inside the Studio iframe.
                st.locator("body").evaluate(
                    """() => {
                      window.__copied = [];
                      window.__failClipboard = false;
                      Object.defineProperty(navigator, 'clipboard', {
                        configurable: true,
                        value: {
                          writeText: async (text) => {
                            if (window.__failClipboard) throw new Error('blocked');
                            window.__copied.push(text);
                          },
                        },
                      });
                    }"""
                )

                first = buttons.nth(0)
                second = buttons.nth(1)
                expect(first).to_have_text(btn_text)
                expect(first).to_have_attribute("aria-label", f"{aria_prefix}1")
                expect(second).to_have_text(btn_text)
                expect(second).to_have_attribute("aria-label", f"{aria_prefix}2")

                # Click first candidate: visible text stays contained in aria-label and status updates.
                first.click()
                expect(first).to_have_text(btn_text)
                expect(first).to_have_attribute("aria-label", f"{aria_prefix}1")
                self.assertIn(first.inner_text().strip().lower(), first.get_attribute("aria-label").lower())
                status_el = st.locator("#inspect-status")
                expect(status_el).to_have_attribute("role", "status")
                expect(status_el).to_have_text(f"{status_prefix}1")
                raw_first = status_el.evaluate("el => el.textContent")

                # Repeated click on same candidate mutates status text so live regions re-announce.
                first.click()
                expect(status_el).to_have_text(f"{status_prefix}1")
                raw_repeat = status_el.evaluate("el => el.textContent")
                self.assertNotEqual(raw_first, raw_repeat)

                # Click second candidate.
                second.click()
                expect(second).to_have_text(btn_text)
                expect(second).to_have_attribute("aria-label", f"{aria_prefix}2")
                self.assertIn(second.inner_text().strip().lower(), second.get_attribute("aria-label").lower())
                expect(status_el).to_have_text(f"{status_prefix}2")
                self.assertEqual(
                    st.locator("body").evaluate("() => window.__copied"),
                    ["CC(=O)O", "CC(=O)O", "CC(=O)[O-]"],
                )

                # Clipboard failure still announces manual fallback.
                st.locator("body").evaluate("() => { window.__failClipboard = true; }")
                first.click()
                expect(status_el).to_have_text(error_text)

                self.page.keyboard.press("Escape")

    def test_inspector_candidate_actions_preserve_label_in_name_across_locales(self):
        def inspect(route):
            data = route.request.post_data_json
            route.fulfill(json={
                "formula": "C2H4O2", "ph_min": data["ph_min"], "ph_max": data["ph_max"],
                "peaks": [{"nominal": 60, "mass": 60.021129, "intensity": 100}],
                "variants": [
                    {"smiles": "CC(=O)O", "formula": "C2H4O2", "charge": 0},
                    {"smiles": "CC(=O)[O-]", "formula": "C2H3O2-", "charge": -1},
                ],
            })

        self.page.route("**/api/studio/inspect", inspect)

        cases = [
            ("en", "3D conformers · candidate "),
            ("zh", "3D 构象 · 候选 "),
        ]
        for lang, expected_3d_prefix in cases:
            with self.subTest(lang=lang):
                if lang == "zh":
                    self.page.goto("http://workbench.test/?lang=zh")
                    expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
                    self.page.locator("#encode-smiles-input").fill(DRAFT)
                    self.page.locator("#btn-studio-encode").click()
                    expect(self.studio.locator("#rows tr")).to_have_count(5)

                st = self.studio
                st.locator("#inspect").click()

                buttons_3d = st.locator('#inspect-variants button[data-inspect-action="3d"]')
                expect(buttons_3d).to_have_count(2)
                for idx in range(2):
                    btn = buttons_3d.nth(idx)
                    expect(btn).to_have_text("3D")
                    expected_label = f"{expected_3d_prefix}{idx + 1}"
                    expect(btn).to_have_attribute("aria-label", expected_label)
                    aria_label = btn.get_attribute("aria-label") or ""
                    self.assertTrue(
                        aria_label.startswith("3D"),
                        f"3D button aria-label in {lang} should start with '3D': {aria_label!r}",
                    )

                all_buttons = st.locator("#inspect-variants button[data-inspect-action]")
                expect(all_buttons).to_have_count(10)
                for i in range(all_buttons.count()):
                    btn = all_buttons.nth(i)
                    visible = btn.inner_text().strip()
                    aria_label = btn.get_attribute("aria-label") or ""
                    self.assertTrue(visible, f"Candidate button {i} in {lang} has empty visible text")
                    self.assertIn(
                        visible.lower(),
                        aria_label.lower(),
                        f"Candidate button {i} in {lang} violated Label in Name: "
                        f"visible={visible!r}, aria-label={aria_label!r}",
                    )

                self.page.keyboard.press("Escape")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def serve(self, route):
        req = route.request
        url = urlsplit(req.url)
        if url.netloc != "workbench.test":
            self.errors.append(req.url)
            return route.abort()
        path = url.path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path == "/static/space.wasm":
            self.wasm_requests += 1
            return route.fulfill(path=STATIC / "space.wasm", content_type="application/wasm")
        if path.startswith("/static/"):
            if "openchemlib" in path:
                self.ocl_requests += 1
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path in ("/api/system", "/api/system/telemetry"):
            return route.fulfill(json={"workbench_version": "0.8.0", "windows": {"zao": "0.1.0"},
                                       "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/queue":
            return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
        if path == "/api/inspect":
            return route.fulfill(json={"items": [], "inspected": 0, "total_received": 0})
        if path == "/api/studio/analyze":
            payload = req.post_data_json
            self.batches.append(payload)
            if self.analyze_route_hook is not None:
                return self.analyze_route_hook(route, payload)
            if self.analyze_hook is not None:
                return route.fulfill(json=self.analyze_hook(self.batches[-1]))
            return route.fulfill(json=analysis_fixture(self.batches[-1]))
        if path == "/api/studio/draw":
            payload = req.post_data_json
            self.draws.append(payload)
            if self.draw_hook is not None:
                return self.draw_hook(route, payload)
            return route.fulfill(json=draw_fixture(payload))
        if path == "/api/studio/match":
            payload = req.post_data_json
            self.matches.append(payload)
            if self.match_hook is not None:
                return self.match_hook(route, payload)
            return route.fulfill(json=match_fixture(payload))
        if path == "/api/studio/largest-fragment":
            payload = req.post_data_json
            self.largest_fragments.append(payload)
            if self.largest_fragment_hook is not None:
                return self.largest_fragment_hook(route, payload)
            return route.fulfill(json=largest_fragment_fixture(payload))
        if path == "/api/studio/standardize":
            payload = req.post_data_json
            self.standardizations.append(payload)
            if self.standardize_hook is not None:
                return self.standardize_hook(route, payload)
            return route.fulfill(json=standardize_fixture(payload))
        if path == "/api/studio/lookup":
            payload = req.post_data_json
            self.lookups.append((req.method, req.headers.get("x-zao-lookup"), payload))
            if self.lookup_hook is not None:
                return self.lookup_hook(route, payload)
            return route.fulfill(json={"molecules": self.lookup_hits})
        if path == "/api/libraries":
            if self.libraries_override is not None:
                return route.fulfill(json={"libraries": self.libraries_override})
            return route.fulfill(json={"libraries": [
                {"stem": "demo_lib", "n_molecules": 60, "usable": True},
                {"stem": "bad_lib", "n_molecules": 5, "usable": False},
            ]})
        if path.startswith("/api/libraries/") and path.endswith("/molecules"):
            stem = path.removeprefix("/api/libraries/").removesuffix("/molecules")
            qs = parse_qs(url.query)
            q = qs.get("q", [""])[0].strip().lower()
            offset = int(qs.get("offset", ["0"])[0])
            limit = int(qs.get("limit", ["50"])[0])
            self.library_mol_calls.append({"stem": stem, "q": q, "offset": offset, "limit": limit})
            if self.library_mol_hook is not None:
                return self.library_mol_hook(route, stem, q, offset, limit)
            all_rows = []
            for i in range(60):
                name = {1: "BrokenMol", 2: "Aspirin", 54: "Caffeine"}.get(i, f"LibMol_{i + 1}")
                all_rows.append({"index": i, "name": name, "ok": i != 1})
            filtered = [r for r in all_rows if not q or q in r["name"].lower() or q in f"#{r['index'] + 1}"]
            page_rows = filtered[offset:offset + limit]
            return route.fulfill(json={
                "library": stem,
                "molecules": page_rows,
                "total": len(all_rows),
                "filtered_total": len(filtered),
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(page_rows) < len(filtered),
            })
        if path == "/api/studio/neighbors":
            qs = parse_qs(url.query)
            lib = qs.get("library", [""])[0]
            idx = int(qs.get("index", ["0"])[0])
            limit = int(qs.get("limit", ["30"])[0])
            self.neighbors_calls.append({"library": lib, "index": idx, "limit": limit})
            if self.neighbors_override is not None:
                return route.fulfill(json={"library": lib, "valid_count": 59, "molecules": self.neighbors_override})
            if idx == 2:
                mols = [
                    {"index": 2, "name": "Aspirin", "smiles": "CCO", "cosine": 1.0},
                    {"index": 54, "name": "Caffeine", "smiles": "CCN", "cosine": 0.88},
                    {"index": 0, "name": "LibMol_1", "smiles": "c1ccccc1", "cosine": 0.42},
                ]
            else:
                mols = [
                    {"index": 54, "name": "Caffeine", "smiles": "CCN", "cosine": 1.0},
                    {"index": 2, "name": "Aspirin", "smiles": "CCO", "cosine": 0.88},
                ]
            return route.fulfill(json={"library": lib, "valid_count": 59, "molecules": mols})
        if path == "/api/parse-csv":
            import io
            raw = req.post_data_buffer or b""
            self.parse_csv_calls.append(raw)
            if self.parse_csv_hook is not None:
                return self.parse_csv_hook(route, raw)
            text = raw.decode("utf-8", errors="replace")
            # Extract multipart file body between blank line and closing boundary.
            parts = text.split("\r\n\r\n", 1)
            body = parts[1].rsplit("\r\n--", 1)[0] if len(parts) == 2 else text
            reader = csv.DictReader(io.StringIO(body.lstrip("\r\n"), newline=""))
            columns = [c.strip() for c in (reader.fieldnames or [])]
            rows = [dict(r) for r in reader]
            smiles_col = next(
                (c for c in columns if c.lower() in ("smiles", "smi", "canonical_smiles", "mol")),
                columns[0] if columns else "",
            )
            return route.fulfill(json={
                "columns": columns,
                "row_count": len(rows),
                "smiles_col": smiles_col,
                "target_candidates": [c for c in columns if c != smiles_col],
                "target_profiles": {},
                "rows": rows,
            })
        if path == "/api/studio/import":
            qs = parse_qs(url.query)
            truncate = qs.get("truncate", ["false"])[0].lower() in ("1", "true", "yes")
            raw = req.post_data_buffer or b""
            self.import_calls.append({"truncate": truncate, "size": len(raw)})
            if self.import_hook is not None:
                return self.import_hook(route, truncate, raw)
            return route.fulfill(json={
                "molecules": [{"name": "Mol_1", "smiles": "CC(=O)C"}],
                "warnings": [],
                "total_records": 1,
                "truncated": False,
            })
        if path == "/api/presets":
            if self.presets_hook is not None:
                return self.presets_hook(route)
            return route.fulfill(json={})
        if path == "/api/egmof/status":
            return route.fulfill(json={})
        return route.fulfill(status=404, json={"detail": "Not mocked"})

    def test_select_visible_unique_valid_rows_and_append_to_existing_draft(self):
        # A message sent from the outer page is not a Studio handoff.
        self.page.evaluate("""window.postMessage({kind:'studio-import', target:'encode',
            molecules:[{name:'Unrelated',smiles:'N'}]}, location.origin)""")
        expect(self.rows.filter(has_text="Broken").get_by_role("checkbox")).to_be_disabled()
        self.studio.locator("#unique").check()
        expect(self.rows.filter(has_text="Repeat")).to_have_count(0)
        self.studio.locator("#all").check()
        expect(self.studio.locator("#rows input:checked")).to_have_count(3)
        self.studio.locator("#target").select_option("encode")
        self.studio.locator("#send-mode").select_option("append")
        self.studio.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        result = self.draft.input_value()
        self.assertTrue(result.startswith(DRAFT + "\n"))
        self.assertCountEqual(result[len(DRAFT):].split(), ["Seed_2,CCO", "Near_2,CCN", "Ring_2,c1ccccc1"])

    def test_wasm_maxmin_exports_distinct_picks_only(self):
        # The on-bit intersection is {0,2047}, the union {0,63,64,2047}.
        expect(self.rows.filter(has_text="Near").locator("td").nth(2)).to_have_text("0.500")
        self.studio.locator("#k").fill("2")
        self.studio.locator("#pick").click()
        chosen = self.studio.locator("#rows tr:has(input:checked)")
        expect(chosen).to_have_count(2)
        expect(chosen.filter(has_text="Seed")).to_have_count(1)
        expect(chosen.filter(has_text="Ring")).to_have_count(1)
        self.assertEqual(self.wasm_requests, 1)
        with self.page.expect_download() as export:
            self.studio.locator("#download").click()
        with export.value.path().open(encoding="utf-8-sig", newline="") as table:
            self.assertCountEqual([row["name"] for row in csv.DictReader(table)], ["Seed", "Ring"])
        self.assertEqual(len(self.batches), 1)

    def test_smart_query_uses_match_endpoint_and_clear_stays_local(self):
        # Pre-cache Near's unhighlighted SVG before SMARTS search.
        self.rows.filter(has_text="Near").click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Near · CCN")
        self.assertEqual(len(self.draws), 2)

        self.studio.locator("#find").fill("near")
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("Near")
        self.assertEqual(len(self.batches), 1)
        self.studio.locator("#find").press("Enter")
        expect(self.rows).to_have_count(1)
        self.studio.locator("#unique").check()
        self.studio.locator("#find").clear()
        expect(self.rows).to_have_count(4)
        self.studio.locator("#smarts").fill("[#7]")
        self.studio.locator("#search button").click()
        expect(self.studio.locator("#matches")).to_be_checked()
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("Near")
        expect(self.studio.locator("#picture img")).to_have_attribute("src", re.compile(r"data-smarts%3D%22%5B%237%5D%22"))
        self.assertEqual(len(self.batches), 1)
        self.assertEqual(len(self.matches), 1)
        self.assertEqual(self.matches[0]["smarts"], "[#7]")
        self.assertEqual(self.draws[-1], {"smiles": "CCN", "smarts": "[#7]"})
        self.assertEqual(self.lookups, [])

        # Reset clears SMARTS locally with zero network requests and restores cached unhighlighted SVG.
        draws_before_clear = len(self.draws)
        self.studio.locator("#clear").click()
        expect(self.rows).to_have_count(5)
        expect(self.studio.locator("#matches")).to_be_disabled()
        expect(self.studio.locator("#picture img")).to_have_attribute("src", re.compile(r"data-smarts%3D%22%22"))
        self.assertEqual(len(self.batches), 1)
        self.assertEqual(len(self.matches), 1)
        self.assertEqual(len(self.draws), draws_before_clear)

    def test_only_explicit_catalog_query_leaves_the_local_filter(self):
        self.studio.locator("#catalog").click()
        self.studio.locator("#provider").select_option("chembl")
        self.studio.locator("#keyword").fill("CHEMBL25")
        self.assertEqual(self.lookups, [])
        self.studio.locator("#lookup-form button").click()
        expect(self.studio.locator("#hits")).to_contain_text("Aspirin")
        self.assertEqual(self.lookups, [("POST", "chembl", {"source": "chembl", "query": "CHEMBL25"})])
        expect(self.rows).to_have_count(5)
        self.studio.locator("#hits button").click()
        expect(self.rows.filter(has_text="Aspirin")).to_have_count(1)
        expect(self.rows).to_have_count(6)
        expect(self.studio.locator("#counter")).to_have_text("#6")
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Aspirin · CC(=O)Oc1ccccc1C(=O)O")
        self.assertEqual(len(self.batches), 2)
        self.assertEqual(len(self.batches[1]["molecules"]), 1)
        self.assertIs(self.batches[1].get("draw"), False)
        self.assertEqual(self.batches[1]["molecules"][0]["smiles"], "CC(=O)Oc1ccccc1C(=O)O")
        expect(self.rows.filter(has_text="Repeat")).to_contain_text("Duplicate #1")
        expect(self.rows.filter(has_text="Near").locator("td").nth(2)).to_have_text("0.500")
        self.assertEqual(len(self.lookups), 1)
        expect(self.draft).to_have_value(DRAFT)

    def test_sketch_edit_sends_single_molecule_delta_and_recomputes_duplicates(self):
        self.studio.locator("#edit").click()
        text = self.studio.locator("#sv-draw").get_by_role("textbox", name="SMILES", exact=True)
        expect(text).to_be_enabled(timeout=15000)
        text.fill("CCN")
        text.press("Enter")
        apply = self.studio.get_by_role("button", name="Use structure")
        expect(apply).to_be_enabled()
        apply.click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Seed · CCN")
        self.assertEqual(len(self.batches), 2)
        self.assertEqual(len(self.batches[1]["molecules"]), 1)
        self.assertIs(self.batches[1].get("draw"), False)
        self.assertEqual(self.batches[1]["molecules"][0], {"name": "Seed", "smiles": "CCN"})
        # Seed (row 0) is now CCN, so Repeat (row 1, CCO) is no longer a duplicate, while Near (row 2, CCN) is Duplicate #1.
        expect(self.rows.filter(has_text="Repeat")).not_to_contain_text("Duplicate")
        expect(self.rows.filter(has_text="Near")).to_contain_text("Duplicate #1")
        expect(self.rows.filter(has_text="Near").locator("td").nth(2)).to_have_text("1.000")

    def test_rapid_row_clicks_ignore_superseded_draw_responses(self):
        held = []

        def hold_ccn(route, payload):
            if payload["smiles"] == "CCN":
                held.append((route, payload))
                return
            return route.fulfill(json=draw_fixture(payload))

        self.draw_hook = hold_ccn
        self.rows.filter(has_text="Near").click()
        self.rows.filter(has_text="Ring").click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Ring · c1ccccc1")
        # Release any held stale response (may already be aborted by AbortController).
        for route, payload in held:
            try:
                route.fulfill(json=draw_fixture(payload))
            except Error:
                pass
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Ring · c1ccccc1")
        expect(self.studio.locator("#picture img")).to_have_attribute("src", re.compile(r"data-smiles%3D%22c1ccccc1%22"))

    def test_large_batch_entry_chooser_slice_sample_and_empty(self):
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        large = "\n".join(f"Mol_{i},CCO" for i in range(1, 251))
        self.draft.fill(large)
        self.page.locator("#btn-studio-encode").click()
        dialog = self.page.locator("#studio-entry-dialog")
        expect(dialog).to_be_visible()
        expect(self.page.locator("#studio-entry-summary")).to_contain_text("250")

        # 1) First 200 rows + chunk navigation to rows 201-250
        self.page.locator("#studio-entry-slice").click()
        expect(dialog).to_be_hidden()
        expect(self.rows).to_have_count(200)
        expect(self.studio.locator("#context")).to_contain_text("Rows 1–200 of 250")
        expect(self.studio.locator("#chunk-prev")).to_be_disabled()
        expect(self.studio.locator("#chunk-next")).to_be_enabled()
        self.studio.locator("#chunk-next").click()
        expect(self.rows).to_have_count(50)
        expect(self.studio.locator("#context")).to_contain_text("Rows 201–250 of 250")
        expect(self.rows.first).to_contain_text("Mol_201")
        expect(self.rows.last).to_contain_text("Mol_250")
        expect(self.studio.locator("#chunk-prev")).to_be_enabled()
        expect(self.studio.locator("#chunk-next")).to_be_disabled()

        # 2) Uniform 200-row sample
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        self.page.locator("#btn-studio-encode").click()
        expect(dialog).to_be_visible()
        self.page.locator("#studio-entry-sample").click()
        expect(self.rows).to_have_count(200)
        expect(self.studio.locator("#context")).to_contain_text("Uniform sample · 200 of 250 rows")
        expect(self.rows.first).to_contain_text("Mol_1")
        expect(self.rows.last).to_contain_text("Mol_250")

        # 3) Empty canvas
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        self.page.locator("#btn-studio-encode").click()
        expect(dialog).to_be_visible()
        self.page.locator("#studio-entry-empty").click()
        expect(self.rows).to_have_count(0)
        expect(self.studio.locator("#context")).to_contain_text("Empty canvas")
        expect(self.studio.locator("#context")).to_contain_text("250")

    def test_library_picker_search_validity_pagination_and_reference_pivot(self):
        self.page.on("dialog", lambda d: d.accept())
        self.studio.locator("#library").click()
        rows = self.studio.locator("#library-molecules .library-mol-row")
        expect(rows).to_have_count(50)
        broken = rows.filter(has_text="BrokenMol")
        expect(broken).to_be_disabled()
        expect(broken).to_contain_text("Invalid")
        expect(self.studio.locator("#library-next")).to_be_enabled()

        # Paginate to page 2
        self.studio.locator("#library-next").click()
        expect(rows).to_have_count(10)
        expect(rows.filter(has_text="Caffeine")).to_have_count(1)
        expect(self.studio.locator("#library-next")).to_be_disabled()
        expect(self.studio.locator("#library-prev")).to_be_enabled()

        # Filter by name and compare neighbors
        self.studio.locator("#library-filter").fill("Aspirin")
        self.studio.locator("#library-filter").press("Enter")
        expect(rows).to_have_count(1)
        expect(rows.first).to_contain_text("#3")
        expect(rows.first).to_contain_text("Aspirin")
        expect(rows.first).to_contain_text("Valid")
        rows.first.click()
        self.studio.locator("#compare").click()

        expect(self.studio.locator("#source")).to_be_hidden()
        expect(self.rows).to_have_count(3)
        self.assertEqual(self.neighbors_calls[-1], {"library": "demo_lib", "index": 2, "limit": 30})
        # Active reference row cannot be re-pivoted
        expect(self.studio.locator("#reference")).to_be_disabled()

        # Clicking a valid neighbor enables #reference and pivots via /api/studio/neighbors
        self.rows.filter(has_text="Caffeine").click()
        expect(self.studio.locator("#reference")).to_be_enabled()
        self.studio.locator("#reference").click()
        expect(self.rows).to_have_count(2)
        self.assertEqual(self.neighbors_calls[-1], {"library": "demo_lib", "index": 54, "limit": 30})
        expect(self.rows.first).to_contain_text("◆ Caffeine")

    def test_catalog_multi_add_keeps_modal_open_and_preserves_filters_and_picked(self):
        self.lookup_hits = [
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
            {"source": "pubchem", "id": "3672", "name": "Ibuprofen", "inchikey": "",
             "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672"},
        ]
        # Activate a filter and pick a row before opening catalog lookup
        self.studio.locator("#unique").check()
        self.rows.filter(has_text="Near").get_by_role("checkbox").check()
        expect(self.studio.locator("#rows input:checked")).to_have_count(1)

        self.studio.locator("#catalog").click()
        self.studio.locator("#keyword").fill("analgesic")
        self.studio.locator("#lookup-form button").click()
        hits = self.studio.locator("#hits .hit")
        expect(hits).to_have_count(3)

        for idx, expected_count in enumerate((1, 2, 3)):
            btn = hits.nth(idx).locator("button")
            btn.click()
            expect(self.studio.locator("#source")).to_be_visible()
            expect(btn).to_have_text("Added")
            expect(btn).to_be_disabled()
            expect(self.studio.locator("#source-status")).to_contain_text(f"{expected_count} added")

        self.studio.locator("#dismiss").click()
        expect(self.studio.locator("#source")).to_be_hidden()
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(self.rows.filter(has_text="Near").get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="Aspirin")).to_have_count(1)
        expect(self.rows.filter(has_text="Caffeine")).to_have_count(1)
        expect(self.rows.filter(has_text="Ibuprofen")).to_have_count(1)

    def test_scatter_redraws_only_when_its_pixel_dimensions_change(self):
        plot = self.studio.locator("#plot")
        expect(plot.locator("[data-index]")).to_have_count(4)
        same_node, resized = plot.evaluate("""async host => {
            const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
            const width = host.clientWidth;
            const svg = host.querySelector("svg");
            // ResizeObserver reports fractional pixels, but plot() rounds to clientWidth.
            host.style.width = (width + 0.25) + "px";
            await frame();
            await frame();
            const same = svg === host.querySelector("svg");
            host.style.width = (width - 80) + "px";
            await frame();
            await frame();
            return [same, host.querySelector("svg").viewBox.baseVal.width === width - 80];
        }""")
        self.assertTrue(same_node, "A redundant redraw can break pointer capture")
        self.assertTrue(resized, "A real resize must rescale the chart")

    def test_scatter_lasso_replace_shift_union_and_alt_subtract(self):
        expect(self.studio.locator("#plot [data-index]")).to_have_count(4)

        def drag_around(index, key=None):
            # Playwright resolves the current mark in top-level mouse coordinates.
            mark = self.studio.locator(f'#plot [data-index="{index}"]')
            expect(mark).to_be_visible()
            box = mark.bounding_box()
            self.assertIsNotNone(box)
            x = box["x"] + box["width"] / 2
            y = box["y"] + box["height"] / 2
            if key:
                self.page.keyboard.down(key)
            self.page.mouse.move(x - 14, y - 14)
            self.page.mouse.down()
            self.page.mouse.move(x + 14, y + 14, steps=4)
            self.page.mouse.up()
            if key:
                self.page.keyboard.up(key)

        # Plain drag around Seed (index 0)
        drag_around(0)
        expect(self.rows.filter(has_text="Seed").get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="Ring").get_by_role("checkbox")).not_to_be_checked()

        # Shift+drag around Ring (index 3) adds Ring without clearing Seed
        drag_around(3, key="Shift")
        expect(self.rows.filter(has_text="Seed").get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="Ring").get_by_role("checkbox")).to_be_checked()

        # Alt+drag around Seed (index 0) removes Seed while keeping Ring
        drag_around(0, key="Alt")
        expect(self.rows.filter(has_text="Seed").get_by_role("checkbox")).not_to_be_checked()
        expect(self.rows.filter(has_text="Ring").get_by_role("checkbox")).to_be_checked()

    def test_uncached_draw_shows_loading_indicator_until_resolved_or_aborted(self):
        held = []

        def hold_ccn(route, payload):
            if payload["smiles"] == "CCN":
                held.append((route, payload))
                return
            return route.fulfill(json=draw_fixture(payload))

        self.draw_hook = hold_ccn
        self.rows.filter(has_text="Near").click()
        expect(self.studio.locator("#picture .picture-loading")).to_be_visible()
        expect(self.studio.locator("#picture .picture-spinner")).to_be_visible()
        expect(self.studio.locator("#picture")).to_have_attribute("aria-busy", "true")

        route, payload = held.pop()
        route.fulfill(json=draw_fixture(payload))
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Near · CCN")
        expect(self.studio.locator("#picture .picture-loading")).to_have_count(0)
        expect(self.studio.locator("#picture")).to_have_attribute("aria-busy", "false")

    def _assert_studio_focus_restoration(self, lang):
        if lang == "zh":
            self.page.goto("http://workbench.test/?lang=zh")
            expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
            self.page.locator("#encode-smiles-input").fill(DRAFT)
            self.page.locator("#btn-studio-encode").click()
            self.studio = self.page.frame_locator("#studio-frame")
            self.rows = self.studio.locator("#rows tr")
            expect(self.rows).to_have_count(5)
            expect(self.studio.locator("#picture img")).to_have_count(1)

        # 1. #reference -> moves focus to #view (never BODY)
        self.rows.filter(has_text="Near").click()
        ref_btn = self.studio.locator("#reference")
        expect(ref_btn).to_be_enabled()
        ref_btn.focus()
        ref_btn.press("Enter")
        expect(ref_btn).to_be_disabled()
        expect(self.studio.locator("#view")).to_be_focused()
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 2. #none -> disables #none/#download/#send and moves focus to #pick (never BODY)
        self.studio.locator("#all").check()
        none_btn = self.studio.locator("#none")
        expect(none_btn).to_be_enabled()
        none_btn.focus()
        none_btn.press("Enter")
        expect(none_btn).to_be_disabled()
        expect(self.studio.locator("#download")).to_be_disabled()
        expect(self.studio.locator("#send")).to_be_disabled()
        expect(self.studio.locator("#pick")).to_be_focused()
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 3. #sv-draw Load -> keeps focus inside dialog on apply (valid) or draft (empty)
        self.studio.locator("#draw").click()
        dialog = self.studio.locator("#sv-draw")
        expect(dialog).to_be_visible()
        draft_input = dialog.get_by_role("textbox", name="SMILES")
        load_label = "Load" if lang == "en" else "载入"
        apply_label = "Use structure" if lang == "en" else "使用此结构"
        load_btn = dialog.get_by_role("button", name=load_label)
        apply_btn = dialog.get_by_role("button", name=apply_label)
        expect(draft_input).to_be_enabled()

        draft_input.fill("CCO")
        expect(load_btn).to_be_enabled()
        load_btn.focus()
        load_btn.press("Enter")
        expect(load_btn).to_be_disabled()
        expect(apply_btn).to_be_enabled()
        expect(apply_btn).to_be_focused()
        self.assertTrue(dialog.evaluate("el => el.contains(document.activeElement)"))

        draft_input.fill("")
        expect(load_btn).to_be_enabled()
        load_btn.focus()
        load_btn.press("Enter")
        expect(load_btn).to_be_disabled()
        expect(apply_btn).to_be_disabled()
        expect(draft_input).to_be_focused()
        self.assertTrue(dialog.evaluate("el => el.contains(document.activeElement)"))

        close_label = "Close" if lang == "en" else "关闭"
        dialog.get_by_role("button", name=close_label).click()
        expect(dialog).to_have_count(0)

    def test_focus_restored_when_disabling_studio_controls_en_and_zh(self):
        self._assert_studio_focus_restoration("en")
        self._assert_studio_focus_restoration("zh")

    def test_keyboard_focus_is_never_obscured_by_studio_footer(self):
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        batch = "\n".join(
            f"Mol_{i},{'CCO' if i % 3 == 0 else 'CCN' if i % 3 == 1 else 'c1ccccc1'}"
            for i in range(1, 16)
        )
        self.draft.fill(batch)
        self.page.locator("#btn-studio-encode").click()
        expect(self.rows).to_have_count(15)
        expect(self.studio.locator("#picture img")).to_have_count(1)

        studio_frame = self.page.frame(url=re.compile(r"/static/studio\.html"))
        self.assertIsNotNone(studio_frame, "Expected #studio-frame iframe to be loaded")

        inspect_focus_js = """() => {
            const footer = document.querySelector('#studio footer');
            const el = document.activeElement;
            if (!footer || !el || el === document.body || el === document.documentElement) {
                return null;
            }
            const inFooter = Boolean(el.closest('footer'));
            const fRect = footer.getBoundingClientRect();
            const eRect = el.getBoundingClientRect();
            const overlapW = Math.max(0, Math.min(eRect.right, fRect.right) - Math.max(eRect.left, fRect.left));
            const overlapH = Math.max(0, Math.min(eRect.bottom, fRect.bottom) - Math.max(eRect.top, fRect.top));
            return {
                tag: el.tagName,
                id: el.id || '',
                inFooter,
                inRows: Boolean(el.closest('#rows')),
                inDetail: Boolean(el.closest('.detail')),
                footerPosition: getComputedStyle(footer).position,
                overlapArea: overlapW * overlapH,
                eRect: { top: eRect.top, bottom: eRect.bottom, left: eRect.left, right: eRect.right },
                fRect: { top: fRect.top, bottom: fRect.bottom, left: fRect.left, right: fRect.right },
            };
        }"""

        for width, height in ((1440, 900), (1280, 720), (840, 720), (801, 720)):
            self.page.set_viewport_size({"width": width, "height": height})
            footer_pos = studio_frame.evaluate(
                "() => getComputedStyle(document.querySelector('#studio footer')).position"
            )
            self.assertEqual(footer_pos, "static", f"{width}x{height}: #studio footer must be position:static")
            if width == 840:
                frame_width = studio_frame.evaluate("() => window.innerWidth")
                self.assertGreater(frame_width, 800, "840x720 should keep #studio-frame above the 800px breakpoint")
                self.assertLessEqual(frame_width, 1060, "840x720 should exercise the 801-1060px wrapped-footer layout")

            studio_frame.locator("#draw").focus()
            seen_rows = False
            seen_detail = False
            reached_footer = False

            # Tab forward from #draw through explore, table rows, detail panel, and into footer.
            for _ in range(120):
                info = studio_frame.evaluate(inspect_focus_js)
                if info is None:
                    break
                if info["inFooter"]:
                    reached_footer = True
                    break
                seen_rows = seen_rows or info["inRows"]
                seen_detail = seen_detail or info["inDetail"]
                self.assertEqual(
                    info["overlapArea"],
                    0,
                    f"{width}x{height} forward Tab obscured {info['tag']}#{info['id']}: "
                    f"el={info['eRect']} footer={info['fRect']}",
                )
                self.page.keyboard.press("Tab")

            self.assertTrue(seen_rows, f"{width}x{height}: forward Tab should visit #rows controls")
            self.assertTrue(seen_detail, f"{width}x{height}: forward Tab should visit .detail controls")
            self.assertTrue(reached_footer, f"{width}x{height}: forward Tab should reach #studio footer")

            # Shift+Tab backward from the footer back to #draw.
            seen_rows_back = False
            seen_detail_back = False
            for _ in range(120):
                self.page.keyboard.press("Shift+Tab")
                info = studio_frame.evaluate(inspect_focus_js)
                if info is None:
                    break
                if info["inFooter"]:
                    continue
                seen_rows_back = seen_rows_back or info["inRows"]
                seen_detail_back = seen_detail_back or info["inDetail"]
                self.assertEqual(
                    info["overlapArea"],
                    0,
                    f"{width}x{height} Shift+Tab obscured {info['tag']}#{info['id']}: "
                    f"el={info['eRect']} footer={info['fRect']}",
                )
                if info["id"] == "draw":
                    break

            self.assertTrue(seen_detail_back, f"{width}x{height}: Shift+Tab should visit .detail controls")
            self.assertTrue(seen_rows_back, f"{width}x{height}: Shift+Tab should visit #rows controls")

    def test_active_row_aria_current_and_localized_copy_button_labels(self):
        def enriched_analysis(payload):
            data = analysis_fixture(payload)
            for row in data["rows"]:
                if row["valid"]:
                    row.update(
                        inchikey=f"INCHIKEY-{row['index']}",
                        inchi=f"InChI=1S/{row['canonical']}",
                        scaffold="c1ccccc1",
                        qm_gap=4.25,
                        qm_homo=-6.10,
                        qm_lumo=-1.85,
                        qm_source="PySCF · B3LYP/6-31G*",
                    )
            return data

        self.analyze_hook = enriched_analysis

        def verify_locale(lang, expected_valid_names, expected_invalid_name):
            self.page.goto(f"http://workbench.test/?lang={lang}")
            expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
            self.draft.fill(DRAFT)
            self.page.locator("#btn-studio-encode").click()
            expect(self.rows).to_have_count(5)

            # Initial active row button exposes aria-current="true" exclusively.
            active_buttons = self.studio.locator('#rows button[aria-current="true"]')
            expect(active_buttons).to_have_count(1)
            expect(active_buttons).to_have_text("◆ Seed")
            expect(self.rows.filter(has_text="Near").locator("button")).not_to_have_attribute("aria-current", re.compile(".+"))

            # Clicking another row moves aria-current="true" exclusively without moving the reference marker.
            self.rows.filter(has_text="Near").locator("button").click()
            expect(active_buttons).to_have_count(1)
            expect(active_buttons).to_have_text("Near")
            expect(self.rows.filter(has_text="Seed").locator("button")).to_have_text("◆ Seed")
            expect(self.rows.filter(has_text="Seed").locator("button")).not_to_have_attribute("aria-current", re.compile(".+"))

            # Filtering out the active row falls back to the first visible row; empty filter leaves none.
            self.studio.locator("#find").fill("Ring")
            expect(self.rows).to_have_count(1)
            expect(active_buttons).to_have_count(1)
            expect(active_buttons).to_have_text("Ring")

            self.studio.locator("#find").fill("NoSuchMolecule")
            expect(self.rows).to_have_count(0)
            expect(active_buttons).to_have_count(0)

            self.studio.locator("#find").clear()
            expect(self.rows).to_have_count(5)
            expect(active_buttons).to_have_count(1)
            expect(active_buttons).to_have_text("◆ Seed")

            # Invalid molecule exposes a single localized SMILES copy button.
            self.rows.filter(has_text="Broken").locator("button").click()
            expect(active_buttons).to_have_text("Broken")
            expect(self.studio.locator("#strings button")).to_have_count(1)
            expect(self.studio.locator("#strings").get_by_role("button", name=expected_invalid_name, exact=True)).to_have_count(1)

            # Add a catalog hit so Source is also rendered alongside SMILES, WaveLens, InChIKey, InChI, and Murcko scaffold.
            self.studio.locator("#catalog").click()
            self.studio.locator("#provider").select_option("chembl")
            self.studio.locator("#keyword").fill("CHEMBL25")
            self.studio.locator("#lookup-form button").click()
            self.studio.locator("#hits button").click()
            expect(self.rows).to_have_count(6)
            expect(active_buttons).to_have_count(1)
            expect(active_buttons).to_have_text("Aspirin")

            copy_buttons = self.studio.locator("#strings button")
            expect(copy_buttons).to_have_count(len(expected_valid_names))
            actual_labels = copy_buttons.evaluate_all("els => els.map(el => el.getAttribute('aria-label'))")
            self.assertEqual(actual_labels, expected_valid_names)
            self.assertEqual(len(set(actual_labels)), len(expected_valid_names))
            for name in expected_valid_names:
                expect(self.studio.locator("#strings").get_by_role("button", name=name, exact=True)).to_have_count(1)

        verify_locale(
            "en",
            [
                "Copy SMILES",
                "Copy WaveLens",
                "Copy InChIKey",
                "Copy InChI",
                "Filter scaffold",
                "Match SMARTS",
                "Copy Murcko scaffold",
                "Copy Source",
            ],
            "Copy SMILES",
        )
        verify_locale(
            "zh",
            [
                "复制 SMILES",
                "复制 WaveLens",
                "复制 InChIKey",
                "复制 InChI",
                "筛选骨架",
                "SMARTS 匹配",
                "复制 Murcko 骨架",
                "复制 数据来源",
            ],
            "复制 SMILES",
        )

    def test_studio_aria_labels_and_frame_title_match_active_language(self):
        en_labels = {
            "find": "Name / SMILES / InChIKey / Scaffold",
            "all": "Select visible",
            "format": "Export format",
            "target": "Append to",
            "provider": "Database",
            "keyword": "Compound name or ID",
            "library-molecules": "Reference molecule",
        }
        zh_labels = {
            "find": "名称 / SMILES / InChIKey / 骨架",
            "all": "选择全部可见分子",
            "format": "导出格式",
            "target": "追加目标",
            "provider": "数据库",
            "keyword": "化合物名称或编号",
            "library-molecules": "参照分子",
        }

        # English mode (?lang=en from setUp)
        expect(self.page.locator("#studio-frame")).to_have_attribute("title", "ZAO Molecular Studio")
        for control_id, expected in en_labels.items():
            expect(self.studio.locator(f"#{control_id}")).to_have_attribute("aria-label", expected)

        # Chinese mode (?lang=zh)
        self.page.goto("http://workbench.test/?lang=zh")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
        expect(self.page.locator("#studio-frame")).to_have_attribute("title", "ZAO 分子工作室")
        self.page.locator("#encode-smiles-input").fill(DRAFT)
        self.page.locator("#btn-studio-encode").click()
        studio_zh = self.page.frame_locator("#studio-frame")
        expect(studio_zh.locator("#rows tr")).to_have_count(5)
        for control_id, expected in zh_labels.items():
            expect(studio_zh.locator(f"#{control_id}")).to_have_attribute("aria-label", expected)

    def test_scatter_plot_aria_semantics_shape_coding_and_keyboard_navigation(self):
        svg = self.studio.locator("#plot svg")
        expect(svg).to_have_attribute("role", "group")
        expect(svg).to_have_attribute("aria-roledescription", "scatter plot")
        expect(svg).to_have_attribute("aria-describedby", "plot-legend")
        expect(self.studio.locator("#plot-legend")).to_be_visible()

        # Decorative grid lines and axis labels must be hidden from assistive tech.
        lines = svg.locator("line")
        texts = svg.locator("text")
        self.assertGreater(lines.count(), 0)
        self.assertGreater(texts.count(), 0)
        for i in range(lines.count()):
            expect(lines.nth(i)).to_have_attribute("aria-hidden", "true")
        for i in range(texts.count()):
            expect(texts.nth(i)).to_have_attribute("aria-hidden", "true")

        # Legend uses distinct SVG shapes (circle, diamond polygon, square rect) matching the plot.
        expect(self.studio.locator("#plot-legend svg circle.legend-icon")).to_have_count(1)
        expect(self.studio.locator("#plot-legend svg polygon.legend-icon.ref")).to_have_count(1)
        expect(self.studio.locator("#plot-legend svg rect.legend-icon.chosen")).to_have_count(1)

        # Initial plot shapes: Seed (index 0) is Reference -> diamond; Repeat/Near/Ring (1,2,3) -> circles.
        expect(svg.locator('polygon.plot-point.ref[data-index="0"][data-shape="diamond"]')).to_have_count(1)
        expect(svg.locator('circle.plot-point[data-index="1"][data-shape="circle"]')).to_have_count(1)
        expect(svg.locator('circle.plot-point[data-index="2"][data-shape="circle"]')).to_have_count(1)
        expect(svg.locator('circle.plot-point[data-index="3"][data-shape="circle"]')).to_have_count(1)

        # Roving tabindex: exactly one marker has tabindex="0", others have tabindex="-1".
        expect(svg.locator('[data-index][tabindex="0"]')).to_have_count(1)
        expect(svg.locator('[data-index][tabindex="-1"]')).to_have_count(3)

        # Focus the initial roving marker (Seed, index 0, lowest MW=46) and navigate along X-axis order.
        first = svg.locator('[data-index="0"]')
        expect(first).to_have_attribute("role", "button")
        expect(first).to_have_attribute("aria-pressed", "false")
        expect(first).to_have_attribute("aria-label", re.compile(r"Seed.*Reference"))
        first.focus()

        # ArrowRight -> index 1 (Repeat, MW=47), ArrowDown -> index 2 (Near, MW=48)
        self.page.keyboard.press("ArrowRight")
        expect(svg.locator('[data-index="1"]')).to_be_focused()
        expect(svg.locator('[data-index="1"]')).to_have_attribute("tabindex", "0")
        expect(svg.locator('[data-index="0"]')).to_have_attribute("tabindex", "-1")

        self.page.keyboard.press("ArrowDown")
        expect(svg.locator('[data-index="2"]')).to_be_focused()

        # Enter inspects Near (index 2) and preserves keyboard focus across plot() redraw.
        self.page.keyboard.press("Enter")
        expect(self.studio.locator("#name")).to_have_text("Near")
        expect(svg.locator('[data-index="2"]')).to_be_focused()

        # Space toggles selection on Near -> changes marker to a square <rect> and keeps focus.
        self.page.keyboard.press("Space")
        near_selected = svg.locator('rect.plot-point.chosen[data-index="2"][data-shape="square"]')
        expect(near_selected).to_have_count(1)
        expect(near_selected).to_be_focused()
        expect(near_selected).to_have_attribute("aria-pressed", "true")
        expect(near_selected).to_have_attribute("aria-label", re.compile(r"Near.*Candidate, Selected"))
        expect(self.rows.filter(has_text="Near").get_by_role("checkbox")).to_be_checked()

        # End jumps to Ring (index 3, MW=49); Home jumps to Seed (index 0, MW=46).
        self.page.keyboard.press("End")
        expect(svg.locator('[data-index="3"]')).to_be_focused()
        self.page.keyboard.press("Home")
        expect(svg.locator('[data-index="0"]')).to_be_focused()

        # Shift+ArrowRight extends selection across Seed (0) and Repeat (1), preserving focus on Repeat (1).
        self.page.keyboard.press("Shift+ArrowRight")
        expect(svg.locator('rect.plot-point.chosen[data-index="1"][data-shape="square"]')).to_be_focused()
        # Seed (0) is now Reference + Selected -> diamond with .chosen.ref and aria-pressed="true".
        seed_selected = svg.locator('polygon.plot-point.ref.chosen[data-index="0"][data-shape="diamond"]')
        expect(seed_selected).to_have_count(1)
        expect(seed_selected).to_have_attribute("aria-pressed", "true")
        expect(seed_selected).to_have_attribute("aria-label", re.compile(r"Seed.*Reference, Selected"))
        # Near (2) remains selected as well (3 total selected).
        expect(self.studio.locator("#rows input:checked")).to_have_count(3)

        # ArrowLeft / ArrowUp move backward to Seed (0).
        self.page.keyboard.press("ArrowLeft")
        expect(svg.locator('[data-index="0"]')).to_be_focused()
        self.page.keyboard.press("ArrowRight")
        self.page.keyboard.press("ArrowUp")
        expect(svg.locator('[data-index="0"]')).to_be_focused()

    def test_selection_and_focus_update_plot_circles_in_place(self):
        plot = self.studio.locator("#plot")
        expect(plot.locator(".plot-point[data-index]")).to_have_count(4)
        plot.evaluate("""host => {
            host.__origSvg = host.querySelector('svg');
            host.__origRing = host.querySelector('.plot-point[data-index="3"]');
        }""")

        # Toggle individual row checkbox -> swaps marker shape in place without replacing <svg> or untouched markers
        self.rows.filter(has_text="Near").get_by_role("checkbox").check()
        state_after_check = plot.evaluate("""host => {
            const c = host.querySelector('.plot-point[data-index="2"]');
            return {
                sameSvg: host.querySelector('svg') === host.__origSvg,
                sameRing: host.querySelector('.plot-point[data-index="3"]') === host.__origRing,
                chosen: c.classList.contains('chosen'),
                shape: c.getAttribute('data-shape'),
            };
        }""")
        self.assertTrue(state_after_check["sameSvg"])
        self.assertTrue(state_after_check["sameRing"])
        self.assertTrue(state_after_check["chosen"])
        self.assertEqual(state_after_check["shape"], "square")

        # Select all / deselect all -> still keeps the exact same <svg>
        self.studio.locator("#all").check()
        self.assertTrue(plot.evaluate("host => host.querySelector('svg') === host.__origSvg"))
        self.assertEqual(plot.locator(".plot-point.chosen").count(), 4)
        self.studio.locator("#none").click()
        self.assertTrue(plot.evaluate("host => host.querySelector('svg') === host.__origSvg"))
        self.assertEqual(plot.locator(".plot-point.chosen").count(), 0)
        plot.evaluate("host => { host.__origRingAfterDeselect = host.querySelector('.plot-point[data-index=\"3\"]'); }")

        # Row focus click -> updates .active and radius (7 vs 5.5) in place without replacing <svg> or the candidate circle
        self.rows.filter(has_text="Ring").click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Ring · c1ccccc1")
        state_after_focus = plot.evaluate("""host => {
            const prev = host.querySelector('.plot-point[data-index="0"]');
            const curr = host.querySelector('.plot-point[data-index="3"]');
            return {
                sameSvg: host.querySelector('svg') === host.__origSvg,
                sameRingNode: curr === host.__origRingAfterDeselect,
                prevActive: prev.classList.contains('active'),
                currActive: curr.classList.contains('active'),
                currR: curr.getAttribute('r'),
            };
        }""")
        self.assertTrue(state_after_focus["sameSvg"])
        self.assertTrue(state_after_focus["sameRingNode"])
        self.assertFalse(state_after_focus["prevActive"])
        self.assertTrue(state_after_focus["currActive"])
        self.assertEqual(state_after_focus["currR"], "7")

    def test_debounced_find_and_qed_inputs_and_clear_cancellation(self):
        # Burst of #find input events coalesces into a single #rows rebuild
        find_burst = self.studio.locator("#rows").evaluate("""async tbody => {
            let mutations = 0;
            const obs = new MutationObserver(() => { mutations += 1; });
            obs.observe(tbody, { childList: true });
            const input = document.getElementById("find");
            for (const val of ["n", "ne", "nea", "near"]) {
                input.value = val;
                input.dispatchEvent(new Event("input"));
            }
            const immediateMutations = mutations;
            await new Promise(r => setTimeout(r, 220));
            obs.disconnect();
            return { immediateMutations, finalMutations: mutations, rowCount: tbody.children.length };
        }""")
        self.assertEqual(find_burst["immediateMutations"], 0)
        self.assertEqual(find_burst["finalMutations"], 1)
        self.assertEqual(find_burst["rowCount"], 1)
        expect(self.rows).to_contain_text("Near")

        # Burst of #qed input events coalesces into a single #rows rebuild
        self.studio.locator("#clear").click()
        expect(self.rows).to_have_count(5)
        qed_burst = self.studio.locator("#rows").evaluate("""async tbody => {
            let mutations = 0;
            const obs = new MutationObserver(() => { mutations += 1; });
            obs.observe(tbody, { childList: true });
            const input = document.getElementById("qed");
            for (const val of ["0.1", "0.2", "0.4", "0.8"]) {
                input.value = val;
                input.dispatchEvent(new Event("input"));
            }
            const immediateMutations = mutations;
            await new Promise(r => setTimeout(r, 220));
            obs.disconnect();
            return { immediateMutations, finalMutations: mutations, rowCount: tbody.children.length };
        }""")
        self.assertEqual(qed_burst["immediateMutations"], 0)
        self.assertEqual(qed_burst["finalMutations"], 1)
        self.assertEqual(qed_burst["rowCount"], 0)

        # Clicking #clear while a #find debounce timer is pending cancels the stale render
        self.studio.locator("#clear").click()
        expect(self.rows).to_have_count(5)
        cancelled = self.studio.locator("#rows").evaluate("""async tbody => {
            const input = document.getElementById("find");
            input.value = "ring";
            input.dispatchEvent(new Event("input"));
            document.getElementById("clear").click();
            await new Promise(r => setTimeout(r, 220));
            return { value: input.value, rowCount: tbody.children.length };
        }""")
        self.assertEqual(cancelled["value"], "")
        self.assertEqual(cancelled["rowCount"], 5)

    def test_resize_observer_coalesces_burst_into_single_frame(self):
        plot = self.studio.locator("#plot")
        expect(plot.locator(".plot-point[data-index]")).to_have_count(4)
        result = plot.evaluate("""async host => {
            const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
            const baseWidth = host.clientWidth;
            let svgAdds = 0;
            const obs = new MutationObserver(records => {
                for (const rec of records) {
                    for (const node of rec.addedNodes) {
                        if (node.tagName && node.tagName.toLowerCase() === "svg") svgAdds += 1;
                    }
                }
            });
            obs.observe(host, { childList: true });
            for (const delta of [20, 40, 60, 80]) {
                host.style.width = (baseWidth - delta) + "px";
                void host.clientWidth;
            }
            await frame();
            await frame();
            await frame();
            obs.disconnect();
            const svg = host.querySelector("svg");
            return { svgAdds, finalWidth: svg ? svg.viewBox.baseVal.width : 0, expectedWidth: baseWidth - 80 };
        }""")
        self.assertEqual(result["svgAdds"], 1)
        self.assertEqual(result["finalWidth"], result["expectedWidth"])

    def test_library_comparison_tied_rank_gaps(self):
        self.page.on("dialog", lambda d: d.accept())
        self.neighbors_override = [
            {"index": 2, "name": "RefMol", "smiles": "CCO", "cosine": 1.0},
            {"index": 10, "name": "TieA", "smiles": "CCO", "cosine": 0.80},
            {"index": 11, "name": "TieB", "smiles": "CCN", "cosine": 0.90},
            {"index": 12, "name": "TieC", "smiles": "CCN", "cosine": 0.80},
            {"index": 13, "name": "TieD", "smiles": "c1ccccc1", "cosine": 0.50},
        ]
        self.studio.locator("#library").click()
        rows = self.studio.locator("#library-molecules .library-mol-row")
        expect(rows).to_have_count(50)
        rows.filter(has_text="Aspirin").click()
        self.studio.locator("#compare").click()
        expect(self.rows).to_have_count(5)
        # Expected competition ranks (excluding RefMol):
        # cosine:     TieB=1 (0.90), TieA=2 (0.80), TieC=2 (0.80), TieD=4 (0.50)
        # similarity: TieA=1 (1.00), TieB=2 (0.50), TieC=2 (0.50), TieD=4 (0.00)
        # gap = |cosineRank - similarityRank|: TieA=1, TieB=1, TieC=0, TieD=0
        expect(self.rows.filter(has_text="RefMol").locator("td").nth(4)).to_have_text("—")
        expect(self.rows.filter(has_text="TieA").locator("td").nth(4)).to_have_text("1")
        expect(self.rows.filter(has_text="TieB").locator("td").nth(4)).to_have_text("1")
        expect(self.rows.filter(has_text="TieC").locator("td").nth(4)).to_have_text("0")
        expect(self.rows.filter(has_text="TieD").locator("td").nth(4)).to_have_text("0")

    def test_source_library_roving_tabindex_keyboard_navigation_and_pager_focus(self):
        self.libraries_override = [
            {"stem": "demo_lib", "n_molecules": 120, "usable": True},
            {"stem": "second_lib", "n_molecules": 12, "usable": True},
        ]
        held_requests = []
        hold_next_fetch = False
        fail_next_fetch = False

        axe_candidates = [
            os.environ.get("AXE_CORE_PATH", ""),
            str(STATIC.parents[1] / "node_modules" / "axe-core" / "axe.min.js"),
        ]
        axe_path = next((Path(p) for p in axe_candidates if p and Path(p).is_file()), None)
        axe_source = axe_path.read_text(encoding="utf-8") if axe_path else None
        axe_loaded = False

        def assert_listbox_children_valid(label):
            non_option = listbox.evaluate(
                """el => Array.from(el.children)
                    .filter(c => c.getAttribute('role') !== 'option' && c.getAttribute('role') !== 'group')
                    .map(c => c.outerHTML)"""
            )
            self.assertEqual(non_option, [], f"{label}: unexpected non-option children in #library-molecules: {non_option}")
            nonlocal axe_loaded
            if not axe_source:
                return
            studio_frame = self.page.locator("#studio-frame").element_handle().content_frame()
            if not axe_loaded:
                studio_frame.add_script_tag(content=axe_source)
                axe_loaded = True
            violations = studio_frame.evaluate(
                """async () => {
                    const res = await window.axe.run("#source-library", {
                        runOnly: { type: "rule", values: ["aria-required-children"] },
                    });
                    return res.violations.map(v => ({ id: v.id, nodes: v.nodes.length }));
                }"""
            )
            self.assertEqual(violations, [], f"{label}: axe-core aria-required-children violations: {violations}")

        def build_page(stem, q, offset, limit):
            total = 120 if stem == "demo_lib" else 12
            all_rows = []
            for i in range(total):
                if stem == "demo_lib":
                    name = {1: "BrokenMol", 2: "Aspirin", 54: "Caffeine", 105: "Naproxen"}.get(i, f"LibMol_{i + 1}")
                    ok = i != 1
                else:
                    name = f"SecondMol_{i + 1}"
                    ok = True
                all_rows.append({"index": i, "name": name, "ok": ok})
            filtered = [r for r in all_rows if not q or q in r["name"].lower() or q in f"#{r['index'] + 1}"]
            page_rows = filtered[offset:offset + limit]
            return {
                "library": stem,
                "molecules": page_rows,
                "total": len(all_rows),
                "filtered_total": len(filtered),
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(page_rows) < len(filtered),
            }

        def mol_hook(route, stem, q, offset, limit):
            nonlocal fail_next_fetch
            if fail_next_fetch:
                fail_next_fetch = False
                return route.fulfill(status=500, json={"detail": "Library index unavailable"})
            payload = build_page(stem, q, offset, limit)
            if hold_next_fetch:
                held_requests.append((route, payload))
                return
            return route.fulfill(json=payload)

        self.library_mol_hook = mol_hook
        self.studio.locator("#library").click()
        listbox = self.studio.locator("#library-molecules")
        picker_status = self.studio.locator("#library-molecules-status")
        rows = listbox.locator('.library-mol-row[role="option"]')
        expect(rows).to_have_count(50)
        expect(listbox).to_be_visible()
        expect(picker_status).to_be_hidden()
        expect(picker_status).to_have_text("")
        assert_listbox_children_valid("initial load")

        # Roving tabindex: exactly one option has tabindex="0", all other 49 have tabindex="-1".
        expect(listbox.locator('[role="option"][tabindex="0"]')).to_have_count(1)
        expect(listbox.locator('[role="option"][tabindex="-1"]')).to_have_count(49)
        expect(listbox.locator('[role="option"][data-index="0"]')).to_have_attribute("tabindex", "0")
        expect(listbox.locator('[role="option"][data-index="0"]')).to_have_attribute("aria-selected", "true")

        # Single Tab into listbox lands on selected option; next Tab goes directly to #library-next.
        self.studio.locator("#library-filter").focus()
        self.page.keyboard.press("Tab")
        expect(listbox.locator('[data-index="0"]')).to_be_focused()
        self.page.keyboard.press("Tab")
        expect(self.studio.locator("#library-next")).to_be_focused()
        self.page.keyboard.press("Shift+Tab")
        expect(listbox.locator('[data-index="0"]')).to_be_focused()

        # ArrowDown skips disabled invalid row (index 1, BrokenMol) and selects index 2 (Aspirin).
        self.page.keyboard.press("ArrowDown")
        expect(listbox.locator('[data-index="2"]')).to_be_focused()
        expect(listbox.locator('[data-index="2"]')).to_have_attribute("tabindex", "0")
        expect(listbox.locator('[data-index="2"]')).to_have_attribute("aria-selected", "true")
        expect(listbox.locator('[data-index="0"]')).to_have_attribute("tabindex", "-1")
        expect(listbox.locator('[data-index="0"]')).to_have_attribute("aria-selected", "false")

        # ArrowUp skips disabled BrokenMol and returns to index 0.
        self.page.keyboard.press("ArrowUp")
        expect(listbox.locator('[data-index="0"]')).to_be_focused()

        # PageDown / PageUp move by multiple enabled rows.
        self.page.keyboard.press("PageDown")
        paged_idx = listbox.evaluate("el => Number(document.activeElement?.dataset?.index)")
        self.assertGreater(paged_idx, 2)
        self.page.keyboard.press("PageUp")
        expect(listbox.locator('[data-index="0"]')).to_be_focused()

        # End jumps to last enabled row (index 49) and scrolls it into view; Home returns to index 0.
        self.page.keyboard.press("End")
        expect(listbox.locator('[data-index="49"]')).to_be_focused()
        expect(listbox.locator('[data-index="49"]')).to_have_attribute("aria-selected", "true")
        self.assertGreater(listbox.evaluate("el => el.scrollTop"), 0)
        self.page.keyboard.press("Home")
        expect(listbox.locator('[data-index="0"]')).to_be_focused()

        # Paginate to page 2 (middle page) with Enter while holding the fetch:
        # aria-busy="true" during load, activeElement never drops to BODY, and focus restores to #library-next.
        self.page.keyboard.press("Tab")
        expect(self.studio.locator("#library-next")).to_be_focused()
        hold_next_fetch = True
        self.page.keyboard.press("Enter")
        expect(listbox).to_have_attribute("aria-busy", "true")
        expect(listbox).to_be_hidden()
        expect(picker_status).to_be_visible()
        expect(picker_status).to_have_attribute("role", "status")
        expect(picker_status).to_have_attribute("aria-live", "polite")
        expect(picker_status).to_have_text("Loading molecules…")
        assert_listbox_children_valid("loading")
        expect(self.studio.locator("#library-next")).to_be_disabled()
        active_during_load = self.studio.locator(":root").evaluate(
            "() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id || '' })"
        )
        self.assertNotEqual(active_during_load["tag"], "BODY")
        self.assertEqual(len(held_requests), 1)

        hold_next_fetch = False
        route, payload = held_requests.pop()
        route.fulfill(json=payload)
        expect(rows).to_have_count(50)
        expect(listbox).to_be_visible()
        expect(picker_status).to_be_hidden()
        expect(picker_status).to_have_text("")
        expect(listbox).not_to_have_attribute("aria-busy", "true")
        expect(self.studio.locator("#library-next")).to_be_enabled()
        expect(self.studio.locator("#library-prev")).to_be_enabled()
        expect(self.studio.locator("#library-next")).to_be_focused()

        # Paginate to page 3 (last page) with Space: #library-next disables, focus lands on #library-prev.
        self.page.keyboard.press("Space")
        expect(rows).to_have_count(20)
        expect(self.studio.locator("#library-next")).to_be_disabled()
        expect(self.studio.locator("#library-prev")).to_be_enabled()
        expect(self.studio.locator("#library-prev")).to_be_focused()

        # Paginate back to page 2 with Enter: focus stays on #library-prev.
        self.page.keyboard.press("Enter")
        expect(rows).to_have_count(50)
        expect(self.studio.locator("#library-prev")).to_be_focused()

        # Paginate back to page 1 with Enter: #library-prev disables, focus lands on #library-next.
        self.page.keyboard.press("Enter")
        expect(rows).to_have_count(50)
        expect(self.studio.locator("#library-prev")).to_be_disabled()
        expect(self.studio.locator("#library-next")).to_be_focused()

        # Filtering to a single page keeps focus on #library-filter; Tab from listbox goes straight to #limit.
        filter_input = self.studio.locator("#library-filter")
        filter_input.focus()
        filter_input.fill("Aspirin")
        filter_input.press("Enter")
        expect(rows).to_have_count(1)
        expect(filter_input).to_be_focused()
        expect(self.studio.locator("#library-prev")).to_be_disabled()
        expect(self.studio.locator("#library-next")).to_be_disabled()
        self.page.keyboard.press("Tab")
        expect(listbox.locator('[data-index="2"]')).to_be_focused()
        self.page.keyboard.press("Tab")
        expect(self.studio.locator("#limit")).to_be_focused()

        # Filtering to zero matches keeps focus on #library-filter, disables #compare,
        # and renders the empty message outside #library-molecules.
        filter_input.focus()
        filter_input.fill("NoSuchMolecule")
        filter_input.press("Enter")
        expect(rows).to_have_count(0)
        expect(listbox).to_be_hidden()
        expect(picker_status).to_be_visible()
        expect(picker_status).to_have_attribute("role", "status")
        expect(picker_status).to_have_attribute("aria-live", "polite")
        expect(picker_status).to_have_text("No matching library molecules.")
        assert_listbox_children_valid("empty search")
        expect(filter_input).to_be_focused()
        expect(self.studio.locator("#compare")).to_be_disabled()

        # Fetch error renders outside #library-molecules without double live-region announcement.
        fail_next_fetch = True
        filter_input.fill("TriggerError")
        filter_input.press("Enter")
        expect(rows).to_have_count(0)
        expect(listbox).to_be_hidden()
        expect(listbox).not_to_have_attribute("aria-busy", "true")
        expect(picker_status).to_be_visible()
        expect(picker_status).to_have_text("Library index unavailable")
        expect(picker_status).to_have_attribute("aria-live", "off")
        self.assertIsNone(picker_status.evaluate("el => el.getAttribute('role')"))
        expect(self.studio.locator("#source-status")).to_have_text("Library index unavailable")
        assert_listbox_children_valid("fetch error")

        # Switching #libraries recovers cleanly and keeps focus on #libraries throughout reload.
        lib_select = self.studio.locator("#libraries")
        lib_select.focus()
        lib_select.select_option("second_lib")
        expect(rows).to_have_count(12)
        expect(listbox).to_be_visible()
        expect(picker_status).to_be_hidden()
        expect(picker_status).to_have_text("")
        expect(picker_status).to_have_attribute("role", "status")
        expect(picker_status).to_have_attribute("aria-live", "polite")
        assert_listbox_children_valid("recovered switch")
        expect(lib_select).to_be_focused()

        # Aborting an in-flight load via dialog dismiss clears aria-busy and unhides #library-molecules.
        hold_next_fetch = True
        filter_input.fill("SecondMol_1")
        filter_input.press("Enter")
        expect(listbox).to_have_attribute("aria-busy", "true")
        expect(listbox).to_be_hidden()
        expect(picker_status).to_be_visible()
        self.assertEqual(len(held_requests), 1)
        self.studio.locator("#dismiss").click()
        expect(listbox).not_to_have_attribute("aria-busy", "true")
        self.assertFalse(listbox.evaluate("el => el.hidden"))
        self.assertTrue(picker_status.evaluate("el => el.hidden"))
        hold_next_fetch = False
        held_route, held_payload = held_requests.pop()
        try:
            held_route.fulfill(json=held_payload)
        except Error:
            pass

    def test_source_catalog_add_buttons_handoff_focus_without_dropping_to_body(self):
        self.lookup_hits = [
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
            {"source": "pubchem", "id": "3672", "name": "Ibuprofen", "inchikey": "",
             "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672"},
        ]
        self.studio.locator("#catalog").click()
        self.studio.locator("#keyword").fill("analgesic")
        self.studio.locator("#lookup-form button").click()
        hit_buttons = self.studio.locator("#hits .hit button")
        expect(hit_buttons).to_have_count(3)

        # Activating hit 0 moves focus to next enabled hit (hit 1).
        hit_buttons.nth(0).focus()
        hit_buttons.nth(0).press("Enter")
        expect(hit_buttons.nth(0)).to_be_disabled()
        expect(hit_buttons.nth(1)).to_be_focused()

        # Activating hit 2 (last hit) moves focus to previous enabled hit (hit 1).
        hit_buttons.nth(2).focus()
        hit_buttons.nth(2).press("Space")
        expect(hit_buttons.nth(2)).to_be_disabled()
        expect(hit_buttons.nth(1)).to_be_focused()

        # Activating the final remaining hit (hit 1) moves focus to #keyword (never BODY).
        hit_buttons.nth(1).press("Enter")
        expect(hit_buttons.nth(1)).to_be_disabled()
        expect(self.studio.locator("#keyword")).to_be_focused()
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")


    def test_dynamic_qm_columns_sort_and_clear_qm_reset(self):
        # QM columns and Has QM preset are hidden until studio-properties writeback arrives.
        expect(self.studio.locator("#studio")).not_to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("th.qcol")).to_have_count(3)
        expect(self.studio.locator("th.qcol").first).to_be_hidden()
        expect(self.studio.locator("#preset-has-qm")).to_be_hidden()

        # Deliver studio-properties writeback for 3 molecules via parent -> iframe postMessage.
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "CCO", qm_gap: 5.42, qm_homo: -6.78, qm_lumo: -1.36, qm_source: "PBE0 / 6-31g*" },
                    { smiles: "CCN", qm_gap: 4.10, qm_homo: -5.65, qm_lumo: -1.55, qm_source: "PBE0 / 6-31g*" },
                    { smiles: "c1ccccc1", qm_gap: 6.25, qm_homo: -7.12, qm_lumo: -0.87, qm_source: "PBE0 / 6-31g*" },
                ],
            }, location.origin);
        }""")

        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("th.qcol").first).to_be_visible()
        expect(self.studio.locator("#preset-has-qm")).to_be_visible()
        expect(self.rows.filter(has_text="Ring").locator("td.qcol").nth(0)).to_have_text("6.25")
        expect(self.rows.filter(has_text="Ring").locator("td.qcol").nth(1)).to_have_text("-7.12")
        expect(self.rows.filter(has_text="Ring").locator("td.qcol").nth(2)).to_have_text("-0.87")

        # Sort by qm_gap descending then ascending.
        gap_btn = self.studio.locator('th.qcol button[data-sort="qm_gap"]')
        gap_btn.click()
        expect(gap_btn).to_have_attribute("aria-pressed", "true")
        expect(self.rows.nth(0)).to_contain_text("Ring")
        gap_btn.click()
        expect(self.rows.nth(0)).to_contain_text("Near")

        # Has QM preset filters out rows without QM data (Broken).
        self.studio.locator("#preset-has-qm").click()
        expect(self.studio.locator("#preset-has-qm")).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(4)

        # Clicking #clear-qm shows confirmation; Cancel leaves QM columns and axes untouched.
        dialogs = []
        decision = {"accept": False}

        def on_dialog(dialog):
            dialogs.append(dialog.message)
            if decision["accept"]:
                dialog.accept()
            else:
                dialog.dismiss()

        self.page.on("dialog", on_dialog)
        expect(self.studio.locator("#axis-y")).to_have_value("qm_gap")
        self.studio.locator("#clear-qm").click()
        self.assertEqual(len(dialogs), 1)
        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("th.qcol").first).to_be_visible()
        expect(self.studio.locator("#axis-y")).to_have_value("qm_gap")

        # Confirming #clear-qm hides QM columns, clears Has QM, and resets QM sort to index order.
        decision["accept"] = True
        self.studio.locator("#clear-qm").click()
        self.assertEqual(len(dialogs), 2)
        expect(self.studio.locator("#studio")).not_to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("th.qcol").first).to_be_hidden()
        expect(gap_btn).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(5)
        expect(self.rows.nth(0)).to_contain_text("Seed")
        expect(self.studio.locator("#undo")).to_be_enabled()

        # Undoing restores all QM columns, values, Has QM preset, sort order, and #axis-y.
        self.studio.locator("#undo").click()
        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("th.qcol").first).to_be_visible()
        expect(self.studio.locator("#axis-y")).to_have_value("qm_gap")
        expect(self.studio.locator("#preset-has-qm")).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(4)
        expect(self.rows.filter(has_text="Ring").locator("td.qcol").nth(0)).to_have_text("6.25")
        expect(self.studio.locator("#redo")).to_be_enabled()

        # Redoing clears QM columns again.
        self.studio.locator("#redo").click()
        expect(self.studio.locator("#studio")).not_to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.rows).to_have_count(5)

    def test_scaffold_search_pivots_presets_and_wavelens_eligibility_hints(self):
        # Load a richer batch exercising scaffolds, drug-like filters, and all WaveLens client-side rules.
        self.analyze_hook = lambda req: {
            "rows": [
                {
                    "index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "valid": True,
                    "canonical": "CC(=O)Oc1ccccc1C(=O)O", "formula": "C9H8O4", "inchi": "InChI=1",
                    "inchikey": "KEY0", "charge": 0, "mw": 180.16, "exact_mass": 180.04, "logp": 1.19,
                    "tpsa": 63.6, "hbd": 1, "hba": 3, "rotors": 2, "fsp3": 0.11, "heavy_atoms": 13,
                    "scaffold": "c1ccccc1", "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                    "qed": 0.55, "similarity": None, "bits": [1, 2], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
                {
                    "index": 1, "name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "valid": True,
                    "canonical": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "formula": "C13H18O2", "inchi": "InChI=2",
                    "inchikey": "KEY1", "charge": 0, "mw": 206.28, "exact_mass": 206.13, "logp": 3.97,
                    "tpsa": 37.3, "hbd": 1, "hba": 1, "rotors": 4, "fsp3": 0.46, "heavy_atoms": 15,
                    "scaffold": "c1ccccc1", "unspecified_stereo": 1, "alerts": [], "lipinski_violations": 0,
                    "qed": 0.82, "similarity": None, "bits": [1, 3], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
                {
                    "index": 2, "name": "Bromide", "smiles": "Brc1ccncc1", "valid": True,
                    "canonical": "Brc1ccncc1", "formula": "C5H4BrN", "inchi": "InChI=3",
                    "inchikey": "KEY2", "charge": 0, "mw": 157.99, "exact_mass": 156.95, "logp": 1.5,
                    "tpsa": 12.9, "hbd": 0, "hba": 1, "rotors": 0, "fsp3": 0.0, "heavy_atoms": 7,
                    "scaffold": "c1ccncc1", "unspecified_stereo": 0, "alerts": ["pains_a"], "lipinski_violations": 0,
                    "qed": 0.62, "similarity": None, "bits": [4, 5], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
                {
                    "index": 3, "name": "BigAlkane", "smiles": "C" * 16, "valid": True,
                    "canonical": "C" * 16, "formula": "C16H34", "inchi": "InChI=4",
                    "inchikey": "KEY3", "charge": 0, "mw": 226.44, "exact_mass": 226.26, "logp": 6.5,
                    "tpsa": 0.0, "hbd": 0, "hba": 0, "rotors": 13, "fsp3": 1.0, "heavy_atoms": 16,
                    "scaffold": "", "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 1,
                    "qed": 0.35, "similarity": None, "bits": [6, 7], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
                {
                    "index": 4, "name": "SaltIon", "smiles": "[Na+].[Cl-]", "valid": True,
                    "canonical": "[Cl-].[Na+]", "formula": "ClNa", "inchi": "InChI=5",
                    "inchikey": "KEY4", "charge": 0, "mw": 58.44, "exact_mass": 57.95, "logp": -1.0,
                    "tpsa": 0.0, "hbd": 0, "hba": 0, "rotors": 0, "fsp3": 0.0, "heavy_atoms": 2,
                    "scaffold": "", "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                    "qed": 0.30, "similarity": None, "bits": [8, 9], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
            ]
        }
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O" },
                    { name: "Ibuprofen", smiles: "CC(C)Cc1ccc(C(C)C(=O)O)cc1" },
                    { name: "Bromide", smiles: "Brc1ccncc1" },
                    { name: "BigAlkane", smiles: "CCCCCCCCCCCCCCCC" },
                    { name: "SaltIon", smiles: "[Na+].[Cl-]" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(5)

        # Notes column surfaces QM? tag for ineligible rows (Ibuprofen stereo, Bromide Br, BigAlkane 50 atoms, SaltIon salt).
        expect(self.rows.filter(has_text="Aspirin").locator("td").last).to_have_text("")
        expect(self.rows.filter(has_text="Ibuprofen").locator("td").last).to_contain_text("QM?")
        expect(self.rows.filter(has_text="Bromide").locator("td").last).to_contain_text("QM?")
        expect(self.rows.filter(has_text="BigAlkane").locator("td").last).to_contain_text("QM?")
        expect(self.rows.filter(has_text="SaltIon").locator("td").last).to_contain_text("QM?")

        # Selecting ineligible rows shows warning in #quantum-hint and #quantum-batch tooltip without disabling it.
        self.rows.filter(has_text="Aspirin").locator("input[type=checkbox]").check()
        expect(self.studio.locator("#quantum-hint")).to_be_hidden()
        self.rows.filter(has_text="Ibuprofen").locator("input[type=checkbox]").check()
        expect(self.studio.locator("#quantum-hint")).to_be_visible()
        expect(self.studio.locator("#quantum-hint")).to_contain_text("1 row may fail WaveLens preflight")
        expect(self.studio.locator("#quantum-batch")).to_be_enabled()
        expect(self.studio.locator("#quantum-batch")).to_have_attribute("title", re.compile(r"1 row may fail WaveLens preflight"))

        # Search by Murcko scaffold in #find.
        self.studio.locator("#find").fill("c1ccncc1")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("Bromide")
        self.studio.locator("#find").clear()
        expect(self.rows).to_have_count(5)

        # Filter scaffold and Match SMARTS pivot buttons on the active molecule's Murcko scaffold row.
        self.rows.filter(has_text="Aspirin").click()
        filter_scaffold = self.studio.locator("#strings").get_by_role("button", name="Filter scaffold", exact=True)
        match_smarts = self.studio.locator("#strings").get_by_role("button", name="Match SMARTS", exact=True)
        filter_scaffold.click()
        expect(self.rows).to_have_count(2)
        expect(self.studio.locator("#caption")).to_contain_text("Scaffold c1ccccc1")

        # Clicking #clear resets scaffold filter and presets.
        self.studio.locator("#clear").click()
        expect(self.rows).to_have_count(5)
        expect(self.studio.locator("#caption")).not_to_contain_text("Scaffold ")

        # Match SMARTS calls /api/studio/match with the active row's Murcko scaffold.
        self.matches.clear()
        match_smarts.click()
        expect(self.studio.locator("#smarts")).to_have_value("c1ccccc1")
        self.assertEqual(len(self.matches), 1)
        self.assertEqual(self.matches[0]["smarts"], "c1ccccc1")
        self.studio.locator("#clear").click()

        # Drug-like preset sets Unique, 0 Ro5, No PAINS, QED >= 0.5 -> Aspirin + Ibuprofen.
        self.studio.locator("#preset-druglike").click()
        expect(self.studio.locator("#preset-druglike")).to_have_attribute("aria-pressed", "true")
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(self.studio.locator("#passes")).to_be_checked()
        expect(self.studio.locator("#clean")).to_be_checked()
        expect(self.studio.locator("#qed")).to_have_value("0.5")
        expect(self.rows).to_have_count(2)

        # Combining with WaveLens-ready narrows to Aspirin only.
        self.studio.locator("#preset-wavelens").click()
        expect(self.studio.locator("#preset-wavelens")).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("Aspirin")

        # Reset clears all presets.
        self.studio.locator("#clear").click()
        expect(self.studio.locator("#preset-druglike")).to_have_attribute("aria-pressed", "false")
        expect(self.studio.locator("#preset-wavelens")).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(5)

    def test_qm_table_preserves_horizontal_scroll_and_sticky_header_at_800px(self):
        self.page.set_viewport_size({"width": 800, "height": 900})
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "CCO", qm_gap: 5.42, qm_homo: -6.78, qm_lumo: -1.36, qm_source: "PBE0 / 6-31g*" },
                ],
            }, location.origin);
        }""")
        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        metrics = self.studio.locator(".grid-scroll").evaluate("""el => {
            const th = el.querySelector("th");
            const style = getComputedStyle(th);
            return {
                overflowX: getComputedStyle(el).overflowX,
                scrollPaddingTop: parseFloat(getComputedStyle(el).scrollPaddingTop),
                thHeight: th.getBoundingClientRect().height,
                clientWidth: el.clientWidth,
                scrollWidth: el.scrollWidth,
                thPosition: style.position,
                thTop: style.top,
            };
        }""")
        self.assertEqual(metrics["overflowX"], "auto")
        self.assertEqual(metrics["scrollPaddingTop"], 44.0)
        self.assertGreaterEqual(metrics["scrollPaddingTop"], metrics["thHeight"])
        self.assertEqual(metrics["thPosition"], "sticky")
        self.assertEqual(metrics["thTop"], "0px")
        self.assertGreaterEqual(metrics["scrollWidth"], metrics["clientWidth"])


    def test_dedup_replace_handoff_default_and_target_mode_switching(self):
        # Originating panel (encode) defaults to Replace mode.
        expect(self.studio.locator("#target")).to_have_value("encode")
        expect(self.studio.locator("#send-mode")).to_have_value("replace")
        expect(self.studio.locator("#send")).to_have_text("Replace panel")

        # Switching to a different panel defaults to Append; switching back restores Replace.
        self.studio.locator("#target").select_option("pred")
        expect(self.studio.locator("#send-mode")).to_have_value("append")
        expect(self.studio.locator("#send")).to_have_text("Append selected")
        self.studio.locator("#target").select_option("encode")
        expect(self.studio.locator("#send-mode")).to_have_value("replace")
        expect(self.studio.locator("#send")).to_have_text("Replace panel")

        # Deduplicate and replace originating Encode panel with zero _2 duplicates.
        self.studio.locator("#unique").check()
        self.studio.locator("#all").check()
        expect(self.studio.locator("#rows input:checked")).to_have_count(3)
        self.studio.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        self.assertEqual(
            self.draft.input_value().splitlines(),
            ["Seed,CCO", "Near,CCN", "Ring,c1ccccc1"],
        )

    def test_unsaved_changes_exit_guards_close_escape_and_beforeunload(self):
        dialogs = []
        decision = {"accept": False}

        def on_dialog(dialog):
            dialogs.append(dialog.message)
            if decision["accept"]:
                dialog.accept()
            else:
                dialog.dismiss()

        self.page.on("dialog", on_dialog)

        # Make an unsaved change via inline rename.
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("SeedRenamed")
        self.studio.locator("#rename-save").click()
        expect(self.studio.locator("#name")).to_have_text("SeedRenamed")

        # Clicking #close prompts; dismissing keeps Studio open.
        self.studio.locator("#close").click()
        self.assertEqual(len(dialogs), 1)
        expect(self.page.locator("#studio-shell")).to_be_visible()

        # Pressing Escape while focus is inside Studio iframe prompts; dismissing keeps Studio open.
        self.studio.locator("#draw").focus()
        self.page.keyboard.press("Escape")
        self.assertEqual(len(dialogs), 2)
        expect(self.page.locator("#studio-shell")).to_be_visible()

        # Dispatching cancel directly on #studio-shell also prompts and respects dismiss/accept.
        cancelled = self.page.evaluate("""() => {
            const dlg = document.getElementById("studio-shell");
            const ev = new Event("cancel", { cancelable: true });
            dlg.dispatchEvent(ev);
            return ev.defaultPrevented;
        }""")
        self.assertTrue(cancelled)
        self.assertEqual(len(dialogs), 3)
        expect(self.page.locator("#studio-shell")).to_be_visible()

        # Accepting confirmation closes Studio.
        decision["accept"] = True
        self.studio.locator("#close").click()
        self.assertEqual(len(dialogs), 4)
        expect(self.page.locator("#studio-shell")).to_be_hidden()

        # Standalone Studio registers a beforeunload guard when dirty.
        self.page.goto("http://workbench.test/static/studio.html?lang=en")
        self.page.locator("#input").click()
        self.page.locator("#lines").fill("Ethanol,CCO")
        self.page.locator("#load-input").click()
        expect(self.page.locator("#rows tr")).to_have_count(1)
        prevented_dirty = self.page.evaluate("""() => {
            const ev = new Event("beforeunload", { cancelable: true });
            window.dispatchEvent(ev);
            return ev.defaultPrevented;
        }""")
        self.assertTrue(prevented_dirty)

        # Undoing back to clean clears the beforeunload guard.
        self.page.locator("#undo").click()
        prevented_clean = self.page.evaluate("""() => {
            const ev = new Event("beforeunload", { cancelable: true });
            window.dispatchEvent(ev);
            return ev.defaultPrevented;
        }""")
        self.assertFalse(prevented_clean)

    def test_filters_preserve_hidden_selections_and_scope_select_all(self):
        # Pick Seed, then filter to Ring.
        self.rows.filter(has_text="Seed").get_by_role("checkbox").check()
        self.studio.locator("#find").fill("Ring")
        expect(self.rows).to_have_count(1)
        expect(self.studio.locator("#selected")).to_have_text("Selected 1 (0 / 1 visible)")

        # Checking #all selects visible Ring without losing hidden Seed.
        self.studio.locator("#all").check()
        expect(self.studio.locator("#selected")).to_have_text("Selected 2 (1 / 1 visible)")

        # Clearing #find keeps both Seed and Ring checked.
        self.studio.locator("#find").clear()
        expect(self.rows).to_have_count(5)
        expect(self.rows.filter(has_text="Seed").get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="Ring").get_by_role("checkbox")).to_be_checked()

        # Also check Repeat, hide it via #unique, and verify handoff includes all 3 picked rows.
        self.rows.filter(has_text="Repeat").get_by_role("checkbox").check()
        self.studio.locator("#unique").check()
        expect(self.rows.filter(has_text="Repeat")).to_have_count(0)
        expect(self.studio.locator("#selected")).to_have_text("Selected 3 (2 / 3 visible)")

        # Unchecking #unique keeps Repeat checked.
        self.studio.locator("#unique").uncheck()
        expect(self.rows.filter(has_text="Repeat").get_by_role("checkbox")).to_be_checked()

        # Filter to Ring only and send in Replace mode -> all 3 picked rows are handed off.
        self.studio.locator("#find").fill("Ring")
        expect(self.rows).to_have_count(1)
        self.studio.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        self.assertEqual(
            self.draft.input_value().splitlines(),
            ["Seed,CCO", "Repeat,OCC", "Ring,c1ccccc1"],
        )

    def test_draw_with_custom_name_inline_rename_delete_invalid_and_undo(self):
        expect(self.studio.locator("#undo")).to_be_disabled()

        # 1. Draw a new sketch with a custom name in StudioViewer.draw.
        self.studio.locator("#draw").click()
        dialog = self.studio.locator("#sv-draw")
        name_box = dialog.get_by_role("textbox", name="Molecule name", exact=True)
        smiles_box = dialog.get_by_role("textbox", name="SMILES", exact=True)
        expect(smiles_box).to_be_enabled(timeout=15000)
        name_box.fill("CustomEthanol")
        smiles_box.fill("CCO")
        smiles_box.press("Enter")
        apply_btn = dialog.get_by_role("button", name="Use structure")
        expect(apply_btn).to_be_enabled()
        apply_btn.click()
        expect(self.rows).to_have_count(6)
        expect(self.studio.locator("#name")).to_have_text("CustomEthanol")
        expect(self.studio.locator("#undo")).to_be_enabled()

        # 2. Inline rename in the detail pane.
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("CuratedEthanol")
        self.studio.locator("#rename-save").click()
        expect(self.studio.locator("#name")).to_have_text("CuratedEthanol")
        expect(self.rows.filter(has_text="CuratedEthanol")).to_have_count(1)

        # 3. Delete the invalid row (Broken).
        self.rows.filter(has_text="Broken").click()
        expect(self.studio.locator("#name")).to_have_text("Broken")
        expect(self.studio.locator("#delete-row")).to_be_enabled()
        self.studio.locator("#delete-row").click()
        expect(self.rows).to_have_count(5)
        expect(self.rows.filter(has_text="Broken")).to_have_count(0)

        # 4. Undo restores Broken, then restores CustomEthanol, then restores original 5-row batch.
        self.studio.locator("#undo").click()
        expect(self.rows).to_have_count(6)
        expect(self.rows.filter(has_text="Broken")).to_have_count(1)

        self.studio.locator("#undo").click()
        expect(self.rows.filter(has_text="CustomEthanol")).to_have_count(1)
        expect(self.rows.filter(has_text="CuratedEthanol")).to_have_count(0)

        self.studio.locator("#undo").click()
        expect(self.rows).to_have_count(5)
        expect(self.rows.filter(has_text="CustomEthanol")).to_have_count(0)
        expect(self.studio.locator("#undo")).to_be_disabled()

    def test_busy_state_disables_toolbar_detail_and_footer_buttons(self):
        # Select a row so footer buttons (#send, #download, #none) are enabled before busy starts.
        self.rows.filter(has_text="Seed").get_by_role("checkbox").check()
        expect(self.studio.locator("#send")).to_be_enabled()

        # 1. Hold /api/studio/analyze during paste import.
        held_analyze = []

        def hold_analyze(route, payload):
            held_analyze.append((route, payload))

        self.analyze_route_hook = hold_analyze
        self.studio.locator("#input").click()
        self.studio.locator("#lines").fill("Acetone,CC(=O)C")
        self.studio.locator("#load-input").click()

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        for btn_id in ("draw", "input", "catalog", "library", "demo", "edit", "rename", "delete-row", "pick", "send", "download", "none", "load-input"):
            expect(self.studio.locator(f"#{btn_id}")).to_be_disabled()

        route, payload = held_analyze.pop()
        self.analyze_route_hook = None
        route.fulfill(json=analysis_fixture(payload))

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.rows).to_have_count(6)
        for btn_id in ("draw", "input", "catalog", "library", "demo", "edit", "rename", "delete-row", "pick", "undo"):
            expect(self.studio.locator(f"#{btn_id}")).to_be_enabled()

        # 2. Hold /api/studio/lookup during database search.
        held_lookup = []

        def hold_lookup(route, payload):
            held_lookup.append((route, payload))

        self.lookup_hook = hold_lookup
        self.studio.locator("#catalog").click()
        self.studio.locator("#keyword").fill("CHEMBL25")
        self.studio.locator("#lookup-form button").click()

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        expect(self.studio.locator("#draw")).to_be_disabled()
        expect(self.studio.locator("#lookup-form button")).to_be_disabled()
        expect(self.studio.locator("#dismiss")).to_be_enabled()

        l_route, _ = held_lookup.pop()
        self.lookup_hook = None
        l_route.fulfill(json={"molecules": self.lookup_hits})

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#lookup-form button")).to_be_enabled()
        expect(self.studio.locator("#draw")).to_be_enabled()
        self.studio.locator("#dismiss").click()
        # Accept discard confirmation? Wait: undo stack / dirty is true from Acetone import; test ends cleanly.

    def test_standalone_studio_preserves_localized_document_title_after_dom_content_loaded(self):
        # Main Workbench page declares <title data-i18n="app.title"> and keeps localized Workbench titles.
        self.assertEqual(self.page.title(), "ZAO Molecular Workbench")
        self.page.evaluate('() => window.ZAO_I18N.setLang("zh", false)')
        self.assertEqual(self.page.title(), "ZAO 分子工作台")

        # Standalone Studio in English keeps its descriptive title after DOMContentLoaded and setLang().
        self.page.goto("http://workbench.test/static/studio.html?lang=en", wait_until="load")
        expect(self.page.locator("header h1")).to_have_text("Molecular Studio")
        self.assertEqual(self.page.title(), "ZAO · Molecular Studio")
        self.page.evaluate('() => window.ZAO_I18N.setLang("zh", false)')
        self.assertEqual(self.page.title(), "ZAO · Molecular Studio")

        # Standalone Studio in Chinese keeps its descriptive title after DOMContentLoaded and setLang().
        self.page.goto("http://workbench.test/static/studio.html?lang=zh", wait_until="load")
        expect(self.page.locator("header h1")).to_have_text("分子工作室")
        self.assertEqual(self.page.title(), "ZAO · 分子工作室")
        self.page.evaluate('() => window.ZAO_I18N.setLang("en", false)')
        self.assertEqual(self.page.title(), "ZAO · 分子工作室")


    def test_edit_draw_and_import_preserve_filters_sort_and_picked_with_hidden_reset_note(self):
        # Activate Unique filter, sort by MW descending, and pick Ring + Near.
        self.studio.locator("#unique").check()
        mw_sort = self.studio.locator('th button[data-sort="mw"]')
        mw_sort.click()
        expect(mw_sort).to_have_attribute("aria-pressed", "true")
        self.rows.filter(has_text="Ring").get_by_role("checkbox").check()
        self.rows.filter(has_text="Near").get_by_role("checkbox").check()
        expect(self.studio.locator("#selected")).to_contain_text("Selected 2")

        # 1. Edit active molecule (Ring) via sketch(true) -> filters, sort, and picked stay intact.
        self.rows.filter(has_text="Ring").click()
        self.studio.locator("#edit").click()
        dialog = self.studio.locator("#sv-draw")
        smiles_box = dialog.get_by_role("textbox", name="SMILES", exact=True)
        expect(smiles_box).to_be_enabled(timeout=15000)
        smiles_box.fill("c1ccncc1")
        smiles_box.press("Enter")
        apply_btn = dialog.get_by_role("button", name="Use structure")
        expect(apply_btn).to_be_enabled()
        apply_btn.click()
        expect(dialog).to_have_count(0)
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(mw_sort).to_have_attribute("aria-pressed", "true")
        expect(self.rows.filter(has_text="Ring").get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="Near").get_by_role("checkbox")).to_be_checked()

        # 2. Import via #load-input while #find filter is active -> filters & picked stay intact,
        # and hidden imported molecule shows status note with quick Reset filters button.
        self.studio.locator("#find").fill("Ring")
        expect(self.rows).to_have_count(1)
        self.studio.locator("#input").click()
        self.studio.locator("#lines").fill("Acetone,CC(=O)C")
        self.studio.locator("#load-input").click()
        expect(self.studio.locator("#source")).to_be_hidden()
        expect(self.studio.locator("#find")).to_have_value("Ring")
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(mw_sort).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.studio.locator("#selected")).to_contain_text("Selected 2")
        expect(self.studio.locator("#status")).to_contain_text("hidden by current filters")
        reset_btn = self.studio.locator("#status button.status-action")
        expect(reset_btn).to_be_visible()

        # 3. Draw a new molecule via sketch(false) -> preserves filters, sort, and picked.
        self.studio.locator("#draw").click()
        dialog = self.studio.locator("#sv-draw")
        name_box = dialog.get_by_role("textbox", name="Molecule name", exact=True)
        smiles_box = dialog.get_by_role("textbox", name="SMILES", exact=True)
        expect(smiles_box).to_be_enabled(timeout=15000)
        name_box.fill("Methanol")
        smiles_box.fill("CO")
        smiles_box.press("Enter")
        apply_btn = dialog.get_by_role("button", name="Use structure")
        expect(apply_btn).to_be_enabled()
        apply_btn.click()
        expect(dialog).to_have_count(0)
        expect(self.studio.locator("#find")).to_have_value("Ring")
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(mw_sort).to_have_attribute("aria-pressed", "true")
        expect(self.studio.locator("#selected")).to_contain_text("Selected 2")

        # Clicking the inline Reset filters button clears filters and reveals all 7 rows.
        self.studio.locator("#status button.status-action").click()
        expect(self.studio.locator("#find")).to_have_value("")
        expect(self.rows).to_have_count(7)
        expect(self.rows.filter(has_text="Acetone")).to_have_count(1)
        expect(self.rows.filter(has_text="Methanol")).to_have_count(1)

    def test_batch_cleanup_remove_invalid_duplicates_and_selected_with_undo_redo(self):
        remove_invalid = self.studio.locator("#remove-invalid")
        remove_dups = self.studio.locator("#remove-duplicates")
        delete_selected = self.studio.locator("#delete-selected")

        expect(remove_invalid).to_be_enabled()
        expect(remove_dups).to_be_enabled()
        expect(delete_selected).to_be_disabled()
        expect(self.studio.locator("#caption")).to_contain_text("Invalid 1")
        expect(self.studio.locator("#caption")).to_contain_text("Duplicates 1")

        # 1. Remove invalid via keyboard Enter -> disables #remove-invalid without dropping focus to BODY.
        remove_invalid.focus()
        remove_invalid.press("Enter")
        expect(self.rows).to_have_count(4)
        expect(self.rows.filter(has_text="Broken")).to_have_count(0)
        expect(remove_invalid).to_be_disabled()
        expect(self.studio.locator("#caption")).to_contain_text("Invalid 0")
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 2. Remove duplicates in one click.
        remove_dups.click()
        expect(self.rows).to_have_count(3)
        expect(self.rows.filter(has_text="Repeat")).to_have_count(0)
        expect(remove_dups).to_be_disabled()
        expect(self.studio.locator("#caption")).to_contain_text("Duplicates 0")

        # 3. Select Seed and Ring, then Delete selected -> leaves only Near, remaps ref and active.
        self.rows.filter(has_text="Seed").get_by_role("checkbox").check()
        self.rows.filter(has_text="Ring").get_by_role("checkbox").check()
        expect(delete_selected).to_be_enabled()
        delete_selected.click()
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("◆ Near")
        expect(delete_selected).to_be_disabled()
        expect(self.studio.locator("#selected")).to_have_text("Selected 0 / 1")

        # 4. Undo 3 times restores exact prior states step-by-step.
        self.studio.locator("#undo").click()
        expect(self.rows).to_have_count(3)
        expect(self.studio.locator("#selected")).to_have_text("Selected 2 / 3")
        expect(self.studio.locator("#redo")).to_be_enabled()

        self.studio.locator("#undo").click()
        expect(self.rows).to_have_count(4)
        expect(self.rows.filter(has_text="Repeat")).to_have_count(1)

        self.studio.locator("#undo").click()
        expect(self.rows).to_have_count(5)
        expect(self.rows.filter(has_text="Broken")).to_have_count(1)
        expect(self.studio.locator("#undo")).to_be_disabled()

        # 5. Redo 3 times re-applies all three batch cleanups.
        self.studio.locator("#redo").click()
        expect(self.rows).to_have_count(4)
        self.studio.locator("#redo").click()
        expect(self.rows).to_have_count(3)
        self.studio.locator("#redo").click()
        expect(self.rows).to_have_count(1)
        expect(self.studio.locator("#redo")).to_be_disabled()

        # 6. Undo once, then make a new mutation (inline rename) -> clears redoStack.
        self.studio.locator("#undo").click()
        expect(self.studio.locator("#redo")).to_be_enabled()
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("SeedV2")
        self.studio.locator("#rename-save").click()
        expect(self.studio.locator("#redo")).to_be_disabled()

    def test_undo_redo_shortcuts_restore_filter_preset_scaffold_sort_and_ignore_inputs(self):
        # Enrich rows with scaffolds so we can test scaffold filter snapshot restoration too.
        self.analyze_hook = lambda req: {
            "rows": [
                {
                    **row,
                    "scaffold": "c1ccccc1" if row["name"] in ("Seed", "Ring") else "",
                }
                for row in analysis_fixture(req)["rows"]
            ]
        }
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "Seed", smiles: "CCO" },
                    { name: "Repeat", smiles: "OCC" },
                    { name: "Near", smiles: "CCN" },
                    { name: "Ring", smiles: "c1ccccc1" },
                    { name: "Broken", smiles: "BAD" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(5)

        # Configure filters, preset, scaffold filter, and sort order.
        self.studio.locator("#unique").check()
        self.studio.locator("#preset-wavelens").click()
        self.studio.locator("#strings").get_by_role("button", name="Filter scaffold", exact=True).click()
        mw_sort = self.studio.locator('th button[data-sort="mw"]')
        mw_sort.click()
        expect(self.rows).to_have_count(2)
        expect(self.studio.locator("#caption")).to_contain_text("Scaffold c1ccccc1")

        # Rename active row (Seed) (pushes snapshot with all filters, preset, scaffold, sort).
        expect(self.studio.locator("#name")).to_have_text("Seed")
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("SeedRenamed")
        self.studio.locator("#rename-save").click()
        expect(self.studio.locator("#name")).to_have_text("SeedRenamed")

        # Change filters and sort after the mutation.
        self.studio.locator("#clear").click()
        expect(self.rows).to_have_count(5)
        expect(self.studio.locator("#unique")).not_to_be_checked()
        expect(self.studio.locator("#preset-wavelens")).to_have_attribute("aria-pressed", "false")

        # Pressing Ctrl+Z inside #find input must NOT trigger Studio undo.
        find_input = self.studio.locator("#find")
        find_input.focus()
        self.page.keyboard.press("Control+z")
        expect(self.rows).to_have_count(5)
        expect(self.studio.locator("#undo")).to_be_enabled()

        # Pressing Ctrl+Z while a <dialog> is open must NOT trigger Studio undo.
        self.studio.locator("#input").click()
        expect(self.studio.locator("#source")).to_be_visible()
        self.studio.locator("#dismiss").focus()
        self.page.keyboard.press("Control+z")
        expect(self.studio.locator("#undo")).to_be_enabled()
        self.studio.locator("#dismiss").click()
        expect(self.studio.locator("#source")).to_be_hidden()

        # Focus a non-input control and press Ctrl+Z -> restores name AND filter/preset/scaffold/sort!
        self.studio.locator("#draw").focus()
        self.page.keyboard.press("Control+z")
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(self.studio.locator("#preset-wavelens")).to_have_attribute("aria-pressed", "true")
        expect(self.studio.locator("#caption")).to_contain_text("Scaffold c1ccccc1")
        expect(mw_sort).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(2)
        expect(self.studio.locator("#name")).to_have_text("Seed")

        # Press Ctrl+Shift+Z -> redoes rename and restores cleared filters from before undo.
        self.page.keyboard.press("Control+Shift+Z")
        expect(self.rows).to_have_count(5)
        expect(self.studio.locator("#unique")).not_to_be_checked()
        expect(self.rows.filter(has_text="SeedRenamed")).to_have_count(1)

        # Undo again, then test Ctrl+Y for redo.
        self.page.keyboard.press("Control+z")
        expect(self.rows).to_have_count(2)
        self.page.keyboard.press("Control+y")
        expect(self.rows).to_have_count(5)
        expect(self.rows.filter(has_text="SeedRenamed")).to_have_count(1)

    def test_wavelens_quantum_hint_deselect_ineligible_and_trim_to_12(self):
        # Load 15 valid molecules: 13 eligible + 2 ineligible (unspecified stereo & unsupported Br).
        def fifteen_rows(req):
            rows = []
            for i, item in enumerate(req["molecules"]):
                is_stereo = i == 1
                is_br = i == 2
                rows.append({
                    **item,
                    "index": i,
                    "valid": True,
                    "canonical": item["smiles"],
                    "formula": "C5H4BrN" if is_br else "C2H6O",
                    "inchi": "",
                    "inchikey": f"K{i}",
                    "charge": 0,
                    "mw": 46 + i,
                    "exact_mass": 46 + i,
                    "logp": 0.5 + i * 0.1,
                    "tpsa": 20,
                    "hbd": 1,
                    "hba": 1,
                    "rotors": 0,
                    "fsp3": 1,
                    "heavy_atoms": 3,
                    "scaffold": "",
                    "unspecified_stereo": 1 if is_stereo else 0,
                    "alerts": [],
                    "lipinski_violations": 0,
                    "qed": 0.6,
                    "similarity": None,
                    "bits": [i + 1],
                    "duplicate_of": None,
                    "match": None,
                    "matched_atoms": [],
                    "svg": "",
                })
            return {"rows": rows}

        self.analyze_hook = fifteen_rows
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            const molecules = Array.from({ length: 15 }, (_, i) => ({
                name: i === 1 ? "ChiralBad" : i === 2 ? "BromoBad" : `Clean_${i + 1}`,
                smiles: i === 2 ? "Brc1ccncc1" : "C".repeat(i + 1) + "O",
            }));
            frame.contentWindow.postMessage({ kind: "studio-batch", molecules }, location.origin);
        }""")
        expect(self.rows).to_have_count(15)

        # 1. Select 1 eligible + 2 ineligible -> Deselect ineligible removes only the 2 failing rows.
        self.rows.filter(has_text="Clean_1").first.get_by_role("checkbox").check()
        self.rows.filter(has_text="ChiralBad").get_by_role("checkbox").check()
        self.rows.filter(has_text="BromoBad").get_by_role("checkbox").check()
        hint = self.studio.locator("#quantum-hint")
        expect(hint).to_be_visible()
        deselect_btn = self.studio.locator("#deselect-ineligible")
        expect(deselect_btn).to_be_visible()
        expect(self.studio.locator("#trim-wavelens")).to_have_count(0)

        deselect_btn.focus()
        deselect_btn.press("Enter")
        expect(hint).to_be_hidden()
        expect(self.studio.locator("#selected")).to_have_text("Selected 1 / 15")
        expect(self.rows.filter(has_text="Clean_1").first.get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="ChiralBad").get_by_role("checkbox")).not_to_be_checked()
        expect(self.rows.filter(has_text="BromoBad").get_by_role("checkbox")).not_to_be_checked()
        expect(self.studio.locator("#quantum-batch")).to_be_enabled()
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 2. Select all 15 rows -> #quantum-batch disabled, both Deselect ineligible & Trim to 12 shown.
        self.studio.locator("#all").check()
        expect(self.studio.locator("#selected")).to_have_text("Selected 15 / 15")
        expect(self.studio.locator("#quantum-batch")).to_be_disabled()
        expect(hint).to_be_visible()
        expect(self.studio.locator("#deselect-ineligible")).to_be_visible()
        trim_btn = self.studio.locator("#trim-wavelens")
        expect(trim_btn).to_be_visible()

        # Clicking Trim to 12 trims selection to 12 eligible rows and enables #quantum-batch.
        trim_btn.focus()
        trim_btn.press("Enter")
        expect(self.studio.locator("#selected")).to_have_text("Selected 12 / 15")
        expect(hint).to_be_hidden()
        expect(self.studio.locator("#quantum-batch")).to_be_enabled()
        expect(self.rows.filter(has_text="ChiralBad").get_by_role("checkbox")).not_to_be_checked()
        expect(self.rows.filter(has_text="BromoBad").get_by_role("checkbox")).not_to_be_checked()
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

    def test_clear_qm_and_scaffold_buttons_preserve_keyboard_focus(self):
        # 1. Clearing QM columns via keyboard on #clear-qm moves focus to #axis-y (never BODY).
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "CCO", qm_gap: 5.42, qm_homo: -6.78, qm_lumo: -1.36, qm_source: "PBE0 / 6-31g*" },
                ],
            }, location.origin);
        }""")
        clear_qm = self.studio.locator("#clear-qm")
        expect(clear_qm).to_be_visible()
        clear_qm.focus()
        self.page.once("dialog", lambda dialog: dialog.accept())
        clear_qm.press("Enter")
        expect(clear_qm).to_be_hidden()
        expect(self.studio.locator("#axis-y")).to_be_focused()
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")

        # 2. Load a batch with Murcko scaffolds + an acyclic row to verify #strings rebuild focus preservation.
        self.analyze_hook = lambda req: {
            "rows": [
                {
                    "index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "valid": True,
                    "canonical": "CC(=O)Oc1ccccc1C(=O)O", "formula": "C9H8O4", "inchi": "InChI=1",
                    "inchikey": "KEY0", "charge": 0, "mw": 180.16, "exact_mass": 180.04, "logp": 1.31,
                    "tpsa": 63.6, "hbd": 1, "hba": 4, "rotors": 3, "fsp3": 0.11, "heavy_atoms": 13,
                    "scaffold": "c1ccccc1", "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                    "qed": 0.55, "similarity": None, "bits": [0, 1], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
                {
                    "index": 1, "name": "Ethanol", "smiles": "CCO", "valid": True,
                    "canonical": "CCO", "formula": "C2H6O", "inchi": "InChI=2",
                    "inchikey": "KEY1", "charge": 0, "mw": 46.07, "exact_mass": 46.04, "logp": -0.31,
                    "tpsa": 20.2, "hbd": 1, "hba": 1, "rotors": 0, "fsp3": 1.0, "heavy_atoms": 3,
                    "scaffold": "", "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                    "qed": 0.40, "similarity": None, "bits": [2, 3], "duplicate_of": None,
                    "match": None, "matched_atoms": [], "svg": "",
                },
            ]
        }
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O" },
                    { name: "Ethanol", smiles: "CCO" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(2)

        # Filter scaffold toggles synchronously and keeps focus on the rebuilt Filter scaffold button.
        filter_btn = self.studio.locator('#strings [data-string-action="scaffold-filter"]')
        expect(filter_btn).to_be_visible()
        filter_btn.focus()
        filter_btn.press("Enter")
        expect(self.rows).to_have_count(1)
        expect(filter_btn).to_have_attribute("aria-pressed", "true")
        expect(filter_btn).to_be_focused()

        filter_btn.press("Space")
        expect(self.rows).to_have_count(2)
        expect(filter_btn).to_have_attribute("aria-pressed", "false")
        expect(filter_btn).to_be_focused()

        # Match SMARTS runs async rescan(), keeps focus off BODY during busy, and restores to rebuilt Match SMARTS button.
        held_match = []

        def hold_match(route, payload):
            held_match.append((route, payload))

        self.match_hook = hold_match
        match_btn = self.studio.locator('#strings [data-string-action="scaffold-match"]')
        match_btn.focus()
        match_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        busy_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(busy_tag, "BODY")
        expect(match_btn).to_be_focused()

        route, _ = held_match.pop()
        route.fulfill(json={"rows": [
            {"index": 0, "match": True, "matched_atoms": [0]},
            {"index": 1, "match": False, "matched_atoms": []},
        ]})
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.rows).to_have_count(1)
        expect(match_btn).to_be_focused()

        # If Match SMARTS switches active row to one without a scaffold, focus falls back inside detail (never BODY).
        match_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        route, _ = held_match.pop()
        self.match_hook = None
        route.fulfill(json={"rows": [
            {"index": 0, "match": False, "matched_atoms": []},
            {"index": 1, "match": True, "matched_atoms": [0]},
        ]})
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.rows).to_have_count(1)
        expect(self.studio.locator("#name")).to_have_text("Ethanol")
        expect(match_btn).to_have_count(0)
        fallback_info = self.studio.locator(":root").evaluate("""() => ({
            tag: document.activeElement?.tagName || "",
            inDetail: Boolean(document.activeElement?.closest?.(".detail")),
        })""")
        self.assertNotEqual(fallback_info["tag"], "BODY")
        self.assertTrue(fallback_info["inDetail"])

    def test_async_task_triggers_handoff_and_restore_focus_without_stealing_user_navigation(self):
        self.page.on("dialog", lambda d: d.accept())
        # 1. #demo -> hands off focus during busy, restores to #demo on completion.
        demo_presets = {
            "encode_presets": {
                "classic_drugs": {
                    "items": [
                        {"name": "DemoEthanol", "smiles": "CCO"},
                        {"name": "DemoAmine", "smiles": "CCN"},
                    ]
                }
            }
        }
        held_presets = []
        self.presets_hook = lambda route: held_presets.append(route)
        demo_btn = self.studio.locator("#demo")
        demo_btn.focus()
        demo_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        expect(demo_btn).to_be_disabled()
        busy_active = self.studio.locator(":root").evaluate("() => ({ tag: document.activeElement?.tagName, id: document.activeElement?.id })")
        self.assertNotEqual(busy_active["tag"], "BODY")
        self.assertIn(busy_active["id"], ("btn-theme-toggle", "close"))

        self.assertEqual(len(held_presets), 1)
        held_presets.pop().fulfill(json=demo_presets)
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(demo_btn).to_be_enabled()
        expect(demo_btn).to_be_focused()

        # If user moves focus manually during #demo task, do not steal focus back.
        demo_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        self.studio.locator("#find").focus()
        expect(self.studio.locator("#find")).to_be_focused()
        self.assertEqual(len(held_presets), 1)
        held_presets.pop().fulfill(json=demo_presets)
        self.presets_hook = None
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#find")).to_be_focused()

        # 2. #search button[type="submit"] -> hands off to #smarts during busy, restores on completion.
        held_match = []
        self.match_hook = lambda route, payload: held_match.append((route, payload))
        self.studio.locator("#smarts").fill("[#7]")
        search_btn = self.studio.locator('#search button[type="submit"]')
        search_btn.focus()
        search_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        expect(search_btn).to_be_disabled()
        expect(self.studio.locator("#smarts")).to_be_focused()

        route, payload = held_match.pop()
        route.fulfill(json=match_fixture(payload))
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(search_btn).to_be_enabled()
        expect(search_btn).to_be_focused()

        # Manual focus move during #search submit is preserved.
        search_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        self.studio.locator("#find").focus()
        expect(self.studio.locator("#find")).to_be_focused()
        route, payload = held_match.pop()
        self.match_hook = None
        route.fulfill(json=match_fixture(payload))
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#find")).to_be_focused()

        # 3. #lookup-form button -> hands off to #keyword during busy, restores on completion.
        held_lookup = []
        self.lookup_hook = lambda route, payload: held_lookup.append((route, payload))
        self.studio.locator("#catalog").focus()
        self.studio.locator("#catalog").press("Enter")
        self.studio.locator("#keyword").fill("CHEMBL25")
        lookup_btn = self.studio.locator("#lookup-form button")
        lookup_btn.focus()
        lookup_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        expect(lookup_btn).to_be_disabled()
        expect(self.studio.locator("#keyword")).to_be_focused()

        route, _ = held_lookup.pop()
        route.fulfill(json={"molecules": self.lookup_hits})
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(lookup_btn).to_be_enabled()
        expect(lookup_btn).to_be_focused()

        # Manual focus move during #lookup-form submit is preserved (use a distinct uncached query).
        self.studio.locator("#keyword").fill("CHEMBL113")
        lookup_btn.focus()
        lookup_btn.press("Enter")
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        self.studio.locator("#provider").focus()
        expect(self.studio.locator("#provider")).to_be_focused()
        self.page.wait_for_timeout(700)
        route, _ = held_lookup.pop()
        self.lookup_hook = None
        route.fulfill(json={"molecules": self.lookup_hits})
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#provider")).to_be_focused()

        # Dismissing #source returns focus to #catalog.
        self.studio.locator("#dismiss").click()
        expect(self.studio.locator("#source")).to_be_hidden()
        expect(self.studio.locator("#catalog")).to_be_focused()

    def test_source_dialog_load_input_and_compare_restore_focus_to_enabled_opener(self):
        # 1. #load-input inside #source -> stays off BODY during busy, closes #source after busy resets, focuses #input.
        held_analyze = []
        self.analyze_route_hook = lambda route, payload: held_analyze.append((route, payload))
        input_opener = self.studio.locator("#input")
        input_opener.focus()
        input_opener.press("Enter")
        expect(self.studio.locator("#source")).to_be_visible()
        self.studio.locator("#lines").fill("Acetone,CC(=O)C")
        load_btn = self.studio.locator("#load-input")
        load_btn.focus()
        load_btn.press("Enter")

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        expect(load_btn).to_be_disabled()
        expect(input_opener).to_be_disabled()
        expect(self.studio.locator("#lines")).to_be_focused()

        route, payload = held_analyze.pop()
        self.analyze_route_hook = None
        route.fulfill(json=analysis_fixture(payload))

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#source")).to_be_hidden()
        expect(input_opener).to_be_enabled()
        expect(input_opener).to_be_focused()
        expect(self.studio.locator("#lines")).to_have_value("")

        # 2. #compare inside #source -> closes #source after busy resets and focuses #library.
        self.page.on("dialog", lambda d: d.accept())
        lib_opener = self.studio.locator("#library")
        lib_opener.focus()
        lib_opener.press("Enter")
        expect(self.studio.locator("#source")).to_be_visible()
        expect(self.studio.locator("#library-molecules .library-mol-row")).to_have_count(50)
        compare_btn = self.studio.locator("#compare")
        expect(compare_btn).to_be_enabled()
        compare_btn.focus()
        compare_btn.press("Enter")

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#source")).to_be_hidden()
        expect(lib_opener).to_be_enabled()
        expect(lib_opener).to_be_focused()

    def test_subset_slice_defaults_to_patch_slice_and_preserves_other_rows(self):
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        large = "\n".join("Mol_2,BAD" if i == 2 else f"Mol_{i},CCO" for i in range(1, 251))
        self.draft.fill(large)
        self.page.locator("#btn-studio-encode").click()
        self.page.locator("#studio-entry-slice").click()
        expect(self.rows).to_have_count(200)
        expect(self.studio.locator("#send-mode")).to_have_value("patch-slice")
        expect(self.studio.locator("#send")).to_have_text("Update slice")
        expect(self.studio.locator("#send")).to_be_enabled()

        # Rename Mol_1 and send back via default patch-slice mode without losing rows 201-250.
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("Mol_1_Edited")
        self.studio.locator("#rename-save").click()
        expect(self.studio.locator("#name")).to_have_text("Mol_1_Edited")
        # A partial selection must not drop the unselected or invalid rows.
        self.rows.first.get_by_role("checkbox").check()
        self.studio.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        lines = self.draft.input_value().splitlines()
        self.assertEqual(len(lines), 250)
        self.assertEqual(lines[0], "Mol_1_Edited,CCO")
        self.assertEqual(lines[1], "Mol_2,BAD")
        self.assertEqual(lines[200], "Mol_201,CCO")
        self.assertEqual(lines[-1], "Mol_250,CCO")

        # Switching to full replace while subset is active requires confirmation stating hidden rows.
        dialogs = []
        decision = {"accept": False}

        def on_dialog(dialog):
            dialogs.append(dialog.message)
            if decision["accept"]:
                dialog.accept()
            else:
                dialog.dismiss()

        self.page.on("dialog", on_dialog)
        self.page.locator("#btn-studio-encode").click()
        self.page.locator("#studio-entry-slice").click()
        expect(self.rows).to_have_count(200)
        self.studio.locator("#send-mode").select_option("replace")
        expect(self.studio.locator("#send")).to_have_text("Replace panel")
        self.rows.first.get_by_role("checkbox").check()
        self.studio.locator("#send").click()
        self.assertEqual(len(dialogs), 1)
        self.assertIn("50", dialogs[0])
        expect(self.page.locator("#studio-shell")).to_be_visible()
        self.assertEqual(len(self.draft.input_value().splitlines()), 250)

        decision["accept"] = True
        self.studio.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        self.assertEqual(self.draft.input_value().splitlines(), ["Mol_1_Edited,CCO"])

    def test_subset_sample_and_empty_default_to_append_and_confirm_replace(self):
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        large = "\n".join(f"Mol_{i},CCO" for i in range(1, 251))
        self.draft.fill(large)

        dialogs = []
        self.page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))

        # 1) Uniform sample defaults to append and confirms replace with 50 hidden rows.
        self.page.locator("#btn-studio-encode").click()
        self.page.locator("#studio-entry-sample").click()
        expect(self.rows).to_have_count(200)
        expect(self.studio.locator("#send-mode")).to_have_value("append")
        expect(self.studio.locator('#send-mode option[value="patch-slice"]')).to_be_disabled()
        self.studio.locator("#send-mode").select_option("replace")
        self.rows.first.get_by_role("checkbox").check()
        self.studio.locator("#send").click()
        self.assertEqual(len(dialogs), 1)
        self.assertIn("50", dialogs[0])
        expect(self.page.locator("#studio-shell")).to_be_visible()
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()

        # 2) Empty canvas defaults to append and confirms replace with 250 hidden rows.
        self.page.locator("#btn-studio-encode").click()
        self.page.locator("#studio-entry-empty").click()
        expect(self.rows).to_have_count(0)
        expect(self.studio.locator("#send-mode")).to_have_value("append")
        expect(self.studio.locator('#send-mode option[value="patch-slice"]')).to_be_disabled()
        self.studio.locator("#input").click()
        self.studio.locator("#lines").fill("Fresh,CCN")
        self.studio.locator("#load-input").click()
        expect(self.rows).to_have_count(1)
        self.rows.first.get_by_role("checkbox").check()
        self.studio.locator("#send-mode").select_option("replace")
        self.studio.locator("#send").click()
        self.assertEqual(len(dialogs), 2)
        self.assertIn("250", dialogs[1])
        expect(self.page.locator("#studio-shell")).to_be_visible()
        self.assertEqual(len(self.draft.input_value().splitlines()), 250)

    def test_chunk_navigation_guard_prompts_for_dirty_picked_and_qm(self):
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        large = "\n".join(f"Mol_{i},CCO" for i in range(1, 251))
        self.draft.fill(large)
        self.page.locator("#btn-studio-encode").click()
        self.page.locator("#studio-entry-slice").click()
        expect(self.rows).to_have_count(200)

        guard = self.studio.locator("#chunk-guard")

        # 1) Selection triggers chunk guard; Cancel preserves selection and stays on slice 1.
        self.rows.first.get_by_role("checkbox").check()
        self.studio.locator("#chunk-next").click()
        expect(guard).to_be_visible()
        expect(self.studio.locator("#chunk-guard-summary")).to_contain_text("1 selected row")
        self.studio.locator("#chunk-guard-cancel").click()
        expect(guard).to_be_hidden()
        expect(self.rows.first.get_by_role("checkbox")).to_be_checked()
        expect(self.studio.locator("#context")).to_contain_text("Rows 1–200 of 250")
        self.studio.locator("#none").click()

        # 2) Attached WaveLens QM columns trigger chunk guard; Cancel keeps QM columns intact.
        self.page.evaluate("""() => {
          document.getElementById("studio-frame").contentWindow.postMessage({
            kind: "studio-properties",
            rows: [{ smiles: "CCO", qm_homo: -7.1, qm_lumo: 2.3, qm_gap: 9.4, qm_source: "PBE0/6-31g*" }],
          }, location.origin);
        }""")
        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        self.studio.locator("#chunk-next").click()
        expect(guard).to_be_visible()
        expect(self.studio.locator("#chunk-guard-summary")).to_contain_text("QM")
        self.studio.locator("#chunk-guard-cancel").click()
        expect(guard).to_be_hidden()
        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        self.studio.locator("#clear-qm").click()

        # 3) Dirty edit + Save slice & continue persists edits to panel and loads rows 201-250.
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("Mol_1_Saved")
        self.studio.locator("#rename-save").click()
        self.studio.locator("#chunk-next").click()
        expect(guard).to_be_visible()
        expect(self.studio.locator("#chunk-guard-save")).to_be_visible()
        self.studio.locator("#chunk-guard-save").click()
        expect(guard).to_be_hidden()
        expect(self.rows).to_have_count(50)
        expect(self.studio.locator("#context")).to_contain_text("Rows 201–250 of 250")
        saved_lines = self.draft.input_value().splitlines()
        self.assertEqual(len(saved_lines), 250)
        self.assertEqual(saved_lines[0], "Mol_1_Saved,CCO")
        self.assertEqual(saved_lines[200], "Mol_201,CCO")

        # 4) Dirty edit + Discard & continue returns to slice 1 without overwriting Mol_201.
        self.studio.locator("#rename").click()
        self.studio.locator("#rename-input").fill("Mol_201_Discarded")
        self.studio.locator("#rename-save").click()
        self.studio.locator("#chunk-prev").click()
        expect(guard).to_be_visible()
        self.studio.locator("#chunk-guard-discard").click()
        expect(guard).to_be_hidden()
        expect(self.rows).to_have_count(200)
        expect(self.rows.first).to_contain_text("Mol_1_Saved")
        self.assertEqual(self.draft.input_value().splitlines()[200], "Mol_201,CCO")

    def test_partial_wavelens_writeback_warns_unmatched_count(self):
        self.page.evaluate("""() => {
          document.getElementById("studio-frame").contentWindow.postMessage({
            kind: "studio-properties",
            rows: [
              { smiles: "CCO", qm_homo: -7.1, qm_lumo: 2.3, qm_gap: 9.4, qm_source: "PBE0/6-31g*" },
              { smiles: "CCN", qm_homo: -6.5, qm_lumo: 2.1, qm_gap: 8.6, qm_source: "PBE0/6-31g*" },
              { smiles: "CCCC", qm_homo: -8.0, qm_lumo: 3.0, qm_gap: 11.0, qm_source: "PBE0/6-31g*" },
              { smiles: "O", qm_homo: -7.9, qm_lumo: 2.5, qm_gap: 10.4, qm_source: "PBE0/6-31g*" },
            ],
          }, location.origin);
        }""")
        status_el = self.studio.locator("#status")
        expect(status_el).to_have_class(re.compile(r"\bwarning\b"))
        expect(status_el).to_contain_text("2 matched")
        expect(status_el).to_contain_text("2 returned rows did not match")
        expect(self.rows.filter(has_text="Seed").locator("td.qm-gap")).to_have_text("9.40")
        expect(self.rows.filter(has_text="Near").locator("td.qm-gap")).to_have_text("8.60")
        expect(self.rows.filter(has_text="Ring").locator("td.qm-gap")).to_have_text("—")

    def test_inspector_handoffs_add_replace_undo_3d_wavelens_and_copy_reset(self):
        inspect_calls = []
        conformer_calls = []

        def handle_inspect(route):
            data = route.request.post_data_json
            inspect_calls.append(data)
            route.fulfill(json={
                "formula": "C2H6O", "ph_min": data["ph_min"], "ph_max": data["ph_max"],
                "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
                "variants": [
                    {"smiles": "CC[O-]", "formula": "C2H5O-", "charge": -1},
                    {"smiles": "CC[OH2+]", "formula": "C2H7O+", "charge": 1},
                ],
            })

        def handle_conformers(route):
            data = route.request.post_data_json
            conformer_calls.append(data)
            route.fulfill(json={
                "unspecified_stereo": False,
                "conformers": [
                    {"sdf": "mock\n\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n", "energy": -1.2, "relative_energy": 0.0, "converged": True}
                ],
            })

        self.page.route("**/api/studio/inspect", handle_inspect)
        self.page.route("**/api/studio/conformers", handle_conformers)

        # Stub clipboard inside iframe so Copy works deterministically in headless Chromium
        self.studio.locator("#studio").evaluate("""() => {
          window.__copied = [];
          Object.defineProperty(navigator, "clipboard", {
            configurable: true,
            value: { writeText: async (text) => { window.__copied.push(text); } },
          });
        }""")

        st = self.studio
        st.locator("#inspect").click()
        items = st.locator("#inspect-variants li")
        expect(items).to_have_count(2)
        self.assertEqual(len(inspect_calls), 1)

        # Copy keeps visible label matching aria-label (WCAG 2.5.3) and announces via status
        copy0 = items.nth(0).locator('[data-inspect-action="copy"]')
        copy1 = items.nth(1).locator('[data-inspect-action="copy"]')
        status_el = st.locator("#inspect-status")
        copy0.click()
        expect(copy0).to_have_text("Copy")
        expect(status_el).to_have_text("Copied candidate 1")
        copy1.click()
        expect(copy1).to_have_text("Copy")
        expect(status_el).to_have_text("Copied candidate 2")

        # Add row promotes candidate into Studio while keeping #chem-inspector open and parent row active
        add0 = items.nth(0).locator('[data-inspect-action="add"]')
        add1 = items.nth(1).locator('[data-inspect-action="add"]')
        add0.click()
        expect(st.locator("#chem-inspector")).to_be_visible()
        expect(add0).to_have_text("Added")
        expect(add0).to_be_disabled()
        expect(status_el).to_contain_text("Added Seed (q=-1)")
        expect(self.rows).to_have_count(6)
        expect(st.locator("#name")).to_have_text("Seed")

        # Immediately add a second protonation variant without reopening #chem-inspector
        add1.click()
        expect(st.locator("#chem-inspector")).to_be_visible()
        expect(add1).to_have_text("Added")
        expect(add1).to_be_disabled()
        expect(status_el).to_contain_text("Added Seed (q=+1)")
        expect(self.rows).to_have_count(7)
        expect(st.locator("#name")).to_have_text("Seed")

        st.locator("#inspect-close").click()
        expect(st.locator("#chem-inspector")).to_be_hidden()
        st.locator("#undo").click()
        expect(self.rows).to_have_count(6)
        st.locator("#undo").click()
        expect(self.rows).to_have_count(5)
        expect(st.locator("#name")).to_have_text("Seed")

        # Re-open hits LRU cache (no second inspect network call) and Replace row updates active row with Undo
        st.locator("#inspect").click()
        expect(items).to_have_count(2)
        self.assertEqual(len(inspect_calls), 1)
        items.nth(0).locator('[data-inspect-action="replace"]').click()
        expect(st.locator("#chem-inspector")).to_be_hidden()
        expect(self.rows).to_have_count(5)
        expect(st.locator("#picture img")).to_have_attribute("alt", "Seed · CC[O-]")
        st.locator("#undo").click()
        expect(st.locator("#picture img")).to_have_attribute("alt", "Seed · CCO")

        # 3D handoff opens 3D conformers for candidate SMILES
        st.locator("#inspect").click()
        expect(items).to_have_count(2)
        items.nth(0).locator('[data-inspect-action="3d"]').click()
        expect(st.locator("#chem-inspector")).to_be_hidden()
        expect(st.locator("#sv-conformers")).to_be_visible()
        self.assertEqual(len(conformer_calls), 1)
        self.assertEqual(conformer_calls[0]["smiles"], "CC[O-]")
        st.locator("#sv-conformers").get_by_role("button", name="Close").click()
        expect(st.locator("#sv-conformers")).to_be_hidden()

        # WaveLens handoff posts studio-quantum message for candidate SMILES
        self.page.evaluate("""() => {
          window.__wlMessages = [];
          window.addEventListener("message", (e) => {
            if (e.data && e.data.kind === "studio-quantum") window.__wlMessages.push(e.data);
          });
        }""")
        st.locator("#inspect").click()
        expect(items).to_have_count(2)
        items.nth(1).locator('[data-inspect-action="wavelens"]').click()
        expect(st.locator("#chem-inspector")).to_be_hidden()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        wl_msgs = self.page.evaluate("() => window.__wlMessages")
        self.assertEqual(len(wl_msgs), 1)
        self.assertEqual(wl_msgs[0]["smiles"], "CC[OH2+]")

    def test_inspector_stale_retention_presets_cache_retry_and_filename(self):
        import json

        calls = []
        fail_once = {"429": True, "408": True}

        def handle_inspect(route):
            data = route.request.post_data_json
            calls.append(data)
            if data["ph_min"] == 9 and data["ph_max"] == 11 and fail_once["429"]:
                fail_once["429"] = False
                return route.fulfill(status=429, json={"detail": "Molecular studio is busy. Please try again shortly."})
            if data["ph_min"] == 4 and data["ph_max"] == 5 and fail_once["408"]:
                fail_once["408"] = False
                return route.fulfill(status=408, json={"detail": "Calculation timed out. Simplify the query or reduce the batch size."})
            route.fulfill(json={
                "formula": "C2H6O", "ph_min": data["ph_min"], "ph_max": data["ph_max"],
                "peaks": [{"nominal": 46, "mass": 46.041865, "intensity": 100}],
                "variants": [{"smiles": "CCO", "formula": "C2H6O", "charge": 0}],
            })

        self.page.route("**/api/studio/inspect", handle_inspect)
        st = self.studio
        st.locator("#inspect").click()
        expect(st.locator("#inspect-results")).to_be_visible()
        expect(st.locator("#inspect-peaks")).to_contain_text("46.041865")
        self.assertEqual(len(calls), 1)

        # Typing into #ph-min keeps results visible and marks them stale
        st.locator("#ph-min").fill("2")
        expect(st.locator("#inspect-results")).to_be_visible()
        expect(st.locator("#inspect-results")).to_have_attribute("data-stale", "true")
        expect(st.locator("#inspect-status")).to_contain_text("pH changed")
        expect(st.locator("#inspect-peaks")).to_contain_text("46.041865")

        # Clicking Acidic preset recalculates and clears stale state
        st.locator('.inspect-ph-preset[data-ph-min="1"][data-ph-max="3"]').click()
        expect(st.locator("#inspect-status")).to_contain_text("pH 1 – 3")
        expect(st.locator("#inspect-results")).not_to_have_attribute("data-stale", "true")
        self.assertEqual(len(calls), 2)

        # Switching back to Physiological preset hits LRU cache with zero extra requests
        st.locator('.inspect-ph-preset[data-ph-min="6.4"][data-ph-max="8.4"]').click()
        expect(st.locator("#inspect-status")).to_contain_text("pH 6.4 – 8.4")
        self.assertEqual(len(calls), 2)

        # Simulated HTTP 429 displays inline Retry button that re-submits and succeeds
        st.locator('.inspect-ph-preset[data-ph-min="9"][data-ph-max="11"]').click()
        retry_btn = st.locator("#inspect-status .inspect-retry")
        expect(retry_btn).to_be_visible()
        expect(st.locator("#inspect-status")).to_contain_text("busy")
        retry_btn.click()
        expect(st.locator("#inspect-status")).to_contain_text("pH 9 – 11")
        expect(retry_btn).to_have_count(0)
        self.assertEqual(len(calls), 4)

        # Export uses sanitized molecule name + pH range filename
        with self.page.expect_download() as download:
            st.locator("#inspect-export").click()
        self.assertEqual(download.value.suggested_filename, "seed-ph9-11-inspection.json")
        exported = json.loads(download.value.path().read_text(encoding="utf-8"))
        self.assertEqual((exported["smiles"], exported["ph_min"], exported["ph_max"]), ("CCO", 9, 11))

        # Simulated HTTP 408 also displays inline Retry button
        st.locator("#ph-min").fill("4")
        st.locator("#ph-max").fill("5")
        st.locator("#inspect-run").click()
        expect(retry_btn).to_be_visible()
        expect(st.locator("#inspect-status")).to_contain_text("timed out")
        retry_btn.click()
        expect(st.locator("#inspect-status")).to_contain_text("pH 4 – 5")

    def test_inspector_disables_controls_for_ineligible_rows(self):
        inspect_calls = []
        self.page.route("**/api/studio/inspect", lambda route: (inspect_calls.append(route.request.post_data_json), route.fulfill(status=422, json={"detail": "Should not be called"})))

        def custom_analyze(payload):
            res = analysis_fixture(payload)
            for row in res["rows"]:
                if row["smiles"] == "CC(=O)[O-]":
                    row["charge"] = -1
            return res

        self.analyze_hook = custom_analyze
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        self.draft.fill("Acetate,CC(=O)[O-]\nSalt,CCO.[Na+]\nLabeled,[13CH3]C")
        self.page.locator("#btn-studio-encode").click()
        expect(self.rows).to_have_count(3)

        st = self.studio
        for name, expected_text in [
            ("Acetate", "Charged"),
            ("Salt", "Multi-fragment"),
            ("Labeled", "Isotope-labeled"),
        ]:
            self.rows.filter(has_text=name).click()
            st.locator("#inspect").click()
            expect(st.locator("#chem-inspector")).to_be_visible()
            expect(st.locator("#inspect-status")).to_contain_text(expected_text)
            expect(st.locator("#inspect-run")).to_be_disabled()
            expect(st.locator("#ph-min")).to_be_disabled()
            expect(st.locator("#ph-max")).to_be_disabled()
            for preset in st.locator(".inspect-ph-preset").all():
                expect(preset).to_be_disabled()
            expect(st.locator("#inspect-close")).to_be_enabled()
            st.locator("#inspect-close").click()
            expect(st.locator("#chem-inspector")).to_be_hidden()

        self.assertEqual(inspect_calls, [])

    def test_wavelens_blockers_named_and_undoable_counterion_strip(self):
        props_by_smiles = {
            "CC(=O)Oc1ccccc1C(=O)O": {"formula": "C9H8O4", "charge": 0, "unspecified_stereo": 0},
            "CCN.Cl": {"formula": "C2H8ClN", "charge": 0, "unspecified_stereo": 0},
            "CCN": {"formula": "C2H7N", "charge": 0, "unspecified_stereo": 0},
            "CCO.[Na+].[Cl-]": {"formula": "C2H6ClNaO", "charge": 0, "unspecified_stereo": 0},
            "CCO": {"formula": "C2H6O", "charge": 0, "unspecified_stereo": 0},
            "[NH4+]": {"formula": "H4N+", "charge": 1, "unspecified_stereo": 0},
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1": {"formula": "C13H18O2", "charge": 0, "unspecified_stereo": 1},
            "Brc1ccncc1": {"formula": "C5H4BrN", "charge": 0, "unspecified_stereo": 0},
            "CCCCCCCCCCCCCCCC": {"formula": "C16H34", "charge": 0, "unspecified_stereo": 0},
        }

        def mixed_analysis(payload):
            rows = []
            for i, item in enumerate(payload["molecules"]):
                smi = item["smiles"]
                meta = props_by_smiles.get(smi, {"formula": "C2H6O", "charge": 0, "unspecified_stereo": 0})
                rows.append({
                    "index": i,
                    "name": item["name"],
                    "smiles": smi,
                    "valid": True,
                    "canonical": smi,
                    "formula": meta["formula"],
                    "inchi": "",
                    "inchikey": f"KEY{i}",
                    "charge": meta["charge"],
                    "mw": 100.0 + i,
                    "exact_mass": 100.0 + i,
                    "logp": 1.0,
                    "tpsa": 20.0,
                    "hbd": 1,
                    "hba": 1,
                    "rotors": 1,
                    "fsp3": 0.5,
                    "heavy_atoms": 6,
                    "scaffold": "",
                    "unspecified_stereo": meta["unspecified_stereo"],
                    "alerts": [],
                    "lipinski_violations": 0,
                    "qed": 0.7,
                    "similarity": None,
                    "bits": [i + 1],
                    "duplicate_of": None,
                    "match": None,
                    "matched_atoms": [],
                    "svg": "",
                })
            return {"rows": rows}

        self.analyze_hook = mixed_analysis
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O" },
                    { name: "AmineHCl", smiles: "CCN.Cl" },
                    { name: "EthanolSalt", smiles: "CCO.[Na+].[Cl-]" },
                    { name: "Ammonium", smiles: "[NH4+]" },
                    { name: "Ibuprofen", smiles: "CC(C)Cc1ccc(C(C)C(=O)O)cc1" },
                    { name: "Bromide", smiles: "Brc1ccncc1" },
                    { name: "BigAlkane", smiles: "CCCCCCCCCCCCCCCC" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(7)

        # 1. Table QM? tags expose exact human-readable blocker tooltips.
        expect(self.rows.filter(has_text="Aspirin").locator(".qm-tag")).to_have_count(0)
        expect(self.rows.filter(has_text="AmineHCl").locator(".qm-tag")).to_have_attribute(
            "title", re.compile(r"Disconnected salt")
        )
        expect(self.rows.filter(has_text="Ammonium").locator(".qm-tag")).to_have_attribute(
            "title", re.compile(r"Non-neutral charge")
        )
        expect(self.rows.filter(has_text="Ibuprofen").locator(".qm-tag")).to_have_attribute(
            "title", re.compile(r"Unspecified stereocenter")
        )
        expect(self.rows.filter(has_text="Bromide").locator(".qm-tag")).to_have_attribute(
            "title", re.compile(r"Element outside H-Ar")
        )
        expect(self.rows.filter(has_text="BigAlkane").locator(".qm-tag")).to_have_attribute(
            "title", re.compile(r"Over 48 atoms")
        )

        # 2. Detail pane #notice and #quantum show named blockers and warning state (button stays enabled).
        self.rows.filter(has_text="BigAlkane").click()
        expect(self.studio.locator("#notice")).to_contain_text("Over 48 atoms")
        expect(self.studio.locator("#keep-largest-fragment")).to_have_count(0)
        expect(self.studio.locator("#quantum")).to_be_enabled()
        expect(self.studio.locator("#quantum")).to_have_class(re.compile(r"\bhas-warning\b"))
        expect(self.studio.locator("#quantum")).to_contain_text("⚠ WaveLens")
        expect(self.studio.locator("#quantum")).to_have_attribute("title", re.compile(r"Over 48 atoms"))

        # 3. Salt row preserves counterion on import and surfaces Keep largest fragment in #notice.
        self.rows.filter(has_text="AmineHCl").click()
        expect(self.studio.locator("#strings")).to_contain_text("CCN.Cl")
        expect(self.studio.locator("#notice")).to_contain_text("Disconnected salt")
        strip_detail = self.studio.locator("#keep-largest-fragment")
        expect(strip_detail).to_be_visible()
        expect(self.studio.locator("#quantum")).to_have_attribute("title", re.compile(r"Disconnected salt"))

        # 4. #quantum-hint summarizes selected failures by blocker category and offers batch strip.
        for name in ("Aspirin", "AmineHCl", "EthanolSalt", "Ammonium", "BigAlkane"):
            self.rows.filter(has_text=name).get_by_role("checkbox").check()
        hint = self.studio.locator("#quantum-hint")
        expect(hint).to_be_visible()
        expect(hint).to_contain_text("4 rows may fail WaveLens preflight")
        expect(hint).to_contain_text("2 salts, 1 non-neutral, 1 over 48 atoms")
        expect(self.studio.locator("#keep-largest-fragment-batch")).to_be_visible()
        expect(self.studio.locator("#deselect-ineligible")).to_be_visible()

        # 5. Keyboard-activating Keep largest fragment in detail pane strips AmineHCl, restores focus via ZaoFocus, and is undoable.
        strip_detail.focus()
        strip_detail.press("Enter")
        expect(self.studio.locator("#strings")).not_to_contain_text("CCN.Cl")
        expect(self.studio.locator("#strings")).to_contain_text("CCN")
        expect(self.studio.locator("#keep-largest-fragment")).to_have_count(0)
        expect(self.studio.locator("#quantum")).not_to_have_class(re.compile(r"\bhas-warning\b"))
        expect(self.studio.locator("#quantum")).to_be_focused()
        expect(self.studio.locator("#status")).to_contain_text("Kept largest fragment for 1 row")
        expect(hint).to_contain_text("3 rows may fail WaveLens preflight")
        expect(hint).to_contain_text("1 salt, 1 non-neutral, 1 over 48 atoms")

        # Undo restores the original salt.
        self.studio.locator("#undo").click()
        expect(self.studio.locator("#strings")).to_contain_text("CCN.Cl")
        expect(self.studio.locator("#keep-largest-fragment")).to_be_visible()
        expect(hint).to_contain_text("2 salts, 1 non-neutral, 1 over 48 atoms")

        # 6. Batch Keep largest fragment strips both selected salts at once, preserves focus, and is undoable.
        strip_batch = self.studio.locator("#keep-largest-fragment-batch")
        strip_batch.focus()
        strip_batch.press("Enter")
        expect(self.studio.locator("#status")).to_contain_text("Kept largest fragment for 2 rows")
        expect(self.studio.locator("#keep-largest-fragment-batch")).to_have_count(0)
        expect(hint).to_contain_text("2 rows may fail WaveLens preflight")
        expect(hint).to_contain_text("1 non-neutral, 1 over 48 atoms")
        active_tag = self.studio.locator(":root").evaluate("() => document.activeElement?.tagName")
        self.assertNotEqual(active_tag, "BODY")
        self.assertEqual(len(self.largest_fragments[-1]["molecules"]), 2)

        # Undo restores both original salts.
        self.studio.locator("#undo").click()
        expect(hint).to_contain_text("2 salts, 1 non-neutral, 1 over 48 atoms")
        expect(self.studio.locator("#keep-largest-fragment-batch")).to_be_visible()

    def _load_triage_batch(self):
        """Load a 4-molecule batch with rich descriptors, scaffolds, Ro5, and PAINS alerts."""
        custom_rows = [
            {
                "index": 0, "name": "RefBenz", "smiles": "Cc1ccccc1", "canonical": "Cc1ccccc1", "valid": True,
                "formula": "C7H8", "inchi": "", "inchikey": "AAA", "charge": 0,
                "mw": 220.0, "exact_mass": 220.0500, "logp": 2.0, "tpsa": 40.0, "hbd": 1, "hba": 2,
                "rotors": 2, "fsp3": 0.25, "heavy_atoms": 14, "scaffold": "c1ccccc1",
                "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                "qed": 0.80, "similarity": None, "bits": [1, 2, 3, 4], "duplicate_of": None,
                "match": None, "matched_atoms": [], "svg": "",
            },
            {
                "index": 1, "name": "BenzPains", "smiles": "Oc1ccccc1O", "canonical": "Oc1ccccc1O", "valid": True,
                "formula": "C6H6O2", "inchi": "", "inchikey": "BBB", "charge": 0,
                "mw": 340.0, "exact_mass": 340.1000, "logp": 3.5, "tpsa": 65.0, "hbd": 2, "hba": 3,
                "rotors": 4, "fsp3": 0.40, "heavy_atoms": 18, "scaffold": "c1ccccc1",
                "unspecified_stereo": 0, "alerts": ["catechol_A"], "lipinski_violations": 1,
                "qed": 0.50, "similarity": None, "bits": [1, 2, 5, 6], "duplicate_of": None,
                "match": None, "matched_atoms": [], "svg": "",
            },
            {
                "index": 2, "name": "PyrHeavy", "smiles": "CCc1ccncc1", "canonical": "CCc1ccncc1", "valid": True,
                "formula": "C7H9N", "inchi": "", "inchikey": "CCC", "charge": 0,
                "mw": 560.0, "exact_mass": 560.2000, "logp": 6.0, "tpsa": 95.0, "hbd": 1, "hba": 4,
                "rotors": 6, "fsp3": 0.15, "heavy_atoms": 26, "scaffold": "c1ccncc1",
                "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 2,
                "qed": 0.30, "similarity": None, "bits": [1, 7, 8, 9], "duplicate_of": None,
                "match": None, "matched_atoms": [], "svg": "",
            },
            {
                "index": 3, "name": "AcyclicLow", "smiles": "CCCCO", "canonical": "CCCCO", "valid": True,
                "formula": "C4H10O", "inchi": "", "inchikey": "DDD", "charge": 0,
                "mw": 150.0, "exact_mass": 150.0200, "logp": 1.0, "tpsa": 20.0, "hbd": 1, "hba": 1,
                "rotors": 3, "fsp3": 0.90, "heavy_atoms": 8, "scaffold": "",
                "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                "qed": 0.70, "similarity": None, "bits": [10, 11, 12], "duplicate_of": None,
                "match": None, "matched_atoms": [], "svg": "",
            },
        ]

        def hook(req):
            return {"rows": [dict(r) for r in custom_rows[:len(req["molecules"])]]}

        self.analyze_hook = hook
        self.presets_hook = lambda route: route.fulfill(json={"encode_presets": {"classic_drugs": {"items": [
            {"name": r["name"], "smiles": r["smiles"]} for r in custom_rows
        ]}}})
        st = self.studio
        self.page.once("dialog", lambda d: d.accept())
        st.locator("#demo").click()
        expect(self.rows).to_have_count(4)
        expect(st.locator("#name")).to_have_text("RefBenz")

    def test_color_by_encoding_legend_and_guide_lines(self):
        self._load_triage_batch()
        st = self.studio
        plot = st.locator("#plot")
        legend = st.locator("#plot-color-legend")
        expect(legend).to_be_hidden()

        # Continuous color encoding (QED)
        st.locator("#color-by").select_option("qed")
        expect(plot).to_have_class(re.compile(r"\bcolor-encoded\b"))
        expect(legend).to_be_visible()
        expect(legend.locator(".color-scale-bar")).to_have_count(1)
        expect(legend).to_contain_text("0.300")
        expect(legend).to_contain_text("0.800")
        ref_marker = plot.locator('polygon.plot-point.ref[data-index="0"][data-shape="diamond"]')
        expect(ref_marker).to_have_attribute("data-color-encoded", "true")
        self.assertIn("color-mix", ref_marker.evaluate("el => el.style.fill"))
        # Selecting a point still swaps to square shape while preserving color encoding
        self.rows.filter(has_text="BenzPains").get_by_role("checkbox").check()
        chosen_marker = plot.locator('rect.plot-point.chosen[data-index="1"][data-shape="square"]')
        expect(chosen_marker).to_have_count(1)
        expect(chosen_marker).to_have_attribute("data-color-encoded", "true")

        # Categorical: Murcko scaffold + interactive legend click filters table
        st.locator("#color-by").select_option("scaffold")
        expect(legend.locator("button.legend-cat-btn")).to_have_count(3)
        benz_btn = legend.locator('button.legend-cat-btn[data-legend-key="c1ccccc1"]')
        pyr_btn = legend.locator('button.legend-cat-btn[data-legend-key="c1ccncc1"]')
        other_btn = legend.locator('button.legend-cat-btn[data-legend-key="__other__"]')
        expect(benz_btn).to_have_attribute("aria-pressed", "false")
        expect(pyr_btn).to_have_attribute("aria-pressed", "false")
        expect(other_btn).to_have_attribute("aria-pressed", "false")
        benz_btn.click()
        expect(self.rows).to_have_count(2)
        expect(benz_btn).to_have_attribute("aria-pressed", "true")
        expect(st.locator("#caption")).to_contain_text("Scaffold c1ccccc1")
        benz_btn.click()
        expect(self.rows).to_have_count(4)
        expect(benz_btn).to_have_attribute("aria-pressed", "false")
        other_btn.click()
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("AcyclicLow")
        expect(other_btn).to_have_attribute("aria-pressed", "true")
        other_btn.click()
        expect(self.rows).to_have_count(4)
        expect(other_btn).to_have_attribute("aria-pressed", "false")

        # Categorical: Ro5 violations and PAINS alerts
        st.locator("#color-by").select_option("lipinski")
        expect(legend).to_contain_text("0 Ro5 (2)")
        expect(legend).to_contain_text("1 Ro5 (1)")
        expect(legend).to_contain_text("2+ Ro5 (1)")
        ro5_0 = legend.locator('button.legend-cat-btn[data-legend-key="ro5-0"]')
        ro5_1 = legend.locator('button.legend-cat-btn[data-legend-key="ro5-1"]')
        ro5_2 = legend.locator('button.legend-cat-btn[data-legend-key="ro5-2"]')
        expect(ro5_0).to_have_attribute("aria-pressed", "false")
        expect(ro5_1).to_have_attribute("aria-pressed", "false")
        expect(ro5_2).to_have_attribute("aria-pressed", "false")
        ro5_0.click()
        expect(self.rows).to_have_count(2)
        expect(ro5_0).to_have_attribute("aria-pressed", "true")
        ro5_0.click()
        expect(self.rows).to_have_count(4)
        expect(ro5_0).to_have_attribute("aria-pressed", "false")
        ro5_1.click()
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("BenzPains")
        expect(ro5_1).to_have_attribute("aria-pressed", "true")
        ro5_1.click()
        expect(self.rows).to_have_count(4)
        expect(ro5_1).to_have_attribute("aria-pressed", "false")
        ro5_2.click()
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("PyrHeavy")
        expect(ro5_2).to_have_attribute("aria-pressed", "true")
        ro5_2.click()
        expect(self.rows).to_have_count(4)
        expect(ro5_2).to_have_attribute("aria-pressed", "false")

        st.locator("#color-by").select_option("alerts")
        expect(legend).to_contain_text("Clean (3)")
        expect(legend).to_contain_text("PAINS (1)")
        clean_btn = legend.locator('button.legend-cat-btn[data-legend-key="pains-clean"]')
        pains_btn = legend.locator('button.legend-cat-btn[data-legend-key="pains-flagged"]')
        expect(clean_btn).to_have_attribute("aria-pressed", "false")
        expect(pains_btn).to_have_attribute("aria-pressed", "false")
        clean_btn.click()
        expect(self.rows).to_have_count(3)
        expect(clean_btn).to_have_attribute("aria-pressed", "true")
        clean_btn.click()
        expect(self.rows).to_have_count(4)
        expect(clean_btn).to_have_attribute("aria-pressed", "false")
        pains_btn.click()
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("BenzPains")
        expect(pains_btn).to_have_attribute("aria-pressed", "true")
        pains_btn.click()
        expect(self.rows).to_have_count(4)
        expect(pains_btn).to_have_attribute("aria-pressed", "false")

        # Toggle optional guide lines (Ref crosshairs + Lipinski MW 500 & cLogP 5)
        guides_btn = st.locator("#toggle-guides")
        expect(guides_btn).to_have_attribute("aria-pressed", "false")
        guides_btn.click()
        expect(guides_btn).to_have_attribute("aria-pressed", "true")
        expect(plot.locator("svg line.plot-guide.guide-ref")).to_have_count(2)
        expect(plot.locator("svg line.plot-guide.guide-ro5")).to_have_count(2)
        for i in range(plot.locator("svg line.plot-guide").count()):
            expect(plot.locator("svg line.plot-guide").nth(i)).to_have_attribute("aria-hidden", "true")
        guides_btn.click()
        expect(plot.locator("svg line.plot-guide")).to_have_count(0)

    def test_hover_card_cached_instant_and_debounced_abortable_fetch(self):
        st = self.studio
        card = st.locator("#plot-hover-card")
        expect(card).to_be_hidden()

        # 1. Focusing the already-cached active molecule (Seed, index 0) shows 2D preview immediately without extra /draw.
        draws_before = len(self.draws)
        seed_marker = st.locator('#plot .plot-point[data-index="0"]')
        seed_marker.focus()
        expect(card).to_be_visible()
        expect(card).to_contain_text("Seed")
        expect(card.locator(".hover-thumb img")).to_have_count(1)
        self.assertEqual(len(self.draws), draws_before)

        # 2. Moving to uncached Near (index 2) and immediately pressing Escape cancels the debounced fetch.
        near_marker = st.locator('#plot .plot-point[data-index="2"]')
        near_marker.focus()
        expect(card).to_be_visible()
        expect(card).to_contain_text("Near")
        expect(card).to_contain_text("+2.00")
        expect(card.locator(".hover-thumb")).to_contain_text("Loading")
        self.page.keyboard.press("Escape")
        expect(card).to_be_hidden()
        self.page.wait_for_timeout(260)
        self.assertEqual(len(self.draws), draws_before)

        # 3. Moving focus back onto uncached Near and waiting >200ms fetches /api/studio/draw and renders the <img>.
        seed_marker.focus()
        near_marker.focus()
        expect(card.locator(".hover-thumb img")).to_have_count(1)
        self.assertEqual(len(self.draws), draws_before + 1)
        self.assertEqual(self.draws[-1]["smiles"], "CCN")

    def test_hover_card_hoverable_escape_dismissible_and_aria_linked(self):
        st = self.studio
        card = st.locator("#plot-hover-card")
        seed_marker = st.locator('#plot .plot-point[data-index="0"]')
        near_marker = st.locator('#plot .plot-point[data-index="2"]')

        # 1. Pointer hover opens card with pointer-events: auto, empty thumbnail alt, and aria-describedby on active marker.
        st.locator("#draw").focus()
        seed_marker.hover()
        expect(card).to_be_visible()
        expect(card).to_have_attribute("role", "tooltip")
        self.assertEqual(card.evaluate("el => getComputedStyle(el).pointerEvents"), "auto")
        expect(card.locator(".hover-thumb img")).to_have_attribute("alt", "")
        expect(seed_marker).to_have_attribute("aria-describedby", "plot-hover-card")

        # Moving pointer from marker onto the card keeps it open past the 150ms bridge timer.
        card.hover()
        self.page.wait_for_timeout(240)
        expect(card).to_be_visible()
        expect(seed_marker).to_have_attribute("aria-describedby", "plot-hover-card")

        # 2. Pressing Escape while focus is outside #plot dismisses the pointer-triggered card without closing embedded Studio.
        self.page.keyboard.press("Escape")
        expect(card).to_be_hidden()
        expect(seed_marker).not_to_have_attribute("aria-describedby", re.compile(r".+"))
        expect(self.page.locator("#studio-shell")).to_be_visible()

        # 3. Hovering another marker moves aria-describedby; leaving the card hides it when no marker is focused.
        near_marker.hover()
        expect(card).to_be_visible()
        expect(near_marker).to_have_attribute("aria-describedby", "plot-hover-card")
        expect(seed_marker).not_to_have_attribute("aria-describedby", re.compile(r".+"))
        card.hover()
        st.locator("#draw").hover()
        expect(card).to_be_hidden()
        expect(near_marker).not_to_have_attribute("aria-describedby", re.compile(r".+"))

        # 4. Focused marker + hover onto card + leave card keeps the card open while marker stays focused.
        near_marker.focus()
        expect(card).to_be_visible()
        expect(near_marker).to_have_attribute("aria-describedby", "plot-hover-card")
        card.hover()
        st.locator("#draw").hover()
        self.page.wait_for_timeout(240)
        expect(card).to_be_visible()

        # 5. Marker shape swap in syncPlotState preserves aria-describedby="plot-hover-card" until dismissed.
        self.page.keyboard.press("Space")
        chosen_near = st.locator('#plot rect.plot-point.chosen[data-index="2"][data-shape="square"]')
        expect(chosen_near).to_have_count(1)
        expect(chosen_near).to_have_attribute("aria-describedby", "plot-hover-card")
        expect(card).to_be_visible()
        self.page.keyboard.press("Escape")
        expect(card).to_be_hidden()
        expect(chosen_near).not_to_have_attribute("aria-describedby", re.compile(r".+"))

    def test_multi_property_range_filters_undo_redo_and_reset(self):
        self._load_triage_batch()
        st = self.studio

        # Inject QM values for 3 molecules so qm_gap range filter is also available.
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "Cc1ccccc1", qm_gap: 6.20, qm_homo: -6.5, qm_lumo: -0.3, qm_source: "PySCF" },
                    { smiles: "Oc1ccccc1O", qm_gap: 4.80, qm_homo: -5.8, qm_lumo: -1.0, qm_source: "PySCF" },
                    { smiles: "CCc1ccncc1", qm_gap: 3.10, qm_homo: -5.2, qm_lumo: -2.1, qm_source: "PySCF" },
                ],
            }, location.origin);
        }""")
        expect(st.locator("#clear-qm")).to_be_visible()

        # Open collapsible range drawer and filter by MW, cLogP, TPSA, Tanimoto, QED, qm_gap.
        toggle = st.locator("#toggle-ranges")
        expect(toggle).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).not_to_have_class(re.compile(r"\bis-active\b"))
        toggle.click()
        expect(toggle).to_have_attribute("aria-expanded", "true")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).not_to_have_class(re.compile(r"\bis-active\b"))
        expect(st.locator("#range-filters")).to_be_visible()

        st.locator("#range-mw-min").fill("200")
        st.locator("#range-mw-max").fill("400")
        expect(self.rows).to_have_count(2)
        expect(st.locator("#plot .plot-point")).to_have_count(2)
        expect(toggle).to_contain_text("Ranges (1)")
        expect(toggle).to_have_class(re.compile(r"\bis-active\b"))
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).to_have_attribute("aria-expanded", "true")

        st.locator("#range-tpsa-min").fill("50")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("BenzPains")

        # Trigger an undoable rename while ranges are set, then Reset, then Undo to verify snapshot restoration.
        st.locator("#rename").click()
        st.locator("#rename-input").fill("BenzPainsEdited")
        st.locator("#rename-save").click()
        expect(self.rows.nth(0)).to_contain_text("BenzPainsEdited")

        # Reset clears all ranges and restores all 4 rows.
        st.locator("#clear").click()
        expect(self.rows).to_have_count(4)
        expect(st.locator("#range-mw-min")).to_have_value("")
        expect(st.locator("#range-tpsa-min")).to_have_value("")
        expect(toggle).not_to_have_class(re.compile(r"\bis-active\b"))
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).to_have_text("Ranges")

        # Filter by qm_gap range
        st.locator("#range-qm_gap-min").fill("4.5")
        st.locator("#range-qm_gap-max").fill("6.5")
        expect(self.rows).to_have_count(2)
        st.locator("#clear").click()
        expect(self.rows).to_have_count(4)

        # Undo restores the snapshot with MW + TPSA ranges intact.
        st.locator("#undo").click()
        expect(st.locator("#range-mw-min")).to_have_value("200")
        expect(st.locator("#range-tpsa-min")).to_have_value("50")
        expect(self.rows).to_have_count(1)
        expect(toggle).to_have_class(re.compile(r"\bis-active\b"))
        self.assertIsNone(toggle.get_attribute("aria-pressed"))

    def test_plot_brush_filter_to_selection_and_invert_selection(self):
        st = self.studio
        svg = st.locator("#plot svg")
        filter_btn = st.locator("#filter-selection")
        clear_brush_btn = st.locator("#clear-brush-filter")
        invert_btn = st.locator("#invert-selection")

        expect(filter_btn).to_be_disabled()
        expect(clear_brush_btn).to_be_hidden()
        expect(invert_btn).to_be_enabled()

        # Drag a brush box over the first two markers (Seed & Repeat)
        p0 = svg.locator('[data-index="0"]').bounding_box()
        p1 = svg.locator('[data-index="1"]').bounding_box()
        self.page.mouse.move(min(p0["x"], p1["x"]) - 10, min(p0["y"], p1["y"]) - 10)
        self.page.mouse.down()
        self.page.mouse.move(max(p0["x"] + p0["width"], p1["x"] + p1["width"]) + 10, max(p0["y"] + p0["height"], p1["y"] + p1["height"]) + 10, steps=5)
        self.page.mouse.up()

        expect(st.locator("#rows input:checked")).to_have_count(2)
        expect(filter_btn).to_be_enabled()

        # Filter to selection narrows table & plot to brushed subset
        filter_btn.click()
        expect(self.rows).to_have_count(2)
        expect(svg.locator(".plot-point")).to_have_count(2)
        expect(st.locator("#caption")).to_contain_text("Brush filter 2")
        expect(clear_brush_btn).to_be_visible()

        # Clear brush filter restores all 5 rows
        clear_brush_btn.click()
        expect(self.rows).to_have_count(5)
        expect(clear_brush_btn).to_be_hidden()

        # Invert selection flips state.picked across the 4 visible valid molecules (2 -> 2 others)
        invert_btn.click()
        expect(st.locator("#rows input:checked")).to_have_count(2)
        expect(self.rows.filter(has_text="Seed").get_by_role("checkbox")).not_to_be_checked()
        expect(self.rows.filter(has_text="Near").get_by_role("checkbox")).to_be_checked()
        expect(self.rows.filter(has_text="Ring").get_by_role("checkbox")).to_be_checked()

    def test_murcko_scaffold_strip_aggregation_and_filtering(self):
        self._load_triage_batch()
        st = self.studio
        strip = st.locator("#scaffold-strip")
        expect(st.locator("#scaffold-strip-count")).to_contain_text("2 scaffolds")
        expect(st.locator("#scaffold-strip-count")).to_contain_text("1 acyclic")

        strip.locator("summary").click()
        chips = st.locator("#scaffold-chips .scaffold-chip")
        expect(chips).to_have_count(2)
        # Sorted by count desc: c1ccccc1 (n=2, mean QED 0.65, Clean 1/2) then c1ccncc1 (n=1, QED 0.30, Clean 1/1)
        expect(chips.nth(0)).to_contain_text("c1ccccc1")
        expect(chips.nth(0)).to_contain_text("n=2")
        expect(chips.nth(0)).to_contain_text("QED 0.65")
        expect(chips.nth(0)).to_contain_text("Clean 1/2")
        expect(chips.nth(1)).to_contain_text("c1ccncc1")
        expect(chips.nth(1)).to_contain_text("n=1")

        # Clicking chip filters table & plot and updates #caption
        chips.nth(0).click()
        expect(chips.nth(0)).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(2)
        expect(st.locator("#caption")).to_contain_text("Scaffold c1ccccc1")

        # Clicking again clears scaffold filter
        chips.nth(0).click()
        expect(self.rows).to_have_count(4)

    def test_detail_stats_signed_reference_deltas(self):
        self._load_triage_batch()
        st = self.studio

        # Inject QM data on reference (RefBenz) and candidate (BenzPains)
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "Cc1ccccc1", qm_gap: 6.20, qm_homo: -6.50, qm_lumo: -0.30, qm_source: "PySCF" },
                    { smiles: "Oc1ccccc1O", qm_gap: 4.80, qm_homo: -5.80, qm_lumo: -1.00, qm_source: "PySCF" },
                ],
            }, location.origin);
        }""")
        expect(st.locator("#clear-qm")).to_be_visible()

        # Reference molecule itself shows no deltas
        self.rows.filter(has_text="RefBenz").click()
        expect(st.locator("#name")).to_have_text("RefBenz")
        expect(st.locator("#stats .stat-delta")).to_have_count(0)

        # Non-reference candidate shows signed deltas for descriptors and QM values
        self.rows.filter(has_text="BenzPains").click()
        expect(st.locator("#name")).to_have_text("BenzPains")
        stats = st.locator("#stats")
        expect(stats.locator(".stat-delta")).to_have_count(12)
        expect(stats).to_contain_text("+120.00")   # MW: 340 - 220
        expect(stats).to_contain_text("+1.50")     # cLogP: 3.5 - 2.0
        expect(stats).to_contain_text("+25.00")    # TPSA: 65 - 40
        expect(stats).to_contain_text("-0.300")    # QED: 0.50 - 0.80
        expect(stats).to_contain_text("+0.150")    # Fsp3: 0.40 - 0.25
        expect(stats).to_contain_text("-1.4000")   # qm_gap: 4.80 - 6.20
        expect(stats).to_contain_text("+0.7000")   # qm_homo: -5.80 - (-6.50)
        expect(stats).to_contain_text("-0.7000")   # qm_lumo: -1.00 - (-0.30)

    def test_source_dialog_polite_announcer_covers_catalog_library_repeats_and_cancellation(self):
        announcer = self.studio.locator("#source-announcer")
        source_status = self.studio.locator("#source-status")
        picker_status = self.studio.locator("#library-molecules-status")

        # 1. Persistent .sr-only live region is mounted inside #source with ARIA22 attributes and no tabindex.
        expect(announcer).to_have_count(1)
        expect(announcer).to_have_class(re.compile(r"\bsr-only\b"))
        expect(announcer).to_have_attribute("role", "status")
        expect(announcer).to_have_attribute("aria-live", "polite")
        expect(announcer).to_have_attribute("aria-atomic", "true")
        self.assertIsNone(announcer.evaluate("el => el.getAttribute('tabindex')"))
        self.assertFalse(announcer.evaluate("el => el.hidden"))

        # 2. Catalog search with 2 matches announces count via #source-announcer while #source-status clears.
        self.lookup_hits = [
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
        ]
        self.studio.locator("#catalog").click()
        self.studio.locator("#keyword").fill("analgesic")
        lookup_btn = self.studio.locator("#lookup-form button")
        lookup_btn.focus()
        lookup_btn.press("Enter")
        expect(self.studio.locator("#hits .hit")).to_have_count(2)
        expect(source_status).to_have_text("")
        expect(announcer).to_have_text("Found 2 matching structures")
        expect(lookup_btn).to_be_focused()

        # 3. Repeated search with identical result count clears and rewrites #source-announcer on a new frame.
        announcer.evaluate("""el => {
            window.__sourceAnnounceHistory = [];
            window.__sourceAnnounceObserver = new MutationObserver(() => {
                window.__sourceAnnounceHistory.push(el.textContent);
            });
            window.__sourceAnnounceObserver.observe(el, { childList: true, characterData: true, subtree: true });
        }""")
        lookup_btn.press("Enter")
        expect(self.studio.locator("#hits .hit")).to_have_count(2)
        expect(announcer).to_have_text("Found 2 matching structures")
        history = announcer.evaluate("""() => {
            window.__sourceAnnounceObserver?.disconnect();
            return window.__sourceAnnounceHistory || [];
        }""")
        self.assertIn("", history)
        self.assertEqual(history[-1], "Found 2 matching structures")

        # 4. Catalog search with zero matches speaks once via #source-announcer while #source-status is visual-only.
        self.lookup_hits = []
        self.studio.locator("#keyword").fill("no-such-compound")
        lookup_btn.press("Enter")
        expect(self.studio.locator("#hits .hit")).to_have_count(0)
        expect(announcer).to_have_text("No structures found.")
        expect(source_status).to_have_text("No structures found.")
        expect(source_status).to_have_attribute("aria-live", "off")
        self.assertIsNone(source_status.evaluate("el => el.getAttribute('role')"))

        # 5. Catalog lookup error speaks via #source-status (role=status) and keeps #source-announcer silent.
        self.lookup_hook = lambda route, _payload: route.fulfill(status=500, json={"detail": "Catalog service offline"})
        self.studio.locator("#keyword").fill("error-case")
        lookup_btn.press("Enter")
        expect(source_status).to_have_text("Catalog service offline")
        expect(source_status).to_have_attribute("role", "status")
        expect(announcer).to_have_text("")
        self.lookup_hook = None

        # Dismissing #source clears #source-announcer.
        self.studio.locator("#dismiss").click()
        expect(self.studio.locator("#source")).to_be_hidden()
        expect(announcer).to_have_text("")

        # 6. Library picker initial load, pagination, and filtering announce localized range & total without moving focus.
        all_mols = [
            {"index": i, "name": "Aspirin" if i == 2 else f"Mol_{i + 1:03d}", "ok": True}
            for i in range(120)
        ]
        fail_next_library = False

        def library_hook(route, _stem, q, offset, limit):
            nonlocal fail_next_library
            if fail_next_library:
                fail_next_library = False
                return route.fulfill(status=500, json={"detail": "Library unavailable"})
            filtered = [m for m in all_mols if not q or q.lower() in m["name"].lower()]
            chunk = filtered[offset : offset + limit]
            return route.fulfill(json={
                "library": "demo_lib",
                "total": len(all_mols),
                "filtered_total": len(filtered),
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(chunk) < len(filtered),
                "molecules": chunk,
            })

        self.library_mol_hook = library_hook
        self.studio.locator("#library").click()
        expect(self.studio.locator("#library-molecules .library-mol-row")).to_have_count(50)
        expect(self.studio.locator("#library-page-info")).to_have_text("Showing 1–50 of 120")
        expect(announcer).to_have_text("Showing 1–50 of 120")
        expect(picker_status).to_be_hidden()
        expect(source_status).to_have_text("")

        next_btn = self.studio.locator("#library-next")
        next_btn.focus()
        next_btn.press("Enter")
        expect(self.studio.locator("#library-page-info")).to_have_text("Showing 51–100 of 120")
        expect(announcer).to_have_text("Showing 51–100 of 120")
        expect(next_btn).to_be_focused()

        filter_input = self.studio.locator("#library-filter")
        filter_input.focus()
        filter_input.fill("Aspirin")
        filter_input.press("Enter")
        expect(self.studio.locator("#library-page-info")).to_have_text("Showing 1–1 of 1 (120 total)")
        expect(announcer).to_have_text("Showing 1–1 of 1 (120 total)")
        expect(filter_input).to_be_focused()

        # Zero-match library filter speaks once via #library-molecules-status, leaving #source-announcer empty.
        filter_input.fill("NoSuchLibraryMol")
        filter_input.press("Enter")
        expect(picker_status).to_be_visible()
        expect(picker_status).to_have_text("No matching library molecules.")
        expect(picker_status).to_have_attribute("role", "status")
        expect(announcer).to_have_text("")
        expect(filter_input).to_be_focused()

        # Library fetch error speaks once via #source-status; #library-molecules-status and #source-announcer do not duplicate.
        fail_next_library = True
        filter_input.fill("BrokenFilter")
        filter_input.press("Enter")
        expect(source_status).to_have_text("Library unavailable")
        expect(source_status).to_have_attribute("role", "status")
        expect(picker_status).to_have_attribute("aria-live", "off")
        expect(announcer).to_have_text("")

        # 7. Closing #source cancels pending queued announcements and prevents stale speech.
        held = []
        self.library_mol_hook = lambda route, _s, _q, _o, _l: held.append(route)
        filter_input.fill("Aspirin")
        filter_input.press("Enter")
        self.assertEqual(len(held), 1)
        self.studio.locator("#dismiss").click()
        expect(self.studio.locator("#source")).to_be_hidden()
        held.pop().fulfill(json={
            "library": "demo_lib",
            "total": 120,
            "filtered_total": 1,
            "offset": 0,
            "limit": 50,
            "has_more": False,
            "molecules": [{"index": 2, "name": "Aspirin", "ok": True}],
        })
        self.page.wait_for_timeout(120)
        expect(announcer).to_have_text("")

    def test_source_dialog_polite_announcer_localizes_zh_messages(self):
        # Verify Chinese (default) localization in standalone Studio page.
        self.lookup_hits = [
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
        ]
        self.page.goto("http://workbench.test/static/studio.html?lang=zh", wait_until="load")
        announcer = self.page.locator("#source-announcer")

        self.page.locator("#catalog").click()
        self.page.locator("#keyword").fill("aspirin")
        self.page.locator("#lookup-form button").click()
        expect(self.page.locator("#hits .hit")).to_have_count(2)
        expect(announcer).to_have_text("找到 2 个匹配结构")

        self.lookup_hits = []
        self.page.locator("#keyword").fill("none")
        self.page.locator("#lookup-form button").click()
        expect(announcer).to_have_text("没有结构匹配。")
        self.page.locator("#dismiss").click()

        self.page.locator("#library").click()
        expect(self.page.locator("#library-molecules .library-mol-row")).to_have_count(50)
        expect(announcer).to_have_text("显示 1–50 / 60")

    def test_rows_keyboard_navigation_and_selection(self):
        row_buttons = self.studio.locator("#rows tr td:nth-child(2) button")
        row_buttons.nth(0).focus()
        expect(row_buttons.nth(0)).to_be_focused()
        expect(self.studio.locator("#name")).to_have_text("Seed")

        # ArrowDown moves focus and updates detail panel
        self.page.keyboard.press("ArrowDown")
        expect(row_buttons.nth(1)).to_be_focused()
        expect(self.studio.locator("#name")).to_have_text("Repeat")

        # Space toggles checkbox on focused valid row
        self.page.keyboard.press("Space")
        expect(self.rows.nth(1).get_by_role("checkbox")).to_be_checked()
        self.page.keyboard.press("Space")
        expect(self.rows.nth(1).get_by_role("checkbox")).not_to_be_checked()

        # Shift+ArrowDown selects range and advances focus
        self.page.keyboard.press("Shift+ArrowDown")
        expect(row_buttons.nth(2)).to_be_focused()
        expect(self.studio.locator("#name")).to_have_text("Near")
        expect(self.rows.nth(1).get_by_role("checkbox")).to_be_checked()
        expect(self.rows.nth(2).get_by_role("checkbox")).to_be_checked()

        # End jumps to last row (Broken, invalid); Space does not select invalid row
        self.page.keyboard.press("End")
        expect(row_buttons.nth(4)).to_be_focused()
        expect(self.studio.locator("#name")).to_have_text("Broken")
        self.page.keyboard.press("Space")
        expect(self.rows.nth(4).get_by_role("checkbox")).not_to_be_checked()

        # Home jumps back to first row; ArrowUp stays clamped at top
        self.page.keyboard.press("Home")
        expect(row_buttons.nth(0)).to_be_focused()
        expect(self.studio.locator("#name")).to_have_text("Seed")
        self.page.keyboard.press("ArrowUp")
        expect(row_buttons.nth(0)).to_be_focused()

    def test_unrelated_task_disables_controls_without_clearing_detail_dom(self):
        # Capture references to current detail DOM nodes before starting an unrelated task.
        self.studio.locator("#studio").evaluate("""() => {
            window.__detailNodes = {
                img: document.querySelector("#picture img"),
                statsFirst: document.querySelector("#stats > div"),
                stringsFirst: document.querySelector("#strings > div"),
            };
        }""")
        held_lookup = []
        self.lookup_hook = lambda route, payload: held_lookup.append((route, payload))
        self.studio.locator("#catalog").click()
        self.studio.locator("#keyword").fill("CHEMBL25")
        self.studio.locator("#lookup-form button").click()

        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        expect(self.studio.locator("#edit")).to_be_disabled()
        expect(self.studio.locator("#view")).to_be_disabled()
        same_during_busy = self.studio.locator("#studio").evaluate("""() => (
            document.querySelector("#picture img") === window.__detailNodes.img &&
            document.querySelector("#stats > div") === window.__detailNodes.statsFirst &&
            document.querySelector("#strings > div") === window.__detailNodes.stringsFirst
        )""")
        self.assertTrue(same_during_busy)

        route, _ = held_lookup.pop()
        self.lookup_hook = None
        route.fulfill(json={"molecules": self.lookup_hits})
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        expect(self.studio.locator("#edit")).to_be_enabled()
        same_after_busy = self.studio.locator("#studio").evaluate("""() => (
            document.querySelector("#picture img") === window.__detailNodes.img &&
            document.querySelector("#stats > div") === window.__detailNodes.statsFirst &&
            document.querySelector("#strings > div") === window.__detailNodes.stringsFirst
        )""")
        self.assertTrue(same_after_busy)
        self.studio.locator("#dismiss").click()

    def test_draw_429_retries_retry_button_lru_eviction_and_idle_prefetch(self):
        # 1. Transient HTTP 429 recovers automatically with bounded backoff retries.
        ccn_attempts = {"count": 0}
        ring_attempts = {"count": 0, "fail": True}

        def flaky_draws(route, payload):
            if payload["smiles"] == "CCN":
                ccn_attempts["count"] += 1
                if ccn_attempts["count"] <= 2:
                    return route.fulfill(status=429, json={"detail": "Busy"})
            if payload["smiles"] == "c1ccccc1" and ring_attempts["fail"]:
                ring_attempts["count"] += 1
                return route.fulfill(status=429, json={"detail": "Busy"})
            if payload["smiles"] == "c1ccccc1":
                ring_attempts["count"] += 1
            return route.fulfill(json=draw_fixture(payload))

        self.draw_hook = flaky_draws
        self.rows.filter(has_text="Near").click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Near · CCN")
        self.assertEqual(ccn_attempts["count"], 3)

        # 2. Persistent HTTP 429 exhausts retries and renders an accessible Retry button.
        ring_attempts["count"] = 0
        self.rows.filter(has_text="Ring").click()
        retry_btn = self.studio.locator("#picture .picture-retry-btn")
        expect(retry_btn).to_be_visible()
        expect(retry_btn).to_have_text("Retry")
        expect(retry_btn).to_have_attribute("aria-label", "Retry structure rendering")
        self.assertEqual(ring_attempts["count"], 4)

        ring_attempts["fail"] = False
        retry_btn.click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "Ring · c1ccccc1")
        self.assertEqual(ring_attempts["count"], 5)

        # 3. Idle prefetch fetches adjacent uncached row, but never while busy.
        self.draw_hook = None
        held_lookup = []
        self.lookup_hook = lambda route, payload: held_lookup.append((route, payload))
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "P0", smiles: "CCCC" },
                    { name: "P1", smiles: "CCCCC" },
                    { name: "P2", smiles: "CCCCCC" },
                    { name: "P3", smiles: "CCCCCCC" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(4)
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "P0 · CCCC")
        # Enter busy state via catalog lookup, then verify P2 (CCCCCC) is NOT prefetched while busy.
        self.studio.locator("#catalog").click()
        self.studio.locator("#keyword").fill("CHEMBL25")
        self.studio.locator("#lookup-form button").click()
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "true")
        self.draws.clear()
        self.page.wait_for_timeout(400)
        self.assertEqual(self.draws, [])
        route, _ = held_lookup.pop()
        self.lookup_hook = None
        route.fulfill(json={"molecules": self.lookup_hits})
        expect(self.studio.locator("#studio")).to_have_attribute("aria-busy", "false")
        self.studio.locator("#dismiss").click()
        # Focus P2 while idle -> adjacent P3 (CCCCCCC) is prefetched automatically
        self.rows.nth(2).click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "P2 · CCCCCC")
        self.page.wait_for_timeout(450)
        self.assertIn("CCCCCCC", [d["smiles"] for d in self.draws])

        # 4. svgCache evicts least recently used entry beyond SVG_CACHE_LIMIT (64).
        mols = [{"name": f"L{i}", "smiles": "N" + "C" * (i + 1)} for i in range(66)]
        self.draws.clear()
        self.page.evaluate("""(mols) => {
            document.getElementById("studio-frame").contentWindow.postMessage({
                kind: "studio-batch",
                molecules: mols,
            }, location.origin);
        }""", mols)
        expect(self.rows).to_have_count(66)
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "L0 · NC")
        # Visit L1..L63 (total 64 entries: L0..L63, evicting any earlier entries)
        for i in range(1, 64):
            self.rows.nth(i).click()
            expect(self.studio.locator("#picture img")).to_have_attribute("alt", f"L{i} · N{'C' * (i + 1)}")
        # Touch L0 so L1 becomes the LRU entry
        self.rows.nth(0).click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "L0 · NC")
        # Visit L64 -> evicts L1, keeps L0
        self.rows.nth(64).click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", f"L64 · N{'C' * 65}")
        draws_before_l0 = len(self.draws)
        # L0 is still cached (no draw request for NC)
        self.rows.nth(0).click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "L0 · NC")
        self.assertNotIn("NC", [d["smiles"] for d in self.draws[draws_before_l0:]])
        # L1 was evicted -> triggers a fresh draw request for NCC
        draws_before_l1 = len(self.draws)
        self.rows.nth(1).click()
        expect(self.studio.locator("#picture img")).to_have_attribute("alt", "L1 · NCC")
        self.assertIn("NCC", [d["smiles"] for d in self.draws[draws_before_l1:]])

    def test_counterion_strip_incremental_analyze_preserves_qm_and_renders_once(self):
        self.page.evaluate("""() => {
            document.getElementById("studio-frame").contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "Clean1", smiles: "CCO" },
                    { name: "Salt1", smiles: "CCN.Cl" },
                    { name: "Clean2", smiles: "c1ccccc1" },
                    { name: "Salt2", smiles: "CCCCCC.[Na+]" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(4)
        # Attach QM columns to untouched Clean1 and Clean2
        self.page.evaluate("""() => {
            document.getElementById("studio-frame").contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "CCO", qm_homo: -7.1, qm_lumo: 2.3, qm_gap: 9.4, qm_source: "PBE0/6-31g*" },
                    { smiles: "c1ccccc1", qm_homo: -6.8, qm_lumo: 1.9, qm_gap: 8.7, qm_source: "PBE0/6-31g*" },
                ],
            }, location.origin);
        }""")
        expect(self.rows.filter(has_text="Clean1").locator("td.qm-gap")).to_have_text("9.40")
        expect(self.rows.filter(has_text="Clean2").locator("td.qm-gap")).to_have_text("8.70")

        # Select both salts and observe #rows DOM replacement count during stripCounterions
        self.rows.filter(has_text="Salt1").get_by_role("checkbox").check()
        self.rows.filter(has_text="Salt2").get_by_role("checkbox").check()
        self.studio.locator("#studio").evaluate("""() => {
            window.__rowsRenderCount = 0;
            const tbody = document.getElementById("rows");
            const orig = tbody.replaceChildren.bind(tbody);
            tbody.replaceChildren = (...args) => {
                window.__rowsRenderCount += 1;
                return orig(...args);
            };
        }""")
        batches_before = len(self.batches)
        self.studio.locator("#keep-largest-fragment-batch").click()
        expect(self.studio.locator("#status")).to_contain_text("Kept largest fragment for 2 rows")

        # Only the 2 changed rows were sent to /api/studio/analyze, QM columns preserved, 1 render pass
        self.assertEqual(len(self.batches), batches_before + 1)
        self.assertEqual(len(self.batches[-1]["molecules"]), 2)
        self.assertEqual([m["smiles"] for m in self.batches[-1]["molecules"]], ["CCN", "CCCCCC"])
        expect(self.rows.filter(has_text="Clean1").locator("td.qm-gap")).to_have_text("9.40")
        expect(self.rows.filter(has_text="Clean2").locator("td.qm-gap")).to_have_text("8.70")
        render_count = self.studio.locator("#studio").evaluate("() => window.__rowsRenderCount")
        self.assertEqual(render_count, 1)

    def test_live_wavelens_qm_writeback_pushes_undo_sets_dirty_and_guards_close_escape(self):
        dialogs = []
        decision = {"accept": False}

        def on_dialog(dialog):
            dialogs.append(dialog.message)
            if decision["accept"]:
                dialog.accept()
            else:
                dialog.dismiss()

        self.page.on("dialog", on_dialog)
        expect(self.studio.locator("#undo")).to_be_disabled()

        # Live studio-properties message pushes undo and marks Studio dirty.
        self.page.evaluate("""() => {
            document.getElementById("studio-frame").contentWindow.postMessage({
                kind: "studio-properties",
                rows: [{ smiles: "CCO", qm_homo: -7.1, qm_lumo: 2.3, qm_gap: 9.4, qm_source: "PBE0/6-31g*" }],
            }, location.origin);
        }""")
        expect(self.studio.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("#undo")).to_be_enabled()

        # Clicking #close prompts; dismissing keeps Studio open.
        self.studio.locator("#close").click()
        self.assertEqual(len(dialogs), 1)
        self.assertIn("QM", dialogs[-1])
        expect(self.page.locator("#studio-shell")).to_be_visible()

        # Pressing Escape inside Studio prompts; dismissing keeps Studio open.
        self.studio.locator("#draw").focus()
        self.page.keyboard.press("Escape")
        self.assertEqual(len(dialogs), 2)
        expect(self.page.locator("#studio-shell")).to_be_visible()

        # Undo reverses the QM import and restores clean state (close requires no confirmation).
        self.studio.locator("#undo").click()
        expect(self.studio.locator("#studio")).not_to_have_class(re.compile(r"\bhas-qm\b"))
        expect(self.studio.locator("#undo")).to_be_disabled()
        self.studio.locator("#close").click()
        self.assertEqual(len(dialogs), 2)
        expect(self.page.locator("#studio-shell")).to_be_hidden()

        # Initial studio-start hydration with pendingQmRows does NOT mark Studio dirty or push undo.
        self.page.evaluate("""() => {
            window.__dirtyMsgs = [];
            window.__closeMsgs = 0;
            const frame = document.createElement("iframe");
            frame.id = "test-hydrated-studio";
            frame.style.width = "1000px";
            frame.style.height = "700px";
            document.body.append(frame);
            window.addEventListener("message", (e) => {
                if (e.source !== frame.contentWindow) return;
                if (e.data?.kind === "studio-ready") {
                    frame.contentWindow.postMessage({
                        kind: "studio-start",
                        target: "encode",
                        molecules: [{ name: "Seed", smiles: "CCO" }],
                        pendingQmRows: [{ smiles: "CCO", qm_homo: -7.1, qm_lumo: 2.3, qm_gap: 9.4, qm_source: "PBE0/6-31g*" }],
                    }, location.origin);
                } else if (e.data?.kind === "studio-dirty") {
                    window.__dirtyMsgs.push(e.data.dirty);
                } else if (e.data?.kind === "studio-close") {
                    window.__closeMsgs += 1;
                }
            });
            frame.src = "/static/studio.html?lang=en";
        }""")
        hydrated = self.page.frame_locator("#test-hydrated-studio")
        expect(hydrated.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        expect(hydrated.locator("#undo")).to_be_disabled()
        dirty_msgs = self.page.evaluate("() => window.__dirtyMsgs")
        self.assertNotIn(True, dirty_msgs)
        # Closing still prompts because QM columns are present.
        hydrated.locator("#close").click()
        self.assertEqual(len(dialogs), 3)
        self.assertEqual(self.page.evaluate("() => window.__closeMsgs"), 0)
        decision["accept"] = True
        hydrated.locator("#close").click()
        self.page.wait_for_function("() => window.__closeMsgs === 1")

    def test_catalog_auto_routing_cache_preserve_hits_and_rate_gate(self):
        import time

        gate_timestamps = []
        rate_limited = []

        def gated_lookup(route, payload):
            now = time.monotonic()
            if gate_timestamps and now - gate_timestamps[-1] < 0.58:
                rate_limited.append(now - gate_timestamps[-1])
                return route.fulfill(status=429, json={"detail": "Wait one second before the next lookup."})
            gate_timestamps.append(now)
            if payload["source"] == "chembl":
                return route.fulfill(json={"molecules": [{
                    "source": "chembl", "id": "CHEMBL25", "name": "Aspirin",
                    "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                    "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "url": "https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL25",
                }]})
            return route.fulfill(json={"molecules": [{
                "source": "pubchem", "id": "2244", "name": "CID 2244",
                "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            }]})

        self.lookup_hook = gated_lookup
        st = self.studio
        st.locator("#catalog").click()
        expect(st.locator("#provider")).to_have_value("pubchem")

        # Typing CHEMBL25 auto-switches provider to chembl without issuing any network call.
        st.locator("#keyword").fill("CHEMBL25")
        expect(st.locator("#provider")).to_have_value("chembl")
        self.assertEqual(self.lookups, [])

        # Submit sends matching X-ZAO-Lookup: chembl header.
        st.locator("#lookup-form button").click()
        expect(st.locator("#hits .hit")).to_have_count(1)
        expect(st.locator("#hits")).to_contain_text("Aspirin")
        self.assertEqual(self.lookups, [("POST", "chembl", {"source": "chembl", "query": "CHEMBL25"})])

        # Editing keyword to 2244 switches provider to pubchem while keeping previous hits visible.
        st.locator("#keyword").fill("2244")
        expect(st.locator("#provider")).to_have_value("pubchem")
        expect(st.locator("#hits .hit")).to_have_count(1)
        expect(st.locator("#hits")).to_contain_text("Aspirin")

        # Submitting 2244 immediately after respects the 0.6s server gate (zero HTTP 429s) and sends X-ZAO-Lookup: pubchem.
        st.locator("#lookup-form button").click()
        expect(st.locator("#hits")).to_contain_text("CID 2244")
        self.assertEqual(rate_limited, [])
        self.assertEqual(self.lookups[-1], ("POST", "pubchem", {"source": "pubchem", "query": "2244"}))
        self.assertEqual(len(self.lookups), 2)

        # Re-running cached CHEMBL25 returns immediately without any network call.
        st.locator("#keyword").fill("CHEMBL25")
        expect(st.locator("#provider")).to_have_value("chembl")
        st.locator("#lookup-form button").click()
        expect(st.locator("#hits")).to_contain_text("Aspirin")
        expect(st.locator("#source-status")).to_contain_text("cached")
        self.assertEqual(len(self.lookups), 2)

    def test_catalog_duplicate_badges_batch_add_and_sequential_2d_previews(self):
        # Give Ring (c1ccccc1) a known InChIKey in state.rows so we test both inchikey and canonical SMILES matching.
        self.studio.locator("#close").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()

        def analyze_with_inchikey(payload):
            result = analysis_fixture(payload)
            for r in result["rows"]:
                if r.get("canonical") == "c1ccccc1":
                    r["inchikey"] = "UHOVQNZJYSORNB-UHFFFAOYSA-N"
            return result

        self.analyze_hook = analyze_with_inchikey
        self.page.locator("#btn-studio-encode").click()
        expect(self.rows).to_have_count(5)

        self.lookup_hits = [
            {"source": "pubchem", "id": "702", "name": "Ethanol", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
             "smiles": "CCO", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/702"},
            {"source": "pubchem", "id": "241", "name": "BenzeneAlt", "inchikey": "UHOVQNZJYSORNB-UHFFFAOYSA-N",
             "smiles": "C1=CC=CC=C1", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/241"},
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "RYYVLZVUVIJVGH-UHFFFAOYSA-N",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
            {"source": "pubchem", "id": "3672", "name": "Ibuprofen", "inchikey": "HEFNNWSXXWATRW-UHFFFAOYSA-N",
             "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672"},
            {"source": "pubchem", "id": "1983", "name": "Acetaminophen", "inchikey": "RZVAJINKPMORJF-UHFFFAOYSA-N",
             "smiles": "CC(=O)Nc1ccc(O)cc1", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/1983"},
        ]

        # Enforce concurrency <= 2 on /api/studio/draw (matching _MAX_WORKERS = 2).
        in_flight = 0
        max_in_flight = 0
        draw_429s = 0

        def bounded_draw(route, payload):
            nonlocal in_flight, max_in_flight, draw_429s
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                if in_flight > 2:
                    draw_429s += 1
                    return route.fulfill(status=429, json={"detail": "Molecular studio is busy."})
                return route.fulfill(json=draw_fixture(payload))
            finally:
                in_flight -= 1

        self.draw_hook = bounded_draw
        st = self.studio
        st.locator("#catalog").click()
        st.locator("#keyword").fill("common")
        st.locator("#lookup-form button").click()
        hits = st.locator("#hits .hit")
        expect(hits).to_have_count(6)

        # Duplicate badges match both canonical SMILES (Ethanol -> #1) and InChIKey (BenzeneAlt -> #4).
        expect(hits.nth(0).locator(".hit-badge-dup")).to_be_visible()
        expect(hits.nth(0).locator(".hit-badge-dup")).to_contain_text("Duplicate #1")
        expect(hits.nth(1).locator(".hit-badge-dup")).to_be_visible()
        expect(hits.nth(1).locator(".hit-badge-dup")).to_contain_text("Duplicate #4")
        expect(hits.nth(2).locator(".hit-badge-dup")).to_be_hidden()

        # Preview all 6 hits with bounded concurrency <= 2 and zero HTTP 429s.
        st.locator("#catalog-preview-all").click()
        expect(st.locator("#hits .hit-preview-box img")).to_have_count(6)
        self.assertEqual(draw_429s, 0)
        self.assertLessEqual(max_in_flight, 2)

        # Select 3 hits and click Add selected -> sends exactly ONE POST /api/studio/analyze request.
        batches_before = len(self.batches)
        hits.nth(2).locator(".hit-check").check()
        hits.nth(3).locator(".hit-check").check()
        hits.nth(4).locator(".hit-check").check()
        add_selected = st.locator("#catalog-add-selected")
        expect(add_selected).to_be_enabled()
        expect(add_selected).to_have_text("Add selected (3)")
        add_selected.click()

        expect(self.rows).to_have_count(8)
        self.assertEqual(len(self.batches), batches_before + 1)
        self.assertEqual(len(self.batches[-1]["molecules"]), 3)
        expect(st.locator("#source-status")).to_contain_text("Added 3 molecules")
        expect(hits.nth(2).locator("button")).to_have_text("Added")
        expect(hits.nth(3).locator("button")).to_have_text("Added")
        expect(hits.nth(4).locator("button")).to_have_text("Added")

    def test_import_csv_nonstandard_headers_drag_drop_clear_and_conflict_resolution(self):
        st = self.studio
        st.locator("#input").click()
        expect(st.locator("#source")).to_be_visible()

        csv_bytes = b"Structure,CompoundLabel,Notes\r\nCC(=O)C,Acetone,Solvent\r\nCC(=O)O,AceticAcid,Acid\r\n"

        # Fill pasted text AND select a CSV file -> conflict banner appears with inline reset buttons.
        st.locator("#lines").fill("Ethanol,CCO")
        st.locator("#file").set_input_files({"name": "custom.csv", "mimeType": "text/csv", "buffer": csv_bytes})
        expect(st.locator("#input-conflict")).to_be_visible()
        expect(st.locator("#file-selected-bar")).to_be_visible()
        expect(st.locator("#file-selected-name")).to_have_text("custom.csv")

        # Click inline Clear pasted text to resolve conflict.
        st.locator("#conflict-clear-lines").click()
        expect(st.locator("#input-conflict")).to_be_hidden()
        expect(st.locator("#lines")).to_have_value("")

        # Non-standard CSV header ("Structure") displays inline column pickers.
        expect(st.locator("#csv-mapping")).to_be_visible()
        expect(st.locator("#csv-smiles-col")).to_have_value("Structure")
        expect(st.locator("#import-preview")).to_be_visible()
        expect(st.locator("#import-summary")).to_contain_text("2 parsed")
        expect(st.locator("#import-summary")).to_contain_text("195 / 200 remaining capacity")

        # Explicit Clear file button resets file and hides pickers.
        st.locator("#clear-file").click()
        expect(st.locator("#file-selected-bar")).to_be_hidden()
        expect(st.locator("#csv-mapping")).to_be_hidden()
        expect(st.locator("#import-preview")).to_be_hidden()

        # Drag-and-drop file selection onto #file-dropzone works and re-opens column pickers.
        st.locator("#file-dropzone").evaluate("""(el, text) => {
            const dt = new DataTransfer();
            dt.items.add(new File([text], "dropped.csv", { type: "text/csv" }));
            el.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
        }""", csv_bytes.decode("utf-8"))
        expect(st.locator("#file-selected-name")).to_have_text("dropped.csv")
        expect(st.locator("#csv-mapping")).to_be_visible()
        st.locator("#csv-name-col").select_option("CompoundLabel")

        # Import succeeds without redirecting to Encode.
        st.locator("#load-input").click()
        expect(st.locator("#source")).to_be_hidden()
        expect(self.rows).to_have_count(7)
        expect(self.rows.filter(has_text="Acetone")).to_have_count(1)
        expect(self.rows.filter(has_text="AceticAcid")).to_have_count(1)

    def test_import_capacity_preview_dedupe_and_truncate_over_200(self):
        st = self.studio
        st.locator("#input").click()
        # 5 existing rows -> remaining capacity is 195 / 200.
        # Build 210 lines: 10 duplicates of existing CCO + 200 unique molecules.
        lines = ["Dup_" + str(i) + ",CCO" for i in range(10)] + [f"New_{i},C{'C' * (i % 4)}({i})O" for i in range(200)]
        st.locator("#lines").fill("\n".join(lines))

        expect(st.locator("#import-preview")).to_be_visible()
        expect(st.locator("#import-preview")).to_have_class(re.compile(r"\bis-over\b"))
        expect(st.locator("#import-summary")).to_contain_text("210 parsed")
        expect(st.locator("#import-summary")).to_contain_text("10 duplicate")
        expect(st.locator("#import-summary")).to_contain_text("195 / 200 remaining capacity")

        # Enable skip duplicates and truncate to fit remaining capacity (195).
        st.locator("#import-dedupe").check()
        st.locator("#import-truncate").check()
        expect(st.locator("#import-preview")).not_to_have_class(re.compile(r"\bis-over\b"))
        expect(st.locator("#import-summary")).to_contain_text("will load 195")

        st.locator("#load-input").click()
        expect(st.locator("#source")).to_be_hidden()
        expect(self.rows).to_have_count(200)
        self.assertEqual(len(self.batches[-1]["molecules"]), 195)

    def test_studio_json_export_and_reimport_restores_reference_smarts_and_qm(self):
        import json

        st = self.studio
        # Set Near (CCN) as reference.
        self.rows.filter(has_text="Near").click()
        st.locator("#reference").click()
        expect(self.rows.filter(has_text="Near").locator("td").nth(2)).to_have_text("1.000")

        # Apply SMARTS filter "N".
        st.locator("#smarts").fill("N")
        st.locator("#search button[type='submit']").click()
        expect(st.locator("#matches")).to_be_checked()

        # Deliver QM values via studio-properties postMessage.
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-properties",
                rows: [
                    { smiles: "CCO", qm_gap: 5.42, qm_homo: -6.78, qm_lumo: -1.36, qm_source: "PBE0 / 6-31g*" },
                    { smiles: "CCN", qm_gap: 4.10, qm_homo: -5.65, qm_lumo: -1.55, qm_source: "PBE0 / 6-31g*" },
                    { smiles: "c1ccccc1", qm_gap: 6.25, qm_homo: -7.12, qm_lumo: -0.87, qm_source: "PBE0 / 6-31g*" },
                ],
            }, location.origin);
        }""")
        expect(st.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))

        # Uncheck Matches only so all valid rows are visible & selected for export, while keeping smarts="N".
        st.locator("#matches").uncheck()
        st.locator("#all").check()
        st.locator("#format").select_option("JSON")
        with self.page.expect_download() as download:
            st.locator("#download").click()
        exported_text = download.value.path().read_text(encoding="utf-8")
        exported = json.loads(exported_text)
        self.assertEqual(exported["format"], "zao-studio/1")
        self.assertEqual(exported["reference"], "CCN")
        self.assertEqual(exported["smarts"], "N")
        self.assertTrue(any(r.get("qm_gap") == 4.10 for r in exported["rows"]))

        # Reset Studio to Demo so we re-import into a clean state.
        self.presets_hook = lambda route: route.fulfill(json={
            "encode_presets": {"classic_drugs": {"items": [{"name": "DemoMol", "smiles": "CC"}]}}
        })
        self.page.on("dialog", lambda d: d.accept())
        st.locator("#demo").click()
        expect(self.rows).to_have_count(1)
        expect(st.locator("#studio")).not_to_have_class(re.compile(r"\bhas-qm\b"))
        expect(st.locator("#smarts")).to_have_value("")

        # Re-import exported zao-studio/1 JSON.
        st.locator("#input").click()
        st.locator("#file").set_input_files({
            "name": "zao-studio.json",
            "mimeType": "application/json",
            "buffer": exported_text.encode("utf-8"),
        })
        expect(st.locator("#import-preview")).to_be_visible()
        st.locator("#load-input").click()
        expect(st.locator("#source")).to_be_hidden()

        # Verify smarts, reference, and qm_* columns & axes are all restored.
        expect(st.locator("#smarts")).to_have_value("N")
        expect(st.locator("#studio")).to_have_class(re.compile(r"\bhas-qm\b"))
        expect(st.locator("th.qcol").first).to_be_visible()
        expect(st.locator('#axis-y option[value="qm_gap"]')).to_have_count(1)
        expect(st.locator('#axis-y option[value="qm_homo"]')).to_have_count(1)
        expect(st.locator('#axis-y option[value="qm_lumo"]')).to_have_count(1)

        # Uncheck Matches only to verify all exported rows and Near as reference (Tanimoto 1.000).
        st.locator("#matches").uncheck()
        expect(self.rows.filter(has_text="Near").locator("td").nth(2)).to_have_text("1.000")
        expect(self.rows.filter(has_text="Near").locator("td.qcol").nth(0)).to_have_text("4.10")
        expect(self.rows.filter(has_text="Near").locator("td.qcol").nth(1)).to_have_text("-5.65")
        expect(self.rows.filter(has_text="Near").locator("td.qcol").nth(2)).to_have_text("-1.55")
        expect(self.rows.filter(has_text="Ring").locator("td.qcol").nth(0)).to_have_text("6.25")

    def test_chemistry_file_import_preview_truncate_dedupe_and_submit_gating(self):
        st = self.studio
        st.locator("#input").click()
        expect(st.locator("#source")).to_be_visible()
        # Empty input gates #load-input disabled.
        expect(st.locator("#load-input")).to_be_disabled()

        # 250-record SDF upload returns first 200 molecules with total_records=250, truncated=True.
        sdf_mols = [{"name": f"Dup_{i}", "smiles": "CCO"} for i in range(10)] + [
            {"name": f"SdfNew_{i}", "smiles": f"C{'C' * (i % 4)}({i})O"} for i in range(190)
        ]

        def handle_sdf(route, truncate, _raw):
            self.assertTrue(truncate)
            return route.fulfill(json={
                "molecules": sdf_mols,
                "warnings": [],
                "total_records": 250,
                "truncated": True,
            })

        self.import_hook = handle_sdf
        st.locator("#file").set_input_files({
            "name": "batch250.sdf",
            "mimeType": "chemical/x-mdl-sdfile",
            "buffer": b"placeholder sdf content\n$$$$\n",
        })
        expect(st.locator("#import-preview")).to_be_visible()
        expect(st.locator("#import-preview")).to_have_class(re.compile(r"\bis-over\b"))
        expect(st.locator("#import-summary")).to_contain_text("250 parsed")
        expect(st.locator("#import-summary")).to_contain_text("10 duplicate")
        expect(st.locator("#import-summary")).to_contain_text("195 / 200 remaining capacity")
        expect(st.locator("#load-input")).to_be_disabled()

        # Enabling dedupe reduces effective count from 200 to 190 <= 195 and enables submit.
        st.locator("#import-dedupe").check()
        expect(st.locator("#import-preview")).not_to_have_class(re.compile(r"\bis-over\b"))
        expect(st.locator("#import-summary")).to_contain_text("will load 190")
        expect(st.locator("#load-input")).to_be_enabled()

        # Unchecking dedupe and checking truncate allows loading up to remaining capacity (195).
        st.locator("#import-dedupe").uncheck()
        expect(st.locator("#load-input")).to_be_disabled()
        st.locator("#import-truncate").check()
        expect(st.locator("#import-summary")).to_contain_text("will load 195")
        expect(st.locator("#load-input")).to_be_enabled()

        import_count_before = len(self.import_calls)
        st.locator("#load-input").click()
        expect(st.locator("#source")).to_be_hidden()
        # Reused cached parse result without issuing a duplicate /api/studio/import call.
        self.assertEqual(len(self.import_calls), import_count_before)
        expect(self.rows).to_have_count(200)
        self.assertEqual(len(self.batches[-1]["molecules"]), 195)

        # Parse error on chemistry file keeps #load-input disabled.
        self.import_hook = lambda route, _tr, _raw: route.fulfill(
            status=422, json={"detail": "A MOL file must contain only one record."}
        )
        st.locator("#input").click()
        st.locator("#file").set_input_files({
            "name": "bad.mol",
            "mimeType": "chemical/x-mdl-molfile",
            "buffer": b"bad\n$$$$\nbad\n",
        })
        expect(st.locator("#import-preview")).to_be_visible()
        expect(st.locator("#import-summary")).to_contain_text("only one record")
        expect(st.locator("#load-input")).to_be_disabled()

    def test_csv_parse_in_flight_gates_submit_and_prevents_duplicate_requests(self):
        st = self.studio
        st.locator("#input").click()
        held = []

        def hold_csv(route, _raw):
            held.append(route)

        self.parse_csv_hook = hold_csv
        csv_bytes = b"smiles,name\r\nCC(=O)C,Acetone\r\nCC(=O)O,AceticAcid\r\n"
        st.locator("#file").set_input_files({"name": "delayed.csv", "mimeType": "text/csv", "buffer": csv_bytes})

        # While parsing, preview shows parsing status and #load-input is disabled.
        expect(st.locator("#import-preview")).to_be_visible()
        expect(st.locator("#import-summary")).to_contain_text("Parsing file")
        expect(st.locator("#load-input")).to_be_disabled()
        self.assertEqual(len(self.parse_csv_calls), 1)

        # Release the in-flight parse and submit once.
        route = held.pop()
        self.parse_csv_hook = None
        route.fulfill(json={
            "columns": ["smiles", "name"],
            "row_count": 2,
            "smiles_col": "smiles",
            "target_candidates": ["name"],
            "target_profiles": {},
            "rows": [
                {"smiles": "CC(=O)C", "name": "Acetone"},
                {"smiles": "CC(=O)O", "name": "AceticAcid"},
            ],
        })
        expect(st.locator("#import-summary")).to_contain_text("2 parsed")
        expect(st.locator("#load-input")).to_be_enabled()
        st.locator("#load-input").click()
        expect(st.locator("#source")).to_be_hidden()
        self.assertEqual(len(self.parse_csv_calls), 1)
        expect(self.rows).to_have_count(7)

    def test_catalog_select_all_skips_duplicates_and_allows_manual_override(self):
        self.lookup_hits = [
            {"source": "pubchem", "id": "702", "name": "Ethanol", "inchikey": "",
             "smiles": "CCO", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/702"},
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
        ]
        st = self.studio
        st.locator("#catalog").click()
        st.locator("#keyword").fill("mixed")
        st.locator("#lookup-form button").click()
        hits = st.locator("#hits .hit")
        expect(hits).to_have_count(3)
        expect(hits.nth(0).locator(".hit-badge-dup")).to_be_visible()

        # Select all checks only non-duplicate hits (Aspirin + Caffeine = 2).
        st.locator("#catalog-select-all").check()
        expect(hits.nth(0).locator(".hit-check")).not_to_be_checked()
        expect(hits.nth(1).locator(".hit-check")).to_be_checked()
        expect(hits.nth(2).locator(".hit-check")).to_be_checked()
        expect(st.locator("#catalog-add-selected")).to_have_text("Add selected (2)")

        # Individual duplicate checkbox remains manually selectable as an override.
        hits.nth(0).locator(".hit-check").check()
        expect(hits.nth(0).locator(".hit-check")).to_be_checked()
        expect(st.locator("#catalog-add-selected")).to_have_text("Add selected (3)")

    def test_catalog_preview_concurrency_retry_backoff_and_retry_button(self):
        self.lookup_hits = [
            {"source": "pubchem", "id": "2244", "name": "Aspirin", "inchikey": "",
             "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"},
            {"source": "pubchem", "id": "2519", "name": "Caffeine", "inchikey": "",
             "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519"},
            {"source": "pubchem", "id": "3672", "name": "Ibuprofen", "inchikey": "",
             "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672"},
        ]
        held = []
        attempts = {}

        def draw_with_concurrency_and_retries(route, payload):
            smi = payload["smiles"]
            attempts[smi] = attempts.get(smi, 0) + 1
            # First two distinct requests are held simultaneously to prove concurrency == 2.
            if len(held) < 2 and attempts[smi] == 1 and smi in ("CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"):
                held.append((route, payload))
                return
            # Aspirin gets one 429 and one 503 before succeeding via automatic backoff.
            if smi == "CC(=O)Oc1ccccc1C(=O)O" and attempts[smi] == 2:
                return route.fulfill(status=503, json={"detail": "Temporary unavailable"})
            # Ibuprofen fails with 500 on first run so the Retry button is rendered, then succeeds on manual Retry.
            if smi == "CC(C)Cc1ccc(C(C)C(=O)O)cc1" and attempts[smi] == 1:
                return route.fulfill(status=500, json={"detail": "Render failed"})
            return route.fulfill(json=draw_fixture(payload))

        self.draw_hook = draw_with_concurrency_and_retries
        st = self.studio
        st.locator("#catalog").click()
        st.locator("#keyword").fill("three")
        st.locator("#lookup-form button").click()
        expect(st.locator("#hits .hit")).to_have_count(3)

        st.locator("#catalog-preview-all").click()
        # Exactly 2 concurrent requests are in flight; the 3rd waits in queue.
        for _ in range(100):
            if len(held) == 2:
                break
            self.page.wait_for_timeout(15)
        self.assertEqual(len(held), 2)
        self.assertEqual(attempts.get("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 0), 0)

        # Fulfill Aspirin with 429 (triggers retry -> 503 -> retry -> 200) and Caffeine with 200.
        r0, p0 = held.pop(0)
        r1, p1 = held.pop(0)
        if p0["smiles"] == "CC(=O)Oc1ccccc1C(=O)O":
            r0.fulfill(status=429, json={"detail": "Busy"})
            r1.fulfill(json=draw_fixture(p1))
        else:
            r1.fulfill(status=429, json={"detail": "Busy"})
            r0.fulfill(json=draw_fixture(p0))

        # Aspirin and Caffeine render imgs; Ibuprofen shows Retry button.
        expect(st.locator("#hits .hit").nth(0).locator(".hit-preview-box img")).to_have_count(1)
        expect(st.locator("#hits .hit").nth(1).locator(".hit-preview-box img")).to_have_count(1)
        retry_btn = st.locator("#hits .hit").nth(2).locator(".hit-preview-retry")
        expect(retry_btn).to_be_visible()
        self.assertGreaterEqual(attempts["CC(=O)Oc1ccccc1C(=O)O"], 3)

        # Clicking Retry recovers the failed 2D preview.
        retry_btn.click()
        expect(st.locator("#hits .hit").nth(2).locator(".hit-preview-box img")).to_have_count(1)

    def test_catalog_multi_query_paced_lookup_cache_merge_limit_and_cancel(self):
        import time

        timestamps = []
        catalog_db = {
            ("chembl", "CHEMBL25"): [{
                "source": "chembl", "id": "CHEMBL25", "name": "Aspirin",
                "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "url": "https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL25",
            }],
            ("pubchem", "2244"): [{
                "source": "pubchem", "id": "2244", "name": "Aspirin",
                "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            }],
            ("pubchem", "ibuprofen"): [{
                "source": "pubchem", "id": "3672", "name": "Ibuprofen",
                "inchikey": "HEFNNWSXXWATRW-UHFFFAOYSA-N",
                "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672",
            }],
            ("pubchem", "caffeine"): [{
                "source": "pubchem", "id": "2519", "name": "Caffeine",
                "inchikey": "RYYVLZVUVIJVGH-UHFFFAOYSA-N",
                "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/2519",
            }],
            ("pubchem", "naproxen"): [{
                "source": "pubchem", "id": "156391", "name": "Naproxen",
                "inchikey": "CMWTZPSULFXXJA-VIFPVBQESA-N",
                "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/156391",
            }],
        }

        def multi_lookup(route, payload):
            timestamps.append(time.monotonic())
            hits = catalog_db.get((payload["source"], payload["query"]), [])
            return route.fulfill(json={"molecules": hits})

        self.lookup_hook = multi_lookup
        st = self.studio
        st.locator("#catalog").click()

        # Pre-warm cache with CHEMBL25.
        st.locator("#keyword").fill("CHEMBL25")
        st.locator("#lookup-form button").click()
        expect(st.locator("#hits .hit")).to_have_count(1)
        self.assertEqual(len(self.lookups), 1)

        # Submit >10 queries -> rejected immediately without network requests.
        st.locator("#keyword").fill(", ".join(f"q{i}" for i in range(11)))
        st.locator("#lookup-form button").click()
        expect(st.locator("#source-status")).to_contain_text("10")
        self.assertEqual(len(self.lookups), 1)

        # Multi-query list: cached CHEMBL25 + uncached 2244 + uncached ibuprofen (mixed newline & comma).
        timestamps.clear()
        st.locator("#provider").select_option("pubchem")
        st.locator("#keyword").fill("CHEMBL25\n2244, ibuprofen")
        st.locator("#lookup-form button").click()
        expect(st.locator("#hits .hit")).to_have_count(3)
        expect(st.locator("#source-status")).to_contain_text("1 cached")
        # Only 2 new network requests (2244 and ibuprofen), paced >= 550 ms apart.
        self.assertEqual(len(timestamps), 2)
        self.assertGreaterEqual(timestamps[1] - timestamps[0], 0.55)
        self.assertEqual(self.lookups[-2][2], {"source": "pubchem", "query": "2244"})
        self.assertEqual(self.lookups[-1][2], {"source": "pubchem", "query": "ibuprofen"})

        # Cancel mid-batch stops cleanly and keeps hits already fetched.
        held_cancel = []

        def hold_second_lookup(route, payload):
            if payload["query"] == "naproxen":
                held_cancel.append((route, payload))
                return
            hits = catalog_db.get((payload["source"], payload["query"]), [])
            return route.fulfill(json={"molecules": hits})

        self.lookup_hook = hold_second_lookup
        lookups_before_cancel = len(self.lookups)
        st.locator("#keyword").fill("caffeine\nnaproxen\nunused_third")
        st.locator("#lookup-form button").click()
        expect(st.locator("#catalog-batch-bar")).to_be_visible()
        expect(st.locator("#hits .hit")).to_have_count(1)
        st.locator("#catalog-batch-cancel").click()
        expect(st.locator("#catalog-batch-bar")).to_be_hidden()
        expect(st.locator("#source-status")).to_contain_text("cancelled")
        expect(st.locator("#hits .hit")).to_have_count(1)
        expect(st.locator("#hits")).to_contain_text("Caffeine")
        # Never issued a request for unused_third.
        queried = [item[2]["query"] for item in self.lookups[lookups_before_cancel:]]
        self.assertNotIn("unused_third", queried)

    def test_qed_inputs_and_druglike_preset_stay_synchronized(self):
        self._load_triage_batch()
        st = self.studio
        st.locator("#toggle-ranges").click()
        expect(st.locator("#range-filters")).to_be_visible()

        # 1. Editing #qed updates #range-qed-min and #preset-druglike
        # Triage batch: RefBenz (QED 0.80, clean, 0 Ro5) and AcyclicLow (QED 0.70, clean, 0 Ro5)
        st.locator("#unique").check()
        st.locator("#passes").check()
        st.locator("#clean").check()
        st.locator("#qed").fill("0.75")
        expect(st.locator("#range-qed-min")).to_have_value("0.75")
        expect(st.locator("#preset-druglike")).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("RefBenz")

        # 2. Editing #range-qed-min updates #qed and #preset-druglike
        st.locator("#range-qed-min").fill("0.2")
        expect(st.locator("#qed")).to_have_value("0.2")
        expect(st.locator("#preset-druglike")).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(2)

        st.locator("#range-qed-min").fill("0.5")
        expect(st.locator("#qed")).to_have_value("0.5")
        expect(st.locator("#preset-druglike")).to_have_attribute("aria-pressed", "true")

        # 3. Toggling #preset-druglike off and back on syncs both inputs
        st.locator("#preset-druglike").click()
        expect(st.locator("#preset-druglike")).to_have_attribute("aria-pressed", "false")
        expect(st.locator("#qed")).to_have_value("0")
        expect(st.locator("#range-qed-min")).to_have_value("")
        expect(self.rows).to_have_count(4)

        st.locator("#preset-druglike").click()
        expect(st.locator("#preset-druglike")).to_have_attribute("aria-pressed", "true")
        expect(st.locator("#qed")).to_have_value("0.5")
        expect(st.locator("#range-qed-min")).to_have_value("0.5")
        expect(self.rows).to_have_count(2)

        # 4. Reset clears both
        st.locator("#clear").click()
        expect(st.locator("#qed")).to_have_value("0")
        expect(st.locator("#range-qed-min")).to_have_value("")
        expect(st.locator("#preset-druglike")).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(4)

    def test_inverted_range_bounds_flag_aria_invalid_and_warn_without_mutating(self):
        self._load_triage_batch()
        st = self.studio
        toggle = st.locator("#toggle-ranges")
        toggle.click()
        expect(st.locator("#range-filters")).to_be_visible()

        # Enter min > max for MW without mutating values or silently emptying table
        st.locator("#range-mw-min").fill("450")
        st.locator("#range-mw-max").fill("200")
        expect(st.locator("#range-mw-min")).to_have_value("450")
        expect(st.locator("#range-mw-max")).to_have_value("200")
        expect(st.locator("#range-mw-min")).to_have_attribute("aria-invalid", "true")
        expect(st.locator("#range-mw-max")).to_have_attribute("aria-invalid", "true")
        expect(st.locator("#range-mw-min")).to_have_attribute("aria-describedby", "range-warning")
        expect(st.locator("#range-mw-max")).to_have_attribute("aria-describedby", "range-warning")
        mw_group = st.locator('.range-group[data-range-field="mw"]')
        expect(mw_group).to_have_class(re.compile(r"\bis-invalid\b"))
        self.assertIsNone(mw_group.get_attribute("aria-invalid"))
        expect(toggle).to_have_class(re.compile(r"\bis-invalid\b"))
        expect(toggle).to_have_attribute("aria-describedby", "range-warning")
        expect(toggle).to_have_attribute("aria-expanded", "true")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).to_have_text("Ranges (1) · Invalid")
        expect(st.locator("#range-warning")).to_be_visible()
        expect(st.locator("#range-warning")).to_contain_text("Invalid range: MW")
        expect(st.locator("#caption")).to_contain_text("Invalid range (MW: min > max)")
        # Inverted MW range is not silently hiding all rows
        expect(self.rows).to_have_count(4)

        # Also validate QED when #qed > #range-qed-max
        st.locator("#qed").fill("0.8")
        st.locator("#range-qed-max").fill("0.4")
        expect(st.locator("#qed")).to_have_attribute("aria-invalid", "true")
        expect(st.locator("#qed")).to_have_attribute("aria-describedby", "range-warning")
        expect(st.locator("#range-qed-min")).to_have_attribute("aria-invalid", "true")
        expect(st.locator("#range-qed-min")).to_have_attribute("aria-describedby", "range-warning")
        expect(st.locator("#range-qed-max")).to_have_attribute("aria-invalid", "true")
        expect(st.locator("#range-qed-max")).to_have_attribute("aria-describedby", "range-warning")
        qed_group = st.locator('.range-group[data-range-field="qed"]')
        expect(qed_group).to_have_class(re.compile(r"\bis-invalid\b"))
        self.assertIsNone(qed_group.get_attribute("aria-invalid"))
        expect(toggle).to_have_text("Ranges (2) · Invalid")
        expect(st.locator("#range-warning")).to_contain_text("QED")

        # Fixing MW upper bound clears MW invalid state while QED remains flagged
        st.locator("#range-mw-max").fill("500")
        self.assertIsNone(st.locator("#range-mw-min").get_attribute("aria-invalid"))
        self.assertIsNone(st.locator("#range-mw-max").get_attribute("aria-invalid"))
        self.assertIsNone(st.locator("#range-mw-min").get_attribute("aria-describedby"))
        self.assertIsNone(st.locator("#range-mw-max").get_attribute("aria-describedby"))
        expect(mw_group).not_to_have_class(re.compile(r"\bis-invalid\b"))
        expect(st.locator("#range-warning")).to_be_visible()
        expect(st.locator("#range-warning")).not_to_contain_text("MW")
        expect(st.locator("#range-warning")).to_contain_text("QED")
        expect(toggle).to_have_attribute("aria-describedby", "range-warning")
        expect(toggle).to_have_text("Ranges (2) · Invalid")

        # Collapsing #range-filters keeps #range-warning visible and surfaces text/ARIA cue on #toggle-ranges
        toggle.click()
        expect(st.locator("#range-filters")).to_be_hidden()
        expect(toggle).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).to_have_attribute("aria-describedby", "range-warning")
        expect(toggle).to_have_text("Ranges (2) · Invalid")
        expect(st.locator("#range-warning")).to_be_visible()
        expect(st.locator("#range-warning")).to_contain_text("Invalid range: QED")

        # Resolving and re-triggering #qed conflict while collapsed updates alert visibility and toggle text
        st.locator("#qed").fill("0.2")
        expect(st.locator("#range-warning")).to_be_hidden()
        self.assertIsNone(st.locator("#qed").get_attribute("aria-invalid"))
        self.assertIsNone(st.locator("#qed").get_attribute("aria-describedby"))
        expect(toggle).not_to_have_class(re.compile(r"\bis-invalid\b"))
        self.assertIsNone(toggle.get_attribute("aria-describedby"))
        expect(toggle).to_have_text("Ranges (2)")

        st.locator("#qed").fill("0.8")
        expect(st.locator("#range-filters")).to_be_hidden()
        expect(st.locator("#range-warning")).to_be_visible()
        expect(st.locator("#range-warning")).to_contain_text("Invalid range: QED")
        expect(st.locator("#qed")).to_have_attribute("aria-invalid", "true")
        expect(st.locator("#qed")).to_have_attribute("aria-describedby", "range-warning")
        expect(toggle).to_have_class(re.compile(r"\bis-invalid\b"))
        expect(toggle).to_have_attribute("aria-describedby", "range-warning")
        expect(toggle).to_have_text("Ranges (2) · Invalid")

        # Reset removes all range validation warnings, aria-invalid, aria-describedby, and invalid toggle cue
        st.locator("#clear").click()
        expect(st.locator("#range-warning")).to_be_hidden()
        for sel in ("#qed", "#range-qed-min", "#range-qed-max", "#range-mw-min", "#range-mw-max"):
            self.assertIsNone(st.locator(sel).get_attribute("aria-invalid"))
            self.assertIsNone(st.locator(sel).get_attribute("aria-describedby"))
        expect(toggle).not_to_have_class(re.compile(r"\bis-invalid\b"))
        self.assertIsNone(toggle.get_attribute("aria-describedby"))
        self.assertIsNone(toggle.get_attribute("aria-pressed"))
        expect(toggle).to_have_text("Ranges")
        expect(self.rows).to_have_count(4)

    def test_categorical_legend_toggles_reversible_filters_and_preserves_picked(self):
        self._load_triage_batch()
        st = self.studio
        legend = st.locator("#plot-color-legend")

        # Curate a selection (RefBenz) and verify categorical legend clicks never wipe it
        self.rows.filter(has_text="RefBenz").get_by_role("checkbox").check()
        expect(st.locator("#selected")).to_contain_text("1")

        # 1. Scaffold mode: "Other / Acyclic" toggles reversible filter
        st.locator("#color-by").select_option("scaffold")
        other_btn = legend.locator('button.legend-cat-btn[data-legend-key="__other__"]')
        expect(other_btn).to_have_attribute("aria-pressed", "false")
        other_btn.click()
        expect(other_btn).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("AcyclicLow")
        expect(st.locator("#caption")).to_contain_text("Scaffold Other / Acyclic")
        expect(st.locator("#selected")).to_contain_text("1")
        # Clicking again clears filter
        other_btn.click()
        expect(other_btn).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(4)
        expect(st.locator("#selected")).to_contain_text("1")

        # 2. Lipinski mode: "1 Ro5" and "2+ Ro5" toggle reversible filters without touching picked
        st.locator("#color-by").select_option("lipinski")
        ro5_1 = legend.locator('button.legend-cat-btn[data-legend-key="ro5-1"]')
        ro5_2 = legend.locator('button.legend-cat-btn[data-legend-key="ro5-2"]')
        ro5_1.click()
        expect(ro5_1).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("BenzPains")
        expect(st.locator("#selected")).to_contain_text("1")

        ro5_2.click()
        expect(ro5_1).to_have_attribute("aria-pressed", "false")
        expect(ro5_2).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("PyrHeavy")
        expect(st.locator("#selected")).to_contain_text("1")

        ro5_2.click()
        expect(ro5_2).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(4)

        # 3. Alerts mode: "PAINS" toggles reversible filter without touching picked
        st.locator("#color-by").select_option("alerts")
        pains_btn = legend.locator('button.legend-cat-btn[data-legend-key="pains-flagged"]')
        pains_btn.click()
        expect(pains_btn).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(1)
        expect(self.rows.nth(0)).to_contain_text("BenzPains")
        expect(st.locator("#selected")).to_contain_text("1")

        # Reset clears categorical legend filter while leaving picked intact
        st.locator("#clear").click()
        expect(pains_btn).to_have_attribute("aria-pressed", "false")
        expect(self.rows).to_have_count(4)
        expect(st.locator("#selected")).to_contain_text("1")

    def test_hover_card_retries_429_via_fetch_draw_svg_and_respects_busy(self):
        st = self.studio
        card = st.locator("#plot-hover-card")

        # 1. Transient HTTP 429 on hover retries via fetchDrawSvg() and renders once slot frees up
        attempts = {"count": 0}

        def flaky_hover_draw(route, payload):
            if payload["smiles"] == "CCN":
                attempts["count"] += 1
                if attempts["count"] <= 2:
                    return route.fulfill(status=429, json={"detail": "Busy"})
            return route.fulfill(json=draw_fixture(payload))

        self.draw_hook = flaky_hover_draw
        near_marker = st.locator('#plot .plot-point[data-index="2"]')
        near_marker.focus()
        expect(card).to_be_visible()
        expect(card.locator(".hover-thumb img")).to_have_count(1)
        self.assertEqual(attempts["count"], 3)

        # 2. While Studio is busy (active SMARTS match), hovering an uncached point shows Busy label and fires no draw call
        self.draw_hook = None
        held_match = []
        self.match_hook = lambda route, payload: held_match.append((route, payload))
        st.locator("#smarts").fill("c1ccccc1")
        st.locator('#search button[type="submit"]').click()
        expect(st.locator("#studio")).to_have_attribute("aria-busy", "true")

        draws_before = len(self.draws)
        ring_marker = st.locator('#plot .plot-point[data-index="3"]')
        ring_marker.focus()
        expect(card).to_be_visible()
        expect(card.locator(".hover-thumb")).to_contain_text("Busy")
        self.page.wait_for_timeout(280)
        self.assertEqual(len(self.draws), draws_before)

        route, payload = held_match.pop()
        self.match_hook = None
        route.fulfill(json=match_fixture(payload))
        expect(st.locator("#studio")).to_have_attribute("aria-busy", "false")

    def test_scaffold_strip_expands_beyond_12_keeps_active_visible_and_filters_acyclic(self):
        st = self.studio
        molecules = [{"name": f"Ring_{i:02d}", "smiles": f"C{'C' * i}c1ccccc1"} for i in range(15)]
        molecules.extend([
            {"name": "Acyclic_1", "smiles": "CCO"},
            {"name": "Acyclic_2", "smiles": "CCCO"},
        ])

        def many_scaffolds_fixture(req):
            rows = []
            for i, item in enumerate(req["molecules"]):
                is_acyclic = item["name"].startswith("Acyclic_")
                rows.append({
                    "index": i,
                    "name": item["name"],
                    "smiles": item["smiles"],
                    "valid": True,
                    "canonical": item["smiles"],
                    "formula": "C8H10",
                    "inchi": "",
                    "inchikey": f"KEY{i:02d}",
                    "charge": 0,
                    "mw": 100 + i * 10,
                    "exact_mass": 100 + i * 10,
                    "logp": 1.0 + i * 0.1,
                    "tpsa": 20.0,
                    "hbd": 0,
                    "hba": 1,
                    "rotors": 1,
                    "fsp3": 0.4,
                    "heavy_atoms": 8,
                    "scaffold": "" if is_acyclic else f"c1cccc(C{i:02d})c1",
                    "unspecified_stereo": 0,
                    "alerts": [],
                    "lipinski_violations": 0,
                    "qed": 0.7,
                    "similarity": None,
                    "bits": [i, 100 + i],
                    "duplicate_of": None,
                    "match": None,
                    "matched_atoms": [],
                    "svg": "",
                })
            return {"rows": rows}

        self.analyze_hook = many_scaffolds_fixture
        self.page.evaluate(
            """(molecules) => {
                const frame = document.getElementById("studio-frame");
                frame.contentWindow.postMessage({ kind: "studio-batch", molecules }, location.origin);
            }""",
            molecules,
        )
        expect(self.rows).to_have_count(17)

        strip = st.locator("#scaffold-strip")
        expect(st.locator("#scaffold-strip-count")).to_contain_text("15 scaffolds")
        expect(st.locator("#scaffold-strip-count")).to_contain_text("2 acyclic")
        strip.locator("summary").click()

        ring_chips = st.locator("#scaffold-chips .scaffold-chip")
        acyclic_chip = st.locator("#scaffold-chips .scaffold-chip-acyclic")
        toggle_btn = st.locator("#scaffold-toggle-all")

        expect(ring_chips).to_have_count(12)
        expect(acyclic_chip).to_have_count(1)
        expect(toggle_btn).to_have_text("Show all (15)")
        expect(toggle_btn).to_have_attribute("aria-expanded", "false")

        # Expand past 12 scaffolds
        toggle_btn.click()
        expect(ring_chips).to_have_count(15)
        expect(toggle_btn).to_have_text("Show top 12")
        expect(toggle_btn).to_have_attribute("aria-expanded", "true")

        # Activate the 15th scaffold, then collapse -> active scaffold stays visible
        last_chip = ring_chips.nth(14)
        last_scaffold = last_chip.get_attribute("data-scaffold")
        last_chip.click()
        expect(self.rows).to_have_count(1)
        toggle_btn.click()
        expect(toggle_btn).to_have_attribute("aria-expanded", "false")
        active_chip = st.locator(f'#scaffold-chips .scaffold-chip[data-scaffold="{last_scaffold}"]')
        expect(active_chip).to_have_count(1)
        expect(active_chip).to_have_attribute("aria-pressed", "true")

        # Filter to acyclic molecules directly
        acyclic_chip.click()
        expect(acyclic_chip).to_have_attribute("aria-pressed", "true")
        expect(self.rows).to_have_count(2)
        expect(st.locator("#caption")).to_contain_text("Scaffold Acyclic")

        # Reset clears scaffold filter
        st.locator("#clear").click()
        expect(self.rows).to_have_count(17)
        expect(acyclic_chip).to_have_attribute("aria-pressed", "false")

    def test_standardize_for_wavelens_neutralize_inspector_and_undo(self):
        def salt_batch(req):
            rows = []
            for i, item in enumerate(req["molecules"]):
                smi = item["smiles"]
                charge = -1 if smi == "CC(=O)[O-]" else (1 if smi == "C[N+](C)(C)C" else 0)
                formula = "C2H4O2" if smi == "CC(=O)O" else ("C4H12N+" if smi == "C[N+](C)(C)C" else "C2H6O")
                rows.append({
                    **item, "index": i, "valid": True, "canonical": smi, "formula": formula,
                    "inchi": "", "inchikey": f"K{i}", "charge": charge, "mw": 60.0 + i,
                    "exact_mass": 60.0 + i, "logp": 0.5, "tpsa": 37.3, "hbd": 1, "hba": 2,
                    "rotors": 0, "fsp3": 0.5, "heavy_atoms": 4, "scaffold": "",
                    "unspecified_stereo": 0, "alerts": [], "lipinski_violations": 0,
                    "qed": 0.65, "similarity": None, "bits": [i + 1, i + 10],
                    "duplicate_of": None, "match": None, "matched_atoms": [], "svg": "",
                })
            return {"rows": rows}

        inspect_calls = []

        def inspect_route(route):
            data = route.request.post_data_json
            inspect_calls.append(data)
            route.fulfill(json={
                "formula": "C2H4O2", "ph_min": data["ph_min"], "ph_max": data["ph_max"],
                "peaks": [{"nominal": 60, "mass": 60.021129, "intensity": 100}],
                "variants": [{"smiles": "CC(=O)O", "formula": "C2H4O2", "charge": 0}],
            })

        self.analyze_hook = salt_batch
        self.page.route("**/api/studio/inspect", inspect_route)
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            frame.contentWindow.postMessage({
                kind: "studio-batch",
                molecules: [
                    { name: "NaAcetate", smiles: "CC(=O)[O-].[Na+]" },
                    { name: "AcetateIon", smiles: "CC(=O)[O-]" },
                    { name: "QuatSalt", smiles: "C[N+](C)(C)C.[Cl-]" },
                    { name: "CleanRef", smiles: "CCO" },
                ],
            }, location.origin);
        }""")
        expect(self.rows).to_have_count(4)

        # Attach QM column to CleanRef so we verify preservation across standardization.
        self.page.evaluate("""() => {
            document.getElementById("studio-frame").contentWindow.postMessage({
                kind: "studio-properties",
                rows: [{ smiles: "CCO", qm_homo: -7.1, qm_lumo: 2.3, qm_gap: 9.4, qm_source: "PBE0/6-31g*" }],
            }, location.origin);
        }""")
        expect(self.rows.filter(has_text="CleanRef").locator("td.qm-gap")).to_have_text("9.40")

        # 1. Detail notice on AcetateIon offers Neutralize charge and updates in place with Undo.
        self.rows.filter(has_text="AcetateIon").click()
        expect(self.studio.locator("#neutralize-charge")).to_be_visible()
        self.studio.locator("#neutralize-charge").click()
        expect(self.studio.locator("#strings")).to_contain_text("CC(=O)O")
        expect(self.studio.locator("#neutralize-charge")).to_have_count(0)
        expect(self.studio.locator("#status")).to_contain_text("Neutralized 1 row")
        self.studio.locator("#undo").click()
        expect(self.studio.locator("#strings")).to_contain_text("CC(=O)[O-]")
        expect(self.studio.locator("#neutralize-charge")).to_be_visible()

        # 2. Chemistry Inspector on NaAcetate offers inline Standardize for WaveLens and runs inspection.
        self.rows.filter(has_text="NaAcetate").click()
        self.studio.locator("#inspect").click()
        expect(self.studio.locator("#inspect-standardize")).to_be_visible()
        self.studio.locator("#inspect-standardize").click()
        expect(self.studio.locator("#inspect-peaks")).to_contain_text("60.021129")
        self.assertEqual(len(inspect_calls), 1)
        self.assertEqual(inspect_calls[0]["smiles"], "CC(=O)O")
        self.page.keyboard.press("Escape")
        # Undo restores NaAcetate back to salt before batch test.
        self.studio.locator("#undo").click()
        expect(self.studio.locator("#strings")).to_contain_text("CC(=O)[O-].[Na+]")

        # 3. Batch Standardize for WaveLens standardizes salts + ions, reports permanent charge, preserves QM, and supports Undo.
        self.studio.locator("#all").check()
        expect(self.studio.locator("#standardize-wavelens-batch")).to_be_visible()
        self.studio.locator("#standardize-wavelens-batch").click()
        expect(self.studio.locator("#status")).to_contain_text("Standardized 3 rows")
        expect(self.studio.locator("#status")).to_contain_text("2 neutralized, 1 permanently charged")
        expect(self.rows.filter(has_text="CleanRef").locator("td.qm-gap")).to_have_text("9.40")
        expect(self.rows.filter(has_text="NaAcetate").locator(".qm-tag")).to_have_count(0)
        expect(self.rows.filter(has_text="AcetateIon").locator(".qm-tag")).to_have_count(0)
        expect(self.rows.filter(has_text="QuatSalt").locator(".qm-tag")).to_have_attribute("title", re.compile(r"Non-neutral charge"))
        self.assertEqual(len(self.standardizations[-1]["molecules"]), 3)

        # Undo restores original structures and QM values in one step.
        self.studio.locator("#undo").click()
        expect(self.rows.filter(has_text="NaAcetate").locator(".qm-tag")).to_have_attribute("title", re.compile(r"Disconnected salt"))
        expect(self.rows.filter(has_text="CleanRef").locator("td.qm-gap")).to_have_text("9.40")

    def test_composite_mpo_score_sorting_trim_to_12_and_guided_triage_profiles(self):
        def triage_16(req):
            rows = []
            for i, item in enumerate(req["molecules"]):
                is_high = i >= 12
                is_salt = i == 0
                is_alert = i in (1, 2)
                rows.append({
                    **item, "index": i, "valid": True, "canonical": item["smiles"],
                    "formula": "C8H10N4O2", "inchi": "", "inchikey": f"M{i}", "charge": 0,
                    "mw": 180.0 + i, "exact_mass": 180.0 + i, "logp": 1.2, "tpsa": 45.0,
                    "hbd": 1, "hba": 3, "rotors": 2, "fsp3": 0.4, "heavy_atoms": 12,
                    "scaffold": "c1ccccc1" if is_high else "C1CCCCC1",
                    "unspecified_stereo": 0,
                    "alerts": ["catechol"] if is_alert else [],
                    "lipinski_violations": 2 if i in (3, 4) else 0,
                    "qed": 0.92 if is_high else 0.30,
                    "similarity": None, "bits": [i + 1, i + 100],
                    "duplicate_of": None, "match": None, "matched_atoms": [], "svg": "",
                })
            return {"rows": rows}

        self.analyze_hook = triage_16
        self.page.evaluate("""() => {
            const frame = document.getElementById("studio-frame");
            const molecules = Array.from({ length: 16 }, (_, i) => ({
                name: i >= 12 ? `TopLead_${i - 11}` : (i === 0 ? "SaltBad" : `LowMol_${i}`),
                smiles: i === 0 ? "CCN.Cl" : "C".repeat(i + 2) + "O",
            }));
            frame.contentWindow.postMessage({ kind: "studio-batch", molecules }, location.origin);
        }""")
        expect(self.rows).to_have_count(16)

        # 1. MPO column shows 0-100 score with accessible breakdown disclosure and sorts descending on click.
        top_cell = self.rows.filter(has_text="TopLead_1").locator("td.mpo-score")
        top_btn = top_cell.locator("button.mpo-score-btn")
        expect(top_cell).to_have_text("97")
        self.assertIsNone(top_cell.get_attribute("title"))
        expect(top_btn).to_have_attribute("aria-expanded", "false")
        expect(top_btn).to_have_attribute("aria-controls", "mpo-breakdown-popover")
        top_btn.click()
        popover = self.studio.locator("#mpo-breakdown-popover")
        expect(popover).to_be_visible()
        expect(popover).to_have_text(re.compile(r"MPO 97/100.*QED 37/40.*Ro5 20/20.*WaveLens 20/20"))
        expect(top_btn).to_have_attribute("aria-expanded", "true")
        expect(top_btn).to_have_attribute("aria-describedby", "mpo-breakdown-popover")
        self.studio.locator('button[data-sort="mpo_score"]').click()
        expect(popover).to_be_hidden()
        expect(self.rows.nth(0)).to_contain_text("TopLead_1")

        # Reset sort to original table order, select all 16, and click Trim to 12.
        self.studio.locator("#clear").click()
        expect(self.rows.nth(0)).to_contain_text("SaltBad")
        self.studio.locator("#all").check()
        expect(self.studio.locator("#selected")).to_have_text("Selected 16 / 16")
        self.studio.locator("#trim-wavelens").click()
        expect(self.studio.locator("#selected")).to_have_text("Selected 12 / 16")
        expect(self.rows.filter(has_text="SaltBad").get_by_role("checkbox")).not_to_be_checked()
        # High-MPO rows at the bottom of the table must be selected (not table-order slicing).
        for n in range(1, 5):
            expect(self.rows.filter(has_text=f"TopLead_{n}").get_by_role("checkbox")).to_be_checked()

        # 2. Guided triage profile: Drug-Like Lead Triage selects only the 4 drug-like WaveLens-ready leads.
        self.studio.locator("#triage-druglike-lead").click()
        expect(self.rows).to_have_count(4)
        expect(self.studio.locator("#selected")).to_have_text("Selected 4 / 4")
        expect(self.studio.locator("#status")).to_contain_text("Drug-Like Lead Triage: selected 4 diverse top-ranked molecules")

        # 3. Guided triage profile: WaveLens Ready + Diverse selects 12 diverse eligible molecules sorted by MPO.
        self.studio.locator("#triage-wavelens-diverse").click()
        expect(self.rows).to_have_count(15)
        expect(self.studio.locator("#selected")).to_have_text("Selected 12 / 15")
        expect(self.rows.nth(0)).to_contain_text("TopLead_1")
        expect(self.studio.locator("#status")).to_contain_text("WaveLens Ready + Diverse: selected 12 diverse top-ranked molecules")

        # 4. Existing manual controls (#clear, #preset-druglike, #preset-wavelens, #pick) stay intact.
        self.studio.locator("#clear").click()
        expect(self.rows).to_have_count(16)
        self.studio.locator("#preset-druglike").click()
        expect(self.rows).to_have_count(4)
        self.studio.locator("#k").fill("2")
        self.studio.locator("#pick").click()
        expect(self.studio.locator("#selected")).to_have_text("Selected 2 / 4")

    def test_mpo_breakdown_disclosure_accessible_table_and_detail(self):
        expect(self.rows).to_have_count(5)
        popover = self.studio.locator("#mpo-breakdown-popover")

        # 1. Valid row in molecule table uses a native button disclosure without hover-only title attributes.
        seed_row = self.rows.filter(has_text="Seed")
        seed_cell = seed_row.locator("td.mpo-score")
        seed_btn = seed_cell.locator("button.mpo-score-btn")
        expect(seed_btn).to_have_text("80")
        expect(seed_btn).to_have_attribute("type", "button")
        expect(seed_btn).to_have_attribute("aria-expanded", "false")
        expect(seed_btn).to_have_attribute("aria-controls", "mpo-breakdown-popover")
        expect(seed_btn).to_have_attribute("aria-label", re.compile(r"MPO 80/100.*Seed"))
        self.assertIsNone(seed_cell.get_attribute("title"))
        self.assertIsNone(seed_btn.get_attribute("title"))
        self.assertIsNone(seed_btn.get_attribute("aria-describedby"))

        # 2. Invalid row renders plain dash with no button and no title attribute.
        broken_cell = self.rows.filter(has_text="Broken").locator("td.mpo-score")
        expect(broken_cell).to_have_text("—")
        expect(broken_cell.locator("button")).to_have_count(0)
        self.assertIsNone(broken_cell.get_attribute("title"))

        # 3. Keyboard Enter opens the popover; Escape closes it without moving focus or closing Studio.
        seed_btn.focus()
        expect(seed_btn).to_be_focused()
        self.page.keyboard.press("Enter")
        expect(popover).to_be_visible()
        expect(popover).to_have_text(re.compile(r"MPO 80/100.*QED 20/40.*Ro5 20/20.*No alerts 20/20.*WaveLens 20/20"))
        expect(seed_btn).to_have_attribute("aria-expanded", "true")
        expect(seed_btn).to_have_attribute("aria-describedby", "mpo-breakdown-popover")

        # Verify popover is clamped inside the iframe viewport and not clipped by .grid-scroll.
        box = popover.bounding_box()
        self.assertIsNotNone(box)
        self.assertGreater(box["width"], 0)
        self.assertGreater(box["height"], 0)
        self.assertGreaterEqual(box["x"], 0)
        self.assertGreaterEqual(box["y"], 0)

        self.page.keyboard.press("Escape")
        expect(popover).to_be_hidden()
        expect(seed_btn).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(seed_btn.get_attribute("aria-describedby"))
        expect(seed_btn).to_be_focused()
        expect(self.page.locator("#studio-frame")).to_be_visible()

        # 4. Keyboard Space on table MPO button toggles disclosure without toggling row selection.
        expect(self.studio.locator("#selected")).to_have_text("Selected 0 / 4")
        self.page.keyboard.press("Space")
        expect(popover).to_be_visible()
        expect(seed_btn).to_have_attribute("aria-expanded", "true")
        expect(seed_row.get_by_role("checkbox")).not_to_be_checked()
        expect(self.studio.locator("#selected")).to_have_text("Selected 0 / 4")
        self.page.keyboard.press("Space")
        expect(popover).to_be_hidden()
        expect(seed_btn).to_have_attribute("aria-expanded", "false")
        expect(seed_row.get_by_role("checkbox")).not_to_be_checked()

        # 5. Detail panel #stats MPO item uses the shared disclosure button without div.title.
        stat_pair = self.studio.locator("#stats > div", has=self.studio.locator("dt", has_text="MPO"))
        self.assertIsNone(stat_pair.get_attribute("title"))
        stat_btn = stat_pair.locator("dd button.mpo-score-btn")
        expect(stat_btn).to_have_text("80 / 100")
        expect(stat_btn).to_have_attribute("aria-expanded", "false")
        expect(stat_btn).to_have_attribute("aria-controls", "mpo-breakdown-popover")
        self.assertIsNone(stat_btn.get_attribute("title"))

        stat_btn.focus()
        self.page.keyboard.press("Enter")
        expect(popover).to_be_visible()
        expect(popover).to_have_text(re.compile(r"MPO 80/100.*QED 20/40.*Ro5 20/20.*No alerts 20/20.*WaveLens 20/20"))
        expect(stat_btn).to_have_attribute("aria-expanded", "true")
        expect(stat_btn).to_have_attribute("aria-describedby", "mpo-breakdown-popover")

        # Clicking outside dismisses the popover and resets aria-expanded.
        self.studio.locator("#name").click()
        expect(popover).to_be_hidden()
        expect(stat_btn).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(stat_btn.get_attribute("aria-describedby"))
