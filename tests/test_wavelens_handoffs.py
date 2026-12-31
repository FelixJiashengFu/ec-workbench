"""Regression and Playwright E2E tests for WaveLens handoffs, merge-safe QM writeback, and parked-Studio guard."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from tests.test_studio_browser import analysis_fixture, draw_fixture
from tests.test_wavelens_browser import BrowserCase

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    expect = None
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"


class WaveLensHandoffStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = (STATIC / "index.html").read_text(encoding="utf-8")
        cls.app = (STATIC / "app.js").read_text(encoding="utf-8")
        cls.studio_html = (STATIC / "studio.html").read_text(encoding="utf-8")
        cls.studio_js = (STATIC / "studio.js").read_text(encoding="utf-8")
        cls.wl_html = (STATIC / "wavelens.html").read_text(encoding="utf-8")
        cls.wl_start = (STATIC / "wavelens" / "start.mjs").read_text(encoding="utf-8")
        cls.wl_calc = (STATIC / "wavelens" / "calculate.mjs").read_text(encoding="utf-8")
        cls.wl_dialogs = (STATIC / "wavelens" / "dialogs.mjs").read_text(encoding="utf-8")

    def test_bridge_bar_wavelens_buttons_exist_and_are_wired(self):
        button_ids = (
            "btn-encode-to-wavelens",
            "btn-pred-to-wavelens",
            "btn-scaffold-to-wavelens",
            "btn-send-zao-wavelens",
            "btn-search-to-wavelens",
            "btn-cluster-to-wavelens",
            "btn-cluster-member-to-wavelens",
        )
        for btn_id in button_ids:
            self.assertIn(f'id="{btn_id}"', self.index)
            self.assertIn(btn_id, self.app)
        self.assertIn('if (target === "wavelens")', self.app)
        self.assertIn("WAVELENS_BATCH_LIMIT = 12", self.app)

    def test_single_molecule_plot_in_studio_controls_exist(self):
        self.assertIn('id="plot-single-studio"', self.wl_html)
        self.assertIn('id="plot-batch-studio"', self.wl_html)
        self.assertIn("singleStudioPayload", self.wl_start)
        self.assertIn("syncStudioPlot", self.wl_start)
        self.assertIn("onResult", self.wl_calc)
        self.assertIn("onBatchResults", self.wl_calc)
        self.assertIn("requestOpenStudio", self.app)
        self.assertIn("pendingQmRows", self.app)
        self.assertIn("pendingQmRows", self.studio_js)

    def test_studio_merge_safe_and_clear_qm_controls_exist(self):
        self.assertIn('id="clear-qm"', self.studio_html)
        self.assertIn('id="qm-notice"', self.studio_html)
        self.assertIn("quantumFields", self.studio_js)
        self.assertIn("clear-qm", self.studio_js)

    def test_parked_studio_pill_and_reconciliation_dialog_exist(self):
        for el_id in (
            "studio-parked-pill",
            "btn-studio-parked-resume",
            "btn-studio-parked-discard",
            "studio-parked-dialog",
            "studio-parked-summary",
            "studio-parked-opt-resume",
            "studio-parked-opt-replace",
            "studio-parked-cancel",
        ):
            self.assertIn(f'id="{el_id}"', self.index)
            self.assertIn(el_id, self.app)

    def test_wavelens_snapshot_inline_confirm_and_origin_panel_wiring(self):
        self.assertIn('"panel-wavelens": ["wavelensState"]', self.app)
        self.assertIn("normalizeWaveLensSnapshot", self.app)
        self.assertIn("normalizeWaveLensBatchRun", self.app)
        self.assertIn('msg?.kind === "wl-snapshot"', self.app)
        self.assertIn("trainHasData: hasTrainData()", self.app)
        self.assertIn("wavelensOriginPanel", self.app)
        self.assertNotIn('confirm(t("wavelens.replace"))', self.app)

        self.assertIn("restoreFromSnapshot", self.wl_start)
        self.assertIn('msg.kind === "wl-snapshot"', self.wl_start)
        self.assertIn("deferRender", self.wl_start)
        self.assertIn("schedule(!isoLocked)", self.wl_start)
        self.assertIn('calc.open(null, { preferDataset: "ifUnset", viewerMode: mode })', self.wl_start)
        for field in (
            "iso",
            "isoLocked",
            "resolution",
            "operation",
            "align",
            "interpolate",
            "mapLimit",
            "opacity",
            "wire",
            "style",
            "slicePlane",
            "sliceLayer",
        ):
            self.assertIn(field, self.wl_start)
            self.assertIn(field, self.app)
        self.assertIn("trainHasData", self.wl_start)
        self.assertIn("restoreByJobId", self.wl_calc)
        self.assertIn("exportBatchState", self.wl_calc)
        self.assertIn("hydrateBatchState", self.wl_calc)
        self.assertIn("targets-overwrite-confirm", self.wl_dialogs)
        self.assertIn("targets-confirm-replace", self.wl_dialogs)
        self.assertIn("targets-cancel-replace", self.wl_dialogs)


def _water_molblock():
    return (
        "Water\n  RDKit\n\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.7570    0.5860    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   -0.7570    0.5860    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n  1  3  1  0\nM  END\n"
    )


def _conformer_payload(smiles: str):
    return {
        "canonical": smiles,
        "charge": 0,
        "radical_electrons": 0,
        "unspecified_stereo": 0,
        "method": "MMFF94",
        "conformers": [
            {"index": 0, "relative_energy": 0.0, "converged": True, "molblock": _water_molblock()},
        ],
    }


@unittest.skipUnless(sync_playwright, "install Playwright to run browser E2E checks")
class WaveLensHandoffBrowserTests(BrowserCase):
    desktop = True

    def serve(self, route):
        req = route.request
        path = urlsplit(req.url).path
        if path == "/api/system":
            return route.fulfill(
                json={
                    "app_version": "0.8.0",
                    "engines": {"windows": {"available": True}, "wsl2": {"available": False}},
                    "telemetry": {},
                    "models": [],
                    "libraries": [],
                    "active_jobs": 0,
                    "queued_jobs": 0,
                }
            )
        if path in {"/api/jobs", "/api/history", "/api/queue"}:
            return route.fulfill(json={"jobs": [], "runs": [], "active": 0, "queued": 0})
        if path == "/api/system/telemetry":
            return route.fulfill(json={})
        if path == "/api/libraries/best-match":
            return route.fulfill(json={"best": None})
        if path == "/api/studio/analyze":
            return route.fulfill(json=analysis_fixture(req.post_data_json))
        if path == "/api/studio/draw":
            return route.fulfill(json=draw_fixture(req.post_data_json))
        if path == "/api/studio/conformers":
            body = req.post_data_json or {}
            smiles = body.get("smiles", "O")
            self.conformer_requests.append(smiles)
            if self.conformer_override is not None:
                override = self.conformer_override(body)
                if override is not None:
                    return route.fulfill(**override)
            return route.fulfill(json=_conformer_payload(smiles))
        if path == "/api/studio/preflight":
            body = req.post_data_json or {}
            if self.preflight_override is not None:
                return route.fulfill(json=self.preflight_override(body))
            basis = body.get("basis", "6-31g*")
            ao_map = {"sto-3g": 7, "6-31g*": 18, "def2-svp": 24}
            rows = [
                {
                    "index": idx,
                    "name": m.get("name", f"Mol_{idx + 1}"),
                    "smiles": m.get("smiles", ""),
                    "canonical": m.get("smiles", ""),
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
                for idx, m in enumerate(body.get("molecules", []))
            ]
            return route.fulfill(json={"basis": basis, "rows": rows})
        if path == "/api/quantum/status":
            return route.fulfill(json={"configured": True})
        if path == "/api/quantum/calculate":
            payload = req.post_data_json
            self.submitted.append(payload)
            return route.fulfill(status=202, json={"job_id": f"qm-{len(self.submitted)}"})
        if path.startswith("/api/jobs/qm-"):
            if self.job_override is not None:
                override = self.job_override(path, req)
                if override is not None:
                    return route.fulfill(**override)
            idx = int(path.rsplit("-", 1)[1]) - 1
            submitted = self.submitted[idx]
            data = json.loads((STATIC / "wavelens/samples/water.json").read_bytes())
            data["name"] = submitted.get("name") or data["name"]
            data["smiles"] = submitted.get("smiles") or "O"
            data["method"] = submitted.get("method") or "PBE0"
            data["basis"] = submitted.get("basis") or "6-31g*"
            data["geometry"] = submitted.get("geometry") or "ETKDGv3 · MMFF94 #1"
            return route.fulfill(json={"status": "done", "result": data})
        if path == "/api/encode":
            payload = req.post_data_json or {}
            smiles_list = payload.get("smiles") or []
            names = payload.get("names") or [f"Mol_{i + 1}" for i in range(len(smiles_list))]
            self.encode_result = {
                "status": "done",
                "result": {
                    "valid_count": len(smiles_list),
                    "total_count": len(smiles_list),
                    "dim": 768,
                    "elapsed_sec": 0.2,
                    "peak_vram_mib": 0,
                    "engine": "windows",
                    "conformer_backend": "rdkit",
                    "output_npy_name": "test_lib.npy",
                    "output_csv_name": "test_lib.csv",
                    "rows": [
                        {
                            "index": i,
                            "name": names[i],
                            "smiles": smiles_list[i],
                            "ok": True,
                            "norm": 1.0,
                            "preview": [0.1, 0.2, 0.3, 0.4],
                        }
                        for i in range(len(smiles_list))
                    ],
                },
            }
            return route.fulfill(status=202, json={"job_id": "enc-1"})
        if path == "/api/jobs/enc-1":
            return route.fulfill(json=self.encode_result)
        if path == "/api/inspect":
            body = req.post_data_json or {}
            smiles_list = body.get("smiles") or []
            return route.fulfill(
                json={
                    "items": [
                        {
                            "index": i,
                            "smiles": s,
                            "valid": True,
                            "canonical_smiles": s,
                            "eligible": True,
                            "mw": 46.07,
                            "atoms_with_h": 9,
                            "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
                        }
                        for i, s in enumerate(smiles_list)
                    ],
                    "inspected": len(smiles_list),
                    "total_received": len(smiles_list),
                }
            )
        if path == "/api/decimer/status":
            return route.fulfill(
                json={
                    "available": True,
                    "endpoint": "https://decimer.ai",
                    "max_bytes": 10 * 1024 * 1024,
                    "max_pages": 10,
                }
            )
        if path == "/api/decimer/recognize":
            done_event = {
                "type": "done",
                "results": [
                    {
                        "page": 1,
                        "index": 0,
                        "smiles": "CCN",
                        "confidence": 0.96,
                        "is_structure": True,
                        "valid": True,
                    }
                ],
                "warnings": [],
                "truncated": False,
                "structures_dropped": 0,
            }
            return route.fulfill(
                status=200,
                content_type="application/x-ndjson",
                body=json.dumps(done_event) + "\n",
            )
        if path in {"/api/libraries", "/api/presets", "/api/preflight"}:
            return route.fulfill(json={})
        self.issues.append(path)
        return route.abort()

    def setUp(self):
        super().setUp()
        self.submitted = []
        self.conformer_requests = []
        self.encode_result = None
        self.preflight_override = None
        self.conformer_override = None
        self.job_override = None
        p = self.page
        p.route("**/api/**", self.serve)
        p.goto(self.base + "?lang=en&theme=light")
        expect(p.locator("#encode-smiles-input")).to_be_visible()
        self.studio = p.frame_locator("#studio-frame")
        self.lens = p.frame_locator("#wavelens-frame")

    def test_workbench_bridge_bar_handoff_single_batch_and_limit(self):
        p, wl = self.page, self.lens
        # Encode 15 molecules so Encode selection bridge bar is populated
        lines = "\n".join(f"Mol_{i + 1},{'C' * (i + 1)}" for i in range(15))
        p.locator("#encode-smiles-input").fill(lines)
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()
        expect(p.locator("#btn-encode-to-wavelens")).to_be_visible()

        # >12 selected: shows limit toast with "Send first 12" action button
        p.locator("#btn-encode-to-wavelens").click()
        toast = p.locator("#global-toast")
        expect(toast).to_be_visible()
        expect(toast).to_contain_text("12")
        action_btn = toast.locator(".toast-action-btn")
        expect(action_btn).to_be_visible()
        action_btn.click()

        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        expect(wl.locator("#dialog tbody tr")).to_have_count(12)
        wl.locator("#dismiss").click()

        # Single molecule handoff: select only row 0
        p.locator("#tab-btn-encode").click()
        p.locator("#btn-encode-clear").click()
        p.locator("#encode-result-tbody input.encode-row-check").first.check()
        p.locator("#btn-encode-to-wavelens").click()
        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        expect(wl.locator('#dialog input[aria-label="SMILES"]')).to_have_value("C")
        wl.locator("#dismiss").click()

    def test_single_molecule_pyscf_and_browser_rhf_plot_in_studio(self):
        p, st, wl = self.page, self.studio, self.lens
        p.locator("#encode-smiles-input").fill("Water,O\nEthanol,CCO")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)

        # Single-molecule PySCF run from Studio
        st.locator("#quantum").click()
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        run_btn = wl.get_by_role("button", name="Run PySCF")
        expect(run_btn).to_be_enabled(timeout=60000)
        expect(wl.locator("#plot-single-studio")).to_be_hidden()
        run_btn.click()
        expect(wl.locator("#system option:checked")).to_have_text("Water", timeout=60000)
        expect(wl.locator("#plot-single-studio")).to_be_visible(timeout=60000)
        wl.locator("#plot-single-studio").click()

        expect(p.locator("#studio-shell")).to_be_visible()
        expect(p.locator("#studio-parked-pill")).to_be_hidden()
        expect(st.locator("#axis-y")).to_have_value("qm_gap")
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(1)
        expect(st.locator("#clear-qm")).to_be_visible()
        expect(st.locator("#qm-notice")).to_be_hidden()

        # Single-molecule Browser RHF run from Studio
        st.locator("#quantum").click()
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        wl.locator('#dialog select[aria-label="Engine"]').select_option("browser")
        wl.get_by_role("button", name="Run in browser").click()
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("Water.*RHF"), timeout=60000)
        expect(wl.locator("#plot-single-studio")).to_be_visible(timeout=60000)
        wl.locator("#plot-single-studio").click()

        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#strings")).to_contain_text("WaveLens JS")

    def test_merge_safe_multi_batch_mixed_method_notice_and_clear_qm(self):
        p, st, wl = self.page, self.studio, self.lens
        p.locator("#encode-smiles-input").fill("Water,O\nMethane,C")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)

        # First batch: Water with PBE0
        st.locator("#rows tr").nth(0).locator("input[type=checkbox]").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        wl.locator("#dialog").get_by_label("Method").select_option("PBE0")
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").click(timeout=60000)
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(1)
        expect(st.locator("#qm-notice")).to_be_hidden()

        # Second batch: Methane with HF (different method -> mixed-method notice)
        st.locator("#none").click()
        st.locator("#rows tr").nth(1).locator("input[type=checkbox]").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        wl.locator("#dialog").get_by_label("Method").select_option("HF")
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").click(timeout=60000)

        # Both rows retain QM values!
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(2)
        expect(st.locator("#qm-notice")).to_be_visible()
        expect(st.locator("#qm-notice")).to_contain_text("Mixed QM sources")

        # Clear QM columns removes QM axes and hides notice/button
        p.once("dialog", lambda d: d.accept())
        st.locator("#clear-qm").click()
        expect(st.locator("#clear-qm")).to_be_hidden()
        expect(st.locator("#qm-notice")).to_be_hidden()
        expect(st.locator("#axis-y")).to_have_value("logp")

    def test_parked_studio_pill_and_reconciliation_prompt(self):
        p, st, wl = self.page, self.studio, self.lens
        p.locator("#encode-smiles-input").fill("Water,O")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(1)

        # Park Studio via WaveLens
        st.locator("#quantum").click()
        expect(wl.locator("#back-studio")).to_be_visible(timeout=60000)
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        wl.locator("#dismiss").click()

        # Switch to Predict tab with different SMILES and click btn-studio-pred
        p.locator("#tab-btn-train").click()
        p.locator("#pred-smiles-input").fill("Ethanol,CCO\nBenzene,c1ccccc1")
        p.locator("#btn-studio-pred").click()
        expect(p.locator("#studio-parked-dialog")).to_be_visible()

        # Choosing Resume restores the parked session (1 row: Water)
        p.locator("#studio-parked-opt-resume").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(p.locator("#studio-parked-pill")).to_be_hidden()
        expect(st.locator("#rows tr")).to_have_count(1)

        # Park again and choose Replace -> loads the 2 new Predict molecules
        st.locator("#quantum").click()
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        wl.locator("#dismiss").click()
        p.locator("#tab-btn-train").click()
        p.locator("#btn-studio-pred").click()
        expect(p.locator("#studio-parked-dialog")).to_be_visible()
        p.locator("#studio-parked-opt-replace").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(p.locator("#studio-parked-pill")).to_be_hidden()
        expect(st.locator("#rows tr")).to_have_count(2)

        # Park again and Discard from topbar pill
        st.locator("#quantum").click()
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        p.locator("#btn-studio-parked-discard").click()
        expect(p.locator("#studio-parked-pill")).to_be_hidden()
        expect(wl.locator("#back-studio")).to_be_hidden()

    def test_batch_basis_advisor_unlocks_ao_blocked_rows(self):
        p, wl = self.page, self.lens
        def custom_preflight(body):
            basis = body.get("basis", "6-31g*")
            mols = body.get("molecules", [])
            ao_specs = [
                {"sto-3g": 126, "6-31g*": 332, "def2-svp": 410},
                {"sto-3g": 160, "6-31g*": 430, "def2-svp": 510},
            ]
            rows = []
            for idx, m in enumerate(mols):
                ao_map = ao_specs[idx % len(ao_specs)]
                ao = ao_map[basis]
                reasons = ["ao_limit"] if ao > 400 else []
                rows.append({
                    "index": idx,
                    "name": m.get("name", f"Mol_{idx + 1}"),
                    "smiles": m.get("smiles", ""),
                    "canonical": m.get("smiles", ""),
                    "eligible": not reasons,
                    "atoms": 40,
                    "electrons": 146,
                    "charge": 0,
                    "radical_electrons": 0,
                    "unspecified_stereo": 0,
                    "unsupported_elements": [],
                    "ao_count": ao,
                    "ao_by_basis": ao_map,
                    "reasons": reasons,
                    "error": None,
                })
            return {"basis": basis, "rows": rows}

        self.preflight_override = custom_preflight
        p.locator("#encode-smiles-input").fill("MedMol,O\nBigMol,CCO")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()
        p.locator("#btn-encode-to-wavelens").click()
        expect(p.locator("#panel-wavelens")).to_be_visible()

        # Default basis is 6-31g*: 1 ready (MedMol), 1 AO-blocked (BigMol) -> warn advisor offers Use sto-3g
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        expect(wl.locator("#batch-hint")).to_be_visible()
        expect(wl.locator("#batch-use-basis")).to_have_text("Use sto-3g")

        # Switch to def2-svp: 0 ready -> error advisor offers Use 6-31g* and disables #start-batch
        wl.locator("#dialog").get_by_role("combobox", name="Basis", exact=True).select_option("def2-svp")
        expect(wl.locator("#start-batch")).to_be_disabled()
        expect(wl.locator("#batch-use-basis")).to_have_text("Use 6-31g*")

        # One-click Use 6-31g* unlocks MedMol and enables #start-batch, then offers Use sto-3g for BigMol
        wl.locator("#batch-use-basis").click()
        expect(wl.locator("#dialog").get_by_role("combobox", name="Basis", exact=True)).to_have_value("6-31g*")
        expect(wl.locator("#start-batch")).to_be_enabled()
        expect(wl.locator("#batch-use-basis")).to_have_text("Use sto-3g")

        # One-click Use sto-3g unlocks both rows and clears the advisor
        wl.locator("#batch-use-basis").click()
        expect(wl.locator("#dialog").get_by_role("combobox", name="Basis", exact=True)).to_have_value("sto-3g")
        expect(wl.locator("#batch-hint")).to_be_hidden()
        expect(wl.locator("#start-batch")).to_be_enabled()
        expect(wl.locator("#start-batch")).to_have_text("Start batch")
        wl.locator("#dismiss").click()

    def test_non_parked_single_and_persistent_batch_plot_in_studio(self):
        p, st, wl = self.page, self.studio, self.lens
        p.locator("#encode-smiles-input").fill("Water,O\nEthanol,CCO")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()

        # Send 2 molecules directly from Encode -> WaveLens (studioParked is false)
        p.locator("#btn-encode-to-wavelens").click()
        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.locator("#back-studio")).to_be_hidden()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        wl.locator("#start-batch").click()

        # Batch finishes: #plot-in-studio is visible even when Studio is not parked
        expect(wl.locator("#plot-in-studio")).to_be_visible(timeout=60000)
        expect(wl.locator("#plot-batch-studio")).to_be_visible()
        expect(wl.locator("#plot-batch-studio")).to_have_text("Plot batch (2) in Studio")

        # Dismiss #batch-status -> persistent #plot-batch-studio remains visible
        wl.locator("#batch-status").get_by_role("button", name="Dismiss").click()
        expect(wl.locator("#batch-status")).to_be_hidden()
        expect(wl.locator("#plot-batch-studio")).to_be_visible()

        # Clicking persistent #plot-batch-studio launches fresh Studio with both rows and qm_gap on Y axis
        wl.locator("#plot-batch-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#rows tr")).to_have_count(2, timeout=60000)
        expect(st.locator("#axis-y")).to_have_value("qm_gap", timeout=60000)
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(2)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

        # Single-molecule #plot-single-studio also works when studioParked is false (select a batch molecule first since batch ingestion is silent)
        expect(wl.locator("#back-studio")).to_be_hidden()
        wl.locator("#ledger tbody button").filter(has_text="Water").first.click()
        expect(wl.locator("#system option:checked")).to_have_text("Water")
        expect(wl.locator("#plot-single-studio")).to_be_visible()
        wl.locator("#plot-single-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#rows tr")).to_have_count(1, timeout=60000)
        expect(st.locator("#axis-y")).to_have_value("qm_gap", timeout=60000)
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(1)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

    def test_result_bar_handoff_to_studio_guards_parked_session(self):
        p, st, wl = self.page, self.studio, self.lens
        # Open Studio with Water and park it via WaveLens
        p.locator("#encode-smiles-input").fill("Water,O")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(1)
        st.locator("#quantum").click()
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        wl.locator("#dismiss").click()

        # Run Encode with different molecules and click result-bar Send to Studio (#btn-encode-to-studio)
        p.locator("#tab-btn-encode").click()
        p.locator("#encode-smiles-input").fill("Ethanol,CCO\nBenzene,c1ccccc1")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()
        p.locator("#btn-encode-to-studio").click()

        # Opens #studio-parked-dialog instead of silently overwriting parked Studio
        expect(p.locator("#studio-parked-dialog")).to_be_visible()
        p.locator("#studio-parked-opt-resume").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#rows tr")).to_have_count(1)

    def test_batch_live_phases_fractional_progress_and_elapsed_timer(self):
        p, wl = self.page, self.lens
        p.locator("#encode-smiles-input").fill("Water,O\nMethane,C")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()
        p.locator("#btn-encode-to-wavelens").click()
        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        frame = p.frame(name=None, url=re.compile(r"/static/wavelens\.html"))
        self.assertIsNotNone(frame)

        # Track live intervals and gate conformers + job phase polls for Water (qm-1).
        frame.evaluate(
            """() => {
                window.__activeIntervals = new Set();
                const origSet = window.setInterval.bind(window);
                const origClear = window.clearInterval.bind(window);
                window.setInterval = (...args) => {
                    const id = origSet(...args);
                    window.__activeIntervals.add(id);
                    return id;
                };
                window.clearInterval = (id) => {
                    window.__activeIntervals.delete(id);
                    return origClear(id);
                };
                window.__statusAnnounces = [];
                const announcer = document.getElementById("wl-status-announcer");
                const mo = new MutationObserver(() => {
                    const txt = (announcer.textContent || "").trim();
                    if (txt) window.__statusAnnounces.push(txt);
                });
                mo.observe(announcer, { childList: true, characterData: true, subtree: true });

                const origFetch = window.fetch.bind(window);
                let releaseConf;
                window.__confGate = new Promise((r) => { releaseConf = r; });
                window.__releaseConf = () => releaseConf();
                let confCount = 0;
                window.fetch = async (url, opts) => {
                    const s = String(url);
                    if (s.includes("/api/studio/conformers")) {
                        confCount++;
                        if (confCount === 1) await window.__confGate;
                    }
                    return origFetch(url, opts);
                };
            }"""
        )

        # Feed staged phases for qm-1 across successive 550 ms polls.
        qm1_stages = [
            {"status": "running", "progress": {"phase": "starting", "percent": 5}},
            {"status": "running", "progress": {"phase": "scf", "percent": 25}},
            {"status": "running", "progress": {"phase": "scf", "percent": 25}},
            {"status": "running", "progress": {"phase": "population", "percent": 80}},
            {"status": "running", "progress": {"phase": "molden", "percent": 85}},
            {"status": "running", "progress": {"phase": "esp", "percent": 90}},
        ]
        qm1_poll = {"idx": 0}

        def staged_jobs(path, _req):
            if path == "/api/jobs/qm-1":
                i = qm1_poll["idx"]
                qm1_poll["idx"] += 1
                if i < len(qm1_stages):
                    return {"json": qm1_stages[i]}
            return None

        self.job_override = staged_jobs
        wl.locator("#start-batch").click()

        # 1. During studio/conformers: #job-text and row 0 show Conformers, progress > 0.
        expect(wl.locator("#job")).to_be_visible(timeout=15000)
        expect(wl.locator("#job-text")).to_contain_text("Conformers")
        wl.locator("#batch-status details summary").click()
        row0_status = wl.locator("#batch-status tbody tr").nth(0).locator("td").nth(2)
        expect(row0_status).to_contain_text("Conformers")
        conf_progress = frame.evaluate("() => document.querySelector('#job progress').value")
        self.assertGreater(conf_progress, 0)
        self.assertLessEqual(conf_progress, 5.01)  # <= 10% of 1/2 molecule slice

        # Release conformers and observe backend phases advancing monotonically.
        frame.evaluate("() => window.__releaseConf()")
        observed_progress = [conf_progress]
        for expected_phase in ("Starting", "SCF", "Population", "Molden", "ESP"):
            expect(wl.locator("#job-text")).to_contain_text(expected_phase, timeout=15000)
            expect(row0_status).to_contain_text(expected_phase, timeout=15000)
            val = frame.evaluate("() => document.querySelector('#job progress').value")
            self.assertGreaterEqual(val, observed_progress[-1])
            observed_progress.append(val)
            if expected_phase == "SCF":
                # Wait >1.1s across two SCF polls so the 1-second elapsed timer ticks.
                expect(wl.locator("#job-text")).to_have_text(re.compile(r"0:0[1-9]"), timeout=5000)
                expect(row0_status).to_have_text(re.compile(r"0:0[1-9]"), timeout=5000)

        # Strictly increased from Conformers -> ESP within molecule 1.
        self.assertGreater(observed_progress[-1], observed_progress[0])

        # Wait for batch completion and verify timer cleanup + no timer-tick announcements.
        expect(wl.locator("#plot-in-studio")).to_be_visible(timeout=30000)
        expect(wl.locator("#job")).to_be_hidden()
        remaining_intervals = frame.evaluate("() => window.__activeIntervals.size")
        self.assertEqual(remaining_intervals, 0)
        announces = frame.evaluate("() => window.__statusAnnounces")
        self.assertFalse(any(re.search(r"\b\d+:\d{2}\b", msg) for msg in announces), announces)

    def test_batch_inplace_retry_preserves_results_and_enforces_capacity(self):
        p, st, wl = self.page, self.studio, self.lens
        p.locator("#encode-smiles-input").fill("Water,O\nMethane,C\nEthanol,CCO")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(3)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        # First pass: Water (qm-1) succeeds, Methane (qm-2) errors, Ethanol (qm-3) is cancelled.
        def fail_two(path, _req):
            if path == "/api/jobs/qm-2":
                return {"json": {"status": "error", "error": "SCF convergence failed"}}
            if path == "/api/jobs/qm-3":
                return {"json": {"status": "cancelled"}}
            return None

        self.job_override = fail_two
        wl.locator("#start-batch").click()

        expect(wl.locator("#retry-batch")).to_be_visible(timeout=30000)
        expect(wl.locator("#retry-batch")).to_have_text("Retry failed/stopped (2)")
        expect(wl.locator("#plot-in-studio")).to_be_visible()
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(1)
        expect(wl.locator("#batch-status .batch-retry")).to_have_count(2)
        self.assertEqual(len(self.submitted), 3)

        # Per-row retry on Methane only: preserves Water Inspect & results, runs only 1 job.
        self.job_override = None
        wl.locator('#batch-status button[aria-label="Retry Methane"]').click()
        expect(wl.locator("#retry-batch")).to_have_text("Retry failed/stopped (1)", timeout=30000)
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(2)
        expect(wl.locator("#batch-status .batch-retry")).to_have_count(1)
        self.assertEqual(len(self.submitted), 4)
        self.assertEqual(self.submitted[-1]["name"], "Methane")

        # Batch-level retry runs only Ethanol and merges all 3 results for Plot in Studio.
        wl.locator("#retry-batch").click()
        expect(wl.locator("#plot-in-studio")).to_be_visible(timeout=30000)
        expect(wl.locator("#batch-status")).to_contain_text("3 / 3")
        expect(wl.locator("#retry-batch")).to_have_count(0)
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(3)
        expect(wl.locator("#batch-status .batch-retry")).to_have_count(0)
        self.assertEqual(len(self.submitted), 5)
        self.assertEqual(self.submitted[-1]["name"], "Ethanol")

        wl.locator("#plot-in-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(3, timeout=30000)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

        # Capacity guard: run a 12-molecule batch (11 succeed, 1 fails), load remaining examples to hit 16,
        # then verify retry is blocked with warning + Clear inactive, and succeeds after clearing.
        wl.locator("#clear-inactive").click()
        expect(wl.locator("#total")).to_have_text("· 1", timeout=15000)
        p.locator("#tab-btn-encode").click()
        twelve = "\n".join(f"CapMol_{i + 1},{'C' * (i + 1)}" for i in range(12))
        p.locator("#encode-smiles-input").fill(twelve)
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()
        p.locator("#btn-encode-to-wavelens").click()
        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        fail_job_id = f"qm-{len(self.submitted) + 12}"

        def fail_last(path, _req):
            if path == f"/api/jobs/{fail_job_id}":
                return {"json": {"status": "error", "error": "Transient error"}}
            return None

        self.job_override = fail_last
        wl.locator("#start-batch").click()
        expect(wl.locator("#retry-batch")).to_have_text("Retry failed/stopped (1)", timeout=60000)

        # Load all 5 examples (4 new + 1 already loaded = 16 total datasets in workspace).
        wl.locator("#examples").click()
        wl.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(wl.locator("#total")).to_have_text("· 16", timeout=30000)

        # Attempting retry at 16 loaded + 1 target = 17 > 16 is blocked with inline warning + Clear inactive.
        submitted_before = len(self.submitted)
        self.job_override = None
        wl.locator("#retry-batch").click()
        expect(wl.locator("#batch-retry-hint")).to_be_visible()
        expect(wl.locator("#batch-retry-hint")).to_contain_text("16")
        expect(wl.locator("#clear-inactive-retry")).to_be_visible()
        self.assertEqual(len(self.submitted), submitted_before)

        # Clear inactive datasets -> warning hides -> retry succeeds!
        wl.locator("#clear-inactive-retry").click()
        expect(wl.locator("#batch-retry-hint")).to_be_hidden(timeout=15000)
        wl.locator("#retry-batch").click()
        expect(wl.locator("#plot-batch-studio")).to_have_text("Plot batch (12) in Studio", timeout=30000)
        expect(wl.locator("#plot-in-studio")).to_be_visible()
        expect(wl.locator("#retry-batch")).to_have_count(0)
        self.assertEqual(len(self.submitted), submitted_before + 1)

    def test_decimer_handoff_to_studio_guards_parked_session(self):
        p, st, wl = self.page, self.studio, self.lens
        # Park Studio with Water via WaveLens
        p.locator("#encode-smiles-input").fill("Water,O")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(1)
        st.locator("#quantum").click()
        expect(p.locator("#studio-parked-pill")).to_be_visible()
        wl.locator("#dismiss").click()

        # Open DECIMER from Encode panel, upload a dummy PNG, and click Send to Molecular Studio
        p.locator("#tab-btn-encode").click()
        p.locator("#btn-decimer-encode").click()
        expect(p.locator("#decimer-dialog")).to_be_visible()
        expect(p.locator("#decimer-file")).to_be_enabled()
        p.locator("#decimer-file").set_input_files(
            {
                "name": "sample.png",
                "mimeType": "image/png",
                "buffer": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde",
            }
        )
        p.locator("#decimer-consent").check()
        p.locator("#decimer-start").click()
        expect(p.locator("#decimer-select-valid")).to_be_enabled()
        p.locator("#decimer-select-valid").click()
        expect(p.locator("#decimer-studio")).to_be_enabled()
        p.locator("#decimer-studio").click()

        # Parked Studio reconciliation dialog opens; Cancel keeps Studio parked
        expect(p.locator("#studio-parked-dialog")).to_be_visible()
        p.locator("#studio-parked-cancel").click()
        expect(p.locator("#studio-parked-dialog")).to_be_hidden()
        expect(p.locator("#studio-parked-pill")).to_be_visible()

        # Triggering Resume restores the parked Water session untouched
        p.locator("#btn-studio-parked-resume").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#rows tr")).to_have_count(1)
        expect(st.locator("#rows tr").first).to_contain_text("Water")

    def test_wavelens_snapshot_restores_active_job_mode_orbital_and_batch_after_reload(self):
        p, wl = self.page, self.lens

        # 1. First-time open with no saved snapshot still loads default butadiene sample
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("Butadiene", re.I), timeout=30000)

        # 2. Run a 2-molecule batch from Encode so both PySCF jobs and lastBatchResults are populated
        p.locator("#tab-btn-encode").click()
        p.locator("#encode-smiles-input").fill("AlphaMol,O\nBetaMol,C")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#btn-encode-to-wavelens")).to_be_visible()
        p.locator("#btn-encode-to-wavelens").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        wl.locator("#start-batch").click()
        expect(wl.locator("#plot-batch-studio")).to_have_text("Plot batch (2) in Studio", timeout=60000)

        # Select BetaMol as the active calculation, switch display mode to slice, and pick a specific orbital
        wl.locator("#system").select_option(label="BetaMol")
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("BetaMol"), timeout=30000)
        wl.locator('[data-mode="slice"]').click()
        expect(wl.locator('[data-mode="slice"]')).to_have_attribute("aria-pressed", "true")
        field_options = wl.locator("#field-a option").evaluate_all("els => els.map(e => e.value)")
        chosen_field = next((v for v in field_options if v not in ("", "rho", "esp", "spin")), field_options[0])
        wl.locator("#field-a").select_option(chosen_field)

        # Wait until parent localStorage has persisted the WaveLens snapshot
        p.wait_for_function(
            """() => {
                const raw = localStorage.getItem('zao-workbench-state');
                if (!raw) return false;
                const parsed = JSON.parse(raw);
                return Boolean(
                    parsed?.wavelens?.mode === 'slice' &&
                    parsed?.wavelens?.activeRef?.kind === 'job' &&
                    Array.isArray(parsed?.wavelens?.lastBatchResults) &&
                    parsed.wavelens.lastBatchResults.length === 2
                );
            }""",
            timeout=15000,
        )

        # 3. Reload the page -> WaveLens restores BetaMol, slice mode, chosen orbital, and #plot-batch-studio
        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("BetaMol"), timeout=30000)
        expect(wl.locator('[data-mode="slice"]')).to_have_attribute("aria-pressed", "true")
        expect(wl.locator("#field-a")).to_have_value(chosen_field)
        expect(wl.locator("#plot-batch-studio")).to_be_visible()
        expect(wl.locator("#plot-batch-studio")).to_have_text("Plot batch (2) in Studio")

    def test_targets_dialog_uses_inline_overwrite_confirmation_without_native_confirm(self):
        p, wl = self.page, self.lens
        native_dialogs = []
        p.on("dialog", lambda d: (native_dialogs.append(d.message), d.dismiss()))

        # Open WaveLens, load examples so >=2 molecules are available for regression targets
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("Butadiene", re.I), timeout=30000)
        wl.locator("#examples").click()
        wl.locator("#dialog-body button").filter(has_text="Load all for comparison").click()
        expect(wl.locator("#total")).to_have_text("· 5", timeout=30000)

        # First handoff when Train has NO dataset: loads directly without confirmation
        wl.locator("#batch-send").click()
        expect(wl.locator("#dialog")).to_be_visible()
        wl.locator("#dialog-body button").filter(has_text="Load regression data").click()
        expect(wl.locator("#dialog")).to_be_hidden()
        expect(p.locator("#panel-train")).to_be_visible()
        expect(p.locator("#train-dataset-status")).to_contain_text("WaveLens", timeout=15000)
        self.assertEqual(native_dialogs, [])

        # Return to WaveLens, open regression targets dialog, and choose HOMO_eV
        p.locator("#tab-btn-wavelens").click()
        wl.locator("#batch-send").click()
        expect(wl.locator("#dialog")).to_be_visible()
        target_sel = wl.locator('#dialog select[aria-label="Target"]')
        method_sel = wl.locator('#dialog select[aria-label="Method"]')
        target_sel.select_option("HOMO_eV")
        chosen_method = method_sel.input_value()

        # Click Load regression data -> inline overwrite confirmation appears, no native confirm()
        wl.locator("#dialog-body button").filter(has_text="Load regression data").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator("#targets-overwrite-confirm")).to_be_visible()
        self.assertEqual(native_dialogs, [])

        # Cancel keeps dialog open with Target and Method selections intact
        wl.locator("#targets-cancel-replace").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator("#targets-overwrite-confirm")).to_be_hidden()
        expect(target_sel).to_have_value("HOMO_eV")
        expect(method_sel).to_have_value(chosen_method)

        # Confirm replaces Train dataset and closes dialog
        wl.locator("#dialog-body button").filter(has_text="Load regression data").click()
        expect(wl.locator("#targets-overwrite-confirm")).to_be_visible()
        wl.locator("#targets-confirm-replace").click()
        expect(wl.locator("#dialog")).to_be_hidden()
        expect(p.locator("#panel-train")).to_be_visible()
        expect(p.locator("#train-dataset-status")).to_contain_text("HOMO_eV", timeout=15000)
        self.assertEqual(native_dialogs, [])

    def test_unparked_studio_handoff_tracks_originating_panel_and_fallbacks(self):
        p, st, wl = self.page, self.studio, self.lens

        # Seed a single-point PySCF result so #plot-single-studio is available
        p.locator("#encode-smiles-input").fill("OriginMol,O")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#btn-encode-to-wavelens")).to_be_visible()
        p.locator("#btn-encode-to-wavelens").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=60000)
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        wl.get_by_role("button", name="Run PySCF").click()
        expect(wl.locator("#plot-single-studio")).to_be_visible(timeout=60000)

        p.route(
            "**/api/scaffold",
            lambda r: r.fulfill(
                json={
                    "total_molecules": 2,
                    "unique_scaffolds": 1,
                    "max_cluster_count": 2,
                    "max_cluster_pct": 100.0,
                    "output_csv_name": "scaf.csv",
                    "top_scaffolds": [],
                    "rows": [
                        {
                            "index": 0,
                            "name": "ScafMolA",
                            "smiles": "O",
                            "scaffold": "O",
                            "split": "train",
                            "group_size": 2,
                        },
                        {
                            "index": 1,
                            "name": "ScafMolB",
                            "smiles": "C",
                            "scaffold": "O",
                            "split": "test",
                            "group_size": 2,
                        },
                    ],
                }
            ),
        )

        # 1. Scaffold -> WaveLens -> Plot in Studio -> Studio returns to Scaffold
        p.locator("#tab-btn-scaffold").click()
        p.locator("#scaffold-smiles-input").fill("ScafMolA,O\nScafMolB,C")
        p.locator("#btn-run-scaffold").click()
        expect(p.locator("#scaffold-result-tbody input[type=checkbox]").first).to_be_visible(timeout=15000)
        p.locator("#btn-scaffold-to-wavelens").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=30000)
        wl.locator("#dismiss").click()
        wl.locator("#plot-single-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#target")).to_have_value("scaffold", timeout=15000)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

        # 2. Predict -> WaveLens -> Plot in Studio -> Studio returns to Predict
        p.locator("#tab-btn-train").click()
        p.route("**/api/predict", lambda r: r.fulfill(status=202, json={"job_id": "pred-1"}))
        p.route(
            "**/api/jobs/pred-1",
            lambda r: r.fulfill(
                json={
                    "status": "done",
                    "result": {
                        "model_name": "m1",
                        "task_type": "regression",
                        "output_csv_name": "pred.csv",
                        "rows": [
                            {
                                "index": 0,
                                "name": "PredMol",
                                "smiles": "O",
                                "prediction": 1.2,
                                "uncertainty": 0.1,
                                "applicability": "in_domain",
                            }
                        ],
                    },
                }
            ),
        )
        p.evaluate(
            """() => {
                const sel = document.getElementById('pred-model-select');
                if (sel && !sel.querySelector('option[value="m1"]')) {
                    const opt = document.createElement('option');
                    opt.value = 'm1';
                    opt.textContent = 'm1';
                    sel.appendChild(opt);
                }
                if (sel) sel.value = 'm1';
            }"""
        )
        p.locator("#pred-smiles-input").fill("PredMol,O")
        p.locator("#btn-run-predict").click()
        expect(p.locator("#pred-result-tbody input[type=checkbox]").first).to_be_visible(timeout=15000)
        p.locator("#btn-pred-to-wavelens").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=30000)
        wl.locator("#dismiss").click()
        wl.locator("#plot-single-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#target")).to_have_value("pred", timeout=15000)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

        # 3. Search -> WaveLens -> Plot in Studio -> Studio returns to Search
        p.route(
            "**/api/libraries",
            lambda r: r.fulfill(
                json={
                    "libraries": [
                        {
                            "stem": "lib1",
                            "name": "lib1.npy",
                            "usable": True,
                            "n_molecules": 2,
                            "dim": 768,
                        }
                    ]
                }
            ),
        )
        p.route(
            "**/api/libraries/lib1/molecules*",
            lambda r: r.fulfill(json={"molecules": [], "total": 0}),
        )
        p.route("**/api/search", lambda r: r.fulfill(status=202, json={"job_id": "search-1"}))
        p.route(
            "**/api/jobs/search-1",
            lambda r: r.fulfill(
                json={
                    "status": "done",
                    "result": {
                        "batch": False,
                        "library": "lib1",
                        "library_size": 1,
                        "query_smiles": "O",
                        "query_name": "Water",
                        "top_score": 1.0,
                        "returned": 1,
                        "hits": [{"rank": 1, "index": 0, "name": "HitMol", "smiles": "O", "score": 1.0}],
                    },
                }
            ),
        )
        p.locator("#tab-btn-search").click()
        expect(p.locator('#search-library option[value="lib1"]')).to_be_attached(timeout=15000)
        p.locator("#search-library").select_option("lib1")
        p.locator("#search-mode-new").click()
        p.locator("#search-query-smiles").fill("Water,O")
        p.locator("#btn-run-search").click()
        expect(p.locator("#btn-search-to-wavelens")).to_be_visible(timeout=15000)
        p.locator("#btn-search-to-wavelens").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=30000)
        wl.locator("#dismiss").click()
        wl.locator("#plot-single-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#target")).to_have_value("search", timeout=15000)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

        # 4. Cluster -> WaveLens -> Plot in Studio falls back to Encode (cluster not in studioPanels)
        p.route("**/api/cluster", lambda r: r.fulfill(status=202, json={"job_id": "cluster-1"}))
        p.route(
            "**/api/jobs/cluster-1",
            lambda r: r.fulfill(
                json={
                    "status": "done",
                    "result": {
                        "library": "lib1",
                        "library_size": 2,
                        "n_molecules": 2,
                        "output_csv_name": "cluster.csv",
                        "silhouette": 0.5,
                        "n_picked": 1,
                        "clusters": [
                            {
                                "id": 0,
                                "size": 2,
                                "share": 1.0,
                                "mean_similarity": 0.9,
                                "representative": {"index": 0, "name": "ClustMol", "smiles": "O"},
                            }
                        ],
                        "picked": [{"index": 0, "name": "ClustMol", "smiles": "O", "cluster": 0}],
                        "pca": {
                            "explained_variance_ratio": [0.6, 0.4],
                            "points": [
                                {"index": 0, "name": "ClustMol", "cluster": 0, "x": 0.1, "y": 0.2},
                                {"index": 1, "name": "ClustMol2", "cluster": 0, "x": 0.2, "y": 0.3},
                            ],
                        },
                    },
                }
            ),
        )
        p.locator("#tab-btn-cluster").click()
        expect(p.locator('#cluster-library option[value="lib1"]')).to_be_attached(timeout=15000)
        p.locator("#cluster-library").select_option("lib1")
        p.locator("#btn-run-cluster").click()
        expect(p.locator("#btn-cluster-to-wavelens")).to_be_visible(timeout=15000)
        p.locator("#btn-cluster-to-wavelens").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=30000)
        wl.locator("#dismiss").click()
        wl.locator("#plot-single-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#target")).to_have_value("encode", timeout=15000)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

        # 5. Direct WaveLens tab open (no panel handoff) falls back to Encode
        p.locator("#tab-btn-scaffold").click()
        p.locator("#tab-btn-wavelens").click()
        wl.locator("#plot-single-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#target")).to_have_value("encode", timeout=15000)
        p.once("dialog", lambda d: d.accept())
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()

    def test_batch_preflight_handoff_geometry_cache_and_snapshot_triage_reload(self):
        p, st, wl = self.page, self.studio, self.lens
        ao_map = {"sto-3g": 7, "6-31g*": 18, "def2-svp": 24}

        def mixed_preflight(body):
            basis = body.get("basis", "6-31g*")
            rows = []
            for idx, m in enumerate(body.get("molecules", [])):
                smiles = m.get("smiles", "")
                if smiles == "[OH-]":
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", "Hydroxide"),
                            "smiles": smiles,
                            "canonical": smiles,
                            "eligible": False,
                            "atoms": 2,
                            "electrons": 10,
                            "charge": -1,
                            "radical_electrons": 0,
                            "unspecified_stereo": 0,
                            "unsupported_elements": [],
                            "ao_count": ao_map.get(basis, 18),
                            "ao_by_basis": ao_map,
                            "reasons": ["non_neutral"],
                            "error": None,
                        }
                    )
                elif smiles == "[CH3]":
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", "MethylRad"),
                            "smiles": smiles,
                            "canonical": smiles,
                            "eligible": False,
                            "atoms": 4,
                            "electrons": 9,
                            "charge": 0,
                            "radical_electrons": 1,
                            "unspecified_stereo": 0,
                            "unsupported_elements": [],
                            "ao_count": ao_map.get(basis, 18),
                            "ao_by_basis": ao_map,
                            "reasons": ["radical", "odd_electrons"],
                            "error": None,
                        }
                    )
                else:
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", f"Mol_{idx + 1}"),
                            "smiles": smiles,
                            "canonical": smiles,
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
            return {"basis": basis, "rows": rows}

        def mixed_conformers(body):
            smiles = body.get("smiles", "O")
            payload = _conformer_payload(smiles)
            if smiles == "[OH-]":
                payload["charge"] = -1
                payload["radical_electrons"] = 0
            elif smiles == "[CH3]":
                payload["charge"] = 0
                payload["radical_electrons"] = 1
            return {"json": payload}

        self.preflight_override = mixed_preflight
        self.conformer_override = mixed_conformers

        # 1. Mixed batch with 2 neutrals (Water, Methane), 1 ion (Hydroxide), 1 radical (MethylRad)
        p.locator("#encode-smiles-input").fill("Water,O\nMethane,C\nHydroxide,[OH-]\nMethylRad,[CH3]")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(4)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        # Preflight table renders Open in Calculate on both skipped rows (ion + radical) and not on eligible rows
        expect(wl.locator("#dialog .pf-open-calc")).to_have_count(2)
        expect(wl.locator('#dialog button[aria-label="Open in Calculate · Hydroxide"]')).to_be_visible()
        expect(wl.locator('#dialog button[aria-label="Open in Calculate · MethylRad"]')).to_be_visible()
        self._assert_open_calc_label_in_name(wl.locator("#dialog .pf-open-calc"), "Open in Calculate")

        # Clicking Open in Calculate on the skipped ion prefills SMILES, formal charge (-1), and multiplicity (1)
        wl.locator('#dialog button[aria-label="Open in Calculate · Hydroxide"]').click()
        expect(wl.locator('#dialog input[aria-label="Name"]')).to_have_value("Hydroxide")
        expect(wl.locator('#dialog input[aria-label="SMILES"]')).to_have_value("[OH-]")
        expect(wl.locator('#dialog select[aria-label="Charge"]')).to_have_value("-1")
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("1")
        wl.locator("#dismiss").click()

        # Reopen preflight from Studio and verify skipped radical prefills charge (0) and multiplicity (2)
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        wl.locator('#dialog button[aria-label="Open in Calculate · MethylRad"]').click()
        expect(wl.locator('#dialog input[aria-label="Name"]')).to_have_value("MethylRad")
        expect(wl.locator('#dialog input[aria-label="SMILES"]')).to_have_value("[CH3]")
        expect(wl.locator('#dialog select[aria-label="Charge"]')).to_have_value("0")
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("2")
        wl.locator("#dismiss").click()

        # 2. Launch the mixed batch: Water succeeds (qm-1), Methane fails (qm-2), ion & radical are skipped
        wl.locator("#back-studio").click()
        expect(p.locator("#studio-shell")).to_be_visible()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        def fail_methane(path, _req):
            if path == "/api/jobs/qm-2":
                return {"json": {"status": "error", "error": "SCF did not converge"}}
            return None

        self.conformer_requests.clear()
        self.submitted.clear()
        self.job_override = fail_methane
        wl.locator("#start-batch").click()
        expect(wl.locator("#retry-batch")).to_be_visible(timeout=60000)
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(1)
        expect(wl.locator("#batch-status .batch-retry")).to_have_count(1)
        # 1 retryable row + 2 skipped rows = 3 Open in Calculate buttons in #batch-status
        expect(wl.locator("#batch-status .batch-open-calc")).to_have_count(3)
        self._assert_open_calc_label_in_name(wl.locator("#batch-status .batch-open-calc"), "Open in Calculate")
        self.assertEqual(self.conformer_requests, ["O", "C"])

        # Verify skipped row button in post-run drawer also prefills charge/multiplicity
        wl.locator('#batch-status button[aria-label="Open in Calculate · MethylRad"]').click()
        expect(wl.locator('#dialog select[aria-label="Charge"]')).to_have_value("0")
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("2")
        wl.locator("#dismiss").click()

        # 3. Update retry settings (B3LYP / sto-3g / ESP) and retry Methane:
        #    Must reuse cached geometry and NOT issue a second /api/studio/conformers call for "C"!
        self.conformer_requests.clear()
        self.job_override = None
        wl.locator("#batch-retry-method").select_option("B3LYP")
        wl.locator("#batch-retry-basis").select_option("sto-3g")
        wl.locator("#batch-retry-esp").check()
        wl.locator('#batch-status button[aria-label="Retry Methane"]').click()
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(2, timeout=60000)
        expect(wl.locator("#batch-status .batch-retry")).to_have_count(0)
        self.assertEqual(self.conformer_requests, [])
        self.assertEqual(self.submitted[-1]["name"], "Methane")
        self.assertEqual(self.submitted[-1]["method"], "B3LYP")
        self.assertEqual(self.submitted[-1]["basis"], "sto-3g")
        self.assertIs(self.submitted[-1]["esp"], True)
        self.assertTrue(self.submitted[-1]["atoms"])

        # 4. Wait for wl-snapshot persistence in localStorage and verify no atoms arrays are stored
        p.wait_for_function(
            """() => {
                const raw = localStorage.getItem('zao-workbench-state');
                if (!raw) return false;
                const parsed = JSON.parse(raw);
                return Boolean(
                    parsed?.wavelens?.batchRun?.method === 'B3LYP' &&
                    parsed?.wavelens?.batchRun?.basis === 'sto-3g' &&
                    parsed?.wavelens?.batchRun?.esp === true &&
                    Array.isArray(parsed?.wavelens?.batchRun?.rows) &&
                    parsed.wavelens.batchRun.rows.length === 4
                );
            }""",
            timeout=15000,
        )
        saved_state = p.evaluate("() => JSON.parse(localStorage.getItem('zao-workbench-state'))")
        saved_batch = saved_state["wavelens"]["batchRun"]
        for row in saved_batch["rows"]:
            self.assertNotIn("atoms", row)
            self.assertNotIn("cachedGeometry", row)

        # 5. Simulate qm-3 (Methane) being unavailable on reload while qm-1 (Water) is still available
        def unavailable_qm3(path, _req):
            if path == "/api/jobs/qm-3":
                return {"status": 404, "json": {"detail": "Job not found"}}
            return None

        self.job_override = unavailable_qm3
        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator("#batch-status-toggle")).to_be_visible(timeout=30000)
        expect(wl.locator("#batch-status")).to_be_visible(timeout=30000)
        # Water (qm-1) re-linked -> Inspect; Methane (qm-3 unavailable) -> Retry + Open in Calculate;
        # Hydroxide + MethylRad (skipped) -> Open in Calculate
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(1, timeout=30000)
        expect(wl.locator('#batch-status button[aria-label="Inspect Water"]')).to_be_visible()
        expect(wl.locator("#batch-status .batch-retry")).to_have_count(1)
        expect(wl.locator('#batch-status button[aria-label="Retry Methane"]')).to_be_visible()
        expect(wl.locator("#batch-status .batch-open-calc")).to_have_count(3)
        self._assert_open_calc_label_in_name(wl.locator("#batch-status .batch-open-calc"), "Open in Calculate")
        expect(wl.locator("#batch-retry-method")).to_have_value("B3LYP")
        expect(wl.locator("#batch-retry-basis")).to_have_value("sto-3g")
        expect(wl.locator("#batch-retry-esp")).to_be_checked()
        # Skipped ion button after reload still prefills formal charge -1
        wl.locator('#batch-status button[aria-label="Open in Calculate · Hydroxide"]').click()
        expect(wl.locator('#dialog select[aria-label="Charge"]')).to_have_value("-1")
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("1")
        wl.locator("#dismiss").click()
        self.issues = [issue for issue in self.issues if not issue.endswith("/api/jobs/qm-3")]

    def _assert_open_calc_label_in_name(self, locator, expected_visible_label):
        count = locator.count()
        self.assertGreater(count, 0)
        for i in range(count):
            btn = locator.nth(i)
            visible = (btn.inner_text() or "").strip()
            aria_label = (btn.get_attribute("aria-label") or "").strip()
            self.assertEqual(visible, expected_visible_label)
            self.assertTrue(
                aria_label.startswith(visible),
                f"Expected aria-label {aria_label!r} to start with visible label {visible!r}",
            )
            self.assertTrue(
                aria_label.startswith(f"{visible} · "),
                f"Expected aria-label {aria_label!r} to include ' · <name>' context",
            )

    def test_batch_open_calc_buttons_prefix_visible_label_in_chinese(self):
        p, st, wl = self.page, self.studio, self.lens
        p.goto(self.base + "?lang=zh&theme=light")
        expect(p.locator("#encode-smiles-input")).to_be_visible()

        def mixed_preflight(body):
            basis = body.get("basis", "6-31g*")
            ao_map = {"sto-3g": 7, "6-31g*": 18, "def2-svp": 24}
            rows = []
            for idx, m in enumerate(body.get("molecules", [])):
                smiles = m.get("smiles", "")
                if smiles == "[OH-]":
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", "Hydroxide"),
                            "smiles": smiles,
                            "canonical": smiles,
                            "eligible": False,
                            "atoms": 2,
                            "electrons": 10,
                            "charge": -1,
                            "radical_electrons": 0,
                            "unspecified_stereo": 0,
                            "unsupported_elements": [],
                            "ao_count": ao_map.get(basis, 18),
                            "ao_by_basis": ao_map,
                            "reasons": ["non_neutral"],
                            "error": None,
                        }
                    )
                elif smiles == "[CH3]":
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", "MethylRad"),
                            "smiles": smiles,
                            "canonical": smiles,
                            "eligible": False,
                            "atoms": 4,
                            "electrons": 9,
                            "charge": 0,
                            "radical_electrons": 1,
                            "unspecified_stereo": 0,
                            "unsupported_elements": [],
                            "ao_count": ao_map.get(basis, 18),
                            "ao_by_basis": ao_map,
                            "reasons": ["radical", "odd_electrons"],
                            "error": None,
                        }
                    )
                else:
                    rows.append(
                        {
                            "index": idx,
                            "name": m.get("name", f"Mol_{idx + 1}"),
                            "smiles": smiles,
                            "canonical": smiles,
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
            return {"basis": basis, "rows": rows}

        def fail_methane(path, _req):
            if path == "/api/jobs/qm-2":
                return {"json": {"status": "error", "error": "SCF did not converge"}}
            return None

        self.preflight_override = mixed_preflight
        self.job_override = fail_methane

        p.locator("#encode-smiles-input").fill("Water,O\nMethane,C\nHydroxide,[OH-]\nMethylRad,[CH3]")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(4)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)
        expect(wl.locator("#dialog .pf-open-calc")).to_have_count(2)
        expect(wl.locator('#dialog button[aria-label="在计算器打开 · Hydroxide"]')).to_be_visible()
        expect(wl.locator('#dialog button[aria-label="在计算器打开 · MethylRad"]')).to_be_visible()
        self._assert_open_calc_label_in_name(wl.locator("#dialog .pf-open-calc"), "在计算器打开")

        wl.locator("#start-batch").click()
        expect(wl.locator("#retry-batch")).to_be_visible(timeout=60000)
        expect(wl.locator("#batch-status .batch-open-calc")).to_have_count(3)
        expect(wl.locator('#batch-status button[aria-label="在计算器打开 · Methane"]')).to_be_visible()
        expect(wl.locator('#batch-status button[aria-label="在计算器打开 · Hydroxide"]')).to_be_visible()
        expect(wl.locator('#batch-status button[aria-label="在计算器打开 · MethylRad"]')).to_be_visible()
        self._assert_open_calc_label_in_name(wl.locator("#batch-status .batch-open-calc"), "在计算器打开")

    def test_batch_scf_telemetry_convergence_recovery_and_cached_handoff(self):
        p, st, wl = self.page, self.studio, self.lens
        import os

        capture_dir = os.environ.get("WL_CAPTURE_DIR", "")
        p.locator("#encode-smiles-input").fill("Water,O\nMethane,C")
        p.locator("#btn-studio-encode").click()
        expect(st.locator("#rows tr")).to_have_count(2)
        st.locator("#all").check()
        st.locator("#quantum-batch").click()
        expect(wl.locator("#start-batch")).to_be_enabled(timeout=60000)

        # 1. Select damped convergence in the batch review modal.
        expect(wl.locator("#batch-convergence")).to_have_value("standard")
        wl.locator("#batch-convergence").select_option("damped")
        expect(wl.locator("#batch-convergence")).to_have_value("damped")
        if capture_dir:
            p.screenshot(path=os.path.join(capture_dir, "batch_review_convergence.png"))

        # 2. Gate molecule 1 in SCF to verify live cycle count + streaming logs, then fail molecule 2 with SCF diagnostics.
        state = {"qm1_release": False, "qm2_release": False}

        def telemetry_override(path, _req):
            if path == "/api/jobs/qm-1" and not state["qm1_release"]:
                return {
                    "json": {
                        "status": "running",
                        "progress": {"phase": "scf", "percent": 45, "current": 18, "total": 100},
                        "logs": [
                            "PySCF · starting · PBE0/6-31g* (damped)",
                            "PySCF · scf · cycle 18/100 E=-75.12345678 Eh ΔE=-2.40e-05",
                        ],
                    }
                }
            if path == "/api/jobs/qm-2":
                if not state["qm2_release"]:
                    return {
                        "json": {
                            "status": "running",
                            "progress": {"phase": "scf", "percent": 60, "current": 42, "total": 100},
                            "logs": ["PySCF · methane · cycle 42/100 E=-40.12340000 Eh"],
                        }
                    }
                return {
                    "json": {
                        "status": "error",
                        "error": "SCF did not converge after 100/100 cycles",
                        "diagnostics": {
                            "reason": "scf_not_converged",
                            "cycles": 100,
                            "max_cycle": 100,
                            "convergence": "damped",
                            "energy": -40.123456,
                            "delta_e": 1.2e-3,
                        },
                    }
                }
            return None

        self.conformer_requests.clear()
        self.submitted.clear()
        self.job_override = telemetry_override
        wl.locator("#start-batch").click()

        # Verify live cycle count in #job-text and active row cell, plus live log toggle.
        expect(wl.locator("#job-text")).to_contain_text("cycle 18/100", timeout=15000)
        wl.locator("#batch-status details summary").click()
        expect(wl.locator("#batch-status tbody tr").nth(0)).to_contain_text("cycle 18/100", timeout=15000)
        expect(wl.locator("#toggle-job-logs")).to_be_visible()
        wl.locator("#toggle-job-logs").click()
        expect(wl.locator("#job-logs")).to_be_visible()
        expect(wl.locator("#job-logs")).to_contain_text("cycle 18/100 E=-75.12345678 Eh")
        if capture_dir:
            p.screenshot(path=os.path.join(capture_dir, "batch_live_scf_logs.png"))

        # Advance to molecule 2 -> log buffer resets cleanly and shows Methane logs instead of Water logs.
        state["qm1_release"] = True
        expect(wl.locator("#job-text")).to_contain_text("cycle 42/100", timeout=15000)
        expect(wl.locator("#job-logs")).to_contain_text("PySCF · methane · cycle 42/100", timeout=15000)
        expect(wl.locator("#job-logs")).not_to_contain_text("E=-75.12345678")

        # Complete molecule 2 with scf_not_converged diagnostics.
        state["qm2_release"] = True
        expect(wl.locator("#retry-batch")).to_be_visible(timeout=30000)
        self.assertEqual(len(self.submitted), 2)
        self.assertEqual(self.submitted[0]["convergence"], "damped")
        self.assertEqual(self.submitted[1]["convergence"], "damped")

        # 3. Verify concise diagnostics, stabilized retry button, and cached-geometry Open in Calculate handoff.
        expect(wl.locator("#batch-retry-convergence")).to_have_value("damped")
        methane_row = wl.locator("#batch-status tbody tr").nth(1)
        expect(methane_row).to_contain_text("SCF not converged")
        expect(methane_row).to_contain_text("100/100")
        expect(methane_row).to_contain_text("E = -40.123456 Eh")
        expect(methane_row).to_contain_text("ΔE = +1.20e-3 Eh")
        expect(methane_row.locator(".batch-retry-stabilized")).to_be_visible()
        if capture_dir:
            p.screenshot(path=os.path.join(capture_dir, "batch_scf_failure_recovery.png"))

        self.conformer_requests.clear()
        methane_row.locator(".batch-open-calc").click()
        expect(wl.locator("#dialog")).to_be_visible()
        expect(wl.locator('#dialog select[aria-label="SCF convergence"]')).to_have_value("second_order")
        xyz_val = wl.locator("#dialog textarea").input_value()
        self.assertTrue(xyz_val.strip(), "Expected cached XYZ coordinates to be pre-populated")
        self.assertEqual(self.conformer_requests, [], "Should not re-embed via /api/studio/conformers")
        if capture_dir:
            p.screenshot(path=os.path.join(capture_dir, "batch_calc_handoff_cached_xyz.png"))
        wl.locator("#dismiss").click()

        # 4. Click stabilized retry (SOSCF) -> sends convergence="second_order" without re-embedding.
        self.conformer_requests.clear()
        self.job_override = None
        methane_row.locator(".batch-retry-stabilized").click()
        expect(wl.locator("#batch-status .batch-inspect")).to_have_count(2, timeout=30000)
        self.assertEqual(self.conformer_requests, [])
        self.assertEqual(self.submitted[-1]["name"], "Methane")
        self.assertEqual(self.submitted[-1]["convergence"], "second_order")

        # 5. Verify Studio snapshot persists convergence="second_order" and hydrates it after reload.
        p.wait_for_function(
            """() => {
                const raw = localStorage.getItem('zao-workbench-state');
                if (!raw) return false;
                const parsed = JSON.parse(raw);
                return parsed?.wavelens?.batchRun?.convergence === 'second_order';
            }""",
            timeout=15000,
        )
        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator("#batch-status")).to_be_visible(timeout=30000)
        # Re-open retry settings by verifying exported/hydrated convergence value in DOM
        expect(wl.locator("#batch-retry-convergence")).to_have_value("second_order")

    def test_wavelens_viewing_state_single_render_restore_slice_and_command_palette_calculate(self):
        p, wl = self.page, self.lens

        # 1. Open WaveLens and wait for default Butadiene sample to finish initial render
        p.locator("#tab-btn-wavelens").click()
        expect(wl.locator("#system option:checked")).to_have_text(re.compile("Butadiene", re.I), timeout=30000)
        expect(wl.locator("#reads div").first).to_be_visible(timeout=30000)

        # 2. Switch to Difference mode and tune viewing controls (including locked isovalue & map limit)
        wl.locator('[data-mode="map"]').click()
        expect(wl.locator("#map-limit")).to_be_visible(timeout=15000)
        wl.locator("#map-limit").fill("0.12")
        wl.locator("#map-limit").dispatch_event("input")

        wl.locator('[data-mode="diff"]').click()
        expect(wl.locator("#diff-options")).to_be_visible(timeout=15000)
        wl.locator("#operation").select_option("raw")
        wl.locator("#align").check()
        wl.locator("#interpolate").check()
        wl.locator("#resolution").select_option("40")
        wl.locator("#style").select_option("stick")
        wl.locator("#wire").check()
        wl.locator("#opacity").evaluate(
            """el => {
                el.value = '55';
                el.dispatchEvent(new Event('input', { bubbles: true }));
            }"""
        )
        wl.locator("#iso-value").fill("0.032")
        wl.locator("#iso-value").dispatch_event("change")
        expect(wl.locator("#iso-lock")).to_be_visible(timeout=15000)
        expect(wl.locator("#stage-busy")).to_be_hidden(timeout=30000)

        # Wait for debounced wl-snapshot persistence in localStorage
        p.wait_for_function(
            """() => {
                const raw = localStorage.getItem('zao-workbench-state');
                if (!raw) return false;
                const wlState = JSON.parse(raw)?.wavelens;
                return Boolean(
                    wlState &&
                    wlState.mode === 'diff' &&
                    wlState.operation === 'raw' &&
                    wlState.align === true &&
                    wlState.interpolate === true &&
                    wlState.resolution === 40 &&
                    wlState.style === 'stick' &&
                    wlState.wire === true &&
                    wlState.opacity === 55 &&
                    wlState.mapLimit === 0.12 &&
                    wlState.isoLocked === true &&
                    Math.abs(wlState.iso - 0.032) < 1e-9
                );
            }""",
            timeout=15000,
        )

        # 3. Instrument Worker.prototype.postMessage before reload to count render RPCs
        p.add_init_script(
            """(() => {
                const origPostMessage = Worker.prototype.postMessage;
                window.__wlRenderRpcCount = 0;
                Worker.prototype.postMessage = function(msg, ...rest) {
                    if (msg && msg.op === 'render') {
                        window.__wlRenderRpcCount += 1;
                    }
                    return origPostMessage.call(this, msg, ...rest);
                };
            })();"""
        )

        # Reload and verify all viewing controls survive with EXACTLY ONE worker render RPC
        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator('[data-mode="diff"]')).to_have_attribute("aria-pressed", "true", timeout=30000)
        expect(wl.locator("#reads div").first).to_be_visible(timeout=30000)
        expect(wl.locator("#stage-busy")).to_be_hidden(timeout=30000)

        render_count = wl.locator("body").evaluate("() => window.__wlRenderRpcCount")
        self.assertEqual(render_count, 1)
        expect(wl.locator("#operation")).to_have_value("raw")
        expect(wl.locator("#align")).to_be_checked()
        expect(wl.locator("#interpolate")).to_be_checked()
        expect(wl.locator("#resolution")).to_have_value("40")
        expect(wl.locator("#style")).to_have_value("stick")
        expect(wl.locator("#wire")).to_be_checked()
        expect(wl.locator("#opacity")).to_have_value("55")
        expect(wl.locator("#opacity-value")).to_have_text("55%")
        expect(wl.locator("#map-limit")).to_have_value("0.12")
        expect(wl.locator("#iso-value")).to_have_value("0.032")
        expect(wl.locator("#iso-lock")).to_be_visible()

        # Resetting iso auto-fit clears lock and marks snapshot dirty
        wl.locator("#iso-auto").click()
        expect(wl.locator("#iso-lock")).to_be_hidden(timeout=15000)
        p.wait_for_function(
            """() => {
                const wlState = JSON.parse(localStorage.getItem('zao-workbench-state') || '{}')?.wavelens;
                return wlState && wlState.isoLocked === false;
            }""",
            timeout=15000,
        )

        # 4. Switch to Slice mode, choose XZ plane and layer 7, reload, and verify preservation
        wl.locator('[data-mode="slice"]').click()
        expect(wl.locator("#slice-options")).to_be_visible(timeout=15000)
        expect(wl.locator("#stage-busy")).to_be_hidden(timeout=30000)
        wl.locator("#plane").select_option("XZ")
        wl.locator("#layer").evaluate(
            """el => {
                el.value = '7';
                el.dispatchEvent(new Event('input', { bubbles: true }));
            }"""
        )
        expect(wl.locator("#layer-value")).to_have_text(re.compile(r"^8/\d+$"))
        p.wait_for_function(
            """() => {
                const wlState = JSON.parse(localStorage.getItem('zao-workbench-state') || '{}')?.wavelens;
                return Boolean(
                    wlState &&
                    wlState.mode === 'slice' &&
                    wlState.slicePlane === 'XZ' &&
                    wlState.sliceLayer === 7
                );
            }""",
            timeout=15000,
        )

        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator('[data-mode="slice"]')).to_have_attribute("aria-pressed", "true", timeout=30000)
        expect(wl.locator("#stage-busy")).to_be_hidden(timeout=30000)
        slice_render_count = wl.locator("body").evaluate("() => window.__wlRenderRpcCount")
        self.assertEqual(slice_render_count, 1)
        expect(wl.locator("#plane")).to_have_value("XZ")
        expect(wl.locator("#layer")).to_have_value("7")
        expect(wl.locator("#layer-value")).to_have_text(re.compile(r"^8/\d+$"))

        # Clamping out-of-range sliceLayer in saved state to loaded grid max
        p.evaluate(
            """() => {
                const state = JSON.parse(localStorage.getItem('zao-workbench-state'));
                state.wavelens.sliceLayer = 9999;
                localStorage.setItem('zao-workbench-state', JSON.stringify(state));
            }"""
        )
        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator('[data-mode="slice"]')).to_have_attribute("aria-pressed", "true", timeout=30000)
        expect(wl.locator("#stage-busy")).to_be_hidden(timeout=30000)
        layer_max = wl.locator("#layer").get_attribute("max")
        expect(wl.locator("#layer")).to_have_value(layer_max)

        # 5. Command Palette Calculate pre-fills active dataset method and basis when prefs are unset
        wl.locator("body").evaluate("() => localStorage.removeItem('wavelens.calc.prefs')")
        wl.locator("#compute").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=15000)
        toolbar_method = wl.locator('#dialog select[aria-label="Method"]').input_value()
        toolbar_basis = wl.locator('#dialog select[aria-label="Basis"]').input_value()
        self.assertEqual(toolbar_method, "PBE0")
        self.assertEqual(toolbar_basis, "6-31g*")
        wl.locator("#dismiss").click()
        expect(wl.locator("#dialog")).to_be_hidden()

        p.keyboard.press("Control+k")
        palette = p.get_by_role("dialog", name="Command Palette")
        expect(palette).to_be_visible(timeout=10000)
        palette.get_by_role("option", name="WaveLens · New Calculation WaveLens").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=15000)
        expect(wl.locator('#dialog select[aria-label="Method"]')).to_have_value(toolbar_method)
        expect(wl.locator('#dialog select[aria-label="Basis"]')).to_have_value(toolbar_basis)
        wl.locator("#dismiss").click()

        # 6. Legacy snapshot without viewing fields falls back cleanly to HTML defaults
        p.evaluate(
            """() => {
                const state = JSON.parse(localStorage.getItem('zao-workbench-state'));
                state.wavelens = {
                    datasets: [{ kind: 'sample', sample: 'butadiene' }],
                    activeRef: { kind: 'sample', sample: 'butadiene' },
                    otherRef: null,
                    mode: 'single',
                    fieldA: '',
                    fieldB: '',
                    spin: 'α',
                    lastBatchResults: [],
                    batchRun: null,
                };
                localStorage.setItem('zao-workbench-state', JSON.stringify(state));
            }"""
        )
        p.reload()
        expect(p.locator("#panel-wavelens")).to_be_visible(timeout=30000)
        expect(wl.locator('[data-mode="single"]')).to_have_attribute("aria-pressed", "true", timeout=30000)
        expect(wl.locator("#stage-busy")).to_be_hidden(timeout=30000)
        expect(wl.locator("#resolution")).to_have_value("64")
        expect(wl.locator("#operation")).to_have_value("squared")
        expect(wl.locator("#align")).not_to_be_checked()
        expect(wl.locator("#interpolate")).not_to_be_checked()
        expect(wl.locator("#map-limit")).to_have_value("0.04")
        expect(wl.locator("#opacity")).to_have_value("78")
        expect(wl.locator("#opacity-value")).to_have_text("78%")
        expect(wl.locator("#wire")).not_to_be_checked()
        expect(wl.locator("#style")).to_have_value("ball")
        expect(wl.locator("#plane")).to_have_value("XY")
        expect(wl.locator("#iso-lock")).to_be_hidden()

    def test_single_molecule_quick_actions_from_smiles_cell_and_parity_bar(self):
        p, st, wl = self.page, self.studio, self.lens
        # 1. Encode two molecules and uncheck row 1 (Ethanol) so only row 0 (Water) is checked
        p.locator("#encode-smiles-input").fill("Water,O\nEthanol,CCO")
        p.locator("#btn-run-encode").click()
        expect(p.locator("#encode-results")).to_be_visible()
        row0 = p.locator("#encode-result-tbody tr").nth(0)
        row1 = p.locator("#encode-result-tbody tr").nth(1)
        row1.locator(".encode-row-check").uncheck()
        expect(row0.locator(".encode-row-check")).to_be_checked()
        expect(row1.locator(".encode-row-check")).not_to_be_checked()

        # Click WaveLens icon inside row 1's SMILES cell -> launches WaveLens with single molecule CCO
        row1.locator('.smiles-action-btn[data-card-action="wavelens"]').click()
        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        expect(wl.locator('#dialog input[aria-label="SMILES"]')).to_have_value("CCO")
        wl.locator("#dismiss").click()

        # Verify Encode checkboxes were NOT altered by the single-molecule WaveLens handoff
        p.locator("#tab-btn-encode").click()
        expect(row0.locator(".encode-row-check")).to_be_checked()
        expect(row1.locator(".encode-row-check")).not_to_be_checked()

        # Click Studio icon inside row 1's SMILES cell -> launches Studio with single molecule Ethanol
        row1.locator('.smiles-action-btn[data-card-action="studio"]').click()
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#rows tr")).to_have_count(1, timeout=60000)
        expect(st.locator("#rows tr").first).to_contain_text("Ethanol")
        st.locator("#close").click()
        expect(p.locator("#studio-shell")).to_be_hidden()
        expect(row0.locator(".encode-row-check")).to_be_checked()
        expect(row1.locator(".encode-row-check")).not_to_be_checked()

        # 2. Train parity point action bar WaveLens handoff
        p.route(
            "**/api/parse-csv",
            lambda r: r.fulfill(
                json={
                    "columns": ["name", "smiles", "logS"],
                    "smiles_col": "smiles",
                    "target_candidates": ["logS"],
                    "row_count": 2,
                    "rows": [
                        {"name": "Ethanol", "smiles": "CCO", "logS": "-0.3"},
                        {"name": "Water", "smiles": "O", "logS": "0.5"},
                    ],
                }
            ),
        )
        p.route(
            "**/api/train",
            lambda r: r.fulfill(json={"job_id": "train-wl-1"}),
        )
        p.route(
            "**/api/jobs/train-wl-1",
            lambda r: r.fulfill(
                json={
                    "id": "train-wl-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "ok": True,
                        "engine": "windows",
                        "task_type": "regression",
                        "model_name": "parity_wl_model",
                        "n_samples": 2,
                        "cv_scores": {"kernel": 0.9},
                        "blocks": {"kernel": ["zao"]},
                        "metrics": {"r2": 0.9, "rmse": 0.1, "mae": 0.1},
                        "parity": [
                            {"smiles": "CCO", "actual": -0.3, "predicted": -0.2},
                            {"smiles": "O", "actual": 0.5, "predicted": 0.4},
                        ],
                        "elapsed_sec": 0.3,
                    },
                }
            ),
        )
        p.locator("#tab-btn-train").click()
        p.locator("#train-file-input").set_input_files(
            {
                "name": "parity_demo.csv",
                "mimeType": "text/csv",
                "buffer": b"name,smiles,logS\nEthanol,CCO,-0.3\nWater,O,0.5\n",
            }
        )
        p.locator("#btn-run-train").click()
        first_dot = p.locator("#parity-svg-wrap svg circle").first
        expect(first_dot).to_be_visible()
        first_dot.click()
        parity_wl_btn = p.locator('#parity-point-actions [data-parity-action="wavelens"]')
        expect(parity_wl_btn).to_be_visible()
        expect(parity_wl_btn).to_have_text("Open in WaveLens")
        parity_wl_btn.click()
        expect(p.locator("#panel-wavelens")).to_be_visible()
        expect(wl.get_by_role("button", name="Run PySCF")).to_be_enabled(timeout=60000)
        expect(wl.locator('#dialog input[aria-label="SMILES"]')).to_have_value("CCO")
        wl.locator("#dismiss").click()

    def test_batch_replay_preserves_settings_caps_at_16_and_queues_without_overwriting_prefs(self):
        p = self.page
        wl = p.frame_locator("#wavelens-frame")
        # Seed local preferences that differ from historical batch settings (HF / sto-3g / esp: false)
        p.evaluate(
            """() => {
                localStorage.setItem('wavelens-lang', 'en');
                localStorage.setItem('wavelens-calc-prefs-v1', JSON.stringify({ method: 'HF', basis: 'sto-3g', esp: false }));
            }"""
        )
        p.click("#tab-btn-wavelens")
        expect(wl.locator("#system")).to_contain_text("1,3-Butadiene", timeout=30000)

        # 1. Send a 16-molecule wl-geometry batch replay with B3LYP / def2-svp / esp: true,
        #    truncation metadata, mixed settings, and a non-neutral cation row.
        rows16 = [
            {"name": "Water", "smiles": "O", "charge": 0, "multiplicity": 1},
            {"name": "BenzeneCation", "smiles": "c1ccccc1", "charge": 1, "multiplicity": 2},
            {"name": "Hydroxide", "smiles": "[OH-]", "charge": -1, "multiplicity": 1},
        ] + [{"name": f"Alkane_{i}", "smiles": "C" * i, "charge": 0, "multiplicity": 1} for i in range(1, 14)]

        p.evaluate(
            """(rows) => {
                const frame = document.getElementById('wavelens-frame');
                frame.contentWindow.postMessage({
                    kind: 'wl-geometry',
                    requestId: 'replay-16-test',
                    name: rows[0].name,
                    smiles: rows[0].smiles,
                    batch: rows,
                    method: 'B3LYP',
                    basis: 'def2-svp',
                    esp: true,
                    batchMeta: { totalUnique: 18, truncatedCount: 2, mixedSettings: true, nonNeutralCount: 2 },
                }, location.origin);
            }""",
            rows16,
        )

        expect(wl.locator("#dialog")).to_be_visible(timeout=15000)
        expect(wl.locator("#dialog strong")).to_contain_text("16 selected, 16 unique")
        # Controls are pre-filled with historical B3LYP / def2-svp / esp: true
        selects = wl.locator("#dialog select")
        expect(selects.nth(0)).to_have_value("B3LYP")
        expect(selects.nth(1)).to_have_value("def2-svp")
        expect(wl.locator("#batch-esp")).to_be_checked()

        # Saved local calc prefs MUST NOT be overwritten merely by opening historical replay modal
        saved_prefs = p.evaluate("() => JSON.parse(localStorage.getItem('wavelens-calc-prefs-v1'))")
        self.assertEqual(saved_prefs, {"method": "HF", "basis": "sto-3g", "esp": False})

        # Replay notice shows truncation (2 omitted), mixed settings, and non-neutral warning
        notice_box = wl.locator("#batch-replay-notice")
        expect(notice_box).to_be_visible()
        expect(notice_box).to_contain_text("omitted 2")
        expect(notice_box).to_contain_text("mixed method, basis, or ESP")
        expect(notice_box).to_contain_text("non-neutral or open-shell")

        # Opening BenzeneCation (neutral SMILES with historical charge +1, multiplicity 2) in Calculate preserves charge/multiplicity
        wl.locator('#dialog button[aria-label="Open BenzeneCation in Calculate"]').click()
        expect(wl.locator('#dialog select[aria-label="Charge"]')).to_have_value("1")
        expect(wl.locator('#dialog select[aria-label="Multiplicity"]')).to_have_value("2")
        wl.locator("#dismiss").click()

        # 2. Verify queued batch while WaveLens is busy preserves historical settings when resumed
        def hold_job(path, _req):
            if path.startswith("/api/jobs/"):
                return {"status": 200, "json": {"status": "running", "progress": {"phase": "scf", "percent": 30}}}
            return None

        self.job_override = hold_job
        wl.locator("#compute").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=10000)
        wl.locator("#dialog button.primary").click()
        expect(wl.locator("#cancel-job")).to_be_visible(timeout=15000)

        # Dispatch a historical batch while busy -> queued
        p.evaluate(
            """() => {
                const frame = document.getElementById('wavelens-frame');
                frame.contentWindow.postMessage({
                    kind: 'wl-geometry',
                    requestId: 'replay-queued-test',
                    name: 'Water',
                    smiles: 'O',
                    batch: [
                        { name: 'Water', smiles: 'O', charge: 0, multiplicity: 1 },
                        { name: 'Methane', smiles: 'C', charge: 0, multiplicity: 1 },
                    ],
                    method: 'B3LYP',
                    basis: 'def2-svp',
                    esp: true,
                }, location.origin);
            }"""
        )
        expect(wl.locator("#batch-pending")).to_be_visible(timeout=10000)

        # Finish the active job -> Review queued batch button appears -> opens with B3LYP / def2-svp / esp: true
        self.job_override = None
        expect(wl.locator("#review-pending-batch")).to_be_visible(timeout=30000)
        wl.locator("#review-pending-batch").click()
        expect(wl.locator("#dialog")).to_be_visible(timeout=15000)
        expect(wl.locator("#dialog select").nth(0)).to_have_value("B3LYP")
        expect(wl.locator("#dialog select").nth(1)).to_have_value("def2-svp")
        expect(wl.locator("#batch-esp")).to_be_checked()
        # Local prefs still untouched
        saved_prefs_after = p.evaluate("() => JSON.parse(localStorage.getItem('wavelens-calc-prefs-v1'))")
        self.assertEqual(saved_prefs_after, {"method": "HF", "basis": "sto-3g", "esp": False})
        wl.locator("#dismiss").click()



