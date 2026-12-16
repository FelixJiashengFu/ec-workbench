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
        self.assertIn("singleStudioPayload", self.wl_start)
        self.assertIn("syncStudioPlot", self.wl_start)
        self.assertIn("onResult", self.wl_calc)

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
            smiles = (req.post_data_json or {}).get("smiles", "O")
            return route.fulfill(json=_conformer_payload(smiles))
        if path == "/api/studio/preflight":
            body = req.post_data_json or {}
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
            return route.fulfill(json={"items": [], "inspected": 0, "total_received": 0})
        if path in {"/api/libraries", "/api/presets", "/api/preflight"}:
            return route.fulfill(json={})
        self.issues.append(path)
        return route.abort()

    def setUp(self):
        super().setUp()
        self.submitted = []
        self.encode_result = None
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
        wl.locator("#dialog select[aria-label=Method]").select_option("PBE0")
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
        wl.locator("#dialog select[aria-label=Method]").select_option("HF")
        wl.locator("#start-batch").click()
        wl.locator("#plot-in-studio").click(timeout=60000)

        # Both rows retain QM values!
        expect(p.locator("#studio-shell")).to_be_visible()
        expect(st.locator("#plot .plot-point[data-index]")).to_have_count(2)
        expect(st.locator("#qm-notice")).to_be_visible()
        expect(st.locator("#qm-notice")).to_contain_text("Mixed QM sources")

        # Clear QM columns removes QM axes and hides notice/button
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
