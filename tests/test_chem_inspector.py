"""Local isotope and protonation checks without model weights or external services."""

import importlib.util
import json
from pathlib import Path
import re
import unittest

from app import studio_worker

STUDIO_CSS = Path(__file__).resolve().parents[1] / "app" / "static" / "studio.css"


class InspectorStyleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio_css = STUDIO_CSS.read_text(encoding="utf-8")

    def test_studio_table_rules_are_scoped_away_from_chem_inspector(self):
        self.assertNotRegex(self.studio_css, r"(?m)^#studio\s+(?:table|th|td|tbody|tr|:is\(td,th\))\b")
        self.assertIn("#studio .grid-scroll th {", self.studio_css)
        self.assertIn("#studio .grid-scroll td:last-child {", self.studio_css)

    def test_chem_inspector_scroll_padding_typography_and_peak_bar_outline(self):
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector\s*\{[^}]*scroll-padding-top:\s*var\(--table-sticky-clear\)\s*;",
        )
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector\s+th\s*\{[^}]*font-weight:\s*600\s*;",
        )
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector\s+td:last-child\s*\{[^}]*color:\s*var\(--text-primary\)\s*;",
        )
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector\s+\.peak-bar\s*\{[^}]*border:\s*1px\s+solid\s+var\(--control-border\)\s*;[^}]*border-left:\s*2px\s+solid\s+var\(--accent\)\s*;",
        )
        forced_start = self.studio_css.index("@media (forced-colors: active)")
        self.assertRegex(
            self.studio_css[forced_start:],
            r"#chem-inspector\s+\.peak-bar\s*\{\s*border:\s*1px\s+solid\s+CanvasText\s*;\s*\}",
        )

    def test_chem_inspector_stale_results_use_warning_border_and_tint_without_opacity(self):
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector\s+#inspect-results\s*\{[^}]*border:\s*1px\s+dashed\s+transparent\s*;",
        )
        self.assertRegex(
            self.studio_css,
            r"#chem-inspector\s+#inspect-results\s*\{[^}]*border-radius:\s*var\(--radius-control\)\s*;",
        )
        stale_match = re.search(
            r"#chem-inspector\s+#inspect-results\.is-stale\s*\{([^}]*)\}",
            self.studio_css,
        )
        self.assertIsNotNone(stale_match, "expected #chem-inspector #inspect-results.is-stale rule")
        stale_body = stale_match.group(1)
        self.assertNotRegex(stale_body, r"\bopacity\s*:")
        self.assertRegex(stale_body, r"border-color:\s*var\(--warn\)\s*;")
        self.assertRegex(stale_body, r"background:\s*var\(--warn-soft\)\s*;")

        reduced_start = self.studio_css.index("@media (prefers-reduced-motion: reduce)")
        forced_start = self.studio_css.index("@media (forced-colors: active)")
        self.assertLess(self.studio_css.index("#chem-inspector #inspect-results {"), reduced_start)
        self.assertRegex(
            self.studio_css[reduced_start:forced_start],
            r"#chem-inspector\s+#inspect-results\s*\{\s*transition:\s*none\s*;\s*\}",
        )
        self.assertRegex(
            self.studio_css[forced_start:],
            r"#chem-inspector\s+#inspect-results\.is-stale\s*\{\s*border:\s*1px\s+dashed\s+CanvasText\s*;\s*\}",
        )


class InspectorInputTests(unittest.TestCase):
    def test_worker_validates_before_loading_chemistry(self):
        for changes in (
            {"ph_min": -0.01}, {"ph_max": 14.01}, {"ph_min": 9, "ph_max": 8},
            {"ph_min": True}, {"ph_min": "6"}, {"ph_max": None}, {"ph_max": float("nan")},
            {"smiles": ""}, {"smiles": "C" * (studio_worker.MAX_SMILES + 1)},
        ):
            with self.subTest(changes=changes), self.assertRaises(studio_worker.InputError):
                studio_worker._worker("inspect", json.dumps({"smiles": "CCO", **changes}).encode())


@unittest.skipUnless(
    all(importlib.util.find_spec(p) for p in ("rdkit", "molmass", "dimorphite_dl", "fastapi", "multipart", "httpx")),
    "needs the installed chemistry and HTTP runtime",
)
class InspectorRouteTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        import httpx
        from fastapi import FastAPI
        from app import studio

        cls.httpx = httpx
        cls.app = FastAPI()
        cls.app.include_router(studio.router)
        cls.addClassCleanup(studio._POOL.shutdown)

    async def asyncSetUp(self):
        self.client = await self.enterAsyncContext(self.httpx.AsyncClient(
            transport=self.httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1/api/studio/"
        ))

    async def inspect(self, smiles, **params):
        response = await self.client.post("inspect", json={"smiles": smiles, **params})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return response.json()

    async def test_chlorine_mass_doublet_and_default_ph(self):
        result = await self.inspect("CCl")
        self.assertEqual(result["formula"], "CH3Cl")
        self.assertEqual((result["ph_min"], result["ph_max"]), (6.4, 8.4))
        peaks = {peak["nominal"]: peak for peak in result["peaks"]}
        self.assertEqual(list(peaks), sorted(peaks))
        self.assertAlmostEqual(peaks[50]["mass"], 49.99233, places=4)
        self.assertAlmostEqual(peaks[50]["intensity"], 100)
        self.assertAlmostEqual(peaks[52]["intensity"], 32, delta=1)

    async def test_acid_protonation_changes_without_reassigning_neutral_peaks(self):
        low = await self.inspect("CC(=O)O", ph_min=0, ph_max=0)
        high = await self.inspect("CC(=O)O", ph_min=14, ph_max=14)
        self.assertEqual(low["peaks"], high["peaks"])
        self.assertEqual(low["formula"], "C2H4O2")
        self.assertEqual(low["variants"][0]["charge"], 0)
        self.assertIn({"smiles": "CC(=O)[O-]", "formula": "C2H3O2-", "charge": -1}, high["variants"])
        both = await self.inspect("CC(=O)O", ph_min=0, ph_max=14)
        self.assertEqual({v["charge"] for v in both["variants"]}, {-1, 0})

    async def test_large_distributions_and_state_lists_are_bounded(self):
        brominated = await self.inspect("BrC(Br)(Br)C(Br)(Br)Br")
        peaks = brominated["peaks"]
        self.assertEqual(len(peaks), 12)
        self.assertAlmostEqual(max(p["intensity"] for p in peaks), 100)
        self.assertEqual([p["mass"] for p in peaks], sorted(p["mass"] for p in peaks))
        polyamine = await self.inspect("NCCNCCNCCNCCNCCN", ph_min=0, ph_max=14)
        self.assertEqual(len(polyamine["variants"]), 16)

    async def test_invalid_requests_rejected_without_poisoning_worker(self):
        for data in (
            {"smiles": "[13CH3]C"}, {"smiles": "C.C"}, {"smiles": "CC(=O)[O-]"}, {"smiles": "C1"},
            {"smiles": "[Tc]"}, {"smiles": "O", "ph_min": True}, {"smiles": "O", "ph_min": 9.0, "ph_max": 1.0},
            {"smiles": "O", "ph_max": 15},
        ):
            with self.subTest(data=data):
                response = await self.client.post("inspect", json=data)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual((await self.inspect("CCO"))["formula"], "C2H6O")
