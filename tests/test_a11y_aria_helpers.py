"""Regression guards and browser tests for shared ARIA helpers and static markup."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    PlaywrightError = Exception
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
I18N_JS = STATIC / "i18n.js"
VALIDATION_JS = STATIC / "validation.js"
WAVELENS_UI_MJS = STATIC / "wavelens" / "ui.mjs"
THEORY_JS = STATIC / "theory.js"
THEORY_EN_JS = STATIC / "theory_en.js"


class _IndexElementCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, dict] = {}
        self.nav_eyebrows: list[dict] = []
        self.brand_text_tags: list[str] = []
        self.theory_legend_tags: list[dict] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if "id" in attr_map and attr_map["id"]:
            self.by_id[attr_map["id"]] = {"tag": tag, "attrs": attr_map}
        if "nav-eyebrow" in classes:
            self.nav_eyebrows.append({"tag": tag, "attrs": attr_map})
        if "brand-text" in classes:
            self.brand_text_tags.append(tag)
        if "theory-legend" in classes:
            self.theory_legend_tags.append({"tag": tag, "attrs": attr_map})


def _parse_index() -> _IndexElementCollector:
    parser = _IndexElementCollector()
    parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return parser


class StaticAriaHelpersAndMarkupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.parsed = _parse_index()
        cls.index = INDEX_HTML.read_text(encoding="utf-8")
        cls.app = APP_JS.read_text(encoding="utf-8")
        cls.i18n = I18N_JS.read_text(encoding="utf-8")
        cls.validation = VALIDATION_JS.read_text(encoding="utf-8")
        cls.theory = THEORY_JS.read_text(encoding="utf-8")
        cls.theory_en = THEORY_EN_JS.read_text(encoding="utf-8")

    def test_all_seven_static_progress_bars_have_progressbar_aria(self) -> None:
        expected = {
            "encode-progress-bar": "a11y.progress_encode",
            "train-progress-bar": "a11y.progress_train",
            "pred-progress-bar": "a11y.progress_predict",
            "egmof-gen-progress-bar": "a11y.progress_egmof_gen",
            "egmof-cif-progress-bar": "a11y.progress_egmof_cif",
            "search-progress-bar": "a11y.progress_search",
            "cluster-progress-bar": "a11y.progress_cluster",
        }
        for bar_id, i18n_key in expected.items():
            self.assertIn(bar_id, self.parsed.by_id, f"Missing #{bar_id}")
            attrs = self.parsed.by_id[bar_id]["attrs"]
            self.assertEqual(attrs.get("role"), "progressbar", f"#{bar_id} missing role='progressbar'")
            self.assertEqual(attrs.get("aria-valuemin"), "0", f"#{bar_id} missing aria-valuemin='0'")
            self.assertEqual(attrs.get("aria-valuemax"), "100", f"#{bar_id} missing aria-valuemax='100'")
            self.assertEqual(attrs.get("aria-valuenow"), "0", f"#{bar_id} missing aria-valuenow='0'")
            self.assertTrue(attrs.get("aria-label"), f"#{bar_id} missing aria-label")
            self.assertEqual(attrs.get("data-i18n-aria-label"), i18n_key, f"#{bar_id} missing i18n key")

    def test_queue_progress_bar_and_set_progress_aria_helper_wired(self) -> None:
        self.assertIn("function setProgressAria(barEl, options = {})", self.app)
        self.assertIn('id="queue-now-fill" role="progressbar" aria-valuemin="0" aria-valuemax="100"', self.app)
        self.assertIn('a11y.progress_queue', self.app)
        # 1 definition + 3 callers (updateProgressUI, pollJob error cleanup, updateQueueLiveDetails)
        calls = re.findall(r"\bsetProgressAria\(", self.app)
        self.assertGreaterEqual(len(calls), 4)

    def test_inline_live_regions_for_predict_badge_pagination_and_boltzmann(self) -> None:
        for elem_id in ("pred-status-badge", "encode-page-info"):
            self.assertIn(elem_id, self.parsed.by_id)
            attrs = self.parsed.by_id[elem_id]["attrs"]
            self.assertEqual(attrs.get("role"), "status", f"#{elem_id} missing role='status'")
            self.assertEqual(attrs.get("aria-live"), "polite", f"#{elem_id} missing aria-live='polite'")

        for name, src in (("theory.js", self.theory), ("theory_en.js", self.theory_en)):
            self.assertIn('<div class="demo-stat" role="status" aria-live="polite"></div>', src, name)

    def test_polling_and_queue_log_errors_route_to_zao_announce(self) -> None:
        poll_match = re.search(r"function pollJob\(.*?\n  \}", self.app, flags=re.S)
        self.assertIsNotNone(poll_match)
        poll_body = poll_match.group(0)
        self.assertIn("ZAO_ANNOUNCE.status(reconnectMsg)", poll_body)
        self.assertIn("ZAO_ANNOUNCE.alert(errMsg)", poll_body)

        log_match = re.search(r"async function loadQueueRunningLog\(.*?\n  \}", self.app, flags=re.S)
        self.assertIsNotNone(log_match)
        self.assertIn("ZAO_ANNOUNCE.alert(errMsg)", log_match.group(0))

    def test_interactive_chart_helpers_use_group_role_and_molecule_svg_keeps_img(self) -> None:
        chart_sem = re.search(r"function setChartSemantics\(.*?\n  \}", self.app, flags=re.S)
        self.assertIsNotNone(chart_sem)
        self.assertIn('svg.setAttribute("role", "group")', chart_sem.group(0))
        self.assertNotIn('svg.setAttribute("role", "img")', chart_sem.group(0))

        bind_chart = re.search(r"function bindAccessibleChart\(.*?\n  \}", self.app, flags=re.S)
        self.assertIsNotNone(bind_chart)
        self.assertIn('svg.setAttribute("role", "group")', bind_chart.group(0))

        mol_svg = re.search(r"function renderMoleculeSvg\(.*?\n  \}", self.app, flags=re.S)
        self.assertIsNotNone(mol_svg)
        self.assertIn('role="img"', mol_svg.group(0))

    def test_cluster_bridge_toggles_have_initial_aria_pressed_and_helper_wiring(self) -> None:
        self.assertEqual(self.parsed.by_id["cluster-bridge-src-picked"]["attrs"].get("aria-pressed"), "true")
        self.assertEqual(self.parsed.by_id["cluster-bridge-src-reps"]["attrs"].get("aria-pressed"), "false")
        bridge_fn = re.search(r"function updateClusterBridgeBar\([^)]*\)\s*\{.*?\n  \}", self.app, flags=re.S)
        self.assertIsNotNone(bridge_fn)
        self.assertIn("syncToggleGroupPressed(", bridge_fn.group(0))

    def test_boltzmann_slider_label_valuetext_and_toc_aria_current(self) -> None:
        self.assertIn('<label for="demo-boltzmann-t">温度 T (kcal/mol) =</label>', self.theory)
        self.assertIn('<label for="demo-boltzmann-t">Temperature T (kcal/mol) =</label>', self.theory_en)
        self.assertIn('slider.setAttribute("aria-valuetext", `${tFormatted} kcal/mol`)', self.theory)
        self.assertIn('a.setAttribute("aria-current", "location")', self.theory)
        self.assertIn('a.removeAttribute("aria-current")', self.theory)

    def test_structural_html_and_aria_nesting_fixes(self) -> None:
        self.assertEqual(self.brand_tags_clean(), ["div"])

        self.assertEqual(len(self.parsed.nav_eyebrows), 3)
        for eyebrow in self.parsed.nav_eyebrows:
            self.assertEqual(eyebrow["attrs"].get("aria-hidden"), "true")
            self.assertNotIn("role", eyebrow["attrs"])

        for prefix in ("encode", "train", "cluster"):
            card_id = f"{prefix}-rec-card"
            title_id = f"{prefix}-rec-title"
            self.assertEqual(self.parsed.by_id[card_id]["attrs"].get("aria-labelledby"), title_id)
            self.assertIn(title_id, self.parsed.by_id)

        self.assertEqual(len(self.parsed.theory_legend_tags), 1)
        legend = self.parsed.theory_legend_tags[0]
        self.assertEqual(legend["tag"], "section")
        self.assertEqual(legend["attrs"].get("aria-labelledby"), "theory-legend-title")
        self.assertNotIn("aria-label", legend["attrs"])
        self.assertIn("theory-legend-title", self.parsed.by_id)
        self.assertEqual(self.parsed.by_id["theory-legend-title"]["tag"], "strong")

    def brand_tags_clean(self) -> list[str]:
        return self.parsed.brand_text_tags

    def test_compose_accessible_label_exported_and_aligned_with_wavelens(self) -> None:
        self.assertIn("function composeAccessibleLabel(", self.i18n)
        self.assertRegex(self.i18n, r"const api = \{[^}]*\bcomposeAccessibleLabel\b[^}]*\};")

        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")

        script = f"""
        const {{ pathToFileURL }} = require("url");
        const i18n = require({json.dumps(str(I18N_JS))});
        (async () => {{
          const ui = await import(pathToFileURL({json.dumps(str(WAVELENS_UI_MJS))}).href);
          const samples = [
            ["保存输入 CSV", "A · 预测结果"],
            ["Save input CSV", "A · Predictions"],
            ["  Retry SOSCF  ", "  Benzene  "],
            ["Inspect", ""],
            ["Inspect", "   "],
            ["", "Benzene"],
            ["", ""],
            [null, "Benzene"],
            ["Inspect", null],
          ];
          const results = samples.map(([label, ctx]) => ({{
            i18n: i18n.composeAccessibleLabel(label, ctx),
            ui: ui.composeAccessibleLabel(label, ctx),
          }}));
          console.log(JSON.stringify(results));
        }})();
        """
        proc = subprocess.run(
            [node, "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        results = json.loads(proc.stdout)
        expected = [
            "保存输入 CSV · A · 预测结果",
            "Save input CSV · A · Predictions",
            "Retry SOSCF · Benzene",
            "Inspect",
            "Inspect",
            "Benzene",
            "",
            "Benzene",
            "Inspect",
        ]
        for pair, exp in zip(results, expected, strict=True):
            self.assertEqual(pair["i18n"], exp)
            self.assertEqual(pair["ui"], exp)

    def test_holdout_validation_save_buttons_and_i18n_label_pairs_satisfy_wcag_253(self) -> None:
        for btn_id in ("va-current-save", "va-reference-save", "va-training-save"):
            self.assertIn(btn_id, self.parsed.by_id, f"Missing #{btn_id}")
            attrs = self.parsed.by_id[btn_id]["attrs"]
            self.assertEqual(attrs.get("data-i18n"), "val.saveInput")

        self.assertIn("window.ZAO_I18N?.composeAccessibleLabel", self.validation)
        self.assertIn('save.setAttribute("aria-label", composeAccessibleLabel(tr("saveInput"), tr(key)));', self.validation)
        self.assertNotIn('tr("saveInputLabel"', self.validation)

        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")

        script = f"""
        const i18n = require({json.dumps(str(I18N_JS))});
        const out = {{}};
        for (const lang of ["zh", "en"]) {{
          const d = i18n.DICTS[lang];
          out[lang] = {{
            saveInput: d["val.saveInput"],
            saveInputLabel: d["val.saveInputLabel"],
            sources: {{
              current: d["val.current"],
              reference: d["val.reference"],
              training: d["val.training"],
            }},
            composed: {{
              current: i18n.composeAccessibleLabel(d["val.saveInput"], d["val.current"]),
              reference: i18n.composeAccessibleLabel(d["val.saveInput"], d["val.reference"]),
              training: i18n.composeAccessibleLabel(d["val.saveInput"], d["val.training"]),
            }},
          }};
        }}
        console.log(JSON.stringify(out));
        """
        proc = subprocess.run(
            [node, "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)

        self.assertEqual(data["zh"]["saveInput"], "保存输入 CSV")
        self.assertEqual(data["en"]["saveInput"], "Save input CSV")
        self.assertEqual(data["zh"]["saveInputLabel"], "保存输入 CSV · {source}")

        for lang in ("zh", "en"):
            visible = data[lang]["saveInput"]
            template = data[lang]["saveInputLabel"]
            for key, source in data[lang]["sources"].items():
                rendered_dict_label = template.replace("{source}", source)
                self.assertTrue(
                    rendered_dict_label.startswith(visible),
                    f"{lang} val.saveInputLabel ({rendered_dict_label!r}) must start with {visible!r}",
                )
                composed = data[lang]["composed"][key]
                self.assertEqual(composed, f"{visible} · {source}")
                self.assertTrue(
                    composed.startswith(visible),
                    f"{lang} composed label ({composed!r}) must start with {visible!r}",
                )


@unittest.skipUnless(sync_playwright, "install Playwright to run browser ARIA behavior tests")
class BrowserAriaHelpersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = (
            shutil.which("chromium")
            or shutil.which("chromium-browser")
            or shutil.which("google-chrome")
        )
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def _open_page(self, lang: str = "en", extra_routes=None):
        context = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.addCleanup(context.close)
        context.add_init_script(f"localStorage.setItem('zao-lang', {json.dumps(lang)});")
        page = context.new_page()
        page.set_default_timeout(5000)

        def route(req_route):
            path = urlsplit(req_route.request.url).path
            if extra_routes and extra_routes(req_route, path):
                return
            if path == "/":
                return req_route.fulfill(path=STATIC / "index.html")
            if path.startswith("/static/"):
                return req_route.fulfill(path=STATIC / path.removeprefix("/static/"))
            if path == "/api/system":
                return req_route.fulfill(json={"workbench_version": "0.9.0", "windows": {"zao": "0.1.0"}})
            if path == "/api/system/telemetry":
                return req_route.fulfill(json={"windows": {"zao": "0.1.0"}})
            if path == "/api/queue":
                return req_route.fulfill(
                    json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}
                )
            if path == "/api/history":
                return req_route.fulfill(
                    json={
                        "stats": {"total": 0, "by_status": {}, "by_kind": {}, "total_runtime_sec": 0},
                        "records": [],
                    }
                )
            if path in ("/api/presets", "/api/egmof/status", "/api/libraries"):
                return req_route.fulfill(json={"libraries": []})
            return req_route.fulfill(json={})

        page.route("http://workbench.test/**", route)
        page.goto("http://workbench.test/")
        return page

    def test_boltzmann_slider_valuetext_and_toc_aria_current(self) -> None:
        for lang, expected_label in (("zh", "温度 T (kcal/mol) ="), ("en", "Temperature T (kcal/mol) =")):
            with self.subTest(lang=lang):
                page = self._open_page(lang=lang)
                page.locator("#tab-btn-theory").click()
                page.wait_for_selector("#demo-boltzmann-t")

                label_text = page.locator('label[for="demo-boltzmann-t"]').text_content().strip()
                self.assertEqual(label_text, expected_label)
                self.assertEqual(
                    page.locator("#demo-boltzmann-t").get_attribute("aria-valuetext"),
                    "1.00 kcal/mol",
                )
                stat = page.locator("#demo-boltzmann .demo-stat")
                self.assertEqual(stat.get_attribute("role"), "status")
                # muteDuring restores inline regions on the next animation frame.
                expect(stat).to_have_attribute("aria-live", "polite")

                page.locator("#demo-boltzmann-t").evaluate(
                    "el => { el.value = '2.5'; el.dispatchEvent(new Event('input', { bubbles: true })); }"
                )
                self.assertEqual(
                    page.locator("#demo-boltzmann-t").get_attribute("aria-valuetext"),
                    "2.50 kcal/mol",
                )

                # Trigger intersection observer by scrolling to a section
                page.locator("#theory-toc .toc-item").first.click()
                page.wait_for_function(
                    "() => document.querySelectorAll('#theory-toc .toc-item[aria-current=\"location\"]').length >= 1"
                )
                current_items = page.locator('#theory-toc .toc-item[aria-current="location"]')
                self.assertEqual(current_items.count(), 1)

    def test_queue_progressbar_and_log_fetch_error_alert(self) -> None:
        running_snapshot = {
            "running": {
                "job_id": "job-q1",
                "kind": "encode",
                "label": "Encode demo",
                "job_status": "running",
                "running_sec": 4.2,
                "cancellable": True,
                "progress": {"phase": "encoding", "current": 4, "total": 10, "percent": 40},
            },
            "queued": [],
            "background": [],
            "total": 1,
            "active_total": 1,
        }

        def extra_routes(req_route, path):
            if path == "/api/queue":
                req_route.fulfill(json=running_snapshot)
                return True
            if path == "/api/jobs/job-q1":
                req_route.fulfill(status=500, json={"detail": "log backend offline"})
                return True
            return False

        page = self._open_page(lang="en", extra_routes=extra_routes)
        page.locator("#tab-btn-history").click()
        page.wait_for_selector("#queue-now-fill")

        fill = page.locator("#queue-now-fill")
        self.assertEqual(fill.get_attribute("role"), "progressbar")
        self.assertEqual(fill.get_attribute("aria-valuemin"), "0")
        self.assertEqual(fill.get_attribute("aria-valuemax"), "100")
        self.assertEqual(fill.get_attribute("aria-valuenow"), "40")
        self.assertTrue(fill.get_attribute("aria-label"))
        self.assertIn("40%", fill.get_attribute("aria-valuetext") or "")

        # Open running log -> fails with 500 -> announces via alert announcer
        page.locator("#btn-queue-toggle-log").click()
        page.wait_for_function(
            "() => (document.getElementById('a11y-alert-announcer')?.textContent || '').includes('log backend offline')"
        )

    def test_poll_retry_status_and_terminal_error_alert_and_indeterminate_progressbar(self) -> None:
        poll_calls = {"count": 0}

        def extra_routes(req_route, path):
            if path == "/api/encode":
                req_route.fulfill(json={"job_id": "job-enc-1"})
                return True
            if path == "/api/jobs/job-enc-1":
                poll_calls["count"] += 1
                if poll_calls["count"] == 1:
                    # Indeterminate running phase (total=0, percent=0)
                    req_route.fulfill(
                        json={
                            "job_id": "job-enc-1",
                            "status": "running",
                            "logs": ["starting"],
                            "progress": {"phase": "loading_model", "current": 0, "total": 0, "percent": 0},
                        }
                    )
                elif poll_calls["count"] == 2:
                    # Transient error -> triggers reconnect + ZAO_ANNOUNCE.status
                    req_route.fulfill(status=502, json={"detail": "temporary gateway error"})
                else:
                    # Terminal 404 -> triggers terminal error + ZAO_ANNOUNCE.alert + progressbar cleanup
                    req_route.fulfill(status=404, json={"detail": "job not found"})
                return True
            return False

        page = self._open_page(lang="en", extra_routes=extra_routes)
        page.locator("#encode-smiles-input").fill("Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        page.locator("#btn-run-encode").click()

        # First poll: indeterminate progress bar removes aria-valuenow
        page.wait_for_function(
            "() => document.getElementById('encode-progress-bar')?.classList.contains('indeterminate')"
        )
        bar = page.locator("#encode-progress-bar")
        self.assertEqual(bar.get_attribute("role"), "progressbar")
        self.assertIsNone(bar.get_attribute("aria-valuenow"))

        # Second poll: reconnect announces on status live region
        page.wait_for_function(
            "() => (document.getElementById('a11y-status-announcer')?.textContent || '').toLowerCase().includes('retrying')"
        )

        # Third poll: terminal 404 announces on alert live region and clears indeterminate
        page.wait_for_function(
            "() => (document.getElementById('a11y-alert-announcer')?.textContent || '').length > 0"
        )
        self.assertFalse(
            page.locator("#encode-progress-bar").evaluate("el => el.classList.contains('indeterminate')")
        )
        self.assertEqual(bar.get_attribute("aria-valuenow"), "0")

    def test_cluster_bridge_toggles_and_interactive_svg_chart_group_role(self) -> None:
        cluster_result = {
            "library": "demo_lib",
            "library_size": 2,
            "n_molecules": 2,
            "silhouette": 0.42,
            "n_picked": 1,
            "pick_spread": {"min_distance": 0.25, "mean_distance": 0.25},
            "pca": {
                "explained_ratio": [0.62, 0.28],
                "points": [
                    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "x": 0.1, "y": 0.2, "c": 0, "picked": True},
                    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "x": -0.3, "y": -0.1, "c": 1, "picked": False},
                ],
            },
            "clusters": [
                {
                    "id": 0,
                    "size": 1,
                    "share": 0.5,
                    "mean_similarity": 0.9,
                    "representative": {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "svg": "<svg><path d='M0 0'/></svg>"},
                },
                {
                    "id": 1,
                    "size": 1,
                    "share": 0.5,
                    "mean_similarity": 0.85,
                    "representative": {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "svg": "<svg><path d='M0 0'/></svg>"},
                },
            ],
            "picked": [
                {"rank": 1, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "cluster": 0, "svg": "<svg><path d='M0 0'/></svg>"},
            ],
        }

        def extra_routes(req_route, path):
            if path == "/api/libraries":
                req_route.fulfill(json={"libraries": [{"stem": "demo_lib", "usable": True, "n_molecules": 2, "dim": 2048}]})
                return True
            if path == "/api/cluster":
                req_route.fulfill(json={"job_id": "job-cl-1"})
                return True
            if path == "/api/jobs/job-cl-1":
                req_route.fulfill(json={"job_id": "job-cl-1", "status": "done", "logs": ["done"], "progress": {"percent": 100}, "result": cluster_result})
                return True
            return False

        page = self._open_page(lang="en", extra_routes=extra_routes)
        page.locator("#tab-btn-cluster").click()
        page.wait_for_function("() => document.getElementById('cluster-library')?.value === 'demo_lib'")
        page.locator("#btn-run-cluster").click()
        page.wait_for_selector("#cluster-svg-wrap svg")

        # Interactive SVG chart uses role="group" with focusable marks having aria-label
        chart_svg = page.locator("#cluster-svg-wrap svg").first
        self.assertEqual(chart_svg.get_attribute("role"), "group")
        marks = chart_svg.locator(".scatter-mark")
        self.assertEqual(marks.count(), 2)
        self.assertEqual(marks.first.get_attribute("tabindex"), "0")
        self.assertTrue(marks.first.get_attribute("aria-label"))

        # Static molecule SVG keeps role="img"
        mol_svg = page.locator("#cluster-list .paper-plate svg").first
        self.assertEqual(mol_svg.get_attribute("role"), "img")

        # Cluster bridge toggle group updates aria-pressed via syncToggleGroupPressed
        picked_btn = page.locator("#cluster-bridge-src-picked")
        reps_btn = page.locator("#cluster-bridge-src-reps")
        self.assertEqual(picked_btn.get_attribute("aria-pressed"), "true")
        self.assertEqual(reps_btn.get_attribute("aria-pressed"), "false")
        reps_btn.click()
        self.assertEqual(picked_btn.get_attribute("aria-pressed"), "false")
        self.assertEqual(reps_btn.get_attribute("aria-pressed"), "true")

    def test_holdout_validation_save_buttons_label_in_name_bilingual(self) -> None:
        expected_by_lang = {
            "zh": (
                "保存输入 CSV",
                {
                    "va-current-save": "A · 预测结果",
                    "va-reference-save": "B · 对照模型（可选）",
                    "va-training-save": "训练集（可选）",
                },
            ),
            "en": (
                "Save input CSV",
                {
                    "va-current-save": "A · Predictions",
                    "va-reference-save": "B · Reference (optional)",
                    "va-training-save": "Training set (optional)",
                },
            ),
        }

        page = self._open_page(lang="zh")
        page.locator("#tab-btn-train").click()
        page.wait_for_selector("#holdout-validation")

        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                if lang == "en":
                    page.evaluate('() => window.ZAO_I18N.setLang("en", false)')
                expected_visible, expected_sources = expected_by_lang[lang]
                for btn_id, expected_source in expected_sources.items():
                    btn = page.locator(f"#{btn_id}")
                    visible_text = (btn.text_content() or "").strip()
                    aria_label = btn.get_attribute("aria-label") or ""
                    self.assertEqual(visible_text, expected_visible)
                    self.assertEqual(aria_label, f"{expected_visible} · {expected_source}")
                    self.assertTrue(
                        aria_label.startswith(visible_text),
                        f"#{btn_id} ({lang}): aria-label {aria_label!r} must start with {visible_text!r}",
                    )


if __name__ == "__main__":
    unittest.main()
