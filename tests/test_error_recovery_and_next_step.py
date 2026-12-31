"""Static and Playwright browser tests for inline job error recovery and smart next-step bars."""

from __future__ import annotations

import json
import re
import shutil
import unittest
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
I18N_JS = STATIC / "i18n.js"
STYLES_CSS = STATIC / "styles.css"
THEME_CSS = STATIC / "theme.css"
GLASS_CSS = STATIC / "glass.css"


def _parse_rgb(color: str) -> tuple[int, int, int]:
    match = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", color.strip())
    if not match:
        raise AssertionError(f"Unexpected CSS color format: {color!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    channels = []
    for c in rgb:
        s = c / 255.0
        channels.append(s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    l1, l2 = _relative_luminance(fg), _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


class StaticErrorRecoveryAndNextStepTests(unittest.TestCase):
    """Dependency-free static checks for recovery banners, chain remediation, and smart next-step bars."""

    @classmethod
    def setUpClass(cls):
        cls.html = INDEX_HTML.read_text(encoding="utf-8")
        cls.js = APP_JS.read_text(encoding="utf-8")
        cls.i18n = I18N_JS.read_text(encoding="utf-8")
        cls.css = STYLES_CSS.read_text(encoding="utf-8")
        cls.theme_css = THEME_CSS.read_text(encoding="utf-8")
        cls.glass_css = GLASS_CSS.read_text(encoding="utf-8")

    def test_all_seven_recovery_banners_and_chain_remediation_in_html(self):
        for banner_id in (
            "encode-recovery-banner",
            "train-recovery-banner",
            "predict-recovery-banner",
            "egmof-gen-recovery-banner",
            "egmof-cif-recovery-banner",
            "search-recovery-banner",
            "cluster-recovery-banner",
        ):
            self.assertIn(f'id="{banner_id}" class="job-recovery-banner hidden"', self.html)
        self.assertIn('id="btn-chain-remediate"', self.html)

    def test_all_seven_next_step_hints_in_html(self):
        for hint_id in (
            "encode-next-step-hint",
            "train-next-step-hint",
            "predict-next-step-hint",
            "scaffold-next-step-hint",
            "egmof-next-step-hint",
            "search-next-step-hint",
            "cluster-next-step-hint",
        ):
            self.assertIn(f'id="{hint_id}" class="next-step-banner hidden"', self.html)

    def test_core_recovery_and_next_step_helpers_wired_in_js(self):
        for symbol in (
            "function classifyJobFailure(",
            "function executeRecoveryAction(",
            "function showJobRecoveryBanner(",
            "function handleJobSubmitFailure(",
            "function completeRecoveryCleanAction(",
            "function selectHistoryJobInList(",
            "function renderJobRecoveryBanner(",
            "function clearJobRecoveryBanner(",
            "function evaluateSmartNextStep(",
            "function renderSmartNextStepBar(",
            "function refreshAllSmartNextSteps(",
        ):
            self.assertIn(symbol, self.js)
        self.assertIn('"recovery.applied_smiles"', self.i18n)
        self.assertIn('recipeId: "predict_encode_cluster"', self.js)
        self.assertIn('id="predict-encode-cluster-hint"', self.html)
        for category in ("memory_oom", "wsl2_engine", "invalid_smiles", "cv_folds", "missing_model", "unknown"):
            self.assertIn(f'"{category}"', self.js)
        for selector in (".job-recovery-banner", ".next-step-banner", ".is-recommended-next-step"):
            self.assertIn(selector, self.css)

    def test_accent_fg_token_and_next_step_badge_styles(self):
        light_block = self.theme_css.split(":root {", 1)[1].split("}", 1)[0]
        dark_block = self.theme_css.split(':root[data-theme="dark"] {', 1)[1].split("}", 1)[0]

        self.assertIn("--accent-fg: #ffffff;", light_block)
        self.assertIn("--text-on-accent: #ffffff;", light_block)
        self.assertIn("--accent-fg: #0a1526;", dark_block)
        self.assertIn("--text-on-accent: #ffffff;", dark_block)
        self.assertIn("--accent: #f67e6a;", dark_block)

        badge_block = self.css.split(".next-step-badge {", 1)[1].split("}", 1)[0]
        self.assertIn("background: var(--accent);", badge_block)
        self.assertIn("color: var(--accent-fg);", badge_block)
        self.assertIn("border: 1px solid transparent;", badge_block)

    def test_error_snippet_is_keyboard_focusable_region_with_focus_visible_styles(self):
        self.assertIn('"recovery.error_snippet_label": "错误详情"', self.i18n)
        self.assertIn('"recovery.error_snippet_label": "Error details"', self.i18n)
        self.assertIn('snippet.setAttribute("tabindex", "0");', self.js)
        self.assertIn('snippet.setAttribute("role", "region");', self.js)
        self.assertIn('snippet.setAttribute("aria-label", t("recovery.error_snippet_label"));', self.js)
        self.assertIn("max-height: 72px;", self.css)
        self.assertIn("overflow-y: auto;", self.css)
        self.assertGreaterEqual(
            self.css.count(".job-recovery-error-snippet:focus-visible"),
            2,
            "styles.css must include .job-recovery-error-snippet:focus-visible in both primary and @supports fallback blocks",
        )
        self.assertGreaterEqual(
            self.glass_css.count(".job-recovery-error-snippet:focus-visible"),
            2,
            "glass.css must include .job-recovery-error-snippet:focus-visible in both primary and @supports fallback blocks",
        )


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class ErrorRecoveryAndNextStepBrowserTests(unittest.TestCase):
    """End-to-end Playwright browser tests for error recovery banners and smart next-step bars."""

    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(6000)
        self.errors: list[str] = []
        self.job_responses: dict[str, list[tuple[int, dict]]] = {}
        self.submit_errors: dict[str, tuple[int, dict]] = {}
        self.history_records: list[dict] = []
        self.history_logs: dict[str, list[str]] = {}
        self.post_counts: dict[str, int] = {}
        self.scaffold_response: dict | None = None
        self.egmof_extract_response: dict | None = None
        self.hold_system_requests = False
        self.held_system_routes: list = []
        self.saved_models: list[dict] = [
            {
                "name": "esol_model",
                "task_type": "regression",
                "size_kb": 42.0,
                "modified": "2026-12-18 10:00",
                "engine": "windows",
                "n_train": 24,
            }
        ]
        self.hardware_profile: dict = {
            "tier": "gpu_8gb",
            "batch_size": 16,
            "chunk_size": 200,
            "n_jobs": 2,
            "engine": "windows",
            "vram_gb": 8.0,
            "ram_gb": 32.0,
            "gpu_name": "RTX 2080",
            "cpu_count": 8,
            "precision": "fp32",
        }
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.10.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def _next_job_id(self, prefix: str) -> str:
        n = self.post_counts.get(prefix, 0) + 1
        self.post_counts[prefix] = n
        return f"{prefix}-{n}"

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=INDEX_HTML.read_text(encoding="utf-8"))
            return
        if path.startswith("/static/"):
            rel = path.removeprefix("/static/")
            file_path = STATIC / rel
            if not file_path.is_file():
                route.fulfill(status=404, body="not found")
                return
            ct = "application/javascript; charset=utf-8" if rel.endswith(".js") else "text/css; charset=utf-8"
            route.fulfill(status=200, content_type=ct, body=file_path.read_text(encoding="utf-8"))
            return

        if path == "/api/system":
            if self.hold_system_requests:
                self.held_system_routes.append(route)
                return
            self._fulfill_system(route)
            return

        if path == "/api/presets":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "encode_presets": {},
                        "scaffold_presets": {},
                        "train_demo_esol": [
                            {"name": "A", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": -1.0},
                            {"name": "B", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "logS": -2.0},
                            {"name": "C", "smiles": "c1ccccc1", "logS": -3.0},
                            {"name": "D", "smiles": "CCO", "logS": -0.5},
                        ],
                    }
                ),
            )
            return

        if path == "/api/queue":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}),
            )
            return

        if path == "/api/history":
            by_status: dict[str, int] = {}
            by_kind: dict[str, int] = {}
            for rec in self.history_records:
                st = rec.get("status") or "done"
                kd = rec.get("kind") or "encode"
                by_status[st] = by_status.get(st, 0) + 1
                by_kind[kd] = by_kind.get(kd, 0) + 1
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "records": self.history_records,
                        "total": len(self.history_records),
                        "offset": 0,
                        "limit": 50,
                        "stats": {
                            "total": len(self.history_records),
                            "by_status": by_status,
                            "by_kind": by_kind,
                            "total_runtime_sec": 12.5,
                        },
                    }
                ),
            )
            return

        if path.startswith("/api/history/") and path.endswith("/logs"):
            job_id = path.removeprefix("/api/history/").removesuffix("/logs")
            lines = self.history_logs.get(job_id, [])
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"job_id": job_id, "logs": lines}),
            )
            return

        if path == "/api/libraries":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "libraries": [
                            {
                                "stem": "demo_lib",
                                "npy_name": "demo_lib.npy",
                                "csv_name": "demo_lib.csv",
                                "n_molecules": 16,
                                "valid_count": 16,
                                "dim": 2048,
                                "usable": True,
                            }
                        ]
                    }
                ),
            )
            return

        if path == "/api/library/molecules":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "library": "demo_lib",
                        "total": 2,
                        "offset": 0,
                        "limit": 50,
                        "items": [
                            {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "valid": True},
                            {"index": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "valid": True},
                        ],
                    }
                ),
            )
            return

        if path == "/api/egmof/status":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "binary_found": True,
                        "models_ready": True,
                        "cif_builder_ready": True,
                        "catalog_count": 248,
                        "binary_path": "/bin/egmof-rs",
                        "models_dir": "/models",
                    }
                ),
            )
            return

        if path == "/api/inspect":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "total_received": 2,
                        "inspected": 2,
                        "items": [
                            {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "eligible": True, "mw": 180.16, "atoms": 21, "svg": "<svg></svg>"},
                            {"index": 1, "name": "BadMol", "smiles": "NOT_A_SMILES", "eligible": False, "reason": "SMILES 无法解析", "mw": 0, "atoms": 0, "svg": ""},
                        ],
                    }
                ),
            )
            return

        if path == "/api/preflight":
            body = json.loads(route.request.post_data or "{}")
            smiles = body.get("smiles") or []
            ineligible = [i for i, s in enumerate(smiles) if "NOT_A_SMILES" in s or "BAD" in s]
            dedup = [i for i in range(len(smiles)) if i not in ineligible]
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "total": len(smiles),
                        "eligible_count": len(dedup),
                        "ineligible_count": len(ineligible),
                        "ineligible_indices": ineligible,
                        "dedup_indices": dedup,
                        "ineligible_reasons": {str(i): "invalid_smiles" for i in ineligible},
                        "ineligible_samples": [
                            {"index": i, "name": f"Mol_{i + 1}", "smiles": smiles[i], "reason": "invalid_smiles"}
                            for i in ineligible
                        ],
                        "salt_collision_groups": 0,
                        "target_conflicts": 0,
                        "scaffolds": {"generic": {"unique_scaffolds": max(2, len(dedup))}},
                    }
                ),
            )
            return

        if path == "/api/library/match":
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"matched": 0, "total": 1, "suggestions": []}),
            )
            return

        if path == "/api/scaffold" and self.scaffold_response is not None:
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(self.scaffold_response),
            )
            return

        if path == "/api/egmof/extract-linkers" and self.egmof_extract_response is not None:
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(self.egmof_extract_response),
            )
            return

        if path in ("/api/encode", "/api/train", "/api/predict", "/api/egmof/generate", "/api/egmof/build-cif", "/api/search", "/api/cluster"):
            if path in self.submit_errors:
                status_code, err_payload = self.submit_errors[path]
                route.fulfill(status=status_code, content_type="application/json", body=json.dumps(err_payload))
                return
            prefix = path.removeprefix("/api/").replace("/", "_")
            job_id = self._next_job_id(prefix)
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": job_id}))
            return

        if path.startswith("/api/jobs/"):
            job_id = path.removeprefix("/api/jobs/")
            queue = self.job_responses.get(job_id) or [(200, {"job_id": job_id, "status": "error", "error": "Unexpected error", "logs": []})]
            status_code, payload = queue.pop(0) if len(queue) > 1 else queue[0]
            route.fulfill(status=status_code, content_type="application/json", body=json.dumps(payload))
            return

        route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True}))

    def _fulfill_system(self, route):
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "workbench_version": "0.10.0",
                    "gpu": {"available": True, "name": "RTX 2080", "vram_used_mib": 1024, "vram_total_mib": 8192, "temp_c": 52},
                    "ram": {"avail_gb": 24.0, "total_gb": 32.0},
                    "wsl2": {"available": True, "gpu_name": "RTX 2080"},
                    "hardware_profile": self.hardware_profile,
                    "models": self.saved_models,
                    "outputs": [{"name": "demo_lib.npy", "size_kb": 12.0, "modified": "2026-12-18 10:00"}],
                    "platform": "Windows",
                    "hf_cached": True,
                }
            ),
        )

    def _release_held_system_requests(self):
        self.hold_system_requests = False
        while self.held_system_routes:
            self._fulfill_system(self.held_system_routes.pop(0))

    def test_encode_oom_recovery_applies_hardware_profile_and_allows_manual_retry(self):
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O\nCaffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C")
        self.page.fill("#enc-batch", "64")
        self.page.fill("#enc-chunk", "500")
        self.page.fill("#enc-jobs", "8")

        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "error",
                    "error": "CUDA out of memory. Tried to allocate 2.00 GiB on RTX 2080.",
                    "logs": ["[10:00:01] Loading ZAO model...", "[10:00:04] RuntimeError: CUDA out of memory."],
                },
            )
        ]
        self.job_responses["encode-2"] = [
            (
                200,
                {
                    "job_id": "encode-2",
                    "status": "done",
                    "logs": ["[10:00:10] Encoded 2 molecules."],
                    "result": {
                        "valid_count": 2,
                        "total_count": 2,
                        "dim": 2048,
                        "elapsed_sec": 1.2,
                        "peak_vram_mib": 1400,
                        "engine": "windows",
                        "conformer_backend": "rdkit",
                        "output_npy_name": "retry_lib.npy",
                        "output_csv_name": "retry_lib.csv",
                        "cosine": {"names": ["Aspirin", "Caffeine"], "matrix": [[1.0, 0.5], [0.5, 1.0]]},
                        "pca": {"points": [{"name": "Aspirin", "x": 0.1, "y": 0.2}, {"name": "Caffeine", "x": -0.1, "y": -0.2}], "explained_ratio": [0.6, 0.4]},
                        "rows": [
                            {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "valid": True, "norm": 1.0, "preview": [0.1, 0.2, 0.3, 0.4]},
                            {"index": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "valid": True, "norm": 1.0, "preview": [0.2, 0.1, 0.3, 0.4]},
                        ],
                    },
                },
            )
        ]

        self.page.click("#btn-run-encode")

        banner = self.page.locator("#encode-recovery-banner")
        expect(banner).to_be_visible()
        expect(banner).to_have_attribute("data-recovery-category", "memory_oom")
        expect(banner.locator('[data-recovery-action="apply_hardware"]')).to_have_text("Apply Safe Hardware Settings")

        toast = self.page.locator("#global-toast")
        expect(toast).to_be_visible()
        expect(toast).to_have_attribute("data-persistent", "true")
        expect(toast.locator(".toast-action-btn")).to_have_text("Apply Safe Hardware Settings")

        # Capture screenshot of persistent inline recovery banner for PR visual check
        self.page.locator("#encode-progress-card").scroll_into_view_if_needed()
        self.page.screenshot(path="/tmp/recovery-banner.png", full_page=False)

        # Clicking hardware remediation applies safe parameters without auto-retrying
        banner.locator('[data-recovery-action="apply_hardware"]').click()
        expect(self.page.locator("#enc-batch")).to_have_value("16")
        expect(self.page.locator("#enc-chunk")).to_have_value("200")
        expect(self.page.locator("#enc-jobs")).to_have_value("2")
        expect(banner).to_have_class("job-recovery-banner is-applied")
        self.assertEqual(self.post_counts.get("encode", 0), 1)

        # Explicit click on Retry Job submits the second run and clears banner on success
        banner.locator('[data-recovery-action="retry_job"]').click()
        expect(self.page.locator("#encode-results")).to_be_visible()
        expect(banner).to_be_hidden()
        self.assertEqual(self.post_counts.get("encode", 0), 2)

    def test_encode_wsl2_error_switches_engine_and_updates_chunk_size(self):
        self.page.click("#eng-btn-wsl2")
        expect(self.page.locator("#enc-chunk")).to_have_value("200")
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")

        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "error",
                    "error": "WSL2 引擎仅支持 Windows 系统，请切换到本机引擎",
                    "logs": ["WSL2 bridge failed"],
                },
            )
        ]
        self.page.click("#btn-run-encode")

        banner = self.page.locator("#encode-recovery-banner")
        expect(banner).to_be_visible()
        expect(banner).to_have_attribute("data-recovery-category", "wsl2_engine")
        banner.locator('[data-recovery-action="switch_engine"]').click()

        expect(self.page.locator("#eng-btn-windows")).to_have_attribute("aria-pressed", "true")
        expect(self.page.locator("#eng-btn-wsl2")).to_have_attribute("aria-pressed", "false")
        expect(self.page.locator("#enc-chunk")).to_have_value("500")

    def test_encode_invalid_smiles_recovery_invokes_cleaner_with_undo(self):
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O\nBadMol,NOT_A_SMILES")
        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "error",
                    "error": "存在无法解析的 SMILES：NOT_A_SMILES",
                    "logs": ["SMILES parse error"],
                },
            )
        ]
        self.page.click("#btn-run-encode")

        banner = self.page.locator("#encode-recovery-banner")
        expect(banner).to_be_visible()
        expect(banner).to_have_attribute("data-recovery-category", "invalid_smiles")
        banner.locator('[data-recovery-action="clean_smiles"]').click()

        # Existing clean preview confirmation modal opens (never auto-cleans without user click)
        confirm_btn = self.page.locator("#clean-preview-confirm")
        expect(confirm_btn).to_be_visible()
        confirm_btn.click()

        # Undo bar is preserved and invalid SMILES removed
        expect(self.page.locator("#encode-clean-undo-bar")).to_be_visible()
        expect(self.page.locator("#btn-undo-encode-clean")).to_be_visible()
        self.assertNotIn("NOT_A_SMILES", self.page.locator("#encode-smiles-input").input_value())

    def test_remaining_six_panels_recovery_banners_and_unknown_error_diagnostics(self):
        # 1. Train: CV folds recovery
        self.page.click("#tab-btn-train")
        self.page.click("#btn-load-esol-demo")
        self.page.fill("#tr-cv", "5")
        self.job_responses["train-1"] = [
            (200, {"job_id": "train-1", "status": "error", "error": "独特骨架数 (3) 少于折数 (5)，请减少折数", "logs": ["CV error"]})
        ]
        self.page.click("#btn-run-train")
        train_banner = self.page.locator("#train-recovery-banner")
        expect(train_banner).to_be_visible()
        expect(train_banner).to_have_attribute("data-recovery-category", "cv_folds")
        train_banner.locator('[data-recovery-action="adjust_cv"]').click()
        expect(self.page.locator("#tr-cv")).to_have_value("3")

        # 2. Predict: Missing model recovery
        self.page.fill("#pred-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.job_responses["predict-1"] = [
            (200, {"job_id": "predict-1", "status": "error", "error": "未找到模型：esol_model", "logs": ["Model missing"]})
        ]
        self.page.click("#btn-run-predict")
        pred_banner = self.page.locator("#predict-recovery-banner")
        expect(pred_banner).to_be_visible()
        expect(pred_banner).to_have_attribute("data-recovery-category", "missing_model")
        expect(pred_banner.locator('[data-recovery-action="refresh_models"]')).to_be_visible()

        # 3. Search: Invalid SMILES recovery
        self.page.click("#tab-btn-search")
        self.page.click("#search-mode-new")
        self.page.fill("#search-query-smiles", "BAD_SMILES")
        self.job_responses["search-1"] = [
            (200, {"job_id": "search-1", "status": "error", "error": "Invalid SMILES query", "logs": ["SMILES error"]})
        ]
        self.page.click("#btn-run-search")
        search_banner = self.page.locator("#search-recovery-banner")
        expect(search_banner).to_be_visible()
        expect(search_banner).to_have_attribute("data-recovery-category", "invalid_smiles")
        expect(search_banner.locator('[data-recovery-action="clean_smiles"]')).to_be_visible()

        # 4. Cluster: OOM recovery
        self.page.click("#tab-btn-cluster")
        self.page.fill("#cluster-max", "4000")
        self.job_responses["cluster-1"] = [
            (200, {"job_id": "cluster-1", "status": "error", "error": "MemoryError: out of memory allocating matrix", "logs": ["OOM"]})
        ]
        self.page.click("#btn-run-cluster")
        cluster_banner = self.page.locator("#cluster-recovery-banner")
        expect(cluster_banner).to_be_visible()
        expect(cluster_banner).to_have_attribute("data-recovery-category", "memory_oom")
        cluster_banner.locator('[data-recovery-action="apply_hardware"]').click()
        expect(self.page.locator("#cluster-max")).to_have_value("1000")

        # 5. EGMOF Generate + 6. EGMOF CIF (unknown error -> Copy Logs + Open Job Logs)
        self.page.click("#tab-btn-egmof")
        self.job_responses["egmof_generate-1"] = [
            (200, {"job_id": "egmof_generate-1", "status": "error", "error": "CUDA out of memory in egmof-rs", "logs": ["OOM"]})
        ]
        self.page.click("#btn-run-egmof-gen")
        egmof_gen_banner = self.page.locator("#egmof-gen-recovery-banner")
        expect(egmof_gen_banner).to_be_visible()
        expect(egmof_gen_banner).to_have_attribute("data-recovery-category", "memory_oom")

        # Run a successful EGMOF generation so state.egmofMofs/egmofMofSelected are populated for CIF assembly
        self.job_responses["egmof_generate-2"] = [
            (
                200,
                {
                    "job_id": "egmof_generate-2",
                    "status": "done",
                    "logs": ["Generated 1 MOF"],
                    "result": {
                        "mofs": [
                            {
                                "index": 0,
                                "filename": "pcu+N1+E1",
                                "topology": "pcu",
                                "node": "N1",
                                "edge": "E1",
                                "wmse": 0.1,
                                "pred_value": 25.0,
                            }
                        ],
                        "total_gen_sec": 0.5,
                        "passed": 1,
                        "total": 1,
                    },
                },
            )
        ]
        self.page.click("#btn-run-egmof-gen")
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()
        expect(egmof_gen_banner).to_be_hidden()

        self.job_responses["egmof_build-cif-1"] = [
            (200, {"job_id": "egmof_build-cif-1", "status": "error", "error": "PORMAKE topology mismatch xyz", "logs": ["Unknown error trace"]})
        ]
        self.page.click("#btn-egmof-build-cif")
        egmof_cif_banner = self.page.locator("#egmof-cif-recovery-banner")
        expect(egmof_cif_banner).to_be_visible()
        expect(egmof_cif_banner).to_have_attribute("data-recovery-category", "unknown")
        expect(egmof_cif_banner.locator('[data-recovery-action="copy_logs"]')).to_be_visible()
        egmof_cif_banner.locator('[data-recovery-action="open_logs"]').click()
        expect(self.page.locator("#panel-history")).to_have_class("tab-panel active")

    def test_paused_workflow_chain_offers_remediation_alongside_retry(self):
        # Start encode_to_search recipe with OOM failure on encode step
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.page.fill("#enc-batch", "64")
        self.page.fill("#enc-chunk", "500")
        self.job_responses["encode-1"] = [
            (200, {"job_id": "encode-1", "status": "error", "error": "CUDA out of memory while encoding", "logs": ["OOM"]})
        ]
        # Trigger workflow chain via command palette
        self.page.keyboard.press("Control+k")
        self.page.fill("#command-palette-input", "Encode -> Similarity Search")
        self.page.locator("#command-palette-list [role='option']", has_text="Encode -> Similarity Search").first.click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_hidden()

        chain_banner = self.page.locator("#workflow-chain-banner")
        expect(chain_banner).to_be_visible()
        expect(chain_banner).to_have_class("workflow-chain-banner is-paused")
        rem_btn = self.page.locator("#btn-chain-remediate")
        expect(rem_btn).to_be_visible()
        expect(rem_btn).to_have_text("Apply Safe Hardware Settings")
        expect(self.page.locator("#btn-retry-chain")).to_be_visible()

        rem_btn.click()
        expect(self.page.locator("#enc-batch")).to_have_value("16")
        expect(self.page.locator("#enc-chunk")).to_have_value("200")
        self.assertEqual(self.post_counts.get("encode", 0), 1)

    def test_smart_next_step_bar_highlights_primary_action_and_hands_off_cleanly(self):
        rows = [
            {"index": i, "name": f"Mol_{i + 1}", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "valid": True, "norm": 1.0, "preview": [0.1, 0.2, 0.3, 0.4]}
            for i in range(14)
        ]
        self.page.fill("#encode-smiles-input", "\n".join(f"Mol_{i + 1},CC(=O)Oc1ccccc1C(=O)O" for i in range(14)))
        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "valid_count": 14,
                        "total_count": 14,
                        "dim": 2048,
                        "elapsed_sec": 1.4,
                        "peak_vram_mib": 1200,
                        "engine": "windows",
                        "conformer_backend": "rdkit",
                        "output_npy_name": "demo_lib.npy",
                        "output_csv_name": "demo_lib.csv",
                        "cosine": {"names": ["Mol_1", "Mol_2"], "matrix": [[1.0, 0.8], [0.8, 1.0]]},
                        "pca": {"points": [{"name": "Mol_1", "x": 0.1, "y": 0.2}], "explained_ratio": [0.7, 0.3]},
                        "rows": rows,
                    },
                },
            )
        ]

        self.page.click("#btn-run-encode")
        expect(self.page.locator("#encode-results")).to_be_visible()

        # Large encoded library (>= 12 valid) highlights Cluster as primary next step while keeping Search accessible
        hint = self.page.locator("#encode-next-step-hint")
        expect(hint).to_be_visible()
        expect(hint).to_contain_text("Next Step")
        expect(hint).to_contain_text("demo_lib")

        cluster_btn = self.page.locator("#btn-encode-to-cluster")
        search_btn = self.page.locator("#btn-encode-to-search")
        expect(cluster_btn).to_have_attribute("data-recommended-next-step", "true")
        expect(cluster_btn).to_have_class("btn btn-sm btn-primary is-recommended-next-step")
        expect(search_btn).to_be_visible()
        expect(search_btn).to_have_class("btn btn-sm btn-secondary")

        # Capture screenshot of smart next-step bar for PR visual check
        self.page.locator("#encode-bridge-bar").scroll_into_view_if_needed()
        self.page.screenshot(path="/tmp/next-step-bar.png", full_page=False)

        # Toggle language to Chinese and verify next-step text updates
        self.page.click("#btn-lang-toggle")
        expect(hint).to_contain_text("推荐下一步")
        self.page.click("#btn-lang-toggle")
        expect(hint).to_contain_text("Next Step")

        # One-click handoff opens Cluster panel with library prefilled
        cluster_btn.click()
        expect(self.page.locator("#panel-cluster")).to_have_class("tab-panel active")
        expect(self.page.locator("#cluster-library")).to_have_value("demo_lib")

    def test_next_step_badge_contrast_in_light_and_dark_themes(self):
        rows = [
            {"index": i, "name": f"Mol_{i + 1}", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "valid": True, "norm": 1.0, "preview": [0.1, 0.2, 0.3, 0.4]}
            for i in range(14)
        ]
        self.page.fill("#encode-smiles-input", "\n".join(f"Mol_{i + 1},CC(=O)Oc1ccccc1C(=O)O" for i in range(14)))
        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "valid_count": 14,
                        "total_count": 14,
                        "dim": 2048,
                        "elapsed_sec": 1.4,
                        "peak_vram_mib": 1200,
                        "engine": "windows",
                        "conformer_backend": "rdkit",
                        "output_npy_name": "demo_lib.npy",
                        "output_csv_name": "demo_lib.csv",
                        "cosine": {"names": ["Mol_1", "Mol_2"], "matrix": [[1.0, 0.8], [0.8, 1.0]]},
                        "pca": {"points": [{"name": "Mol_1", "x": 0.1, "y": 0.2}], "explained_ratio": [0.7, 0.3]},
                        "rows": rows,
                    },
                },
            )
        ]

        self.page.click("#btn-run-encode")
        expect(self.page.locator("#encode-results")).to_be_visible()

        badge = self.page.locator("#encode-next-step-hint .next-step-badge")
        primary_btn = self.page.locator("#btn-encode-to-cluster")
        expect(badge).to_be_visible()
        expect(primary_btn).to_be_visible()

        for expected_theme in ("light", "dark"):
            current_theme = self.page.evaluate("() => document.documentElement.dataset.theme")
            if current_theme != expected_theme:
                self.page.click("[data-theme-toggle]")
                expect(self.page.locator("html")).to_have_attribute("data-theme", expected_theme)

            styles = self.page.evaluate(
                """() => {
                    const badge = document.querySelector('#encode-next-step-hint .next-step-badge');
                    const btn = document.querySelector('#btn-encode-to-cluster');
                    const bs = getComputedStyle(badge);
                    const ps = getComputedStyle(btn);
                    return {
                        badgeColor: bs.color,
                        badgeBg: bs.backgroundColor,
                        badgeBorderStyle: bs.borderTopStyle,
                        badgeBorderWidth: bs.borderTopWidth,
                        btnColor: ps.color,
                        btnBgImage: ps.backgroundImage,
                    };
                }"""
            )

            ratio = _contrast_ratio(_parse_rgb(styles["badgeColor"]), _parse_rgb(styles["badgeBg"]))
            self.assertGreaterEqual(
                ratio,
                4.5,
                f"{expected_theme} .next-step-badge contrast {ratio:.2f}:1 < 4.5:1 "
                f"(color={styles['badgeColor']}, bg={styles['badgeBg']})",
            )
            self.assertEqual(styles["badgeBorderStyle"], "solid")
            self.assertEqual(styles["badgeBorderWidth"], "1px")

            # Primary buttons keep white text over dark --accent-grad with >= 4.5:1 contrast
            self.assertEqual(_parse_rgb(styles["btnColor"]), (255, 255, 255))
            stops = re.findall(r"rgba?\(\s*\d+\s*,\s*\d+\s*,\s*\d+(?:\s*,\s*[\d.]+)?\s*\)", styles["btnBgImage"])
            self.assertTrue(stops, f"{expected_theme} .btn-primary missing gradient stops: {styles['btnBgImage']}")
            for stop in stops:
                btn_ratio = _contrast_ratio((255, 255, 255), _parse_rgb(stop))
                self.assertGreaterEqual(
                    btn_ratio,
                    4.5,
                    f"{expected_theme} .btn-primary contrast {btn_ratio:.2f}:1 < 4.5:1 against {stop}",
                )

    def test_error_snippet_keyboard_focus_ring_accessible_name_and_scrolling(self):
        long_error = "\n".join(
            [
                "RuntimeError: CUDA out of memory while encoding batch 1 of 4 on RTX 2080 (8.00 GiB total).",
                "Traceback line 1: File 'app/worker.py', line 142, in run_encode_batch -> model.forward(tokens)",
                "Traceback line 2: File 'torch/nn/modules/module.py', line 1518, in _wrapped_call_impl",
                "Traceback line 3: File 'zao/encoder.py', line 289, in encode_conformers -> attn_out = q @ k.T",
                "Traceback line 4: Tried to allocate 2.40 GiB (GPU 0; 8.00 GiB total capacity; 6.85 GiB already allocated).",
                "Traceback line 5: Final diagnostic line at the bottom of the scrollable error snippet.",
            ]
        )
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "error",
                    "error": long_error,
                    "logs": ["[10:00:01] Starting encode...", "[10:00:04] CUDA out of memory"],
                },
            )
        ]

        self.page.click("#btn-run-encode")

        banner = self.page.locator("#encode-recovery-banner")
        expect(banner).to_be_visible()
        snippet = banner.locator(".job-recovery-error-snippet")
        expect(snippet).to_be_visible()
        expect(snippet).to_have_attribute("tabindex", "0")
        expect(snippet).to_have_attribute("role", "region")
        expect(snippet).to_have_attribute("aria-label", "Error details")

        # Verify overflowing compact container (max-height: 72px, overflow-y: auto)
        metrics = snippet.evaluate(
            """el => ({
                tabIndex: el.tabIndex,
                scrollHeight: el.scrollHeight,
                clientHeight: el.clientHeight,
                scrollTop: el.scrollTop,
                maxHeight: getComputedStyle(el).maxHeight,
                overflowY: getComputedStyle(el).overflowY,
            })"""
        )
        self.assertEqual(metrics["tabIndex"], 0)
        self.assertEqual(metrics["maxHeight"], "72px")
        self.assertEqual(metrics["overflowY"], "auto")
        self.assertGreater(metrics["scrollHeight"], metrics["clientHeight"])
        self.assertEqual(metrics["scrollTop"], 0)

        def assert_focus_ring_matches_theme_tokens():
            banner.locator(".job-recovery-dismiss").focus()
            self.page.keyboard.press("Tab")
            expect(snippet).to_be_focused()
            focus_info = snippet.evaluate(
                """el => {
                    const cs = getComputedStyle(el);
                    const root = getComputedStyle(document.documentElement);
                    const probe = document.createElement('div');
                    probe.style.outlineColor = root.getPropertyValue('--focus-color').trim();
                    probe.style.boxShadow = `0 0 0 2px ${root.getPropertyValue('--focus-halo').trim()}`;
                    document.body.appendChild(probe);
                    const probeCs = getComputedStyle(probe);
                    const expectedOutlineColor = probeCs.outlineColor;
                    const expectedBoxShadow = probeCs.boxShadow;
                    probe.remove();
                    return {
                        matchesFocusVisible: el.matches(':focus-visible'),
                        outlineStyle: cs.outlineStyle,
                        outlineWidth: cs.outlineWidth,
                        outlineOffset: cs.outlineOffset,
                        outlineColor: cs.outlineColor,
                        boxShadow: cs.boxShadow,
                        expectedOutlineColor,
                        expectedBoxShadow,
                    };
                }"""
            )
            self.assertTrue(focus_info["matchesFocusVisible"])
            self.assertEqual(focus_info["outlineStyle"], "solid")
            self.assertEqual(focus_info["outlineWidth"], "2px")
            self.assertEqual(focus_info["outlineOffset"], "2px")
            self.assertEqual(focus_info["outlineColor"], focus_info["expectedOutlineColor"])
            self.assertNotEqual(focus_info["boxShadow"], "none")
            self.assertEqual(focus_info["boxShadow"], focus_info["expectedBoxShadow"])

        # Light theme focus ring check
        assert_focus_ring_matches_theme_tokens()

        # Keyboard scrolling with ArrowDown and PageDown
        self.page.keyboard.press("ArrowDown")
        self.page.wait_for_function(
            "() => (document.querySelector('#encode-recovery-banner .job-recovery-error-snippet')?.scrollTop || 0) > 0"
        )
        after_arrow = snippet.evaluate("el => el.scrollTop")
        self.assertGreater(after_arrow, 0, "ArrowDown should scroll the focused error snippet")

        self.page.keyboard.press("PageDown")
        self.page.wait_for_function(
            "prev => (document.querySelector('#encode-recovery-banner .job-recovery-error-snippet')?.scrollTop || 0) > prev",
            arg=after_arrow,
        )
        after_pagedown = snippet.evaluate("el => el.scrollTop")
        self.assertGreater(after_pagedown, after_arrow, "PageDown should scroll further down")

        # Dark theme focus ring check
        self.page.click("#btn-theme-toggle")
        expect(self.page.locator("html")).to_have_attribute("data-theme", "dark")
        assert_focus_ring_matches_theme_tokens()

        # Language switch updates aria-label dynamically
        self.page.click("#btn-lang-toggle")
        expect(snippet).to_have_attribute("aria-label", "错误详情")
        self.page.click("#btn-lang-toggle")
        expect(snippet).to_have_attribute("aria-label", "Error details")

    def test_synchronous_submit_errors_render_inline_recovery_across_all_seven_panels(self):
        # 1. Encode synchronous 500 OOM
        self.submit_errors["/api/encode"] = (500, {"detail": "CUDA out of memory while initializing encoder"})
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.page.click("#btn-run-encode")
        enc_banner = self.page.locator("#encode-recovery-banner")
        expect(enc_banner).to_be_visible()
        expect(enc_banner).to_have_attribute("data-recovery-category", "memory_oom")
        expect(enc_banner.locator('[data-recovery-action="apply_hardware"]')).to_be_visible()
        expect(self.page.locator("#encode-log-box")).to_contain_text("CUDA out of memory")

        # 2. Train synchronous 400 CV folds
        self.submit_errors["/api/train"] = (400, {"detail": "Cannot have number of splits n_splits=5 greater than samples"})
        self.page.click("#tab-btn-train")
        self.page.click("#btn-load-esol-demo")
        self.page.click("#btn-run-train")
        train_banner = self.page.locator("#train-recovery-banner")
        expect(train_banner).to_be_visible()
        expect(train_banner).to_have_attribute("data-recovery-category", "cv_folds")
        expect(train_banner.locator('[data-recovery-action="adjust_cv"]')).to_be_visible()

        # 3. Predict synchronous 404 missing model
        self.submit_errors["/api/predict"] = (404, {"detail": "Model not found: esol_model.joblib"})
        self.page.fill("#pred-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.page.click("#btn-run-predict")
        pred_banner = self.page.locator("#predict-recovery-banner")
        expect(pred_banner).to_be_visible()
        expect(pred_banner).to_have_attribute("data-recovery-category", "missing_model")
        expect(pred_banner.locator('[data-recovery-action="refresh_models"]')).to_be_visible()

        # 4. Search synchronous 400 invalid SMILES (progress card must stay visible!)
        self.submit_errors["/api/search"] = (400, {"detail": "Invalid SMILES query submitted"})
        self.page.click("#tab-btn-search")
        self.page.click("#search-mode-new")
        self.page.fill("#search-query-smiles", "CC(=O)Oc1ccccc1C(=O)O")
        self.page.click("#btn-run-search")
        expect(self.page.locator("#search-progress-card")).to_be_visible()
        search_banner = self.page.locator("#search-recovery-banner")
        expect(search_banner).to_be_visible()
        expect(search_banner).to_have_attribute("data-recovery-category", "invalid_smiles")
        expect(self.page.locator("#search-log-box")).to_contain_text("Invalid SMILES query submitted")
        self.page.locator("#search-progress-card").scroll_into_view_if_needed()
        self.page.screenshot(path="/tmp/search-submit-recovery.png", full_page=False)

        # 5. Cluster synchronous 500 OOM (progress card must stay visible!)
        self.submit_errors["/api/cluster"] = (500, {"detail": "MemoryError: out of memory allocating distance matrix"})
        self.page.click("#tab-btn-cluster")
        self.page.click("#btn-run-cluster")
        expect(self.page.locator("#cluster-progress-card")).to_be_visible()
        cluster_banner = self.page.locator("#cluster-recovery-banner")
        expect(cluster_banner).to_be_visible()
        expect(cluster_banner).to_have_attribute("data-recovery-category", "memory_oom")
        expect(cluster_banner.locator('[data-recovery-action="apply_hardware"]')).to_be_visible()
        expect(self.page.locator("#cluster-log-box")).to_contain_text("MemoryError")

        # 6. EGMOF Generate synchronous 500 OOM
        self.submit_errors["/api/egmof/generate"] = (500, {"detail": "CUDA out of memory launching egmof-rs"})
        self.page.click("#tab-btn-egmof")
        self.page.click("#btn-run-egmof-gen")
        egmof_gen_banner = self.page.locator("#egmof-gen-recovery-banner")
        expect(egmof_gen_banner).to_be_visible()
        expect(egmof_gen_banner).to_have_attribute("data-recovery-category", "memory_oom")

        # 7. EGMOF CIF Build synchronous 500 error (populate MOFs first)
        self.submit_errors.pop("/api/egmof/generate", None)
        self.job_responses["egmof_generate-1"] = [
            (
                200,
                {
                    "job_id": "egmof_generate-1",
                    "status": "done",
                    "logs": ["Generated 1 MOF"],
                    "result": {
                        "mofs": [
                            {
                                "index": 0,
                                "filename": "pcu+N1+E1",
                                "topology": "pcu",
                                "node": "N1",
                                "edge": "E1",
                                "wmse": 0.1,
                                "pred_value": 25.0,
                            }
                        ],
                        "total_gen_sec": 0.5,
                        "passed": 1,
                        "total": 1,
                    },
                },
            )
        ]
        self.page.click("#btn-run-egmof-gen")
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()

        self.submit_errors["/api/egmof/build-cif"] = (500, {"detail": "CIF builder queue rejected request"})
        self.page.click("#btn-egmof-build-cif")
        egmof_cif_banner = self.page.locator("#egmof-cif-recovery-banner")
        expect(egmof_cif_banner).to_be_visible()
        expect(egmof_cif_banner).to_have_attribute("data-recovery-category", "unknown")
        expect(self.page.locator("#egmof-cif-log-box")).to_contain_text("CIF builder queue rejected request")

    def test_paused_workflow_chain_classifies_from_subprocess_logs_only(self):
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.page.fill("#enc-batch", "64")
        self.page.fill("#enc-chunk", "500")
        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "error",
                    "error": "Subprocess exited with code 1",
                    "logs": [
                        "[10:00:01] Launching encoder subprocess...",
                        "[10:00:03] RuntimeError: CUDA out of memory. Tried to allocate 1.50 GiB.",
                    ],
                },
            )
        ]
        self.page.keyboard.press("Control+k")
        self.page.fill("#command-palette-input", "Encode -> Similarity Search")
        self.page.locator("#command-palette-list [role='option']", has_text="Encode -> Similarity Search").first.click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_hidden()

        chain_banner = self.page.locator("#workflow-chain-banner")
        expect(chain_banner).to_be_visible()
        expect(chain_banner).to_have_class("workflow-chain-banner is-paused")
        rem_btn = self.page.locator("#btn-chain-remediate")
        expect(rem_btn).to_be_visible()
        expect(rem_btn).to_have_text("Apply Safe Hardware Settings")
        expect(rem_btn).to_have_attribute("data-recovery-category", "memory_oom")

    def test_clean_smiles_recovery_updates_applied_note_and_focuses_retry(self):
        # 1. Inline panel recovery banner flow
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O\nBadMol,NOT_A_SMILES")
        self.job_responses["encode-1"] = [
            (
                200,
                {
                    "job_id": "encode-1",
                    "status": "error",
                    "error": "Invalid SMILES detected in batch",
                    "logs": ["SMILES parse failure"],
                },
            )
        ]
        self.page.click("#btn-run-encode")

        banner = self.page.locator("#encode-recovery-banner")
        expect(banner).to_be_visible()
        expect(banner).to_have_attribute("data-recovery-category", "invalid_smiles")
        banner.locator('[data-recovery-action="clean_smiles"]').click()

        confirm_btn = self.page.locator("#clean-preview-confirm")
        expect(confirm_btn).to_be_visible()
        confirm_btn.click()

        expect(banner).to_have_class("job-recovery-banner is-applied")
        expect(banner.locator(".job-recovery-applied-note")).to_be_visible()
        expect(banner.locator(".job-recovery-applied-note")).to_contain_text("Cleaned invalid SMILES")
        expect(banner.locator('[data-recovery-action="retry_job"]')).to_be_focused()

        # 2. Workflow chain remediation flow focuses #btn-retry-chain
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O\nBadMol,NOT_A_SMILES")
        self.job_responses["encode-2"] = [
            (
                200,
                {
                    "job_id": "encode-2",
                    "status": "error",
                    "error": "Subprocess exited with code 1",
                    "logs": ["[10:01:00] ValueError: Invalid SMILES: NOT_A_SMILES"],
                },
            )
        ]
        self.page.keyboard.press("Control+k")
        self.page.fill("#command-palette-input", "Encode -> Similarity Search")
        self.page.locator("#command-palette-list [role='option']", has_text="Encode -> Similarity Search").first.click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_hidden()

        rem_btn = self.page.locator("#btn-chain-remediate")
        expect(rem_btn).to_be_visible()
        expect(rem_btn).to_have_attribute("data-recovery-action", "clean_smiles")
        rem_btn.click()

        expect(confirm_btn).to_be_visible()
        confirm_btn.click()

        expect(banner).to_have_class("job-recovery-banner is-applied")
        expect(self.page.locator("#btn-retry-chain")).to_be_focused()

    def test_open_logs_selects_failed_job_in_history_or_focuses_inline_log_box(self):
        # 1. Submit-time failure (no job_id) focuses the inline panel log box without leaving the panel
        self.submit_errors["/api/search"] = (500, {"detail": "Backend search worker unreachable"})
        self.page.click("#tab-btn-search")
        self.page.click("#search-mode-new")
        self.page.fill("#search-query-smiles", "CC(=O)Oc1ccccc1C(=O)O")
        self.page.click("#btn-run-search")

        search_banner = self.page.locator("#search-recovery-banner")
        expect(search_banner).to_be_visible()
        search_banner.locator('[data-recovery-action="open_logs"]').click()
        expect(self.page.locator("#panel-search")).to_have_class("tab-panel active")
        expect(self.page.locator("#search-log-box")).to_be_focused()

        # 2. Failed job with job_id opens History and selects, highlights, and expands the failed job
        self.submit_errors.pop("/api/search", None)
        self.history_records = [
            {
                "job_id": "encode-other",
                "kind": "encode",
                "status": "done",
                "finished_text": "2026-12-19 09:50",
                "duration_sec": 2.1,
                "summary": {"valid": "4/4"},
                "params": {},
                "outputs": [],
                "has_logs": True,
            },
            {
                "job_id": "encode-1",
                "kind": "encode",
                "status": "error",
                "finished_text": "2026-12-19 10:00",
                "duration_sec": 3.4,
                "summary": {},
                "params": {},
                "outputs": [],
                "error": "Unexpected worker crash",
                "has_logs": True,
            },
        ]
        self.history_logs["encode-1"] = ["[10:00:01] Starting encode", "[10:00:04] Crash trace line"]
        self.page.click("#tab-btn-encode")
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.job_responses["encode-1"] = [
            (200, {"job_id": "encode-1", "status": "error", "error": "Unexpected worker crash", "logs": ["Crash trace line"]})
        ]
        self.page.click("#btn-run-encode")

        enc_banner = self.page.locator("#encode-recovery-banner")
        expect(enc_banner).to_be_visible()
        enc_banner.locator('[data-recovery-action="open_logs"]').click()

        expect(self.page.locator("#panel-history")).to_have_class("tab-panel active")
        target_item = self.page.locator('.history-item[data-id="encode-1"]')
        expect(target_item).to_be_visible()
        expect(target_item).to_have_class("history-item is-highlighted")
        expect(target_item).to_have_attribute("aria-current", "true")
        expect(target_item.locator("details.history-details")).to_have_attribute("open", "")
        expect(target_item.locator('[data-logs-panel="encode-1"]')).to_be_visible()
        expect(target_item.locator(".history-log-pre")).to_contain_text("Crash trace line")
        self.page.screenshot(path="/tmp/history-highlighted-job.png", full_page=False)

    def test_reload_with_delayed_system_and_model_deletion_syncs_next_step_bars(self):
        # 1. Produce Search, Cluster, and EGMOF results so they persist to snapshots
        self.page.click("#tab-btn-search")
        self.page.click("#search-mode-new")
        self.page.fill("#search-query-smiles", "CC(=O)Oc1ccccc1C(=O)O")
        self.job_responses["search-1"] = [
            (
                200,
                {
                    "job_id": "search-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "library": "demo_lib",
                        "library_size": 16,
                        "query_label": "Aspirin",
                        "query_is_new": True,
                        "query_svg": "<svg></svg>",
                        "returned": 2,
                        "top_score": 0.98,
                        "hits": [
                            {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "score": 0.98},
                            {"index": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "score": 0.72},
                        ],
                    },
                },
            )
        ]
        self.page.click("#btn-run-search")
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator("#btn-search-to-predict")).to_have_attribute("data-recommended-next-step", "true")

        self.page.click("#tab-btn-cluster")
        self.job_responses["cluster-1"] = [
            (
                200,
                {
                    "job_id": "cluster-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "library": "demo_lib",
                        "library_size": 16,
                        "n_molecules": 16,
                        "silhouette": 0.45,
                        "pick_spread": {"min_distance": 0.25},
                        "n_picked": 2,
                        "picked": [
                            {"rank": 1, "index": 0, "cluster": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                            {"rank": 2, "index": 1, "cluster": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
                        ],
                        "clusters": [
                            {"id": 0, "size": 8, "share": 0.5, "mean_similarity": 0.85, "representative": {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}},
                            {"id": 1, "size": 8, "share": 0.5, "mean_similarity": 0.81, "representative": {"index": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}},
                        ],
                        "pca": {"points": [], "explained_ratio": [0.5, 0.5]},
                    },
                },
            )
        ]
        self.page.click("#btn-run-cluster")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#btn-cluster-to-predict")).to_have_attribute("data-recommended-next-step", "true")

        self.page.click("#tab-btn-egmof")
        self.job_responses["egmof_generate-1"] = [
            (
                200,
                {
                    "job_id": "egmof_generate-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "mofs": [
                            {"index": 0, "filename": "pcu+N1+E1", "topology": "pcu", "node": "N1", "edge": "E1", "wmse": 0.1, "pred_value": 25.0}
                        ],
                        "total_gen_sec": 0.5,
                        "passed": 1,
                        "total": 1,
                    },
                },
            )
        ]
        self.page.click("#btn-run-egmof-gen")
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()

        self.egmof_extract_response = {
            "mofs": [{"index": 0, "filename": "pcu+N1+E1", "topology": "pcu", "node": "N1", "edge": "E1", "wmse": 0.1, "pred_value": 25.0}],
            "summary": {"total_mofs": 1, "unique_linkers": 2, "known_linkers": 1, "novel_linkers": 1, "zao_eligible_count": 1},
            "linkers": [
                {
                    "index": 0,
                    "linker_id": "E1",
                    "is_novel": False,
                    "cn": 2,
                    "caps_applied": "H",
                    "capped_smiles": "c1ccccc1",
                    "mof_count": 1,
                    "source_mofs": [{"filename": "pcu+N1+E1", "wmse": 0.1, "pred_value": 25.0}],
                    "inspection": {"eligible": True, "mw": 78.11},
                },
                {
                    "index": 1,
                    "linker_id": "E2",
                    "is_novel": True,
                    "cn": 2,
                    "caps_applied": "H",
                    "capped_smiles": "[Fe]",
                    "mof_count": 1,
                    "source_mofs": [{"filename": "pcu+N1+E1", "wmse": 0.1, "pred_value": 25.0}],
                    "inspection": {"eligible": False, "reason": "metal"},
                },
            ],
        }
        self.page.click("#btn-extract-linkers")
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        expect(self.page.locator("#btn-send-zao-encode-predict")).to_have_attribute("data-recommended-next-step", "true")

        # 2. Reload on EGMOF with /api/system held so snapshot hydrates before models arrive
        self.hold_system_requests = True
        self.page.reload()
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()
        # Before /api/system resolves, fallback action (Encode) is promoted without blocking hydration
        expect(self.page.locator("#btn-send-zao-encode")).to_have_attribute("data-recommended-next-step", "true")
        self.assertGreaterEqual(len(self.held_system_routes), 1)

        # Hydrate Search and Cluster tabs while /api/system is still pending
        self.page.click("#tab-btn-search")
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator("#btn-search-to-scaffold")).to_have_attribute("data-recommended-next-step", "true")

        self.page.click("#tab-btn-cluster")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#btn-cluster-to-scaffold")).to_have_attribute("data-recommended-next-step", "true")

        # 3. Release /api/system with saved models -> all three panels immediately switch to Predict recommendations
        self._release_held_system_requests()
        expect(self.page.locator("#btn-cluster-to-predict")).to_have_attribute("data-recommended-next-step", "true")
        self.page.locator("#cluster-bridge-bar").scroll_into_view_if_needed()
        self.page.screenshot(path="/tmp/next-step-model-sync.png", full_page=False)

        self.page.click("#tab-btn-search")
        expect(self.page.locator("#btn-search-to-predict")).to_have_attribute("data-recommended-next-step", "true")

        self.page.click("#tab-btn-egmof")
        expect(self.page.locator("#btn-send-zao-encode-predict")).to_have_attribute("data-recommended-next-step", "true")

        # 4. Simulate deleting the last saved model and refreshing system -> panels revert to fallbacks immediately
        self.saved_models = []
        self.page.click("#tab-btn-train")
        self.page.click("#btn-refresh-models")
        self.page.click("#tab-btn-egmof")
        expect(self.page.locator("#btn-send-zao-encode")).to_have_attribute("data-recommended-next-step", "true")
        self.page.click("#tab-btn-search")
        expect(self.page.locator("#btn-search-to-scaffold")).to_have_attribute("data-recommended-next-step", "true")
        self.page.click("#tab-btn-cluster")
        expect(self.page.locator("#btn-cluster-to-scaffold")).to_have_attribute("data-recommended-next-step", "true")

    def test_scaffold_collapsed_train_and_egmof_selection_align_with_recipe_readiness(self):
        # 1. Scaffold with collapsed train partition (single class in train) -> holdout recipe is aria-disabled
        self.page.click("#tab-btn-scaffold")
        self.page.fill("#scaffold-smiles-input", "M1,c1ccccc1\nM2,c1ccncc1\nM3,CCO\nM4,CCC")
        self.scaffold_response = {
            "total_molecules": 4,
            "unique_scaffolds": 2,
            "target_col": "active",
            "has_targets": True,
            "target_profile": {"inferred_task": "classification", "classes": ["0", "1"]},
            "split_stats": [
                {"split": "train", "total_count": 2, "labeled_count": 2, "present_class_count": 1, "class_collapse": True, "missing_classes": ["1"]},
                {"split": "test", "total_count": 2, "labeled_count": 2, "present_class_count": 1, "class_collapse": True, "missing_classes": ["0"]},
            ],
            "rows": [
                {"index": 0, "name": "M1", "smiles": "c1ccccc1", "scaffold": "c1ccccc1", "split": "train", "target": "0"},
                {"index": 1, "name": "M2", "smiles": "c1ccncc1", "scaffold": "c1ccccc1", "split": "train", "target": "0"},
                {"index": 2, "name": "M3", "smiles": "CCO", "scaffold": "none", "split": "test", "target": "1"},
                {"index": 3, "name": "M4", "smiles": "CCC", "scaffold": "none", "split": "test", "target": "1"},
            ],
        }
        self.page.click("#btn-run-scaffold")
        expect(self.page.locator("#scaffold-results")).to_be_visible()

        holdout_btn = self.page.locator("#btn-scaffold-train-holdout")
        train_btn = self.page.locator("#btn-scaffold-to-train")
        expect(holdout_btn).to_have_attribute("aria-disabled", "true")
        self.assertIsNone(holdout_btn.get_attribute("data-recommended-next-step"))
        expect(holdout_btn).not_to_have_class("btn btn-primary btn-sm is-recommended-next-step")
        expect(train_btn).to_have_attribute("data-recommended-next-step", "true")
        self.page.locator("#scaffold-bridge-bar").scroll_into_view_if_needed()
        self.page.screenshot(path="/tmp/next-step-scaffold-fallback.png", full_page=False)

        # Unchecking all Scaffold rows disables btn-scaffold-to-train and hides the next-step recommendation
        self.page.click("#btn-scaffold-clear")
        expect(train_btn).to_have_attribute("aria-disabled", "true")
        expect(self.page.locator("#scaffold-next-step-hint")).to_be_hidden()
        self.assertEqual(self.page.locator("#scaffold-bridge-bar .is-recommended-next-step").count(), 0)
        self.assertEqual(self.page.locator("#scaffold-bridge-bar .btn-primary").count(), 0)

        # 2. EGMOF clearing selection disables recipe button and hides next-step bar
        self.page.click("#tab-btn-egmof")
        self.job_responses["egmof_generate-1"] = [
            (
                200,
                {
                    "job_id": "egmof_generate-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "mofs": [{"index": 0, "filename": "pcu+N1+E1", "topology": "pcu", "node": "N1", "edge": "E1", "wmse": 0.1, "pred_value": 25.0}],
                        "total_gen_sec": 0.5,
                        "passed": 1,
                        "total": 1,
                    },
                },
            )
        ]
        self.page.click("#btn-run-egmof-gen")
        expect(self.page.locator("#egmof-mof-results")).to_be_visible()
        self.egmof_extract_response = {
            "mofs": [{"index": 0, "filename": "pcu+N1+E1", "topology": "pcu", "node": "N1", "edge": "E1", "wmse": 0.1, "pred_value": 25.0}],
            "summary": {"total_mofs": 1, "unique_linkers": 1, "known_linkers": 1, "novel_linkers": 0},
            "linkers": [
                {
                    "index": 0,
                    "linker_id": "E1",
                    "is_novel": False,
                    "cn": 2,
                    "caps_applied": "H",
                    "capped_smiles": "c1ccccc1",
                    "mof_count": 1,
                    "source_mofs": [{"filename": "pcu+N1+E1", "wmse": 0.1, "pred_value": 25.0}],
                    "inspection": {"eligible": True, "mw": 78.11},
                }
            ],
        }
        self.page.click("#btn-extract-linkers")
        expect(self.page.locator("#egmof-linker-results")).to_be_visible()

        egmof_recipe_btn = self.page.locator("#btn-send-zao-encode-predict")
        expect(egmof_recipe_btn).to_have_attribute("data-recommended-next-step", "true")
        self.assertIsNone(egmof_recipe_btn.get_attribute("aria-disabled"))

        self.page.click("#btn-egmof-linker-clear")
        expect(egmof_recipe_btn).to_have_attribute("aria-disabled", "true")
        expect(self.page.locator("#egmof-next-step-hint")).to_be_hidden()
        self.assertEqual(self.page.locator("#egmof-linker-bridge-bar .is-recommended-next-step").count(), 0)
        self.assertEqual(self.page.locator("#egmof-linker-bridge-bar .btn-primary").count(), 0)

    def test_predict_filter_selection_active_chain_and_cluster_source_reactivity(self):
        # 1. Predict with 10 rows promotes btn-pred-to-cluster
        self.page.click("#tab-btn-train")
        rows = [
            {"index": i, "name": f"Mol_{i + 1}", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "prediction": round(-0.5 - i * 0.2, 2)}
            for i in range(10)
        ]
        self.page.fill("#pred-smiles-input", "\n".join(f"Mol_{i + 1},CC(=O)Oc1ccccc1C(=O)O" for i in range(10)))
        self.job_responses["predict-1"] = [
            (
                200,
                {
                    "job_id": "predict-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "model_name": "esol_model",
                        "count": 10,
                        "output_csv_name": "pred_10.csv",
                        "rows": rows,
                    },
                },
            )
        ]
        self.page.click("#btn-run-predict")
        expect(self.page.locator("#pred-results")).to_be_visible()

        cluster_btn = self.page.locator("#btn-pred-to-cluster")
        encode_btn = self.page.locator("#btn-pred-to-encode")
        expect(cluster_btn).to_have_attribute("data-recommended-next-step", "true")
        self.assertIsNone(cluster_btn.get_attribute("aria-disabled"))

        # Filter down to Top 5 (< 8 visible selected rows) -> demotes btn-pred-to-cluster to btn-pred-to-encode
        self.page.fill("#pred-filter-top-n", "5")
        expect(encode_btn).to_have_attribute("data-recommended-next-step", "true")
        self.assertIsNone(cluster_btn.get_attribute("data-recommended-next-step"))
        self.page.locator("#pred-bridge-bar").scroll_into_view_if_needed()
        self.page.screenshot(path="/tmp/next-step-predict-reactive.png", full_page=False)

        # Clear selection -> btn-pred-to-cluster gets aria-disabled="true" + hint, next-step bar hides
        self.page.click("#btn-pred-clear")
        expect(cluster_btn).to_have_attribute("aria-disabled", "true")
        expect(cluster_btn).to_have_attribute("aria-describedby", "predict-encode-cluster-hint")
        expect(self.page.locator("#predict-next-step-hint")).to_be_hidden()
        self.assertEqual(self.page.locator("#pred-bridge-bar .is-recommended-next-step").count(), 0)
        self.assertEqual(self.page.locator("#pred-bridge-bar .btn-primary").count(), 0)

        # Restore all 10 rows and start a paused chain -> active chain blocks recipe and demotes btn-pred-to-cluster
        self.page.fill("#pred-filter-top-n", "")
        self.page.click("#btn-pred-select-all")
        expect(cluster_btn).to_have_attribute("data-recommended-next-step", "true")

        self.page.click("#tab-btn-encode")
        self.page.fill("#encode-smiles-input", "Aspirin,CC(=O)Oc1ccccc1C(=O)O")
        self.job_responses["encode-1"] = [
            (200, {"job_id": "encode-1", "status": "error", "error": "CUDA out of memory", "logs": ["OOM"]})
        ]
        self.page.keyboard.press("Control+k")
        self.page.fill("#command-palette-input", "Encode -> Similarity Search")
        self.page.locator("#command-palette-list [role='option']", has_text="Encode -> Similarity Search").first.click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_hidden()
        expect(self.page.locator("#workflow-chain-banner")).to_have_class("workflow-chain-banner is-paused")

        self.page.click("#tab-btn-train")
        expect(cluster_btn).to_have_attribute("aria-disabled", "true")
        expect(encode_btn).to_have_attribute("data-recommended-next-step", "true")
        self.assertIsNone(cluster_btn.get_attribute("data-recommended-next-step"))

        # Dismissing chain restores recipe readiness and re-promotes btn-pred-to-cluster
        self.page.click("#btn-dismiss-chain")
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        self.assertIsNone(cluster_btn.get_attribute("aria-disabled"))
        expect(cluster_btn).to_have_attribute("data-recommended-next-step", "true")

        # 2. Cluster selection & source-mode switch reactivity
        self.page.click("#tab-btn-cluster")
        self.job_responses["cluster-1"] = [
            (
                200,
                {
                    "job_id": "cluster-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "library": "demo_lib",
                        "library_size": 16,
                        "n_molecules": 16,
                        "silhouette": 0.45,
                        "pick_spread": {"min_distance": 0.25},
                        "n_picked": 2,
                        "picked": [
                            {"rank": 1, "index": 0, "cluster": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                            {"rank": 2, "index": 1, "cluster": 1, "name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
                        ],
                        "clusters": [
                            {"id": 0, "size": 8, "share": 0.5, "mean_similarity": 0.85, "representative": {"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}},
                        ],
                        "pca": {"points": [], "explained_ratio": [0.5, 0.5]},
                    },
                },
            )
        ]
        self.page.click("#btn-run-cluster")
        expect(self.page.locator("#cluster-results")).to_be_visible()
        expect(self.page.locator("#btn-cluster-to-predict")).to_have_attribute("data-recommended-next-step", "true")

        # Clear picked selection -> next-step hides; switch to reps (still selected) -> next-step returns!
        self.page.click("#btn-cluster-clear")
        expect(self.page.locator("#cluster-next-step-hint")).to_be_hidden()
        self.assertEqual(self.page.locator("#cluster-bridge-bar .is-recommended-next-step").count(), 0)

        self.page.click("#cluster-bridge-src-reps")
        expect(self.page.locator("#cluster-next-step-hint")).to_be_visible()
        expect(self.page.locator("#btn-cluster-to-predict")).to_have_attribute("data-recommended-next-step", "true")

        # 3. Search selection reactivity
        self.page.click("#tab-btn-search")
        self.page.click("#search-mode-new")
        self.page.fill("#search-query-smiles", "CC(=O)Oc1ccccc1C(=O)O")
        self.job_responses["search-1"] = [
            (
                200,
                {
                    "job_id": "search-1",
                    "status": "done",
                    "logs": ["Done"],
                    "result": {
                        "library": "demo_lib",
                        "library_size": 16,
                        "query_label": "Aspirin",
                        "query_is_new": True,
                        "query_svg": "<svg></svg>",
                        "returned": 1,
                        "top_score": 0.98,
                        "hits": [{"index": 0, "name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "score": 0.98}],
                    },
                },
            )
        ]
        self.page.click("#btn-run-search")
        expect(self.page.locator("#search-results")).to_be_visible()
        expect(self.page.locator("#btn-search-to-predict")).to_have_attribute("data-recommended-next-step", "true")

        self.page.click("#btn-search-clear")
        expect(self.page.locator("#search-next-step-hint")).to_be_hidden()
        self.assertEqual(self.page.locator("#search-bridge-bar .is-recommended-next-step").count(), 0)

        self.page.click("#btn-search-select-all")
        expect(self.page.locator("#search-next-step-hint")).to_be_visible()
        expect(self.page.locator("#btn-search-to-predict")).to_have_attribute("data-recommended-next-step", "true")


if __name__ == "__main__":
    unittest.main()
