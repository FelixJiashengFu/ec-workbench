"""Unit and Playwright browser tests for unified polling progress UI and error states."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from tests.test_job_cancellation import HAS_FASTAPI, _import_server_with_stubs

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
WSL_WORKER_PY = ROOT / "app" / "wsl_worker.py"


class StaticPollingAndErrorWiringTests(unittest.TestCase):
    """Dependency-free static checks for EG-MOF progress UI, error states, and history busy states."""

    @classmethod
    def setUpClass(cls):
        cls.html = INDEX_HTML.read_text(encoding="utf-8")
        cls.js = APP_JS.read_text(encoding="utf-8")
        cls.wsl_worker = WSL_WORKER_PY.read_text(encoding="utf-8")

    def test_egmof_progress_markup_present(self):
        for prefix in ("egmof-gen", "egmof-cif"):
            self.assertIn(f'id="{prefix}-progress-meta" class="job-progress-wrap hidden"', self.html)
            self.assertIn(f'id="{prefix}-progress-bar" class="job-progress-fill"', self.html)
            self.assertIn(f'id="{prefix}-progress-text" class="job-progress-caption"', self.html)

    def test_egmof_poll_bindings_pass_progress_elements(self):
        for fn_name, prefix in (("attachEgmofGenJob", "egmof-gen"), ("attachEgmofCifJob", "egmof-cif")):
            m = re.search(rf"function {fn_name}\(.*?\n  \}}", self.js, flags=re.S)
            self.assertIsNotNone(m, f"{fn_name} not found")
            body = m.group(0)
            self.assertIn(f'progressMetaEl: $("{prefix}-progress-meta")', body)
            self.assertIn(f'progressBarEl: $("{prefix}-progress-bar")', body)
            self.assertIn(f'progressTextEl: $("{prefix}-progress-text")', body)

    def test_poll_job_terminal_error_sets_badge_and_caption(self):
        m = re.search(r"function pollJob\(.*?\n  \}", self.js, flags=re.S)
        self.assertIsNotNone(m)
        body = m.group(0)
        self.assertIn('applyJobBadge(opts.badgeEl, "error", 0, opts)', body)
        self.assertIn('t("common.poll_lost")', body)
        self.assertIn('t("common.poll_failed"', body)

    def test_wsl_worker_emits_structured_progress_markers(self):
        self.assertIn('PROGRESS_PREFIX = "@@ZAO_PROGRESS "', self.wsl_worker)
        self.assertIn("def emit_progress(", self.wsl_worker)
        for phase in ('"loading_model"', '"encoding"', '"preparing"', '"fitting"', '"evaluating"', '"predicting"', '"saving"', '"done"'):
            self.assertIn(phase, self.wsl_worker)

    def test_history_loading_and_replay_pending_wiring(self):
        self.assertIn('id="history-loading"', self.html)
        self.assertIn("function setHistoryLoading(", self.js)
        self.assertIn("replayHistoryRecord(rec, { autoRun: false })", self.js)
        self.assertIn("replayHistoryRecord(rec, { autoRun: true })", self.js)
        self.assertRegex(self.js, r'runPendingAction\(\s*b,\s*\(\)\s*=>\s*replayHistoryRecord\(rec,\s*\{\s*autoRun:\s*false\s*\}\)')
        self.assertRegex(self.js, r'runPendingAction\(\s*b,\s*\(\)\s*=>\s*replayHistoryRecord\(rec,\s*\{\s*autoRun:\s*true\s*\}\)')


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class BackendProgressParsingTests(unittest.TestCase):
    """Tests for WSL2 structured progress parsing and CIF per-MOF progress updates."""

    @classmethod
    def setUpClass(cls):
        cls.server, cls._saved_stubs = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        if "app.server" in sys.modules and cls._saved_stubs:
            sys.modules.pop("app.server", None)
        for name in cls._saved_stubs:
            sys.modules.pop(name, None)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_outputs = self.server.OUTPUTS_DIR
        self.server.OUTPUTS_DIR = Path(self.tmp.name)

    def tearDown(self):
        self.server.OUTPUTS_DIR = self.orig_outputs
        self.tmp.cleanup()

    def test_incremental_wsl_log_keeps_incomplete_lines_for_the_next_poll(self):
        path = Path(self.tmp.name) / "progress.log"
        marker = '@@ZAO_PROGRESS {"phase":"encoding","current":2,"total":3}'
        tail = "正在保存".encode("utf-8")
        with mock.patch.object(self.server, "_process_wsl_log_lines") as consume:
            offset = self.server._read_wsl_progress_log("job", path, 0)
            path.write_bytes(b"start\r\n" + marker[:12].encode())
            offset = self.server._read_wsl_progress_log("job", path, offset)
            with path.open("ab") as stream:
                stream.write(marker[12:].encode() + b"\n" + tail[:2])
            offset = self.server._read_wsl_progress_log("job", path, offset)
            with path.open("ab") as stream:
                stream.write(tail[2:])
            offset = self.server._read_wsl_progress_log("job", path, offset, final=True)
            self.assertEqual(offset, path.stat().st_size)
            self.assertEqual(consume.call_args_list, [
                mock.call("job", ["start"]), mock.call("job", [marker]), mock.call("job", ["正在保存"]),
            ])

    def test_process_wsl_log_lines_updates_progress_and_falls_back_on_malformed_lines(self):
        srv = self.server
        job_id, _ev, _ticket = srv._register_cancellable_job("encode", label="WSL test", engine="wsl2", queue=False)
        srv._set_job_running(job_id)

        srv._process_wsl_log_lines(
            job_id,
            [
                "[12:00:01] WSL2 encode started",
                '@@ZAO_PROGRESS {"phase": "loading_model", "current": 0, "total": 20, "percent": 5.0}',
                '@@ZAO_PROGRESS {"phase": "encoding", "current": 10, "total": 20}',
                "@@ZAO_PROGRESS {not-valid-json",
                '@@ZAO_PROGRESS {"phase": ""}',
                "[12:00:05] Batch 1 done",
            ],
        )

        snap = srv.get_job(job_id)
        self.assertEqual(
            snap["progress"],
            {"phase": "encoding", "current": 10, "total": 20, "percent": 50.0},
        )
        # Valid progress markers are not leaked into plain logs; malformed lines fall back safely.
        self.assertIn("[12:00:01] WSL2 encode started", snap["logs"])
        self.assertIn("@@ZAO_PROGRESS {not-valid-json", snap["logs"])
        self.assertIn('@@ZAO_PROGRESS {"phase": ""}', snap["logs"])
        self.assertIn("[12:00:05] Batch 1 done", snap["logs"])
        self.assertFalse(any('"phase": "encoding"' in line for line in snap["logs"]))

    def test_egmof_build_cif_advances_progress_on_ok_and_fail_lines(self):
        srv = self.server
        observed_progress: list[dict] = []
        orig_set_progress = srv._set_job_progress

        def spy_set_progress(job_id, phase, current=0, total=0, percent=None):
            orig_set_progress(job_id, phase, current, total, percent)
            job = srv.get_job(job_id)
            if job.get("progress"):
                observed_progress.append(dict(job["progress"]))

        def fake_cif_build(py_bin, repo_dir, mof_names, zip_path, *, opt_engine="mmff", log_cb=None, timeout_sec=1800, cancel_event=None):
            assert log_cb is not None
            log_cb("Starting PORMAKE assembly...")
            log_cb("[OK] pcu+N1+E1 -> 001_pcu.cif")
            log_cb("[FAIL] pcu+N2+E2 -> bad geometry")
            log_cb("  [OK] pcu+N3+E3 -> 003_pcu.cif")
            zip_path.write_bytes(b"PK")
            return {
                "ok": True,
                "requested_count": len(mof_names),
                "success_count": 2,
                "zip_filename": zip_path.name,
                "results": [],
            }

        fake_env = {
            "cif_builder_ready": True,
            "egmof_python_bin": "python",
            "egmof_repo_dir": self.tmp.name,
        }
        with (
            mock.patch.object(srv, "get_egmof_environment", return_value=fake_env),
            mock.patch.object(srv, "run_isolated_cif_build", side_effect=fake_cif_build),
            mock.patch.object(srv, "_set_job_progress", side_effect=spy_set_progress),
            mock.patch.object(srv, "record_history", return_value=None),
        ):
            req = srv.EgmofBuildCifRequest(
                mof_names=["pcu+N1+E1", "pcu+N2+E2", "pcu+N3+E3"],
                opt_engine="mmff",
            )
            job_id = srv.egmof_build_cif(req)["job_id"]
            deadline = time.monotonic() + 5.0
            while srv.get_job(job_id)["status"] != "done" and time.monotonic() < deadline:
                time.sleep(0.02)

            final = srv.get_job(job_id)
            self.assertEqual(final["status"], "done")
            building_steps = [
                (p["current"], p["total"])
                for p in observed_progress
                if p["phase"] == "building_cif"
            ]
            self.assertEqual(building_steps, [(0, 3), (1, 3), (2, 3), (3, 3)])
            self.assertEqual(observed_progress[-1]["phase"], "done")
            self.assertEqual(observed_progress[-1]["percent"], 100.0)


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class PollingAndErrorBrowserTests(unittest.TestCase):
    """Browser interaction tests for EG-MOF progress bars, polling/POST errors, and history states."""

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
        self.page.set_default_timeout(5000)
        self.errors: list[str] = []
        self.job_responses: dict[str, list[tuple[int, dict]]] = {}
        self.post_overrides: dict[str, tuple[int, dict]] = {}
        self.queue = {"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}
        self.records: list[dict] = []
        self.hold_history = False
        self.held_history_routes: list = []
        self.history_error_status: tuple[int, dict] | None = None
        self.hold_models = False
        self.held_models_routes: list = []
        self.models_error_status: tuple[int, dict] | None = None
        self.outputs_files: list[dict] = []
        self.hold_outputs = False
        self.held_outputs_routes: list = []
        self.outputs_error_status: tuple[int, dict] | None = None
        self.outputs_requested_offsets: list[int] = []
        self.hold_libraries = False
        self.held_libraries_routes: list = []
        self.hold_replay_csv = False
        self.held_replay_route = None
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path == "/api/system":
            return route.fulfill(json={"workbench_version": "0.6.0", "windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/presets":
            return route.fulfill(json={"train_demo_esol": [{"name": "A", "smiles": "CCO", "logS": -0.5}, {"name": "B", "smiles": "c1ccccc1", "logS": -2.1}]})
        if path == "/api/egmof/status":
            return route.fulfill(json={
                "binary_found": True,
                "models_ready": True,
                "cif_builder_ready": True,
                "egmof_bin": "/mock/egmof-rs",
                "egmof_models_dir": "/mock/models",
                "egmof_python_bin": "/mock/python",
                "egmof_repo_dir": "/mock/egmof",
            })
        if path == "/api/queue":
            return route.fulfill(json=self.queue)
        if path == "/api/history":
            if self.history_error_status is not None:
                status, err_body = self.history_error_status
                if self.hold_history:
                    self.held_history_routes.append((route, (status, err_body)))
                    return
                return route.fulfill(status=status, json=err_body)
            payload = {
                "stats": {
                    "total": len(self.records),
                    "by_status": {"done": len(self.records)},
                    "by_kind": {"encode": len(self.records)} if self.records else {},
                    "total_runtime_sec": 12.0,
                },
                "records": self.records,
            }
            if self.hold_history:
                self.held_history_routes.append((route, payload))
                return
            return route.fulfill(json=payload)
        if path == "/api/download/outputs/replay.csv":
            csv_body = "name,smiles\nMol1,CCO\n"
            if self.hold_replay_csv:
                self.held_replay_route = (route, csv_body)
                return
            return route.fulfill(body=csv_body, content_type="text/csv")
        if path in self.post_overrides and route.request.method == "POST":
            status, body = self.post_overrides[path]
            return route.fulfill(status=status, json=body)
        if path.startswith("/api/jobs/"):
            job_id = path.removeprefix("/api/jobs/")
            queue = self.job_responses.get(job_id)
            if queue:
                status, body = queue.pop(0) if len(queue) > 1 else queue[0]
                return route.fulfill(status=status, json=body)
            return route.fulfill(status=404, json={"detail": "Job not found"})
        if path == "/api/models":
            if self.models_error_status is not None:
                status, err_body = self.models_error_status
                if self.hold_models:
                    self.held_models_routes.append((route, (status, err_body)))
                    return
                return route.fulfill(status=status, json=err_body)
            payload = {"models": [{"name": "demo_model", "task_type": "regression", "engine": "windows", "metrics": {}, "filename": "demo_model.joblib"}], "orphaned_files": []}
            if self.hold_models:
                self.held_models_routes.append((route, (200, payload)))
                return
            return route.fulfill(json=payload)
        if path == "/api/outputs":
            qs = parse_qs(url.query)
            offset = int(qs.get("offset", ["0"])[0])
            limit = int(qs.get("limit", ["25"])[0])
            self.outputs_requested_offsets.append(offset)
            if self.outputs_error_status is not None:
                status, err_body = self.outputs_error_status
                if self.hold_outputs:
                    self.held_outputs_routes.append((route, (status, err_body)))
                    return
                return route.fulfill(status=status, json=err_body)
            page_files = self.outputs_files[offset : offset + limit]
            payload = {
                "files": page_files,
                "total": len(self.outputs_files),
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(page_files) < len(self.outputs_files),
            }
            if self.hold_outputs:
                self.held_outputs_routes.append((route, (200, payload)))
                return
            return route.fulfill(json=payload)
        if path == "/api/libraries":
            payload = {"libraries": []}
            if self.hold_libraries:
                self.held_libraries_routes.append((route, payload))
                return
            return route.fulfill(json=payload)
        return route.fulfill(status=404, json={"detail": f"Unhandled {path}"})

    def test_egmof_progress_bars_reconnect_and_terminal_404(self):
        self.page.click("#tab-btn-egmof")
        self.post_overrides["/api/egmof/generate"] = (200, {"job_id": "egmof-gen-1"})
        self.job_responses["egmof-gen-1"] = [
            (200, {
                "job_id": "egmof-gen-1",
                "kind": "egmof_generate",
                "status": "running",
                "progress": {"phase": "generating", "current": 42, "total": 64, "percent": 65.0},
                "logs": ["[14:22:08] Decoded batch 42/64"],
            }),
            (502, {"detail": "Temporary gateway error"}),
            (404, {"detail": "Job not found"}),
        ]

        self.page.click("#btn-run-egmof-gen")
        expect(self.page.locator("#egmof-gen-progress-meta")).to_be_visible()
        expect(self.page.locator("#egmof-gen-progress-text")).to_contain_text("65%")
        expect(self.page.locator("#egmof-gen-progress-text")).to_contain_text("42 / 64")
        expect(self.page.locator("#egmof-gen-status-badge")).to_have_text("Running")

        # Next poll hits 502 -> reconnect notice appears; subsequent poll hits 404 -> badge becomes Failed.
        expect(self.page.locator("#egmof-gen-status-badge")).to_have_text("Failed", timeout=6000)
        expect(self.page.locator("#egmof-gen-progress-text")).to_contain_text("Job status lost")
        expect(self.page.locator("#btn-cancel-egmof-gen")).to_be_hidden()

    def test_post_failure_replaces_pending_log_text_and_preflight_surfaces_error(self):
        # 1. Encode POST failure replaces submitting text.
        self.post_overrides["/api/encode"] = (500, {"detail": "GPU OOM during dispatch"})
        self.page.fill("#encode-smiles-input", "Ethanol,CCO")
        self.page.click("#btn-run-encode")
        expect(self.page.locator("#encode-status-badge")).to_have_text("Failed")
        expect(self.page.locator("#encode-log-box")).to_contain_text("Submission failed: GPU OOM during dispatch")

        # 2. Train preflight failure surfaces inline error bullet.
        self.post_overrides["/api/preflight"] = (503, {"detail": "Preflight worker unavailable"})
        self.page.click("#tab-btn-train")
        self.page.click("#btn-load-esol-demo")
        expect(self.page.locator("#train-rec-card")).to_be_visible()
        expect(self.page.locator("#train-rec-bullets")).to_contain_text("Preflight check failed: Preflight worker unavailable")

        # 3. Train POST failure replaces pending log text.
        self.post_overrides["/api/train"] = (400, {"detail": "Invalid CV fold count"})
        self.page.click("#btn-run-train")
        expect(self.page.locator("#train-status-badge")).to_have_text("Failed")
        expect(self.page.locator("#train-log-box")).to_contain_text("Submission failed: Invalid CV fold count")

    def test_history_loading_indicator_and_replay_pending_button(self):
        self.records = [
            {
                "job_id": "hist-1",
                "kind": "encode",
                "status": "done",
                "engine": "windows",
                "finished_text": "2026-12-11 11:00",
                "params": {"Molecules": 1},
                "outputs": [],
                "replay": {"source_csv": "replay.csv"},
            }
        ]
        self.page.click("#tab-btn-history")
        expect(self.page.locator("#history-list .history-item")).to_have_count(1)

        # Hold history fetch when changing status filter to verify loading indicator.
        self.hold_history = True
        self.page.select_option("#history-status", "done")
        expect(self.page.locator("#history-loading")).to_be_visible()
        expect(self.page.locator("#history-list")).to_have_attribute("aria-busy", "true")

        self.hold_history = False
        while self.held_history_routes:
            r, payload = self.held_history_routes.pop(0)
            r.fulfill(json=payload)
        expect(self.page.locator("#history-loading")).to_be_hidden()
        expect(self.page.locator("#history-list")).to_have_attribute("aria-busy", "false")

        # Expand history details and hold replay CSV fetch to verify [data-replay-load] enters busy state.
        self.page.click("#history-list .history-item summary")
        self.hold_replay_csv = True
        replay_btn = self.page.locator("#history-list [data-replay-load='hist-1']")
        expect(replay_btn).to_be_visible()
        replay_btn.click()
        expect(replay_btn).to_be_disabled()
        expect(replay_btn).to_contain_text("Loading")
        r, csv_body = self.held_replay_route
        r.fulfill(body=csv_body, content_type="text/csv")
        # After handoff completes, Encode tab becomes active with loaded SMILES.
        expect(self.page.locator("#panel-encode")).to_be_visible()
        expect(self.page.locator("#encode-smiles-input")).to_have_value("Mol1,CCO")

    def test_queue_running_log_error_is_surfaced_inline(self):
        self.queue = {
            "running": {
                "job_id": "running-err-1",
                "kind": "encode",
                "label": "Encode 5 molecules",
                "engine": "wsl2",
                "elapsed_sec": 3,
                "progress": {"phase": "encoding", "current": 2, "total": 5, "percent": 40.0},
            },
            "queued": [],
            "background": [],
            "total": 1,
            "active_total": 1,
        }
        self.job_responses["running-err-1"] = [(500, {"detail": "Log storage unreachable"})]
        self.page.click("#tab-btn-history")
        self.page.click("#btn-refresh-history")
        toggle_btn = self.page.locator("#btn-queue-toggle-log")
        expect(toggle_btn).to_be_visible()
        toggle_btn.click()
        expect(self.page.locator("#queue-running-log-box")).to_contain_text("Failed to load job log: Log storage unreachable")

    def test_system_models_and_outputs_loading_and_error_retry(self):
        self.outputs_files = [
            {"name": "report_01.csv", "size_kb": 12, "mtime": "2026-12-19 10:00"},
        ]
        self.hold_models = True
        self.hold_outputs = True
        self.models_error_status = (500, {"detail": "Model registry unavailable"})
        self.outputs_error_status = (503, {"detail": "Outputs index busy"})

        self.page.click("#tab-btn-system")
        expect(self.page.locator("#sys-models-loading")).to_be_visible()
        expect(self.page.locator("#sys-models-tbody")).to_have_attribute("aria-busy", "true")
        expect(self.page.locator("#sys-outputs-loading")).to_be_visible()
        expect(self.page.locator("#sys-outputs-tbody")).to_have_attribute("aria-busy", "true")

        # Release both with non-abort server errors.
        self.hold_models = False
        while self.held_models_routes:
            r, (status, body) = self.held_models_routes.pop(0)
            r.fulfill(status=status, json=body)
        self.hold_outputs = False
        while self.held_outputs_routes:
            r, (status, body) = self.held_outputs_routes.pop(0)
            r.fulfill(status=status, json=body)

        expect(self.page.locator("#sys-models-loading")).to_be_hidden()
        expect(self.page.locator("#sys-models-tbody")).to_have_attribute("aria-busy", "false")
        expect(self.page.locator("#sys-models-error")).to_be_visible()
        expect(self.page.locator("#sys-models-error")).to_contain_text("Model registry unavailable")

        expect(self.page.locator("#sys-outputs-loading")).to_be_hidden()
        expect(self.page.locator("#sys-outputs-tbody")).to_have_attribute("aria-busy", "false")
        expect(self.page.locator("#sys-outputs-error")).to_be_visible()
        expect(self.page.locator("#sys-outputs-error")).to_contain_text("Outputs index busy")

        # Recover both via their inline Retry buttons.
        self.models_error_status = None
        self.outputs_error_status = None
        self.page.click('#sys-models-error button[data-sys-retry="sys-models-error"]')
        expect(self.page.locator("#sys-models-error")).to_be_hidden()
        expect(self.page.locator("#sys-models-tbody")).to_contain_text("demo_model")

        self.page.click('#sys-outputs-error button[data-sys-retry="sys-outputs-error"]')
        expect(self.page.locator("#sys-outputs-error")).to_be_hidden()
        expect(self.page.locator("#sys-outputs-tbody")).to_contain_text("report_01.csv")

    def test_system_outputs_pagination_bounds_busy_guard_and_offset_rollback(self):
        self.outputs_files = [
            {"name": f"batch_{i:02d}.csv", "size_kb": 10 + i, "mtime": "2026-12-19 10:00"}
            for i in range(30)
        ]
        self.page.click("#tab-btn-system")
        expect(self.page.locator("#sys-outputs-tbody tr")).to_have_count(25)
        expect(self.page.locator("#sys-outputs-page-info")).to_have_text("Showing 1-25 of 30 files")
        expect(self.page.locator("#sys-outputs-prev")).to_be_disabled()
        expect(self.page.locator("#sys-outputs-next")).to_be_enabled()

        # Hold page 2 request and fail it: buttons must disable while pending, and offset must stay at 0 on error.
        self.hold_outputs = True
        self.outputs_error_status = (500, {"detail": "Disk timeout"})
        self.page.click("#sys-outputs-next")
        expect(self.page.locator("#sys-outputs-tbody")).to_have_attribute("aria-busy", "true")
        expect(self.page.locator("#sys-outputs-prev")).to_be_disabled()
        expect(self.page.locator("#sys-outputs-next")).to_be_disabled()

        self.hold_outputs = False
        while self.held_outputs_routes:
            r, (status, body) = self.held_outputs_routes.pop(0)
            r.fulfill(status=status, json=body)

        expect(self.page.locator("#sys-outputs-error")).to_be_visible()
        expect(self.page.locator("#sys-outputs-error")).to_contain_text("Disk timeout")
        expect(self.page.locator("#sys-outputs-tbody tr")).to_have_count(25)
        expect(self.page.locator("#sys-outputs-page-info")).to_have_text("Showing 1-25 of 30 files")
        expect(self.page.locator("#sys-outputs-prev")).to_be_disabled()
        expect(self.page.locator("#sys-outputs-next")).to_be_enabled()

        # Clicking Next again must still request offset 25 (not 50) and succeed.
        self.outputs_error_status = None
        self.outputs_requested_offsets.clear()
        self.page.click("#sys-outputs-next")
        expect(self.page.locator("#sys-outputs-error")).to_be_hidden()
        expect(self.page.locator("#sys-outputs-tbody tr")).to_have_count(5)
        expect(self.page.locator("#sys-outputs-page-info")).to_have_text("Showing 26-30 of 30 files")
        expect(self.page.locator("#sys-outputs-prev")).to_be_enabled()
        expect(self.page.locator("#sys-outputs-next")).to_be_disabled()
        self.assertEqual(self.outputs_requested_offsets, [25])

    def test_command_palette_cold_session_loading_error_and_mid_fetch_close(self):
        self.hold_libraries = True
        self.hold_history = True

        palette = self.page.locator("#command-palette")
        palette_input = self.page.locator("#command-palette-input")
        palette_list = self.page.locator("#command-palette-list")
        status = self.page.locator("#command-palette-status")
        empty = self.page.locator("#command-palette-empty")

        # Before opening, combobox is collapsed, listbox has a localized accessible name,
        # and empty-state element exposes polite live-region semantics.
        expect(palette_input).to_have_attribute("aria-expanded", "false")
        expect(palette_list).to_have_attribute("aria-label", "Command palette results")
        expect(empty).to_have_attribute("role", "status")
        expect(empty).to_have_attribute("aria-live", "polite")
        expect(empty).to_have_attribute("aria-atomic", "true")

        self.page.keyboard.press("Control+k")

        expect(palette).to_be_visible()
        expect(palette).to_have_attribute("aria-busy", "true")
        expect(palette_input).to_have_attribute("aria-expanded", "true")
        expect(status).to_be_visible()
        expect(status).to_contain_text("Loading libraries and recent runs")

        # Typing an unmatched query while cold-session assets are loading must collapse aria-expanded
        # and must not show or announce the false empty state.
        self.page.fill("#command-palette-input", "unmatched_cold_asset_query")
        expect(palette_input).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(palette_input.get_attribute("aria-activedescendant"))
        expect(empty).to_be_hidden()
        expect(status).to_be_visible()

        # Closing mid-fetch must clear busy state and collapse combobox safely without throwing when held fetches settle.
        self.page.keyboard.press("Escape")
        expect(palette).to_be_hidden()
        expect(palette).to_have_attribute("aria-busy", "false")
        expect(palette_input).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(palette_input.get_attribute("aria-activedescendant"))
        expect(status).to_be_hidden()
        expect(empty).to_be_hidden()

        self.hold_libraries = False
        while self.held_libraries_routes:
            r, payload = self.held_libraries_routes.pop(0)
            r.fulfill(json=payload)
        self.hold_history = False
        while self.held_history_routes:
            r, payload = self.held_history_routes.pop(0)
            r.fulfill(status=500, json={"detail": "Stale error"})

        # Now reopen with history failing (non-abort) and libraries already loaded -> error notice appears subtly.
        self.history_error_status = (500, {"detail": "History DB locked"})
        self.page.keyboard.press("Control+k")
        expect(palette).to_be_visible()
        expect(palette).to_have_attribute("aria-busy", "false")
        expect(palette_input).to_have_attribute("aria-expanded", "true")
        expect(status).to_be_visible()
        expect(status).to_contain_text("Failed to load recent runs: History DB locked")

        # Track text mutations on #command-palette-empty to confirm single announcement per empty transition.
        self.page.evaluate("""() => {
            const el = document.getElementById('command-palette-empty');
            window.__cmdEmptyMutations = 0;
            window.__cmdEmptyObserver = new MutationObserver(() => {
                window.__cmdEmptyMutations += 1;
            });
            window.__cmdEmptyObserver.observe(el, { childList: true, characterData: true, subtree: true });
        }""")

        self.page.fill("#command-palette-input", "unmatched_after_settled_query")
        expect(palette_input).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(palette_input.get_attribute("aria-activedescendant"))
        expect(status).to_be_visible()
        expect(empty).to_be_visible()
        expect(empty).to_have_text("No matching panels, actions, or assets")

        # Extra keystrokes while already in empty state must not re-announce.
        mutations_after_first = self.page.evaluate("() => window.__cmdEmptyMutations")
        self.assertGreaterEqual(mutations_after_first, 1)
        self.page.fill("#command-palette-input", "unmatched_after_settled_query_more")
        self.page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        mutations_after_second = self.page.evaluate("() => { window.__cmdEmptyObserver.disconnect(); return window.__cmdEmptyMutations; }")
        self.assertEqual(mutations_after_second, mutations_after_first)

        # Returning to a matching query expands combobox, restores active descendant, and hides empty banner.
        self.page.fill("#command-palette-input", "")
        expect(palette_input).to_have_attribute("aria-expanded", "true")
        self.assertTrue(bool(palette_input.get_attribute("aria-activedescendant")))
        expect(empty).to_be_hidden()

        # Closing resets aria-expanded, clears aria-activedescendant, and keeps empty hidden.
        self.page.keyboard.press("Escape")
        expect(palette).to_be_hidden()
        expect(palette_input).to_have_attribute("aria-expanded", "false")
        self.assertIsNone(palette_input.get_attribute("aria-activedescendant"))
        expect(empty).to_be_hidden()


if __name__ == "__main__":
    unittest.main()
