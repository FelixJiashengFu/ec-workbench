"""Regression tests for frontend AbortController runners and backend disconnect checks."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_server_caches import _import_server_with_stubs  # noqa: E402

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    sync_playwright = None

STATIC = ROOT / "app" / "static"


class _FakeDisconnectRequest:
    """Minimal Starlette-like Request whose ``is_disconnected`` flips on a threading.Event."""

    def __init__(self, disconnected: threading.Event | None = None) -> None:
        self._disconnected = disconnected or threading.Event()
        self.polls = 0

    async def is_disconnected(self) -> bool:
        self.polls += 1
        return self._disconnected.is_set()


class BackendDisconnectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls._saved_modules, cls._saved_server, cls._injected = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        if cls._injected:
            if cls._saved_server is None:
                sys.modules.pop("app.server", None)
            else:
                sys.modules["app.server"] = cls._saved_server
            for name, prev in cls._saved_modules.items():
                if prev is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _write_fake_index_library(out_dir: Path, stem: str, rows: list[tuple[str, str, int]], mtime: float) -> None:
        """Write a valid v1 .npy header + _index.csv without requiring numpy."""
        npy_path = out_dir / f"{stem}.npy"
        csv_path = out_dir / f"{stem}_index.csv"
        header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({len(rows)}, 4), }}"
        header += " " * (63 - len(header) % 64) + "\n"
        npy_path.write_bytes(
            b"\x93NUMPY\x01\x00"
            + len(header).to_bytes(2, "little")
            + header.encode("latin1")
            + b"\0" * (len(rows) * 16)
        )
        lines = ["index,name,smiles,ok"]
        for idx, (name, smi, ok) in enumerate(rows):
            lines.append(f"{idx},{name},{smi},{ok}")
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.utime(npy_path, (mtime, mtime))
        os.utime(csv_path, (mtime, mtime))

    def test_preflight_audit_stops_early_on_disconnect_and_cleans_watcher(self):
        srv = self.server
        disconnected = threading.Event()
        fake_req = _FakeDisconnectRequest(disconnected)
        inspected: list[str] = []

        def slow_inspect(smi: str):
            inspected.append(smi)
            if len(inspected) == 3:
                disconnected.set()
            time.sleep(0.015)
            return True, "ok", smi

        orig_audit = srv.audit_dataset

        def patched_audit(*args, **kwargs):
            kwargs["inspect_fn"] = slow_inspect
            kwargs["scaffold_fn"] = lambda parents, kind: (_ for _ in ()).throw(
                AssertionError("scaffolds must not run after disconnect")
            )
            return orig_audit(*args, **kwargs)

        async def _run():
            req = srv.PreflightRequest(smiles=[f"MOL_{i}" for i in range(60)])
            with mock.patch.object(srv, "audit_dataset", side_effect=patched_audit):
                res = await srv.preflight_audit(req, request=fake_req)
            pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
            return res, pending

        res, pending = asyncio.run(_run())
        self.assertLess(res["evaluated_rows"], 60)
        self.assertGreaterEqual(res["evaluated_rows"], 3)
        self.assertTrue(res["sampled"])
        self.assertEqual(pending, [])

    def test_best_match_library_stops_early_on_disconnect_and_cleans_watcher(self):
        srv = self.server
        sim = srv.sim
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        base = 1_700_000_000.0
        for idx in range(12):
            self._write_fake_index_library(
                out_dir,
                f"lib_{idx:02d}",
                [(f"Mol_{idx}", f"C{'C' * idx}O", 1)],
                base + idx,
            )

        srv._library_index_cache.clear()
        srv._library_cache.clear()
        sim._DESCRIBE_CACHE.clear()

        disconnected = threading.Event()
        fake_req = _FakeDisconnectRequest(disconnected)
        orig_get_index = srv.get_library_index
        loaded_stems: list[str] = []

        def slow_get_index(stem: str):
            loaded_stems.append(stem)
            if len(loaded_stems) == 1:
                disconnected.set()
            time.sleep(0.05)
            return orig_get_index(stem)

        async def _run():
            req = srv.LibraryMatchRequest(smiles=["O=C=O"])
            with (
                mock.patch.object(srv, "OUTPUTS_DIR", out_dir),
                mock.patch.object(srv, "get_library_index", side_effect=slow_get_index),
            ):
                res = await srv.best_match_library(req, request=fake_req)
            pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
            return res, pending

        res, pending = asyncio.run(_run())
        self.assertLess(len(loaded_stems), 12)
        self.assertLess(res["scanned"], 12)
        self.assertTrue(res["truncated"])
        self.assertEqual(pending, [])

    def test_match_library_stops_early_on_disconnect_and_cleans_watcher(self):
        srv = self.server
        sim = srv.sim
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        self._write_fake_index_library(out_dir, "one_lib", [("Ethanol", "CCO", 1)], 1_700_000_000.0)
        srv._library_index_cache.clear()
        sim._DESCRIBE_CACHE.clear()

        # Pre-disconnected client must skip get_library_index entirely.
        pre_disc = threading.Event()
        pre_disc.set()
        fake_req = _FakeDisconnectRequest(pre_disc)

        async def _run_pre():
            with (
                mock.patch.object(srv, "OUTPUTS_DIR", out_dir),
                mock.patch.object(srv, "get_library_index", side_effect=AssertionError("must not load index")),
            ):
                res = await srv.match_library("one_lib", srv.LibraryMatchRequest(smiles=["CCO", "CCC"]), request=fake_req)
            pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
            return res, pending

        res, pending = asyncio.run(_run_pre())
        self.assertEqual(res["matched"], 0)
        self.assertEqual(res["total"], 2)
        self.assertEqual(pending, [])

        # Connected client completes normally and cleans up watcher task.
        conn_req = _FakeDisconnectRequest(threading.Event())

        async def _run_ok():
            with mock.patch.object(srv, "OUTPUTS_DIR", out_dir):
                res_ok = await srv.match_library(
                    "one_lib", srv.LibraryMatchRequest(smiles=["CCO", "CCC"]), request=conn_req
                )
            pending_ok = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
            return res_ok, pending_ok

        res_ok, pending_ok = asyncio.run(_run_ok())
        self.assertEqual(res_ok["matched"], 1)
        self.assertEqual(res_ok["unmatched"], 1)
        self.assertEqual(pending_ok, [])


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class FrontendAbortRunnerBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = (
            shutil.which("google-chrome")
            or shutil.which("chromium")
            or shutil.which("chromium-browser")
        )
        try:
            cls.browser = cls.playwright.chromium.launch(
                executable_path=chromium,
                headless=True,
                args=["--no-sandbox"],
            )
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 900})
        self.addCleanup(self.context.close)
        # Intercept window.fetch to record AbortSignal lifecycles and allow deterministic manual resolution.
        self.context.add_init_script(
            """
            localStorage.setItem('zao-lang', 'en');
            window.__abortTrace = [];
            window.__deferredFetches = [];
            const __origFetch = window.fetch.bind(window);
            window.fetch = function(input, init) {
              const url = typeof input === 'string' ? input : (input && input.url) || '';
              const path = new URL(url, window.location.origin).pathname;
              const isTarget = (
                path === '/api/preflight' ||
                (path.startsWith('/api/libraries/') && path.endsWith('/match'))
              );
              if (!isTarget) {
                return __origFetch(input, init);
              }
              const signal = init && init.signal;
              const entry = {
                id: window.__abortTrace.length + 1,
                path,
                body: init && init.body ? JSON.parse(init.body) : null,
                hasSignal: Boolean(signal),
                aborted: Boolean(signal && signal.aborted),
                settled: false,
              };
              window.__abortTrace.push(entry);
              return new Promise((resolve, reject) => {
                const onAbort = () => {
                  entry.aborted = true;
                  entry.settled = true;
                  const err = new DOMException('The operation was aborted.', 'AbortError');
                  reject(err);
                };
                if (signal) {
                  if (signal.aborted) {
                    onAbort();
                    return;
                  }
                  signal.addEventListener('abort', onAbort, { once: true });
                }
                window.__deferredFetches.push({
                  entry,
                  resolveJson(payload) {
                    if (entry.settled) return;
                    entry.settled = true;
                    if (signal) signal.removeEventListener('abort', onAbort);
                    resolve(new Response(JSON.stringify(payload), {
                      status: 200,
                      headers: { 'Content-Type': 'application/json' },
                    }));
                  },
                });
              });
            };
            """
        )
        self.page = self.context.new_page()
        self.page.set_default_timeout(5000)
        self.errors: list[str] = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.route("http://workbench.test/**", self._route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def _route(self, route):
        path = urlsplit(route.request.url).path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path == "/static/space.wasm":
            return route.fulfill(path=STATIC / "space.wasm", content_type="application/wasm")
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path == "/api/health":
            return route.fulfill(json={"status": "ok", "version": "0.6.0"})
        if path == "/api/system":
            return route.fulfill(
                json={
                    "workbench_version": "0.6.0",
                    "gpu": {"available": False, "name": None},
                    "ram": {"avail_gb": 8, "total_gb": 16},
                    "wsl2": {"available": False},
                    "windows": {"torch": "2.4.0", "model_loaded": False, "zao": "0.1.0"},
                    "hf_cache": {"cached": False},
                    "hardware_profile": {"tier": "cpu_only", "batch_size": 16, "n_jobs": 4, "chunk_size": 200},
                    "models": [
                        {"name": "model_a", "task_type": "regression", "score_str": "R2=0.90"},
                        {"name": "model_b", "task_type": "regression", "score_str": "R2=0.85"},
                    ],
                }
            )
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/presets":
            return route.fulfill(
                json={
                    "train_demo_esol": [
                        {"name": "Ethanol", "smiles": "CCO", "logS": -0.3},
                        {"name": "Propane", "smiles": "CCC", "logS": -1.2},
                        {"name": "Butane", "smiles": "CCCC", "logS": -1.8},
                        {"name": "Benzene", "smiles": "c1ccccc1", "logS": -2.1},
                    ]
                }
            )
        if path == "/api/models":
            return route.fulfill(
                json={
                    "models": [
                        {"name": "model_a", "task_type": "regression", "metrics": {"r2": 0.9}},
                        {"name": "model_b", "task_type": "regression", "metrics": {"r2": 0.85}},
                    ]
                }
            )
        if path == "/api/libraries":
            return route.fulfill(
                json={
                    "libraries": [
                        {"stem": "lib_alpha", "usable": True, "n_molecules": 10, "dim": 2048},
                        {"stem": "lib_beta", "usable": True, "n_molecules": 12, "dim": 2048},
                    ],
                    "usable_count": 2,
                }
            )
        if path == "/api/libraries/best-match":
            return route.fulfill(
                json={
                    "best": None,
                    "library": None,
                    "matched": 0,
                    "total": 0,
                    "unmatched": 0,
                    "invalid_hits": 0,
                    "coverage": 0.0,
                    "dim": None,
                    "scanned": 2,
                    "truncated": False,
                }
            )
        if path in ("/api/queue", "/api/history", "/api/outputs", "/api/egmof/status"):
            return route.fulfill(json={"jobs": [], "records": [], "files": [], "available": False})
        if path == "/api/inspect":
            return route.fulfill(json={"total_received": 0, "inspected": 0, "items": []})
        return route.fulfill(status=200, json={})

    def _preflight_payload(self, count: int) -> dict:
        return {
            "total_rows": count,
            "evaluated_rows": count,
            "sampled": False,
            "valid_rdkit": count,
            "eligible_count": count,
            "pass_rate": 100.0,
            "failure_breakdown": {},
            "unique_parents": count,
            "salt_collision_groups": 0,
            "salt_collision_rows": 0,
            "salt_collision_examples": [],
            "target_conflicts": 0,
            "generic_scaffolds": count,
            "murcko_scaffolds": count,
            "max_scaffold_count": 1,
            "max_scaffold_pct": round(100.0 / max(1, count), 1),
            "dominant_scaffold_warning": False,
            "recommended_cv": min(5, count),
            "cv_feasible": count >= 2,
            "elapsed_ms": 1.0,
        }

    def test_predict_preflight_aborts_superseded_dedups_identical_and_aborts_on_clear(self):
        self.page.locator("#tab-btn-train").click()
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC")
        # Wait for debounced preflight to fire
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 1"
        )
        # Same signature while in flight must NOT abort or start a second fetch
        self.page.locator("#pred-model-select").dispatch_event("change")
        self.page.wait_for_timeout(100)
        trace = self.page.evaluate("() => window.__abortTrace.filter(e => e.path === '/api/preflight')")
        self.assertEqual(len(trace), 1)
        self.assertTrue(trace[0]["hasSignal"])
        self.assertFalse(trace[0]["aborted"])

        # Switching model changes signature -> aborts first fetch and starts second
        self.page.locator("#pred-model-select").select_option("model_b")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 2"
        )
        trace = self.page.evaluate("() => window.__abortTrace.filter(e => e.path === '/api/preflight')")
        self.assertTrue(trace[0]["aborted"], "First predict preflight signal must be aborted on model change")
        self.assertTrue(trace[1]["hasSignal"])
        self.assertFalse(trace[1]["aborted"])

        # Clearing SMILES aborts the second fetch and leaves no error state
        self.page.locator("#pred-smiles-input").fill("")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight')[1].aborted === true"
        )
        expect(self.page.locator("#predict-rec-card")).to_be_hidden()

    def test_scaffold_and_search_preflight_abort_on_rapid_edits_and_clear(self):
        # 1. Scaffold panel
        self.page.locator("#tab-btn-scaffold").click()
        self.page.locator("#scaffold-smiles-input").fill("CCO\nCCC")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 1"
        )
        self.page.locator("#scaffold-smiles-input").fill("CCO\nCCC\nCCCC")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 2"
        )
        trace = self.page.evaluate("() => window.__abortTrace.filter(e => e.path === '/api/preflight')")
        self.assertTrue(trace[0]["aborted"], "First scaffold preflight must be aborted on edit")
        self.assertTrue(trace[1]["hasSignal"])

        # Clearing scaffold SMILES aborts second fetch
        self.page.locator("#scaffold-smiles-input").fill("")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight')[1].aborted === true"
        )
        expect(self.page.locator("#scaffold-rec-card")).to_be_hidden()

        # 2. Search panel (batch mode requires searchMode === "new" and >= 2 SMILES)
        self.page.evaluate("() => { window.__abortTrace = []; window.__deferredFetches = []; }")
        self.page.locator("#tab-btn-search").click()
        self.page.locator("#search-mode-new").click()
        self.page.locator("#search-query-smiles").fill("CCO\nCCC")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 1"
        )
        self.page.locator("#search-query-smiles").fill("CCO\nCCC\nCCCC")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 2"
        )
        trace = self.page.evaluate("() => window.__abortTrace.filter(e => e.path === '/api/preflight')")
        self.assertTrue(trace[0]["aborted"], "First search preflight must be aborted on edit")
        self.assertTrue(trace[1]["hasSignal"])

        # Reducing to 1 SMILES triggers clearSearchBatchPreflight -> aborts second fetch
        self.page.locator("#search-query-smiles").fill("CCO")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight')[1].aborted === true"
        )
        expect(self.page.locator("#search-rec-bullets")).not_to_contain_text("Checking")
        expect(self.page.locator("#search-rec-bullets")).not_to_contain_text("failed")

        # Switching search mode to library also calls clearSearchBatchPreflight and aborts active fetch
        self.page.locator("#search-query-smiles").fill("CCO\nCCC")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight').length === 3"
        )
        self.page.locator("#search-mode-lib").click()
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path === '/api/preflight')[2].aborted === true"
        )

    def test_train_and_predict_library_match_abort_on_switch_clear_and_zao_off(self):
        self.page.locator("#tab-btn-train").click()

        # Load train dataset via ESOL demo button so trainDataset is populated
        self.page.locator("#btn-load-esol-demo").click()
        self.page.wait_for_function(
            "() => document.querySelector('#tr-library-select').options.length >= 3"
        )

        # Select lib_alpha -> starts /api/libraries/lib_alpha/match
        self.page.locator("#tr-library-select").select_option("lib_alpha")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path.endsWith('/match')).length === 1"
        )
        # Switch to lib_beta -> aborts lib_alpha match and starts lib_beta match
        self.page.locator("#tr-library-select").select_option("lib_beta")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path.endsWith('/match')).length === 2"
        )
        train_trace = self.page.evaluate("() => window.__abortTrace.filter(e => e.path.endsWith('/match'))")
        self.assertTrue(train_trace[0]["hasSignal"])
        self.assertTrue(train_trace[0]["aborted"], "First train library match must abort on switch")
        self.assertTrue(train_trace[1]["hasSignal"])
        self.assertFalse(train_trace[1]["aborted"])

        # Uncheck ZAO encoding -> aborts lib_beta match and must not display error class
        self.page.locator("#tr-use-zao").uncheck()
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path.endsWith('/match'))[1].aborted === true"
        )
        self.assertFalse(
            self.page.locator("#tr-library-match-status").evaluate("el => el.classList.contains('is-error')")
        )

        # Predict library match: enter SMILES, switch libraries, then clear selection
        self.page.evaluate("() => { window.__abortTrace = []; window.__deferredFetches = []; }")
        self.page.locator("#pred-smiles-input").fill("CCO\nCCC")
        self.page.locator("#pred-library-select").select_option("lib_alpha")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path.endsWith('/match')).length === 1"
        )
        self.page.locator("#pred-library-select").select_option("lib_beta")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path.endsWith('/match')).length === 2"
        )
        pred_trace = self.page.evaluate("() => window.__abortTrace.filter(e => e.path.endsWith('/match'))")
        self.assertTrue(pred_trace[0]["aborted"], "First predict library match must abort on switch")
        self.assertTrue(pred_trace[1]["hasSignal"])

        # Clearing library selection aborts active predict library match without error
        self.page.locator("#pred-library-select").select_option("")
        self.page.wait_for_function(
            "() => window.__abortTrace.filter(e => e.path.endsWith('/match'))[1].aborted === true"
        )
        self.assertFalse(
            self.page.locator("#pred-library-match-status").evaluate("el => el.classList.contains('is-error')")
        )


if __name__ == "__main__":
    unittest.main()
