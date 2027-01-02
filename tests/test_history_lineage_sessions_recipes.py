"""Unit, API, and Playwright browser tests for History lineage provenance,
named workspace sessions, and custom workflow recipes."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from app import history
from tests.test_job_cancellation import HAS_FASTAPI, _import_server_with_stubs

try:
    from playwright.sync_api import Error as PlaywrightError, expect, sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"


class HistoryLineageBackendTests(unittest.TestCase):
    """Backend tests for provenance fields, filtering, and schema validation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, job_id: str, idx: int, **kw):
        rec = history.build_record(
            job_id,
            kw.pop("kind", "encode"),
            kw.pop("status", "done"),
            **kw,
        )
        history.save_record(self.jobs, rec)
        path = history.history_dir(self.jobs) / f"{job_id}.json"
        os.utime(path, (1_700_000_000 + idx, 1_700_000_000 + idx))
        return rec

    def test_build_record_provenance_roundtrip_and_legacy_compatibility(self):
        legacy = self._save("legacy_001", 1, kind="encode", params={"prefix": "leg"})
        for key in ("chain_id", "recipe_id", "chain_step", "parent_job_id", "session_id", "session_name"):
            self.assertNotIn(key, legacy)

        step1 = self._save(
            "chain_j1",
            2,
            kind="encode",
            params={"prefix": "enc_lib"},
            chain_id="chain_abc",
            recipe_id="encode_to_search",
            chain_step=1,
            session_id="sess_a",
            session_name="Lead Series A",
        )
        step2 = self._save(
            "chain_j2",
            3,
            kind="search",
            params={"library": "enc_lib"},
            chain_id="chain_abc",
            recipe_id="encode_to_search",
            chain_step=2,
            parent_job_id="chain_j1",
            session_id="sess_a",
            session_name="Lead Series A",
        )

        self.assertEqual(step1["chain_id"], "chain_abc")
        self.assertEqual(step1["recipe_id"], "encode_to_search")
        self.assertEqual(step1["chain_step"], 1)
        self.assertNotIn("parent_job_id", step1)
        self.assertEqual(step2["chain_step"], 2)
        self.assertEqual(step2["parent_job_id"], "chain_j1")
        self.assertEqual(step2["session_id"], "sess_a")
        self.assertEqual(step2["session_name"], "Lead Series A")

        # Legacy records and provenance records coexist cleanly
        recs, stats, total = history.query_records_with_stats(self.jobs, limit=20)
        self.assertEqual(total, 3)
        self.assertEqual(stats["total"], 3)
        self.assertEqual([r["job_id"] for r in recs], ["chain_j2", "chain_j1", "legacy_001"])

    def test_filter_by_chain_id_session_id_and_search_provenance_labels(self):
        self._save("legacy_1", 1, kind="encode")
        self._save(
            "j_a1",
            2,
            kind="encode",
            chain_id="chain_alpha",
            recipe_id="encode_to_search",
            chain_step=1,
            session_id="sess_alpha",
            session_name="Alpha Workspace",
        )
        self._save(
            "j_a2",
            3,
            kind="search",
            chain_id="chain_alpha",
            recipe_id="encode_to_search",
            chain_step=2,
            parent_job_id="j_a1",
            session_id="sess_alpha",
            session_name="Alpha Workspace",
        )
        self._save(
            "j_b1",
            4,
            kind="train",
            chain_id="chain_beta",
            recipe_id="train_to_predict",
            chain_step=1,
            session_id="sess_beta",
            session_name="Beta Workspace",
        )

        by_chain, _, total_chain = history.query_records_with_stats(
            self.jobs, chain_id="chain_alpha"
        )
        self.assertEqual(total_chain, 2)
        self.assertEqual([r["job_id"] for r in by_chain], ["j_a2", "j_a1"])

        by_session, _, total_session = history.query_records_with_stats(
            self.jobs, session_id="sess_beta"
        )
        self.assertEqual(total_session, 1)
        self.assertEqual(by_session[0]["job_id"], "j_b1")

        # Search by session_name, recipe_id, chain_id, parent_job_id
        for q, expected_ids in [
            ("Alpha Workspace", ["j_a2", "j_a1"]),
            ("train_to_predict", ["j_b1"]),
            ("chain_beta", ["j_b1"]),
            ("j_a1", ["j_a2", "j_a1"]),
        ]:
            found, _, found_total = history.query_records_with_stats(self.jobs, q=q)
            self.assertEqual(found_total, len(expected_ids), f"query={q}")
            self.assertEqual([r["job_id"] for r in found], expected_ids, f"query={q}")

        # list_records also supports chain_id & session_id
        listed = history.list_records(self.jobs, chain_id="chain_alpha", session_id="sess_alpha")
        self.assertEqual([r["job_id"] for r in listed], ["j_a2", "j_a1"])

    @unittest.skipUnless(HAS_FASTAPI, "fastapi / pydantic not installed")
    def test_all_nine_job_request_schemas_accept_provenance(self):
        from app import schemas

        prov = {
            "chain_id": "chain_1",
            "recipe_id": "encode_to_search",
            "chain_step": 2,
            "parent_job_id": "job_prev",
            "session_id": "sess_1",
            "session_name": "Series One",
        }
        samples = [
            (schemas.EncodeRequest, {"smiles": ["CCO"]}),
            (schemas.TrainRequest, {"smiles": ["CCO", "CCC"], "y": [1.0, 2.0]}),
            (schemas.PredictRequest, {"smiles": ["CCO"], "model_name": "m1"}),
            (schemas.ScaffoldRequest, {"smiles": ["CCO", "CCC"]}),
            (schemas.SearchRequest, {"library": "lib1", "query_smiles": "CCO"}),
            (schemas.ClusterRequest, {"library": "lib1"}),
            (schemas.EgmofGenerateRequest, {"target": 2.5}),
            (schemas.EgmofBuildCifRequest, {"mof_names": ["MOF_1"]}),
            (schemas.QuantumRequest, {"atoms": [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.0]]}),
        ]
        for model_cls, base in samples:
            plain = model_cls(**base)
            self.assertIsNone(plain.chain_id)
            self.assertIsNone(plain.session_id)

            with_prov = model_cls(**base, **prov)
            self.assertEqual(with_prov.chain_id, "chain_1")
            self.assertEqual(with_prov.recipe_id, "encode_to_search")
            self.assertEqual(with_prov.chain_step, 2)
            self.assertEqual(with_prov.parent_job_id, "job_prev")
            self.assertEqual(with_prov.session_id, "sess_1")
            self.assertEqual(with_prov.session_name, "Series One")

    @unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
    def test_api_history_endpoint_filters_and_preserves_shape(self):
        srv, _saved = _import_server_with_stubs()
        orig_jobs_dir = srv.JOBS_DIR
        srv.JOBS_DIR = self.jobs
        try:
            self._save(
                "api_j1",
                1,
                kind="encode",
                chain_id="chain_api",
                recipe_id="encode_to_search",
                chain_step=1,
                session_id="sess_api",
                session_name="API Session",
            )
            self._save(
                "api_j2",
                2,
                kind="train",
                session_id="sess_other",
                session_name="Other Session",
            )
            body = srv.get_history(chain_id="chain_api", session_id="sess_api")
            self.assertIn("records", body)
            self.assertIn("stats", body)
            self.assertIn("total", body)
            self.assertEqual(body["total"], 1)
            self.assertEqual(body["records"][0]["job_id"], "api_j1")
            self.assertEqual(body["records"][0]["session_name"], "API Session")
        finally:
            srv.JOBS_DIR = orig_jobs_dir

    def test_combined_batch_chain_session_filters_preserve_global_batch_counts(self):
        self._save(
            "mix_b1",
            1,
            kind="quantum",
            params={"batch_id": "batch_shared"},
            chain_id="chain_shared",
            session_id="sess_a",
        )
        self._save(
            "mix_b2",
            2,
            kind="quantum",
            params={"batch_id": "batch_shared"},
            chain_id="chain_shared",
            session_id="sess_b",
        )
        self._save(
            "mix_b3",
            3,
            kind="quantum",
            params={"batch_id": "batch_shared"},
            chain_id="chain_other",
            session_id="sess_a",
        )
        records, _stats, total, batch_counts = history.query_records_with_stats(
            self.jobs,
            batch_id="batch_shared",
            chain_id="chain_shared",
            session_id="sess_a",
            include_batch_counts=True,
        )
        self.assertEqual(total, 1)
        self.assertEqual([r["job_id"] for r in records], ["mix_b1"])
        self.assertEqual(batch_counts, {"batch_shared": 3})

    @unittest.skipUnless(HAS_FASTAPI, "fastapi / pydantic not installed")
    def test_multi_predict_schema_accepts_provenance_and_api_returns_batch_counts(self):
        from app import schemas

        req = schemas.MultiPredictRequest(
            model_names=["m1", "m2"],
            smiles=["CCO"],
            chain_id="chain_multi",
            recipe_id="custom_screen",
            chain_step=1,
            parent_job_id="job_enc",
            session_id="sess_multi",
            session_name="Multi Screening",
        )
        self.assertEqual(req.chain_id, "chain_multi")
        self.assertEqual(req.session_id, "sess_multi")

        srv, _saved = _import_server_with_stubs()
        orig_jobs_dir = srv.JOBS_DIR
        srv.JOBS_DIR = self.jobs
        try:
            self._save("mb1", 1, kind="quantum", params={"batch_id": "b_x"}, chain_id="c_x", session_id="s_1")
            self._save("mb2", 2, kind="quantum", params={"batch_id": "b_x"}, chain_id="c_y", session_id="s_2")
            body = srv.get_history(batch_id="b_x", chain_id="c_x", session_id="s_1")
            self.assertEqual(body["total"], 1)
            self.assertEqual(body["records"][0]["job_id"], "mb1")
            self.assertEqual(body["batch_counts"], {"b_x": 2})
        finally:
            srv.JOBS_DIR = orig_jobs_dir


@unittest.skipUnless(sync_playwright is not None, "playwright not installed")
class HistoryLineageSessionsRecipesBrowserTests(unittest.TestCase):
    """End-to-end Playwright tests for all 6 acceptance criteria."""

    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        cls.addClassCleanup(cls._pw.stop)
        try:
            cls._browser = cls._pw.chromium.launch(headless=True)
        except PlaywrightError as exc:
            raise unittest.SkipTest(f"Chromium unavailable: {exc}")
        cls.addClassCleanup(cls._browser.close)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs_dir = Path(self.tmp.name)
        self.job_counter = 0
        self.jobs_state: dict[str, dict] = {}
        self.encode_payloads: list[dict] = []
        self.search_payloads: list[dict] = []
        self.cluster_payloads: list[dict] = []

        self.context = self._browser.new_context(viewport={"width": 1440, "height": 900})
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en');")
        self.page = self.context.new_page()
        self.page_errors: list[str] = []
        self.page.on("pageerror", lambda err: self.page_errors.append(str(err)))
        self.page.route("http://127.0.0.1:8765/**", self._handle_route)

    def tearDown(self):
        self.context.close()
        self.tmp.cleanup()
        self.assertEqual(self.page_errors, [], f"Uncaught page errors: {self.page_errors}")

    def _next_job_id(self, prefix: str) -> str:
        self.job_counter += 1
        return f"{prefix}_{self.job_counter:03d}"

    def _record_provenance_job(self, job_id: str, kind: str, payload: dict, summary: dict, outputs: list[dict], replay: dict):
        rec = history.build_record(
            job_id,
            kind,
            "done",
            engine=payload.get("engine", "windows"),
            params={k: v for k, v in payload.items() if k in ("save_prefix", "library", "top_k", "k", "n_conformers")},
            summary=summary,
            outputs=outputs,
            replay=replay,
            chain_id=payload.get("chain_id"),
            recipe_id=payload.get("recipe_id"),
            chain_step=payload.get("chain_step"),
            parent_job_id=payload.get("parent_job_id"),
            session_id=payload.get("session_id"),
            session_name=payload.get("session_name"),
        )
        history.save_record(self.jobs_dir, rec)
        path = history.history_dir(self.jobs_dir) / f"{job_id}.json"
        os.utime(path, (1_700_000_000 + self.job_counter, 1_700_000_000 + self.job_counter))

    def _handle_route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        method = route.request.method

        if path == "/" or path == "/index.html":
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=(STATIC / "index.html").read_text("utf-8"))
            return
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            fpath = STATIC / rel
            if fpath.is_file():
                ctype = (
                    "application/javascript; charset=utf-8"
                    if fpath.suffix in (".js", ".mjs")
                    else "text/css; charset=utf-8"
                    if fpath.suffix == ".css"
                    else "image/svg+xml"
                    if fpath.suffix == ".svg"
                    else "application/octet-stream"
                )
                route.fulfill(status=200, content_type=ctype, body=fpath.read_bytes())
                return
            route.fulfill(status=404, body="not found")
            return

        if path == "/api/system":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "gpu": {"available": False},
                "ram": {"free_gb": 8, "total_gb": 16, "percent": 50},
                "engines": {"windows": {"available": True}, "wsl2": {"available": False}},
                "default_engine": "windows",
            }))
            return
        if path == "/api/models":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"models": []}))
            return
        if path == "/api/libraries":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "libraries": [{
                    "stem": "chain_lib",
                    "name": "chain_lib",
                    "usable": True,
                    "n_molecules": 3,
                    "count": 3,
                    "dim": 2048,
                    "size_kb": 4,
                    "mtime": "",
                    "paired": True,
                    "has_npy": True,
                    "has_csv": True,
                }]
            }))
            return
        if path.startswith("/api/libraries/") and path.endswith("/molecules"):
            route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "library": "chain_lib",
                "offset": 0,
                "total": 3,
                "filtered_total": 3,
                "has_more": False,
                "molecules": [
                    {"index": 0, "name": "mol_1", "smiles": "CCO", "ok": True},
                    {"index": 1, "name": "mol_2", "smiles": "CCC", "ok": True},
                    {"index": 2, "name": "mol_3", "smiles": "CCCC", "ok": True},
                ],
            }))
            return
        if path == "/api/validate" and method == "POST":
            payload = json.loads(route.request.post_data or "{}")
            smiles_list = payload.get("smiles") or []
            route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "results": [{"smiles": s, "valid": True, "eligible": True, "mw": 46.07, "atoms": 3} for s in smiles_list]
            }))
            return
        if path == "/api/outputs":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"files": []}))
            return
        if path == "/api/queue":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"running": None, "queued": []}))
            return
        if path == "/api/egmof/status":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"available": False}))
            return
        if path == "/api/quantum/status":
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"configured": False}))
            return
        if path == "/api/history" and method == "GET":
            qs = parse_qs(url.query)
            kind = (qs.get("kind") or [None])[0]
            q = (qs.get("q") or [None])[0]
            chain_id = (qs.get("chain_id") or [None])[0]
            session_id = (qs.get("session_id") or [None])[0]
            limit = int((qs.get("limit") or ["50"])[0])
            offset = int((qs.get("offset") or ["0"])[0])
            recs, stats, total = history.query_records_with_stats(
                self.jobs_dir,
                limit=limit,
                offset=offset,
                kind=kind,
                q=q,
                chain_id=chain_id,
                session_id=session_id,
            )
            route.fulfill(status=200, content_type="application/json", body=json.dumps({
                "records": recs,
                "stats": stats,
                "total": total,
            }))
            return

        if path == "/api/encode" and method == "POST":
            payload = json.loads(route.request.post_data or "{}")
            self.encode_payloads.append(payload)
            jid = self._next_job_id("enc")
            prefix = payload.get("save_prefix") or "chain_lib"
            smiles_list = payload.get("smiles") or []
            result = {
                "ok": True,
                "engine": payload.get("engine", "windows"),
                "conformer_backend": "rdkit",
                "peak_vram_mib": 0.0,
                "valid_count": len(smiles_list),
                "total_count": len(smiles_list),
                "dim": 2048,
                "elapsed_sec": 0.4,
                "output_npy_name": f"{prefix}.npy",
                "output_csv_name": f"{prefix}.csv",
                "rows": [],
                "cosine": {"names": [], "matrix": []},
                "pca": {"points": [], "explained_ratio": [0.7, 0.3]},
            }
            self.jobs_state[jid] = {"id": jid, "job_id": jid, "kind": "encode", "status": "done", "progress": 1.0, "logs": ["Done"], "result": result}
            self._record_provenance_job(
                jid,
                "encode",
                payload,
                {"valid_count": result["valid_count"], "save_prefix": prefix},
                [{"folder": "outputs", "name": f"{prefix}.npy"}],
                {
                    "engine": payload.get("engine", "windows"),
                    "smiles": smiles_list,
                    "save_prefix": prefix,
                    "n_conformers": payload.get("n_conformers", 1),
                },
            )
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": jid}))
            return

        if path == "/api/search" and method == "POST":
            payload = json.loads(route.request.post_data or "{}")
            self.search_payloads.append(payload)
            jid = self._next_job_id("srch")
            lib = payload.get("library") or "chain_lib"
            result = {
                "ok": True,
                "library": lib,
                "query_index": 0,
                "query_name": "mol_1",
                "query_smiles": payload.get("query_smiles") or "CCO",
                "query": {"index": 0, "name": "mol_1", "smiles": payload.get("query_smiles") or "CCO"},
                "n_library": 3,
                "top_k": payload.get("top_k", 10),
                "output_csv_name": f"{lib}_search.csv",
                "hits": [{"rank": 1, "index": 0, "name": "Ethanol", "smiles": "CCO", "similarity": 0.99}],
            }
            self.jobs_state[jid] = {"id": jid, "job_id": jid, "kind": "search", "status": "done", "progress": 1.0, "logs": ["Done"], "result": result}
            self._record_provenance_job(
                jid,
                "search",
                payload,
                {"library": lib, "n_hits": 1},
                [{"folder": "outputs", "name": f"{lib}_search.csv"}],
                {
                    "engine": payload.get("engine", "windows"),
                    "library": lib,
                    "query_smiles": payload.get("query_smiles") or "CCO",
                    "top_k": payload.get("top_k", 10),
                },
            )
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": jid}))
            return

        if path == "/api/cluster" and method == "POST":
            payload = json.loads(route.request.post_data or "{}")
            self.cluster_payloads.append(payload)
            jid = self._next_job_id("clst")
            lib = payload.get("library") or "chain_lib"
            result = {"library": lib, "k": payload.get("k", 2), "clusters": []}
            self.jobs_state[jid] = {"job_id": jid, "kind": "cluster", "status": "done", "progress": 1.0, "result": result}
            self._record_provenance_job(
                jid,
                "cluster",
                payload,
                {"library": lib, "k": payload.get("k", 2)},
                [],
                {"library": lib, "k": payload.get("k", 2)},
            )
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": jid}))
            return

        if path.startswith("/api/jobs/"):
            jid = path.split("/")[-1]
            job = self.jobs_state.get(jid)
            if job:
                route.fulfill(status=200, content_type="application/json", body=json.dumps(job))
                return
            route.fulfill(status=404, content_type="application/json", body=json.dumps({"detail": "not found"}))
            return

        route.fulfill(status=200, content_type="application/json", body="{}")

    def test_chain_provenance_history_grouping_replay_and_custom_recipe(self):
        """AC1, AC2, AC6: Chain provenance persists to jobs/history/*.json, survives banner dismiss
        & reload as a grouped chain card with replay, and saves as a custom recipe in Command Palette."""
        self.page.goto("http://127.0.0.1:8765/", wait_until="domcontentloaded")
        expect(self.page.locator("#session-select")).to_be_visible()

        # Enter SMILES and run built-in encode_to_search 2-step recipe via Command Palette
        self.page.locator("#encode-smiles-input").fill("CCO\nCCC\nCCCC")
        self.page.locator("#enc-prefix").fill("chain_lib")
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_be_visible()
        self.page.locator("#cmd-recipe-encode_to_search").click()
        expect(self.page.locator("#recipe-review-dialog")).to_be_visible()
        self.page.locator("#recipe-review-confirm").click()

        # Wait for chain completion
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#btn-save-chain-recipe")).to_be_visible(timeout=10000)

        # AC1: Verify 2 job payloads carried matching chain_id, sequential chain_step, parent_job_id, session
        self.assertEqual(len(self.encode_payloads), 1)
        self.assertEqual(len(self.search_payloads), 1)
        p1, p2 = self.encode_payloads[0], self.search_payloads[0]
        self.assertTrue(p1.get("chain_id"))
        self.assertEqual(p1["chain_id"], p2["chain_id"])
        self.assertEqual(p1["recipe_id"], "encode_to_search")
        self.assertEqual(p2["recipe_id"], "encode_to_search")
        self.assertEqual(p1["chain_step"], 1)
        self.assertEqual(p2["chain_step"], 2)
        self.assertEqual(p2["parent_job_id"], "enc_001")
        self.assertEqual(p1["session_id"], "default")

        # Verify persisted jobs/history/*.json files contain the provenance fields
        hist_files = sorted((self.jobs_dir / "history").glob("*.json"))
        self.assertEqual(len(hist_files), 2)
        saved_by_id = {json.loads(f.read_text("utf-8"))["job_id"]: json.loads(f.read_text("utf-8")) for f in hist_files}
        self.assertEqual(saved_by_id["enc_001"]["chain_step"], 1)
        self.assertEqual(saved_by_id["srch_002"]["chain_step"], 2)
        self.assertEqual(saved_by_id["srch_002"]["parent_job_id"], "enc_001")
        self.assertEqual(saved_by_id["srch_002"]["chain_id"], p1["chain_id"])

        # AC6: Save completed chain as a custom recipe via prompt
        self.page.once("dialog", lambda d: d.accept("My Custom Encode Search"))
        self.page.locator("#btn-save-chain-recipe").click()

        # Dismiss workflow chain banner (clearWorkflowChain) and reload
        self.page.locator("#btn-dismiss-chain").click()
        expect(self.page.locator("#workflow-chain-banner")).to_be_hidden()
        self.page.reload(wait_until="domcontentloaded")

        # AC2: Open History tab and verify grouped collapsible chain card still renders after reload
        self.page.locator("#tab-btn-history").click()
        chain_card = self.page.locator(".history-chain-card").first
        expect(chain_card).to_be_visible()
        expect(chain_card).to_contain_text("2 steps")
        expect(chain_card).to_contain_text("encode_to_search")
        expect(chain_card.locator(".history-item")).to_have_count(2)

        # Accessibility: sibling disclosure button toggles via keyboard without nesting action buttons
        toggle_btn = chain_card.locator("button.history-chain-toggle")
        expect(toggle_btn).to_be_visible()
        expect(toggle_btn).to_have_attribute("aria-expanded", "false")
        controls_id = toggle_btn.get_attribute("aria-controls")
        self.assertTrue(controls_id)
        steps_panel = chain_card.locator(f"#{controls_id}")
        expect(steps_panel).to_be_hidden()
        self.assertEqual(toggle_btn.locator("button").count(), 0)

        toggle_btn.focus()
        self.page.keyboard.press("Enter")
        expect(toggle_btn).to_have_attribute("aria-expanded", "true")
        expect(steps_panel).to_be_visible()

        self.page.keyboard.press("Space")
        expect(toggle_btn).to_have_attribute("aria-expanded", "false")
        expect(steps_panel).to_be_hidden()

        # AC2: One-click full-chain replay from History card restores the chain and runs all steps
        chain_card.locator("button[data-replay-chain]").click()
        expect(toggle_btn).to_have_attribute("aria-expanded", "false")
        expect(self.page.locator("#workflow-chain-banner")).to_be_visible()
        expect(self.page.locator("#btn-continue-chain")).to_be_visible()
        self.page.locator("#btn-continue-chain").click()
        expect(self.page.locator("#btn-save-chain-recipe")).to_be_visible(timeout=10000)
        self.assertEqual(len(self.encode_payloads), 2)
        self.assertEqual(len(self.search_payloads), 2)

        # Return to History tab to inspect Custom Recipes card
        self.page.locator("#tab-btn-history").click()

        # AC6: Custom recipe appears in #custom-recipes-list and Command Palette alongside 5 built-in recipes
        expect(self.page.locator("#custom-recipes-list")).to_contain_text("My Custom Encode Search")
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_be_visible()
        recipe_items = self.page.locator('#command-palette-list [id^="cmd-recipe-"]')
        expect(recipe_items).to_have_count(6)  # 5 built-in + 1 custom
        self.page.locator("#command-palette-input").fill("My Custom Encode Search")
        expect(self.page.locator("#command-palette-list")).to_contain_text("My Custom Encode Search")
        self.page.keyboard.press("Escape")

        # AC6: JSON export/import round-trip for custom recipes
        exported_json = self.page.evaluate("() => localStorage.getItem('zao-workbench-custom-recipes-v1')")
        self.assertIn("My Custom Encode Search", exported_json or "")
        import_payload = json.dumps({
            "version": 1,
            "recipes": [{
                "id": "custom_imported_1",
                "name": "Imported Pipeline",
                "description": "Imported via JSON",
                "steps": [
                    {"target": "encode", "source": "encode", "label": "Encode"},
                    {"target": "search", "source": "encode", "label": "Search"},
                ],
                "params": {"enc-prefix": "imported_lib"},
            }],
        })
        self.page.locator("#recipe-import-file").set_input_files({
            "name": "recipes.json",
            "mimeType": "application/json",
            "buffer": import_payload.encode("utf-8"),
        })
        expect(self.page.locator("#custom-recipes-list")).to_contain_text("Imported Pipeline")

        # Accessibility: sibling Save as Recipe button activates without toggling disclosure state
        history_chain_card = self.page.locator(".history-chain-card").first
        history_toggle = history_chain_card.locator("button.history-chain-toggle")
        expect(history_toggle).to_have_attribute("aria-expanded", "false")
        self.page.once("dialog", lambda d: d.accept("Saved From History Card"))
        history_chain_card.locator("button[data-save-chain-recipe]").click()
        expect(self.page.locator("#custom-recipes-list")).to_contain_text("Saved From History Card")
        expect(history_toggle).to_have_attribute("aria-expanded", "false")

    def test_named_sessions_isolation_reset_scoping_and_legacy_migration(self):
        """AC3, AC4, AC5: Legacy migration, Session A/B isolation across switches, and scoped resetSessionDrafts."""
        # AC5: Seed legacy zao-workbench-state with NO session registry before first load
        self.page.add_init_script("""
            if (!localStorage.getItem('zao-workbench-sessions-v1') && !window.__legacySeeded) {
                window.__legacySeeded = true;
                localStorage.setItem('zao-workbench-state', JSON.stringify({
                    activeTab: 'encode',
                    fields: { 'enc-prefix': 'legacy_migrated_prefix' },
                    textareas: { 'encode-smiles-input': 'CCO\\nc1ccccc1' },
                    checks: {}
                }));
            }
        """)
        self.page.goto("http://127.0.0.1:8765/", wait_until="domcontentloaded")
        expect(self.page.locator("#enc-prefix")).to_have_value("legacy_migrated_prefix")
        expect(self.page.locator("#encode-smiles-input")).to_have_value("CCO\nc1ccccc1")
        registry = self.page.evaluate("() => JSON.parse(localStorage.getItem('zao-workbench-sessions-v1') || 'null')")
        self.assertIsNotNone(registry)
        self.assertEqual(registry["activeSessionId"], "default")

        # AC3: Create Session A and edit inputs
        self.page.once("dialog", lambda d: d.accept("Session A"))
        self.page.locator("#btn-session-new").click()
        self.page.locator("#enc-prefix").fill("prefix_alpha")
        self.page.locator("#enc-prefix").dispatch_event("input")
        self.page.locator("#encode-smiles-input").fill("CCCC\nCCCCC")
        self.page.locator("#encode-smiles-input").dispatch_event("input")

        # Create Session B and edit different inputs
        self.page.once("dialog", lambda d: d.accept("Session B"))
        self.page.locator("#btn-session-new").click()
        expect(self.page.locator("#encode-smiles-input")).to_have_value("")
        self.page.locator("#enc-prefix").fill("prefix_beta")
        self.page.locator("#enc-prefix").dispatch_event("input")
        self.page.locator("#encode-smiles-input").fill("CCN\nCCCl")
        self.page.locator("#encode-smiles-input").dispatch_event("input")

        # Switch back to Session A -> Session A drafts restored
        sess_a_id = self.page.evaluate("""() => {
            const reg = JSON.parse(localStorage.getItem('zao-workbench-sessions-v1'));
            return reg.sessions.find(s => s.name === 'Session A').id;
        }""")
        sess_b_id = self.page.evaluate("""() => {
            const reg = JSON.parse(localStorage.getItem('zao-workbench-sessions-v1'));
            return reg.sessions.find(s => s.name === 'Session B').id;
        }""")

        self.page.locator("#session-select").select_option(sess_a_id)
        expect(self.page.locator("#enc-prefix")).to_have_value("prefix_alpha")
        expect(self.page.locator("#encode-smiles-input")).to_have_value("CCCC\nCCCCC")

        # Switch back to Session B -> Session B drafts preserved
        self.page.locator("#session-select").select_option(sess_b_id)
        expect(self.page.locator("#enc-prefix")).to_have_value("prefix_beta")
        expect(self.page.locator("#encode-smiles-input")).to_have_value("CCN\nCCCl")

        # AC4: Reset Session Drafts while in Session B clears ONLY Session B, leaving Session A intact
        self.page.once("dialog", lambda d: d.accept())
        self.page.locator("#btn-reset-session").click()
        expect(self.page.locator("#encode-smiles-input")).to_have_value("")

        self.page.locator("#session-select").select_option(sess_a_id)
        expect(self.page.locator("#enc-prefix")).to_have_value("prefix_alpha")
        expect(self.page.locator("#encode-smiles-input")).to_have_value("CCCC\nCCCCC")

        # Command Palette also lists sessions for quick switching
        self.page.keyboard.press("Control+k")
        expect(self.page.locator("#command-palette")).to_be_visible()
        self.page.locator("#command-palette-input").fill("Session B")
        self.page.locator(f"#cmd-session-{sess_b_id}").click()
        expect(self.page.locator("#session-select")).to_have_value(sess_b_id)


if __name__ == "__main__":
    unittest.main()
