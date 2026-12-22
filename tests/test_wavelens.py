"""WaveLens contracts. All core checks run without ZAO, PySCF, npm or network access."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from app import quantum
from scripts.build_wavelens import package

ROOT = Path(__file__).resolve().parents[1]
WATER = {
    "name": "Water",
    "atoms": [["O", 0, 0, 0], ["H", -0.75695, 0.58588, 0], ["H", 0.75695, 0.58588, 0]],
    "charge": 0,
    "multiplicity": 1,
    "basis": "sto-3g",
    "method": "HF",
}
RUNTIME = all(
    importlib.util.find_spec(p) for p in ("fastapi", "httpx", "multipart", "rdkit", "numpy", "torch", "zao", "sklearn")
)


class QuantumContractTests(unittest.TestCase):
    def test_geometry_spin_limits_and_enumerated_inputs(self):
        payload = {k: v for k, v in WATER.items() if k != "name"}
        self.assertEqual(quantum.validate_geometry(**payload), 10)
        self.assertEqual(quantum.estimate_ao_count([8, 1, 1], "sto-3g"), 7)
        self.assertEqual(quantum.estimate_ao_count([8, 1, 1], "6-31g*"), 18)
        self.assertEqual(quantum.estimate_ao_count([8, 1, 1], "def2-svp"), 24)
        self.assertIsNone(quantum.estimate_ao_count([35, 1], "6-31g*"))
        self.assertIsNone(quantum.estimate_ao_count([8, 1, 1], "unknown"))
        from app import studio_worker

        parsed = studio_worker._parse_preflight(
            json.dumps({"molecules": [{"name": "Water", "smiles": "O"}], "basis": "def2-svp"}).encode("utf-8")
        )
        self.assertEqual(parsed.basis, "def2-svp")
        self.assertEqual(len(parsed.molecules), 1)
        with self.assertRaises(studio_worker.InputError):
            studio_worker._parse_preflight(
                json.dumps({"molecules": [{"name": "Water", "smiles": "O"}], "basis": "bad-basis"}).encode("utf-8")
            )
        for changes in (
            {"atoms": []},
            {"atoms": [["C", 0, 0, 0]] * 2},
            {"atoms": [["O", float("nan"), 0, 0]]},
            {"multiplicity": 2},
            {"charge": 8},
            {"multiplicity": True},
            {"atoms": [["Au", 0, 0, 0]]},
            {"atoms": [["O", 0, 0, 0]] * 49},
            {"method": "RHF\nSTOP"},
            {"basis": "my-basis.gbs"},
            {"convergence": "arbitrary"},
        ):
            with self.subTest(changes=changes), self.assertRaises(quantum.QuantumError):
                quantum.validate_geometry(**(payload | changes))
        for preset in ("standard", "damped", "second_order"):
            self.assertEqual(quantum.validate_geometry(**payload, convergence=preset), 10)

    def test_cancel_before_process_and_missing_engine(self):
        event = threading.Event()
        event.set()
        with patch.object(quantum, "interpreter", return_value="python"), patch("subprocess.Popen") as launch:
            with self.assertRaises(quantum.Cancelled):
                quantum.run_calculation(WATER, event, lambda *_: None)
            launch.assert_not_called()
        with patch.dict(os.environ, {"ZAO_QUANTUM_PYTHON": "untrusted-relative-path"}):
            self.assertIsNone(quantum.interpreter())
            self.assertRaises(quantum.QuantumError, quantum.run_calculation, WATER, event, print)

    def test_timeout_reaps_worker_and_does_not_pass_geometry_in_arguments(self):
        with patch.object(quantum, "interpreter", return_value="python"), patch("subprocess.Popen") as launch:
            proc = launch.return_value
            proc.poll.return_value = None
            with self.assertRaisesRegex(quantum.QuantumError, "time limit"):
                quantum.run_calculation({**WATER, "smiles": "private-structure"}, threading.Event(), print, timeout=0)
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()
            self.assertNotIn("private-structure", str(launch.call_args.args))
            self.assertFalse(launch.call_args.kwargs.get("shell"))
            self.assertIn("-I", launch.call_args.args[0])

    def test_scf_telemetry_streaming_and_non_convergence_diagnostics(self):
        from app import quantum_worker

        class FakeMF:
            def __init__(self):
                self.chkfile = "x"
                self.conv_tol = 1e-6
                self.max_cycle = 50
                self.damp = 0.0
                self.level_shift = 0.0
                self.diis_start_cycle = 1
                self.newton_called = False

            def newton(self):
                self.newton_called = True
                return self

        mf_std, lim_std = quantum_worker._configure_scf(FakeMF(), "standard")
        self.assertEqual((mf_std.max_cycle, lim_std, mf_std.newton_called), (80, 80, False))
        mf_dmp, lim_dmp = quantum_worker._configure_scf(FakeMF(), "damped")
        self.assertEqual((mf_dmp.max_cycle, lim_dmp, mf_dmp.damp, mf_dmp.level_shift), (120, 120, 0.5, 0.2))
        mf_so, lim_so = quantum_worker._configure_scf(FakeMF(), "second_order")
        self.assertEqual((mf_so.max_cycle, lim_so, mf_so.newton_called), (80, 80, True))

        events = []

        def record_phase(step, percent, detail=None):
            events.append((step, percent, detail))

        def fake_popen(cmd, *, cwd, **kwargs):
            folder = Path(cwd)
            (folder / "phase").write_text("scf", encoding="ascii")
            (folder / "telemetry.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"cycle": 1, "max_cycle": 80, "energy": -74.5}),
                        json.dumps({"cycle": 2, "max_cycle": 80, "energy": -74.8, "delta_e": -0.3}),
                        json.dumps({"cycle": 10, "max_cycle": 80, "energy": -74.96, "delta_e": -1e-4}),
                    ]
                )
                + "\n",
                encoding="ascii",
            )
            (folder / "result.json").write_text(
                json.dumps(
                    {
                        "error": "SCF did not converge after 80/80 cycles (E = -74.96000000 Eh, ΔE = -1.00e-04 Eh).",
                        "diagnostics": {
                            "reason": "scf_not_converged",
                            "cycles": 80,
                            "max_cycle": 80,
                            "convergence": "standard",
                            "energy": -74.96,
                            "delta_e": -1e-4,
                        },
                    }
                ),
                encoding="utf-8",
            )

            class FakeProc:
                returncode = 0

                def poll(self):
                    return 0

                def wait(self):
                    return 0

                def kill(self):
                    pass

            return FakeProc()

        with patch.object(quantum, "interpreter", return_value="python"), patch("subprocess.Popen", side_effect=fake_popen):
            with self.assertRaises(quantum.QuantumError) as ctx:
                quantum.run_calculation(WATER, threading.Event(), record_phase)
        self.assertEqual(ctx.exception.diagnostics["reason"], "scf_not_converged")
        self.assertEqual(ctx.exception.diagnostics["cycles"], 80)
        self.assertAlmostEqual(ctx.exception.diagnostics["energy"], -74.96)
        self.assertAlmostEqual(ctx.exception.diagnostics["delta_e"], -1e-4)
        cycle_events = [e for e in events if e[2] is not None]
        self.assertEqual([e[2]["cycle"] for e in cycle_events], [1, 2, 10])
        self.assertTrue(all(26 <= e[1] <= 78 for e in cycle_events))
        self.assertLessEqual(cycle_events[0][1], cycle_events[1][1])
        self.assertLessEqual(cycle_events[1][1], cycle_events[2][1])

    @unittest.skipUnless(os.environ.get("ZAO_CHECK_PYSCF") == "1", "set ZAO_CHECK_PYSCF=1 for live PySCF")
    def test_real_worker_returns_converged_wavefunction_and_esp(self):
        result = quantum.run_calculation({**WATER, "esp": True}, threading.Event(), lambda *_: None)
        self.assertAlmostEqual(result["energy"], -74.96292794775, places=7)
        self.assertIn("[MO]", result["molden"])
        self.assertEqual(result["esp"]["size"], 40)
        self.assertAlmostEqual(sum(x[0] for x in result["charges"]), 0, places=7)
        self.assertEqual(result["model"], "RHF")
        self.assertEqual(result["electrons"], 10)

    def test_pages_bundle_is_allowlisted_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            manifest = package(site)
            self.assertIn("index.html", manifest)
            self.assertNotIn("app.js", manifest)
            self.assertNotIn("studio.js", manifest)
            self.assertEqual(manifest, package(Path(tmp) / "site2"))
            self.assertRaises(ValueError, package, site)
            for path, digest in manifest.items():
                self.assertEqual(hashlib.sha256((site / path).read_bytes()).hexdigest(), digest)
                self.assertNotRegex(path, r"(^|/)(jobs|outputs|models|logs|\.git|\.env)(/|$)")
                if path.endswith(".json"):
                    sample = json.loads((site / path).read_text(encoding="utf-8"))
                    self.assertEqual(sample["geometry"], "Illustrative XYZ / Å")
                    self.assertTrue(sample["converged"])
            self.assertEqual((site / "index.html").read_bytes(), (ROOT / "app/static/wavelens.html").read_bytes())

    @unittest.skipUnless(shutil.which("node"), "Node is required to exercise the browser math modules")
    def test_browser_numerics(self):
        suites = sorted((ROOT / "tests/wavelens").glob("*.test.mjs"))
        self.assertGreaterEqual(len(suites), 2)
        result = subprocess.run(
            ["node", "--test", *map(str, suites)],
            cwd=ROOT,
            timeout=135,
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_frontier_orbital_metrics(self):
        from app import quantum_worker

        # Restricted closed-shell: HOMO = -0.30 Ha, LUMO = +0.10 Ha -> gap = 0.40 Ha
        metrics = quantum_worker._frontier_orbital_metrics(
            [-1.2, -0.30, 0.10, 0.45],
            [2.0, 2.0, 0.0, 0.0],
            spin=0,
        )
        self.assertAlmostEqual(metrics["homo_ev"], -0.30 * quantum_worker.HARTREE_TO_EV, places=6)
        self.assertAlmostEqual(metrics["lumo_ev"], 0.10 * quantum_worker.HARTREE_TO_EV, places=6)
        self.assertAlmostEqual(metrics["gap_ev"], 0.40 * quantum_worker.HARTREE_TO_EV, places=6)

        # Unrestricted open-shell uses alpha channel (index 0)
        uhf = quantum_worker._frontier_orbital_metrics(
            [[-0.40, -0.25, 0.05], [-0.50, -0.20, 0.15]],
            [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            spin=1,
        )
        self.assertAlmostEqual(uhf["homo_ev"], -0.25 * quantum_worker.HARTREE_TO_EV, places=6)
        self.assertAlmostEqual(uhf["lumo_ev"], 0.05 * quantum_worker.HARTREE_TO_EV, places=6)
        self.assertAlmostEqual(uhf["gap_ev"], 0.30 * quantum_worker.HARTREE_TO_EV, places=6)

        # Missing virtual orbitals returns empty dict gracefully
        self.assertEqual(quantum_worker._frontier_orbital_metrics([-0.5], [2.0], spin=0), {})

    @unittest.skipUnless(
        importlib.util.find_spec("fastapi") and importlib.util.find_spec("pydantic"),
        "requires fastapi and pydantic",
    )
    def test_quantum_request_batch_schema(self):
        from app import schemas

        # QuantumRequest accepts optional batch_id / batch_label and preserves defaults
        req_default = schemas.QuantumRequest(**WATER)
        self.assertIsNone(req_default.batch_id)
        self.assertIsNone(req_default.batch_label)
        req_batch = schemas.QuantumRequest(**WATER, batch_id="wl-batch-1", batch_label="HF/sto-3g · 3")
        self.assertEqual(req_batch.batch_id, "wl-batch-1")
        self.assertEqual(req_batch.batch_label, "HF/sto-3g · 3")


@unittest.skipUnless(RUNTIME, "needs the installed ZAO runtime")
class QuantumHttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import httpx

        from app import server

        self.server = server
        self.enterContext(patch.dict(os.environ, {"ZAO_ALLOWED_HOSTS": "", "ZAO_ALLOW_REMOTE_HOST_CONTROL": ""}))
        self.enterContext(patch.object(server, "JOBS_DIR", Path(self.enterContext(tempfile.TemporaryDirectory()))))
        self.enterContext(patch.object(quantum, "interpreter", return_value="python"))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app, client=("127.0.0.1", 41123)), base_url="http://127.0.0.1"
            )
        )

    async def wait_job(self, job, statuses):
        for _ in range(300):
            data = (await self.client.get("/api/jobs/" + job)).json()
            if data["status"] in statuses:
                return data
            await asyncio.sleep(0.02)
        self.fail(f"Job {job} did not enter {statuses}.")

    async def submit(self):
        r = await self.client.post("/api/quantum/calculate", json=WATER)
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()["job_id"]

    async def test_origin_peer_spin_basis_and_missing_engine(self):
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.server.app, client=("192.0.2.5", 99)), base_url="http://127.0.0.1"
        ) as remote:
            self.assertEqual((await remote.post("/api/quantum/calculate", json=WATER)).status_code, 403)
        self.assertEqual(
            (
                await self.client.post("/api/quantum/calculate", json=WATER, headers={"Origin": "https://example.org"})
            ).status_code,
            403,
        )
        for changes in [
            {"multiplicity": 2},
            {"basis": "./custom"},
            {"method": "RHF;run"},
            {"esp": "yes"},
            {"convergence": "invalid_preset"},
        ]:
            r = await self.client.post("/api/quantum/calculate", json=WATER | changes)
            self.assertEqual(r.status_code, 422)
        with patch.object(quantum, "interpreter", return_value=None):
            self.assertFalse((await self.client.get("/api/quantum/status")).json()["configured"])
            self.assertEqual((await self.client.post("/api/quantum/calculate", json=WATER)).status_code, 503)

    async def test_history_round_trip(self):
        result = {"model": "RHF", "energy": -74.96, "molden": "dummy wavefunction"}
        req_payload = {
            **WATER,
            "smiles": "O",
            "geometry": "ETKDGv3 · UFF #1",
            "esp": True,
        }
        with patch.object(quantum, "run_calculation", return_value=result):
            r = await self.client.post("/api/quantum/calculate", json=req_payload)
            self.assertEqual(r.status_code, 202, r.text)
            job = r.json()["job_id"]
            completed = await self.wait_job(job, {"done", "error"})
            self.assertEqual(completed["status"], "done", completed)
            self.assertEqual(completed["progress"]["percent"], 100)
            saved = (await self.client.get(f"/api/history/{job}/result")).json()
            self.assertEqual(saved["kind"], "quantum")
            self.assertEqual(saved["result"], result)
            detail_resp = await self.client.get("/api/history/" + job)
            self.assertNotIn("molden", detail_resp.text)
            detail = detail_resp.json()
            self.assertEqual(
                detail["replay"],
                {
                    "name": req_payload["name"],
                    "smiles": req_payload["smiles"],
                    "geometry": req_payload["geometry"],
                    "atoms": req_payload["atoms"],
                    "charge": req_payload["charge"],
                    "multiplicity": req_payload["multiplicity"],
                    "method": req_payload["method"],
                    "basis": req_payload["basis"],
                    "esp": True,
                },
            )
            slim_records = (await self.client.get("/api/history?include_replay=false&kind=quantum")).json()["records"]
            slim_rec = next(rec for rec in slim_records if rec["job_id"] == job)
            self.assertTrue(slim_rec["has_replay"])
            self.assertNotIn("replay", slim_rec)

    async def test_error_and_cancelled_quantum_jobs_persist_replay(self):
        req_payload = {
            **WATER,
            "name": "FailedWater",
            "smiles": "O",
            "geometry": "Cartesian · Å",
            "method": "B3LYP",
            "basis": "6-31g*",
            "esp": True,
        }
        with patch.object(quantum, "run_calculation", side_effect=quantum.QuantumError("SCF did not converge")):
            r = await self.client.post("/api/quantum/calculate", json=req_payload)
            self.assertEqual(r.status_code, 202, r.text)
            err_job = r.json()["job_id"]
            failed = await self.wait_job(err_job, {"done", "error"})
            self.assertEqual(failed["status"], "error", failed)
            err_detail = (await self.client.get(f"/api/history/{err_job}")).json()
            self.assertEqual(err_detail["replay"]["name"], "FailedWater")
            self.assertEqual(err_detail["replay"]["method"], "B3LYP")
            self.assertEqual(err_detail["replay"]["basis"], "6-31g*")
            self.assertIs(err_detail["replay"]["esp"], True)
            self.assertEqual(err_detail["replay"]["atoms"], req_payload["atoms"])

        def slow(payload, cancelled, phase):
            phase("scf", 25)
            if cancelled.wait(8):
                raise quantum.Cancelled
            raise AssertionError("Worker not stopped")

        with patch.object(quantum, "run_calculation", side_effect=slow):
            r = await self.client.post("/api/quantum/calculate", json=req_payload)
            self.assertEqual(r.status_code, 202, r.text)
            cancel_job = r.json()["job_id"]
            await self.wait_job(cancel_job, {"running"})
            self.assertIn(
                (await self.client.post(f"/api/jobs/{cancel_job}/cancel")).json()["status"],
                {"cancelling", "cancelled"},
            )
            await self.wait_job(cancel_job, {"cancelled"})
            cancel_detail = (await self.client.get(f"/api/history/{cancel_job}")).json()
            self.assertEqual(cancel_detail["replay"]["atoms"], req_payload["atoms"])

        slim_records = (await self.client.get("/api/history?include_replay=false&kind=quantum")).json()["records"]
        by_id = {rec["job_id"]: rec for rec in slim_records}
        self.assertTrue(by_id[err_job]["has_replay"])
        self.assertTrue(by_id[cancel_job]["has_replay"])

    async def test_running_and_queued_cancellation(self):
        def slow(payload, cancelled, phase):
            phase("scf", 25)
            if cancelled.wait(8):
                raise quantum.Cancelled
            raise AssertionError("Worker not stopped")

        with patch.object(quantum, "run_calculation", side_effect=slow) as worker:
            first = await self.submit()
            try:
                await self.wait_job(first, {"running"})
                second = await self.submit()
                self.assertEqual((await self.client.post(f"/api/jobs/{second}/cancel")).json()["status"], "cancelled")
            finally:
                await self.client.post(f"/api/jobs/{first}/cancel")
            for job in (first, second):
                self.assertIsNone((await self.wait_job(job, {"cancelled"}))["result"])
            self.assertLessEqual(worker.call_count, 1)

    async def test_live_scf_logs_history_summary_and_failure_diagnostics(self):
        result = {
            "model": "UKS",
            "method": "PBE0",
            "basis": "6-31g*",
            "electrons": 16,
            "multiplicity": 3,
            "s2": 2.25,
            "energy": -150.16,
            "cycles": 45,
            "max_cycle": 120,
            "convergence": "damped",
            "molden": "dummy wavefunction",
        }

        def fake_run(payload, cancelled, phase):
            phase("scf", 25)
            phase("scf", 30, {"cycle": 1, "max_cycle": 120, "energy": -149.8})
            phase("scf", 42, {"cycle": 2, "max_cycle": 120, "energy": -150.1, "delta_e": -0.3})
            phase("population", 80)
            return result

        with patch.object(quantum, "run_calculation", side_effect=fake_run):
            r = await self.client.post("/api/quantum/calculate", json={**WATER, "convergence": "damped"})
            self.assertEqual(r.status_code, 202, r.text)
            job = r.json()["job_id"]
            completed = await self.wait_job(job, {"done", "error"})
            self.assertEqual(completed["status"], "done", completed)
            logs_joined = "\n".join(completed["logs"])
            self.assertIn("SCF cycle 1/120 · E = -149.80000000 Eh", logs_joined)
            self.assertIn("SCF cycle 2/120 · E = -150.10000000 Eh · ΔE = -3.00e-01 Eh", logs_joined)
            detail = (await self.client.get(f"/api/history/{job}")).json()
            self.assertEqual(detail["summary"]["cycles"], 45)
            self.assertEqual(detail["summary"]["convergence"], "damped")
            self.assertEqual(detail["summary"]["s2_expected"], 2.0)
            self.assertEqual(detail["summary"]["s2_deviation"], 0.25)
            self.assertTrue(detail["summary"]["spin_contaminated"])
            self.assertTrue(detail["summary"]["slow_convergence"])
            self.assertEqual(detail["replay"]["convergence"], "damped")

        diag = {
            "reason": "scf_not_converged",
            "cycles": 80,
            "max_cycle": 80,
            "convergence": "standard",
            "energy": -74.91,
            "delta_e": 1.2e-3,
        }
        with patch.object(
            quantum,
            "run_calculation",
            side_effect=quantum.QuantumError("SCF did not converge after 80/80 cycles.", diagnostics=diag),
        ):
            r = await self.client.post("/api/quantum/calculate", json=WATER)
            self.assertEqual(r.status_code, 202, r.text)
            err_job = r.json()["job_id"]
            failed = await self.wait_job(err_job, {"done", "error"})
            self.assertEqual(failed["status"], "error")
            self.assertEqual(failed["diagnostics"], diag)
