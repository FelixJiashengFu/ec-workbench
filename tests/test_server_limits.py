"""Tests for streaming upload limits, schema list caps, queue 429s, and bounded job retention.

Uses an inline ASGI caller (no httpx required) and stubs heavy ML/chemistry
packages when absent, while skipping automatically if ``fastapi`` or
``python-multipart`` is not installed (e.g., in the dependency-free CI job).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HAS_FASTAPI = all(
    importlib.util.find_spec(m) is not None for m in ("fastapi", "multipart")
)


def _install_minimal_stubs() -> None:
    """Stub heavy third-party packages so app.server can be imported without ML/chem stack."""
    if "app.server" in sys.modules:
        return

    def _ensure_mod(name: str, attrs: dict | None = None) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        return mod

    if importlib.util.find_spec("joblib") is None:
        _ensure_mod("joblib", {"load": lambda *a, **k: None, "dump": lambda *a, **k: None})

    if importlib.util.find_spec("numpy") is None:
        _ensure_mod("numpy", {"ndarray": object, "floating": float, "nan": float("nan")})

    if importlib.util.find_spec("torch") is None:
        _ensure_mod(
            "torch",
            {
                "__version__": "0.0-stub",
                "Tensor": type("Tensor", (), {}),
                "version": types.SimpleNamespace(cuda=None),
                "cuda": types.SimpleNamespace(
                    is_available=lambda: False,
                    reset_peak_memory_stats=lambda: None,
                    max_memory_allocated=lambda: 0,
                    empty_cache=lambda: None,
                ),
                "backends": types.SimpleNamespace(
                    mps=types.SimpleNamespace(is_available=lambda: False)
                ),
            },
        )

    if importlib.util.find_spec("rdkit") is None:
        chem = _ensure_mod("rdkit.Chem", {"MolFromSmiles": lambda s: None})
        _ensure_mod("rdkit.Chem.AllChem")
        _ensure_mod("rdkit.Chem.Descriptors")
        _ensure_mod("rdkit.Chem.rdMolDescriptors")
        draw = _ensure_mod("rdkit.Chem.Draw", {"rdMolDraw2D": types.SimpleNamespace()})
        chem.AllChem = sys.modules["rdkit.Chem.AllChem"]
        chem.Descriptors = sys.modules["rdkit.Chem.Descriptors"]
        chem.rdMolDescriptors = sys.modules["rdkit.Chem.rdMolDescriptors"]
        chem.Draw = draw
        _ensure_mod("rdkit", {"Chem": chem})

    if importlib.util.find_spec("sklearn") is None:
        _ensure_mod("sklearn")
        _ensure_mod(
            "sklearn.metrics",
            {
                "accuracy_score": lambda *a, **k: 0.0,
                "f1_score": lambda *a, **k: 0.0,
                "mean_absolute_error": lambda *a, **k: 0.0,
                "r2_score": lambda *a, **k: 0.0,
                "root_mean_squared_error": lambda *a, **k: 0.0,
            },
        )
        _ensure_mod(
            "sklearn.model_selection",
            {"GroupKFold": object, "GroupShuffleSplit": object},
        )

    if importlib.util.find_spec("zao") is None:
        _ensure_mod(
            "zao",
            {
                "__version__": "0.0-stub",
                "ZAOClassifier": object,
                "ZAORegressor": object,
                "ZAOTransformer": object,
                "scaffold_groups": lambda smiles, **kw: list(range(len(smiles))),
            },
        )
        _ensure_mod("zao.predictors")
        _ensure_mod("zao.predictors.estimator", {"default_features": lambda *a, **k: []})
        _ensure_mod("zao.preprocess")
        _ensure_mod("zao.preprocess.standardize", {"standardize_smiles": lambda s: s})


class _Response:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.content = body

    def json(self):
        return json.loads(self.content.decode("utf-8"))


class _AsgiClient:
    """Tiny ASGI client that drives FastAPI directly without httpx."""

    def __init__(self, app) -> None:
        self._app = app

    async def async_request(
        self,
        method: str,
        path: str,
        *,
        json_body=None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> _Response:
        headers: list[tuple[bytes, bytes]] = [(b"host", b"127.0.0.1:8765")]
        body = b""
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            headers.append((b"content-type", b"application/json"))
            headers.append((b"content-length", str(len(body)).encode("ascii")))
        elif files is not None:
            boundary = "----zaoTestBoundary7MA4YWxkTrZu0gW"
            parts: list[bytes] = []
            for field, (filename, content, content_type) in files.items():
                parts.append(
                    (
                        f"--{boundary}\r\n"
                        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
                        f"Content-Type: {content_type}\r\n\r\n"
                    ).encode("utf-8")
                    + content
                    + b"\r\n"
                )
            parts.append(f"--{boundary}--\r\n".encode("utf-8"))
            body = b"".join(parts)
            headers.append(
                (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii"))
            )
            headers.append((b"content-length", str(len(body)).encode("ascii")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8765),
        }

        status_code = 500
        chunks: list[bytes] = []
        chunk_size = 1024 * 1024
        offset = 0

        async def receive():
            nonlocal offset
            if offset < len(body):
                piece = body[offset : offset + chunk_size]
                offset += len(piece)
                return {
                    "type": "http.request",
                    "body": piece,
                    "more_body": offset < len(body),
                }
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self._app(scope, receive, send)
        return _Response(status_code, b"".join(chunks))

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body=None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> _Response:
        return asyncio.run(self.async_request(method, path, json_body=json_body, files=files))

    async def async_get(self, path: str) -> _Response:
        return await self.async_request("GET", path)

    def get(self, path: str) -> _Response:
        return self.request("GET", path)

    def post(self, path: str, *, json=None, files=None) -> _Response:
        return self.request("POST", path, json_body=json, files=files)


@unittest.skipUnless(HAS_FASTAPI, "needs fastapi and python-multipart")
class ServerLimitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_minimal_stubs()
        from app import server

        cls.server = server
        cls.client = _AsgiClient(server.app)
        cls.tmp = tempfile.TemporaryDirectory(prefix="zao-limits-")
        cls._orig_dirs = (server.OUTPUTS_DIR, server.MODELS_DIR, server.JOBS_DIR)
        server.OUTPUTS_DIR = Path(cls.tmp.name) / "outputs"
        server.MODELS_DIR = Path(cls.tmp.name) / "models"
        server.JOBS_DIR = Path(cls.tmp.name) / "jobs"
        for d in (server.OUTPUTS_DIR, server.MODELS_DIR, server.JOBS_DIR):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.server.OUTPUTS_DIR, cls.server.MODELS_DIR, cls.server.JOBS_DIR = cls._orig_dirs
        cls.tmp.cleanup()

    def setUp(self):
        with self.server._jobs_lock:
            self.server._jobs.clear()
            self.server._cancel_events.clear()
        self.server.invalidate_egmof_environment_cache()

    def tearDown(self):
        self.server.invalidate_egmof_environment_cache()

    # -- Requirement 1: streaming upload limits -----------------------------

    def test_read_upload_limited_stops_reading_early(self):
        """Streaming helper must raise 413 without reading the rest of the stream."""
        from fastapi import HTTPException

        class _CountingUpload:
            def __init__(self, total_chunks: int, chunk_bytes: int) -> None:
                self.remaining = total_chunks
                self.chunk_bytes = chunk_bytes
                self.reads = 0

            async def read(self, size: int = -1) -> bytes:
                self.reads += 1
                if self.remaining <= 0:
                    return b""
                self.remaining -= 1
                n = self.chunk_bytes if size < 0 else min(size, self.chunk_bytes)
                return b"x" * n

        fake = _CountingUpload(total_chunks=100, chunk_bytes=1024)
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(self.server._read_upload_limited(fake, max_bytes=2048, chunk_size=1024))
        self.assertEqual(ctx.exception.status_code, 413)
        # Should stop right after exceeding 2048 bytes (3 reads), nowhere near 100.
        self.assertLessEqual(fake.reads, 3)

    def test_oversized_csv_uploads_return_413(self):
        pad = "A" * 90_000
        csv_bytes = (
            "\n".join(["name,smiles,pad"] + [f"Mol_{i},C,{pad}" for i in range(600)]) + "\n"
        ).encode("utf-8")
        resp = self.client.post(
            "/api/parse-csv", files={"file": ("large.csv", csv_bytes, "text/csv")}
        )
        self.assertEqual(resp.status_code, 413)

        mof_bytes = (
            "\n".join(["filename,wmse,pred_value,pad"] + [f"pcu+N1+L{i},0.1,25.0,{pad}" for i in range(600)])
            + "\n"
        ).encode("utf-8")
        resp_mof = self.client.post(
            "/api/egmof/parse-mof-csv", files={"file": ("large_mof.csv", mof_bytes, "text/csv")}
        )
        self.assertEqual(resp_mof.status_code, 413)

    def test_valid_csv_uploads_within_limit_succeed(self):
        csv_bytes = b"name,smiles\nMethane,C\nEthanol,CCO\n"
        resp = self.client.post(
            "/api/parse-csv", files={"file": ("small.csv", csv_bytes, "text/csv")}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["row_count"], 2)

        mof_bytes = b"filename,wmse,pred_value\npcu+N1+L1,0.1,25.0\n"
        resp_mof = self.client.post(
            "/api/egmof/parse-mof-csv", files={"file": ("small_mof.csv", mof_bytes, "text/csv")}
        )
        self.assertEqual(resp_mof.status_code, 200)
        self.assertEqual(resp_mof.json()["row_count"], 1)

    def test_csv_import_preserves_quoted_cells_and_smi_titles(self):
        csv_bytes = '\ufeff name , smiles \r\n"Sample, A",C\r\n"Line\r\nBreak",CC\r\n'.encode("utf-8")
        result = self.client.post(
            "/api/parse-csv", files={"file": ("quoted.csv", csv_bytes, "text/csv")}
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["rows"], [
            {"name": "Sample, A", "smiles": "C"},
            {"name": "Line\r\nBreak", "smiles": "CC"},
        ])
        result = self.client.post(
            "/api/parse-csv", files={"file": ("names.smi", b"C  Sample with spaces\n", "text/plain")}
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["rows"], [{"name": "Sample with spaces", "smiles": "C"}])

    def test_csv_import_reports_ambiguous_or_malformed_input(self):
        for source in (b"name,name\nA,C\n", b"name,\nA,C\n", b"name,smiles\nA,C,extra\n", b'name,smiles\n"A,C\n'):
            with self.subTest(source=source):
                response = self.client.post(
                    "/api/parse-csv", files={"file": ("bad.csv", source, "text/csv")}
                )
                self.assertEqual(response.status_code, 400)

    def test_csv_parsing_offloads_to_worker_thread_and_keeps_event_loop_responsive(self):
        """Both CSV upload endpoints must run parsing off the event loop so /api/health and timers stay responsive."""
        n_rows = 5_000
        mol_csv = (
            "\n".join(
                ["name,smiles,tag,logS,active"]
                + [f"Mol_{i},CCO,grp_{i % 50},{-1.5 - (i % 100) * 0.01:.3f},{i % 2}" for i in range(n_rows)]
            )
            + "\n"
        ).encode("utf-8")
        mof_csv = (
            "\n".join(
                ["filename,wmse,pred_value"]
                + [f"pcu+N{i % 20}+L{i},0.123,{25.0 + (i % 50) * 0.1:.2f}" for i in range(n_rows)]
            )
            + "\n"
        ).encode("utf-8")

        class _AsyncUpload:
            def __init__(self, data: bytes, filename: str) -> None:
                self._data = data
                self._pos = 0
                self.filename = filename

            async def read(self, size: int = -1) -> bytes:
                if self._pos >= len(self._data):
                    return b""
                chunk = self._data[self._pos :] if size < 0 else self._data[self._pos : self._pos + size]
                self._pos += len(chunk)
                await asyncio.sleep(0)
                return chunk

        orig_parse_csv = self.server._parse_csv_payload
        orig_parse_mof = self.server._parse_egmof_csv_payload
        loop_thread_id: int | None = None
        worker_threads: dict[str, int] = {}

        def _spy_parse_csv(raw_bytes: bytes, filename: str):
            worker_threads["csv"] = threading.get_ident()
            return orig_parse_csv(raw_bytes, filename)

        def _spy_parse_mof(raw_bytes: bytes):
            worker_threads["mof"] = threading.get_ident()
            return orig_parse_mof(raw_bytes)

        async def _run_concurrent(parse_coro):
            nonlocal loop_thread_id
            loop_thread_id = threading.get_ident()
            ticks = 0
            health_codes: list[int] = []
            telemetry_codes: list[int] = []
            done = False

            async def _heartbeat():
                nonlocal ticks
                while not done:
                    await asyncio.sleep(0.005)
                    ticks += 1

            async def _probe_health():
                await asyncio.sleep(0)
                resp = await self.client.async_get("/api/health")
                health_codes.append(resp.status_code)

            async def _probe_telemetry():
                await asyncio.sleep(0)
                resp = await self.client.async_get("/api/system/telemetry")
                telemetry_codes.append(resp.status_code)

            hb_task = asyncio.create_task(_heartbeat())
            health_task = asyncio.create_task(_probe_health())
            telemetry_task = asyncio.create_task(_probe_telemetry())
            result = await parse_coro
            done = True
            await asyncio.gather(hb_task, health_task, telemetry_task)
            return result, ticks, health_codes, telemetry_codes

        with (
            mock.patch.object(self.server, "_parse_csv_payload", side_effect=_spy_parse_csv),
            mock.patch.object(self.server, "_parse_egmof_csv_payload", side_effect=_spy_parse_mof),
            mock.patch.object(self.server, "get_gpu_info", return_value={"available": False}),
            mock.patch.object(self.server, "get_ram_info", return_value={"total_gb": 16.0, "avail_gb": 8.0}),
        ):
            csv_res, csv_ticks, csv_health, csv_telemetry = asyncio.run(
                _run_concurrent(self.server.parse_csv(_AsyncUpload(mol_csv, "bulk.csv")))
            )
            self.assertEqual(csv_res["row_count"], n_rows)
            self.assertEqual(csv_health, [200])
            self.assertEqual(csv_telemetry, [200])
            self.assertGreaterEqual(csv_ticks, 1)
            self.assertIn("csv", worker_threads)
            self.assertNotEqual(worker_threads["csv"], loop_thread_id)

            mof_res, mof_ticks, mof_health, mof_telemetry = asyncio.run(
                _run_concurrent(self.server.egmof_parse_mof_csv(_AsyncUpload(mof_csv, "bulk_mof.csv")))
            )
            self.assertEqual(mof_res["row_count"], n_rows)
            self.assertEqual(mof_health, [200])
            self.assertEqual(mof_telemetry, [200])
            self.assertGreaterEqual(mof_ticks, 1)
            self.assertIn("mof", worker_threads)
            self.assertNotEqual(worker_threads["mof"], loop_thread_id)

    def test_egmof_parse_mof_csv_rejects_rows_over_max_egmof_mofs(self):
        limit = 10
        with mock.patch.object(self.server, "MAX_EGMOF_MOFS", limit):
            ok_csv = (
                "filename,wmse,pred_value\n"
                + "\n".join(f"pcu+N101+E{i},0.1,25.0" for i in range(limit))
                + "\n"
            ).encode("utf-8")
            resp_ok = self.client.post(
                "/api/egmof/parse-mof-csv", files={"file": ("ok_mof.csv", ok_csv, "text/csv")}
            )
            self.assertEqual(resp_ok.status_code, 200)
            self.assertEqual(resp_ok.json()["row_count"], limit)

            too_many_csv = (
                "filename,wmse,pred_value\n"
                + "\n".join(f"pcu+N101+E{i},0.1,25.0" for i in range(limit + 1))
                + "\n"
            ).encode("utf-8")
            resp_err = self.client.post(
                "/api/egmof/parse-mof-csv", files={"file": ("too_many.csv", too_many_csv, "text/csv")}
            )
            self.assertEqual(resp_err.status_code, 400)
            self.assertIn(str(limit), resp_err.json()["detail"])

    def test_inspect_single_molecule_render_svg_false_skips_mol_to_svg(self):
        fake_mol = types.SimpleNamespace(GetNumAtoms=lambda: 12)
        with (
            mock.patch.object(self.server.Chem, "MolFromSmiles", return_value=fake_mol),
            mock.patch.object(self.server.Chem, "AddHs", return_value=fake_mol, create=True),
            mock.patch.object(self.server.Descriptors, "MolWt", return_value=250.0, create=True),
            mock.patch.object(
                self.server.rdMolDescriptors, "CalcMolFormula", return_value="C10H12O2", create=True
            ),
            mock.patch.object(self.server, "standardize_smiles", return_value="CCO"),
            mock.patch.object(
                self.server.AllChem, "MMFFGetMoleculeProperties", return_value=object(), create=True
            ),
            mock.patch.object(self.server, "mol_to_svg", return_value="<svg/>") as spy_svg,
        ):
            without_svg = self.server.inspect_single_molecule("CCO", "Ethanol", render_svg=False)
            self.assertTrue(without_svg["eligible"])
            self.assertIsNone(without_svg["svg"])
            self.assertEqual(without_svg["mw"], 250.0)
            self.assertEqual(spy_svg.call_count, 0)

            with_svg = self.server.inspect_single_molecule("CCO", "Ethanol", render_svg=True)
            self.assertTrue(with_svg["eligible"])
            self.assertEqual(with_svg["svg"], "<svg/>")
            self.assertEqual(spy_svg.call_count, 1)

    def test_egmof_extract_linkers_passes_max_svg_render(self):
        captured: dict[str, object] = {}

        def _fake_extract(mofs, **kwargs):
            captured.update(kwargs)
            return {
                "capping_mode": kwargs.get("capping_mode", "auto"),
                "deduplicate": kwargs.get("deduplicate", True),
                "summary": {
                    "total_mofs": len(mofs),
                    "unique_linkers": 0,
                    "known_linkers": 0,
                    "novel_linkers": 0,
                    "zao_eligible_count": 0,
                    "low_confidence_count": 0,
                    "error_count": 0,
                },
                "mofs": [],
                "linkers": [],
                "errors": [],
            }

        with mock.patch.object(self.server, "extract_organic_linkers", side_effect=_fake_extract):
            resp = self.client.post(
                "/api/egmof/extract-linkers",
                json={"mofs": ["pcu+N101+E1"], "save_csv": False},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured.get("max_svg_render"), self.server.MAX_EGMOF_SVG_RENDER)
        self.assertIs(captured.get("inspect_fn"), self.server.inspect_single_molecule)

    # -- Requirement 2: schema list caps ------------------------------------

    def test_oversized_request_lists_return_422(self):
        too_many = ["C"] * (self.server.MAX_SMILES_PER_REQUEST + 1)
        ok_one = ["C"]

        # smiles > max_length on all 5 endpoints
        self.assertEqual(self.client.post("/api/inspect", json={"smiles": too_many}).status_code, 422)
        self.assertEqual(self.client.post("/api/encode", json={"smiles": too_many}).status_code, 422)
        self.assertEqual(
            self.client.post("/api/train", json={"smiles": too_many, "y": [1.0]}).status_code, 422
        )
        self.assertEqual(
            self.client.post("/api/predict", json={"model_name": "m", "smiles": too_many}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/scaffold", json={"smiles": ["C"] * 10_000, "n_splits": 2}).status_code,
            422,
        )

        # names / y > max_length
        self.assertEqual(
            self.client.post("/api/inspect", json={"smiles": ok_one, "names": too_many}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/encode", json={"smiles": ok_one, "names": too_many}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/train", json={"smiles": ok_one, "y": too_many}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/predict", json={"model_name": "m", "smiles": ok_one, "names": too_many}
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/scaffold", json={"smiles": ok_one, "names": too_many}).status_code,
            422,
        )

    # -- Requirement 3: bounded queue & 429 before thread spawn -------------

    def test_queue_full_returns_429_without_spawning_thread(self):
        from app.jobqueue import FifoJobLock

        tiny_lock = FifoJobLock(max_queue_size=2)
        t1 = tiny_lock.submit("hold1", "encode")
        t2 = tiny_lock.submit("hold2", "encode")
        with self.server._jobs_lock:
            self.server._jobs["hold1"] = {"job_id": "hold1", "kind": "encode", "status": "running", "logs": [], "result": None, "error": None}
            self.server._jobs["hold2"] = {"job_id": "hold2", "kind": "encode", "status": "queued", "logs": [], "result": None, "error": None}

        fake_model = self.server.MODELS_DIR / "demo.joblib"
        fake_model.write_bytes(b"stub")
        fake_lib = {
            "names": ["A", "B"],
            "smiles": ["C", "CC"],
            "valid_idx": [0, 1],
            "unit": None,
        }
        fake_egmof_env = {
            "binary_found": True,
            "binary_path": "/bin/true",
            "models_ready": True,
            "models_dir": "/tmp",
            "missing_model_files": [],
            "cif_builder_ready": True,
            "egmof_python_bin": "/bin/true",
            "egmof_repo_dir": "/tmp",
        }

        try:
            with (
                mock.patch.object(self.server, "_job_lock", tiny_lock),
                mock.patch.object(self.server, "get_library_index", return_value=fake_lib),
                mock.patch.object(self.server, "get_library", side_effect=AssertionError("get_library called on 429")),
                mock.patch.object(self.server, "detect_egmof_environment", return_value=fake_egmof_env),
                mock.patch.object(
                    self.server,
                    "inspect_single_molecule",
                    return_value={"eligible": True, "reason": "可编码", "canonical_smiles": "C", "svg": None},
                ),
                # AnyIO needs its own threads to dispatch synchronous request handlers.
                mock.patch.object(self.server, "_start_job_worker", side_effect=AssertionError("Job started on 429")),
            ):
                # 1. /api/encode
                self.assertEqual(
                    self.client.post("/api/encode", json={"smiles": ["C"]}).status_code, 429
                )
                # Two distinct scaffolds must pass validation before queue admission.
                self.assertEqual(
                    self.client.post(
                        "/api/train", json={"smiles": ["c1ccccc1", "C1CCCC1"], "y": [1.0, 2.0], "cv": 2}
                    ).status_code,
                    429,
                )
                # 3. /api/predict
                self.assertEqual(
                    self.client.post(
                        "/api/predict", json={"model_name": "demo", "smiles": ["C"]}
                    ).status_code,
                    429,
                )
                # 4a. /api/search (new molecule -> _job_lock)
                self.assertEqual(
                    self.client.post(
                        "/api/search", json={"library": "demo", "query_smiles": "C"}
                    ).status_code,
                    429,
                )
                # 4b. /api/search (in-library -> background cap)
                self.assertEqual(
                    self.client.post(
                        "/api/search", json={"library": "demo", "query_index": 0}
                    ).status_code,
                    429,
                )
                # 5. /api/cluster (background cap)
                self.assertEqual(
                    self.client.post("/api/cluster", json={"library": "demo", "k": 2}).status_code,
                    429,
                )
                # 6. /api/egmof/generate
                self.assertEqual(
                    self.client.post("/api/egmof/generate", json={"num_samples": 1}).status_code,
                    429,
                )
                # 7. /api/egmof/build-cif
                self.assertEqual(
                    self.client.post(
                        "/api/egmof/build-cif", json={"mof_names": ["pcu+N1+L1"]}
                    ).status_code,
                    429,
                )

                # Rejected requests must not leak into _jobs or _cancel_events
                with self.server._jobs_lock:
                    self.assertEqual(set(self.server._jobs.keys()), {"hold1", "hold2"})
                    self.assertEqual(self.server._cancel_events, {})
        finally:
            tiny_lock.drop(t1)
            tiny_lock.drop(t2)

    def test_queue_capacity_and_snapshot_include_background_jobs(self):
        from app.jobqueue import FifoJobLock
        from fastapi import HTTPException

        srv = self.server
        with mock.patch.object(srv, "_job_lock", FifoJobLock(max_queue_size=2)):
            background_id, _, _ = srv._register_cancellable_job("cluster", queue=False)
            fifo_id, _, _ = srv._register_cancellable_job("encode")
            snapshot = srv.get_queue()
            self.assertEqual((snapshot["total"], snapshot["active_total"], snapshot["capacity"]), (1, 2, 2))
            self.assertEqual([item["job_id"] for item in snapshot["queued"]], [fifo_id])
            self.assertEqual([item["job_id"] for item in snapshot["background"]], [background_id])
            self.assertTrue(snapshot["background"][0]["cancellable"])
            self.assertIsNone(snapshot["background"][0]["queue_position"])
            with self.assertRaises(HTTPException) as full:
                srv._register_cancellable_job("predict")
            self.assertEqual(full.exception.status_code, 429)
            srv.cancel_job(background_id)
            self.assertEqual(srv.get_queue()["active_total"], 1)
            second_id, _, _ = srv._register_cancellable_job("predict")
            srv.cancel_job(second_id)
            srv.cancel_job(fifo_id)
            self.assertEqual(srv.get_queue()["active_total"], 0)

    def test_worker_start_failure_reclaims_queue_capacity(self):
        from app.jobqueue import FifoJobLock
        from fastapi import HTTPException

        srv = self.server
        with mock.patch.object(srv, "_job_lock", FifoJobLock(max_queue_size=1)):
            with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("thread unavailable")):
                with self.assertRaises(HTTPException) as failure:
                    srv.start_encode(srv.EncodeRequest(smiles=["C"]))
                self.assertEqual(failure.exception.status_code, 503)
            self.assertEqual(srv.get_queue()["total"], 0)
            self.assertEqual(srv.get_queue()["active_total"], 0)
            self.assertFalse(srv._cancel_events)

    def test_open_folder_reports_native_launcher_failure(self):
        from fastapi import HTTPException

        srv = self.server
        with mock.patch.object(srv, "IS_WINDOWS", False):
            with mock.patch.object(srv.subprocess, "run", side_effect=FileNotFoundError):
                with self.assertRaises(HTTPException) as failure:
                    srv.open_folder(srv.OpenFolderRequest())
        self.assertEqual(failure.exception.status_code, 503)
        self.assertIn(str(srv.OUTPUTS_DIR), failure.exception.detail)

    # -- Requirements 4 & 5: bounded _jobs retention & _cancel_events cleanup

    def test_finished_jobs_evict_oldest_preserve_active_and_clean_cancel_events(self):
        with mock.patch.object(self.server, "MAX_RETAINED_JOBS", 3):
            # Create one active running job and one active queued job (must never be evicted)
            running_id, _ = self.server._new_cancellable_job("egmof_generate")
            self.server._set_job_running(running_id)
            queued_id = self.server._create_job("encode")

            finished_ids: list[str] = []
            for i, status in enumerate(("done", "error", "cancelled", "done", "error")):
                jid, _ = self.server._new_cancellable_job("egmof_generate")
                self.assertIn(jid, self.server._cancel_events)
                if status == "cancelled":
                    self.server._mark_job_cancelled(jid)
                elif status == "done":
                    self.server._finish_job(jid, "done", result={"i": i})
                else:
                    self.server._finish_job(jid, "error", error=f"err-{i}")
                # Cancel event must be cleaned up immediately on finish
                self.assertNotIn(jid, self.server._cancel_events)
                finished_ids.append(jid)

            # Oldest 2 finished jobs must be evicted -> GET /api/jobs/{id} returns 404
            for evicted in finished_ids[:2]:
                self.assertEqual(self.client.get(f"/api/jobs/{evicted}").status_code, 404)

            # Newest 3 finished jobs remain accessible -> HTTP 200
            for kept in finished_ids[2:]:
                self.assertEqual(self.client.get(f"/api/jobs/{kept}").status_code, 200)

            # Active running & queued jobs were never evicted
            self.assertEqual(self.client.get(f"/api/jobs/{running_id}").status_code, 200)
            self.assertEqual(self.client.get(f"/api/jobs/{queued_id}").status_code, 200)
            # Active cancellable job still has its cancel event; finished ones do not
            self.assertEqual(set(self.server._cancel_events.keys()), {running_id})

    def test_preflight_decoupled_indices_and_scaffolds(self):
        from app import advisor

        smiles = ["BAD", "A.Cl", "A.Na", "B", "C"]
        scaffold_calls: list[str] = []

        def fake_inspect(smi: str):
            if smi == "BAD":
                return False, "invalid_smiles", None
            return True, "ok", smi.split(".")[0]

        def spy_scaffolds(parents, kind):
            scaffold_calls.append(kind)
            return [f"{kind}_{p}" for p in parents]

        with (
            mock.patch.object(advisor, "inspect_smiles_eligibility", side_effect=fake_inspect),
            mock.patch.object(advisor, "_default_scaffold_groups", side_effect=spy_scaffolds),
        ):
            # 1. Encode / Scaffold Clean: indices only, no scaffolds, no group arrays
            resp_clean = self.client.post(
                "/api/preflight",
                json={
                    "smiles": smiles,
                    "include_indices": True,
                    "include_groups": False,
                    "scaffolds": [],
                    "full_audit": True,
                },
            )
            self.assertEqual(resp_clean.status_code, 200)
            body_clean = resp_clean.json()
            self.assertEqual(scaffold_calls, [])
            self.assertEqual(body_clean["ineligible_indices"], [0])
            self.assertEqual(body_clean["dedup_indices"], [1, 3, 4])
            for omitted in ("dedup_parents", "gen_groups", "mur_groups"):
                self.assertNotIn(omitted, body_clean)

            # 2. Train Clean: indices + generic scaffolds only, no Murcko, no group arrays
            resp_train = self.client.post(
                "/api/preflight",
                json={
                    "smiles": smiles,
                    "include_indices": True,
                    "include_groups": False,
                    "scaffolds": ["generic"],
                    "full_audit": True,
                },
            )
            self.assertEqual(resp_train.status_code, 200)
            body_train = resp_train.json()
            self.assertEqual(scaffold_calls, ["generic"])
            self.assertEqual(body_train["generic_scaffolds"], 3)
            self.assertEqual(body_train["murcko_scaffolds"], 0)
            for omitted in ("dedup_parents", "gen_groups", "mur_groups"):
                self.assertNotIn(omitted, body_train)

            # 3. Default include_groups=True preserves full backward-compatible schema
            scaffold_calls.clear()
            resp_default = self.client.post(
                "/api/preflight",
                json={"smiles": smiles, "include_groups": True, "full_audit": True},
            )
            self.assertEqual(resp_default.status_code, 200)
            body_default = resp_default.json()
            self.assertEqual(scaffold_calls, ["generic", "murcko"])
            for present in ("dedup_indices", "ineligible_indices", "dedup_parents", "gen_groups", "mur_groups"):
                self.assertIn(present, body_default)

            # 4. Invalid scaffold kind is rejected by request schema
            resp_bad = self.client.post(
                "/api/preflight",
                json={"smiles": smiles, "scaffolds": ["unknown"]},
            )
            self.assertEqual(resp_bad.status_code, 422)
    # -- Requirement 7: training scoring compatibility validation

    def test_train_rejects_incompatible_scoring_with_400_without_queuing(self):
        srv = self.server
        base_payload = {
            "smiles": ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CCOC"],
            "y": [1, 0, 1, 0, 1],
            "cv": 2,
            "n_trials": 5,
        }
        invalid_cases = [
            ("classification", "r2"),
            ("classification", "neg_root_mean_squared_error"),
            ("regression", "roc_auc"),
            ("regression", "average_precision"),
            ("regression", "f1_macro"),
            ("regression", "nonexistent_metric"),
            ("classification", "nonexistent_metric"),
        ]
        with mock.patch.object(srv, "_start_job_worker") as start_worker:
            for task_type, scoring in invalid_cases:
                resp = self.client.post(
                    "/api/train",
                    json={**base_payload, "task_type": task_type, "scoring": scoring},
                )
                self.assertEqual(
                    resp.status_code,
                    400,
                    f"expected 400 for task_type={task_type!r}, scoring={scoring!r}, got {resp.status_code}: {resp.json()!r}",
                )
            start_worker.assert_not_called()
            self.assertEqual(srv.get_queue()["active_total"], 0)
            self.assertEqual(len(srv._jobs), 0)

    def test_train_accepts_compatible_and_auto_scoring(self):
        srv = self.server
        self.assertIsNone(srv.validate_train_scoring("regression", None))
        self.assertIsNone(srv.validate_train_scoring("regression", "auto"))
        self.assertIsNone(srv.validate_train_scoring("classification", "auto"))
        self.assertEqual(srv.validate_train_scoring("regression", " r2 "), "r2")
        self.assertEqual(
            srv.validate_train_scoring("regression", "neg_root_mean_squared_error"),
            "neg_root_mean_squared_error",
        )
        self.assertEqual(srv.validate_train_scoring("classification", "roc_auc"), "roc_auc")
        self.assertEqual(
            srv.validate_train_scoring("classification", "average_precision"),
            "average_precision",
        )
        self.assertEqual(srv.validate_train_scoring("classification", "f1_macro"), "f1_macro")

    def test_compute_training_domain_meta_no_add_hs_dedup_and_parity(self):
        srv = self.server
        Chem = srv.Chem
        Descriptors = srv.Descriptors

        batch = [
            "CCO",
            " c1ccccc1 ",
            "CCO",
            "CC(=O)Oc1ccccc1C(=O)O",
            "[H]C([H])([H])O",
            "c1cc[nH+]cc1.[Cl-]",
            "c1ccccc1",
            "",
            "NOT_A_VALID_SMILES",
            "NOT_A_VALID_SMILES",
        ]
        groups = ["", "C1CCCCC1", "", "C1CCCCC1", "", "C1CCCCC1", "C1CCCCC1", "", "", ""]

        # Compute baseline reference with Chem.AddHs before patching.
        ref_mws = []
        ref_max_atoms = None
        for raw in batch:
            smi = raw.strip()
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            ref_mws.append(float(Descriptors.MolWt(mol)))
            n_atoms = int(Chem.AddHs(mol).GetNumAtoms())
            if ref_max_atoms is None or n_atoms > ref_max_atoms:
                ref_max_atoms = n_atoms

        orig_mol_from_smiles = Chem.MolFromSmiles
        mol_calls = 0

        def counting_mol(*args, **kwargs):
            nonlocal mol_calls
            mol_calls += 1
            return orig_mol_from_smiles(*args, **kwargs)

        with (
            mock.patch.object(Chem, "MolFromSmiles", side_effect=counting_mol),
            mock.patch.object(Chem, "AddHs", side_effect=AssertionError("Chem.AddHs must not be called")),
        ):
            meta = srv._compute_training_domain_meta(batch, groups, scoring="r2")

        # 6 unique non-empty SMILES (including the single invalid SMILES parsed once).
        self.assertEqual(mol_calls, 6)
        self.assertEqual(meta["atom_count_max"], ref_max_atoms)
        self.assertEqual(meta["mw_min"], round(min(ref_mws), 1))
        self.assertEqual(meta["mw_max"], round(max(ref_mws), 1))
        self.assertEqual(meta["scoring"], "r2")
        self.assertEqual(meta["generic_scaffold_count"], 1)
        self.assertEqual(meta["training_scaffolds"], ["C1CCCCC1"])


if __name__ == "__main__":
    unittest.main()
