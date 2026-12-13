"""Runtime-safety tests for app/egmof_bridge.py: subprocess deadlines, cancellation, config validation.

Stdlib only; child processes are the current Python interpreter, so this runs on Linux, macOS and Windows CI.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import egmof_bridge as eb  # noqa: E402
from app import local_guard as lg  # noqa: E402

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


def _make_valid_repo_dir(base: Path) -> Path:
    repo = base / "EGMOF"
    builder = repo / "src" / "egmof" / "builder" / "build_MOFs.py"
    builder.parent.mkdir(parents=True, exist_ok=True)
    builder.write_text("# stub builder\n", encoding="utf-8")
    return repo


def _make_valid_models_dir(base: Path) -> Path:
    models = base / "models"
    models.mkdir(parents=True, exist_ok=True)
    for fname in eb.REQUIRED_ONNX_FILES:
        (models / fname).write_text("stub", encoding="utf-8")
    return models


def _make_executable(path: Path, content: str = "#!/bin/sh\necho egmof-rs 1.0.0\n") -> Path:
    path.write_text(content, encoding="utf-8")
    if os.name != "nt":
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def py_cmd(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class StreamingProcessTests(unittest.TestCase):
    def test_streams_lines_and_returns_exit_code(self):
        lines: list[str] = []
        rc = eb.run_streaming_process(
            py_cmd("import sys; print('a'); print('b', file=sys.stderr); sys.exit(3)"),
            timeout_sec=30,
            on_line=lines.append,
        )
        self.assertEqual(rc, 3)
        self.assertEqual(sorted(lines), ["a", "b"])

    def test_timeout_kills_silent_hang(self):
        """The old code only enforced its timeout after stdout closed, i.e. never for a hung child."""
        import time

        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            eb.run_streaming_process(py_cmd("import time; time.sleep(60)"), timeout_sec=1, poll_interval=0.05)
        self.assertLess(time.monotonic() - t0, 20)

    def test_cancel_event_kills_process(self):
        import threading
        import time

        event = threading.Event()
        threading.Timer(0.5, event.set).start()
        t0 = time.monotonic()
        with self.assertRaises(eb.ProcessCancelled):
            eb.run_streaming_process(
                py_cmd("import time; time.sleep(60)"), timeout_sec=60, cancel_event=event, poll_interval=0.05
            )
        self.assertLess(time.monotonic() - t0, 20)

    def test_grandchild_holding_pipe_does_not_block(self):
        import time

        code = (
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print('parent done')"
        )
        lines: list[str] = []
        t0 = time.monotonic()
        rc = eb.run_streaming_process(py_cmd(code), timeout_sec=30, on_line=lines.append)
        self.assertEqual(rc, 0)
        self.assertIn("parent done", lines)
        self.assertLess(time.monotonic() - t0, 15)

    def test_no_unbounded_stdout_loops_left(self):
        server = (ROOT / "app" / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("for line in proc.stdout", server)
        for rel in ("app/server.py", "app/egmof_bridge.py"):
            self.assertNotIn("proc.wait(timeout=600)", (ROOT / rel).read_text(encoding="utf-8"), rel)


class ConfigValidationTests(unittest.TestCase):
    def test_empty_values_mean_auto_detect(self):
        self.assertEqual(eb.validate_egmof_config({k: "" for k in eb.CONFIG_KEYS}), {})

    def test_rejects_missing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "nope")
            errors = eb.validate_egmof_config(
                {"egmof_rs_bin": missing, "models_dir": missing, "egmof_repo_dir": missing, "egmof_python_bin": missing}
            )
            self.assertEqual(set(errors), set(eb.CONFIG_KEYS))

    def test_accepts_real_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe_name = "egmof-rs.exe" if os.name == "nt" else "egmof-rs"
            egmof_bin = _make_executable(root / exe_name)
            models_dir = _make_valid_models_dir(root)
            repo_dir = _make_valid_repo_dir(root)
            errors = eb.validate_egmof_config(
                {
                    "egmof_rs_bin": str(egmof_bin),
                    "egmof_python_bin": sys.executable,
                    "models_dir": str(models_dir),
                    "egmof_repo_dir": str(repo_dir),
                }
            )
            self.assertEqual(errors, {})

    def test_rejects_nul_and_non_string(self):
        errors = eb.validate_egmof_config({"models_dir": "a\x00b", "egmof_rs_bin": 42})
        self.assertIn("models_dir", errors)
        self.assertIn("egmof_rs_bin", errors)

    @unittest.skipIf(os.name == "nt", "POSIX execute bit")
    def test_rejects_non_executable_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "egmof-rs"
            plain.write_text("not a program", encoding="utf-8")
            errors = eb.validate_egmof_config({"egmof_rs_bin": str(plain)})
            self.assertIn("可执行权限", errors.get("egmof_rs_bin", ""))
            # Must not leak resolved filesystem paths
            self.assertNotIn(str(plain.resolve()), errors.get("egmof_rs_bin", ""))

    def test_rejects_disallowed_binary_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = _make_executable(Path(tmp) / "echo")
            target = "/bin/echo" if (os.name != "nt" and Path("/bin/echo").is_file()) else str(fake)
            errors = eb.validate_egmof_config({"egmof_rs_bin": target, "egmof_python_bin": target})
            self.assertIn("egmof_rs_bin", errors)
            self.assertIn("egmof_python_bin", errors)
            self.assertNotIn(target, errors["egmof_rs_bin"])
            self.assertNotIn(target, errors["egmof_python_bin"])

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_rejects_symlink_to_disallowed_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disallowed = Path("/bin/echo") if Path("/bin/echo").is_file() else _make_executable(root / "evil")
            rs_link = root / "egmof-rs"
            py_link = root / "python3"
            rs_link.symlink_to(disallowed)
            py_link.symlink_to(disallowed)
            errors = eb.validate_egmof_config({"egmof_rs_bin": str(rs_link), "egmof_python_bin": str(py_link)})
            self.assertIn("egmof_rs_bin", errors)
            self.assertIn("egmof_python_bin", errors)
            resolved_target = str(disallowed.resolve())
            self.assertNotIn(resolved_target, errors["egmof_rs_bin"])
            self.assertNotIn(resolved_target, errors["egmof_python_bin"])

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_rejects_disallowed_symlink_name_to_allowed_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_bin = _make_executable(root / "egmof-rs")
            bad_name = root / "not-egmof"
            bad_name.symlink_to(real_bin)
            errors = eb.validate_egmof_config({"egmof_rs_bin": str(bad_name)})
            self.assertIn("egmof_rs_bin", errors)

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_accepts_venv_symlink_to_versioned_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            versioned = _make_executable(root / "python3.12")
            venv_py = root / "python"
            venv_py.symlink_to(versioned)
            errors = eb.validate_egmof_config({"egmof_python_bin": str(venv_py)})
            self.assertEqual(errors, {})

    def test_rejects_directories_missing_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            errors = eb.validate_egmof_config({"egmof_repo_dir": str(empty), "models_dir": str(empty)})
            self.assertIn("egmof_repo_dir", errors)
            self.assertIn("models_dir", errors)
            self.assertNotIn(str(empty), errors["egmof_repo_dir"])
            self.assertNotIn(str(empty), errors["models_dir"])

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_rejects_escaping_symlinks_in_repo_and_models_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.txt"
            outside.write_text("outside", encoding="utf-8")

            repo = root / "bad_repo"
            builder = repo / "src" / "egmof" / "builder" / "build_MOFs.py"
            builder.parent.mkdir(parents=True)
            builder.symlink_to(outside)

            models = _make_valid_models_dir(root)
            (models / "metadata.json").unlink()
            (models / "metadata.json").symlink_to(outside)

            errors = eb.validate_egmof_config({"egmof_repo_dir": str(repo), "models_dir": str(models)})
            self.assertIn("egmof_repo_dir", errors)
            self.assertIn("models_dir", errors)

    def test_no_personal_scratch_paths(self):
        for rel in ("app/egmof_bridge.py", "docs/guides/EGMOF_INTEGRATION.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(".gemini", text, rel)


class SubprocessRevalidationTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX mock executables and symlinks")
    def test_detect_ignores_tampered_config_disallowed_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            disallowed = Path("/bin/echo") if Path("/bin/echo").is_file() else _make_executable(ws / "evil")
            rs_link = ws / "egmof-rs"
            rs_link.symlink_to(disallowed)
            eb.save_egmof_config(ws, {"egmof_rs_bin": str(rs_link), "egmof_python_bin": str(disallowed)})

            env = eb.detect_egmof_environment(ws, probe_binary=True)
            if env["binary_path"] is not None:
                self.assertNotEqual(Path(env["binary_path"]).resolve(), disallowed.resolve())
            self.assertIsNone(env["egmof_python_bin"])
            self.assertIsNone(eb._probe_binary_version(disallowed))
            self.assertIsNone(eb._probe_binary_version(rs_link))

    def test_run_isolated_cif_build_rejects_disallowed_python_and_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_bin = _make_executable(root / "echo")
            valid_repo = _make_valid_repo_dir(root)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            out_zip = root / "out.zip"

            with mock.patch.object(eb, "run_streaming_process") as run_mock:
                with self.assertRaises(ValueError):
                    eb.run_isolated_cif_build(bad_bin, valid_repo, ["pcu+N101+E1"], out_zip)
                with self.assertRaises(ValueError):
                    eb.run_isolated_cif_build(sys.executable, empty_dir, ["pcu+N101+E1"], out_zip)
                run_mock.assert_not_called()


class HttpConfigGuardTests(unittest.TestCase):
    def test_remote_config_gating_policy(self):
        self.assertTrue(lg.is_egmof_http_config_allowed({}))
        self.assertTrue(lg.is_egmof_http_config_allowed({"ZAO_ALLOWED_HOSTS": "127.0.0.1,localhost"}))
        self.assertFalse(lg.is_egmof_http_config_allowed({"ZAO_ALLOWED_HOSTS": "192.168.1.50"}))
        self.assertTrue(
            lg.is_egmof_http_config_allowed(
                {"ZAO_ALLOWED_HOSTS": "192.168.1.50", lg.ALLOW_REMOTE_EGMOF_CONFIG_ENV: "1"}
            )
        )


def _load_server_with_stubs():
    """Import app.server with lightweight stubs for heavy ML/chemistry deps when absent."""
    if "app.server" in sys.modules:
        return sys.modules["app.server"]

    stubbed_names = []

    def _register(name: str, mod: types.ModuleType) -> None:
        if name not in sys.modules:
            sys.modules[name] = mod
            stubbed_names.append(name)

    if importlib.util.find_spec("joblib") is None:
        _register("joblib", types.ModuleType("joblib"))
    if importlib.util.find_spec("numpy") is None:
        _register("numpy", types.ModuleType("numpy"))
    if importlib.util.find_spec("torch") is None:
        torch = types.ModuleType("torch")
        torch.Tensor = type("Tensor", (), {})  # SciPy probes this when Torch is already imported.
        torch.__version__ = "0.0-test"
        torch.version = types.SimpleNamespace(cuda=None)
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
            empty_cache=lambda: None,
        )
        torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        _register("torch", torch)
    if importlib.util.find_spec("rdkit") is None:
        rdkit = types.ModuleType("rdkit")
        rdkit.Chem = types.ModuleType("rdkit.Chem")
        rdkit.Chem.AllChem = types.ModuleType("rdkit.Chem.AllChem")
        rdkit.Chem.Descriptors = types.ModuleType("rdkit.Chem.Descriptors")
        rdkit.Chem.rdMolDescriptors = types.ModuleType("rdkit.Chem.rdMolDescriptors")
        rdkit.Chem.Draw = types.ModuleType("rdkit.Chem.Draw")
        rdkit.Chem.Draw.rdMolDraw2D = types.ModuleType("rdkit.Chem.Draw.rdMolDraw2D")
        _register("rdkit", rdkit)
        _register("rdkit.Chem", rdkit.Chem)
        _register("rdkit.Chem.Draw", rdkit.Chem.Draw)
    if importlib.util.find_spec("sklearn") is None:
        sklearn = types.ModuleType("sklearn")
        metrics = types.ModuleType("sklearn.metrics")
        for attr in ("accuracy_score", "f1_score", "mean_absolute_error", "r2_score", "root_mean_squared_error"):
            setattr(metrics, attr, lambda *a, **k: 0.0)
        ms = types.ModuleType("sklearn.model_selection")
        ms.GroupKFold = ms.GroupShuffleSplit = object
        _register("sklearn", sklearn)
        _register("sklearn.metrics", metrics)
        _register("sklearn.model_selection", ms)
    if importlib.util.find_spec("zao") is None:
        zao = types.ModuleType("zao")
        zao.__version__ = "0.0-test"
        zao.ZAOClassifier = zao.ZAORegressor = zao.ZAOTransformer = object
        zao.scaffold_groups = lambda smiles: list(range(len(smiles)))
        predictors = types.ModuleType("zao.predictors")
        estimator = types.ModuleType("zao.predictors.estimator")
        estimator.default_features = lambda *a, **k: []
        preprocess = types.ModuleType("zao.preprocess")
        standardize = types.ModuleType("zao.preprocess.standardize")
        standardize.standardize_smiles = lambda smi: smi
        for name, mod in {
            "zao": zao,
            "zao.predictors": predictors,
            "zao.predictors.estimator": estimator,
            "zao.preprocess": preprocess,
            "zao.preprocess.standardize": standardize,
        }.items():
            _register(name, mod)

    try:
        import app.server as srv  # noqa: E402
    finally:
        for name in stubbed_names:
            sys.modules.pop(name, None)

    return srv


def _asgi_request(
    asgi_app,
    method: str,
    path: str,
    payload: dict | None = None,
    host: str = "127.0.0.1:8765",
    client: tuple[str, int] | None = ("127.0.0.1", 12345),
):
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [(b"host", host.encode("latin-1"))]
    if payload is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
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
        "server": ("127.0.0.1", 8765),
    }
    if client is not None:
        scope["client"] = client
    sent: list[dict] = []
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(asgi_app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    raw = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(raw.decode("utf-8"))


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class EgmofConfigApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _load_server_with_stubs()

    def test_post_config_rejects_disallowed_binary_and_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            target = "/bin/echo" if (os.name != "nt" and Path("/bin/echo").is_file()) else str(
                _make_executable(ws / "echo")
            )
            with mock.patch.object(self.srv, "WORKSPACE_DIR", ws), mock.patch.dict(
                os.environ, {lg.ALLOWED_HOSTS_ENV: "", lg.ALLOW_REMOTE_EGMOF_CONFIG_ENV: ""}, clear=False
            ):
                status, data = _asgi_request(
                    self.srv.app,
                    "POST",
                    "/api/egmof/config",
                    {"egmof_rs_bin": target, "models_dir": "", "egmof_repo_dir": "", "egmof_python_bin": ""},
                )
                self.assertEqual(status, 400)
                self.assertNotIn(target, data.get("detail", ""))
                self.assertFalse((ws / eb.CONFIG_FILENAME).exists())

                st_status, st_data = _asgi_request(self.srv.app, "GET", "/api/egmof/status")
                self.assertEqual(st_status, 200)
                if st_data.get("binary_path"):
                    self.assertNotEqual(Path(st_data["binary_path"]).resolve(), Path(target).resolve())

    def test_post_config_blocked_when_exposed_beyond_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            with mock.patch.object(self.srv, "WORKSPACE_DIR", ws), mock.patch.dict(
                os.environ,
                {lg.ALLOWED_HOSTS_ENV: "192.168.1.50", lg.ALLOW_REMOTE_EGMOF_CONFIG_ENV: ""},
                clear=False,
            ):
                status, data = _asgi_request(
                    self.srv.app,
                    "POST",
                    "/api/egmof/config",
                    {"egmof_rs_bin": "", "models_dir": "", "egmof_repo_dir": "", "egmof_python_bin": ""},
                )
                self.assertEqual(status, 403)
                self.assertIn(lg.ALLOW_REMOTE_EGMOF_CONFIG_ENV, data.get("detail", ""))
                self.assertFalse((ws / eb.CONFIG_FILENAME).exists())

    def test_post_config_blocked_for_non_loopback_peer_with_spoofed_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            payload = {"egmof_rs_bin": "", "models_dir": "", "egmof_repo_dir": "", "egmof_python_bin": ""}
            with mock.patch.object(self.srv, "WORKSPACE_DIR", ws), mock.patch.dict(
                os.environ,
                {lg.ALLOWED_HOSTS_ENV: "", lg.ALLOW_REMOTE_EGMOF_CONFIG_ENV: ""},
                clear=False,
            ):
                self.srv.app.middleware_stack = None
                for peer in (("192.0.2.10", 54321), ("::ffff:192.0.2.10", 54321), None):
                    with self.subTest(peer=peer):
                        status, _ = _asgi_request(
                            self.srv.app,
                            "POST",
                            "/api/egmof/config",
                            payload,
                            host="127.0.0.1:8765",
                            client=peer,
                        )
                        self.assertEqual(status, 403)
                        self.assertFalse((ws / eb.CONFIG_FILENAME).exists())

                # Defense-in-depth: direct endpoint call also rejects non-loopback peer.
                fake_request = types.SimpleNamespace(
                    headers={"host": "127.0.0.1:8765"},
                    client=types.SimpleNamespace(host="192.0.2.10"),
                )
                with self.assertRaises(self.srv.HTTPException) as ctx:
                    self.srv.egmof_update_config(self.srv.EgmofConfigRequest(**payload), request=fake_request)
                self.assertEqual(ctx.exception.status_code, 403)
                self.assertFalse((ws / eb.CONFIG_FILENAME).exists())

    def test_post_config_accepts_valid_paths_on_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            exe_name = "egmof-rs.exe" if os.name == "nt" else "egmof-rs"
            egmof_bin = _make_executable(ws / exe_name)
            models_dir = _make_valid_models_dir(ws)
            repo_dir = _make_valid_repo_dir(ws)
            with mock.patch.object(self.srv, "WORKSPACE_DIR", ws), mock.patch.dict(
                os.environ, {lg.ALLOWED_HOSTS_ENV: "", lg.ALLOW_REMOTE_EGMOF_CONFIG_ENV: ""}, clear=False
            ):
                status, data = _asgi_request(
                    self.srv.app,
                    "POST",
                    "/api/egmof/config",
                    {
                        "egmof_rs_bin": str(egmof_bin),
                        "models_dir": str(models_dir),
                        "egmof_repo_dir": str(repo_dir),
                        "egmof_python_bin": sys.executable,
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue((ws / eb.CONFIG_FILENAME).is_file())
                self.assertTrue(data["binary_found"])
                self.assertTrue(data["models_ready"])
                self.assertTrue(data["cif_builder_ready"])


if __name__ == "__main__":
    unittest.main()
