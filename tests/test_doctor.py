"""Dependency-free unit tests for scripts/doctor.py."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import doctor  # noqa: E402


def always_present(_name: str):
    return object()


def always_absent(_name: str):
    return None


def exploding(_name: str):
    raise ImportError("broken install")


class FindPackageTests(unittest.TestCase):
    def test_present(self):
        self.assertTrue(doctor.find_package("torch", always_present))

    def test_absent(self):
        self.assertFalse(doctor.find_package("zao", always_absent))

    def test_broken_install_never_raises(self):
        self.assertFalse(doctor.find_package("rdkit", exploding))

    def test_check_packages_keeps_order_and_keys(self):
        result = doctor.check_packages(("a", "b"), lambda name: object() if name == "a" else None)
        self.assertEqual(result, {"a": True, "b": False})


class PathTests(unittest.TestCase):
    def test_classifies_dir_file_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outputs").mkdir()
            (root / "models").write_text("x", encoding="utf-8")
            self.assertEqual(
                doctor.check_paths(root, ("outputs", "models", "jobs")),
                {"outputs": "dir", "models": "file", "jobs": "missing"},
            )

    def test_weights_requires_safetensors_under_hub(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "models--syntheticgestalt--zao"
            hub.mkdir()
            self.assertFalse(doctor.check_weights(hub))
            snapshot = hub / "snapshots" / "abc"
            snapshot.mkdir(parents=True)
            (snapshot / "model.safetensors").write_text("x", encoding="utf-8")
            self.assertTrue(doctor.check_weights(hub))

    def test_missing_hub_dir_is_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(doctor.check_weights(Path(tmp) / "nope"))

    def test_named_directory_does_not_count_as_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "model.safetensors").mkdir()
            self.assertFalse(doctor.check_weights(cache))

    def test_resolve_hf_hub_dir_respects_env_vars(self):
        fake_home = Path("/tmp/fake-home")
        self.assertEqual(
            doctor.resolve_hf_hub_dir(
                home=fake_home,
                env={"HF_HUB_CACHE": "/tmp/custom-hub", "HF_HOME": "/tmp/custom-home"},
            ),
            Path("/tmp/custom-hub/models--syntheticgestalt--zao"),
        )
        self.assertEqual(
            doctor.resolve_hf_hub_dir(home=fake_home, env={"HF_HOME": "/tmp/custom-home"}),
            Path("/tmp/custom-home/hub/models--syntheticgestalt--zao"),
        )
        self.assertEqual(
            doctor.resolve_hf_hub_dir(home=fake_home, env={}),
            fake_home / ".cache" / "huggingface" / "hub" / "models--syntheticgestalt--zao",
        )

    def test_resolve_hf_hub_dir_respects_fallbacks(self):
        self.assertEqual(
            doctor.resolve_hf_hub_dir(env={"HUGGINGFACE_HUB_CACHE": "/tmp/legacy-hub", "HF_HOME": "/tmp/hf-home"}),
            Path("/tmp/legacy-hub/models--syntheticgestalt--zao"),
        )
        self.assertEqual(
            doctor.resolve_hf_hub_dir(env={"XDG_CACHE_HOME": "/tmp/xdg-cache"}),
            Path("/tmp/xdg-cache/huggingface/hub/models--syntheticgestalt--zao"),
        )


class PortAndEngineTests(unittest.TestCase):
    def test_port_probe_is_injected(self):
        self.assertEqual(doctor.check_port(8765, probe=lambda host, port: "in_use"), "in_use")

    def test_engine_hint_windows(self):
        self.assertIn("WSL2", doctor.engine_hint("Windows", "AMD64"))

    def test_engine_hint_apple_silicon(self):
        self.assertIn("MPS", doctor.engine_hint("Darwin", "arm64"))

    def test_engine_hint_intel_mac(self):
        self.assertIn("CPU", doctor.engine_hint("Darwin", "x86_64"))

    def test_engine_hint_linux_and_unknown(self):
        self.assertIn("Linux", doctor.engine_hint("Linux", "x86_64"))
        self.assertIn("Unknown", doctor.engine_hint("Plan9", "mips"))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        static = self.root / "app" / "static"
        static.mkdir(parents=True)
        for name in doctor.STATIC_ASSETS:
            (static / name).parent.mkdir(exist_ok=True)
            (static / name).write_text("x", encoding="utf-8")
        for name in doctor.RUNTIME_DIRS:
            (self.root / name).mkdir()
        self.home = self.root / "home"
        self.home.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def report(self, **kwargs):
        defaults = dict(
            root=self.root,
            home=self.home,
            port=8765,
            finder=always_present,
            port_probe=lambda host, port: "free",
        )
        defaults.update(kwargs)
        return doctor.build_report(**defaults)

    def test_report_has_all_sections(self):
        report = self.report()
        for key in ("python", "platform", "packages", "weights", "runtime_dirs", "static_assets", "port", "status", "hints"):
            self.assertIn(key, report)

    def test_offline_training_probe_is_opt_in_and_isolates_native_loader_errors(self):
        with mock.patch.object(doctor.subprocess, "run") as run:
            baseline = self.report()
            run.assert_not_called()
            self.assertNotIn("training_runtime", baseline)
            run.return_value = mock.Mock(returncode=1, stderr="Library not loaded: @rpath/libomp.dylib")
            failed = self.report(check_training=True)
            self.assertEqual(failed["status"], "incomplete")
            self.assertIn("libomp.dylib", failed["training_runtime"]["detail"])
            self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(run.call_args.args[0][0], sys.executable)
            run.return_value = mock.Mock(returncode=0)
            passed = self.report(check_training=True)
            self.assertTrue(passed["training_runtime"]["ok"])
            self.assertEqual(passed["status"], baseline["status"])
            run.side_effect = doctor.subprocess.TimeoutExpired("python", 45)
            self.assertIn("timed out", self.report(check_training=True)["training_runtime"]["detail"])

    def test_missing_packages_mark_report_incomplete(self):
        report = self.report(finder=always_absent)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["packages"]["missing_required"], list(doctor.REQUIRED_PACKAGES))
        self.assertTrue(any("Missing required packages" in hint for hint in report["hints"]))

    def test_missing_static_assets_mark_report_incomplete(self):
        (self.root / "app" / "static" / "i18n.js").unlink()
        self.assertEqual(self.report()["status"], "incomplete")

    def test_file_blocking_runtime_directory_marks_report_incomplete(self):
        (self.root / "jobs").rmdir()
        (self.root / "jobs").touch()
        report = self.report()
        self.assertEqual(report["status"], "incomplete")
        self.assertIn("jobs", " ".join(report["hints"]))

    def test_unsupported_python_marks_report_incomplete(self):
        with mock.patch.object(doctor.sys, "version_info", (3, 10, 0)):
            report = self.report()
        self.assertFalse(report["python"]["meets_minimum"])
        self.assertEqual(report["status"], "incomplete")

    def test_missing_weights_adds_hint(self):
        report = self.report(env={})  # Ignore checkpoints in the developer’s HF_HUB_CACHE.
        self.assertFalse(report["weights"]["cached"])
        self.assertTrue(any("hf auth login" in hint for hint in report["hints"]))

    def test_busy_port_adds_hint(self):
        report = self.report(port_probe=lambda host, port: "in_use")
        self.assertTrue(any("Port" in hint for hint in report["hints"]))

    def test_optional_missing_does_not_fail(self):
        def selective(name):
            return None if name in doctor.OPTIONAL_PACKAGES else object()

        report = self.report(finder=selective)
        self.assertEqual(report["packages"]["missing_required"], [])
        self.assertNotEqual(report["status"], "incomplete")

    def test_human_output_is_printable(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            doctor.print_human(self.report())
        text = buf.getvalue()
        self.assertIn("environment doctor", text)
        self.assertIn("Status", text)


if __name__ == "__main__":
    unittest.main()
