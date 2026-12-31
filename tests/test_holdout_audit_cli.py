"""Offline audit creation, replay and failure behavior."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.holdout_audit import main


class HoldoutAuditCommandTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.folder / "first"
        self.report = self.output / "report.json"
        self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def custom_inputs(self):
        self.enterContext(patch.dict(sys.modules, {"rdkit": SimpleNamespace(rdBase=SimpleNamespace(rdkitVersion="test"))}))
        self.enterContext(patch("app.validation.structure_keys", side_effect=lambda key: (key, "g")))
        self.current = self.folder / "predict.csv"
        self.current.write_bytes(b"\xef\xbb\xbfsmiles,name,actual,prediction,group\r\nCC,=test,1,3,@a\r\nO,n,2,2,b\r\n")
        return ["--current", str(self.current)]

    def test_bytes_settings_formula_safety_and_no_overwrite(self):
        source = self.custom_inputs()
        args = source + ["--task-type", "regression", "--grouping", "provided",
                         "--seed", "0", "--resamples", "0", "--output", str(self.output)]
        self.assertEqual(main(args), 0)
        raw = self.report.read_bytes()
        report = json.loads(raw)
        self.assertEqual(report["statistics"]["seed"], 0)
        self.assertEqual(report["sha256"]["current"], hashlib.sha256(self.current.read_bytes()).hexdigest())
        self.assertEqual(report["sources"]["current"], self.current.name)
        self.assertEqual(report["rows"][0]["name"], "=test")
        for file, column, value in (("rows.csv", "name", "'=test"), ("units.csv", "key", "'@a")):
            with (self.output / file).open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(next(csv.DictReader(handle))[column], value)
        self.assertEqual(main(args), 2)
        self.assertEqual(self.report.read_bytes(), raw)
        verify = source + ["--verify", str(self.report)]
        self.assertEqual(main(verify), 0)
        self.assertEqual(main(verify + ["--seed", "42"]), 2)
        self.current.write_bytes(self.current.read_bytes().replace(b"\r\n", b"\n"))
        self.assertEqual(main(verify), 1)
        self.assertIn("sha256", self.errors.getvalue())
        self.assertEqual(self.report.read_bytes(), raw)

    def test_modified_results_and_invalid_report_are_detected(self):
        source = self.custom_inputs()
        self.assertEqual(main(source + ["--output", str(self.output)]), 2)
        self.assertFalse(self.output.exists())
        self.assertEqual(main(source + ["--task-type", "regression", "--grouping", "row",
                                        "--output", str(self.output)]), 0)
        self.assertFalse((self.output / "units.csv").exists())
        saved = json.loads(self.report.read_bytes())
        saved["rows"][0]["name"] = "changed"
        saved["diagnostics"]["models"]["A"]["over"] = 0
        self.report.write_text(json.dumps(saved), encoding="utf-8")
        verify = source + ["--verify", str(self.report)]
        self.assertEqual(main(verify), 1)
        self.assertIn("diagnostics, rows", self.errors.getvalue())
        for bad in ("{}", "null", "{", '{"schema":"ec-workbench.holdout.v1"}'):
            self.report.write_text(bad, encoding="utf-8")
            self.assertEqual(main(verify), 2)

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
    def test_bundled_demos_replay_from_their_own_settings(self):
        for demo in ("esol", "bbb"):
            out = self.folder / demo
            self.assertEqual(main(["--demo", demo, "--output", str(out), "--resamples", "100", "--seed", "20"]), 0)
            self.assertEqual(main(["--demo", demo, "--verify", str(out / "report.json")]), 0)
