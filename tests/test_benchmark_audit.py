"""Run the ablation CLI with stub predictors, real group splits and real CSV audits."""

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "rigorous_benchmark_ablation.py"


@unittest.skipUnless(
    all(importlib.util.find_spec(pkg) for pkg in ("rdkit", "sklearn", "scipy")),
    "requires RDKit and scikit-learn, no ZAO or model weights needed",
)
class BenchmarkAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import the numerical stack outside the temporary stub dictionary.
        import sklearn.metrics
        import sklearn.model_selection

        zao = types.ModuleType("zao")
        zao.ZAOTransformer = lambda **kw: object()
        zao.ZAOClassifier = zao.ZAORegressor = None
        zao.scaffold_groups = lambda smi, scaffold: None
        features = types.ModuleType("zao.predictors.estimator")
        features.default_features = lambda zao, **kw: "classical" if zao is False else "combined"
        spec = importlib.util.spec_from_file_location("ablation", SCRIPT)
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"zao": zao, "zao.predictors.estimator": features}):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "source.csv"
        self.audit = self.folder / "audit"
        self.legacy = self.folder / "legacy.csv"
        self.argv = [
            str(SCRIPT), "--csv", str(self.source), "--target-col", "target", "--group-col", "batch",
            "--test-size", "0.5", "--random-state", "17", "--audit-dir", str(self.audit),
        ]
        self.fits, self.calls = [], []
        fits, calls = self.fits, self.calls

        class Estimator:
            def __init__(self, features, **kwargs):
                self.features = features
                self.blocks_ = {"kernel": [features]}
                self.model_ = types.SimpleNamespace(
                    estimators=[("kernel", None)], estimators_=[types.SimpleNamespace(best_score_=0.5)],
                )

            def fit(self, smiles, targets, groups):
                fits.append((list(smiles), list(targets), list(groups)))

            def predict(self, smiles):
                calls.append((self.features, list(smiles)))
                # Preserve one missing baseline prediction in the exported tables.
                if self.features == "classical":
                    return [float("nan")] + [2.0] * (len(smiles) - 1)
                return [1.0] * len(smiles)

        self.module.ZAORegressor = Estimator

    def run_cli(self, *args):
        stream = io.StringIO()
        with patch.object(sys, "argv", self.argv + list(args)), contextlib.redirect_stdout(stream):
            self.module.main()

    def test_pair_uses_original_predictions_and_records_the_exact_split(self):
        with (ROOT / "examples/data/esol_demo_24.csv").open(encoding="utf-8") as f:
            molecules = list(csv.DictReader(f))
        with self.source.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["smiles", "target", "batch"])
            for i, mol in enumerate(molecules):
                writer.writerow([mol["smiles"], mol["logS"], f"group{i // 2}"])
        self.run_cli("--ablation", "--save-preds", str(self.legacy))
        self.assertEqual(len(self.fits), 2)
        self.assertEqual(self.fits[0], self.fits[1])
        self.assertEqual([name for name, _ in self.calls], ["combined", "classical"])
        self.assertEqual(self.calls[0][1], self.calls[1][1])
        self.assertTrue(self.legacy.read_text().startswith("smiles,actual,predicted\n"))
        report = json.loads((self.audit / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["statistics"]["seed"], 17)
        self.assertEqual(report["audit"]["n_excluded"], 1)
        self.assertEqual(report["statistics"]["n"], len(self.calls[0][1]) - 1)
        self.assertAlmostEqual(report["statistics"]["metrics"]["mae"]["delta"], -1)
        split = report["benchmark"]["split"]
        self.assertEqual(report["method"]["unit"], "provided")
        self.assertEqual(split["test_group_ids"], [r["group"] for r in report["rows"]])
        self.assertEqual(report["statistics"]["n_groups"], split["test_groups"])
        self.assertFalse(report["benchmark"]["models"]["A"]["used_zao"])
        self.assertEqual(split["grouping"], "custom")
        self.assertEqual(split["splitter"], "GroupShuffleSplit")
        self.assertEqual(split["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertCountEqual(split["train_rows"] + split["test_rows"], range(1, len(molecules) + 1))
        for key, filename in (("current", "A.csv"), ("reference", "B.csv"), ("training", "training.csv")):
            self.assertEqual(report["sha256"][key], hashlib.sha256((self.audit / filename).read_bytes()).hexdigest())

    def test_requires_ablation_and_rejects_bad_inputs_before_training(self):
        for args, value, message in (
            ([], "1", "requires --ablation"),
            (["--ablation"], "nan", "nonfinite target"),
            (["--ablation"], "unmeasured", "numeric target"),
            (["--ablation"], "", "missing SMILES/target"),
        ):
            self.source.write_text(f"smiles,target,batch\nCCO,{value},1\n", encoding="utf-8")
            error = io.StringIO()
            with self.subTest(message=message), contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                self.run_cli(*args)
            self.assertIn(message, error.getvalue())
        self.assertFalse(self.fits)
        self.assertFalse(self.audit.exists())
