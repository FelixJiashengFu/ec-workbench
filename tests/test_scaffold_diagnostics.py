"""Dependency-free unit and contract tests for per-split scaffold target diagnostics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.advisor import compute_scaffold_split_diagnostics  # noqa: E402


class ScaffoldSplitDiagnosticsTests(unittest.TestCase):
    def test_balanced_binary_classification_has_no_warnings(self):
        assignments = ["Train", "Train", "Train", "Train", "Test", "Test"]
        targets = ["1", "0", "1", "0", "1", "0"]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="active")

        self.assertEqual(diag["target_profile"]["inferred_task"], "classification")
        self.assertEqual(diag["target_profile"]["classes"], ["0", "1"])
        self.assertEqual(diag["warnings"], [])
        self.assertEqual([s["split"] for s in diag["split_stats"]], ["Train", "Test"])

        train_stat, test_stat = diag["split_stats"]
        self.assertEqual(train_stat["total_count"], 4)
        self.assertEqual(train_stat["labeled_count"], 4)
        self.assertEqual(train_stat["class_counts"], {"0": 2, "1": 2})
        self.assertEqual(train_stat["class_proportions"], {"0": 0.5, "1": 0.5})
        self.assertEqual(train_stat["missing_classes"], [])
        self.assertFalse(train_stat["class_collapse"])
        self.assertFalse(train_stat["imbalanced"])
        self.assertEqual(train_stat["class_balance_ratio"], 1.0)

        self.assertEqual(test_stat["class_counts"], {"0": 1, "1": 1})
        self.assertFalse(test_stat["class_collapse"])

    def test_single_class_train_collapse_emits_error_warning(self):
        assignments = ["Train", "Train", "Train", "Test", "Test"]
        targets = ["1", "1", "1", "0", "1"]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="active")

        train_stat = diag["split_stats"][0]
        self.assertTrue(train_stat["class_collapse"])
        self.assertEqual(train_stat["missing_classes"], ["0"])
        self.assertEqual(train_stat["present_class_count"], 1)
        self.assertEqual(train_stat["class_proportions"], {"0": 0.0, "1": 1.0})

        codes = [(w["code"], w["split"], w["severity"]) for w in diag["warnings"]]
        self.assertIn(("class_collapse", "Train", "error"), codes)

    def test_missing_holdout_class_emits_holdout_warning(self):
        assignments = ["Train", "Train", "Train", "Train", "Test", "Test"]
        targets = ["0", "1", "0", "1", "0", "0"]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="active")

        train_stat, test_stat = diag["split_stats"]
        self.assertFalse(train_stat["class_collapse"])
        self.assertTrue(test_stat["class_collapse"])
        self.assertEqual(test_stat["missing_classes"], ["1"])

        codes = [(w["code"], w["split"], w["severity"]) for w in diag["warnings"]]
        self.assertIn(("missing_holdout_classes", "Test", "warning"), codes)
        self.assertIn(("class_collapse", "Test", "warning"), codes)

    def test_multiclass_missing_class_without_collapse(self):
        assignments = ["Train", "Train", "Train", "Test", "Test"]
        targets = ["low", "mid", "high", "low", "mid"]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="grade")

        test_stat = diag["split_stats"][1]
        self.assertFalse(test_stat["class_collapse"])
        self.assertEqual(test_stat["present_class_count"], 2)
        self.assertEqual(test_stat["missing_classes"], ["high"])
        codes = [(w["code"], w["split"]) for w in diag["warnings"]]
        self.assertIn(("missing_holdout_classes", "Test"), codes)
        self.assertNotIn(("class_collapse", "Test"), codes)

    def test_severe_class_imbalance_warning(self):
        assignments = ["Train"] * 10 + ["Test"] * 2
        targets = ["0"] * 9 + ["1"] + ["0", "1"]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="active")

        train_stat = diag["split_stats"][0]
        self.assertFalse(train_stat["class_collapse"])
        self.assertTrue(train_stat["imbalanced"])
        self.assertAlmostEqual(train_stat["class_balance_ratio"], 1 / 9, places=4)
        codes = [(w["code"], w["split"]) for w in diag["warnings"]]
        self.assertIn(("severe_class_imbalance", "Train"), codes)

    def test_regression_stats_and_mean_shift_warning(self):
        assignments = ["Train", "Train", "Train", "Train", "Test", "Test"]
        targets = [1.0, 2.0, 1.5, 2.5, 10.0, 12.0]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="logS")

        self.assertEqual(diag["target_profile"]["inferred_task"], "regression")
        train_stat, test_stat = diag["split_stats"]
        self.assertEqual(train_stat["labeled_count"], 4)
        self.assertAlmostEqual(train_stat["mean"], 1.75, places=4)
        self.assertAlmostEqual(train_stat["median"], 1.75, places=4)
        self.assertEqual(train_stat["min"], 1.0)
        self.assertEqual(train_stat["max"], 2.5)
        self.assertGreater(train_stat["std"], 0.0)

        self.assertAlmostEqual(test_stat["mean"], 11.0, places=4)
        self.assertAlmostEqual(test_stat["std"], 1.0, places=4)
        self.assertAlmostEqual(test_stat["median"], 11.0, places=4)
        self.assertEqual(test_stat["min"], 10.0)
        self.assertEqual(test_stat["max"], 12.0)
        self.assertTrue(test_stat["target_shift"])
        self.assertGreaterEqual(test_stat["mean_shift_z"], 0.5)

        codes = [(w["code"], w["split"]) for w in diag["warnings"]]
        self.assertIn(("regression_mean_shift", "Test"), codes)

    def test_ignores_blank_nan_null_and_na_targets(self):
        assignments = ["Train", "Train", "Train", "Train", "Test", "Test", "Test", "Test"]
        targets = ["1", "0", "", "NaN", "1", "0", "null", "NA"]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="active")

        train_stat, test_stat = diag["split_stats"]
        self.assertEqual(train_stat["total_count"], 4)
        self.assertEqual(train_stat["labeled_count"], 2)
        self.assertEqual(train_stat["class_counts"], {"0": 1, "1": 1})
        self.assertEqual(test_stat["total_count"], 4)
        self.assertEqual(test_stat["labeled_count"], 2)
        self.assertEqual(diag["warnings"], [])

        reg_targets = [1.0, 2.0, None, "NaN", 1.5, 2.5, "null", "NA"]
        reg_diag = compute_scaffold_split_diagnostics(assignments, reg_targets, column="logS")
        self.assertEqual(reg_diag["split_stats"][0]["labeled_count"], 2)
        self.assertEqual(reg_diag["split_stats"][1]["labeled_count"], 2)
        self.assertAlmostEqual(reg_diag["split_stats"][0]["mean"], 1.5, places=4)

    def test_all_blank_targets_and_kfold_ordering(self):
        assignments = ["Fold 2", "Fold 1", "Fold 3"]
        targets = ["", "NA", None]
        diag = compute_scaffold_split_diagnostics(assignments, targets, column="y")
        self.assertEqual([s["split"] for s in diag["split_stats"]], ["Fold 1", "Fold 2", "Fold 3"])
        self.assertEqual(diag["warnings"], [])
        for st in diag["split_stats"]:
            self.assertEqual(st["labeled_count"], 0)
            self.assertIsNone(st["mean"])

    def test_mismatched_lengths_raises(self):
        with self.assertRaises(ValueError):
            compute_scaffold_split_diagnostics(["Train", "Test"], ["1"])

    def test_server_contract_wires_diagnostics_and_seed(self):
        server_src = (ROOT / "app" / "server.py").read_text(encoding="utf-8")
        self.assertIn("seed: int | None = Field(default=None", server_src)
        self.assertIn("compute_scaffold_split_diagnostics(assignments, req.targets", server_src)
        self.assertIn('res["split_stats"] = diagnostics["split_stats"]', server_src)
        self.assertIn('res["warnings"] = diagnostics["warnings"]', server_src)


if __name__ == "__main__":
    unittest.main()
