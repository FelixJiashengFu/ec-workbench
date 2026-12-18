"""Dependency-free unit and contract tests for per-split scaffold target diagnostics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.advisor import (  # noqa: E402
    build_regression_quantile_bins,
    compute_scaffold_split_diagnostics,
    stratified_scaffold_train_test_split,
)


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
        schemas_src = (ROOT / "app" / "schemas.py").read_text(encoding="utf-8")
        self.assertIn("seed: int | None = Field(default=None", schemas_src)
        self.assertIn("stratify_targets: bool = False", schemas_src)
        self.assertIn("compute_scaffold_split_diagnostics(assignments, req.targets", server_src)
        self.assertIn('res["split_stats"] = diagnostics["split_stats"]', server_src)
        self.assertIn('res["warnings"] = diagnostics["warnings"]', server_src)
        self.assertIn('res["stratified"] = stratified', server_src)
        self.assertIn('res["strategy"] = strategy', server_src)
        self.assertIn('res["warnings_cleared"] = warnings_cleared', server_src)


class StratifiedScaffoldSplitTests(unittest.TestCase):
    @staticmethod
    def _assert_scaffold_isolation(groups, assignments):
        seen: dict[str, str] = {}
        for g, sp in zip(groups, assignments, strict=True):
            key = str(g)
            if key in seen:
                assert seen[key] == sp, f"Scaffold {key!r} split across {seen[key]!r} and {sp!r}"
            else:
                seen[key] = sp

    def test_classification_shuffle_balances_classes_and_is_deterministic(self):
        # 12 scaffolds (2 molecules each), half class 0 and half class 1
        groups = [f"scaf_{i // 2}" for i in range(24)]
        targets = ["0"] * 12 + ["1"] * 12
        res1 = stratified_scaffold_train_test_split(groups, targets, test_size=0.25, seed=42, column="active")
        res2 = stratified_scaffold_train_test_split(groups, targets, test_size=0.25, seed=42, column="active")

        self.assertTrue(res1["applied"])
        self.assertEqual(res1["strategy"], "stratified_group_shuffle")
        self.assertEqual(res1["assignments"], res2["assignments"])
        self._assert_scaffold_isolation(groups, res1["assignments"])

        diag = compute_scaffold_split_diagnostics(res1["assignments"], targets, column="active")
        self.assertEqual(diag["warnings"], [])
        self.assertEqual({s["split"] for s in diag["split_stats"]}, {"Train", "Test"})

    def test_regression_quantile_bins_monotonic_and_tie_safe(self):
        labels, n_bins = build_regression_quantile_bins([1.0, 1.0, 2.0, 3.0, 10.0, "", "NaN", None], n_bins=3)
        self.assertGreaterEqual(n_bins, 2)
        self.assertEqual(labels[0], labels[1])
        self.assertIsNone(labels[5])
        self.assertIsNone(labels[6])
        self.assertIsNone(labels[7])
        # Constant targets cannot be binned into >= 2 bins
        const_labels, const_bins = build_regression_quantile_bins([5.0, 5.0, 5.0], n_bins=3)
        self.assertEqual(const_bins, 1)
        self.assertEqual(const_labels, [None, None, None])

    def test_regression_shuffle_eliminates_mean_shift_and_keeps_isolation(self):
        # 10 scaffolds of 2 molecules each with widely separated target values
        groups = [f"scaf_{i // 2}" for i in range(20)]
        targets = [1.0, 1.2, 2.0, 2.2, 3.0, 3.2, 4.0, 4.2, 5.0, 5.2,
                   10.0, 10.2, 11.0, 11.2, 12.0, 12.2, 13.0, 13.2, 14.0, 14.2]
        res = stratified_scaffold_train_test_split(groups, targets, test_size=0.3, seed=7, column="logS")
        self.assertTrue(res["applied"])
        self.assertEqual(res["strategy"], "regression_balanced_group_shuffle")
        self._assert_scaffold_isolation(groups, res["assignments"])

        diag = compute_scaffold_split_diagnostics(res["assignments"], targets, column="logS")
        self.assertEqual(diag["warnings"], [])

    def test_unlabeled_and_single_class_fallback_cleanly(self):
        groups = ["s1", "s2", "s3", "s4"]
        unlabeled = stratified_scaffold_train_test_split(groups, ["", None, "NaN", "NA"], test_size=0.25, seed=42)
        self.assertFalse(unlabeled["applied"])
        self.assertEqual(unlabeled["status"], "fallback_unlabeled")
        self.assertTrue(unlabeled["note"])

        single_cls = stratified_scaffold_train_test_split(groups, ["1", "1", "1", "1"], test_size=0.25, seed=42)
        self.assertFalse(single_cls["applied"])
        self.assertEqual(single_cls["status"], "fallback_insufficient_classes")
        self.assertTrue(single_cls["note"])

        const_reg = stratified_scaffold_train_test_split(groups, [3.14, 3.14, 3.14, 3.14], test_size=0.25, seed=42)
        self.assertFalse(const_reg["applied"])
        self.assertIn(const_reg["status"], ("fallback_insufficient_classes", "fallback_insufficient_bins"))

    def test_dominant_scaffold_preserves_isolation_and_returns_best_feasible(self):
        # One dominant scaffold holds ALL class "1" samples (impossible to put "1" in both splits without leaking)
        groups = ["dominant_pos"] * 4 + ["neg_a", "neg_b", "neg_c", "neg_d"]
        targets = ["1", "1", "1", "1", "0", "0", "0", "0"]
        res = stratified_scaffold_train_test_split(groups, targets, test_size=0.25, seed=42, column="active")
        self.assertTrue(res["applied"])
        self._assert_scaffold_isolation(groups, res["assignments"])

        # Should place dominant_pos in Train so Train has both classes (avoiding Train collapse!)
        diag = compute_scaffold_split_diagnostics(res["assignments"], targets, column="active")
        train_stat = next(s for s in diag["split_stats"] if s["split"] == "Train")
        self.assertFalse(train_stat["class_collapse"])
        # Residual warning remains on Test because no scaffold-isolated split can give Test class "1"
        self.assertTrue(any(w["split"] == "Test" for w in diag["warnings"]))


if __name__ == "__main__":
    unittest.main()
