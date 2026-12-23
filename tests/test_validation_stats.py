"""Dependency-free checks for paired holdout metrics and resampling."""

import json
import math
import random
import statistics
import unittest

from app.validation_stats import summarize


class ValidationStatsTests(unittest.TestCase):
    def test_regression_signed_bias_and_average_ranks(self):
        report = summarize([1, 1, 3], [0, 3, 4], task_type="regression", reference=[1, 1, 3])
        expected = {"mae": 4 / 3, "rmse": math.sqrt(2), "bias": 2 / 3, "r2": -1.25, "spearman": math.sqrt(3) / 2}
        for key, value in expected.items():
            stat = report["metrics"][key]
            self.assertAlmostEqual(stat["estimate"], value)
            self.assertAlmostEqual(stat["delta"], value - (1 if key in ("r2", "spearman") else 0))
            self.assertIsNone(stat["lower"])

    def test_multiclass_macro_averages_use_only_actual_labels_for_both_models(self):
        actual = ["a", "a", "b", "b", "c"]
        prediction = ["a", "b", "b", "c", "c"]
        # Equivalent to sklearn f1_score(labels=sorted(set(actual)), average="macro").
        reference = ["a", "b", "z", "z", "c"]
        scores = summarize(actual, prediction, task_type="classification", reference=reference)["metrics"]
        self.assertAlmostEqual(scores["accuracy"]["estimate"], 3 / 5)
        self.assertAlmostEqual(scores["balanced_accuracy"]["estimate"], 2 / 3)
        self.assertAlmostEqual(scores["f1_macro"]["estimate"], (2 / 3 + 1 / 2 + 2 / 3) / 3)
        self.assertAlmostEqual(scores["f1_macro"]["reference"], (2 / 3 + 0 + 1) / 3)
        self.assertAlmostEqual(scores["mcc"]["estimate"], 7 / 16)
        self.assertAlmostEqual(scores["mcc"]["reference"], 5 / math.sqrt(16 * 18))
        perfect = summarize(actual, actual, task_type="classification", reference=reference)["metrics"]
        self.assertEqual(perfect["f1_macro"]["estimate"], 1)

    def test_paired_cluster_intervals_match_explicit_row_expansion(self):
        groups = ["d", "b", "a", "e", "c", "a", "a"]
        current = [-1, 7, 3, -9, 10, 3, -4]
        reference = [-5, 5, 4, 0, 8, 2, 3]
        options = dict(task_type="regression", reference=reference, groups=groups, seed=19, resamples=200)
        report = summarize([0] * 7, current, **options)
        self.assertEqual((report["n"], report["n_groups"]), (7, 5))
        self.assertEqual(report, summarize([0] * 7, current, **options))
        self.assertAlmostEqual(report["metrics"]["mae"]["estimate"], sum(map(abs, current)) / 7)

        # Expand every copy of each cluster, allowing draw sizes to vary.
        rng = random.Random(19)
        draws = [rng.choices(sorted(set(groups)), k=5) for _ in range(200)]
        for key, calculate in {
            "mae": lambda values: statistics.mean(map(abs, values)),
            "rmse": lambda values: math.sqrt(statistics.mean(v * v for v in values)),
            "bias": statistics.mean,
        }.items():
            expected = {"": [], "reference_": [], "delta_": []}
            for draw in draws:
                rows = [i for group in draw for i, g in enumerate(groups) if g == group]
                a = calculate([current[i] for i in rows])
                b = calculate([reference[i] for i in rows])
                expected[""].append(a)
                expected["reference_"].append(b)
                expected["delta_"].append(a - b)
            for prefix, samples in expected.items():
                bounds = statistics.quantiles(samples, n=40, method="inclusive")
                score = report["metrics"][key]
                self.assertAlmostEqual(score[prefix + "lower"], bounds[0])
                self.assertAlmostEqual(score[prefix + "upper"], bounds[-1])
                self.assertEqual(score["valid_" + prefix + "resamples"], 200)
        self.assertIsNone(report["metrics"]["r2"]["estimate"])

    def test_identical_classifiers_have_exact_zero_paired_difference(self):
        actual, prediction = list("aabbbc"), list("abcbac")
        report = summarize(actual, prediction, task_type="classification", reference=prediction)
        score = report["metrics"]["accuracy"]
        self.assertLess(score["lower"], score["upper"])
        self.assertEqual((score["delta"], score["delta_lower"], score["delta_upper"]), (0, 0, 0))
        self.assertEqual(score["valid_delta_resamples"], 1000)
        self.assertEqual(report["metrics"]["mcc"]["valid_resamples"], 0)
        self.assertIsNone(report["metrics"]["mcc"]["delta_upper"])

    def test_too_few_units_or_draws_and_undefined_statistics(self):
        for options in ({"groups": list("aaabccdd")}, {"resamples": 0}, {"resamples": 99}):
            report = summarize([0] * 8, [1] * 8, task_type="regression", **options)
            self.assertIsNone(report["metrics"]["mae"]["lower"])
            self.assertEqual(report["metrics"]["mae"]["valid_resamples"], 0)
            self.assertIsNone(report["metrics"]["r2"]["estimate"])
            self.assertIsNone(report["metrics"]["spearman"]["estimate"])
        single = summarize(["a"] * 5, ["a"] * 5, task_type="classification")["metrics"]
        self.assertIsNone(single["mcc"]["estimate"])
        self.assertIsNone(single["balanced_accuracy"]["estimate"])
        self.assertIsNone(single["accuracy"]["reference_lower"])
        self.assertEqual(single["accuracy"]["valid_reference_resamples"], 0)
        empty = summarize([], [], task_type="classification")
        self.assertEqual((empty["n"], empty["n_groups"]), (0, 0))
        self.assertIsNone(empty["metrics"]["accuracy"]["estimate"])

    def test_extreme_scale_and_json_safety(self):
        for scale in (1e-250, 1e250):
            scores = summarize([0, scale], [scale, 0], task_type="regression")["metrics"]
            self.assertAlmostEqual(scores["rmse"]["estimate"] / scale, 1)
            self.assertAlmostEqual(scores["r2"]["estimate"], -3)
        huge = [1.5e308] * 5
        report = summarize(huge, [-v for v in huge], task_type="regression", reference=huge)
        self.assertIsNone(report["metrics"]["rmse"]["estimate"])
        self.assertIsNone(report["metrics"]["rmse"]["delta"])
        json.dumps(report, allow_nan=False)

    def test_rejects_invalid_or_unaligned_columns(self):
        for options in ({"groups": []}, {"groups": [None]}, {"reference": [1, 2]}, {"resamples": -1}, {"seed": 0.1}):
            with self.assertRaises(ValueError):
                summarize([1], [1], task_type="regression", **options)
        for invalid in (None, math.nan, math.inf, 10**1000, True, "0"):
            with self.assertRaises(ValueError):
                summarize([0], [invalid], task_type="regression")
        with self.assertRaises(ValueError):
            summarize(["a"], [" "], task_type="classification")
        with self.assertRaises(ValueError):
            summarize([], [], task_type="unknown")
