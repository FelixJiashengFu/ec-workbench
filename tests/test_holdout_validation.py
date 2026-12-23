"""Round trips and end-to-end checks for the local holdout audit."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.holdout import build_predict_outputs
from app.validation import MAX_ROWS, read_table, validate_holdout


HEADER = "smiles,actual,prediction\n"


class HoldoutCSVTests(unittest.TestCase):
    def test_header_bom_quoted_names_spreadsheet_escape_and_training_columns(self):
        text = '\ufeff Actual , NAME,SMILES,prediction,residual\r\n-1.2,"\'=A, B",CCO,0.5,999\r\n\r\n'
        self.assertEqual(
            read_table(text, "A"),
            [{"actual": "-1.2", "name": "=A, B", "smiles": "CCO", "prediction": "0.5"}],
        )
        self.assertEqual(read_table(text, "Training", training=True), [{"name": "=A, B", "smiles": "CCO"}])
        self.assertEqual(read_table("SMILES\nCN\n", "Training", training=True), [{"smiles": "CN"}])

    def test_empty_ambiguous_malformed_and_nonrectangular_tables_are_rejected(self):
        for text in (
            "", HEADER, "smiles,prediction\nCO,1", "smiles,actual,prediction, Actual \nCO,0,1,2",
            "smiles,actual,prediction,\nCO,0,1,2", HEADER + "CO,0", HEADER + "CO,0,1,2",
            HEADER + "C\x00O,0,1", HEADER + 'CO,1,"unfinished', "smiles;prediction;actual\nCO;0;1",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "B:"):
                read_table(text, "B")

    def test_limits_apply_to_encoded_bytes_and_data_rows(self):
        text = HEADER + "CO,活性,活性"
        with patch("app.validation.MAX_CSV_BYTES", len(text)):
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                read_table(text, "A")
        with self.assertRaisesRegex(ValueError, "maximum"):
            read_table(HEADER + "C,1,1\n" * (MAX_ROWS + 1), "A")

    def test_options_and_draw_budget_are_checked_before_resampling(self):
        text = HEADER + "C,1,1\n"
        for kwargs in (
            {"seed": -1}, {"seed": 2**31}, {"seed": True},
            {"resamples": -1}, {"resamples": 99}, {"resamples": 5001}, {"resamples": 100.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_holdout(text, task_type="regression", **kwargs)
        with patch("app.validation.prepare_rows", return_value={"audit": {"n_groups": 1001}}), patch(
            "app.validation.summarize"
        ) as summarize:
            with self.assertRaisesRegex(ValueError, "draws"):
                validate_holdout(text, task_type="regression", resamples=5000)
            summarize.assert_not_called()

    def test_labeled_regression_csv_and_rows_preserve_precision_and_constant_r2_is_undefined(self):
        target = 1.23456789123456e-8
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "holdout.csv"
            for preds in ([target, target], [2.34567890123456e-8, -9999.123456789]):
                result = build_predict_outputs(
                    ["=A", "B"], ["CCO", "CCN"], preds, path,
                    targets=[target, target], task_type="regression",
                )
                self.assertIsNone(result["metrics"]["r2"])
                with path.open(encoding="utf-8", newline="") as f:
                    exported = list(csv.DictReader(f))
                self.assertEqual(exported[0]["name"], "'=A")
                for i, pred in enumerate(preds):
                    for key, value in (("actual", target), ("prediction", pred), ("residual", pred - target)):
                        self.assertEqual(result["rows"][i][key], value)
                        self.assertEqual(float(exported[i][key]), value)


@unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
class HoldoutAuditTests(unittest.TestCase):
    def test_provided_groups_and_parent_overlap_are_independent_of_strict_pairing(self):
        header = "smiles,actual,prediction,group\n"
        salt = "[NH2+]1CCC(c2ccccc2)CC1.[Cl-]"
        base = "N1CCC(c2ccccc2)CC1"
        a = header + f"{salt},0.3,0.2,run2\nOCC,2,3,run2\nN,5,,run1\n"
        b = header + f"N,5,4,run1\nCCO,2,4,run2\n{salt},0.3,0.4,run2\n"
        kwargs = dict(task_type="regression", grouping="provided", training_csv=f"smiles\n{base}\n")
        result = validate_holdout(a, reference_csv=b, **kwargs)
        self.assertEqual(result["statistics"]["n_groups"], 1)
        self.assertEqual(result["audit"]["n_groups"], 1)
        self.assertEqual(result["rows"][0]["overlap"], "same_parent")
        self.assertEqual(result["audit"]["paired_loss"], {"lower_a": 1, "equal": 1, "lower_b": 0})
        self.assertEqual(result["rows"][2]["excluded_reason"], "prediction_blank")
        self.assertEqual(result["rows"][2]["group"], "run1")
        for altered in (b.replace("run1", "run3"), b.replace("run2", ""), b.replace(salt, base)):
            with self.assertRaises(ValueError):
                validate_holdout(a, reference_csv=altered, **kwargs)
        with self.assertRaisesRegex(ValueError, "group"):
            validate_holdout(HEADER + "C,0,1", **kwargs)

    def test_numeric_classes_round_trip_without_formatting_as_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            labels = [1000001.0, 0.12345678912]
            result = build_predict_outputs(
                ["a", "b"], ["C", "N"], labels, path, targets=labels, task_type="classification",
            )
            self.assertEqual([row["prediction"] for row in result["rows"]], labels)
            text = path.read_text(encoding="utf-8")
            for header in ("predicted", "prediction"):
                check = validate_holdout(text.replace("prediction", header), task_type="classification")
                self.assertEqual(check["statistics"]["metrics"]["accuracy"]["estimate"], 1)
            with self.assertRaisesRegex(ValueError, "unique"):
                read_table("smiles,actual,predicted,prediction\nC,0,1,2", "A")

    def test_reordered_predictions_training_overlap_and_complete_case_losses(self):
        a = HEADER + "CCO,1,2\nCc1ccccc1,2,1.5\nc1ccncc1,3,5\nC1CC1,4,\nC1CCCC1,5,0\nC1CCC1,,1\n"
        b = HEADER + "C1CCC1,,0\nC1CCCC1,5,NaN\nC1CC1,4,3\nn1ccccc1,3,1.5\nOCC,1,1.5\nCc1ccccc1,2,1\n"
        training = "smiles\nOCC\nCCO\nOc1ccccc1\nC1CC1\n"
        report = validate_holdout(
            a, reference_csv=b, training_csv=training, task_type="regression", target=" logS ", seed=17,
        )
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["target"], "logS")
        self.assertEqual(report["method"]["delta"], "A - B")
        for key, text in (("current", a), ("reference", b), ("training", training)):
            self.assertEqual(report["sha256"][key], hashlib.sha256(text.encode()).hexdigest())
        audit = report["audit"]
        self.assertEqual((audit["n_input"], audit["n_evaluated"], audit["n_excluded"]), (6, 3, 3))
        for key in ("missing_actual", "missing_prediction", "missing_reference_prediction"):
            self.assertEqual(audit[key], 1)
        rows = report["rows"]
        self.assertEqual([r["row"] for r in rows], [1, 2, 3, 4, 5, 6])
        self.assertEqual([r["reference_row"] for r in rows], [5, 6, 4, 3, 2, 1])
        self.assertEqual([r["included"] for r in rows], [True] * 3 + [False] * 3)
        self.assertEqual([r["loss_delta"] for r in rows], [0.5, -0.5, 0.5, None, None, None])
        self.assertEqual(report["statistics"]["n"], 3)
        self.assertEqual(report["statistics"]["seed"], 17)
        self.assertAlmostEqual(report["statistics"]["metrics"]["mae"]["delta"], 0.5 / 3)
        self.assertIsNone(report["statistics"]["metrics"]["mae"]["lower"])
        train = report["training"]
        self.assertEqual((train["n_input"], train["n_unique"], train["n_scaffolds"]), (4, 3, 3))
        self.assertEqual(train["overlap"], {"seen_structure": 2, "shared_scaffold": 1, "new_scaffold": 3})
        self.assertEqual(train["evaluated"], {
            "seen_structure": {"n": 1, "mean_loss_a": 1, "mean_loss_b": 0.5},
            "shared_scaffold": {"n": 1, "mean_loss_a": 0.5, "mean_loss_b": 1},
            "new_scaffold": {"n": 1, "mean_loss_a": 2, "mean_loss_b": 1.5},
        })

    def test_class_support_prediction_only_labels_and_paired_errors(self):
        a = HEADER + (
            "Cc1ccccc1,active,inactive\nC1CC1,inactive,inactive\nC1CCCCC1,active,other\n"
            "CCO,0,1\nN,0,1\nC#N,99,\n"
        )
        b = HEADER + (
            "C#N,99,0\nN,0.0,1\nOCC,0,0\nC1CCCCC1,active,active\n"
            "C1CC1,inactive,novel\nCc1ccccc1,active,active\n"
        )
        report = validate_holdout(a, reference_csv=b, task_type="classification", grouping="row", resamples=100)
        self.assertEqual(report["audit"]["support"], {"0": 2, "active": 2, "inactive": 1})
        self.assertEqual(report["audit"]["unobserved_predictions"], ["1", "novel", "other"])
        self.assertEqual(report["audit"]["prediction_counts"]["A"], {"inactive": 2, "other": 1, "1": 2})
        self.assertEqual(report["audit"]["prediction_counts"]["B"], {"active": 2, "novel": 1, "0": 1, "1": 1})
        self.assertEqual(report["method"]["loss"], "misclassification")
        self.assertEqual([r["loss_delta"] for r in report["rows"]], [1, -1, 1, 1, 0, None])
        accuracy = report["statistics"]["metrics"]["accuracy"]
        self.assertEqual(accuracy["valid_delta_resamples"], 100)
        self.assertAlmostEqual(accuracy["delta"], -0.4)
        self.assertIsNone(report["training"])
        self.assertEqual({r["overlap"] for r in report["rows"]}, {"unchecked"})

    def test_generated_single_run_round_trips_and_never_infers_independent_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.csv"
            build_predict_outputs(
                ["a", "b", "c"], ["CCO", "OCC", "CCN"], [1e-8, 2e-8, 3e-8], path,
                targets=[1e-8] * 3, task_type="regression",
            )
            report = validate_holdout(path.read_text(encoding="utf-8"), task_type="regression")
        self.assertEqual(report["audit"]["n_duplicates"], 1)
        self.assertEqual(report["statistics"]["n_groups"], 1)
        self.assertEqual(report["audit"]["n_acyclic"], 3)
        self.assertIsNone(report["statistics"]["metrics"]["r2"]["estimate"])
        self.assertAlmostEqual(report["statistics"]["metrics"]["mae"]["estimate"], 1e-8, delta=1e-22)
        self.assertTrue(all(row["reference_row"] is None and row["loss_delta"] is None for row in report["rows"]))

    def test_invalid_training_structure_and_unaligned_predictions_fail_closed(self):
        text = HEADER + "CCO,1,1\n"
        with self.assertRaisesRegex(ValueError, "Training row 2"):
            validate_holdout(text, task_type="regression", training_csv="smiles\nCCO\n*\n")
        for other in ("OCC,1.0001,1", "N,1,1", "CCO,1,1\nOCC,1,1"):
            with self.subTest(reference=other), self.assertRaises(ValueError):
                validate_holdout(text, task_type="regression", reference_csv=HEADER + other)

    def test_stratum_means_stay_finite_and_preserve_subnormal_values(self):
        def table(value):
            return HEADER + "".join(f"{smi},0,{value}\n" for smi in ("C", "CC", "CCC"))

        high, low = sys.float_info.max, 5e-324
        report = validate_holdout(
            table(high), reference_csv=table(low), training_csv="smiles\nN\n", task_type="regression",
        )
        strata = report["training"]["evaluated"]["shared_scaffold"]
        self.assertEqual(strata["mean_loss_a"], high)
        self.assertEqual(strata["mean_loss_b"], low)
        json.dumps(report, allow_nan=False)
