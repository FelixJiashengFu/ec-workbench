"""Fast, deterministic checks of holdout diagnostics without requiring a model or RDKit."""

import json
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.validation import validate_holdout
from app.validation_diagnostics import describe
from app.validation_stats import summarize


def _identity(value):
    return value, {"C": "x", "CC": "x", "N": "x", "O": "y", "S": "z"}[value]


def _parent(value):
    return "C" if value == "CC" else value


class ValidationInsightsTests(unittest.TestCase):
    def setUp(self):
        # Only replace chemical key generation. Exercise the real parser,
        # pairing, exclusion, overlap and statistics implementation together.
        fake = SimpleNamespace(rdBase=SimpleNamespace(rdkitVersion="test"))
        self.enterContext(patch.dict(sys.modules, {"rdkit": fake}))
        self.identify = self.enterContext(patch("app.validation.structure_keys", side_effect=_identity))
        self.parent = self.enterContext(patch("app.validation._parent_key", side_effect=_parent))

    def test_pairing_units_and_overlap_use_the_same_complete_rows(self):
        current = ("smiles,group,actual,prediction\nC,g,2,1\nCC,g,1,1\nN,g,3,5\nO,h,4,9\nS,h,0,1000\n")
        other = ("smiles,group,actual,prediction\nS,h,0,\nO,h,4,2\nN,g,3,3\nCC,g,1,3\nC,g,2,1\n")
        result = validate_holdout(current, reference_csv=other, task_type="regression",
                                  training_csv="smiles\nC\nC", grouping="provided", resamples=0)
        json.dumps(result, allow_nan=False)
        self.assertEqual(self.identify.call_count, 5)
        self.assertEqual(self.parent.call_count, 5)
        rows = result["rows"]
        self.assertEqual([r["residual_a"] for r in rows], [-1, 0, 2, 5, None])
        self.assertEqual([r["residual_b"] for r in rows], [-1, 2, 0, -2, None])
        self.assertEqual(rows[0]["reference_row"], 5)
        self.assertEqual(rows[-1]["prediction"], "1000")
        self.assertIsNone(rows[-1]["estimated_a"])
        self.assertEqual(rows[-1]["excluded_reason"], "reference_prediction_blank")
        diag = result["diagnostics"]
        errors = diag["models"]["A"]
        self.assertAlmostEqual(errors["p90_absolute"], 4.1)
        self.assertEqual(errors["median_absolute"], 1.5)
        self.assertEqual(errors["max_absolute"], 5)
        self.assertEqual([errors[k] for k in ("under", "exact", "over")], [1, 1, 2])
        self.assertEqual(diag["models"]["B"]["max_absolute"], 2)
        self.assertEqual(diag["subsets"]["complete"]["loss_a"], 2)
        self.assertEqual(diag["subsets"]["unseen_parent"], {"n": 2, "loss_a": 3.5, "loss_b": 1, "delta": 2.5})
        self.assertEqual(diag["subsets"]["new_scaffold"], {"n": 1, "loss_a": 5, "loss_b": 2, "delta": 3})
        self.assertEqual(diag["units"][0], {"key": "g", "n": 3, "loss_a": 1, "loss_b": 1, "delta": 0})
        self.assertEqual(diag["equal_unit_loss"], {"n": 2, "loss_a": 3, "loss_b": 1.5, "delta": 1.5})
        self.assertEqual(result["statistics"]["metrics"]["mae"]["estimate"], 2)

    def test_confusion_matrix_uses_normalized_labels_and_distinguishes_undefined_rates(self):
        current = "smiles,actual,prediction\nC,1.0,1\nCC,1,2.0\nO,2,2\nN,3,4\nS,,1"
        other = "smiles,actual,prediction\nS,,x\nN,3,3\nO,2.0,2\nCC,1,1\nC,1,1"
        result = validate_holdout(current, reference_csv=other, task_type="classification", grouping="row")
        diag = result["diagnostics"]
        classes = {c["label"]: c for c in diag["models"]["A"]["classes"]}
        self.assertEqual(set(classes), {"1", "2", "3", "4"})
        self.assertEqual(classes["1"]["recall"], 0.5)
        self.assertAlmostEqual(classes["2"]["f1"], 2 / 3)
        self.assertIsNone(classes["3"]["precision"])
        self.assertEqual(classes["3"]["recall"], 0)
        self.assertIsNone(classes["4"]["recall"])
        self.assertEqual(classes["4"]["precision"], 0)
        self.assertEqual(result["rows"][0]["observed"], "1")
        self.assertEqual(result["rows"][1]["estimated_a"], "2")
        self.assertTrue(all(row["residual_b"] is None for row in result["rows"]))
        self.assertEqual(diag["models"]["B"]["cells"][0], {"actual": "1", "predicted": "1", "n": 2})
        self.assertEqual(diag["units"], [])
        self.assertEqual(list(diag["subsets"]), ["complete"])
        self.assertEqual(diag["subsets"]["complete"], diag["equal_unit_loss"])
        self.assertEqual(diag["equal_unit_loss"]["delta"], 0.5)

    def test_repeated_measurements_and_empty_slices_do_not_invent_scores(self):
        for attempt in range(2):
            result = validate_holdout("smiles,actual,prediction\nC,1,3\nC,2,3", task_type="regression",
                                      training_csv="smiles\nC")
            diag = result["diagnostics"]
            self.assertEqual(diag["units"], [{"key": "x", "n": 2, "loss_a": 1.5, "loss_b": None, "delta": None}])
            self.assertEqual(diag["subsets"]["new_scaffold"],
                             {"n": 0, "loss_a": None, "loss_b": None, "delta": None})
            self.assertNotIn("B", diag["models"])
            self.assertEqual(self.identify.call_count, attempt + 1)
            self.assertEqual(self.parent.call_count, attempt + 1)

    def test_many_labels_have_linear_size_output(self):
        records = [dict(included=True, observed=str(i), estimated_a="unseen", overlap="unchecked", loss_a=1)
                   for i in range(5000)]
        model = describe(records, task_type="classification", paired=False, grouping="row")["models"]["A"]
        self.assertEqual(len(model["classes"]), 5001)
        self.assertEqual(len(model["cells"]), 5000)

    def test_cancellation_stops_before_parsing_and_between_cached_rows(self):
        event = threading.Event()
        event.set()
        with self.assertRaises(InterruptedError):
            validate_holdout("", task_type="regression", cancel_event=event)
        event.clear()

        def cancel_after_first(value):
            event.set()
            return _identity(value)

        self.identify.side_effect = cancel_after_first
        with self.assertRaises(InterruptedError):
            validate_holdout("smiles,actual,prediction\nC,1,1\nC,2,3\nO,3,4", task_type="regression",
                             cancel_event=event)
        self.assertEqual(self.identify.call_count, 1)

    def test_cancellation_interrupts_long_bootstraps(self):
        check = Mock(side_effect=[None, None, InterruptedError()])
        with self.assertRaises(InterruptedError):
            summarize(list(range(5)), list(range(5)), task_type="regression", resamples=5000, check_cancel=check)
        self.assertEqual(check.call_count, 3)
