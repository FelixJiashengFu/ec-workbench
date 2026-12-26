"""Portable audit fields, input fingerprints, and early training target checks."""

import json
import unittest

from app.training_record import check_targets, training_record


class TrainingRecordTests(unittest.TestCase):
    def test_digests_are_stable_sensitive_and_omit_identifying_fields(self):
        replay = dict(smiles=["CCO", "O"], task_type="regression", y=[1.234, 2.345],
                      engine="windows", seed=0, model_name="company_model", library="project_A",
                      source_dataset="/local/file.csv")

        def record(groups=("first", "second"), **changes):
            return training_record(dict(replay, **changes), list(groups), version="test", versions={})

        original = record()
        self.assertEqual(original["settings"]["seed"], 0)
        self.assertEqual(len(original["input_sha256"]), 64)
        self.assertEqual(record(model_name="copy"), original)
        self.assertNotEqual(record(y=[1.234, 2.346])["input_sha256"], original["input_sha256"])
        self.assertNotEqual(record(smiles=["O", "CCO"])["input_sha256"], original["input_sha256"])
        self.assertNotEqual(record(groups=["first", "first"])["groups_sha256"], original["groups_sha256"])
        self.assertEqual(record(seed=45)["input_sha256"], original["input_sha256"])
        raw = json.dumps(original)
        for forbidden in ("CCO", "1.234", "2.345", "project_A", "local/file", "company_model", "first"):
            self.assertNotIn(forbidden, raw)

    def test_target_errors_are_numbered_and_hide_raw_labels(self):
        for bad in (True, "", " ", -float("inf"), "nan", "1e400", None, "private", [], {}, 10 ** 500):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, r"Row 2:") as error:
                check_targets([1, bad], "regression")
            self.assertNotIn("private", str(error.exception))
        check_targets(["neutral", "charged"], "classification")
        check_targets(["-1e-3", 0, 1.2], "regression")
        with self.assertRaisesRegex(ValueError, "Row 2"):
            check_targets(["yes", None], "classification")
