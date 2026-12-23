"""Exercise the offline example with real RDKit and scikit-learn when installed."""

import csv
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    all(importlib.util.find_spec(package) for package in ("rdkit", "sklearn")),
    "requires RDKit and scikit-learn",
)
class PairedHoldoutDemoTests(unittest.TestCase):
    def test_reproducible_predictions_use_identical_unseen_scaffolds(self):
        from app.validation_pairs import prepare_rows, structure_keys
        from app.validation_stats import summarize
        from examples.paired_holdout_demo import DATASETS, ROOT, bundle_entry, generate

        with tempfile.TemporaryDirectory() as tmp:
            for key, (filename, target, task) in DATASETS.items():
                with self.subTest(dataset=key):
                    manifest = generate(key, Path(tmp) / "first").read_bytes()
                    replay = generate(key, Path(tmp) / "replay")
                    self.assertEqual(manifest, replay.read_bytes())
                    meta = json.loads(manifest)
                    bundle = bundle_entry(replay)
                    self.assertEqual(bundle["manifest"], meta)
                    self.assertEqual((bundle["target"], bundle["task_type"]), (target, task))
                    source = ROOT / "examples" / "data" / filename
                    self.assertEqual(meta["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
                    with source.open(encoding="utf-8-sig", newline="") as f:
                        original = {r["name"]: r for r in csv.DictReader(f)}
                    train, test = meta["split"]["train"], meta["split"]["test"]
                    self.assertCountEqual([r["name"] for r in train + test], list(original))
                    test_groups = {r["scaffold"] for r in test}
                    self.assertGreaterEqual(len(test_groups), 5)
                    self.assertTrue(test_groups.isdisjoint(r["scaffold"] for r in train))
                    training = replay.parent / meta["training_csv"]["file"]
                    digest = hashlib.sha256(training.read_bytes()).hexdigest()
                    self.assertEqual(meta["training_csv"]["sha256"], digest)
                    self.assertEqual(bundle["training_csv"].encode(), training.read_bytes())
                    training_rows = list(csv.DictReader(io.StringIO(bundle["training_csv"])))
                    self.assertEqual(
                        training_rows,
                        [{"name": r["name"], "smiles": original[r["name"]]["smiles"]} for r in train],
                    )
                    pair = prepare_rows(
                        list(csv.DictReader(io.StringIO(bundle["current_csv"]))),
                        task_type=task,
                        reference=list(csv.DictReader(io.StringIO(bundle["reference_csv"])))[::-1],
                    )
                    train_keys, train_groups = zip(*(structure_keys(r["smiles"]) for r in training_rows))
                    self.assertTrue(set(train_keys).isdisjoint(pair["identities"]))
                    self.assertTrue(set(train_groups).isdisjoint(pair["scaffolds"]))
                    report = summarize(
                        pair["actual"], pair["prediction"], task_type=task,
                        reference=pair["reference"], groups=pair["groups"], resamples=100,
                    )
                    self.assertEqual(report["n"], len(test))
                    self.assertEqual(report["n_groups"], len(test_groups))
                    metric = report["metrics"]["mae" if task == "regression" else "accuracy"]
                    self.assertEqual(metric["valid_delta_resamples"], 100)
                    self.assertEqual(set(meta["outputs"]), {"morgan", "descriptors"})
                    for name, output in meta["outputs"].items():
                        path = replay.parent / output["file"]
                        field = "current_csv" if name == "descriptors" else "reference_csv"
                        self.assertEqual(bundle[field].encode(), path.read_bytes())
                        self.assertEqual(output["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                        with path.open(encoding="utf-8", newline="") as f:
                            rows = list(csv.DictReader(f))
                        self.assertEqual([r["name"] for r in rows], [r["name"] for r in test])
                        for row in rows:
                            source_row = original[row["name"]]
                            self.assertEqual(row["smiles"], source_row["smiles"])
                            self.assertEqual(float(row["actual"]), float(source_row[target]))
                            if task == "classification":
                                self.assertIn(row["prediction"], {"0", "1"})
                            else:
                                self.assertAlmostEqual(
                                    float(row["residual"]),
                                    float(row["prediction"]) - float(row["actual"]),
                                    delta=1e-12,
                                )
