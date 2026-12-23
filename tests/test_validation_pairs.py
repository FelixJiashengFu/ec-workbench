"""Paired holdout alignment checks with and without the chemistry runtime."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.validation_pairs import ACYCLIC_GROUP, prepare_rows, structure_keys


def row(smiles, actual=0, prediction=1):
    return {"name": "sample", "smiles": smiles, "actual": actual, "prediction": prediction}


class PairInputTests(unittest.TestCase):
    def test_options_empty_inputs_and_missing_rdkit(self):
        for opts in ({"grouping": "other"}, {"reference": []}):
            with self.assertRaises(ValueError):
                prepare_rows([row("C")], task_type="regression", **opts)
        with self.assertRaisesRegex(ValueError, "task_type"):
            prepare_rows([row("C")], task_type="other")
        with self.assertRaisesRegex(ValueError, "current table"):
            prepare_rows([], task_type="regression")
        with patch.dict(sys.modules, {"rdkit": None}):
            for grouping in ("row", "murcko"):
                with self.assertRaisesRegex(ValueError, "RDKit"):
                    prepare_rows([row("C")], task_type="regression", grouping=grouping)

    def test_paired_filter_keeps_source_positions_and_discloses_overlapping_exclusions(self):
        current = [
            row("C", "1.00", "1.5"), row("CO", "<3", "NaN"), row("N", 2),
            row("CCC", -3.5, 2), row("CCO", "ND", None), row("Cl", float("nan"), 0),
        ]
        baseline = [
            row("CCC", "-3.5", 3), row("Cl", None), row("C", 1, "2.0"),
            row("CO", "<3"), row("CCO", "ND"), row("N", 2, float("-inf")),
        ]
        fake = SimpleNamespace(rdBase=SimpleNamespace(rdkitVersion="stub"))
        with patch.dict(sys.modules, {"rdkit": fake}), patch(
            "app.validation_pairs.structure_keys", side_effect=lambda s: (s, ACYCLIC_GROUP)
        ):
            result = prepare_rows(current, task_type="regression", reference=baseline)
        self.assertEqual(result["actual"], [1.0, -3.5])
        self.assertEqual(result["prediction"], [1.5, 2])
        self.assertEqual(result["reference"], [2, 3])
        self.assertEqual(result["indices"], [0, 3])
        self.assertEqual(result["reference_indices"], [2, 0])
        self.assertEqual(result["all_reference_indices"], [2, 3, 5, 0, 4, 1])
        self.assertEqual(result["identities"], tuple(r["smiles"] for r in current))
        self.assertEqual(result["scaffolds"], (ACYCLIC_GROUP,) * 6)
        self.assertEqual(result["groups"], [ACYCLIC_GROUP] * 2)
        audit = result["audit"]
        self.assertEqual((audit["n_input"], audit["n_evaluated"], audit["n_excluded"]), (6, 2, 4))
        self.assertEqual((audit["n_groups"], audit["n_acyclic"]), (1, 2))
        self.assertEqual(audit["missing_actual"], 3)
        self.assertEqual(audit["invalid_actual"], 2)
        self.assertEqual(audit["nonfinite_actual"], 1)
        self.assertEqual(audit["missing_prediction"], 2)
        self.assertEqual(audit["nonfinite_prediction"], 1)
        self.assertEqual(audit["missing_reference_prediction"], 1)
        self.assertEqual(audit["nonfinite_reference_prediction"], 1)
        json.dumps(result, allow_nan=False)


@unittest.skipUnless(importlib.util.find_spec("rdkit"), "requires RDKit")
class ChemistryPairTests(unittest.TestCase):
    def test_canonical_alignment_ignores_names_and_atom_maps_and_normalizes_labels(self):
        current = [row("C[C@H](F)Cl", "1.0", 0), row("CCO", " active ", "active"), row("CC", "x", "inf")]
        baseline = [row("CC", "x"), row("[OH:2][CH2:1]C", "active", "inactive"), row("C[C@H](F)Cl", 1)]
        baseline[0]["name"] = "another name"
        result = prepare_rows(current, task_type="classification", reference=baseline, grouping="row")
        self.assertEqual(result["indices"], [0, 1])
        self.assertEqual(result["reference_indices"], [2, 1])
        self.assertEqual(result["actual"], ["1", "active"])
        self.assertEqual(result["prediction"], ["0", "active"])
        self.assertEqual(result["reference"], ["1", "inactive"])
        self.assertIsNone(result["groups"])
        self.assertEqual(result["audit"]["n_groups"], 2)
        self.assertEqual(result["audit"]["nonfinite_prediction"], 1)
        self.assertEqual(structure_keys("[CH3:1][C@H:2]([F:3])[CH3:4]"), structure_keys("CC(C)F"))

    def test_duplicate_measurements_in_single_run_and_scaffold_pooling(self):
        rows = [row(s) for s in ("Cc1ccccc1", "Oc1ccccc1", "C1CCCCC1", "OCC", "CCO", "CCC")]
        result = prepare_rows(rows, task_type="regression")
        self.assertIsNone(result["reference"])
        self.assertIsNone(result["reference_indices"])
        self.assertIsNone(result["all_reference_indices"])
        self.assertEqual(result["indices"], list(range(6)))
        self.assertEqual(result["groups"], ["c1ccccc1", "c1ccccc1", "C1CCCCC1"] + [ACYCLIC_GROUP] * 3)
        audit = result["audit"]
        self.assertEqual((audit["n_unique"], audit["n_duplicates"]), (5, 1))
        self.assertEqual((audit["n_acyclic"], audit["n_groups"]), (3, 3))

    def test_distinct_identities_remain_unmatched_even_if_the_name_and_label_agree(self):
        for left, right in (
            ("C[C@H](F)Cl", "C[C@@H](F)Cl"), ("[13CH3]O", "CO"), ("CCN.Cl", "CCN"),
            ("CC[NH3+]", "CCN"), ("O=c1cccc[nH]1", "Oc1ccccn1"),
        ):
            with self.subTest(left=left), self.assertRaisesRegex(ValueError, "Unmatched"):
                prepare_rows([row(left)], reference=[row(right)], task_type="regression")
        a = structure_keys("F[C@H]1CCC[C@@H](Br)C1")
        b = structure_keys("F[C@@H]1CCC[C@H](Br)C1")
        self.assertNotEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])

    def test_full_table_checks_precede_exclusions(self):
        good = [row("CCO"), row("N")]
        for bad, reason in (
            ([row("OCC"), row("CCO", prediction=None)], "duplicate"),
            ([row("N")], "Unmatched"),
            ([row("N"), row("OCC", 0.0000001, None)], "labels disagree"),
            ([row("N"), row("OCC", None)], "labels disagree"),
            ([row("OCC"), row("C*", prediction=None)], "row 2"),
        ):
            for left, right in ((bad, good), (good, bad)):
                with self.subTest(rows=left), self.assertRaisesRegex(ValueError, reason):
                    prepare_rows(left, reference=right, task_type="regression")
        with self.assertRaisesRegex(ValueError, "No evaluable"):
            prepare_rows([row("C", prediction=False)], task_type="regression")

    def test_strict_single_smiles_and_scaffold_failure(self):
        for bad in (None, "", "C*", "C1", "CCO title", "CCO\nN", "C\0O", "C" * 2049):
            with self.subTest(smiles=bad), self.assertRaises(ValueError):
                structure_keys(bad)
        self.assertEqual(structure_keys("C" * 129)[1], ACYCLIC_GROUP)
        with patch("rdkit.Chem.Scaffolds.MurckoScaffold.MurckoScaffoldSmiles", side_effect=RuntimeError):
            with self.assertRaisesRegex(ValueError, "scaffold extraction failed"):
                prepare_rows([row("c1ccccc1")], task_type="regression")
