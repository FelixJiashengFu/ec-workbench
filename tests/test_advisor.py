"""Dependency-free unit tests for app/advisor.py and recommendation UI wiring."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from app.advisor import (
    ALLOWED_SCORING_VALUES,
    CLEAN_PREVIEW_LIMIT,
    assess_predict_applicability,
    audit_dataset,
    build_hardware_profile,
    infer_csv_target_profiles,
    infer_target_profile,
    inspect_smiles_eligibility,
    inspect_smiles_rdkit_only,
    recommend_cluster_params,
    recommend_egmof_capping_mode,
    recommend_egmof_sampler_steps,
    recommend_scaffold_params,
    recommend_search_params,
)

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = ROOT / "app" / "server.py"
PREFLIGHT_CLI = ROOT / "examples" / "preflight_check.py"
INDEX_HTML = ROOT / "app" / "static" / "index.html"
APP_JS = ROOT / "app" / "static" / "app.js"


class HardwareProfileTests(unittest.TestCase):
    def test_gpu_high_24gb_profile(self):
        prof = build_hardware_profile(
            gpu={"available": True, "name": "NVIDIA GeForce RTX 4090", "vram_total_mib": 24564},
            ram={"total_gb": 32.0, "avail_gb": 24.8},
            wsl2={"available": True},
            cpu_count=16,
        )
        self.assertEqual(prof["tier"], "gpu_high")
        self.assertEqual(prof["batch_size"], 128)
        self.assertEqual(prof["chunk_size"], 2000)
        self.assertEqual(prof["n_jobs"], 8)
        self.assertEqual(prof["engine"], "wsl2")
        self.assertEqual(prof["precision"], "bfloat16")

    def test_gpu_8gb_profile_local_and_wsl2(self):
        prof_wsl = build_hardware_profile(
            gpu={"available": True, "name": "NVIDIA GeForce RTX 2080", "vram_total_mib": 8192},
            ram={"total_gb": 16.0, "avail_gb": 10.0},
            wsl2={"available": True},
            cpu_count=8,
        )
        self.assertEqual(prof_wsl["tier"], "gpu_8gb")
        self.assertEqual(prof_wsl["batch_size"], 16)
        self.assertEqual(prof_wsl["chunk_size"], 200)
        self.assertEqual(prof_wsl["n_jobs"], 4)
        self.assertEqual(prof_wsl["engine"], "wsl2")

        prof_local = build_hardware_profile(
            gpu={"available": True, "name": "NVIDIA GeForce RTX 2080", "vram_total_mib": 8192},
            ram={"total_gb": 16.0, "avail_gb": 10.0},
            wsl2={"available": False},
            cpu_count=8,
        )
        self.assertEqual(prof_local["tier"], "gpu_8gb")
        self.assertEqual(prof_local["chunk_size"], 500)
        self.assertEqual(prof_local["engine"], "windows")

    def test_apple_mps_profile(self):
        prof = build_hardware_profile(
            gpu={"available": False, "apple_mps": True},
            ram={"total_gb": 24.0, "avail_gb": 14.0},
            wsl2={"available": False},
            cpu_count=10,
        )
        self.assertEqual(prof["tier"], "apple_mps")
        self.assertEqual(prof["batch_size"], 16)
        self.assertEqual(prof["chunk_size"], 500)
        self.assertEqual(prof["n_jobs"], 5)
        self.assertEqual(prof["engine"], "windows")

    def test_cpu_only_profile(self):
        prof_low_ram = build_hardware_profile(
            gpu={"available": False},
            ram={"total_gb": 8.0, "avail_gb": 4.0},
            wsl2={"available": False},
            cpu_count=4,
        )
        self.assertEqual(prof_low_ram["tier"], "cpu_only")
        self.assertEqual(prof_low_ram["batch_size"], 8)
        self.assertEqual(prof_low_ram["chunk_size"], 200)
        self.assertEqual(prof_low_ram["n_jobs"], 2)
        self.assertEqual(prof_low_ram["engine"], "windows")

        prof_hi_ram = build_hardware_profile(
            gpu={"available": False},
            ram={"total_gb": 32.0, "avail_gb": 20.0},
            wsl2={"available": False},
            cpu_count=8,
        )
        self.assertEqual(prof_hi_ram["tier"], "cpu_only")
        self.assertEqual(prof_hi_ram["batch_size"], 16)
        self.assertEqual(prof_hi_ram["n_jobs"], 4)


class TargetInferenceTests(unittest.TestCase):
    def test_imbalanced_binary_recommends_average_precision(self):
        vals = ["0"] * 80 + ["1"] * 10
        prof = infer_target_profile(vals, column="active")
        self.assertEqual(prof["inferred_task"], "classification")
        self.assertEqual(prof["unique_count"], 2)
        self.assertTrue(prof["is_binary"])
        self.assertTrue(prof["imbalanced"])
        self.assertAlmostEqual(prof["class_balance_ratio"], 0.125, places=3)
        self.assertEqual(prof["recommended_scoring"], "average_precision")

    def test_balanced_binary_recommends_roc_auc(self):
        vals = ["active"] * 15 + ["inactive"] * 15
        prof = infer_target_profile(vals, column="label")
        self.assertEqual(prof["inferred_task"], "classification")
        self.assertTrue(prof["is_binary"])
        self.assertFalse(prof["imbalanced"])
        self.assertEqual(prof["class_balance_ratio"], 1.0)
        self.assertEqual(prof["recommended_scoring"], "roc_auc")

    def test_multiclass_recommends_f1_macro(self):
        vals = ["low", "mid", "high"] * 10
        prof = infer_target_profile(vals, column="tier")
        self.assertEqual(prof["inferred_task"], "classification")
        self.assertEqual(prof["unique_count"], 3)
        self.assertFalse(prof["is_binary"])
        self.assertEqual(prof["recommended_scoring"], "f1_macro")

    def test_continuous_regression_recommends_r2(self):
        vals = [-1.04, -0.96, -1.39, -1.66, -2.32, -3.14, -4.16, -5.06]
        prof = infer_target_profile(vals, column="logS")
        self.assertEqual(prof["inferred_task"], "regression")
        self.assertIsNone(prof["class_balance_ratio"])
        self.assertFalse(prof["imbalanced"])
        self.assertEqual(prof["recommended_scoring"], "r2")

    def test_csv_target_profiles_maps_all_candidates(self):
        rows = [
            {"smiles": "CCO", "active": "0", "logS": "-1.2"},
            {"smiles": "CCC", "active": "0", "logS": "-2.5"},
            {"smiles": "CCN", "active": "1", "logS": "-0.8"},
            {"smiles": "CCC", "active": "0", "logS": "-3.1"},
            {"smiles": "CCCC", "active": "0", "logS": "-4.0"},
        ]
        profiles = infer_csv_target_profiles(rows, ["active", "logS"])
        self.assertEqual(set(profiles.keys()), {"active", "logS"})
        self.assertEqual(profiles["active"]["inferred_task"], "classification")
        self.assertEqual(profiles["active"]["recommended_scoring"], "average_precision")
        self.assertEqual(profiles["logS"]["inferred_task"], "regression")
        self.assertEqual(profiles["logS"]["recommended_scoring"], "r2")

    def test_non_numeric_column_exits_early_after_first_invalid_key(self):
        from unittest import mock

        from app import advisor

        # 500 distinct non-numeric strings repeated 10 times (5,000 rows)
        vals = [f"label_{i}" for i in range(500)] * 10
        with mock.patch.object(
            advisor, "_parse_finite_float", wraps=advisor._parse_finite_float
        ) as spy_parse:
            prof = infer_target_profile(vals, column="notes")

        self.assertEqual(prof["inferred_task"], "classification")
        self.assertEqual(prof["unique_count"], 500)
        self.assertEqual(prof["non_empty_count"], 5000)
        self.assertEqual(prof["recommended_scoring"], "f1_macro")
        self.assertEqual(spy_parse.call_count, 1)

        # Across 5 non-numeric columns, at most 1 parse attempt per column
        rows = [
            {f"col_{c}": f"text_{c}_{i}" for c in range(5)}
            for i in range(200)
        ]
        with mock.patch.object(
            advisor, "_parse_finite_float", wraps=advisor._parse_finite_float
        ) as spy_parse:
            profiles = infer_csv_target_profiles(rows, [f"col_{c}" for c in range(5)])

        self.assertEqual(len(profiles), 5)
        self.assertLessEqual(spy_parse.call_count, 5)

    def test_target_profile_output_parity_across_types(self):
        # Empty / null-only
        empty_prof = infer_target_profile(["", "NaN", "null", "NA", "none", None], column="empty")
        self.assertEqual(
            empty_prof,
            {
                "column": "empty",
                "inferred_task": "regression",
                "unique_count": 0,
                "non_empty_count": 0,
                "is_binary": False,
                "class_balance_ratio": None,
                "imbalanced": False,
                "recommended_scoring": "r2",
            },
        )

        # Integer-like discrete multiclass (2 < unique <= 10, n >= 20, unique/n <= 0.2)
        int_cls = infer_target_profile(["0", "1", "2", "3"] * 10, column="grade")
        self.assertEqual(int_cls["inferred_task"], "classification")
        self.assertEqual(int_cls["unique_count"], 4)
        self.assertFalse(int_cls["is_binary"])
        self.assertEqual(int_cls["class_balance_ratio"], 1.0)
        self.assertFalse(int_cls["imbalanced"])
        self.assertEqual(int_cls["recommended_scoring"], "f1_macro")

        # Integer-like floats ("1.0", "2.0", "3.0") qualify as integer-like
        int_float_cls = infer_target_profile(["1.0", "2.0", "3.0"] * 10, column="tier_f")
        self.assertEqual(int_float_cls["inferred_task"], "classification")
        self.assertEqual(int_float_cls["recommended_scoring"], "f1_macro")

        # Integer-like but n < 20 -> regression
        small_int = infer_target_profile(["0", "1", "2"] * 5, column="small_int")
        self.assertEqual(small_int["inferred_task"], "regression")
        self.assertEqual(small_int["recommended_scoring"], "r2")

        # Integer-like but unique_count / n > 0.2 -> regression
        high_ratio_int = infer_target_profile(["0", "1", "2", "3", "4"] * 4, column="ratio_int")
        self.assertEqual(high_ratio_int["inferred_task"], "regression")
        self.assertEqual(high_ratio_int["recommended_scoring"], "r2")

        # Integer-like but unique_count > 10 -> regression
        many_int = infer_target_profile([str(i) for i in range(11)] * 10, column="many_int")
        self.assertEqual(many_int["inferred_task"], "regression")
        self.assertEqual(many_int["recommended_scoring"], "r2")

        # Non-integer floats with low cardinality (> 2) -> regression
        low_card_float = infer_target_profile(["1.5", "2.5", "3.5"] * 10, column="cont_low")
        self.assertEqual(low_card_float["inferred_task"], "regression")
        self.assertEqual(low_card_float["recommended_scoring"], "r2")

        # Binary non-integer floats -> classification (unique_count <= 2)
        binary_float = infer_target_profile(["1.5", "2.5"] * 10, column="bin_float")
        self.assertEqual(binary_float["inferred_task"], "classification")
        self.assertTrue(binary_float["is_binary"])
        self.assertEqual(binary_float["recommended_scoring"], "roc_auc")

        # Single unique numeric value -> classification with None balance ratio
        single_val = infer_target_profile(["42"] * 10, column="const")
        self.assertEqual(single_val["inferred_task"], "classification")
        self.assertFalse(single_val["is_binary"])
        self.assertIsNone(single_val["class_balance_ratio"])
        self.assertEqual(single_val["recommended_scoring"], "f1_macro")

        # Mixed numeric + string -> classification
        mixed = infer_target_profile(["1.0"] * 30 + ["invalid"], column="mixed")
        self.assertEqual(mixed["inferred_task"], "classification")

        # Non-finite float ("inf") -> treated as non-numeric -> classification
        with_inf = infer_target_profile(["1.0", "2.5", "3.5", "inf"] * 10, column="inf_col")
        self.assertEqual(with_inf["inferred_task"], "classification")

        # NaN/null tokens filtered out before profiling continuous values
        with_nans = infer_target_profile(["1.2", "2.5", "3.7", "nan", "NA", "null", ""] * 5, column="clean_cont")
        self.assertEqual(with_nans["inferred_task"], "regression")
        self.assertEqual(with_nans["non_empty_count"], 15)
        self.assertEqual(with_nans["unique_count"], 3)

    def test_csv_target_profiles_respects_max_rows_cap(self):
        # 6,000 rows: first 5,000 are numeric, trailing rows have non-numeric text
        rows = [{"smiles": "CCO", "y": f"{i * 0.1:.2f}"} for i in range(5200)]
        rows.extend({"smiles": "CCO", "y": "text_after_cap"} for _ in range(800))

        # Default cap (5000) scans at most 5000 rows
        default_prof = infer_csv_target_profiles(rows, ["y"])["y"]
        self.assertEqual(default_prof["non_empty_count"], 5000)
        self.assertEqual(default_prof["inferred_task"], "regression")

        # Explicit smaller cap
        small_prof = infer_csv_target_profiles(rows, ["y"], max_rows=25)["y"]
        self.assertEqual(small_prof["non_empty_count"], 25)

        # max_rows=None scans all rows
        full_prof = infer_csv_target_profiles(rows, ["y"], max_rows=None)["y"]
        self.assertEqual(full_prof["non_empty_count"], 6000)
        self.assertEqual(full_prof["inferred_task"], "classification")

        # max_rows=0 yields empty profile
        zero_prof = infer_csv_target_profiles(rows, ["y"], max_rows=0)["y"]
        self.assertEqual(zero_prof["non_empty_count"], 0)


class ClusterRecommendationTests(unittest.TestCase):
    def test_small_library_scales_down(self):
        rec = recommend_cluster_params(120)
        self.assertEqual(rec["max_molecules"], 120)
        self.assertEqual(rec["k"], 8)
        self.assertEqual(rec["pick_count"], 12)

    def test_large_library_caps_max_molecules_and_scales_k(self):
        rec = recommend_cluster_params(10_000)
        self.assertEqual(rec["max_molecules"], 4000)
        self.assertEqual(rec["k"], 20)
        self.assertEqual(rec["pick_count"], 50)


class PreflightAuditTests(unittest.TestCase):
    def test_salt_collisions_target_conflicts_and_dominant_scaffold(self):
        # 6 rows: 1 invalid, 2 salt forms of parent A with conflicting labels, 3 unique parents
        smiles = [
            "BAD_SMILES",
            "PARENT_A.Cl",
            "PARENT_A.Na",
            "PARENT_B",
            "PARENT_C",
            "PARENT_D",
        ]
        targets = ["0", "1", "0", "0", "1", "0"]

        def fake_inspect(smi: str):
            if smi == "BAD_SMILES":
                return False, "invalid_smiles", None
            parent = smi.split(".")[0]
            return True, "ok", parent

        def fake_scaffolds(parents, kind):
            # 4 unique parents: 2 share scaffold S1 (50% > 25%), 1 in S2, 1 in S3 -> 3 unique generic scaffolds
            mapping = {"PARENT_A": "S1", "PARENT_B": "S1", "PARENT_C": "S2", "PARENT_D": "S3"}
            return [mapping[p] for p in parents]

        res = audit_dataset(
            smiles,
            targets=targets,
            include_groups=True,
            inspect_fn=fake_inspect,
            scaffold_fn=fake_scaffolds,
        )
        self.assertEqual(res["total_rows"], 6)
        self.assertEqual(res["evaluated_rows"], 6)
        self.assertFalse(res["sampled"])
        self.assertEqual(res["valid_rdkit"], 5)
        self.assertEqual(res["eligible_count"], 5)
        self.assertEqual(res["failure_breakdown"], {"invalid_smiles": 1})
        self.assertEqual(res["unique_parents"], 4)
        self.assertEqual(res["salt_collision_groups"], 1)
        self.assertEqual(res["salt_collision_rows"], 2)
        self.assertEqual(res["target_conflicts"], 1)
        self.assertEqual(res["generic_scaffolds"], 3)
        self.assertEqual(res["max_scaffold_count"], 2)
        self.assertEqual(res["max_scaffold_pct"], 50.0)
        self.assertTrue(res["dominant_scaffold_warning"])
        self.assertEqual(res["recommended_cv"], 3)
        self.assertTrue(res["cv_feasible"])
        self.assertEqual(len(res["dedup_indices"]), 4)
        self.assertEqual(res["ineligible_indices"], [0])

    def test_include_groups_omitted_by_default_and_full_audit_returns_ineligible_indices(self):
        smiles = [f"BAD_{i}" if i in (2, 505) else f"MOL_{i}" for i in range(520)]

        def fake_inspect(smi: str):
            if smi.startswith("BAD_"):
                return False, "invalid_smiles", None
            return True, "ok", smi

        def fake_scaffolds(parents, kind):
            return [f"S_{i % 5}" for i in range(len(parents))]

        default_res = audit_dataset(
            smiles,
            max_rows=500,
            inspect_fn=fake_inspect,
            scaffold_fn=fake_scaffolds,
        )
        self.assertTrue(default_res["sampled"])
        self.assertNotIn("dedup_indices", default_res)
        self.assertNotIn("ineligible_indices", default_res)

        full_res = audit_dataset(
            smiles,
            max_rows=None,
            include_groups=True,
            inspect_fn=fake_inspect,
            scaffold_fn=fake_scaffolds,
        )
        self.assertFalse(full_res["sampled"])
        self.assertEqual(full_res["evaluated_rows"], 520)
        self.assertEqual(full_res["ineligible_indices"], [2, 505])
        self.assertEqual(len(full_res["dedup_indices"]), 518)
        self.assertEqual(len(full_res["dedup_parents"]), 518)

    def test_large_dataset_sampling_caps_evaluated_rows(self):
        smiles = [f"MOL_{i}" for i in range(1000)]

        def fake_inspect(smi: str):
            return True, "ok", smi

        def fake_scaffolds(parents, kind):
            return [f"S_{i % 6}" for i in range(len(parents))]

        res = audit_dataset(
            smiles,
            max_rows=100,
            inspect_fn=fake_inspect,
            scaffold_fn=fake_scaffolds,
        )
        self.assertEqual(res["total_rows"], 1000)
        self.assertEqual(res["evaluated_rows"], 100)
        self.assertTrue(res["sampled"])
        self.assertEqual(res["recommended_cv"], 5)

    def test_include_indices_without_groups_and_empty_scaffolds(self):
        smiles = ["BAD", "A.Cl", "A.Na", "B"]
        scaffold_calls: list[tuple[list[str], str]] = []

        def fake_inspect(smi: str):
            if smi == "BAD":
                return False, "invalid_smiles", None
            return True, "ok", smi.split(".")[0]

        def spy_scaffolds(parents, kind):
            scaffold_calls.append((list(parents), kind))
            return [f"{kind}_{p}" for p in parents]

        res = audit_dataset(
            smiles,
            include_indices=True,
            include_groups=False,
            scaffolds=(),
            inspect_fn=fake_inspect,
            scaffold_fn=spy_scaffolds,
        )
        self.assertEqual(scaffold_calls, [])
        self.assertEqual(res["dedup_indices"], [1, 3])
        self.assertEqual(res["ineligible_indices"], [0])
        self.assertEqual(res["generic_scaffolds"], 0)
        self.assertEqual(res["murcko_scaffolds"], 0)
        self.assertFalse(res["cv_feasible"])
        for omitted in ("dedup_parents", "gen_groups", "mur_groups"):
            self.assertNotIn(omitted, res)

    def test_include_indices_with_generic_scaffold_only(self):
        smiles = ["BAD", "A.Cl", "A.Na", "B", "C", "D"]
        scaffold_calls: list[str] = []

        def fake_inspect(smi: str):
            if smi == "BAD":
                return False, "invalid_smiles", None
            return True, "ok", smi.split(".")[0]

        def spy_scaffolds(parents, kind):
            scaffold_calls.append(kind)
            mapping = {"A": "S1", "B": "S1", "C": "S2", "D": "S3"}
            return [mapping[p] for p in parents]

        res = audit_dataset(
            smiles,
            include_indices=True,
            include_groups=False,
            scaffolds=("generic",),
            inspect_fn=fake_inspect,
            scaffold_fn=spy_scaffolds,
        )
        self.assertEqual(scaffold_calls, ["generic"])
        self.assertEqual(res["generic_scaffolds"], 3)
        self.assertEqual(res["murcko_scaffolds"], 0)
        self.assertEqual(res["max_scaffold_count"], 2)
        self.assertEqual(res["max_scaffold_pct"], 50.0)
        self.assertTrue(res["dominant_scaffold_warning"])
        self.assertEqual(res["recommended_cv"], 3)
        self.assertTrue(res["cv_feasible"])
        self.assertEqual(res["dedup_indices"], [1, 3, 4, 5])
        self.assertEqual(res["ineligible_indices"], [0])
        self.assertEqual(res["rdkit_invalid_indices"], [0])
        for omitted in ("dedup_parents", "gen_groups", "mur_groups"):
            self.assertNotIn(omitted, res)

    def test_rdkit_invalid_indices_separated_and_rdkit_only_mode_preserves_non_zao(self):
        smiles = [
            "",
            "BAD_SMILES",
            "SMALL_MW",
            "LARGE_MW",
            "ATOMS_GT_100",
            "NO_MMFF94",
            "STD_FAIL",
            "VALID_ZAO",
        ]
        names = [f"Cpd_{i}" for i in range(len(smiles))]

        def fake_inspect(smi: str):
            mapping = {
                "": (False, "empty_smiles", None),
                "BAD_SMILES": (False, "invalid_smiles", None),
                "SMALL_MW": (False, "mw_out_of_range", "SMALL_MW"),
                "LARGE_MW": (False, "mw_out_of_range", "LARGE_MW"),
                "ATOMS_GT_100": (False, "atoms_gt_100", "ATOMS_GT_100"),
                "NO_MMFF94": (False, "missing_mmff94", "NO_MMFF94"),
                "STD_FAIL": (False, "standardize_failed", None),
                "VALID_ZAO": (True, "ok", "VALID_ZAO"),
            }
            return mapping[smi]

        zao_res = audit_dataset(
            smiles,
            names=names,
            mode="zao",
            include_indices=True,
            scaffolds=(),
            inspect_fn=fake_inspect,
        )
        self.assertEqual(zao_res["ineligible_indices"], [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(zao_res["rdkit_invalid_indices"], [0, 1])
        self.assertEqual(len(zao_res["removal_preview"]), 7)
        self.assertEqual(
            zao_res["removal_preview"][0],
            {"index": 0, "name": "Cpd_0", "smiles": "", "reason": "empty_smiles"},
        )
        self.assertEqual(
            zao_res["removal_preview"][5],
            {"index": 5, "name": "Cpd_5", "smiles": "NO_MMFF94", "reason": "missing_mmff94"},
        )

        rdkit_res = audit_dataset(
            smiles,
            names=names,
            mode="rdkit_only",
            include_indices=True,
            scaffolds=(),
            inspect_fn=fake_inspect,
        )
        self.assertEqual(rdkit_res["rdkit_invalid_indices"], [0, 1])
        self.assertEqual(rdkit_res["ineligible_indices"], [0, 1])
        self.assertEqual(rdkit_res["eligible_count"], 6)
        self.assertEqual(rdkit_res["failure_breakdown"], {"empty_smiles": 1, "invalid_smiles": 1})
        self.assertEqual(
            rdkit_res["removal_preview"],
            [
                {"index": 0, "name": "Cpd_0", "smiles": "", "reason": "empty_smiles"},
                {"index": 1, "name": "Cpd_1", "smiles": "BAD_SMILES", "reason": "invalid_smiles"},
            ],
        )

        with self.assertRaises(ValueError):
            audit_dataset(smiles, mode="unknown_mode", scaffolds=(), inspect_fn=fake_inspect)

    def test_inspect_smiles_rdkit_only_skips_zao_checks(self):
        fake_chem = mock.MagicMock()
        fake_chem.MolFromSmiles.side_effect = lambda s: None if s == "INVALID" else f"mol:{s}"
        fake_chem.MolToSmiles.side_effect = lambda mol, canonical=True: mol.replace("mol:", "CAN:")
        with mock.patch("app.advisor._get_rdkit_chem", return_value=fake_chem):
            with mock.patch("app.advisor._get_eligibility_deps", side_effect=AssertionError("must not call ZAO deps")):
                self.assertEqual(inspect_smiles_rdkit_only(""), (False, "empty_smiles", None))
                self.assertEqual(inspect_smiles_rdkit_only("INVALID"), (False, "invalid_smiles", None))
                self.assertEqual(inspect_smiles_rdkit_only("C"), (True, "ok", "CAN:C"))

    def test_removal_and_duplicate_previews_are_capped_at_200(self):
        # 250 invalid + 250 duplicates of PARENT_A (plus 1 kept PARENT_A)
        smiles = [f"BAD_{i}" for i in range(250)] + [f"PARENT_A.S{i}" for i in range(251)]
        names = [f"Row_{i}" for i in range(len(smiles))]

        def fake_inspect(smi: str):
            if smi.startswith("BAD_"):
                return False, "invalid_smiles", None
            return True, "ok", smi.split(".")[0]

        res = audit_dataset(
            smiles,
            names=names,
            include_indices=True,
            scaffolds=(),
            inspect_fn=fake_inspect,
        )
        self.assertEqual(len(res["ineligible_indices"]), 250)
        self.assertEqual(len(res["rdkit_invalid_indices"]), 250)
        self.assertEqual(len(res["removal_preview"]), CLEAN_PREVIEW_LIMIT)
        self.assertEqual(res["removal_preview"][0]["index"], 0)
        self.assertEqual(res["removal_preview"][-1]["index"], CLEAN_PREVIEW_LIMIT - 1)

        self.assertEqual(res["dedup_indices"], [250])
        self.assertEqual(len(res["duplicate_preview"]), CLEAN_PREVIEW_LIMIT)
        self.assertEqual(
            res["duplicate_preview"][0],
            {
                "index": 251,
                "name": "Row_251",
                "smiles": "PARENT_A.S1",
                "parent_smiles": "PARENT_A",
                "kept_name": "Row_250",
            },
        )
        self.assertEqual(res["duplicate_preview"][-1]["index"], 251 + CLEAN_PREVIEW_LIMIT - 1)

        # When include_indices is False, preview lists are omitted even if include_groups is True
        groups_only = audit_dataset(
            smiles[:10],
            include_groups=True,
            include_indices=False,
            scaffolds=(),
            inspect_fn=fake_inspect,
        )
        self.assertIn("rdkit_invalid_indices", groups_only)
        self.assertNotIn("removal_preview", groups_only)
        self.assertNotIn("duplicate_preview", groups_only)

    def test_include_groups_default_backward_compatibility(self):
        smiles = ["BAD", "A.Cl", "B"]
        scaffold_calls: list[str] = []

        def fake_inspect(smi: str):
            if smi == "BAD":
                return False, "invalid_smiles", None
            return True, "ok", smi.split(".")[0]

        def spy_scaffolds(parents, kind):
            scaffold_calls.append(kind)
            return [f"{kind}_{p}" for p in parents]

        res = audit_dataset(
            smiles,
            include_groups=True,
            inspect_fn=fake_inspect,
            scaffold_fn=spy_scaffolds,
        )
        self.assertEqual(scaffold_calls, ["generic", "murcko"])
        self.assertEqual(res["generic_scaffolds"], 2)
        self.assertEqual(res["murcko_scaffolds"], 2)
        self.assertEqual(res["dedup_indices"], [1, 2])
        self.assertEqual(res["ineligible_indices"], [0])
        self.assertEqual(res["dedup_parents"], ["A", "B"])
        self.assertEqual(res["gen_groups"], ["generic_A", "generic_B"])
        self.assertEqual(res["mur_groups"], ["murcko_A", "murcko_B"])

    def test_cancel_event_stops_row_loop_and_skips_scaffolds(self):
        import threading

        smiles = [f"MOL_{i}" for i in range(50)]
        cancel_event = threading.Event()
        inspected: list[str] = []
        scaffold_calls: list[str] = []

        def fake_inspect(smi: str):
            inspected.append(smi)
            if len(inspected) >= 5:
                cancel_event.set()
            return True, "ok", smi

        def spy_scaffolds(parents, kind):
            scaffold_calls.append(kind)
            return list(parents)

        res = audit_dataset(
            smiles,
            inspect_fn=fake_inspect,
            scaffold_fn=spy_scaffolds,
            cancel_event=cancel_event,
        )
        self.assertEqual(len(inspected), 5)
        self.assertEqual(res["evaluated_rows"], 5)
        self.assertTrue(res["sampled"])
        self.assertEqual(scaffold_calls, [])
        self.assertEqual(res["generic_scaffolds"], 0)
        self.assertEqual(res["murcko_scaffolds"], 0)

    def test_cancel_event_set_between_generic_and_murcko_skips_murcko(self):
        import threading

        smiles = ["A", "B", "C"]
        cancel_event = threading.Event()
        scaffold_calls: list[str] = []

        def spy_scaffolds(parents, kind):
            scaffold_calls.append(kind)
            if kind == "generic":
                cancel_event.set()
            return [f"{kind}_{p}" for p in parents]

        res = audit_dataset(
            smiles,
            inspect_fn=lambda s: (True, "ok", s),
            scaffold_fn=spy_scaffolds,
            cancel_event=cancel_event,
        )
        self.assertEqual(scaffold_calls, ["generic"])
        self.assertEqual(res["generic_scaffolds"], 3)
        self.assertEqual(res["murcko_scaffolds"], 0)
        self.assertFalse(res["sampled"])

    def test_cancel_event_pre_set_exits_before_first_row(self):
        import threading

        cancel_event = threading.Event()
        cancel_event.set()
        called = False

        def fail_inspect(smi: str):
            nonlocal called
            called = True
            return True, "ok", smi

        res = audit_dataset(
            ["CCO", "CCC"],
            inspect_fn=fail_inspect,
            scaffold_fn=lambda p, k: (_ for _ in ()).throw(AssertionError("should not run scaffolds")),
            cancel_event=cancel_event,
        )
        self.assertFalse(called)
        self.assertEqual(res["evaluated_rows"], 0)
        self.assertEqual(res["pass_rate"], 0.0)
        self.assertTrue(res["sampled"])


class InspectSmilesEligibilityTests(unittest.TestCase):
    def _make_fake_deps(self):
        mol_from_smiles_calls: list[str] = []
        mol_wt_calls: list[str] = []

        class _FakeMol:
            def __init__(self, tag: str, atoms: int, mw: float, mmff: bool = True) -> None:
                self.tag = tag
                self.atoms = atoms
                self.mw = mw
                self.mmff = mmff

            def GetNumAtoms(self) -> int:
                return self.atoms

        catalog = {
            "CANON_OK": _FakeMol("CANON_OK", atoms=25, mw=220.0, mmff=True),
            "SALT.Cl": _FakeMol("SALT.Cl", atoms=30, mw=260.0, mmff=True),
            "SALT": _FakeMol("SALT", atoms=25, mw=220.0, mmff=True),
            "STD_FAIL_LOW_MW": _FakeMol("STD_FAIL_LOW_MW", atoms=8, mw=46.0, mmff=True),
            "STD_FAIL_MID_MW": _FakeMol("STD_FAIL_MID_MW", atoms=25, mw=250.0, mmff=True),
            "STD_UNPARSEABLE_RAW": _FakeMol("STD_UNPARSEABLE_RAW", atoms=25, mw=250.0, mmff=True),
            "TOO_HEAVY": _FakeMol("TOO_HEAVY", atoms=80, mw=1200.0, mmff=True),
            "TOO_MANY_ATOMS": _FakeMol("TOO_MANY_ATOMS", atoms=101, mw=500.0, mmff=True),
            "NO_MMFF": _FakeMol("NO_MMFF", atoms=25, mw=250.0, mmff=False),
        }
        std_map = {
            "CANON_OK": "CANON_OK",
            "SALT.Cl": "SALT",
            "STD_FAIL_LOW_MW": None,
            "STD_FAIL_MID_MW": None,
            "STD_UNPARSEABLE_RAW": "BROKEN_STD",
            "TOO_HEAVY": "TOO_HEAVY",
            "TOO_MANY_ATOMS": "TOO_MANY_ATOMS",
            "NO_MMFF": "NO_MMFF",
        }

        class _FakeChem:
            @staticmethod
            def MolFromSmiles(smi: str):
                mol_from_smiles_calls.append(smi)
                return catalog.get(smi)

            @staticmethod
            def AddHs(mol: _FakeMol) -> _FakeMol:
                return _FakeMol(f"{mol.tag}+H", atoms=mol.atoms, mw=mol.mw, mmff=mol.mmff)

        class _FakeDescriptors:
            @staticmethod
            def MolWt(mol: _FakeMol) -> float:
                mol_wt_calls.append(mol.tag)
                return mol.mw

        class _FakeAllChem:
            @staticmethod
            def MMFFGetMoleculeProperties(mol: _FakeMol):
                return object() if mol.mmff else None

        def _fake_standardize(smi: str):
            return std_map.get(smi)

        return (
            (_FakeChem, _FakeAllChem, _FakeDescriptors, _fake_standardize),
            mol_from_smiles_calls,
            mol_wt_calls,
        )

    def test_all_seven_reason_codes_and_skips_redundant_parses(self):
        deps, parse_calls, wt_calls = self._make_fake_deps()
        with mock.patch("app.advisor._get_eligibility_deps", return_value=deps):
            self.assertEqual(inspect_smiles_eligibility(""), (False, "empty_smiles", None))
            self.assertEqual(inspect_smiles_eligibility("NOT_A_MOL"), (False, "invalid_smiles", None))
            self.assertEqual(inspect_smiles_eligibility("STD_FAIL_LOW_MW"), (False, "mw_out_of_range", None))
            self.assertEqual(inspect_smiles_eligibility("STD_FAIL_MID_MW"), (False, "standardize_failed", None))
            self.assertEqual(inspect_smiles_eligibility("STD_UNPARSEABLE_RAW"), (False, "standardize_failed", None))
            self.assertEqual(inspect_smiles_eligibility("TOO_HEAVY"), (False, "mw_out_of_range", "TOO_HEAVY"))
            self.assertEqual(inspect_smiles_eligibility("TOO_MANY_ATOMS"), (False, "atoms_gt_100", "TOO_MANY_ATOMS"))
            self.assertEqual(inspect_smiles_eligibility("NO_MMFF"), (False, "missing_mmff94", "NO_MMFF"))

            # Already-canonical SMILES skips second MolFromSmiles and skips raw MolWt
            parse_calls.clear()
            wt_calls.clear()
            self.assertEqual(inspect_smiles_eligibility("CANON_OK"), (True, "ok", "CANON_OK"))
            self.assertEqual(parse_calls, ["CANON_OK"])
            self.assertEqual(wt_calls, ["CANON_OK+H"])

            # Non-canonical SMILES parses std once, still skips raw MolWt
            parse_calls.clear()
            wt_calls.clear()
            self.assertEqual(inspect_smiles_eligibility("SALT.Cl"), (True, "ok", "SALT"))
            self.assertEqual(parse_calls, ["SALT.Cl", "SALT"])
            self.assertEqual(wt_calls, ["SALT+H"])

            # Failed standardization computes raw MolWt once
            parse_calls.clear()
            wt_calls.clear()
            self.assertEqual(inspect_smiles_eligibility("STD_FAIL_LOW_MW"), (False, "mw_out_of_range", None))
            self.assertEqual(parse_calls, ["STD_FAIL_LOW_MW"])
            self.assertEqual(wt_calls, ["STD_FAIL_LOW_MW"])


class PredictApplicabilityTests(unittest.TestCase):
    def test_detects_ineligible_and_novel_scaffolds(self):
        preflight = {
            "evaluated_rows": 20,
            "eligible_count": 18,
            "failure_breakdown": {"mw_out_of_range": 2},
            "gen_groups": ["S1", "S2", "S_NOVEL"],
        }
        model_meta = {
            "mw_min": 118.0,
            "mw_max": 412.0,
            "generic_scaffold_count": 2,
            "training_scaffolds": ["S1", "S2"],
        }
        res = assess_predict_applicability(preflight, model_meta)
        self.assertEqual(res["evaluated_rows"], 20)
        self.assertEqual(res["eligible_count"], 18)
        self.assertEqual(res["ineligible_count"], 2)
        self.assertFalse(res["all_ineligible"])
        self.assertTrue(res["can_exclude_ineligible"])
        self.assertTrue(res["has_domain_meta"])
        self.assertEqual(res["novel_scaffold_molecules"], 1)
        self.assertEqual(res["novel_scaffold_unique"], 1)
        self.assertIn("ineligible_molecules", res["warnings"])
        self.assertIn("novel_scaffolds", res["warnings"])

    def test_evaluate_predict_applicability_statuses_and_precedence(self):
        from app.advisor import evaluate_predict_applicability, has_applicability_domain_meta

        meta = {
            "training_scaffolds": ["S_KNOWN"],
            "mw_min": 150.0,
            "mw_max": 500.0,
        }
        self.assertTrue(has_applicability_domain_meta(meta))
        self.assertFalse(has_applicability_domain_meta(None))
        self.assertFalse(has_applicability_domain_meta({"engine": "windows", "task_type": "regression"}))

        mw_map = {
            "IN_DOMAIN": 220.0,
            "NOVEL_SCAF": 250.0,
            "NOVEL_AND_HEAVY": 680.0,
            "MW_LOW": 80.0,
            "MW_HIGH": 650.0,
            "INVALID": None,
        }
        scaf_map = {
            "IN_DOMAIN": "S_KNOWN",
            "NOVEL_SCAF": "S_NEW_1",
            "NOVEL_AND_HEAVY": "S_NEW_2",
            "MW_LOW": "S_KNOWN",
            "MW_HIGH": "S_KNOWN",
            "INVALID": "",
        }
        rows = evaluate_predict_applicability(
            ["IN_DOMAIN", "NOVEL_SCAF", "NOVEL_AND_HEAVY", "MW_LOW", "MW_HIGH", "INVALID", ""],
            meta,
            mw_fn=lambda smi: mw_map.get(smi),
            scaffold_fn=lambda smis, _kind: [scaf_map.get(s, "") for s in smis],
        )
        self.assertEqual(
            rows,
            [
                {"applicability": "in_domain", "novel_scaffold": False},
                {"applicability": "novel_scaffold", "novel_scaffold": True},
                {"applicability": "novel_scaffold", "novel_scaffold": True},
                {"applicability": "mw_out_of_range", "novel_scaffold": False},
                {"applicability": "mw_out_of_range", "novel_scaffold": False},
                {"applicability": "unknown", "novel_scaffold": False},
                {"applicability": "unknown", "novel_scaffold": False},
            ],
        )

    def test_evaluate_predict_applicability_legacy_model_returns_unknown(self):
        from app.advisor import evaluate_predict_applicability

        rows = evaluate_predict_applicability(["CCO", "c1ccccc1"], {"engine": "windows"})
        self.assertEqual(
            rows,
            [
                {"applicability": "unknown", "novel_scaffold": False},
                {"applicability": "unknown", "novel_scaffold": False},
            ],
        )

    def test_evaluate_predict_applicability_dedups_custom_callbacks_and_patches(self):
        from app import advisor

        meta = {
            "training_scaffolds": ["S_KNOWN"],
            "mw_min": 100.0,
            "mw_max": 400.0,
        }
        batch = ["A", " B ", "A", "", "B", "C", "A"]

        mw_calls: list[str] = []
        scaf_calls: list[tuple[list[str], str]] = []

        def fake_mw(smi: str) -> float | None:
            mw_calls.append(smi)
            return {"A": 200.0, "B": 500.0, "C": 250.0}.get(smi)

        def fake_scaf(smis, kind: str):
            scaf_calls.append((list(smis), kind))
            return [{"A": "S_KNOWN", "B": "S_KNOWN", "C": "S_NEW"}.get(s, "") for s in smis]

        rows = advisor.evaluate_predict_applicability(batch, meta, mw_fn=fake_mw, scaffold_fn=fake_scaf)
        self.assertEqual(mw_calls, ["A", "B", "C"])
        self.assertEqual(scaf_calls, [(["A", "B", "C"], "generic")])
        expected = [
            {"applicability": "in_domain", "novel_scaffold": False},
            {"applicability": "mw_out_of_range", "novel_scaffold": False},
            {"applicability": "in_domain", "novel_scaffold": False},
            {"applicability": "unknown", "novel_scaffold": False},
            {"applicability": "mw_out_of_range", "novel_scaffold": False},
            {"applicability": "novel_scaffold", "novel_scaffold": True},
            {"applicability": "in_domain", "novel_scaffold": False},
        ]
        self.assertEqual(rows, expected)

        # Monkeypatching _default_mol_wt and _default_scaffold_groups must also use the callback path.
        mw_calls.clear()
        scaf_calls.clear()
        with (
            mock.patch.object(advisor, "_default_mol_wt", side_effect=fake_mw),
            mock.patch.object(advisor, "_default_scaffold_groups", side_effect=fake_scaf),
        ):
            patched_rows = advisor.evaluate_predict_applicability(batch, meta)
        self.assertEqual(mw_calls, ["A", "B", "C"])
        self.assertEqual(scaf_calls, [(["A", "B", "C"], "generic")])
        self.assertEqual(patched_rows, expected)

    def test_compute_applicability_features_falls_back_on_unexpected_scaffold_error(self):
        from app import advisor

        fake_chem = mock.MagicMock()
        fake_chem.MolFromSmiles.return_value = object()
        fake_desc = mock.MagicMock()
        fake_desc.MolWt.return_value = 180.0
        fake_murcko = mock.MagicMock()

        with (
            mock.patch.object(
                advisor,
                "_get_rdkit_applicability_deps",
                return_value=(fake_chem, fake_desc, fake_murcko),
            ),
            mock.patch.object(
                advisor,
                "_generic_scaffold_from_mol",
                side_effect=RuntimeError("unexpected rdkit error"),
            ),
            mock.patch.object(
                advisor,
                "_default_scaffold_groups",
                return_value=["C1CCCCC1"],
            ) as fallback_scaf,
        ):
            mws, scafs = advisor._compute_applicability_features(
                ["c1ccccc1"],
                need_mw=True,
                need_scaffold=True,
            )

        self.assertEqual(mws, {"c1ccccc1": 180.0})
        self.assertEqual(scafs, {"c1ccccc1": "C1CCCCC1"})
        fallback_scaf.assert_called_once_with(["c1ccccc1"], "generic")

    def test_evaluate_predict_applicability_single_pass_parse_and_import_counts(self):
        import builtins
        from app import advisor

        try:
            from rdkit import Chem
        except ImportError:
            self.skipTest("RDKit not installed")

        meta = {
            "training_scaffolds": ["C1CCCCC1"],
            "mw_min": 50.0,
            "mw_max": 300.0,
        }
        unique_20 = [f"{'C' * (i + 1)}c1ccccc1" for i in range(20)]
        dup_50_pct = unique_20[:10] * 2

        advisor._get_rdkit_applicability_deps.cache_clear()
        advisor._get_rdkit_standardize_deps.cache_clear()

        orig_mol_from_smiles = Chem.MolFromSmiles
        orig_import = builtins.__import__
        mol_calls = 0
        rdkit_imports = 0

        def counting_mol(*args, **kwargs):
            nonlocal mol_calls
            mol_calls += 1
            return orig_mol_from_smiles(*args, **kwargs)

        def counting_import(name, *args, **kwargs):
            nonlocal rdkit_imports
            if name == "rdkit" or name.startswith("rdkit."):
                rdkit_imports += 1
            return orig_import(name, *args, **kwargs)

        with (
            mock.patch.object(Chem, "MolFromSmiles", side_effect=counting_mol),
            mock.patch.object(builtins, "__import__", side_effect=counting_import),
        ):
            rows_0 = advisor.evaluate_predict_applicability(unique_20, meta)
            self.assertEqual(len(rows_0), 20)
            self.assertEqual(mol_calls, 20)
            self.assertEqual(rdkit_imports, 3)

            mol_calls = 0
            rdkit_imports = 0
            rows_50 = advisor.evaluate_predict_applicability(dup_50_pct, meta)
            self.assertEqual(len(rows_50), 20)
            self.assertEqual(mol_calls, 10)
            self.assertEqual(rdkit_imports, 0)
            self.assertEqual(rows_50[:10], rows_50[10:])

    def test_evaluate_predict_applicability_generic_scaffold_parity_with_zao(self):
        from app import advisor

        try:
            import zao
            from rdkit import Chem  # noqa: F401
        except ImportError:
            self.skipTest("RDKit/zao not installed")

        valid_smiles = [
            "c1ccccc1",
            "Cc1ccccc1",
            "c1ccncc1",
            "CCO",
            "CCCC(=O)O",
            "CC(=O)Oc1ccccc1C(=O)O",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "O=C1CCCCC1",
            "c1ccccc1.O",
            "c1ccccc1.[Na+].[Cl-]",
            "c1cc[nH+]cc1.[Cl-]",
            "CC(=O)[O-].[Na+]",
            "[NH3+]c1ccccc1C(=O)[O-]",
            "[13c]1ccccc1",
            "C[C@H](O)c1ccccc1",
            "c1ccccc1.c1ccncc1C",
            "[Na]c1ccccc1",
        ]
        all_smiles = [*valid_smiles, "NOT_A_VALID_SMILES"]

        mws, scafs = advisor._compute_applicability_features(
            all_smiles,
            need_mw=True,
            need_scaffold=True,
        )
        expected_zao = [str(x).strip() for x in zao.scaffold_groups(valid_smiles, scaffold="generic")]
        for smi, exp_scaf in zip(valid_smiles, expected_zao, strict=True):
            self.assertEqual(scafs[smi], exp_scaf, f"generic scaffold mismatch for {smi!r}")
            self.assertIsNotNone(mws[smi])

        self.assertIsNone(mws["NOT_A_VALID_SMILES"])
        self.assertEqual(scafs["NOT_A_VALID_SMILES"], "")

        meta = {
            "training_scaffolds": ["C1CCCCC1"],
            "mw_min": 80.0,
            "mw_max": 250.0,
        }
        single_pass_rows = advisor.evaluate_predict_applicability(valid_smiles, meta)
        callback_rows = advisor.evaluate_predict_applicability(
            valid_smiles,
            meta,
            mw_fn=advisor._default_mol_wt,
            scaffold_fn=advisor._default_scaffold_groups,
        )
        self.assertEqual(single_pass_rows, callback_rows)

    def test_legacy_model_meta_without_domain_fields_degrades_gracefully(self):
        preflight = {
            "evaluated_rows": 5,
            "eligible_count": 5,
            "failure_breakdown": {},
            "gen_groups": ["S1", "S2"],
        }
        res = assess_predict_applicability(preflight, {"n_samples": 24, "cv_scores": {"kernel": 0.85}})
        self.assertEqual(res["ineligible_count"], 0)
        self.assertFalse(res["can_exclude_ineligible"])
        self.assertFalse(res["has_domain_meta"])
        self.assertEqual(res["novel_scaffold_molecules"], 0)
        self.assertEqual(res["warnings"], [])

    def test_all_ineligible_blocks_exclusion_and_flags_all_ineligible(self):
        preflight = {
            "evaluated_rows": 3,
            "eligible_count": 0,
            "failure_breakdown": {"invalid_smiles": 3},
        }
        res = assess_predict_applicability(preflight, None)
        self.assertTrue(res["all_ineligible"])
        self.assertFalse(res["can_exclude_ineligible"])
        self.assertEqual(res["ineligible_count"], 3)


class ScaffoldRecommendationTests(unittest.TestCase):
    def test_kfold_and_shuffle_recommendations_prevent_http_400(self):
        rec_kfold = recommend_scaffold_params(3, 5, scaffold_type="generic", split_mode="kfold")
        self.assertTrue(rec_kfold["feasible"])
        self.assertEqual(rec_kfold["unique_scaffolds"], 3)
        self.assertEqual(rec_kfold["recommended_n_splits"], 3)
        self.assertEqual(rec_kfold["max_n_splits"], 3)

        rec_murcko = recommend_scaffold_params(3, 7, scaffold_type="murcko", split_mode="kfold")
        self.assertEqual(rec_murcko["unique_scaffolds"], 7)
        self.assertEqual(rec_murcko["recommended_n_splits"], 5)
        self.assertEqual(rec_murcko["max_n_splits"], 7)

        rec_shuffle = recommend_scaffold_params(2, 2, scaffold_type="generic", split_mode="shuffle")
        self.assertTrue(rec_shuffle["feasible"])
        self.assertEqual(rec_shuffle["recommended_test_size"], 0.5)
        self.assertEqual(rec_shuffle["max_test_size"], 0.5)

    def test_single_scaffold_is_infeasible(self):
        rec = recommend_scaffold_params(1, 1, scaffold_type="generic", split_mode="kfold")
        self.assertFalse(rec["feasible"])
        self.assertEqual(rec["recommended_n_splits"], 0)
        self.assertEqual(rec["warning"], "insufficient_scaffolds")


class SearchRecommendationTests(unittest.TestCase):
    def test_library_size_scales_topk_and_min_score(self):
        small = recommend_search_params(8)
        self.assertEqual(small["top_k"], 8)
        self.assertLess(small["min_score"], 0)

        medium = recommend_search_params(250)
        self.assertEqual(medium["top_k"], 12)
        self.assertAlmostEqual(medium["min_score"], 0.5)

        large = recommend_search_params(1200)
        self.assertEqual(large["top_k"], 20)
        self.assertAlmostEqual(large["min_score"], 0.65)

        xlarge = recommend_search_params(5000)
        self.assertEqual(xlarge["top_k"], 30)
        self.assertAlmostEqual(xlarge["min_score"], 0.75)


class EgmofRecommendationTests(unittest.TestCase):
    def test_sampler_steps_match_ddim_and_ddpm(self):
        ddim = recommend_egmof_sampler_steps("ddim")
        self.assertEqual(ddim["recommended_steps"], 50)
        ddpm = recommend_egmof_sampler_steps("ddpm")
        self.assertEqual(ddpm["recommended_steps"], 1000)

    def test_capping_mode_flags_low_and_unknown_confidence(self):
        high_only = [{"cap_confidence": "high"}, {"cap_confidence": "high"}]
        res_ok = recommend_egmof_capping_mode(high_only, current_mode="auto")
        self.assertFalse(res_ok["needs_review"])
        self.assertIsNone(res_ok["recommended_mode"])

        mixed = [
            {"cap_confidence": "high"},
            {"cap_confidence": "low"},
            {"cap_confidence": "unknown"},
        ]
        res_warn = recommend_egmof_capping_mode(mixed, current_mode="auto")
        self.assertTrue(res_warn["needs_review"])
        self.assertEqual(res_warn["low_confidence_count"], 1)
        self.assertEqual(res_warn["unknown_confidence_count"], 1)
        self.assertEqual(res_warn["recommended_mode"], "h")

        res_from_h = recommend_egmof_capping_mode(mixed, current_mode="h")
        self.assertEqual(res_from_h["recommended_mode"], "ch3")


class StaticWiringTests(unittest.TestCase):
    def test_server_and_cli_use_shared_advisor(self):
        server_src = SERVER_PY.read_text(encoding="utf-8")
        schemas_src = (SERVER_PY.parent / "schemas.py").read_text(encoding="utf-8")
        cli_src = PREFLIGHT_CLI.read_text(encoding="utf-8")
        self.assertIn("from .advisor import", server_src)
        self.assertIn("assess_predict_applicability", server_src)
        self.assertIn('@app.post("/api/preflight")', server_src)
        self.assertIn("model_name: str | None = None", schemas_src)
        self.assertIn("include_groups: bool = False", schemas_src)
        self.assertIn("include_indices: bool = False", schemas_src)
        self.assertIn('mode: Literal["zao", "rdkit_only"] = "zao"', schemas_src)
        self.assertIn('scaffolds: list[Literal["generic", "murcko"]] | None = None', schemas_src)
        self.assertIn("full_audit: bool = False", schemas_src)
        self.assertIn('"hardware_profile": build_hardware_profile', server_src)
        self.assertIn("return parse_molecule_table(raw_bytes, filename)", server_src)
        from app.table_import import parse_molecule_table

        table = parse_molecule_table(b"name,smiles,y\na,CCO,1.2\nb,CCN,2.1\n", "train.csv")
        self.assertEqual(table["target_profiles"], infer_csv_target_profiles(table["rows"], ["name", "y"]))
        self.assertIn("_compute_training_domain_meta", server_src)
        self.assertIn('"generic_scaffold_count"', server_src)
        self.assertIn('"training_scaffolds"', server_src)
        self.assertIn("from app.advisor import audit_dataset, inspect_smiles_eligibility", cli_src)

    def test_frontend_has_scoring_dropdown_and_inline_rec_cards(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")
        self.assertIn('id="tr-scoring"', html)
        for opt in ALLOWED_SCORING_VALUES:
            self.assertIn(f'value="{opt}"', html)
        for card_id in (
            "encode-rec-card",
            "train-rec-card",
            "predict-rec-card",
            "scaffold-rec-card",
            "egmof-rec-card",
            "search-rec-card",
            "cluster-rec-card",
        ):
            self.assertIn(f'id="{card_id}"', html)
        self.assertIn('id="pred-model-summary"', html)
        self.assertIn('id="train-hw-auto-badge"', html)
        for btn_id in (
            "btn-apply-encode-rec",
            "btn-dismiss-encode-rec",
            "btn-apply-train-rec",
            "btn-dismiss-train-rec",
            "btn-exclude-pred-ineligible",
            "btn-dismiss-predict-rec",
            "btn-apply-scaffold-rec",
            "btn-dismiss-scaffold-rec",
            "btn-apply-egmof-rec",
            "btn-dismiss-egmof-rec",
            "btn-apply-search-rec",
            "btn-dismiss-search-rec",
            "btn-apply-cluster-rec",
            "btn-dismiss-cluster-rec",
            "btn-clean-train-dataset",
            "btn-clean-encode",
            "btn-clean-scaffold",
        ):
            self.assertIn(f'id="{btn_id}"', html)
        self.assertIn('"/api/preflight"', js)
        self.assertIn("include_indices: true", js)
        self.assertIn("include_groups: false", js)
        self.assertIn("scaffolds: []", js)
        self.assertIn('scaffolds: ["generic"]', js)
        self.assertNotIn("include_groups: true", js)
        self.assertIn('id="clean-preview-dialog"', html)
        self.assertIn("function openCleanPreviewModal(", js)
        self.assertIn('mode: "rdkit_only"', js)
        self.assertIn("res.rdkit_invalid_indices", js)
        self.assertIn("dirtyFields", js)
        self.assertIn("autoApplyHardwareDefaultsIfFresh", js)
        self.assertIn("state.hardwareProfile?.chunk_size", js)


if __name__ == "__main__":
    unittest.main()
