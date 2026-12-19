"""Unit tests for app/egmof_bridge.py.

The first group is dependency-free (stdlib only) and runs in bare-Python CI.
The second group needs RDKit + SELFIES and is skipped automatically otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import egmof_bridge as eb  # noqa: E402

HAS_CHEM = importlib.util.find_spec("rdkit") is not None and importlib.util.find_spec("selfies") is not None
# The chemistry CI job sets ZAO_REQUIRE_CHEM=1 so missing RDKit / SELFIES fails loudly instead of skipping.
REQUIRE_CHEM = os.environ.get("ZAO_REQUIRE_CHEM") == "1"


def load_catalog_builder():
    """Import scripts/build_egmof_bb_catalog.py (stdlib-only at module scope)."""
    spec = importlib.util.spec_from_file_location(
        "build_egmof_bb_catalog", ROOT / "scripts" / "build_egmof_bb_catalog.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def pormake_xyz(atoms: list[str], bonds: list[tuple[int, int]]) -> str:
    """Build a minimal PORMAKE-style .xyz text (coordinates are irrelevant to classification)."""
    x_idx = " ".join(str(i) for i, el in enumerate(atoms) if el == "X")
    lines = [str(len(atoms)), x_idx]
    lines += [f"{el} 0.0 0.0 0.0" for el in atoms]
    lines += [f"{i} {j} S" for i, j in bonds]
    return "\n".join(lines) + "\n"


def stub_cap(smiles_lr: str, mode: str) -> dict:
    return {
        "capped_smiles": smiles_lr.replace("[Lr]", "C(=O)O" if mode != "h" else ""),
        "cn": smiles_lr.count("[Lr]"),
        "caps_applied": f"{smiles_lr.count('[Lr]')}× -H" if mode == "h" else f"{smiles_lr.count('[Lr]')}× -COOH",
    }


def stub_decode(selfies_str: str) -> str:
    lr_count = selfies_str.count("[Lr]")
    if lr_count >= 3:
        return "[Lr]c1nc([Lr])nc([Lr])n1"
    if "[N]" in selfies_str:
        return "[Lr]c1ccc(-c2ccc([Lr])nc2)cn1"
    return "[Lr]c1ccc([Lr])cc1F"


class CatalogTests(unittest.TestCase):
    def test_catalog_integrity(self):
        cat = eb.load_bb_catalog()
        self.assertEqual(len(cat["organic_bbs"]), 248)
        self.assertEqual(len(cat["metal_nodes"]), 534)
        self.assertEqual(len(cat["metal_edges"]), 20)
        self.assertIn("E0", cat["metal_edges"])
        for bb_id, info in cat["organic_bbs"].items():
            self.assertEqual(info["cn"], info["selfies"].count("[Lr]"), bb_id)
            self.assertEqual(info["kind"], "edge" if bb_id.startswith("E") else "node", bb_id)
            self.assertIn("[Lr]", info["smiles_lr"])

    def test_missing_catalog_is_empty(self):
        cat = eb.load_bb_catalog(Path(tempfile.gettempdir()) / "nope_egmof_catalog.json")
        self.assertEqual(cat["organic_bbs"], {})


class ParseMofNameTests(unittest.TestCase):
    def test_known_components(self):
        p = eb.parse_mof_name("tbo+N10+N100+E0")
        self.assertEqual(p["topology"], "tbo")
        self.assertEqual(p["metal_sbus"], ["N100"])
        self.assertEqual(p["direct_edges"], ["E0"])
        self.assertEqual([c["token"] for c in p["organic_components"]], ["N10"])
        self.assertEqual(p["organic_components"][0]["source_kind"], "known_node")

    def test_known_edge_and_cif_suffix(self):
        p = eb.parse_mof_name("pcu+N101+E1.cif")
        self.assertEqual(p["organic_components"][0]["source_kind"], "known_edge")

    def test_novel_selfies_with_plus_inside_brackets(self):
        selfies = "[Lr][C][=N][C][Branch1][C][Lr][=N][C][Branch1][C][Lr][=N][Ring1][Branch2]"
        p = eb.parse_mof_name(f"tbo+{selfies}+N113+E0")
        comp = p["organic_components"][0]
        self.assertEqual(comp["source_kind"], "novel_node")
        self.assertEqual(comp["cn"], 3)
        self.assertIsNone(comp["smiles_lr"])

    def test_unknown_and_missing_lr(self):
        p = eb.parse_mof_name("pcu+FOO+[C][C]")
        reasons = [u["token"] for u in p["unknown_components"]]
        self.assertEqual(reasons, ["FOO", "[C][C]"])


class CliAndParsingTests(unittest.TestCase):
    def test_build_command(self):
        cmd = eb.build_egmof_rs_command("/bin/egmof-rs", "/m", "/o.csv", target=30.0, device="cpu")
        self.assertEqual(cmd[:2], ["/bin/egmof-rs", "generate"])
        self.assertIn("--output", cmd)
        self.assertEqual(cmd[cmd.index("--device") + 1], "cpu")
        self.assertEqual(cmd[cmd.index("--target") + 1], "30.0")

    def test_build_command_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            eb.build_egmof_rs_command("x", "m", "o", sampler="euler")
        with self.assertRaises(ValueError):
            eb.build_egmof_rs_command("x", "m", "o", device="cuda")

    def test_parse_csv_with_header(self):
        rows = eb.parse_egmof_csv("filename,wmse,pred_value\npcu+N101+E1,0.12,24.5\nfcu+N107+E104,0.2,\n")
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["wmse"], 0.12)
        self.assertIsNone(rows[1]["pred_value"])

    def test_parse_plain_lines(self):
        rows = eb.parse_egmof_csv("pcu+N101+E1\n# comment\nfcu+N107+E104\n")
        self.assertEqual([r["filename"] for r in rows], ["pcu+N101+E1", "fcu+N107+E104"])

    def test_parse_egmof_csv_respects_max_rows(self):
        header_csv = "filename,wmse,pred_value\n" + "\n".join(
            f"pcu+N101+E{i},0.1,{20 + i}" for i in range(10)
        )
        self.assertEqual(len(eb.parse_egmof_csv(header_csv, max_rows=3)), 3)
        self.assertEqual(eb.parse_egmof_csv(header_csv, max_rows=0), [])

        plain_lines = "\n".join(f"pcu+N101+E{i}" for i in range(10))
        self.assertEqual(len(eb.parse_egmof_csv(plain_lines, max_rows=4)), 4)

        with tempfile.TemporaryDirectory(prefix="zao-egmof-csv-") as td:
            p = Path(td) / "mofs.csv"
            p.write_text(header_csv, encoding="utf-8")
            capped = eb.parse_egmof_csv(p, max_rows=2)
            self.assertEqual([r["filename"] for r in capped], ["pcu+N101+E0", "pcu+N101+E1"])

    def test_parse_stdout_metrics(self):
        out = (
            "[TIME] Model loading              : 0.512 s\n"
            "Prop2Desc (diffusion)     : 1.253 s\n"
            "Desc2MOF  (Beam k=5)     : 6.108 s\n"
            "MOF2Desc  (+Valid+WMSE+RF): 0.048 s\n"
            "Total Generation Time     : 7.410 s\n"
            "Passed WMSE < 0.5 & valid: 55 / 64 (85.9%)\n"
            "Predicted H2 uptake: mean=24.32 g/L, std=2.94 g/L, hit_rate(+-1sigma=7.49)=96.4%\n"
        )
        m = eb.parse_egmof_stdout_metrics(out)
        self.assertAlmostEqual(m["total_gen_sec"], 7.41)
        self.assertEqual(m["passed"], 55)
        self.assertEqual(m["total"], 64)
        self.assertAlmostEqual(m["hit_rate_pct"], 96.4)
        self.assertAlmostEqual(m["pred_mean"], 24.32)


class ExtractionTests(unittest.TestCase):
    def test_dedup_and_provenance(self):
        rows = [
            {"filename": "pcu+N101+E1", "wmse": 0.3, "pred_value": 20.0},
            {"filename": "pcu+N102+E1", "wmse": 0.1, "pred_value": 25.0},
            "tbo+N10+N100+E0",
        ]
        res = eb.extract_organic_linkers(rows, cap_fn=stub_cap, decode_fn=stub_decode)
        self.assertEqual(res["summary"]["unique_linkers"], 2)
        e1 = next(l for l in res["linkers"] if l["linker_id"] == "E1")
        self.assertEqual(e1["mof_count"], 2)
        self.assertAlmostEqual(e1["best_wmse"], 0.1)
        self.assertEqual(e1["source_mofs"][0]["filename"], "pcu+N102+E1")
        self.assertAlmostEqual(e1["mean_pred_value"], 22.5)

    def test_no_dedup_keeps_each_occurrence(self):
        rows = ["pcu+N101+E1", "pcu+N102+E1"]
        res = eb.extract_organic_linkers(rows, deduplicate=False, cap_fn=stub_cap, decode_fn=stub_decode)
        self.assertEqual(res["summary"]["unique_linkers"], 2)

    def test_novel_ids_and_inspect_hook(self):
        res = eb.extract_organic_linkers(
            eb.DEMO_EGMOF_MOFS,
            cap_fn=stub_cap,
            decode_fn=stub_decode,
            inspect_fn=lambda smi, name: {"eligible": True},
        )
        ids = [l["linker_id"] for l in res["linkers"]]
        self.assertIn("Novel_N1", ids)
        self.assertEqual(res["summary"]["zao_eligible_count"], res["summary"]["unique_linkers"])

    def test_bad_capping_mode(self):
        with self.assertRaises(ValueError):
            eb.extract_organic_linkers(["pcu+N101+E1"], capping_mode="oh")

    def test_memoizes_decode_and_cap_per_unique_input(self):
        rows = [eb.DEMO_EGMOF_MOFS[i % len(eb.DEMO_EGMOF_MOFS)] for i in range(5000)]

        for deduplicate in (True, False):
            cap_calls = 0
            decode_calls = 0

            def counting_cap(smiles_lr: str, mode: str) -> dict:
                nonlocal cap_calls
                cap_calls += 1
                return stub_cap(smiles_lr, mode)

            def counting_decode(selfies_str: str) -> str:
                nonlocal decode_calls
                decode_calls += 1
                return stub_decode(selfies_str)

            batch = rows if deduplicate else rows[:60]
            res = eb.extract_organic_linkers(
                batch,
                deduplicate=deduplicate,
                cap_fn=counting_cap,
                decode_fn=counting_decode,
            )
            self.assertEqual(cap_calls, 12, f"deduplicate={deduplicate}")
            self.assertEqual(decode_calls, 3, f"deduplicate={deduplicate}")
            self.assertEqual(res["summary"]["error_count"], 0)
            if deduplicate:
                self.assertEqual(res["summary"]["unique_linkers"], 12)
            else:
                self.assertEqual(res["summary"]["unique_linkers"], sum(len(m["organic_labels"]) for m in res["mofs"]))

    def test_memoization_preserves_per_mof_errors(self):
        novel_bad = "[Lr][C][=C][Lr]"
        rows = [
            f"pcu+N101+{novel_bad}",
            f"pcu+N102+{novel_bad}",
            "pcu+N101+E1",
            "pcu+N102+E1",
        ]
        decode_calls = 0
        cap_calls = 0

        def failing_decode(selfies_str: str) -> str:
            nonlocal decode_calls
            decode_calls += 1
            raise ValueError(f"decode failed: {selfies_str}")

        def failing_cap(smiles_lr: str, mode: str) -> dict:
            nonlocal cap_calls
            cap_calls += 1
            raise ValueError(f"cap failed: {mode}")

        res = eb.extract_organic_linkers(rows, cap_fn=failing_cap, decode_fn=failing_decode)
        self.assertEqual(decode_calls, 1)
        self.assertEqual(cap_calls, 1)
        self.assertEqual(res["summary"]["error_count"], 4)
        self.assertEqual([e["filename"] for e in res["errors"]], rows)
        self.assertEqual(res["errors"][0]["error"], f"decode failed: {novel_bad}")
        self.assertEqual(res["errors"][1]["error"], f"decode failed: {novel_bad}")
        self.assertEqual(res["errors"][2]["error"], "cap failed: auto")
        self.assertEqual(res["errors"][3]["error"], "cap failed: auto")

    def test_memoization_cache_is_scoped_per_batch_and_output_is_identical(self):
        rows = [
            {"filename": "pcu+N101+E1", "wmse": 0.3, "pred_value": 20.0},
            {"filename": "pcu+N102+E1", "wmse": 0.1, "pred_value": 25.0},
        ]
        first = eb.extract_organic_linkers(
            rows,
            deduplicate=False,
            cap_fn=lambda s, m: {"capped_smiles": "AAA", "cn": 2, "caps_applied": "2× -COOH"},
            decode_fn=stub_decode,
        )
        second = eb.extract_organic_linkers(
            rows,
            deduplicate=False,
            cap_fn=lambda s, m: {"capped_smiles": "BBB", "cn": 2, "caps_applied": "2× -H"},
            decode_fn=stub_decode,
        )
        self.assertEqual([l["capped_smiles"] for l in first["linkers"]], ["AAA", "AAA"])
        self.assertEqual([l["capped_smiles"] for l in second["linkers"]], ["BBB", "BBB"])
        # Ensure records for repeated MOFs are distinct dicts and not aliased to each other
        self.assertIsNot(first["linkers"][0], first["linkers"][1])

    def test_memoizes_inspect_fn_and_caps_svg_rendering(self):
        # 50 distinct known edges from catalog to exceed default max_svg_render=36
        cat = eb.load_bb_catalog()
        edge_ids = sorted(k for k in cat["organic_bbs"] if k.startswith("E"))[:50]
        self.assertEqual(len(edge_ids), 50)
        distinct_mofs = [f"pcu+N101+{eid}" for eid in edge_ids]

        calls: list[tuple[str, bool]] = []

        def tracking_inspect(smi: str, name: str, render_svg: bool = True) -> dict:
            calls.append((smi, render_svg))
            return {
                "name": name,
                "smiles": smi,
                "eligible": True,
                "svg": f"<svg>{name}</svg>" if render_svg else None,
            }

        # Default cap is 36
        res = eb.extract_organic_linkers(
            distinct_mofs,
            cap_fn=lambda s, m: {"capped_smiles": s, "cn": 2, "caps_applied": "2× -COOH"},
            decode_fn=stub_decode,
            inspect_fn=tracking_inspect,
        )
        self.assertEqual(len(res["linkers"]), 50)
        svg_rendered = [l for l in res["linkers"] if l["inspection"]["svg"] is not None]
        svg_skipped = [l for l in res["linkers"] if l["inspection"]["svg"] is None]
        self.assertEqual(len(svg_rendered), eb.DEFAULT_MAX_SVG_RENDER)
        self.assertEqual(len(svg_skipped), 50 - eb.DEFAULT_MAX_SVG_RENDER)
        self.assertEqual(res["summary"]["zao_eligible_count"], 50)
        self.assertEqual(sum(1 for _, flag in calls if flag), eb.DEFAULT_MAX_SVG_RENDER)
        self.assertEqual(sum(1 for _, flag in calls if not flag), 50 - eb.DEFAULT_MAX_SVG_RENDER)

        # Memoization by capped_smiles when deduplicate=False
        calls.clear()
        repeated_mofs = ["pcu+N101+E1"] * 10
        res_dup = eb.extract_organic_linkers(
            repeated_mofs,
            deduplicate=False,
            cap_fn=stub_cap,
            decode_fn=stub_decode,
            inspect_fn=tracking_inspect,
            max_svg_render=3,
        )
        self.assertEqual(len(res_dup["linkers"]), 10)
        # Reuse the inspection across the cap, stripping SVG on later copies.
        self.assertEqual(len(calls), 1)
        self.assertEqual([flag for _, flag in calls], [True])
        self.assertTrue(all(l["inspection"]["svg"] is not None for l in res_dup["linkers"][:3]))
        self.assertTrue(all(l["inspection"]["svg"] is None for l in res_dup["linkers"][3:]))
        # Memoized dicts must not be aliased
        self.assertIsNot(res_dup["linkers"][0]["inspection"], res_dup["linkers"][1]["inspection"])

        # Backward compatibility with legacy 2-argument inspect_fn(smi, name)
        legacy_calls = 0

        def legacy_inspect(smi: str, name: str) -> dict:
            nonlocal legacy_calls
            legacy_calls += 1
            return {"eligible": True, "svg": f"<svg>{name}</svg>"}

        res_legacy = eb.extract_organic_linkers(
            repeated_mofs,
            deduplicate=False,
            cap_fn=stub_cap,
            decode_fn=stub_decode,
            inspect_fn=legacy_inspect,
            max_svg_render=2,
        )
        self.assertEqual(legacy_calls, 1)
        self.assertTrue(all(l["inspection"]["svg"] is not None for l in res_legacy["linkers"][:2]))
        self.assertTrue(all(l["inspection"]["svg"] is None for l in res_legacy["linkers"][2:]))

    def test_memoizes_inspect_fn_by_capped_smiles_and_caps_svg_previews(self):
        # 50 MOFs using 2 distinct known linkers -> with deduplicate=False, 50 linker records
        rows = [
            f"pcu+N101+{'E1' if i % 2 == 0 else 'E2'}"
            for i in range(50)
        ]
        inspect_calls: list[tuple[str, str, bool]] = []

        def counting_inspect(smi: str, name: str, *, include_svg: bool = True) -> dict:
            inspect_calls.append((smi, name, include_svg))
            return {
                "name": name,
                "smiles": smi,
                "eligible": True,
                "mw": 166.13,
                "svg": f"<svg>{name}</svg>" if include_svg else None,
            }

        res = eb.extract_organic_linkers(
            rows,
            deduplicate=False,
            cap_fn=stub_cap,
            decode_fn=stub_decode,
            inspect_fn=counting_inspect,
            max_svg_render=36,
        )
        # Only 2 unique capped_smiles -> inspect_fn runs only twice despite 50 output linkers.
        self.assertEqual(len(inspect_calls), 2)
        self.assertEqual(res["summary"]["unique_linkers"], 50)
        self.assertEqual(res["summary"]["zao_eligible_count"], 50)
        self.assertEqual(res["summary"]["svg_preview_limit"], 36)
        self.assertEqual(res["summary"]["svg_preview_count"], 36)

        with_svg = [l for l in res["linkers"] if l["inspection"]["svg"] is not None]
        without_svg = [l for l in res["linkers"] if l["inspection"]["svg"] is None]
        self.assertEqual(len(with_svg), 36)
        self.assertEqual(len(without_svg), 14)
        self.assertEqual([l["index"] for l in with_svg], list(range(36)))
        # Ensure per-linker inspection dicts are not aliased
        self.assertIsNot(res["linkers"][0]["inspection"], res["linkers"][2]["inspection"])

    def test_svg_preview_limit_skips_svg_for_novel_linkers_past_cap(self):
        # 45 unique linkers via stub_cap returning unique SMILES per row
        rows = [f"pcu+N101+[Lr]{'[C]' * (i + 1)}[Lr]" for i in range(45)]
        svg_true_calls = 0
        svg_false_calls = 0

        def unique_decode(selfies_str: str) -> str:
            return f"[Lr]{'C' * selfies_str.count('[C]')}[Lr]"

        def counting_inspect(smi: str, name: str, *, include_svg: bool = True) -> dict:
            nonlocal svg_true_calls, svg_false_calls
            if include_svg:
                svg_true_calls += 1
            else:
                svg_false_calls += 1
            return {
                "name": name,
                "smiles": smi,
                "eligible": True,
                "mw": 150.0,
                "svg": "<svg/>" if include_svg else None,
            }

        res = eb.extract_organic_linkers(
            rows,
            deduplicate=True,
            cap_fn=stub_cap,
            decode_fn=unique_decode,
            inspect_fn=counting_inspect,
            max_svg_render=36,
        )
        self.assertEqual(svg_true_calls, 36)
        self.assertEqual(svg_false_calls, 9)
        self.assertEqual(res["summary"]["zao_eligible_count"], 45)
        self.assertEqual(res["summary"]["svg_preview_limit"], 36)
        self.assertEqual(res["summary"]["svg_preview_count"], 36)
        self.assertIsNotNone(res["linkers"][35]["inspection"]["svg"])
        self.assertIsNone(res["linkers"][36]["inspection"]["svg"])

    def test_legacy_two_arg_inspect_fn_still_respects_svg_preview_limit(self):
        rows = [f"pcu+N101+[Lr]{'[C]' * (i + 1)}[Lr]" for i in range(5)]

        def unique_decode(selfies_str: str) -> str:
            return f"[Lr]{'C' * selfies_str.count('[C]')}[Lr]"

        res = eb.extract_organic_linkers(
            rows,
            cap_fn=stub_cap,
            decode_fn=unique_decode,
            inspect_fn=lambda smi, name: {"eligible": True, "svg": f"<svg>{name}</svg>"},
            max_svg_render=2,
        )
        self.assertEqual(res["summary"]["svg_preview_limit"], 2)
        self.assertEqual(res["summary"]["svg_preview_count"], 2)
        self.assertIsNotNone(res["linkers"][1]["inspection"]["svg"])
        self.assertIsNone(res["linkers"][2]["inspection"]["svg"])

    def test_lazy_module_loaders_cache_find_spec_and_preserve_errors(self):
        eb._load_selfies.cache_clear()
        eb._load_rdkit_chem.cache_clear()
        try:
            with mock.patch.object(eb.importlib.util, "find_spec", return_value=None):
                with self.assertRaises(RuntimeError) as ctx_sf:
                    eb.decode_selfies_to_smiles_lr("[Lr][C][Lr]")
                self.assertIn("缺少 selfies 库", str(ctx_sf.exception))

                with self.assertRaises(RuntimeError) as ctx_rd:
                    eb.cap_lr_smiles("[Lr]C[Lr]", "auto")
                self.assertIn("缺少 RDKit 库", str(ctx_rd.exception))

            fake_sf = types.ModuleType("selfies")
            fake_sf.decoder = lambda s: "[Lr]C[Lr]"
            with (
                mock.patch.object(eb.importlib.util, "find_spec", return_value=object()) as mock_find_spec,
                mock.patch.dict(sys.modules, {"selfies": fake_sf}),
            ):
                self.assertEqual(eb.decode_selfies_to_smiles_lr("[Lr][C][Lr]"), "[Lr]C[Lr]")
                self.assertEqual(eb.decode_selfies_to_smiles_lr("[Lr][C][C][Lr]"), "[Lr]C[Lr]")
                self.assertEqual(mock_find_spec.call_count, 1)
        finally:
            eb._load_selfies.cache_clear()
            eb._load_rdkit_chem.cache_clear()


class MetalLinkClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = load_catalog_builder()

    def test_carboxylate_node(self):
        # Zn-O-C(=O)-X : the carboxylate carbon (two O) owns the connection point
        text = pormake_xyz(["Zn", "O", "O", "C", "X"], [(0, 1), (1, 3), (2, 3), (3, 4)])
        self.assertEqual(self.builder.classify_pormake_xyz(text), "carboxylate")

    def test_porphyrin_like_carbon(self):
        text = pormake_xyz(["C", "C", "C", "X"], [(0, 1), (0, 2), (0, 3)])
        self.assertEqual(self.builder.classify_pormake_xyz(text), "carbon")

    def test_azolate_carbon(self):
        text = pormake_xyz(["C", "N", "N", "X"], [(0, 1), (0, 2), (0, 3)])
        self.assertEqual(self.builder.classify_pormake_xyz(text), "azolate")

    def test_direct_metal_and_nitrogen(self):
        self.assertEqual(self.builder.classify_pormake_xyz(pormake_xyz(["Cu", "X"], [(0, 1)])), "metal")
        self.assertEqual(self.builder.classify_pormake_xyz(pormake_xyz(["N", "C", "X"], [(0, 1), (0, 2)])), "nitrogen")

    def test_mixed_sites(self):
        text = pormake_xyz(
            ["C", "O", "O", "X", "C", "C", "X"],
            [(0, 1), (0, 2), (0, 3), (4, 5), (4, 6)],
        )
        self.assertEqual(self.builder.classify_pormake_xyz(text), "mixed")

    def test_bundled_catalog_has_metal_links(self):
        cat = eb.load_bb_catalog()
        self.assertGreaterEqual(cat["schema_version"], 2)
        for name in cat["metal_nodes"] | cat["metal_edges"]:
            self.assertIn(cat["metal_links"].get(name), eb.METAL_LINK_LABELS, name)
        # Verified against PORMAKE 0.2.2/0.2.3 geometry: N101 is a Dy2(COO)6 node, N100 an Fe porphyrin.
        self.assertEqual(cat["metal_links"]["N101"], "carboxylate")
        self.assertEqual(cat["metal_links"]["N100"], "carbon")


class CapConfidenceTests(unittest.TestCase):
    def test_assess_rules(self):
        self.assertEqual(eb.assess_cap_confidence("2× -COOH", "auto", [["carboxylate"]]), ("high", None))
        self.assertEqual(eb.assess_cap_confidence("2× -COOH", "auto", [["carbon"], ["carboxylate"]])[0], "high")
        conf, note = eb.assess_cap_confidence("2× -COOH", "cooh", [["carbon"]])
        self.assertEqual(conf, "low")
        self.assertIn("芳基/卟啉碳", note)
        self.assertEqual(eb.assess_cap_confidence("2× -COOH", "auto", [["unknown"]])[0], "unknown")
        self.assertEqual(eb.assess_cap_confidence("2× -COOH", "auto", [[]])[0], "unknown")
        # No -COOH applied, or a user-forced mode: nothing to judge.
        self.assertEqual(eb.assess_cap_confidence("2× -H", "auto", [["carbon"]]), (None, None))
        self.assertEqual(eb.assess_cap_confidence("2× -CH3", "ch3", [["carbon"]]), (None, None))

    def test_extraction_flags_non_carboxylate_nodes(self):
        res = eb.extract_organic_linkers(
            ["pcu+N101+E1", "tbo+N10+N100+E0"], cap_fn=stub_cap, decode_fn=stub_decode
        )
        by_id = {l["linker_id"]: l for l in res["linkers"]}
        self.assertEqual(by_id["E1"]["cap_confidence"], "high")
        self.assertEqual(by_id["N10"]["cap_confidence"], "low")
        self.assertEqual(res["summary"]["low_confidence_count"], 1)
        self.assertEqual(res["mofs"][1]["metal_link_classes"], ["carbon"])
        self.assertEqual(by_id["N10"]["source_mofs"][0]["metal_link_classes"], ["carbon"])

    def test_one_carboxylate_parent_is_enough(self):
        res = eb.extract_organic_linkers(
            ["tbo+N10+N100+E0", "tbo+N10+N101+E0"], cap_fn=stub_cap, decode_fn=stub_decode
        )
        self.assertEqual(res["linkers"][0]["cap_confidence"], "high")

    def test_h_mode_has_no_confidence(self):
        res = eb.extract_organic_linkers(
            ["tbo+N10+N100+E0"], capping_mode="h", cap_fn=stub_cap, decode_fn=stub_decode
        )
        self.assertIsNone(res["linkers"][0]["cap_confidence"])

    def test_catalog_without_metal_links_is_unknown(self):
        legacy = dict(eb.load_bb_catalog())
        legacy.pop("metal_links")
        res = eb.extract_organic_linkers(
            ["pcu+N101+E1"], catalog=legacy, cap_fn=stub_cap, decode_fn=stub_decode
        )
        self.assertEqual(res["linkers"][0]["cap_confidence"], "unknown")


class ConfigAndDiscoveryTests(unittest.TestCase):
    def test_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self.assertEqual(eb.load_egmof_config(ws)["egmof_rs_bin"], "")
            eb.save_egmof_config(ws, {"egmof_rs_bin": " /x/egmof-rs ", "junk": "y"})
            cfg = eb.load_egmof_config(ws)
            self.assertEqual(cfg["egmof_rs_bin"], "/x/egmof-rs")
            self.assertNotIn("junk", cfg)

    @unittest.skipIf(os.name == "nt", "shell-script mock executable is POSIX-only")
    def test_detect_with_mock_binary_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            fake = ws / "egmof-rs"
            fake.write_text("#!/bin/sh\necho egmof-rs 9.9.9\n", encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            models = ws / "models"
            models.mkdir()
            for name in eb.REQUIRED_ONNX_FILES:
                (models / name).write_text("x", encoding="utf-8")
            env = eb.detect_egmof_environment(ws, config={"egmof_rs_bin": str(fake), "models_dir": str(models)})
            self.assertTrue(env["binary_found"])
            self.assertEqual(env["binary_version"], "egmof-rs 9.9.9")
            self.assertTrue(env["models_ready"])
            self.assertFalse(env["has_rf_model"])
            self.assertEqual(env["catalog_organic_count"], 248)

    def test_detect_reports_missing_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            models = ws / "models"
            models.mkdir()
            (models / "metadata.json").write_text("{}", encoding="utf-8")
            env = eb.detect_egmof_environment(ws, config={"models_dir": str(models)}, probe_binary=False)
            if env["models_dir"] == str(models.resolve()):
                self.assertFalse(env["models_ready"])
                self.assertIn("prop2desc_unet.onnx", env["missing_model_files"])

    @unittest.skipIf(os.name == "nt", "POSIX virtual environments use symlinked interpreters")
    def test_detect_preserves_symlinked_venv_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            repo = workspace / "EGMOF"
            builder = repo / eb.EGMOF_BUILDER_RELPATH
            builder.parent.mkdir(parents=True)
            builder.touch()
            target = workspace / "python3.12"
            target.touch(mode=0o755)
            python = repo / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.symlink_to(target)
            config = {"egmof_repo_dir": str(repo), "egmof_python_bin": str(python)}

            self.assertEqual(eb.validate_egmof_config(config), {})
            detected = eb.detect_egmof_environment(workspace, config=config, probe_binary=False)
            self.assertTrue(detected["cif_builder_ready"])
            self.assertEqual(detected["egmof_python_bin"], str(python))


class BuildCifSubprocessScriptTests(unittest.TestCase):
    def _run_cif_script(
        self,
        mof_names: list[str],
        *,
        opt_engine: str = "mmff",
        fail_tokens: set[str] | None = None,
    ) -> dict:
        fail_list = sorted(fail_tokens or set())
        with tempfile.TemporaryDirectory(prefix="zao-cif-script-") as tmp:
            td = Path(tmp)
            stub_root = td / "stubs"
            (stub_root / "egmof" / "builder").mkdir(parents=True)
            (stub_root / "egmof" / "__init__.py").write_text("", encoding="utf-8")
            (stub_root / "egmof" / "builder" / "__init__.py").write_text("", encoding="utf-8")
            (stub_root / "pormake.py").write_text(
                "class Database:\n    pass\n",
                encoding="utf-8",
            )
            (stub_root / "egmof" / "builder" / "make_bbs.py").write_text(
                "import json\n"
                "from pathlib import Path\n\n"
                f"FAIL_TOKENS = set({fail_list!r})\n\n"
                "def make_bb(tok, bb_dir, engine='mmff'):\n"
                "    p = Path(bb_dir)\n"
                "    with (p / '_make_bb_calls.jsonl').open('a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps({'tok': tok, 'engine': engine}) + '\\n')\n"
                "    if tok in FAIL_TOKENS:\n"
                "        return False, ''\n"
                "    idx = sum(1 for _ in p.glob('NOVEL_BB_*.xyz')) + 1\n"
                "    bb_name = f'NOVEL_BB_{idx}'\n"
                "    (p / f'{bb_name}.xyz').write_text(tok, encoding='utf-8')\n"
                "    return True, bb_name\n",
                encoding="utf-8",
            )
            (stub_root / "egmof" / "builder" / "build_MOFs.py").write_text(
                "import json\n"
                "from pathlib import Path\n\n"
                "class FakeMof:\n"
                "    def __init__(self, resolved_name):\n"
                "        self.resolved_name = resolved_name\n"
                "    def write_cif(self, path):\n"
                "        Path(path).write_text(self.resolved_name, encoding='utf-8')\n\n"
                "def name_to_mof(resolved_name, db=None, new_bb_dir=None):\n"
                "    bb_path = Path(new_bb_dir)\n"
                "    for tok in resolved_name.split('+')[1:]:\n"
                "        if tok.startswith('NOVEL_BB_') and not (bb_path / f'{tok}.xyz').is_file():\n"
                "            raise FileNotFoundError(f'Missing BB file for {tok}')\n"
                "    with (bb_path / '_name_to_mof_calls.jsonl').open('a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(resolved_name) + '\\n')\n"
                "    return FakeMof(resolved_name)\n",
                encoding="utf-8",
            )

            script_path = td / "build_cifs_runner.py"
            req_path = td / "request.json"
            res_path = td / "result.json"
            out_dir = td / "cifs"
            bb_dir = td / "new_bbs"

            script_path.write_text(eb.build_cif_subprocess_script(), encoding="utf-8")
            req_path.write_text(
                json.dumps(
                    {
                        "mof_names": mof_names,
                        "out_dir": str(out_dir),
                        "new_bb_dir": str(bb_dir),
                        "result_json": str(res_path),
                        "opt_engine": opt_engine,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["PYTHONPATH"] = (
                f"{stub_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(stub_root)
            )
            proc = subprocess.run(
                [sys.executable, str(script_path), str(req_path)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            make_bb_log = bb_dir / "_make_bb_calls.jsonl"
            mof_log = bb_dir / "_name_to_mof_calls.jsonl"
            make_bb_calls = (
                [json.loads(line) for line in make_bb_log.read_text(encoding="utf-8").splitlines() if line]
                if make_bb_log.is_file()
                else []
            )
            name_to_mof_calls = (
                [json.loads(line) for line in mof_log.read_text(encoding="utf-8").splitlines() if line]
                if mof_log.is_file()
                else []
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "results": json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else [],
                "make_bb_calls": make_bb_calls,
                "name_to_mof_calls": name_to_mof_calls,
                "bb_files": sorted(p.name for p in bb_dir.glob("NOVEL_BB_*.xyz")) if bb_dir.is_dir() else [],
                "cif_files": sorted(p.name for p in out_dir.glob("*.cif")) if out_dir.is_dir() else [],
            }

    def test_memoizes_repeated_valid_and_failing_novel_linkers(self):
        linker_a = "[Lr][C][=C][C][Lr]"
        linker_b = "[Lr][C][=N][C][Lr]"
        bad_linker = "[Lr][Bad][Lr]"
        mof_names = [
            f"pcu+N101+{linker_a}",
            f"pcu+N102+{linker_a}",
            f"tbo+{linker_a}+{linker_a}+N100",
            f"pcu+N103+{bad_linker}",
            f"fcu+N104+{bad_linker}",
            f"pcu+N105+{linker_b}",
            "pcu+N101+E1",
        ]

        run = self._run_cif_script(mof_names, opt_engine="uff", fail_tokens={bad_linker})
        self.assertEqual(run["returncode"], 0, run["stderr"])

        # Each unique novel SELFIES token (2 valid + 1 failing) is passed to make_bb once.
        self.assertEqual(
            run["make_bb_calls"],
            [
                {"tok": linker_a, "engine": "uff"},
                {"tok": bad_linker, "engine": "uff"},
                {"tok": linker_b, "engine": "uff"},
            ],
        )
        self.assertEqual(run["bb_files"], ["NOVEL_BB_1.xyz", "NOVEL_BB_2.xyz"])
        self.assertEqual(len(run["cif_files"]), 5)

        results = run["results"]
        self.assertEqual(len(results), len(mof_names))
        self.assertEqual([r["filename"] for r in results], mof_names)

        # Valid MOFs reuse cached bb_name across MOFs and within the same MOF.
        self.assertTrue(results[0]["ok"])
        self.assertEqual(results[0]["resolved"], "pcu+N101+NOVEL_BB_1")
        self.assertTrue(results[1]["ok"])
        self.assertEqual(results[1]["resolved"], "pcu+N102+NOVEL_BB_1")
        self.assertTrue(results[2]["ok"])
        self.assertEqual(results[2]["resolved"], "tbo+NOVEL_BB_1+NOVEL_BB_1+N100")

        # Repeated failing tokens preserve exact per-MOF error entries without retrying make_bb.
        self.assertEqual(
            results[3],
            {"filename": mof_names[3], "ok": False, "error": f"Failed to build BB: {bad_linker}"},
        )
        self.assertEqual(
            results[4],
            {"filename": mof_names[4], "ok": False, "error": f"Failed to build BB: {bad_linker}"},
        )

        # Second valid linker and known catalog-only MOF continue unaffected.
        self.assertTrue(results[5]["ok"])
        self.assertEqual(results[5]["resolved"], "pcu+N105+NOVEL_BB_2")
        self.assertTrue(results[6]["ok"])
        self.assertEqual(results[6]["resolved"], "pcu+N101+E1")

    def test_shared_novel_linkers_batch_builds_each_unique_linker_once(self):
        linkers = [
            "[Lr][C][=C][C][Lr]",
            "[Lr][C][=N][C][Lr]",
            "[Lr][C][#C][C][Lr]",
        ]
        mof_names = [f"pcu+N{101 + i}+{linkers[i % len(linkers)]}" for i in range(12)]

        run_xtb = self._run_cif_script(mof_names, opt_engine="xtb")
        self.assertEqual(run_xtb["returncode"], 0, run_xtb["stderr"])
        self.assertEqual(len(run_xtb["results"]), 12)
        self.assertTrue(all(r["ok"] for r in run_xtb["results"]))
        self.assertEqual(len(run_xtb["make_bb_calls"]), 3)
        self.assertEqual(
            run_xtb["make_bb_calls"],
            [{"tok": tok, "engine": "xtb"} for tok in linkers],
        )
        self.assertEqual(run_xtb["bb_files"], ["NOVEL_BB_1.xyz", "NOVEL_BB_2.xyz", "NOVEL_BB_3.xyz"])
        for i, item in enumerate(run_xtb["results"]):
            self.assertEqual(item["resolved"], f"pcu+N{101 + i}+NOVEL_BB_{(i % 3) + 1}")

        # Separate batch runs in a fresh subprocess with its own cache and opt_engine.
        run_mmff = self._run_cif_script(mof_names[:3], opt_engine="mmff")
        self.assertEqual(run_mmff["returncode"], 0, run_mmff["stderr"])
        self.assertEqual(
            run_mmff["make_bb_calls"],
            [{"tok": tok, "engine": "mmff"} for tok in linkers],
        )


class ChemistryRequirementTests(unittest.TestCase):
    def test_chemistry_stack_present_when_required(self):
        if REQUIRE_CHEM:
            self.assertTrue(HAS_CHEM, "ZAO_REQUIRE_CHEM=1 but RDKit / SELFIES are not importable")


@unittest.skipUnless(HAS_CHEM, "RDKit + SELFIES not installed")
class ChemistryTests(unittest.TestCase):
    def test_trimesic_acid_from_n10(self):
        cat = eb.load_bb_catalog()
        res = eb.cap_lr_smiles(cat["organic_bbs"]["N10"]["smiles_lr"], "auto")
        self.assertEqual(res["capped_smiles"], "O=C(O)c1cc(C(=O)O)cc(C(=O)O)c1")
        self.assertEqual(res["caps_applied"], "3× -COOH")

    def test_amine_linker_auto_uses_h(self):
        cat = eb.load_bb_catalog()
        res = eb.cap_lr_smiles(cat["organic_bbs"]["E101"]["smiles_lr"], "auto")
        self.assertEqual(res["capped_smiles"], "NCCCCCCN")
        self.assertEqual(res["caps_applied"], "2× -H")

    def test_all_modes_on_samples(self):
        cat = eb.load_bb_catalog()
        for bb in ("N10", "E10", "E101", "E110"):
            for mode in eb.CAPPING_MODES:
                res = eb.cap_lr_smiles(cat["organic_bbs"][bb]["smiles_lr"], mode)
                self.assertNotIn("Lr", res["capped_smiles"], f"{bb}/{mode}")

    def test_all_catalog_bbs_cap_cleanly(self):
        cat = eb.load_bb_catalog()
        for bb_id, info in cat["organic_bbs"].items():
            for mode in ("auto", "h"):
                res = eb.cap_lr_smiles(info["smiles_lr"], mode)
                self.assertEqual(res["cn"], info["cn"], f"{bb_id}/{mode}")

    def test_demo_extraction_end_to_end(self):
        res = eb.extract_organic_linkers(eb.DEMO_EGMOF_MOFS, capping_mode="auto")
        self.assertEqual(res["summary"]["known_linkers"], 9)
        self.assertEqual(res["summary"]["novel_linkers"], 3)
        self.assertEqual(res["summary"]["error_count"], 0)

    def test_acyl_attachment_caps_to_glyoxylic_acid(self):
        """PORMAKE puts the carboxylate carbon in the metal node, so O=C([Lr])Ar is an alpha-keto acid."""
        cat = eb.load_bb_catalog()
        res = eb.cap_lr_smiles(cat["organic_bbs"]["E120"]["smiles_lr"], "auto")
        self.assertEqual(res["capped_smiles"], "O=C(O)C(=O)c1ccc(C(=O)O)cc1")

    def test_auto_cap_counts_match_attachment_atoms(self):
        """Across the whole catalog: C-bound [Lr] -> one -COOH, heteroatom-bound [Lr] -> one -H."""
        from rdkit import Chem

        cat = eb.load_bb_catalog()
        acid = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
        for bb_id, info in cat["organic_bbs"].items():
            mol = Chem.MolFromSmiles(info["smiles_lr"])
            lr_on_c = sum(
                1
                for atom in mol.GetAtoms()
                if atom.GetAtomicNum() == 103 and atom.GetNeighbors()[0].GetAtomicNum() == 6
            )
            res = eb.cap_lr_smiles(info["smiles_lr"], "auto")
            expected = []
            if lr_on_c:
                expected.append(f"{lr_on_c}× -COOH")
            if info["cn"] - lr_on_c:
                expected.append(f"{info['cn'] - lr_on_c}× -H")
            self.assertEqual(res["caps_applied"], ", ".join(expected), bb_id)
            capped = Chem.MolFromSmiles(res["capped_smiles"])
            self.assertIsNotNone(capped, bb_id)
            self.assertFalse(any(a.GetAtomicNum() == 103 for a in capped.GetAtoms()), bb_id)
            base = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.DeleteSubstructs(mol, Chem.MolFromSmarts("[Lr]"))))
            n_acid_before = len(base.GetSubstructMatches(acid)) if base is not None else 0
            self.assertGreaterEqual(len(capped.GetSubstructMatches(acid)) - n_acid_before, lr_on_c, bb_id)

    def test_every_mode_yields_lr_free_molecules(self):
        from rdkit import Chem

        cat = eb.load_bb_catalog()
        for bb_id, info in cat["organic_bbs"].items():
            for mode in eb.CAPPING_MODES:
                mol = Chem.MolFromSmiles(eb.cap_lr_smiles(info["smiles_lr"], mode)["capped_smiles"])
                self.assertIsNotNone(mol, f"{bb_id}/{mode}")
                self.assertFalse(any(a.GetAtomicNum() == 103 for a in mol.GetAtoms()), f"{bb_id}/{mode}")

    def test_demo_confidence_flags(self):
        res = eb.extract_organic_linkers(eb.DEMO_EGMOF_MOFS, capping_mode="auto")
        by_id = {l["linker_id"]: l for l in res["linkers"]}
        self.assertEqual(by_id["N10"]["cap_confidence"], "low")  # tbo+N10+N100: Fe porphyrin node
        self.assertEqual(by_id["E1"]["cap_confidence"], "high")  # pcu+N101: carboxylate node
        self.assertIsNone(by_id["E110"]["cap_confidence"])  # amide N attachment -> -H only

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            eb.cap_lr_smiles("c1ccccc1", "auto")
        with self.assertRaises(ValueError):
            eb.cap_lr_smiles("[Lr]c1ccccc1", "nitro")


if __name__ == "__main__":
    unittest.main()
