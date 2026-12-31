"""Offline chemistry checks with the actual RDKit package and no model weights."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import subprocess
import sys
import unittest
from unittest import mock

HAS_STUDIO = all(importlib.util.find_spec(p) is not None for p in ("fastapi", "multipart", "rdkit"))
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


class StudioWorkerModuleTests(unittest.TestCase):
    def test_worker_module_has_no_web_framework_imports(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import app.studio_worker, sys; assert 'fastapi' not in sys.modules and 'pydantic' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_binary_framing_round_trip_and_eof_handling(self):
        from app import studio_worker

        binary_payload = b"\x00\x01\r\n$$$$\n\xff" + (b"A" * 1024)
        req_buf = io.BytesIO()
        studio_worker.write_request(req_buf, ".sdf", binary_payload)
        req_buf.seek(0)
        self.assertEqual(studio_worker.read_request(req_buf), (".sdf", binary_payload))
        self.assertIsNone(studio_worker.read_request(req_buf))

        resp_buf = io.BytesIO()
        studio_worker.write_response(resp_buf, 0, binary_payload)
        resp_buf.seek(0)
        self.assertEqual(studio_worker.read_response(resp_buf), (0, binary_payload))
        self.assertIsNone(studio_worker.read_response(resp_buf))

        truncated = io.BytesIO(b"\x00\x04")
        with self.assertRaises(EOFError):
            studio_worker.read_request(truncated)

    def test_worker_dispatches_largest_fragment_and_validates_batch(self):
        from app import studio_worker

        with self.assertRaises(studio_worker.InputError):
            studio_worker._worker("largest_fragment", json.dumps({"molecules": []}).encode())

        captured = []

        def fake_largest_fragment(batch):
            captured.append([(m.name, m.smiles) for m in batch.molecules])
            return {
                "rows": [
                    {
                        "index": 0,
                        "name": batch.molecules[0].name,
                        "smiles": "CCN",
                        "canonical": "CCN",
                        "valid": True,
                        "changed": True,
                    }
                ]
            }

        with mock.patch.object(studio_worker, "_largest_fragment", side_effect=fake_largest_fragment):
            raw = studio_worker._worker(
                "largest_fragment",
                json.dumps({"molecules": [{"name": "AmineHCl", "smiles": "CCN.Cl"}]}).encode(),
            )
        self.assertEqual(captured, [[("AmineHCl", "CCN.Cl")]])
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["rows"][0]["smiles"], "CCN")
        self.assertTrue(parsed["rows"][0]["changed"])

    def test_worker_dispatches_standardize_and_validates_flags(self):
        from app import studio_worker

        for bad in (
            {"molecules": []},
            {"molecules": [{"smiles": "CCO"}], "strip_salts": "yes"},
            {"molecules": [{"smiles": "CCO"}], "neutralize": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(studio_worker.InputError):
                studio_worker._worker("standardize", json.dumps(bad).encode())

        captured = []

        def fake_standardize(req):
            captured.append(([(m.name, m.smiles) for m in req.molecules], req.strip_salts, req.neutralize))
            return {
                "rows": [
                    {
                        "index": 0,
                        "name": req.molecules[0].name,
                        "smiles": "CC(=O)O",
                        "canonical": "CC(=O)O",
                        "valid": True,
                        "changed": True,
                        "charge_before": 0,
                        "charge_after": 0,
                        "neutralized": True,
                        "permanently_charged": False,
                    }
                ]
            }

        with mock.patch.object(studio_worker, "_standardize", side_effect=fake_standardize):
            raw = studio_worker._worker(
                "standardize",
                json.dumps({
                    "molecules": [{"name": "NaAcetate", "smiles": "CC(=O)[O-].[Na+]"}],
                    "strip_salts": True,
                    "neutralize": True,
                }).encode(),
            )
        self.assertEqual(captured, [([("NaAcetate", "CC(=O)[O-].[Na+]")], True, True)])
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["rows"][0]["canonical"], "CC(=O)O")
        self.assertEqual(parsed["rows"][0]["charge_after"], 0)
        self.assertTrue(parsed["rows"][0]["neutralized"])
        self.assertFalse(parsed["rows"][0]["permanently_charged"])


@unittest.skipUnless(HAS_STUDIO, "needs FastAPI, python-multipart and RDKit")
class StudioChemistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import studio
        from rdkit import Chem

        cls.studio, cls.chem = studio, Chem

    @classmethod
    def tearDownClass(cls):
        cls.studio._POOL.shutdown()

    def analyze(self, *smiles, **params):
        req = self.studio.Analysis(molecules=[{"smiles": s} for s in smiles], **params)
        return self.studio._analyze(req)["rows"]

    def test_reference_similarity_and_substructure_are_independent(self):
        rows = self.analyze(ASPIRIN, "OCC", "CCO", "CO", query="CCO", smarts="C(=O)O", fingerprints=True)
        aspirin, alcohol, repeat, other = rows
        self.assertEqual(aspirin["formula"], "C9H8O4")
        self.assertAlmostEqual(aspirin["mw"], 180.16, places=2)
        self.assertAlmostEqual(aspirin["exact_mass"], 180.04226, places=4)
        self.assertEqual(aspirin["inchikey"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N")
        self.assertEqual(aspirin["scaffold"], "c1ccccc1")
        self.assertEqual((aspirin["hba"], aspirin["hbd"], aspirin["lipinski_violations"]), (3, 1, 0))
        self.assertGreater(aspirin["qed"], 0.5)
        self.assertTrue(aspirin["match"])
        self.assertEqual(len(aspirin["matched_atoms"]), 3)
        self.assertIn("<svg", aspirin["svg"])
        self.assertIn("<ellipse", aspirin["svg"])
        self.assertFalse(alcohol["match"])
        self.assertEqual(alcohol["similarity"], 1.0)
        self.assertEqual(repeat["duplicate_of"], 1)
        self.assertEqual(alcohol["bits"], repeat["bits"])
        self.assertTrue(all(0 <= bit < 2048 for bit in alcohol["bits"]))
        self.assertLess(other["similarity"], 1.0)

    def test_enantiomers_and_salts_are_preserved_and_alerts_are_advisory(self):
        smiles = "C[C@H](Cl)Br"
        a, b, unknown, catechol, salt = self.analyze(
            smiles, "C[C@@H](Cl)Br", "CC(Cl)Br", "Oc1ccccc1O", "[Na+].[Cl-]", query=smiles, draw=False
        )
        self.assertIsNone(b["duplicate_of"])
        self.assertLess(b["similarity"], a["similarity"])
        self.assertEqual((a["unspecified_stereo"], unknown["unspecified_stereo"]), (0, 1))
        self.assertNotEqual(a["inchikey"], b["inchikey"])
        self.assertTrue(catechol["valid"])
        self.assertTrue(any("catechol" in alert for alert in catechol["alerts"]))
        self.assertEqual(catechol["svg"], "")
        self.assertNotIn("bits", catechol)
        self.assertIsNone(catechol["match"])
        self.assertIn(".", salt["canonical"])
        self.assertEqual(salt["charge"], 0)

    def test_invalid_molecules_remain_aligned_and_duplicate_zero_is_not_lost(self):
        good, *bad, repeat = self.analyze("CO", "", "*", "CC trailing title", "C" * 129, "C\0O", "C1", "OC")
        self.assertTrue(good["valid"])
        self.assertIsNone(good["similarity"])
        self.assertEqual(repeat["index"], 7)
        self.assertEqual(repeat["duplicate_of"], 0)
        for row in bad:
            self.assertFalse(row["valid"])
            self.assertTrue(row["error"])

    def test_invalid_query_does_not_silently_turn_off_filtering(self):
        for params in ({"query": "C1"}, {"smarts": "["}, {"smarts": "C" * 65}, {"smarts": "C X"}):
            with self.subTest(params=params), self.assertRaises(self.studio.InputError):
                self.analyze("CO", **params)

    def test_draw_matches_analyze_svg_with_optional_smarts_highlight(self):
        plain = self.studio._draw(self.studio.DrawRequest(smiles=ASPIRIN))
        analyzed_plain = self.analyze(ASPIRIN, draw=True)[0]
        self.assertEqual(plain["svg"], analyzed_plain["svg"])
        self.assertIsNone(plain["match"])
        self.assertEqual(plain["matched_atoms"], [])
        self.assertIn("width='320px' height='190px'", plain["svg"])

        highlighted = self.studio._draw(self.studio.DrawRequest(smiles=ASPIRIN, smarts="C(=O)O"))
        analyzed_highlighted = self.analyze(ASPIRIN, smarts="C(=O)O", draw=True)[0]
        self.assertEqual(highlighted["svg"], analyzed_highlighted["svg"])
        self.assertTrue(highlighted["match"])
        self.assertEqual(len(highlighted["matched_atoms"]), 3)
        self.assertIn("<ellipse", highlighted["svg"])

        no_match = self.studio._draw(self.studio.DrawRequest(smiles=ASPIRIN, smarts="[#7]"))
        self.assertFalse(no_match["match"])
        self.assertEqual(no_match["matched_atoms"], [])
        self.assertNotIn("<ellipse", no_match["svg"])

        for bad in ({"smiles": "C1"}, {"smiles": ASPIRIN, "smarts": "["}, {"smiles": ASPIRIN, "smarts": "C X"}):
            with self.subTest(bad=bad), self.assertRaises(self.studio.InputError):
                self.studio._draw(self.studio.DrawRequest(**bad))

    def test_preflight_flags_stereo_charge_radicals_elements_and_limits_without_embedding(self):
        req = self.studio.PreflightRequest(
            molecules=[
                {"name": "Water", "smiles": "O"},
                {"name": "Stereo", "smiles": "CC(Cl)F"},
                {"name": "Ion", "smiles": "[NH4+]"},
                {"name": "Radical", "smiles": "[CH3]"},
                {"name": "Bromide", "smiles": "CBr"},
                {"name": "BigAlkane", "smiles": "C" * 16},
                {"name": "Salt", "smiles": "O.C"},
                {"name": "Invalid", "smiles": "C1"},
            ],
            basis="6-31g*",
        )
        rows = self.studio._preflight(req)["rows"]
        self.assertEqual(len(rows), 8)
        water, stereo, ion, radical, bromide, big, salt, invalid = rows
        self.assertTrue(water["eligible"])
        self.assertEqual(water["atoms"], 3)
        self.assertEqual(water["electrons"], 10)
        self.assertEqual(water["ao_count"], 18)
        self.assertEqual(water["ao_by_basis"], {"sto-3g": 7, "6-31g*": 18, "def2-svp": 24})
        self.assertFalse(stereo["eligible"])
        self.assertIn("unspecified_stereo", stereo["reasons"])
        self.assertFalse(ion["eligible"])
        self.assertIn("non_neutral", ion["reasons"])
        self.assertFalse(radical["eligible"])
        self.assertIn("radical", radical["reasons"])
        self.assertFalse(bromide["eligible"])
        self.assertIn("unsupported_element", bromide["reasons"])
        self.assertEqual(bromide["unsupported_elements"], ["Br"])
        self.assertFalse(big["eligible"])
        self.assertIn("atom_limit", big["reasons"])
        self.assertFalse(salt["eligible"])
        self.assertIn("disconnected", salt["reasons"])
        self.assertFalse(invalid["eligible"])
        self.assertIn("invalid_smiles", invalid["reasons"])

    def test_largest_fragment_strips_counterions_without_mutating_import_behavior(self):
        # Default analysis preserves counterions untouched.
        analyzed_salt = self.analyze("CCN.Cl", draw=False)[0]
        self.assertTrue(analyzed_salt["valid"])
        self.assertIn(".", analyzed_salt["canonical"])

        # Explicit largest-fragment operation extracts the organic fragment and preserves charge/singlets.
        req = self.studio.Batch(
            molecules=[
                {"name": "AmineHCl", "smiles": "CCN.Cl"},
                {"name": "SodiumSalt", "smiles": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"},
                {"name": "Ethanol", "smiles": "CCO"},
                {"name": "Invalid", "smiles": "C1"},
            ]
        )
        rows = self.studio._largest_fragment(req)["rows"]
        self.assertEqual(len(rows), 4)
        amine, sodium, ethanol, invalid = rows
        self.assertTrue(amine["valid"])
        self.assertTrue(amine["changed"])
        self.assertEqual(amine["smiles"], "CCN")
        self.assertNotIn(".", amine["canonical"])
        self.assertTrue(sodium["valid"])
        self.assertTrue(sodium["changed"])
        self.assertNotIn(".", sodium["canonical"])
        self.assertIn("[O-]", sodium["canonical"])
        self.assertTrue(ethanol["valid"])
        self.assertFalse(ethanol["changed"])
        self.assertEqual(ethanol["smiles"], "CCO")
        self.assertFalse(invalid["valid"])
        self.assertTrue(invalid["error"])

    def test_standardize_neutralizes_salts_and_reports_permanent_charges(self):
        from app import studio_worker

        req = self.studio.StandardizeRequest(
            molecules=[
                {"name": "NaAcetate", "smiles": "CC(=O)[O-].[Na+]"},
                {"name": "QuatSalt", "smiles": "C[N+](C)(C)C.[Cl-]"},
                {"name": "AcetateIon", "smiles": "CC(=O)[O-]"},
                {"name": "Ethanol", "smiles": "CCO"},
                {"name": "Invalid", "smiles": "C1"},
            ],
            strip_salts=True,
            neutralize=True,
        )
        rows = self.studio._standardize(req)["rows"]
        self.assertEqual(len(rows), 5)
        na_acetate, quat_salt, acetate_ion, ethanol, invalid = rows

        # Sodium acetate becomes neutral acetic acid and passes preflight + chemistry inspector.
        self.assertTrue(na_acetate["valid"])
        self.assertTrue(na_acetate["changed"])
        self.assertEqual(na_acetate["canonical"], "CC(=O)O")
        self.assertEqual(na_acetate["charge_after"], 0)
        self.assertTrue(na_acetate["neutralized"])
        self.assertFalse(na_acetate["permanently_charged"])

        preflight_row = self.studio._preflight(
            self.studio.PreflightRequest(molecules=[{"name": "Acetic", "smiles": na_acetate["canonical"]}])
        )["rows"][0]
        self.assertTrue(preflight_row["eligible"])
        self.assertEqual(preflight_row["reasons"], [])
        self.assertEqual(preflight_row["charge"], 0)

        if all(importlib.util.find_spec(p) for p in ("molmass", "dimorphite_dl")):
            inspected = studio_worker._inspect_chemistry({"smiles": na_acetate["canonical"], "ph_min": 6.4, "ph_max": 8.4})
            self.assertEqual(inspected["formula"], "C2H4O2")
            self.assertGreater(len(inspected["peaks"]), 0)

        # Quaternary ammonium salt strips counterion and reports permanent charge cleanly.
        self.assertTrue(quat_salt["valid"])
        self.assertTrue(quat_salt["changed"])
        self.assertEqual(quat_salt["canonical"], "C[N+](C)(C)C")
        self.assertEqual(quat_salt["charge_after"], 1)
        self.assertFalse(quat_salt["neutralized"])
        self.assertTrue(quat_salt["permanently_charged"])

        # Standalone charged ion is neutralized.
        self.assertTrue(acetate_ion["valid"])
        self.assertTrue(acetate_ion["changed"])
        self.assertEqual(acetate_ion["charge_before"], -1)
        self.assertEqual(acetate_ion["charge_after"], 0)
        self.assertEqual(acetate_ion["canonical"], "CC(=O)O")
        self.assertTrue(acetate_ion["neutralized"])
        self.assertFalse(acetate_ion["permanently_charged"])

        # Neutral molecule stays unchanged; invalid molecule reports error without crashing.
        self.assertTrue(ethanol["valid"])
        self.assertFalse(ethanol["changed"])
        self.assertEqual(ethanol["charge_after"], 0)
        self.assertFalse(invalid["valid"])
        self.assertTrue(invalid["error"])

        # Neutralize-only mode respects strip_salts=False.
        neut_only = self.studio._standardize(
            self.studio.StandardizeRequest(
                molecules=[{"name": "Acetate", "smiles": "CC(=O)[O-]"}],
                strip_salts=False,
                neutralize=True,
            )
        )["rows"][0]
        self.assertEqual(neut_only["canonical"], "CC(=O)O")
        self.assertEqual(neut_only["charge_after"], 0)

    def test_match_skips_properties_fingerprints_and_drawing(self):
        req = self.studio.MatchRequest(
            molecules=[{"smiles": ASPIRIN}, {"smiles": "CCO"}, {"smiles": "C1"}],
            smarts="C(=O)O",
        )
        with (
            mock.patch("app.studio_worker._properties", side_effect=AssertionError("should not compute properties")),
            mock.patch("app.studio_worker._drawing", side_effect=AssertionError("should not draw")),
        ):
            rows = self.studio._match(req)["rows"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["index"], 0)
        self.assertTrue(rows[0]["match"])
        self.assertEqual(len(rows[0]["matched_atoms"]), 3)
        self.assertEqual(rows[1], {"index": 1, "match": False, "matched_atoms": []})
        self.assertEqual(rows[2], {"index": 2, "match": None, "matched_atoms": []})

        for bad in ("[", "C" * 65, "C X"):
            with self.subTest(bad=bad), self.assertRaises(self.studio.InputError):
                self.studio._match(self.studio.MatchRequest(molecules=[{"smiles": "CCO"}], smarts=bad))

    def test_draw_false_reduces_200_molecule_payload_by_over_90_percent(self):
        molecules = [{"name": f"Mol_{i}", "smiles": ASPIRIN} for i in range(200)]
        full = json.dumps(
            self.studio._analyze(self.studio.Analysis(molecules=molecules, draw=True, fingerprints=True)),
            ensure_ascii=False, separators=(",", ":"),
        ).encode()
        compact = json.dumps(
            self.studio._analyze(self.studio.Analysis(molecules=molecules, draw=False, fingerprints=True)),
            ensure_ascii=False, separators=(",", ":"),
        ).encode()
        self.assertLess(len(compact), len(full) * 0.1)

    def test_etkdg_conformers_reproducible_and_sorted_by_energy(self):
        req = self.studio.ConformerRequest(smiles="CCCCCC", count=6)
        output = self.studio._conformers(req)
        self.assertEqual(output["method"], "MMFF94s")
        self.assertEqual(output["energy_unit"], "kcal/mol")
        conformers = output["conformers"]
        self.assertTrue(1 <= len(conformers) <= 6)
        self.assertAlmostEqual(conformers[0]["energy"], self.studio._conformers(req)["conformers"][0]["energy"])
        self.assertEqual([c["energy"] for c in conformers], sorted(c["energy"] for c in conformers))
        for conf in conformers:
            self.assertTrue(math.isfinite(conf["energy"]))
            self.assertAlmostEqual(conf["relative_energy"], conf["energy"] - conformers[0]["energy"])
            mol = self.chem.MolFromMolBlock(conf["molblock"], removeHs=False)
            self.assertEqual(mol.GetNumAtoms(), 20)
            self.assertTrue(mol.GetConformer().Is3D())

    def test_conformer_limits_and_force_field_fallback(self):
        req = self.studio.ConformerRequest(smiles="CCB(O)O", count=1)
        self.assertEqual(self.studio._conformers(req)["method"], "UFF")
        for smi in ("C" * 42, "C.C", "*"):
            with self.subTest(smi=smi), self.assertRaises(self.studio.InputError):
                self.studio._conformers(self.studio.ConformerRequest(smiles=smi))

    def test_sdf_round_trip_chirality_title_properties_and_bad_records(self):
        batch = self.studio.Batch(molecules=[
            {"name": "手性样品", "smiles": "C[C@H](Cl)Br"},
            {"name": "Aspirin", "smiles": ASPIRIN},
        ])
        data = self.studio._export(batch).encode()
        records = list(self.chem.ForwardSDMolSupplier(io.BytesIO(data)))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].GetProp("_Name"), "手性样品")
        self.assertFalse(records[0].GetConformer().Is3D())
        self.assertEqual(records[1].GetProp("FORMULA"), "C9H8O4")
        partial = self.studio._import(b"Broken\n$$$$\n" + data.replace(b"\n", b"\r\n"), ".sdf")
        self.assertEqual(partial["molecules"], batch.model_dump()["molecules"])
        self.assertEqual(len(partial["warnings"]), 1)
        self.assertIn("Record 1", partial["warnings"][0])

    def test_mol_preserves_blank_title_and_isotope_and_rejects_multiple_records(self):
        mol = self.chem.MolFromSmiles("[13CH3]CO")
        data = self.chem.MolToMolBlock(mol).encode()
        self.assertTrue(data.startswith(b"\n"))
        result = self.studio._import(data, ".mol")
        self.assertEqual(result["molecules"], [{"name": "Mol_1", "smiles": "[13CH3]CO"}])
        with self.assertRaises(self.studio.InputError):
            self.studio._import(data + b"$$$$\n" + data, ".mol")

    def test_sdf_invalid_titles_and_invalid_rows_never_produce_partial_exports(self):
        for bad in ({"name": "bad\ntitle", "smiles": "C"}, {"name": "$$$$", "smiles": "CO"}, {"smiles": "X"}):
            with self.subTest(bad=bad), self.assertRaises(self.studio.InputError):
                self.studio._export(self.studio.Batch(molecules=[{"smiles": "CO"}, bad]))

    def test_inchi_and_record_count_bound(self):
        data = b"InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3\tEthanol sample\n"
        result = self.studio._import(data, ".inchi")
        self.assertEqual(result["molecules"], [{"name": "Ethanol sample", "smiles": "CCO"}])
        with self.assertRaises(self.studio.InputError):
            self.studio._import(data * 201, ".inchi")

    def test_import_truncate_returns_metadata_and_keeps_mol_single_record_rule(self):
        inchi_line = b"InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3\tEthanol\n"
        single_truncated = self.studio._import(inchi_line, ".inchi", truncate=True)
        self.assertEqual(single_truncated["total_records"], 1)
        self.assertFalse(single_truncated["truncated"])
        truncated_inchi = self.studio._import(inchi_line * 250, ".inchi", truncate=True)
        self.assertEqual(len(truncated_inchi["molecules"]), self.studio.MAX_ROWS)
        self.assertEqual(truncated_inchi["total_records"], 250)
        self.assertTrue(truncated_inchi["truncated"])

        batch = self.studio.Batch(molecules=[{"name": "Ethanol", "smiles": "CCO"}])
        sdf_one = self.studio._export(batch).encode()
        with self.assertRaises(self.studio.InputError):
            self.studio._import(sdf_one * 205, ".sdf")
        truncated_sdf = self.studio._import(sdf_one * 205, ".sdf", truncate=True)
        self.assertEqual(len(truncated_sdf["molecules"]), self.studio.MAX_ROWS)
        self.assertEqual(truncated_sdf["total_records"], 205)
        self.assertTrue(truncated_sdf["truncated"])

        # Worker protocol :truncate suffix matches _import(..., truncate=True).
        worker_payload = json.loads(self.studio._worker(".sdf:truncate", sdf_one * 205))
        self.assertEqual(len(worker_payload["molecules"]), self.studio.MAX_ROWS)
        self.assertEqual(worker_payload["total_records"], 205)
        self.assertTrue(worker_payload["truncated"])

        # Single-record .mol validation stays enforced even when truncate=True.
        mol_block = self.chem.MolToMolBlock(self.chem.MolFromSmiles("CCO")).encode()
        with self.assertRaises(self.studio.InputError):
            self.studio._import(mol_block + b"$$$$\n" + mol_block, ".mol", truncate=True)

        if importlib.util.find_spec("selfies"):
            selfies_line = b"[C][C][O] ethanol\n"
            truncated_selfies = self.studio._import(selfies_line * 210, ".selfies", truncate=True)
            self.assertEqual(len(truncated_selfies["molecules"]), self.studio.MAX_ROWS)
            self.assertEqual(truncated_selfies["total_records"], 210)
            self.assertTrue(truncated_selfies["truncated"])

    @unittest.skipUnless(importlib.util.find_spec("selfies"), "needs SELFIES")
    def test_bad_selfies_does_not_hide_other_rows(self):
        data = b"[NotAnAtom] wrong\n[C][C][O] ethanol\n"
        result = self.studio._import(data, ".selfies")
        self.assertEqual(result["molecules"], [{"name": "ethanol", "smiles": "CCO"}])
        self.assertEqual(len(result["warnings"]), 1)

    def test_worker_timeout_releases_slot_and_never_passes_smiles_in_argv(self):
        from fastapi import HTTPException

        req = self.studio.Analysis(molecules=[{"smiles": ASPIRIN}], smarts="C")
        pool = self.studio._WorkerPool(max_workers=2)
        self.addCleanup(pool.shutdown)

        spawned_argv: list[list[str]] = []
        spawned_procs: list[subprocess.Popen[bytes]] = []
        real_popen = subprocess.Popen

        def slow_popen(args, **kwargs):
            spawned_argv.append(list(args))
            proc = real_popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                **kwargs,
            )
            spawned_procs.append(proc)
            return proc

        with (
            mock.patch.object(self.studio, "_POOL", pool),
            mock.patch.object(self.studio, "_SLOTS", self.studio.threading.BoundedSemaphore(1)),
        ):
            with (
                mock.patch.object(self.studio, "_TIMEOUT", 0.25),
                mock.patch.object(subprocess, "Popen", side_effect=slow_popen),
            ):
                with self.assertRaises(HTTPException) as caught:
                    self.studio.analyze(req)
            self.assertEqual(caught.exception.status_code, 408)
            self.assertEqual(
                caught.exception.detail,
                "Calculation timed out. Simplify the query or reduce the batch size.",
            )
            self.assertEqual(len(spawned_argv), 1)
            self.assertNotIn(ASPIRIN, str(spawned_argv[0]))
            self.assertIn("app.studio_worker", spawned_argv[0])
            self.assertIsNotNone(spawned_procs[0].poll())
            self.assertEqual(len(pool._idle), 0)

            self.assertTrue(self.studio._SLOTS.acquire(blocking=False))
            try:
                with self.assertRaises(HTTPException) as busy:
                    self.studio.analyze(req)
                self.assertEqual(busy.exception.status_code, 429)
            finally:
                self.studio._SLOTS.release()

            recovered = self.studio.analyze(req)
            self.assertEqual(recovered.status_code, 200)
            self.assertEqual(len(pool._idle), 1)
            self.assertNotEqual(pool._idle[0].pid, spawned_procs[0].pid)

    def test_worker_pool_reuses_worker_respawns_after_crash_and_shuts_down_cleanly(self):
        from fastapi import HTTPException

        req = self.studio.Analysis(molecules=[{"smiles": ASPIRIN}], draw=False)
        pool = self.studio._WorkerPool(max_workers=2)
        self.addCleanup(pool.shutdown)
        real_popen = subprocess.Popen

        with mock.patch.object(self.studio, "_POOL", pool):
            first = self.studio.analyze(req)
            self.assertEqual(first.status_code, 200)
            self.assertEqual(len(pool._idle), 1)
            first_pid = pool._idle[0].pid

            second = self.studio.analyze(req)
            self.assertEqual(second.status_code, 200)
            self.assertEqual(len(pool._idle), 1)
            self.assertEqual(pool._idle[0].pid, first_pid)

            # Kill the idle worker and verify automatic respawn with a new PID.
            pool._idle[0].proc.kill()
            pool._idle[0].proc.wait(timeout=2)
            third = self.studio.analyze(req)
            self.assertEqual(third.status_code, 200)
            self.assertEqual(len(pool._idle), 1)
            third_pid = pool._idle[0].pid
            self.assertNotEqual(third_pid, first_pid)

            # Force a crash during a request and verify HTTP 500 + clean recovery.
            pool.shutdown()

            def crashing_popen(args, **kwargs):
                return real_popen([sys.executable, "-c", "import sys; sys.exit(1)"], **kwargs)

            with mock.patch.object(subprocess, "Popen", side_effect=crashing_popen):
                with self.assertRaises(HTTPException) as crashed:
                    self.studio.analyze(req)
            self.assertEqual(crashed.exception.status_code, 500)
            self.assertEqual(
                crashed.exception.detail,
                "Chemistry worker stopped. Check the input and RDKit installation.",
            )
            self.assertEqual(len(pool._idle), 0)

            fourth = self.studio.analyze(req)
            self.assertEqual(fourth.status_code, 200)
            self.assertEqual(len(pool._idle), 1)
            worker = pool._idle[0]
            self.assertTrue(worker.is_alive())

            pool.shutdown()
            self.assertEqual(len(pool._idle), 0)
            self.assertIsNotNone(worker.proc.poll())

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "needs HTTP test client")
    def test_live_routes_use_real_processes_with_bounded_inputs(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(self.studio.router)
        batch = {"molecules": [{"name": "Aspirin", "smiles": ASPIRIN}]}
        with TestClient(app, base_url="http://testserver/api/studio/") as client:
            for invalid in ({"molecules": []}, {"molecules": batch["molecules"] * 201},
                            {**batch, "smarts": "c" * 257}):
                self.assertEqual(client.post("analyze", json=invalid).status_code, 422)
            self.assertEqual(client.post("conformers", json={"smiles": "CO", "count": 9}).status_code, 422)
            self.assertEqual(client.post("import", files={"file": ("x.sdf", b"")}).status_code, 400)
            self.assertEqual(client.post("import", files={"file": ("x.exe", b"X")}).status_code, 415)
            with mock.patch.object(self.studio, "MAX_UPLOAD", 2):
                self.assertEqual(client.post("import", files={"file": ("x.sdf", b"ABC")}).status_code, 413)
            result = client.post("analyze", json={**batch, "smarts": "c1ccccc1", "fingerprints": True})
            self.assertTrue(result.json()["rows"][0]["match"])
            self.assertEqual(result.headers["cache-control"], "no-store")
            self.assertEqual(client.post("analyze", json={**batch, "smarts": "["}).status_code, 422)
            drawn = client.post("draw", json={"smiles": ASPIRIN, "smarts": "c1ccccc1"})
            self.assertEqual(drawn.status_code, 200)
            self.assertEqual(drawn.headers["cache-control"], "no-store")
            self.assertTrue(drawn.json()["match"])
            self.assertIn("<svg", drawn.json()["svg"])
            self.assertIn("<ellipse", drawn.json()["svg"])
            for invalid in ({"smiles": ""}, {"smiles": "C1"}, {"smiles": ASPIRIN, "smarts": "["}):
                self.assertEqual(client.post("draw", json=invalid).status_code, 422)
            matched = client.post("match", json={**batch, "smarts": "c1ccccc1"})
            self.assertEqual(matched.status_code, 200)
            self.assertEqual(matched.headers["cache-control"], "no-store")
            self.assertEqual(matched.json()["rows"][0]["match"], True)
            self.assertEqual(len(matched.json()["rows"][0]["matched_atoms"]), 6)
            for invalid in ({"molecules": [], "smarts": "C"}, {**batch, "smarts": ""}, {**batch, "smarts": "["}):
                self.assertEqual(client.post("match", json=invalid).status_code, 422)
            stripped = client.post("largest-fragment", json={"molecules": [{"name": "Salt", "smiles": "CCN.Cl"}]})
            self.assertEqual(stripped.status_code, 200)
            self.assertEqual(stripped.headers["cache-control"], "no-store")
            self.assertEqual(stripped.json()["rows"][0]["smiles"], "CCN")
            self.assertTrue(stripped.json()["rows"][0]["changed"])
            self.assertEqual(client.post("largest-fragment", json={"molecules": []}).status_code, 422)
            standardized = client.post(
                "standardize",
                json={
                    "molecules": [
                        {"name": "NaAcetate", "smiles": "CC(=O)[O-].[Na+]"},
                        {"name": "Quat", "smiles": "C[N+](C)(C)C.[Cl-]"},
                    ],
                    "strip_salts": True,
                    "neutralize": True,
                },
            )
            self.assertEqual(standardized.status_code, 200)
            self.assertEqual(standardized.headers["cache-control"], "no-store")
            std_rows = standardized.json()["rows"]
            self.assertEqual(std_rows[0]["canonical"], "CC(=O)O")
            self.assertEqual(std_rows[0]["charge_after"], 0)
            self.assertTrue(std_rows[0]["neutralized"])
            self.assertEqual(std_rows[1]["canonical"], "C[N+](C)(C)C")
            self.assertEqual(std_rows[1]["charge_after"], 1)
            self.assertTrue(std_rows[1]["permanently_charged"])
            self.assertEqual(client.post("standardize", json={"molecules": []}).status_code, 422)
            generated = client.post("conformers", json={"smiles": "CCO", "count": 1})
            self.assertEqual(generated.json()["conformers"][0]["relative_energy"], 0.0)
            exported = client.post("export", json=batch)
            self.assertEqual(exported.headers["content-type"], "chemical/x-mdl-sdfile")
            imported = client.post("import", files={"file": ("test.SDF", exported.content)})
            self.assertEqual(imported.json(), {**batch, "warnings": []})
