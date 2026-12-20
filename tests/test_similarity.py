"""Unit tests for app/similarity.py.

Library discovery is standard-library only and always runs; the numeric tests
need numpy and are skipped without it.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import similarity as sim  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def write_csv(path: Path, header: list[str], rows: list[list[str]], trailing_newline: bool = True) -> None:
    lines = [",".join(header)] + [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if trailing_newline else ""), encoding="utf-8")


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pair_is_usable(self):
        (self.out / "lib.npy").write_bytes(b"\x93NUMPY")
        write_csv(self.out / "lib.csv", ["name", "smiles", "zao0", "zao1", "zao2"], [["A", "C", "1", "2", "3"]] * 4)
        info = sim.discover_libraries(self.out)[0]
        self.assertTrue(info["usable"])
        self.assertEqual((info["n_molecules"], info["dim"]), (4, 3))

    def test_row_count_without_trailing_newline(self):
        write_csv(self.out / "x.csv", ["name", "smiles", "zao0"], [["A", "C", "1"]] * 5, trailing_newline=False)
        self.assertEqual(sim._count_csv_rows(self.out / "x.csv"), 5)

    def test_missing_csv_or_wrong_header_is_flagged(self):
        (self.out / "orphan.npy").write_bytes(b"x")
        (self.out / "pred.npy").write_bytes(b"x")
        write_csv(self.out / "pred.csv", ["name", "smiles", "prediction"], [["A", "C", "1.0"]])
        info = {i["stem"]: i for i in sim.discover_libraries(self.out)}
        self.assertFalse(info["orphan"]["usable"])
        self.assertIn(".csv", info["orphan"]["reason"])
        self.assertFalse(info["pred"]["usable"])
        self.assertIn("zao", info["pred"]["reason"])

    def test_resolve_library_rejects_traversal(self):
        for bad in ("../x", "a/b", "a\\b", ""):
            with self.assertRaises(sim.LibraryError):
                sim.resolve_library(self.out, bad)
        with self.assertRaises(sim.LibraryError):
            sim.resolve_library(self.out, "does_not_exist")

    def test_read_index_skips_vectors(self):
        write_csv(self.out / "l.csv", ["name", "smiles", "zao0"], [["A", "CCO", "1"], ["B", "c1ccccc1", "2"]])
        self.assertEqual(sim.read_library_index(self.out / "l.csv"), (["A", "B"], ["CCO", "c1ccccc1"]))

    def test_read_index_errors_on_empty_or_missing_columns(self):
        empty = self.out / "empty.csv"
        empty.write_bytes(b"")
        with self.assertRaises(sim.LibraryError):
            sim.read_library_index(empty)

        missing = self.out / "missing.csv"
        write_csv(missing, ["id", "zao0"], [["1", "0.5"]])
        with self.assertRaises(sim.LibraryError):
            sim.read_library_index(missing)

    def test_read_index_edge_cases_and_layouts(self):
        # embedding_csv layout with quoted commas, escaped quotes, embedded newline,
        # UTF-8 names, empty lines, short malformed rows, and CRLF endings.
        emb = self.out / "edge.csv"
        emb.write_bytes(
            (
                "name,smiles,zao0,zao1\r\n"
                '"aspirin, USP",CC(=O)Oc1ccccc1C(=O)O,0.1,0.2\r\n'
                '"mol ""alpha""",CCO,0.3,0.4\r\n'
                "\r\n"
                "\n"
                '"multi\nline",CCN,0.5,0.6\r\n'
                "阿司匹林-β,c1ccccc1,0.7,0.8\r\n"
                "short_only_name\r\n"
                "no_trailing_nl,CCC,0.9,1.0"
            ).encode("utf-8")
        )
        with emb.open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            next(r)
            ref_rows = [row for row in r if row]
        ref_names = [row[0] if len(row) > 0 else "" for row in ref_rows]
        ref_smiles = [row[1] if len(row) > 1 else "" for row in ref_rows]
        self.assertEqual(sim.read_library_index(emb), (ref_names, ref_smiles))

        # index_csv layout with reversed/offset columns and CRLF endings.
        idx = self.out / "edge_index.csv"
        idx.write_bytes(
            (
                "index,smiles,name,ok\r\n"
                '0,CCO,"ethanol, pure",1\r\n'
                '1,CCN,"ethyl ""amine""",1\r\n'
                "\r\n"
                "2,CCC\r\n"
                "3,c1ccccc1,苯,1"
            ).encode("utf-8")
        )
        self.assertEqual(
            sim.read_library_index(idx),
            (["ethanol, pure", 'ethyl "amine"', "", "苯"], ["CCO", "CCN", "CCC", "c1ccccc1"]),
        )

    def test_match_library_smiles_honors_cancel_event_before_lookup_and_mid_loop(self):
        import threading
        from unittest import mock

        lib_smiles = ["CCO", "CCC", "CCN"]
        valid_mask = [True, True, False]
        queries = ["CCO"] * 200

        # Pre-set cancel_event must exit before building lookup.
        pre_cancel = threading.Event()
        pre_cancel.set()
        with mock.patch.object(sim, "build_library_smiles_lookup", side_effect=AssertionError("must not build lookup")):
            res = sim.match_library_smiles(lib_smiles, valid_mask, queries, cancel_event=pre_cancel)
        self.assertEqual(res["matched"], 0)
        self.assertEqual(res["total"], 200)
        self.assertEqual(res["unmatched"], 200)

        # Flipping cancel_event mid-loop stops early without processing all queries.
        mid_cancel = threading.Event()

        class _TriggerAfterOneLookup(dict):
            def __init__(self, base):
                super().__init__(base)
                self.lookups = 0

            def get(self, key, default=None):
                self.lookups += 1
                if self.lookups == 10:
                    mid_cancel.set()
                return super().get(key, default)

        valid_lookup, all_seen = sim.build_library_smiles_lookup(lib_smiles, valid_mask)
        tracked_lookup = _TriggerAfterOneLookup(valid_lookup)
        res_mid = sim.match_library_smiles(
            lib_smiles,
            valid_mask,
            queries,
            lookup=(tracked_lookup, all_seen),
            cancel_event=mid_cancel,
        )
        self.assertLess(tracked_lookup.lookups, len(queries))
        self.assertEqual(res_mid["matched"], tracked_lookup.lookups)
        self.assertEqual(res_mid["total"], len(queries))

    def test_read_index_2050_columns_parity_with_csv_reader(self):
        wide = self.out / "wide.csv"
        vec = [f"{i * 0.001:.9g}" for i in range(2048)]
        header = ["name", "smiles"] + [f"zao{i}" for i in range(2048)]
        rows = [
            ["plain_mol", "CCO"] + vec,
            ["quoted, name", "c1ccccc1"] + vec,
            ['escaped "quote" name', "CC(=O)O"] + vec,
            ["中文分子", "CCN"] + vec,
        ]
        with wide.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        with wide.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            expected_names = []
            expected_smiles = []
            for row in reader:
                if not row:
                    continue
                expected_names.append(row[0])
                expected_smiles.append(row[1])

        self.assertEqual(sim.read_library_index(wide), (expected_names, expected_smiles))

    def test_streaming_index_layout_is_usable(self):
        """examples/stream_encode_library.py writes <prefix>.npy + <prefix>_index.csv."""
        npy = self.out / "demo_lib_zao.npy"
        # Hand-written v1 .npy header: shape (3, 4) float32, no numpy needed.
        header = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }"
        header += " " * (63 - len(header) % 64) + "\n"
        npy.write_bytes(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode() + b"\0" * 48)
        write_csv(self.out / "demo_lib_zao_index.csv", ["index", "name", "smiles", "ok"],
                  [["0", "A", "CCO", "1"], ["1", "B", "CCN", "0"], ["2", "C", "CCC", "1"]])
        self.assertEqual(sim.npy_shape(npy), (3, 4))
        info = sim.discover_libraries(self.out)[0]
        self.assertTrue(info["usable"], info["reason"])
        self.assertEqual((info["n_molecules"], info["dim"], info["layout"]), (3, 4, "index_csv"))
        _, csv_path = sim.resolve_library(self.out, "demo_lib_zao")
        self.assertEqual(sim.read_library_index(csv_path), (["A", "B", "C"], ["CCO", "CCN", "CCC"]))
        self.assertEqual(
            sim.read_library_index_with_ok(csv_path),
            (["A", "B", "C"], ["CCO", "CCN", "CCC"], [True, False, True]),
        )

    def test_read_library_index_with_ok_variants(self):
        # embedding_csv without ok column returns None for ok_flags
        emb = self.out / "no_ok.csv"
        write_csv(emb, ["name", "smiles", "zao0"], [["A", "CCO", "1.0"], ["B", "CCN", "2.0"]])
        self.assertEqual(sim.read_library_index_with_ok(emb), (["A", "B"], ["CCO", "CCN"], None))

        # index_csv with malformed ok value falls back to None
        bad_ok = self.out / "bad_ok_index.csv"
        write_csv(bad_ok, ["index", "name", "smiles", "ok"], [["0", "A", "CCO", "1"], ["1", "B", "CCN", "maybe"]])
        self.assertEqual(sim.read_library_index_with_ok(bad_ok), (["A", "B"], ["CCO", "CCN"], None))

    def test_row_mismatch_is_flagged(self):
        npy = self.out / "m.npy"
        header = "{'descr': '<f4', 'fortran_order': False, 'shape': (5, 2), }"
        header += " " * (63 - len(header) % 64) + "\n"
        npy.write_bytes(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode())
        write_csv(self.out / "m_index.csv", ["index", "name", "smiles", "ok"], [["0", "A", "C", "1"]])
        info = sim.discover_libraries(self.out)[0]
        self.assertFalse(info["usable"])
        self.assertIn("不匹配", info["reason"])

    def test_round_or_none(self):
        self.assertIsNone(sim.round_or_none(float("nan")))
        self.assertIsNone(sim.round_or_none("x"))
        self.assertEqual(sim.round_or_none(0.123456, 3), 0.123)

    def test_appledouble_npy_files_are_ignored(self):
        (self.out / "lib.npy").write_bytes(b"\x93NUMPY")
        write_csv(self.out / "lib.csv", ["name", "smiles", "zao0", "zao1"], [["A", "C", "1", "2"]])
        (self.out / "._lib.npy").write_bytes(b"\x00\x05\x16\x07\xff\xfe")
        discovered = sim.discover_libraries(self.out)
        self.assertEqual([d["stem"] for d in discovered], ["lib"])

    def test_describe_library_caches_csv_row_count_until_file_changes(self):
        from unittest import mock

        sim.clear_library_description_cache()
        npy_path = self.out / "cached.npy"
        csv_path = self.out / "cached.csv"
        npy_path.write_bytes(b"\x93NUMPY")
        write_csv(csv_path, ["name", "smiles", "zao0"], [["A", "C", "1"], ["B", "CC", "2"]])

        with mock.patch.object(sim, "_count_csv_rows", wraps=sim._count_csv_rows) as spy:
            first = sim.discover_libraries(self.out)[0]
            second = sim.discover_libraries(self.out)[0]
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(first["n_molecules"], 2)
            self.assertEqual(second["n_molecules"], 2)

            # Mutate the CSV (different size) -> must rescan once.
            write_csv(csv_path, ["name", "smiles", "zao0"], [["A", "C", "1"], ["B", "CC", "2"], ["C", "CCC", "3"]])
            third = sim.discover_libraries(self.out)[0]
            self.assertEqual(spy.call_count, 2)
            self.assertEqual(third["n_molecules"], 3)

    def test_600_plus_non_library_csvs_no_cache_clears_and_zero_warm_header_reads(self):
        from collections import OrderedDict
        from unittest import mock

        class CountingOrderedDict(OrderedDict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.clear_calls = 0

            def clear(self):
                self.clear_calls += 1
                super().clear()

        sim.clear_library_description_cache()
        # Create 10 usable libraries
        for i in range(10):
            (self.out / f"lib_{i:02d}.npy").write_bytes(b"\x93NUMPY")
            write_csv(
                self.out / f"lib_{i:02d}.csv",
                ["name", "smiles", "zao0", "zao1"],
                [["A", "CCO", "0.1", "0.2"]],
            )

        # Create 620 non-library CSVs: 320 custom-named + 300 known-prefix outputs
        known_prefixes = ("pred_", "cluster_", "search_", "scaffold_", "egmof_")
        for i in range(320):
            write_csv(self.out / f"custom_export_{i:04d}.csv", ["name", "smiles", "score"], [["A", "CCO", "1.0"]])
        for i in range(300):
            prefix = known_prefixes[i % len(known_prefixes)]
            write_csv(self.out / f"{prefix}{i:04d}.csv", ["name", "smiles", "score"], [["A", "CCO", "1.0"]])

        tracked_desc = CountingOrderedDict()
        tracked_neg = CountingOrderedDict()
        with (
            mock.patch.object(sim, "_DESCRIBE_CACHE", tracked_desc),
            mock.patch.object(sim, "_NON_LIBRARY_CSV_CACHE", tracked_neg),
        ):
            # Cold include_orphans=True: should read 10 usable libraries + 320 custom CSVs,
            # skipping all 300 known-prefix CSVs without opening their headers.
            with mock.patch.object(sim, "read_library_header", wraps=sim.read_library_header) as cold_spy:
                cold_res = sim.discover_libraries(self.out, limit=60, include_orphans=True)
                self.assertEqual(len(cold_res), 10)
                self.assertEqual(cold_spy.call_count, 10 + 320)
                self.assertEqual(tracked_desc.clear_calls, 0)
                self.assertEqual(tracked_neg.clear_calls, 0)
                # _DESCRIBE_CACHE stores only library metadata (not non-library CSVs)
                self.assertEqual(len(tracked_desc), 10)
                self.assertEqual(len(tracked_neg), 320)

            # Warm include_orphans=False and include_orphans=True: 0 header reads and 0 clears
            with mock.patch.object(sim, "read_library_header", wraps=sim.read_library_header) as warm_spy:
                res_no_orphans = sim.discover_libraries(self.out, limit=60, include_orphans=False)
                res_with_orphans = sim.discover_libraries(self.out, limit=60, include_orphans=True)
                self.assertEqual(len(res_no_orphans), 10)
                self.assertEqual(len(res_with_orphans), 10)
                self.assertEqual(warm_spy.call_count, 0)
                self.assertEqual(tracked_desc.clear_calls, 0)
                self.assertEqual(tracked_neg.clear_calls, 0)

            # clear_library_description_cache clears both caches
            sim.clear_library_description_cache()
            self.assertEqual(len(tracked_desc), 0)
            self.assertEqual(len(tracked_neg), 0)
            self.assertEqual(tracked_desc.clear_calls, 1)
            self.assertEqual(tracked_neg.clear_calls, 1)

    def test_describe_orphaned_library_csv_validates_explicit_prefixed_stem_directly(self):
        sim.clear_library_description_cache()
        prefixed_orphan = self.out / "pred_manual_orphan.csv"
        write_csv(prefixed_orphan, ["name", "smiles", "zao0", "zao1"], [["A", "CCO", "0.1", "0.2"]])
        # Bulk orphan scan skips known output prefixes
        self.assertEqual(sim.discover_orphaned_library_csvs(self.out), [])
        # Direct single-file inspection still validates header intact
        desc = sim.describe_orphaned_library_csv(prefixed_orphan)
        self.assertIsNotNone(desc)
        self.assertEqual(desc["stem"], "pred_manual_orphan")
        self.assertEqual(desc["health"], "orphaned_csv")

    def test_discover_libraries_retains_older_usable_libraries_ahead_of_65_newer_orphans(self):
        import os

        sim.clear_library_description_cache()
        base_t = 1_700_000_000.0
        # 10 older usable libraries
        for i in range(10):
            npy = self.out / f"usable_{i:02d}.npy"
            csv_p = self.out / f"usable_{i:02d}.csv"
            npy.write_bytes(b"\x93NUMPY")
            write_csv(csv_p, ["name", "smiles", "zao0"], [["A", "CCO", "0.1"]])
            t = base_t + i
            os.utime(npy, (t, t))
            os.utime(csv_p, (t, t))

        # 2 newer unpaired .npy files
        for i in range(2):
            npy = self.out / f"unpaired_{i:02d}.npy"
            npy.write_bytes(b"\x93NUMPY")
            t = base_t + 100 + i
            os.utime(npy, (t, t))

        # 65 even newer orphaned library CSVs
        for i in range(65):
            csv_p = self.out / f"orphan_{i:02d}.csv"
            write_csv(csv_p, ["name", "smiles", "zao0"], [["A", "CCO", "0.1"]])
            t = base_t + 200 + i
            os.utime(csv_p, (t, t))

        items = sim.discover_libraries(self.out, limit=60, include_orphans=True)
        self.assertEqual(len(items), 60)

        # Tier 0: all 10 usable libraries first, newest-first
        usable_stems = [it["stem"] for it in items[:10]]
        self.assertEqual(usable_stems, [f"usable_{i:02d}" for i in range(9, -1, -1)])
        self.assertTrue(all(it["usable"] for it in items[:10]))

        # Tier 1: 2 unpaired .npy files next, newest-first
        unpaired_stems = [it["stem"] for it in items[10:12]]
        self.assertEqual(unpaired_stems, ["unpaired_01", "unpaired_00"])
        self.assertTrue(all(it["health"] == "unpaired_npy" for it in items[10:12]))

        # Tier 2: 48 newest orphaned CSVs last, newest-first
        orphan_stems = [it["stem"] for it in items[12:]]
        self.assertEqual(orphan_stems, [f"orphan_{i:02d}" for i in range(64, 16, -1)])
        self.assertTrue(all(it["health"] == "orphaned_csv" for it in items[12:]))

    def test_pca_helpers_delegate_without_duplicate_svd(self):
        """server.py and wsl_worker.py must delegate to similarity.pca_2d."""
        for rel in ("app/server.py", "app/wsl_worker.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("np.linalg.svd", src, f"duplicate SVD found in {rel}")
        self.assertIn("return sim.pca_2d(valid_emb)", (ROOT / "app" / "server.py").read_text(encoding="utf-8"))
        self.assertIn("return _pca_2d(valid_emb)", (ROOT / "app" / "wsl_worker.py").read_text(encoding="utf-8"))


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class NumericTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        rng = np.random.default_rng(7)
        self.centers = rng.normal(size=(3, 32))
        blobs = [c + 0.05 * rng.normal(size=(20, 32)) for c in self.centers]
        self.X = np.vstack(blobs).astype(np.float32)
        self.truth = np.repeat(np.arange(3), 20)
        self.U = sim.normalize_rows(self.X)

    def test_normalize_rows_keeps_zero_rows_finite(self):
        m = self.np.zeros((2, 4), dtype=self.np.float32)
        m[1, 0] = 3.0
        out = sim.normalize_rows(m)
        self.assertTrue(self.np.isfinite(out).all())
        self.assertAlmostEqual(float(self.np.linalg.norm(out[1])), 1.0, places=6)

    def test_cosine_top_k_finds_own_blob(self):
        scores = sim.cosine_scores(self.X[3], self.U)
        top = sim.top_k_indices(scores, 5, exclude={3})
        self.assertNotIn(3, top)
        self.assertTrue(all(self.truth[i] == 0 for i in top))
        self.assertEqual(sim.top_k_indices(scores, 0), [])

    def test_zero_query_is_rejected(self):
        with self.assertRaises(sim.LibraryError):
            sim.cosine_scores(self.np.zeros(32), self.U)

    def test_batch_top_k_cosine_matches_serial_random_and_chunk_sizes(self):
        np = self.np
        rng = np.random.default_rng(2026)
        unit = sim.normalize_rows(rng.standard_normal((137, 64)).astype(np.float32))
        queries = rng.standard_normal((9, 64)).astype(np.float32) * 3.5

        for k in (1, 5, 20, 137, 200):
            expected_idx = []
            expected_sc = []
            for q in queries:
                sc = sim.cosine_scores(q, unit)
                rows = sim.top_k_indices(sc, k)
                expected_idx.append(rows)
                expected_sc.append(sc[rows])
            exp_idx_arr = np.asarray(expected_idx, dtype=np.int64)
            exp_sc_arr = np.asarray(expected_sc, dtype=np.float32)

            for chunk_rows in (3, 17, 64, 137, 512):
                got_idx, got_sc = sim.batch_top_k_cosine(queries, unit, k, chunk_rows=chunk_rows)
                self.assertEqual(got_idx.dtype, np.int64)
                self.assertEqual(got_sc.dtype, np.float32)
                self.assertEqual(got_idx.shape, (9, min(k, 137)))
                self.assertEqual(got_sc.shape, (9, min(k, 137)))
                self.assertTrue(
                    np.array_equal(got_idx, exp_idx_arr),
                    f"index mismatch for k={k}, chunk_rows={chunk_rows}",
                )
                self.assertTrue(
                    np.allclose(got_sc, exp_sc_arr, atol=1e-6),
                    f"score mismatch for k={k}, chunk_rows={chunk_rows}",
                )

    def test_batch_top_k_cosine_exact_tie_breaking_across_chunks(self):
        np = self.np
        # Construct unit rows with exact duplicate vectors and orthogonal/negated vectors
        # so scores tie heavily across chunk boundaries (including +0.0/-0.0).
        basis = np.eye(4, dtype=np.float32)
        unit = np.vstack([
            basis[0], basis[1], basis[0], basis[2], basis[0],
            -basis[1], basis[0], basis[1], basis[2], basis[0],
            basis[3], basis[0], -basis[0], basis[1], basis[2],
        ]).astype(np.float32)
        queries = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -2.0],
        ], dtype=np.float32)

        for k in (1, 3, 6, 10, 15, 25):
            exp_idx = [sim.top_k_indices(sim.cosine_scores(q, unit), k) for q in queries]
            exp_sc = [sim.cosine_scores(q, unit)[rows] for q, rows in zip(queries, exp_idx, strict=True)]
            for chunk_rows in (1, 2, 4, 7, 16):
                got_idx, got_sc = sim.batch_top_k_cosine(queries, unit, k, chunk_rows=chunk_rows)
                self.assertEqual(
                    got_idx.tolist(),
                    exp_idx,
                    f"tie-break mismatch for k={k}, chunk_rows={chunk_rows}",
                )
                self.assertTrue(np.allclose(got_sc, np.asarray(exp_sc, dtype=np.float32), atol=1e-6))

    def test_batch_top_k_cosine_single_empty_edge_cases_and_errors(self):
        np = self.np
        # Single-query batch
        q1 = self.X[3:4]
        idx1, sc1 = sim.batch_top_k_cosine(q1, self.U, 5, chunk_rows=11)
        ref_sc = sim.cosine_scores(self.X[3], self.U)
        ref_idx = sim.top_k_indices(ref_sc, 5)
        self.assertEqual(idx1.shape, (1, 5))
        self.assertEqual(idx1[0].tolist(), ref_idx)
        self.assertTrue(np.allclose(sc1[0], ref_sc[ref_idx], atol=1e-6))

        # k == 0, k < 0, empty library, empty queries
        idx0, sc0 = sim.batch_top_k_cosine(self.X[:3], self.U, 0)
        self.assertEqual(idx0.shape, (3, 0))
        self.assertEqual(sc0.shape, (3, 0))

        idx_neg, sc_neg = sim.batch_top_k_cosine(self.X[:3], self.U, -5)
        self.assertEqual(idx_neg.shape, (3, 0))
        self.assertEqual(sc_neg.shape, (3, 0))

        empty_u = np.zeros((0, 32), dtype=np.float32)
        idx_eu, sc_eu = sim.batch_top_k_cosine(self.X[:2], empty_u, 5)
        self.assertEqual(idx_eu.shape, (2, 0))
        self.assertEqual(sc_eu.shape, (2, 0))

        empty_q = np.zeros((0, 32), dtype=np.float32)
        idx_eq, sc_eq = sim.batch_top_k_cosine(empty_q, self.U, 5)
        self.assertEqual(idx_eq.shape, (0, 0))
        self.assertEqual(sc_eq.shape, (0, 0))

        # Zero-norm query rejected (single and mixed batch, even when k == 0)
        with self.assertRaises(sim.LibraryError):
            sim.batch_top_k_cosine(np.zeros((1, 32), dtype=np.float32), self.U, 5)
        mixed_zero = np.vstack([self.X[:2], np.zeros((1, 32), dtype=np.float32)])
        with self.assertRaises(sim.LibraryError):
            sim.batch_top_k_cosine(mixed_zero, self.U, 5)
        with self.assertRaises(sim.LibraryError):
            sim.batch_top_k_cosine(mixed_zero, self.U, 0)

        # Shape and dimension errors
        with self.assertRaises(sim.LibraryError):
            sim.batch_top_k_cosine(self.X[0], self.U, 5)
        with self.assertRaises(sim.LibraryError):
            sim.batch_top_k_cosine(self.X[:2], self.U[0], 5)
        with self.assertRaises(sim.LibraryError):
            sim.batch_top_k_cosine(np.ones((2, 16), dtype=np.float32), self.U, 5)

    def test_batch_top_k_cosine_on_chunk_progress_and_cancellation(self):
        progress: list[tuple[int, int]] = []
        sim.batch_top_k_cosine(
            self.X[:4],
            self.U,
            5,
            chunk_rows=25,
            on_chunk=lambda done, total: progress.append((done, total)),
        )
        self.assertEqual(progress, [(25, 60), (50, 60), (60, 60)])

        seen: list[int] = []

        def cancel_after_first(done: int, total: int) -> None:
            seen.append(done)
            raise RuntimeError("cancelled-mid-scan")

        with self.assertRaisesRegex(RuntimeError, "cancelled-mid-scan"):
            sim.batch_top_k_cosine(self.X[:4], self.U, 5, chunk_rows=20, on_chunk=cancel_after_first)
        self.assertEqual(seen, [20])

    def test_kmeans_recovers_blobs(self):
        labels, centers, inertia = sim.kmeans(self.U, 3, seed=0)
        # Each true blob maps to exactly one predicted cluster.
        for b in range(3):
            self.assertEqual(len(set(labels[self.truth == b].tolist())), 1)
        self.assertEqual(len(set(labels.tolist())), 3)
        self.assertGreater(sim.silhouette_cosine(self.U, labels), 0.9)
        reps = sim.cluster_representatives(self.U, labels, centers)
        self.assertEqual(len(reps), 3)

    def test_kmeans_clamps_k(self):
        labels, centers, _ = sim.kmeans(self.U[:2], 10)
        self.assertEqual(centers.shape[0], 2)

    def test_silhouette_undefined_cases(self):
        self.assertIsNone(sim.silhouette_cosine(self.U, self.np.zeros(60, dtype=int)))
        # n == uniq.size (every row is its own cluster)
        self.assertIsNone(sim.silhouette_cosine(self.U[:5], self.np.arange(5)))
        # n > SILHOUETTE_MAX_ROWS
        too_big = self.np.ones((sim.SILHOUETTE_MAX_ROWS + 1, 2), dtype=self.np.float32)
        too_big_labels = self.np.arange(sim.SILHOUETTE_MAX_ROWS + 1) % 2
        self.assertIsNone(sim.silhouette_cosine(too_big, too_big_labels))
        # Invalid shapes
        self.assertIsNone(sim.silhouette_cosine(self.np.ones(4, dtype=self.np.float32), self.np.array([0, 0, 1, 1])))
        self.assertIsNone(sim.silhouette_cosine(self.U[:4], self.np.array([0, 1, 1])))
        self.assertIsNone(sim.silhouette_cosine(self.U[:4], self.np.array([[0, 0], [1, 1]])))

    def _reference_silhouette_cosine(self, mat, labels):
        np = self.np
        n = int(mat.shape[0])
        uniq = np.unique(labels)
        dist = np.clip(1.0 - (mat @ mat.T), 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            own = labels == labels[i]
            own_count = int(own.sum()) - 1
            if own_count <= 0:
                scores[i] = 0.0
                continue
            a = float(dist[i][own].sum()) / own_count
            b = min(
                float(dist[i][labels == c].mean())
                for c in uniq
                if c != labels[i] and int((labels == c).sum()) > 0
            )
            denom = max(a, b)
            scores[i] = 0.0 if denom <= 1e-12 else (b - a) / denom
        return float(scores.mean())

    def test_silhouette_matches_reference_formula(self):
        rng = self.np.random.default_rng(123)
        mat = sim.normalize_rows(rng.normal(size=(80, 16)).astype(self.np.float32))
        labels = rng.integers(0, 7, size=80, dtype=self.np.int32)
        expected = self._reference_silhouette_cosine(mat, labels)
        actual = sim.silhouette_cosine(mat, labels)
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(actual, expected, places=6)

    def test_silhouette_singleton_and_zero_denominator(self):
        import warnings

        # Includes a singleton cluster (label 2)
        rng = self.np.random.default_rng(99)
        mat = sim.normalize_rows(rng.normal(size=(7, 8)).astype(self.np.float32))
        labels = self.np.array([0, 0, 0, 1, 1, 1, 2], dtype=self.np.int32)
        expected = self._reference_silhouette_cosine(mat, labels)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            actual = sim.silhouette_cosine(mat, labels)
        self.assertEqual(caught, [])
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(actual, expected, places=6)

        # Identical unit vectors across two clusters -> a == 0, b == 0, denom <= 1e-12
        ident = self.np.tile(self.np.array([1.0, 0.0, 0.0, 0.0], dtype=self.np.float32), (6, 1))
        ident_labels = self.np.array([0, 0, 0, 1, 1, 1], dtype=self.np.int32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            zero_score = sim.silhouette_cosine(ident, ident_labels)
        self.assertEqual(caught, [])
        self.assertEqual(zero_score, 0.0)

    def test_silhouette_non_contiguous_and_negative_labels(self):
        remapped = self.np.where(self.truth == 0, -10, self.np.where(self.truth == 1, 5, 999))
        base = sim.silhouette_cosine(self.U, self.truth)
        alt = sim.silhouette_cosine(self.U, remapped)
        self.assertIsNotNone(base)
        self.assertIsNotNone(alt)
        self.assertAlmostEqual(alt, base, places=12)

    def test_maxmin_spans_all_blobs_and_is_deterministic(self):
        picks = sim.maxmin_pick(self.U, 3)
        self.assertEqual(sorted(self.truth[picks].tolist()), [0, 1, 2])
        self.assertEqual(picks, sim.maxmin_pick(self.U, 3))
        self.assertEqual(len(set(sim.maxmin_pick(self.U, 100))), 60)  # clamped, no repeats
        spread = sim.pick_spread(self.U, picks)
        self.assertGreater(spread["min_distance"], 0.5)

    def test_top_k_indices_parity_ties_exclude_and_nans(self):
        np = self.np

        def ref_top_k(scores, k: int, exclude: set[int] | None = None) -> list[int]:
            exc = exclude or set()
            k = max(int(k), 0)
            if k == 0:
                return []
            order = np.argsort(-np.asarray(scores, dtype=np.float32), kind="stable")
            out: list[int] = []
            for idx in order:
                i = int(idx)
                if i in exc:
                    continue
                out.append(i)
                if len(out) >= k:
                    break
            return out

        # Ties straddling the threshold, with and without out-of-range exclude indices
        tied = np.array([0.5, 0.9, 0.5, 0.9, 0.5, 0.5, 0.1, -0.0, 0.0], dtype=np.float32)
        for k in range(-1, len(tied) + 3):
            for exc in (None, set(), {1}, {0, 2, 3}, {-5, 2, 999}):
                self.assertEqual(
                    sim.top_k_indices(tied, k, exclude=exc),
                    ref_top_k(tied, k, exclude=exc),
                    f"mismatch for k={k}, exclude={exc}",
                )

        # NaN scores (below threshold, at threshold, and all-NaN) and +/-inf
        nan_cases = [
            np.array([0.8, np.nan, 0.5, 0.5, np.nan, 0.2], dtype=np.float32),
            np.array([np.nan, np.nan, 0.3, np.nan], dtype=np.float32),
            np.array([np.nan, np.nan, np.nan], dtype=np.float32),
            np.array([np.inf, 1.0, np.inf, -np.inf, np.nan, -np.inf], dtype=np.float32),
            np.array([], dtype=np.float32),
        ]
        for arr in nan_cases:
            for k in (0, 1, 2, 4, 10):
                for exc in (None, {0}, {0, 2, 99}):
                    self.assertEqual(
                        sim.top_k_indices(arr, k, exclude=exc),
                        ref_top_k(arr, k, exclude=exc),
                    )

        # Randomized quantized scores (heavy ties) with random exclude sets
        rng = np.random.default_rng(2026)
        quant = rng.integers(-5, 6, size=250).astype(np.float32) / np.float32(5.0)
        exc_rand = set(rng.integers(-10, 260, size=30).tolist())
        for k in (1, 5, 20, 50, 220, 300):
            self.assertEqual(
                sim.top_k_indices(quant, k, exclude=exc_rand),
                ref_top_k(quant, k, exclude=exc_rand),
            )

    def test_kmeans_plus_plus_duplicate_rows_and_optional_sq_norms(self):
        np = self.np
        # Duplicate rows force ||x||^2 - 2 x.c + ||c||^2 cancellation near 0.0
        base = sim.normalize_rows(np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, -2.0, 1.0]], dtype=np.float32))
        dups = np.vstack([np.repeat(base[:1], 10, axis=0), np.repeat(base[1:], 10, axis=0)])
        c1 = sim._kmeans_plus_plus(dups, 4, np.random.default_rng(11))
        sq = np.einsum("ij,ij->i", dups, dups)
        c2 = sim._kmeans_plus_plus(dups, 4, np.random.default_rng(11), sq_norms=sq)
        self.assertEqual(c1.dtype, np.float32)
        self.assertTrue(np.array_equal(c1, c2))
        self.assertTrue(np.isfinite(c1).all())

    def test_lloyd_empty_cluster_and_reference_parity(self):
        import warnings

        np = self.np
        # Place cluster 2 far from all points so it stays empty
        far_center = np.full((1, self.U.shape[1]), 100.0, dtype=np.float32)
        init_centers = np.vstack([self.U[0:1], self.U[20:21], far_center]).astype(np.float32)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            labels, centers, inertia = sim._lloyd(self.U, init_centers.copy(), max_iter=20)
        self.assertEqual(caught, [])
        self.assertEqual(centers.dtype, np.float32)
        self.assertTrue(np.array_equal(centers[2], far_center[0]))
        self.assertNotIn(2, labels.tolist())
        self.assertTrue(np.isfinite(inertia))
        self.assertGreaterEqual(inertia, 0.0)

        # Reference Lloyd parity (including max_iter=0 and max_iter=1 non-converged)
        for max_iter in (0, 1, 20):
            c_ref = init_centers.copy()
            lbl_ref = np.zeros(self.U.shape[0], dtype=np.int32)
            sq_ref = np.sum(self.U ** 2, axis=1, keepdims=True)
            for _ in range(max_iter):
                dist_ref = sq_ref - 2.0 * (self.U @ c_ref.T) + np.sum(c_ref ** 2, axis=1)[None, :]
                new_lbl = np.argmin(dist_ref, axis=1).astype(np.int32)
                if np.array_equal(new_lbl, lbl_ref):
                    lbl_ref = new_lbl
                    break
                lbl_ref = new_lbl
                for j in range(c_ref.shape[0]):
                    members = self.U[lbl_ref == j]
                    if members.shape[0]:
                        c_ref[j] = members.mean(axis=0)
            dist_ref = sq_ref - 2.0 * (self.U @ c_ref.T) + np.sum(c_ref ** 2, axis=1)[None, :]
            inertia_ref = float(np.maximum(np.min(dist_ref, axis=1), 0.0).sum())

            lbl_got, c_got, inertia_got = sim._lloyd(self.U, init_centers.copy(), max_iter=max_iter)
            self.assertTrue(np.array_equal(lbl_got, lbl_ref))
            self.assertTrue(np.allclose(c_got, c_ref, atol=1e-5))
            self.assertAlmostEqual(inertia_got, inertia_ref, places=4)

    def test_cluster_representatives_parity_and_empty_cluster(self):
        np = self.np
        rng = np.random.default_rng(77)
        mat = sim.normalize_rows(rng.standard_normal((120, 64), dtype=np.float32))
        labels = rng.integers(0, 4, size=120, dtype=np.int32)
        # Leave cluster 4 empty in labels
        centers = sim.normalize_rows(rng.standard_normal((5, 64), dtype=np.float32))

        expected: dict[int, int] = {}
        for j in range(centers.shape[0]):
            members = np.flatnonzero(labels == j)
            if members.size == 0:
                continue
            d = np.sum((mat[members] - centers[j]) ** 2, axis=1)
            expected[j] = int(members[int(np.argmin(d))])

        actual = sim.cluster_representatives(mat, labels, centers)
        self.assertEqual(actual, expected)
        self.assertNotIn(4, actual)

    def test_maxmin_pick_parity_and_determinism(self):
        np = self.np
        rng = np.random.default_rng(314)
        mat = sim.normalize_rows(rng.standard_normal((80, 48), dtype=np.float32))

        def ref_maxmin(m, n_pick: int, seed_index: int | None = None) -> list[int]:
            n = int(m.shape[0])
            n_pick = max(1, min(int(n_pick), n))
            if seed_index is None:
                centroid = m.mean(axis=0)
                first = int(np.argmax(np.sum((m - centroid) ** 2, axis=1)))
            else:
                first = int(seed_index) % n
            picked = [first]
            nearest = np.clip(1.0 - (m @ m[first]), 0.0, 2.0)
            nearest[first] = -1.0
            while len(picked) < n_pick:
                nxt = int(np.argmax(nearest))
                if nearest[nxt] < 0:
                    break
                picked.append(nxt)
                nearest = np.minimum(nearest, np.clip(1.0 - (m @ m[nxt]), 0.0, 2.0))
                nearest[nxt] = -1.0
            return picked

        for seed_idx in (None, 0, 17):
            for n_pick in (1, 10, 80, 120):
                got = sim.maxmin_pick(mat, n_pick, seed_index=seed_idx)
                exp = ref_maxmin(mat, n_pick, seed_index=seed_idx)
                self.assertEqual(got, exp, f"mismatch for seed_index={seed_idx}, n_pick={n_pick}")
                self.assertEqual(got, sim.maxmin_pick(mat, n_pick, seed_index=seed_idx))

        with self.assertRaises(sim.LibraryError):
            sim.maxmin_pick(np.zeros((0, 4), dtype=np.float32), 1)

    def test_pca_shapes(self):
        coords, ratio = sim.pca_2d(self.U)
        self.assertEqual(len(coords), 60)
        self.assertAlmostEqual(sum(ratio), sum(ratio))  # finite
        self.assertLessEqual(sum(ratio), 1.0 + 1e-6)

    def test_pca_edge_cases(self):
        np = self.np
        # n == 0
        coords0, ratio0 = sim.pca_2d(np.zeros((0, 16), dtype=np.float32))
        self.assertEqual(coords0, [])
        self.assertEqual(ratio0, [0.0, 0.0])

        # n == 1
        coords1, ratio1 = sim.pca_2d(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
        self.assertEqual(coords1, [[0.0, 0.0]])
        self.assertEqual(ratio1, [1.0, 0.0])

        # d == 1 (must zero-pad second column)
        x_1d = np.array([[1.0], [2.0], [4.0], [5.0]], dtype=np.float32)
        coords_1d, ratio_1d = sim.pca_2d(x_1d)
        self.assertEqual(len(coords_1d), 4)
        self.assertTrue(all(isinstance(row, list) and len(row) == 2 for row in coords_1d))
        self.assertTrue(all(row[1] == 0.0 for row in coords_1d))
        self.assertAlmostEqual(ratio_1d[0], 1.0, places=5)
        self.assertEqual(ratio_1d[1], 0.0)
        self.assertTrue(all(isinstance(v, float) for v in ratio_1d))

    def test_pca_constant_matrices(self):
        np = self.np
        for shape in ((5, 4), (20, 32)):
            const = np.full(shape, 3.5, dtype=np.float32)
            coords, ratio = sim.pca_2d(const)
            self.assertEqual(len(coords), shape[0])
            self.assertEqual(ratio, [0.0, 0.0])
            self.assertTrue(all(row == [0.0, 0.0] for row in coords))

    def test_pca_determinism(self):
        np = self.np
        rng = np.random.default_rng(123)
        mat = rng.standard_normal((80, 2048), dtype=np.float32)
        c1, r1 = sim.pca_2d(mat)
        c2, r2 = sim.pca_2d(mat)
        self.assertEqual(c1, c2)
        self.assertEqual(r1, r2)

    def test_pca_matches_full_svd_on_2048d(self):
        np = self.np
        rng = np.random.default_rng(2026)
        n, d = 120, 2048
        # Structured synthetic 2,048-D embeddings (signal subspace + isotropic noise).
        latent = rng.standard_normal((n, 6), dtype=np.float32)
        basis = rng.standard_normal((6, d), dtype=np.float32)
        weights = np.array([12.0, 8.0, 4.0, 2.0, 1.0, 0.5], dtype=np.float32)
        mat = (latent * weights) @ basis + 0.25 * rng.standard_normal((n, d), dtype=np.float32)
        mat = mat.astype(np.float32)

        coords, ratio = sim.pca_2d(mat)
        coords_arr = np.asarray(coords, dtype=np.float64)

        centered = mat - mat.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        _, s_ref, vt_ref = np.linalg.svd(centered, full_matrices=False)
        coords_ref = (centered @ vt_ref[:2].T).astype(np.float64)
        total_ref = float(np.sum(centered.astype(np.float64) ** 2))
        ratio_ref = [float((float(s_ref[i]) ** 2) / total_ref) for i in range(2)]

        for got, exp in zip(ratio, ratio_ref, strict=True):
            self.assertLess(abs(got - exp) / exp, 1e-4)

        # Pairwise Euclidean distances in the 2D projection are sign-invariant.
        diff_got = coords_arr[:, None, :] - coords_arr[None, :, :]
        diff_ref = coords_ref[:, None, :] - coords_ref[None, :, :]
        dist_got = np.linalg.norm(diff_got, axis=-1)
        dist_ref = np.linalg.norm(diff_ref, axis=-1)
        rel_err = float(np.linalg.norm(dist_got - dist_ref) / np.linalg.norm(dist_ref))
        self.assertLess(rel_err, 1e-4)

        # Small-matrix exact fallback (min(n, d) <= 12).
        small = mat[:10]
        c_small, r_small = sim.pca_2d(small)
        c_small_arr = np.asarray(c_small, dtype=np.float64)
        small_centered = small - small.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        _, s_s, vt_s = np.linalg.svd(small_centered, full_matrices=False)
        c_s_ref = (small_centered @ vt_s[:2].T).astype(np.float64)
        tot_s = float(np.sum(small_centered.astype(np.float64) ** 2))
        r_s_ref = [float((float(s_s[i]) ** 2) / tot_s) for i in range(2)]
        for got, exp in zip(r_small, r_s_ref, strict=True):
            self.assertLess(abs(got - exp) / exp, 1e-5)
        d_s_got = np.linalg.norm(c_small_arr[:, None, :] - c_small_arr[None, :, :], axis=-1)
        d_s_ref = np.linalg.norm(c_s_ref[:, None, :] - c_s_ref[None, :, :], axis=-1)
        self.assertLess(float(np.linalg.norm(d_s_got - d_s_ref) / np.linalg.norm(d_s_ref)), 1e-5)

    def test_load_matrix_validates_shape(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.npy"
            self.np.save(p, self.np.zeros(5))
            with self.assertRaises(sim.LibraryError):
                sim.load_matrix(p)
            self.np.save(p, self.np.zeros((3, 4), dtype=self.np.float64))
            self.assertEqual(sim.load_matrix(p).dtype, self.np.float32)

    def test_valid_row_mask_chunked_matches_valid_row_mask(self):
        from unittest import mock

        np = self.np
        with tempfile.TemporaryDirectory() as d:
            mat = np.ones((10, 8), dtype=np.float32)
            mat[0, :] = np.nan
            mat[3, 4] = np.nan
            mat[9, :] = np.nan
            p = Path(d) / "chunked.npy"
            np.save(p, mat)

            expected = sim.valid_row_mask(mat)
            got = sim.valid_row_mask_chunked(p, chunk_rows=3)
            self.assertEqual(got.dtype, np.bool_)
            self.assertTrue(np.array_equal(got, expected))

            # Reject non-2D
            p1d = Path(d) / "bad1d.npy"
            np.save(p1d, np.zeros(5, dtype=np.float32))
            with self.assertRaises(sim.LibraryError):
                sim.valid_row_mask_chunked(p1d)

            # Reject > MAX_LIBRARY_ROWS
            with mock.patch.object(sim, "MAX_LIBRARY_ROWS", 5):
                with self.assertRaises(sim.LibraryError):
                    sim.valid_row_mask_chunked(p, chunk_rows=3)


if __name__ == "__main__":
    unittest.main()
