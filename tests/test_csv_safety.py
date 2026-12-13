"""Unit tests for app/csv_safety.py and library CSV round-trips.

All tests in this module are standard-library only (with optional numpy checks
when numpy is installed) so they always run in dependency-free CI.
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import numbers
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import similarity as sim  # noqa: E402
from app.csv_safety import (  # noqa: E402
    FORMULA_LEADING_CHARS,
    needs_csv_sanitization,
    sanitize_csv_cell,
    sanitize_csv_row,
    unsanitize_csv_cell,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class _CustomReal(numbers.Real):
    """Minimal numbers.Real stand-in to verify generic real numeric types without numpy."""

    def __init__(self, value: float):
        self._v = float(value)

    def __float__(self):
        return self._v

    def __trunc__(self):
        return int(self._v)

    def __floor__(self):
        return int(self._v)

    def __ceil__(self):
        return int(self._v)

    def __round__(self, ndigits=None):
        return round(self._v, ndigits)

    def __add__(self, other):
        return NotImplemented

    def __radd__(self, other):
        return NotImplemented

    def __neg__(self):
        return _CustomReal(-self._v)

    def __pos__(self):
        return self

    def __mul__(self, other):
        return NotImplemented

    def __rmul__(self, other):
        return NotImplemented

    def __truediv__(self, other):
        return NotImplemented

    def __rtruediv__(self, other):
        return NotImplemented

    def __pow__(self, other):
        return NotImplemented

    def __rpow__(self, other):
        return NotImplemented

    def __abs__(self):
        return _CustomReal(abs(self._v))

    def __eq__(self, other):
        return self._v == other

    def __lt__(self, other):
        return self._v < other

    def __le__(self, other):
        return self._v <= other

    def __mod__(self, other):
        return NotImplemented

    def __rmod__(self, other):
        return NotImplemented

    def __floordiv__(self, other):
        return NotImplemented

    def __rfloordiv__(self, other):
        return NotImplemented


class SanitizeCsvCellTests(unittest.TestCase):
    def test_formula_prefixes_are_neutralized(self):
        cases = [
            ("=1+1", "'=1+1"),
            ("=CMD|' /C calc'!A0", "'=CMD|' /C calc'!A0"),
            ("+1+1", "'+1+1"),
            ("+SUM(A1:A2)", "'+SUM(A1:A2)"),
            ("-1+1", "'-1+1"),
            ("-2+3+cmd|' /C calc'!A0", "'-2+3+cmd|' /C calc'!A0"),
            ("@SUM(1,2)", "'@SUM(1,2)"),
            ("\t=1+1", "'\t=1+1"),
            ("\tEthanol", "'\tEthanol"),
            ("\t-1.23", "'\t-1.23"),
            ("\r=1+1", "'\r=1+1"),
            ("\rEthanol", "'\rEthanol"),
            ("  =1+1", "'  =1+1"),
            ("  +SUM(A1)", "'  +SUM(A1)"),
            ("  -cmd", "'  -cmd"),
            ("  @SUM(1,2)", "'  @SUM(1,2)"),
            ("-", "'-"),
            ("+", "'+"),
            ("-inf", "'-inf"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                out = sanitize_csv_cell(raw)
                self.assertEqual(out, expected)
                self.assertFalse(out.startswith(FORMULA_LEADING_CHARS))

    def test_numeric_types_and_numeric_strings_are_preserved(self):
        self.assertEqual(sanitize_csv_cell(0), 0)
        self.assertEqual(sanitize_csv_cell(-42), -42)
        self.assertEqual(sanitize_csv_cell(-1.23), -1.23)
        self.assertEqual(sanitize_csv_cell(3.14159), 3.14159)
        self.assertIs(sanitize_csv_cell(True), True)
        self.assertIs(sanitize_csv_cell(False), False)

        custom_neg = _CustomReal(-0.75)
        self.assertIs(sanitize_csv_cell(custom_neg), custom_neg)

        for num_str in ("-1.23", "-0.00045", "-1.23e-05", "-1E+5", "0", "3.14", "+1.23", ".5", "-.5"):
            with self.subTest(num_str=num_str):
                self.assertEqual(sanitize_csv_cell(num_str), num_str)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_numpy_numeric_scalars_are_preserved(self):
        import numpy as np

        neg_int = np.int64(-7)
        neg_float = np.float32(-1.25)
        self.assertIs(sanitize_csv_cell(neg_int), neg_int)
        self.assertIs(sanitize_csv_cell(neg_float), neg_float)

    def test_empty_none_and_normal_strings(self):
        self.assertEqual(sanitize_csv_cell(""), "")
        self.assertEqual(sanitize_csv_cell(None), "")
        self.assertEqual(sanitize_csv_cell("Ethanol"), "Ethanol")
        self.assertEqual(sanitize_csv_cell("c1ccccc1"), "c1ccccc1")
        self.assertEqual(sanitize_csv_cell("CC(=O)Oc1ccccc1C(=O)O"), "CC(=O)Oc1ccccc1C(=O)O")
        self.assertEqual(sanitize_csv_cell("   "), "   ")

    def test_idempotency_avoids_double_prefixing(self):
        for raw in ("=1+1", "+SUM(A1)", "-1+1", "@SUM(1,2)", "\t=1+1", "\r=1+1"):
            once = sanitize_csv_cell(raw)
            twice = sanitize_csv_cell(once)
            self.assertEqual(once, twice)

    def test_unsanitize_reverses_only_formula_prefix(self):
        self.assertEqual(unsanitize_csv_cell("'=1+1"), "=1+1")
        self.assertEqual(unsanitize_csv_cell("'+1+1"), "+1+1")
        self.assertEqual(unsanitize_csv_cell("'-1+1"), "-1+1")
        self.assertEqual(unsanitize_csv_cell("'@SUM(1,2)"), "@SUM(1,2)")
        self.assertEqual(unsanitize_csv_cell("'\tEthanol"), "\tEthanol")
        self.assertEqual(unsanitize_csv_cell("'\rEthanol"), "\rEthanol")
        # Plain text starting with an apostrophe is NOT stripped.
        self.assertEqual(unsanitize_csv_cell("'Ethanol"), "'Ethanol")
        self.assertEqual(unsanitize_csv_cell("'-1.23"), "'-1.23")
        self.assertEqual(unsanitize_csv_cell("Ethanol"), "Ethanol")
        self.assertFalse(needs_csv_sanitization("-1.23"))

    def test_sanitize_csv_row(self):
        row = ["=1+1", "c1ccccc1", -0.456, "-1.23", None, "Ethanol"]
        self.assertEqual(sanitize_csv_row(row), ["'=1+1", "c1ccccc1", -0.456, "-1.23", "", "Ethanol"])

    def test_standalone_script_import_for_wsl_worker(self):
        """app/wsl_worker.py runs as a standalone script with app/ on sys.path."""
        app_dir = str(ROOT / "app")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {app_dir!r}); "
                "from csv_safety import sanitize_csv_cell; "
                "from similarity import pca_2d, write_embeddings_csv; "
                "assert callable(pca_2d); "
                "assert callable(write_embeddings_csv); "
                "assert sanitize_csv_cell('=1+1') == \"'=1+1\"; "
                "assert sanitize_csv_cell('-1.23') == '-1.23'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class SimilarityCsvRoundTripTests(unittest.TestCase):
    def test_write_rows_csv_sanitizes_and_preserves_numbers(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "search.csv"
            sim.write_rows_csv(
                out,
                ["rank", "name", "smiles", "cosine_similarity", "library_index"],
                [
                    [1, "=1+1", "c1ccccc1", -0.25, 0],
                    [2, "+SUM(A1:A2)", "CCO", 0.9123, 1],
                    [3, "Ethanol", "CCO", "-0.5", 2],
                ],
            )
            with out.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["rank", "name", "smiles", "cosine_similarity", "library_index"])
            self.assertEqual(rows[1], ["1", "'=1+1", "c1ccccc1", "-0.25", "0"])
            self.assertEqual(rows[2], ["2", "'+SUM(A1:A2)", "CCO", "0.9123", "1"])
            self.assertEqual(rows[3], ["3", "Ethanol", "CCO", "-0.5", "2"])

    def test_read_library_index_round_trip_no_double_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            lib_csv = Path(td) / "lib.csv"
            sim.write_rows_csv(
                lib_csv,
                ["name", "smiles", "zao0", "zao1"],
                [
                    ["=1+1", "c1ccccc1", "-0.1234", "0.5678"],
                    ["@SUM(1,2)", "CCO", "-1.5", "2.0"],
                    ["Ethanol", "CCO", "0.1", "0.2"],
                ],
            )
            names, smiles = sim.read_library_index(lib_csv)
            self.assertEqual(names, ["=1+1", "@SUM(1,2)", "Ethanol"])
            self.assertEqual(smiles, ["c1ccccc1", "CCO", "CCO"])

            reexport_csv = Path(td) / "reexport.csv"
            sim.write_rows_csv(
                reexport_csv,
                ["rank", "name", "smiles", "cosine_similarity", "library_index"],
                [[i + 1, nm, smi, -0.1 * (i + 1), i] for i, (nm, smi) in enumerate(zip(names, smiles))],
            )
            with reexport_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[1][1], "'=1+1")
            self.assertEqual(rows[2][1], "'@SUM(1,2)")
            self.assertEqual(rows[3][1], "Ethanol")
            self.assertEqual(rows[1][3], "-0.1")

    def test_write_embeddings_csv_byte_identical_to_reference_csv_writer(self):
        import math

        nan = float("nan")
        names = [
            "NormalMol",
            "=1+1",
            "+SUM(A1:A2)",
            "-cmd|' /C calc'!A0",
            '@SUM(1,2),"quoted"',
            "comma,name",
            "multi\nline",
            "\tTabName",
            "\rCrName",
        ]
        smiles = [
            "CCO",
            "=BAD_SMI",
            "c1ccccc1",
            "+SMI",
            'C"C,O',
            "INVALID_ALL_NAN",
            "PARTIAL_NAN",
            "CC(=O)O",
            "CCC",
        ]
        raw_rows = [
            [0.0, -0.0, 1.23456789, -0.000123456789],
            [-0.5, 0.5, 1e-5, 1e9],
            [1.0, -2.5, 3.14159265, -42.0],
            [0.25, -0.75, 12345678.0, -0.00001],
            [0.125, -0.25, 0.5, -1.0],
            [nan, nan, nan, nan],
            [nan, -0.125, nan, 2.5],
            [0.0, 1.0, -1.0, 0.33333334],
            [-9.87654321, 0.0001, -1e-6, 4.2],
        ]

        def write_reference(path: Path, matrix_rows) -> bytes:
            dim = len(matrix_rows[0]) if matrix_rows else 0
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["name", "smiles"] + [f"zao{i}" for i in range(dim)])
                for nm, smi, row in zip(names, smiles, matrix_rows, strict=True):
                    writer.writerow(
                        sanitize_csv_row([nm, smi])
                        + ["" if math.isnan(float(v)) else f"{float(v):.9g}" for v in row]
                    )
            return path.read_bytes()

        with tempfile.TemporaryDirectory() as td:
            ref_list_bytes = write_reference(Path(td) / "ref_list.csv", raw_rows)
            out_list = Path(td) / "out_list.csv"
            sim.write_embeddings_csv(out_list, names, smiles, raw_rows)
            self.assertEqual(out_list.read_bytes(), ref_list_bytes)

            # Verify library index round-trip restores original names and SMILES.
            rt_names, rt_smiles = sim.read_library_index(out_list)
            self.assertEqual(rt_names, names)
            self.assertEqual(rt_smiles, smiles)

            if HAS_NUMPY:
                import numpy as np

                for dtype in (np.float32, np.float64):
                    with self.subTest(dtype=dtype):
                        arr = np.asarray(raw_rows, dtype=dtype)
                        ref_np_bytes = write_reference(Path(td) / f"ref_{dtype.__name__}.csv", arr.tolist())
                        out_np = Path(td) / f"out_{dtype.__name__}.csv"
                        sim.write_embeddings_csv(out_np, names, smiles, arr)
                        self.assertEqual(out_np.read_bytes(), ref_np_bytes)

    def test_write_embeddings_csv_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            # Zero-column matrix (dim == 0): no trailing comma in header or rows.
            zero_col_list = Path(td) / "zero_col_list.csv"
            sim.write_embeddings_csv(zero_col_list, ["=1+1", "Ethanol"], ["CCO", "CCC"], [[], []])
            self.assertEqual(
                zero_col_list.read_bytes(),
                b"name,smiles\r\n'=1+1,CCO\r\nEthanol,CCC\r\n",
            )

            # Zero-row matrix (empty sequence): header only.
            zero_row_list = Path(td) / "zero_row_list.csv"
            sim.write_embeddings_csv(zero_row_list, [], [], [])
            self.assertEqual(zero_row_list.read_bytes(), b"name,smiles\r\n")

            # Length mismatch raises ValueError (strict=True).
            with self.assertRaises(ValueError):
                sim.write_embeddings_csv(
                    Path(td) / "mismatch_list.csv",
                    ["A", "B"],
                    ["CCO"],
                    [[1.0, 2.0], [3.0, 4.0]],
                )
            with self.assertRaises(ValueError):
                sim.write_embeddings_csv(
                    Path(td) / "mismatch_rows.csv",
                    ["A"],
                    ["CCO"],
                    [[1.0, 2.0], [3.0, 4.0]],
                )

            if HAS_NUMPY:
                import numpy as np

                zero_col_np = Path(td) / "zero_col_np.csv"
                sim.write_embeddings_csv(
                    zero_col_np,
                    ["=1+1", "Ethanol"],
                    ["CCO", "CCC"],
                    np.empty((2, 0), dtype=np.float32),
                )
                self.assertEqual(
                    zero_col_np.read_bytes(),
                    b"name,smiles\r\n'=1+1,CCO\r\nEthanol,CCC\r\n",
                )

                zero_row_np = Path(td) / "zero_row_np.csv"
                sim.write_embeddings_csv(
                    zero_row_np,
                    [],
                    [],
                    np.empty((0, 3), dtype=np.float32),
                )
                self.assertEqual(zero_row_np.read_bytes(), b"name,smiles,zao0,zao1,zao2\r\n")

                with self.assertRaises(ValueError):
                    sim.write_embeddings_csv(
                        Path(td) / "mismatch_np.csv",
                        ["A", "B"],
                        ["CCO"],
                        np.zeros((2, 3), dtype=np.float32),
                    )


@contextlib.contextmanager
def _load_example_script(script_name: str, stubs: dict[str, types.ModuleType]):
    """Load an examples/<script>.py module with temporary sys.modules stubs and full restoration."""
    script_path = ROOT / "examples" / script_name
    mod_name = f"_test_example_{script_path.stem}"
    saved: dict[str, types.ModuleType | None] = {k: sys.modules.get(k) for k in stubs}
    saved[mod_name] = sys.modules.get(mod_name)
    try:
        for k, v in stubs.items():
            sys.modules[k] = v
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        for k, orig in saved.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


class CliCsvSafetyTests(unittest.TestCase):
    def test_stream_encode_library_sanitizes_and_round_trips(self):
        class _FakeMemmap:
            def __init__(self, shape):
                self.rows = [None] * shape[0]

            def __setitem__(self, idx, val):
                self.rows[idx] = val

            def flush(self):
                pass

        np_mod = types.ModuleType("numpy")
        np_mod.float32 = float
        np_mod.nan = float("nan")
        np_lib = types.ModuleType("numpy.lib")
        np_fmt = types.ModuleType("numpy.lib.format")
        np_fmt.open_memmap = lambda path, mode="w+", dtype=None, shape=(0, 0): _FakeMemmap(shape)
        np_lib.format = np_fmt
        np_mod.lib = np_lib

        torch_mod = types.ModuleType("torch")
        torch_cuda = types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
        )
        torch_mod.cuda = torch_cuda

        class _FakeZAOTransformer:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def stream(self, smiles_iter):
                for idx, smi in enumerate(smiles_iter):
                    yield smi, (None if idx == 1 else [0.25] * 2048)

        zao_mod = types.ModuleType("zao")
        zao_mod.ZAOTransformer = _FakeZAOTransformer

        stubs = {
            "numpy": np_mod,
            "numpy.lib": np_lib,
            "numpy.lib.format": np_fmt,
            "torch": torch_mod,
            "zao": zao_mod,
        }

        with tempfile.TemporaryDirectory() as td:
            in_csv = Path(td) / "input.csv"
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["name", "smiles"])
                w.writerow(["=1+1", "CC(=O)Oc1ccccc1C(=O)O"])
                w.writerow(["+SUM(1,2)", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"])
                w.writerow(["-1.23", "CCO"])
                w.writerow(["Normal", "@BAD_SMI"])

            out_prefix = Path(td) / "stream_out"
            with _load_example_script("stream_encode_library.py", stubs) as mod:
                argv = [
                    "stream_encode_library.py",
                    "--input",
                    str(in_csv),
                    "--smiles-col",
                    "smiles",
                    "--name-col",
                    "name",
                    "--output-prefix",
                    str(out_prefix),
                ]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    mod.main()

            index_csv = Path(f"{out_prefix}_index.csv")
            with index_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))

            self.assertEqual(rows[0], ["index", "name", "smiles", "ok"])
            self.assertEqual(rows[1], ["0", "'=1+1", "CC(=O)Oc1ccccc1C(=O)O", "1"])
            self.assertEqual(rows[2], ["1", "'+SUM(1,2)", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "0"])
            self.assertEqual(rows[3], ["2", "-1.23", "CCO", "1"])
            self.assertEqual(rows[4], ["3", "Normal", "'@BAD_SMI", "1"])
            for row in rows:
                for val in row:
                    self.assertFalse(needs_csv_sanitization(val), f"Unsanitized cell {val!r}")

            names, smiles = sim.read_library_index(index_csv)
            self.assertEqual(names, ["=1+1", "+SUM(1,2)", "-1.23", "Normal"])
            self.assertEqual(
                smiles,
                ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CCO", "@BAD_SMI"],
            )

    def test_preflight_check_sanitizes_headers_and_rows_and_preserves_numbers(self):
        with tempfile.TemporaryDirectory() as td:
            in_csv = Path(td) / "input.csv"
            out_csv = Path(td) / "clean.csv"
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["name", "smiles", "=note", "score"])
                w.writerow(["=1+1", "CC(=O)Oc1ccccc1C(=O)O", "@TEST", "-1.23"])
                w.writerow(["+SUM(1,2)", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "normal", "0.75"])

            fake_audit = {
                "valid_rdkit": 2,
                "eligible_count": 2,
                "failure_breakdown": {},
                "dedup_indices": [0, 1],
                "dedup_parents": ["CC(=O)Oc1ccccc1C(=O)O", "=CANON_SMI"],
                "salt_collision_groups": 0,
                "salt_collision_examples": [],
                "target_conflicts": 0,
                "generic_scaffolds": 2,
                "murcko_scaffolds": 2,
                "max_scaffold_count": 1,
                "recommended_cv": 2,
                "dominant_scaffold_warning": False,
                "gen_groups": ["=SCAF_A", "c1ccccc1"],
                "mur_groups": ["=SCAF_A", "c1ccccc1"],
            }

            with _load_example_script("preflight_check.py", {}) as mod:
                argv = [
                    "preflight_check.py",
                    "--input",
                    str(in_csv),
                    "--smiles-col",
                    "smiles",
                    "--name-col",
                    "name",
                    "--save-clean",
                    str(out_csv),
                ]
                with (
                    mock.patch.object(mod, "audit_dataset", return_value=fake_audit),
                    mock.patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    mod.main()
                    saved_export = out_csv.read_bytes()
                    for header, extra_cells, error in (
                        (["name", "smiles"], ["surplus"], "more fields than its header"),
                        (["name", "smiles", "=note", "'=note"], ["a", "b"], "column names collide"),
                    ):
                        with self.subTest(header=header):
                            with in_csv.open("w", encoding="utf-8", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow(header)
                                writer.writerows([["A", "CCO", *extra_cells], ["B", "CCN", *extra_cells]])
                            with self.assertRaisesRegex(ValueError, error):
                                mod.main()
                            self.assertEqual(out_csv.read_bytes(), saved_export)

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))

            self.assertEqual(rows[0], ["name", "smiles", "'=note", "score", "canonical_smiles", "scaffold"])
            self.assertEqual(
                rows[1],
                ["'=1+1", "CC(=O)Oc1ccccc1C(=O)O", "'@TEST", "-1.23", "CC(=O)Oc1ccccc1C(=O)O", "'=SCAF_A"],
            )
            self.assertEqual(
                rows[2],
                ["'+SUM(1,2)", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "normal", "0.75", "'=CANON_SMI", "c1ccccc1"],
            )
            for row in rows:
                for val in row:
                    self.assertFalse(needs_csv_sanitization(val), f"Unsanitized cell {val!r}")

    def test_scaffold_hopping_screen_unsanitizes_on_read_and_sanitizes_on_write(self):
        class _Fake1D:
            def __init__(self, data):
                self.data = list(data)

            def any(self):
                return any(self.data)

            def __invert__(self):
                return _Fake1D([not x for x in self.data])

            def __neg__(self):
                return _Fake1D([-x for x in self.data])

            def __getitem__(self, idx):
                return self.data[idx]

            def __len__(self):
                return len(self.data)

        class _Fake2D:
            def __init__(self, rows):
                self.rows = [list(r) for r in rows]
                self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)

            @property
            def T(self):
                return _Fake2D(list(zip(*self.rows)))

            def __getitem__(self, key):
                if isinstance(key, tuple) and key[0] == slice(None):
                    return _Fake1D([r[key[1]] for r in self.rows])
                if isinstance(key, _Fake1D):
                    return _Fake2D([self.rows[i] for i in key.data])
                return self.rows[key]

            def __gt__(self, threshold):
                return _Fake2D([[v > threshold for v in r] for r in self.rows])

            def __truediv__(self, other):
                return _Fake2D(
                    [[v / other.rows[i][0] for v in r] for i, r in enumerate(self.rows)]
                )

            def __matmul__(self, other):
                return _Fake2D(
                    [
                        [sum(a * b for a, b in zip(row, col)) for col in zip(*other.rows)]
                        for row in self.rows
                    ]
                )

            def max(self, axis=1):
                return _Fake1D([max(r) for r in self.rows])

            def mean(self, axis=1):
                return _Fake1D([sum(r) / len(r) for r in self.rows])

            def argmax(self, axis=1):
                return _Fake1D([max(range(len(r)), key=lambda j: r[j]) for r in self.rows])

        import math

        np_mod = types.ModuleType("numpy")
        np_mod.float32 = float
        np_mod.load = lambda path, mmap_mode=None: _Fake2D([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
        np_mod.isnan = lambda vec: _Fake1D([math.isnan(x) for x in vec.data])
        np_mod.flatnonzero = lambda mask: _Fake1D([i for i, v in enumerate(mask.data) if v])
        np_mod.asarray = lambda arr, dtype=None: arr
        np_mod.where = lambda cond, a, b: _Fake2D(
            [[a.rows[i][j] if cond.rows[i][j] else b for j in range(len(cond.rows[i]))] for i in range(len(cond.rows))]
        )
        np_mod.argsort = lambda vec: sorted(range(len(vec.data)), key=lambda i: vec.data[i])
        np_linalg = types.ModuleType("numpy.linalg")
        np_linalg.norm = lambda arr, axis=1, keepdims=True: _Fake2D(
            [[math.sqrt(sum(v * v for v in r))] for r in arr.rows]
        )
        np_mod.linalg = np_linalg

        rdkit_mod = types.ModuleType("rdkit")
        chem_mod = types.ModuleType("rdkit.Chem")
        chem_mod.MolFromSmiles = lambda s: s
        chem_mod.MolToSmiles = lambda m: m
        fp_mod = types.ModuleType("rdkit.Chem.rdFingerprintGenerator")
        fp_mod.GetMorganGenerator = lambda radius=2, fpSize=2048: types.SimpleNamespace(
            GetFingerprint=lambda m: m
        )
        chem_mod.rdFingerprintGenerator = fp_mod
        ds_mod = types.ModuleType("rdkit.DataStructs")
        ds_mod.TanimotoSimilarity = lambda a, b: 0.2
        rdkit_mod.Chem = chem_mod
        rdkit_mod.DataStructs = ds_mod

        class _FakeZAOTransformer:
            def __init__(self, **kwargs):
                pass

            def transform(self, queries):
                return _Fake2D([[1.0, 0.0] for _ in queries])

        zao_mod = types.ModuleType("zao")
        zao_mod.ZAOTransformer = _FakeZAOTransformer

        stubs = {
            "numpy": np_mod,
            "numpy.linalg": np_linalg,
            "rdkit": rdkit_mod,
            "rdkit.Chem": chem_mod,
            "rdkit.Chem.rdFingerprintGenerator": fp_mod,
            "rdkit.DataStructs": ds_mod,
            "zao": zao_mod,
        }

        with tempfile.TemporaryDirectory() as td:
            index_csv = Path(td) / "lib_index.csv"
            out_csv = Path(td) / "hits.csv"
            with index_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["index", "name", "smiles", "ok"])
                w.writerow(sanitize_csv_row([0, "=1+1", "CCO", 1]))
                w.writerow(sanitize_csv_row([1, "+SUM(1,2)", "=FORMULA_SMI", 1]))
                w.writerow(sanitize_csv_row([2, "-1.23", "c1ccccc1", 1]))

            with _load_example_script("scaffold_hopping_screen.py", stubs) as mod:
                names, smiles = mod.load_library_index(index_csv)
                self.assertEqual(names, ["=1+1", "+SUM(1,2)", "-1.23"])
                self.assertEqual(smiles, ["CCO", "=FORMULA_SMI", "c1ccccc1"])

                argv = [
                    "scaffold_hopping_screen.py",
                    "--query",
                    "CCN",
                    "--library-npy",
                    str(Path(td) / "dummy.npy"),
                    "--library-index",
                    str(index_csv),
                    "--output-csv",
                    str(out_csv),
                ]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    mod.main()

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))

            self.assertEqual(
                rows[0],
                ["rank", "name", "smiles", "zao_cosine", "ecfp4_tanimoto", "scaffold_hop"],
            )
            # No double-prefixing on '=1+1' or '+SUM(1,2)'; negative cosine preserved.
            self.assertEqual(rows[1], ["1", "'=1+1", "CCO", "1.0", "0.2", "True"])
            self.assertEqual(rows[2], ["2", "-1.23", "c1ccccc1", "0.0", "0.2", "False"])
            self.assertEqual(rows[3], ["3", "'+SUM(1,2)", "'=FORMULA_SMI", "-1.0", "0.2", "False"])
            for row in rows:
                for val in row:
                    self.assertFalse(needs_csv_sanitization(val), f"Unsanitized cell {val!r}")

    def test_rigorous_benchmark_ablation_sanitizes_preds_and_preserves_numbers(self):
        class _FakeProba:
            def __init__(self, rows):
                self._rows = rows
                self.shape = (len(rows), len(rows[0]))

            def __getitem__(self, key):
                if isinstance(key, tuple) and key[0] == slice(None):
                    return [r[key[1]] for r in self._rows]
                return self._rows[key[0]][key[1]]

        class _FakeIndexable(list):
            def __getitem__(self, key):
                if isinstance(key, list):
                    return [super(_FakeIndexable, self).__getitem__(i) for i in key]
                return super().__getitem__(key)

        np_mod = types.ModuleType("numpy")
        np_mod.asarray = lambda seq, dtype=None: _FakeIndexable(seq)
        np_mod.ndarray = list

        joblib_mod = types.ModuleType("joblib")
        joblib_mod.dump = lambda obj, path: None

        scipy_mod = types.ModuleType("scipy")
        scipy_stats = types.ModuleType("scipy.stats")
        scipy_stats.spearmanr = lambda a, b: types.SimpleNamespace(statistic=0.9)
        scipy_mod.stats = scipy_stats

        sklearn_mod = types.ModuleType("sklearn")
        sklearn_metrics = types.ModuleType("sklearn.metrics")
        sklearn_metrics.accuracy_score = lambda a, b: 1.0
        sklearn_metrics.average_precision_score = lambda a, b: 1.0
        sklearn_metrics.f1_score = lambda a, b, **kw: 1.0
        sklearn_metrics.mean_absolute_error = lambda a, b: 0.1
        sklearn_metrics.r2_score = lambda a, b: 0.95
        sklearn_metrics.roc_auc_score = lambda a, b: 1.0
        sklearn_metrics.root_mean_squared_error = lambda a, b: 0.2

        class _FakeSplitter:
            def __init__(self, **kwargs):
                pass

            def split(self, smiles, y, groups):
                yield ([0, 1], [2, 3])

        sklearn_ms = types.ModuleType("sklearn.model_selection")
        sklearn_ms.GroupShuffleSplit = _FakeSplitter
        sklearn_ms.StratifiedGroupKFold = _FakeSplitter
        sklearn_mod.metrics = sklearn_metrics
        sklearn_mod.model_selection = sklearn_ms

        class _FakeClassifier:
            def __init__(self, **kwargs):
                self.blocks_ = ["zao"]
                self.classes_ = ["+NEG", "=POS"]
                self.model_ = types.SimpleNamespace(
                    estimators=[("rf", None)],
                    estimators_=[types.SimpleNamespace(best_score_=0.9)],
                )

            def fit(self, X, y, groups=None):
                return self

            def predict(self, X):
                return ["=POS", "+NEG"]

            def predict_proba(self, X):
                return _FakeProba([[0.15, 0.85], [0.8, 0.2]])

        class _FakeRegressor:
            def __init__(self, **kwargs):
                self.blocks_ = ["zao"]
                self.model_ = types.SimpleNamespace(
                    estimators=[("rf", None)],
                    estimators_=[types.SimpleNamespace(best_score_=0.85)],
                )

            def fit(self, X, y, groups=None):
                return self

            def predict(self, X):
                return [-1.75, 0.5]

        zao_mod = types.ModuleType("zao")
        zao_mod.ZAOClassifier = _FakeClassifier
        zao_mod.ZAORegressor = _FakeRegressor
        zao_mod.ZAOTransformer = lambda **kwargs: object()
        zao_mod.scaffold_groups = lambda smiles, scaffold="generic": _FakeIndexable(
            [f"g{i}" for i in range(len(smiles))]
        )
        zao_pred = types.ModuleType("zao.predictors")
        zao_est = types.ModuleType("zao.predictors.estimator")
        zao_est.default_features = lambda **kwargs: []
        zao_pred.estimator = zao_est
        zao_mod.predictors = zao_pred

        stubs = {
            "joblib": joblib_mod,
            "numpy": np_mod,
            "scipy": scipy_mod,
            "scipy.stats": scipy_stats,
            "sklearn": sklearn_mod,
            "sklearn.metrics": sklearn_metrics,
            "sklearn.model_selection": sklearn_ms,
            "zao": zao_mod,
            "zao.predictors": zao_pred,
            "zao.predictors.estimator": zao_est,
        }

        with tempfile.TemporaryDirectory() as td:
            clf_csv = Path(td) / "clf.csv"
            clf_preds = Path(td) / "clf_preds.csv"
            with clf_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["smiles", "target"])
                w.writerow(["CCO", "=POS"])
                w.writerow(["CCC", "+NEG"])
                w.writerow(["=SMI_TEST", "=POS"])
                w.writerow(["c1ccccc1", "+NEG"])

            reg_csv = Path(td) / "reg.csv"
            reg_preds = Path(td) / "reg_preds.csv"
            with reg_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["smiles", "target"])
                w.writerow(["CCO", "1.0"])
                w.writerow(["CCC", "-0.5"])
                w.writerow(["@SMI_REG", "-2.5"])
                w.writerow(["c1ccccc1", "0.25"])

            with _load_example_script("rigorous_benchmark_ablation.py", stubs) as mod:
                clf_argv = [
                    "rigorous_benchmark_ablation.py",
                    "--csv",
                    str(clf_csv),
                    "--target-col",
                    "target",
                    "--task",
                    "classification",
                    "--save-preds",
                    str(clf_preds),
                ]
                with mock.patch.object(sys, "argv", clf_argv), contextlib.redirect_stdout(io.StringIO()):
                    mod.main()

                reg_argv = [
                    "rigorous_benchmark_ablation.py",
                    "--csv",
                    str(reg_csv),
                    "--target-col",
                    "target",
                    "--task",
                    "regression",
                    "--save-preds",
                    str(reg_preds),
                ]
                with mock.patch.object(sys, "argv", reg_argv), contextlib.redirect_stdout(io.StringIO()):
                    mod.main()

            with clf_preds.open("r", encoding="utf-8", newline="") as f:
                clf_rows = list(csv.reader(f))
            self.assertEqual(clf_rows[0], ["smiles", "actual", "predicted", "prob_pos"])
            self.assertEqual(clf_rows[1], ["'=SMI_TEST", "'=POS", "'=POS", "0.85"])
            self.assertEqual(clf_rows[2], ["c1ccccc1", "'+NEG", "'+NEG", "0.2"])
            for row in clf_rows:
                for val in row:
                    self.assertFalse(needs_csv_sanitization(val), f"Unsanitized cell {val!r}")

            with reg_preds.open("r", encoding="utf-8", newline="") as f:
                reg_rows = list(csv.reader(f))
            self.assertEqual(reg_rows[0], ["smiles", "actual", "predicted"])
            self.assertEqual(reg_rows[1], ["'@SMI_REG", "-2.5", "-1.75"])
            self.assertEqual(reg_rows[2], ["c1ccccc1", "0.25", "0.5"])
            for row in reg_rows:
                for val in row:
                    self.assertFalse(needs_csv_sanitization(val), f"Unsanitized cell {val!r}")

    def test_preflight_script_runs_directly_from_repo_root(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "preflight_check.py"), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
