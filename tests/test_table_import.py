"""Molecule input, source indexing and import limits without a model runtime."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from app import table_import
from app.table_import import parse_molecule_table as parse

ROOT = Path(__file__).resolve().parents[1]


class TableImportTests(unittest.TestCase):
    def test_shipped_tables_do_not_train_on_names(self):
        for filename, label in (("esol_demo_24", "logS"), ("cns_bbb_demo_30", "bbb_class"),
                                ("studio_demo_6", None)):
            with self.subTest(name=filename):
                path = ROOT / "examples" / "data" / (filename + ".csv")
                data = parse(path.read_bytes(), path.name)
                self.assertEqual(data["suggested_target"], label)
                self.assertEqual(data["name_col"], "name")
                self.assertEqual(data["target_candidates"][0], "name")

    def test_separators_quotes_and_encoding(self):
        data = parse('"compound,name";SMILES;logS\r\n"one; two, ""three""";CCO;-1.05\r\n'.encode("utf-16"), "m.CSV")
        self.assertEqual(data["source"]["format"], "semicolon")
        self.assertEqual(data["source"]["encoding"], "UTF-16")
        self.assertEqual(data["rows"][0]["compound,name"], 'one; two, "three"')
        for name in ("x.tsv", "x.csv", "x.txt"):
            data = parse('\ufeff名称\tisomeric SMILES\t目标\n"试剂\tA"\tCC\t1'.encode(), name)
            self.assertEqual(data["source"]["format"], "tsv")
            self.assertEqual(data["smiles_col"], "isomeric SMILES")
            self.assertEqual(data["name_col"], "名称")
            self.assertEqual(data["rows"][0]["名称"], "试剂\tA")
            self.assertEqual(data["suggested_target"], "目标")
        data = parse(b'"a"";b",canonical_smiles,label\n"a\r\nb",O,0\n', "test.csv")
        self.assertEqual(data["rows"][0]['a";b'], "a\r\nb")

    def test_molecule_lists_keep_first_record_and_multitoken_names(self):
        data = parse(b"CCO Ethyl alcohol\n# another\nCC\n", "x.txt")
        self.assertEqual(data["rows"], [{"smiles": "CCO", "name": "Ethyl alcohol"},
                                       {"smiles": "CC", "name": "Mol_3"}])
        self.assertEqual(parse(b"smiles\nCO\n", "x.txt")["rows"], [{"smiles": "CO"}])
        for ext in ("smi", "txt"):
            content = b"CCO\tTest, compound\nCC\tEthane\n"
            data = parse(content, f"x.{ext}")
            self.assertEqual(data["rows"][0], {"smiles": "CCO", "name": "Test, compound"})
            self.assertEqual(data["row_count"], 2)

    def test_metadata_and_all_missing_columns_are_not_default_labels(self):
        data = parse(b"mol,Compound-ID,fold,smiles,batch,source,y,value\nC,x,1,C,A,s,,2", "m.csv")
        self.assertEqual((data["smiles_col"], data["name_col"], data["suggested_target"]),
                         ("smiles", "Compound-ID", "value"))
        self.assertFalse(parse(b"x,y\nC,2", "data.csv")["source"]["smiles_header"])

    def test_malformed_bytes_rows_and_empty_uploads_fail_before_import(self):
        for content in (b"", b"smiles,name\nC", b"smiles,name\nC,a,extra", b"s,s\n1,2",
                        b"smiles\n", b"smiles\nC\x00", b"smiles\nC\xff", b'"bad\nC'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse(content, "m.csv")
        with self.assertRaisesRegex(ValueError, "3"):
            parse(b"smiles,y\nC,2\nN", "m.csv")
        self.assertEqual(parse(b"smiles,y\nC,", "m.csv")["rows"][0]["y"], "")

    def test_expansion_limits_reject_instead_of_truncating(self):
        for limit in ("MAX_COLUMNS", "MAX_CELLS", "MAX_ROWS", "MAX_KEY_BYTES"):
            with self.subTest(limit=limit), patch.object(table_import, limit, 1), self.assertRaises(ValueError):
                parse(b"smiles,y\nC,1\nCC,2", "m.csv")

    @unittest.skipUnless(shutil.which("node"), "Node.js needed for client mapping tests")
    def test_mapping_retains_row_numbers_names_labels_and_reasons(self):
        script = """
        global.window = {};
        require('./app/static/table-import.js');
        const { train, columns } = window.ZaoTables;
        const data = {columns: ['id','smiles','y'], smiles_col:'smiles', rows:[
          {smiles:'O', id:'sample', y:'-1.5e-2'}, {smiles:'', y:'wrong'},
          {smiles:'N', y:'NA'}, {smiles:'CC', y:'0'}, {smiles:'C', y:'nonnumeric'},
          {smiles:'C\\nC', y:'1'}, {smiles:'O', y:'0x10'}]};
        console.log(JSON.stringify([columns(data), train(data,'smiles','y','regression','id'),
          train(data,'smiles','y','classification','id'),train(data,'smiles','smiles','regression','')]));
        """
        result = subprocess.run(["node", "-e", script], cwd=ROOT, text=True, capture_output=True, check=True)
        columns, reg, clf, invalid = json.loads(result.stdout)
        self.assertEqual(columns, {"smiles": "smiles", "target": "y", "name": "id"})
        self.assertEqual(reg["dataset"], {"smiles": ["O", "CC"], "names": ["sample", "Row_4"], "y": [-0.015, 0]})
        self.assertEqual([r["reason"] for r in reg["rejected"]],
                         ["missingStructure", "missingLabel", "notNumeric", "multiline", "notNumeric"])
        self.assertEqual(clf["dataset"]["y"], ["-1.5e-2", "0", "nonnumeric", "0x10"])
        self.assertEqual(invalid["dataset"]["smiles"], [])
        self.assertTrue(invalid["invalid"])
