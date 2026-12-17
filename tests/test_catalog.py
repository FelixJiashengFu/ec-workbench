"""Test the fixed public compound lookup commands offline."""
import hashlib
import json
import subprocess
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from app import catalog


def _make_fake_polite_http(responses):
    """Build a minimal in-memory polite_http.http_client stub for offline tests."""
    requests = []
    clients = []

    class HttpError(Exception):
        def __init__(self, status_code, body=b""):
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code
            self.body = body

    class FakeResponse:
        def __init__(self, payload, content_type="application/json"):
            self._payload = payload
            self.headers = {"Content-Type": content_type}
            self.text = payload if isinstance(payload, str) else json.dumps(payload)
            self.data = self.text.encode("utf-8")

        def json(self):
            return self._payload

    class HttpClient:
        def __init__(self, base_url, qps=5):
            self.base_url = base_url
            self.qps = qps
            clients.append(self)

        def fetch(self, url, method="GET", data=None):
            requests.append((method, url, data))
            item = responses.pop(0)
            if callable(item):
                item = item(url, method, data)
            if isinstance(item, Exception):
                raise item
            return FakeResponse(item)

        def fetch_json(self, url):
            return self.fetch(url).json()

    pkg = types.ModuleType("polite_http")
    sub = types.ModuleType("polite_http.http_client")
    sub.HttpClient = HttpClient
    sub.HttpError = HttpError
    pkg.http_client = sub
    return pkg, sub, requests, clients


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self._saved_clients = dict(catalog._LOADED_CLIENTS)
        catalog._LOADED_CLIENTS.clear()

    def tearDown(self):
        catalog._LOADED_CLIENTS.clear()
        catalog._LOADED_CLIENTS.update(self._saved_clients)

    def test_pinned_clients(self):
        for name, digest in [
            ("pubchem", "d351bb4187663de81cf30af1b51ed0d83cc7caeaffd81cfcfb57f57f88f0b085"),
            ("chembl", "b4b07a1e51e278b616a154e4bf74074fdca6dd48b6a874c7cf61337fc3342096"),
        ]:
            self.assertEqual(hashlib.sha256((catalog._CLIENTS / f"{name}_api.py").read_bytes()).hexdigest(), digest)

    def test_only_known_sources_compound_names_and_ids(self):
        for name in ("", "--help", "../secret", "A\nB", "https://x", "a?x=3", "a" * 101):
            with self.subTest(name=name), self.assertRaises(catalog.LookupError) as err:
                catalog._arguments("pubchem", name)
            self.assertEqual(err.exception.status, 400)
        with self.assertRaises(catalog.LookupError) as err:
            catalog._arguments("custom", "aspirin")
        self.assertEqual(err.exception.status, 400)
        self.assertEqual(
            catalog._arguments("pubchem", "aspirin"),
            ["query", "--path", "pug/compound/name/aspirin/property/CanonicalSMILES,IsomericSMILES,InChIKey/JSON"],
        )
        self.assertNotEqual(catalog._arguments("pubchem", "aspirin")[0], "resolve")
        self.assertEqual(
            catalog._arguments("pubchem", "(S)-ibuprofen, +1's"),
            [
                "query",
                "--path",
                "pug/compound/name/%28S%29-ibuprofen%2C%20%2B1%27s/property/CanonicalSMILES,IsomericSMILES,InChIKey/JSON",
            ],
        )
        self.assertIn("/cid/2244/", catalog._arguments("pubchem", "2244")[-1])
        self.assertEqual(catalog._arguments("chembl", "chembl25"), ["molecule", "--id", "CHEMBL25"])
        self.assertEqual(catalog._arguments("chembl", "aspirin"), ["molecule", "--search", "aspirin", "--limit", "6"])

    def test_extraction_and_empty_results(self):
        raw = {"PropertyTable": {"Properties": [{"CID": 2244, "SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
                                                 "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"},
                                                {"CID": "oops/id", "SMILES": "C"}]}}
        direct_rows = catalog._rows("pubchem", "aspirin", raw)
        legacy_rows = catalog._rows(
            "pubchem",
            "aspirin",
            {"identifiers": {"IdentifierList": {"CID": [2244]}}, "properties": raw},
        )
        self.assertEqual(direct_rows, legacy_rows)
        row, = direct_rows
        self.assertEqual(row["url"], "https://pubchem.ncbi.nlm.nih.gov/compound/2244")
        self.assertEqual(row["smiles"], "CC(=O)OC1=CC=CC=C1C(=O)O")
        self.assertEqual(row["inchikey"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N")
        entry = {"molecule_chembl_id": "CHEMBL25", "molecule_structures": {"canonical_smiles": "CCO"}}
        for payload in (entry, {"molecules": [{}, entry, {**entry, "molecule_structures": None}]}):
            row, = catalog._rows("chembl", "example", payload)
            self.assertEqual(row["id"], "CHEMBL25")
            self.assertEqual(row["smiles"], "CCO")
        self.assertEqual(catalog._rows("chembl", "example", {}), [])

    def test_private_temporary_output_is_deleted_and_timeout_is_bounded(self):
        paths = []
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            self.assertFalse(kwargs.get("shell"))
            self.assertLessEqual(kwargs["timeout"], 30)
            self.assertIn("--offline", command)
            self.assertIn("--no-config", command)
            self.assertIn("--no-project", command)
            output = Path(command[-1])
            self.assertEqual(output.parent, Path(kwargs["cwd"]))
            paths.append(output)
            output.write_text(json.dumps({"molecules": []}))
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(catalog.importlib.util, "find_spec", return_value=None), \
             mock.patch.object(catalog.shutil, "which", return_value="/usr/bin/uv"), \
             mock.patch.object(catalog.subprocess, "run", side_effect=run), \
             mock.patch.object(catalog, "_last_request", -1):
            self.assertEqual(catalog.lookup("chembl", "example"), [])
            self.assertFalse(paths[0].exists())
            with self.assertRaises(catalog.LookupError) as error:
                catalog.lookup("chembl", "example")
            self.assertEqual(error.exception.status, 429)

    def test_in_process_pubchem_uses_single_request_and_caches_client(self):
        aspirin_payload = {
            "PropertyTable": {
                "Properties": [{
                    "CID": 2244,
                    "IsomericSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
                    "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                }]
            }
        }
        cid_payload = {
            "PropertyTable": {
                "Properties": [{
                    "CID": 2244,
                    "SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
                    "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                }]
            }
        }
        pkg, sub, requests, clients = _make_fake_polite_http([aspirin_payload, cid_payload])
        with mock.patch.dict(sys.modules, {"polite_http": pkg, "polite_http.http_client": sub}), \
             mock.patch.object(catalog.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(catalog.subprocess, "run", side_effect=AssertionError("subprocess should not run")), \
             mock.patch.object(catalog.tempfile, "TemporaryDirectory", side_effect=AssertionError("tempdir should not run")), \
             mock.patch.object(catalog, "_last_request", -1):
            rows = catalog.lookup("pubchem", "aspirin")
            first_module = catalog._LOADED_CLIENTS["pubchem"]
            catalog._last_request = -1
            cid_rows = catalog.lookup("pubchem", "2244")
            second_module = catalog._LOADED_CLIENTS["pubchem"]

        self.assertIs(first_module, second_module)
        self.assertEqual(len(clients), 1)
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            requests[0],
            (
                "GET",
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/aspirin/property/CanonicalSMILES,IsomericSMILES,InChIKey/JSON",
                None,
            ),
        )
        self.assertNotIn("/cids/JSON", requests[0][1])
        self.assertEqual(
            requests[1],
            (
                "GET",
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/2244/property/SMILES,InChIKey/JSON",
                None,
            ),
        )
        self.assertEqual(rows[0]["id"], "2244")
        self.assertEqual(rows[0]["name"], "aspirin")
        self.assertEqual(rows[0]["smiles"], "CC(=O)OC1=CC=CC=C1C(=O)O")
        self.assertEqual(cid_rows[0]["name"], "CID 2244")

    def test_in_process_chembl_uses_cached_client_without_subprocess(self):
        id_payload = {
            "molecule_chembl_id": "CHEMBL25",
            "pref_name": "ASPIRIN",
            "molecule_structures": {
                "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "standard_inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            },
        }
        search_payload = {"molecules": [id_payload]}
        pkg, sub, requests, clients = _make_fake_polite_http([id_payload, search_payload])
        with mock.patch.dict(sys.modules, {"polite_http": pkg, "polite_http.http_client": sub}), \
             mock.patch.object(catalog.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(catalog.subprocess, "run", side_effect=AssertionError("subprocess should not run")), \
             mock.patch.object(catalog.tempfile, "TemporaryDirectory", side_effect=AssertionError("tempdir should not run")), \
             mock.patch.object(catalog, "_last_request", -1):
            id_rows = catalog.lookup("chembl", "chembl25")
            first_module = catalog._LOADED_CLIENTS["chembl"]
            catalog._last_request = -1
            search_rows = catalog.lookup("chembl", "aspirin")
            second_module = catalog._LOADED_CLIENTS["chembl"]

        self.assertIs(first_module, second_module)
        self.assertEqual(len(clients), 1)
        self.assertEqual(
            [url for _, url, _ in requests],
            [
                "https://www.ebi.ac.uk/chembl/api/data/molecule/CHEMBL25.json",
                "https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?q=aspirin&limit=6",
            ],
        )
        self.assertEqual(id_rows, search_rows)
        self.assertEqual(id_rows[0]["id"], "CHEMBL25")
        self.assertEqual(id_rows[0]["name"], "ASPIRIN")

    def test_in_process_timeout_raises_504(self):
        release = threading.Event()

        def slow_fetch(url, method, data):
            release.wait(1.0)
            return {"PropertyTable": {"Properties": []}}

        pkg, sub, _, _ = _make_fake_polite_http([slow_fetch])
        try:
            with mock.patch.dict(sys.modules, {"polite_http": pkg, "polite_http.http_client": sub}), \
                 mock.patch.object(catalog.importlib.util, "find_spec", return_value=object()), \
                 mock.patch.object(catalog, "_LOOKUP_TIMEOUT", 0.05), \
                 mock.patch.object(catalog, "_last_request", -1):
                with self.assertRaises(catalog.LookupError) as err:
                    catalog.lookup("pubchem", "aspirin")
                self.assertEqual(err.exception.status, 504)
                self.assertEqual(str(err.exception), "Database timed out.")
        finally:
            release.set()

    def test_in_process_oversized_response_raises_413(self):
        huge_payload = {"molecules": [{"molecule_chembl_id": "CHEMBL25", "blob": "x" * 2_000_100}]}
        pkg, sub, _, _ = _make_fake_polite_http([huge_payload])
        with mock.patch.dict(sys.modules, {"polite_http": pkg, "polite_http.http_client": sub}), \
             mock.patch.object(catalog.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(catalog, "_last_request", -1):
            with self.assertRaises(catalog.LookupError) as err:
                catalog.lookup("chembl", "CHEMBL25")
            self.assertEqual(err.exception.status, 413)
            self.assertEqual(str(err.exception), "Try a more specific compound name or ID.")

    def test_error_status_codes_are_preserved(self):
        pkg, sub, _, _ = _make_fake_polite_http([
            {"error": "Record not found (HTTP 404)."},
            {"status": "error", "message": "Network error"},
        ])
        with mock.patch.dict(sys.modules, {"polite_http": pkg, "polite_http.http_client": sub}), \
             mock.patch.object(catalog.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(catalog, "_last_request", -1):
            with self.assertRaises(catalog.LookupError) as err:
                catalog.lookup("pubchem", "aspirin")
            self.assertEqual(err.exception.status, 502)
            catalog._last_request = -1
            with self.assertRaises(catalog.LookupError) as err:
                catalog.lookup("chembl", "CHEMBL25")
            self.assertEqual(err.exception.status, 502)

        with mock.patch.object(catalog.importlib.util, "find_spec", return_value=None), \
             mock.patch.object(catalog.shutil, "which", return_value=None), \
             mock.patch.object(catalog, "_last_request", -1):
            with self.assertRaises(catalog.LookupError) as err:
                catalog.lookup("pubchem", "aspirin")
            self.assertEqual(err.exception.status, 503)

        with catalog._gate:
            with self.assertRaises(catalog.LookupError) as err:
                catalog.lookup("pubchem", "aspirin")
            self.assertEqual(err.exception.status, 429)

