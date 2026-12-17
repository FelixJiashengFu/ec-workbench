"""Small, explicit compound lookups through the pinned Science Skills clients.

Only the chosen database receives the typed name/ID. No shell, browser-supplied
URLs, arbitrary client subcommands, automatic package downloads or batch queries.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

_CLIENTS = Path(__file__).resolve().parents[1] / "integrations" / "science-skills"
_LOOKUP_TIMEOUT = 25.0
_MAX_RESPONSE_BYTES = 2_000_000
_LOADED_CLIENTS: dict[str, Any] = {}
_gate = threading.Lock()
_last_request = 0.0


class LookupError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _arguments(source: str, text: str) -> list[str]:
    if source not in {"pubchem", "chembl"} or not re.fullmatch(r"[\w(][\w (),.'+\-]{0,99}", text):
        raise LookupError(400, "Enter a short compound name, PubChem CID or ChEMBL ID.")
    if source == "pubchem":
        if re.fullmatch("[0-9]{1,10}", text):
            return ["query", "--path", f"pug/compound/cid/{text}/property/SMILES,InChIKey/JSON"]
        encoded_name = urllib.parse.quote(text, safe="")
        return ["query", "--path", f"pug/compound/name/{encoded_name}/property/CanonicalSMILES,IsomericSMILES,InChIKey/JSON"]
    if re.fullmatch(r"CHEMBL[0-9]{1,10}", text.upper()):
        return ["molecule", "--id", text.upper()]
    return ["molecule", "--search", text, "--limit", "6"]


def _load_client(source: str) -> Any:
    module = _LOADED_CLIENTS.get(source)
    if module is not None:
        return module
    client_path = _CLIENTS / f"{source}_api.py"
    spec = importlib.util.spec_from_file_location(f"_zao_catalog_{source}_api", client_path)
    if spec is None or spec.loader is None:
        raise LookupError(503, "Install polite-http==0.1.5 in the workbench environment.")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        raise LookupError(503, "Install polite-http==0.1.5 in the workbench environment.") from exc
    _LOADED_CLIENTS[source] = module
    return module


def _call_with_timeout(fn: Callable[[], Any], timeout: float = _LOOKUP_TIMEOUT) -> Any:
    done = threading.Event()
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def runner() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=runner, name="zao-catalog-lookup", daemon=True)
    thread.start()
    if not done.wait(timeout):
        raise LookupError(504, "Database timed out.")
    if error_box:
        raise error_box[0]
    return result_box[0]


def _check_response_size(data: Any) -> None:
    if isinstance(data, (bytes, bytearray)):
        size = len(data)
    elif isinstance(data, str):
        size = len(data.encode("utf-8"))
    else:
        try:
            size = len(json.dumps(data, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise LookupError(502, "Could not read database response.") from exc
    if size > _MAX_RESPONSE_BYTES:
        raise LookupError(413, "Try a more specific compound name or ID.")


def _validate_payload(source: str, data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or data.get("error") or data.get("status") == "error":
        raise LookupError(502, "Lookup failed. Check the identifier or connection.")
    if source == "pubchem" and isinstance(data.get("properties"), dict) and data["properties"].get("error"):
        raise LookupError(502, "PubChem could not retrieve structures for that name.")
    return data


def _invoke_in_process(source: str, args: list[str]) -> dict[str, Any]:
    client = _load_client(source)

    def call_client() -> Any:
        if source == "pubchem":
            if len(args) == 3 and args[0] == "query" and args[1] == "--path":
                return client.query(args[2])
            raise LookupError(400, "Enter a short compound name, PubChem CID or ChEMBL ID.")
        if len(args) == 3 and args[0] == "molecule" and args[1] == "--id":
            url = client._build_url("molecule", resource_id=args[2])
            return client._make_request(url)
        if len(args) == 5 and args[0] == "molecule" and args[1] == "--search" and args[3] == "--limit":
            url = client._build_url("molecule", search=args[2], limit=int(args[4]))
            return client._make_request(url)
        raise LookupError(400, "Enter a short compound name, PubChem CID or ChEMBL ID.")

    try:
        data = _call_with_timeout(call_client, timeout=_LOOKUP_TIMEOUT)
    except LookupError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise LookupError(502, "Could not read database response.") from exc
    except Exception as exc:
        raise LookupError(502, "Lookup failed. Check the identifier or connection.") from exc
    _check_response_size(data)
    return _validate_payload(source, data)


def _invoke_subprocess(source: str, args: list[str]) -> dict[str, Any]:
    client = _CLIENTS / f"{source}_api.py"
    uv = shutil.which("uv")
    if not uv:
        raise LookupError(503, "Install polite-http==0.1.5 in the workbench environment.")
    command = [uv, "run", "--offline", "--no-config", "--no-project", "--python", sys.executable,
               "--with", "polite-http==0.1.5", "python", "-I", str(client)]
    with tempfile.TemporaryDirectory(prefix="zao-lookup-") as tmp:
        output = Path(tmp) / "result.json"
        try:
            proc = subprocess.run([*command, *args, "--output", str(output)], cwd=tmp,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=_LOOKUP_TIMEOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode and not output.exists():
                raise LookupError(503, "Check the database connection and install polite-http==0.1.5.")
            if output.stat().st_size > _MAX_RESPONSE_BYTES:
                raise LookupError(413, "Try a more specific compound name or ID.")
            data = json.loads(output.read_text(encoding="utf-8"))
            return _validate_payload(source, data)
        except subprocess.TimeoutExpired as exc:
            raise LookupError(504, "Database timed out.") from exc
        except (OSError, ValueError) as exc:
            raise LookupError(502, "Could not read database response.") from exc


def _invoke(source: str, args: list[str]) -> dict[str, Any]:
    if importlib.util.find_spec("polite_http") is not None:
        return _invoke_in_process(source, args)
    return _invoke_subprocess(source, args)


def _rows(source: str, query: str, data: dict[str, Any]) -> list[dict[str, str]]:
    results = []
    if source == "pubchem":
        items = ((data.get("properties") or data).get("PropertyTable") or {}).get("Properties", [])
    else:
        items = data.get("molecules", [data])
    for item in items[:6]:
        if source == "pubchem":
            code = str(item.get("CID", ""))
            if not re.fullmatch("[0-9]+", code):
                continue
            name = f"CID {code}" if query.isdecimal() else query
            smiles = item.get("SMILES") or item.get("IsomericSMILES")
            key = item.get("InChIKey")
            url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{code}"
        else:
            code = str(item.get("molecule_chembl_id", ""))
            if not re.fullmatch("CHEMBL[0-9]+", code):
                continue
            name = item.get("pref_name") or code
            info = item.get("molecule_structures") or {}
            smiles = info.get("canonical_smiles")
            key = info.get("standard_inchi_key")
            url = f"https://www.ebi.ac.uk/chembl/explore/compound/{code}"
        if isinstance(smiles, str) and 0 < len(smiles) <= 2048 and smiles.isprintable() and " " not in smiles:
            results.append({"id": code, "name": " ".join(str(name).split())[:200], "smiles": smiles,
                            "inchikey": str(key or "")[:40], "url": url, "source": source})
    return results


def lookup(source: str, query: str) -> list[dict[str, str]]:
    global _last_request
    query = query.strip()
    args = _arguments(source, query)
    if not _gate.acquire(blocking=False):
        raise LookupError(429, "A lookup is already running.")
    try:
        if time.monotonic() - _last_request < 0.6:
            raise LookupError(429, "Wait one second before the next lookup.")
        _last_request = time.monotonic()
        data = _invoke(source, args)
        try:
            return _rows(source, query, data)
        except (TypeError, AttributeError, KeyError) as exc:
            raise LookupError(502, "Unexpected database response.") from exc
    finally:
        _gate.release()
