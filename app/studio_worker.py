"""Standalone chemistry worker for Molecular Studio.

Runs in an isolated subprocess with only Python stdlib and lazy chemistry imports
(no FastAPI or Pydantic) so warm worker processes start quickly and retain the
compiled PAINS FilterCatalog across requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import io
import json
import math
import re
import struct
import sys
from typing import Any

MAX_ROWS = 200
MAX_ATOMS = 128
MAX_SMILES = 2048
MAX_UPLOAD = 5 * 1024 * 1024
FORMATS = {".mol", ".sd", ".sdf", ".inchi", ".selfies"}
SEED = 0x5A0

_REQ_HEADER = struct.Struct(">HI")
_RESP_HEADER = struct.Struct(">BI")
_STATUS_OK = 0
_STATUS_INPUT_ERROR = 2
_MAX_FRAME_PAYLOAD = max(MAX_UPLOAD, 8 * 1024 * 1024)


class InputError(ValueError):
    """Safe validation messages that may be returned to the client."""


@dataclass(frozen=True)
class _MoleculeData:
    name: str = ""
    smiles: str = ""


@dataclass(frozen=True)
class _BatchData:
    molecules: list[_MoleculeData]


@dataclass(frozen=True)
class _AnalysisData(_BatchData):
    query: str | None = None
    smarts: str | None = None
    draw: bool = True
    fingerprints: bool = False


@dataclass(frozen=True)
class _DrawData:
    smiles: str
    smarts: str | None


@dataclass
class _ConformerData:
    smiles: str
    count: int = 4


@dataclass(frozen=True)
class _PreflightData(_BatchData):
    basis: str = "6-31g*"


@dataclass(frozen=True)
class _StandardizeData(_BatchData):
    strip_salts: bool = True
    neutralize: bool = True


def _read_exact(stream: Any, size: int) -> bytes | None:
    if size == 0:
        return b""
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            if not buf:
                return None
            raise EOFError("Unexpected EOF while reading frame.")
        buf.extend(chunk)
    return bytes(buf)


def write_request(stream: Any, operation: str, payload: bytes) -> None:
    op_bytes = operation.encode("utf-8")
    if len(op_bytes) > 0xFFFF:
        raise ValueError("Operation name too long.")
    if len(payload) > _MAX_FRAME_PAYLOAD:
        raise ValueError("Request payload exceeds frame limit.")
    stream.write(_REQ_HEADER.pack(len(op_bytes), len(payload)))
    stream.write(op_bytes)
    if payload:
        stream.write(payload)
    stream.flush()


def read_request(stream: Any) -> tuple[str, bytes] | None:
    header = _read_exact(stream, _REQ_HEADER.size)
    if header is None:
        return None
    op_len, payload_len = _REQ_HEADER.unpack(header)
    if payload_len > _MAX_FRAME_PAYLOAD:
        raise ValueError("Request payload exceeds frame limit.")
    op_bytes = _read_exact(stream, op_len)
    if op_bytes is None:
        raise EOFError("Unexpected EOF while reading operation name.")
    payload = _read_exact(stream, payload_len)
    if payload is None:
        raise EOFError("Unexpected EOF while reading request payload.")
    return op_bytes.decode("utf-8"), payload


def write_response(stream: Any, status: int, payload: bytes) -> None:
    stream.write(_RESP_HEADER.pack(status, len(payload)))
    if payload:
        stream.write(payload)
    stream.flush()


def read_response(stream: Any) -> tuple[int, bytes] | None:
    header = _read_exact(stream, _RESP_HEADER.size)
    if header is None:
        return None
    status, payload_len = _RESP_HEADER.unpack(header)
    payload = _read_exact(stream, payload_len)
    if payload is None:
        raise EOFError("Unexpected EOF while reading response payload.")
    return status, payload


def _load_json_object(data: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError("Invalid JSON request.") from exc
    if not isinstance(parsed, dict):
        raise InputError("Expected a JSON object.")
    return parsed


def _parse_molecules(raw: Any) -> list[_MoleculeData]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_ROWS:
        raise InputError(f"Expected between 1 and {MAX_ROWS} molecules.")
    molecules: list[_MoleculeData] = []
    for item in raw:
        if not isinstance(item, dict):
            raise InputError("Each molecule must be an object.")
        name = item.get("name", "")
        smiles = item.get("smiles")
        if not isinstance(name, str) or len(name) > 256:
            raise InputError("Invalid molecule name.")
        if not isinstance(smiles, str) or len(smiles) > MAX_SMILES:
            raise InputError("Invalid molecule SMILES.")
        molecules.append(_MoleculeData(name=name, smiles=smiles))
    return molecules


def _parse_batch(data: bytes) -> _BatchData:
    obj = _load_json_object(data)
    return _BatchData(molecules=_parse_molecules(obj.get("molecules")))


def _parse_analysis(data: bytes) -> _AnalysisData:
    obj = _load_json_object(data)
    molecules = _parse_molecules(obj.get("molecules"))
    query = obj.get("query")
    if query is not None and (not isinstance(query, str) or len(query) > MAX_SMILES):
        raise InputError("Invalid similarity reference SMILES.")
    smarts = obj.get("smarts")
    if smarts is not None and (not isinstance(smarts, str) or len(smarts) > 256):
        raise InputError("Invalid SMARTS query.")
    draw = obj.get("draw", True)
    fingerprints = obj.get("fingerprints", False)
    if not isinstance(draw, bool) or not isinstance(fingerprints, bool):
        raise InputError("Invalid analysis flags.")
    return _AnalysisData(
        molecules=molecules,
        query=query,
        smarts=smarts,
        draw=draw,
        fingerprints=fingerprints,
    )


def _parse_conformers(data: bytes) -> _ConformerData:
    obj = _load_json_object(data)
    smiles = obj.get("smiles")
    if not isinstance(smiles, str) or not 1 <= len(smiles) <= MAX_SMILES:
        raise InputError("Invalid SMILES for conformer generation.")
    count = obj.get("count", 4)
    if type(count) is not int or not 1 <= count <= 8:
        raise InputError("Conformer count must be an integer between 1 and 8.")
    return _ConformerData(smiles=smiles, count=count)


def _parse_preflight(data: bytes) -> _PreflightData:
    from app import quantum

    obj = _load_json_object(data)
    molecules = _parse_molecules(obj.get("molecules"))
    basis = obj.get("basis", "6-31g*")
    if not isinstance(basis, str) or basis not in quantum.BASES:
        raise InputError("Unsupported basis for preflight.")
    return _PreflightData(molecules=molecules, basis=basis)


def _parse_standardize(data: bytes) -> _StandardizeData:
    obj = _load_json_object(data)
    molecules = _parse_molecules(obj.get("molecules"))
    strip_salts = obj.get("strip_salts", True)
    neutralize = obj.get("neutralize", True)
    if not isinstance(strip_salts, bool) or not isinstance(neutralize, bool):
        raise InputError("Invalid standardization flags.")
    return _StandardizeData(
        molecules=molecules,
        strip_salts=strip_salts,
        neutralize=neutralize,
    )


def _check_mol(mol: Any) -> Any:
    if mol is None or not mol.GetNumAtoms():
        raise InputError("Could not parse the structure.")
    if mol.GetNumAtoms() > MAX_ATOMS:
        raise InputError(f"Structure exceeds {MAX_ATOMS} atoms.")
    if any(atom.GetAtomicNum() == 0 or atom.HasQuery() for atom in mol.GetAtoms()) or any(
        bond.HasQuery() for bond in mol.GetBonds()
    ):
        raise InputError("Use a concrete molecule without dummy atoms or queries.")
    return mol


def _parse(smiles: str) -> Any:
    from rdkit import Chem

    if not smiles or not smiles.isascii() or not smiles.isprintable() or " " in smiles:
        raise InputError("Expected one SMILES without a name or whitespace.")
    params = Chem.SmilesParserParams()
    params.parseName = params.allowCXSMILES = False
    return _check_mol(Chem.MolFromSmiles(smiles, params))


def _unspecified(mol: Any) -> int:
    from rdkit import Chem

    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, includeCIP=False, useLegacyImplementation=False)
    return sum(label == "?" for _, label in centers)


@lru_cache(maxsize=1)
def _pains():
    from rdkit.Chem.rdfiltercatalog import FilterCatalog, FilterCatalogParams

    return FilterCatalog(FilterCatalogParams.FilterCatalogs.PAINS)


def _properties(mol: Any) -> dict:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, QED, inchi, rdMolDescriptors as rdmd
    from rdkit.Chem.Scaffolds import MurckoScaffold

    # Do not strip salts or standardize tautomers. All descriptors refer to
    # exactly the submitted molecule, including any counterions and isotopes.
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hba, hbd = rdmd.CalcNumHBA(mol), rdmd.CalcNumHBD(mol)
    try:
        identifier = inchi.MolToInchi(mol) if inchi.INCHI_AVAILABLE else ""
        key = inchi.InchiToInchiKey(identifier) if identifier else ""
    except inchi.InchiReadWriteError:
        identifier = key = ""
    return {
        "canonical": Chem.MolToSmiles(mol, isomericSmiles=True),
        "formula": rdmd.CalcMolFormula(mol),
        "inchi": identifier,
        "inchikey": key or "",
        "mw": mw, "exact_mass": rdmd.CalcExactMolWt(mol), "logp": logp, "tpsa": rdmd.CalcTPSA(mol),
        "hbd": hbd, "hba": hba, "rotors": rdmd.CalcNumRotatableBonds(mol, rdmd.NumRotatableBondsOptions.Strict),
        "qed": QED.qed(mol), "fsp3": rdmd.CalcFractionCSP3(mol), "charge": Chem.GetFormalCharge(mol),
        "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True),
        "heavy_atoms": mol.GetNumHeavyAtoms(), "unspecified_stereo": _unspecified(mol),
        "alerts": [entry.GetDescription() for entry in _pains().GetMatches(mol)],
        "lipinski_violations": sum((mw > 500, logp > 5, hbd > 5, hba > 10)),
    }


def _drawing(mol: Any, pattern: Any, atoms: tuple) -> str:
    from rdkit.Chem.Draw import rdMolDraw2D

    bonds = []
    if atoms:
        for bond in pattern.GetBonds():
            start = atoms[bond.GetBeginAtomIdx()]
            end = atoms[bond.GetEndAtomIdx()]
            bonds.append(mol.GetBondBetweenAtoms(start, end).GetIdx())
    drawer = rdMolDraw2D.MolDraw2DSVG(320, 190)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=list(atoms), highlightBonds=bonds)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _parse_smarts(smarts: str | None) -> Any:
    from rdkit import Chem

    if not smarts:
        return None
    if not smarts.isascii() or not smarts.isprintable() or " " in smarts:
        raise InputError("Expected a single SMARTS query.")
    params = Chem.SmartsParserParams()
    params.parseName = params.allowCXSMILES = False
    pattern = Chem.MolFromSmarts(smarts, params)
    if pattern is None or not 1 <= pattern.GetNumAtoms() <= 64:
        raise InputError("Invalid SMARTS or more than 64 query atoms.")
    return pattern


def _draw(request: Any) -> dict:
    mol = _parse(request.smiles)
    pattern = _parse_smarts(request.smarts)
    atoms = mol.GetSubstructMatch(pattern, useChirality=True) if pattern is not None else ()
    return {
        "svg": _drawing(mol, pattern, atoms),
        "match": bool(atoms) if pattern is not None else None,
        "matched_atoms": list(atoms),
    }


def _match(request: Any) -> dict:
    pattern = _parse_smarts(request.smarts)
    if pattern is None:
        raise InputError("Expected a SMARTS query.")
    rows = []
    for index, item in enumerate(request.molecules):
        match_value = None
        matched_atoms: list[int] = []
        try:
            mol = _parse(item.smiles)
            atoms = mol.GetSubstructMatch(pattern, useChirality=True)
            match_value = bool(atoms)
            matched_atoms = list(atoms)
        except (InputError, ValueError, RuntimeError, OverflowError):
            pass
        rows.append({"index": index, "match": match_value, "matched_atoms": matched_atoms})
    return {"rows": rows}


def _analyze(request: Any) -> dict:
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    reference = None
    if request.query:
        try:
            reference = generator.GetFingerprint(_parse(request.query))
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise InputError("Invalid similarity reference SMILES.") from exc
    pattern = _parse_smarts(request.smarts)

    rows = []
    first: dict[str, int] = {}
    for index, item in enumerate(request.molecules):
        row = dict(index=index, name=item.name, smiles=item.smiles, valid=False)
        try:
            mol = _parse(item.smiles)
            props = _properties(mol)
            atoms = mol.GetSubstructMatch(pattern, useChirality=True) if pattern is not None else ()
            similarity = None
            if reference is not None or request.fingerprints:
                fp = generator.GetFingerprint(mol)
                if request.fingerprints:
                    props["bits"] = list(fp.GetOnBits())
                if reference is not None:
                    similarity = DataStructs.TanimotoSimilarity(reference, fp)
            canonical = props["canonical"]
            row.update(
                props, valid=True, similarity=similarity,
                match=bool(atoms) if pattern is not None else None, matched_atoms=list(atoms),
                svg=_drawing(mol, pattern, atoms) if request.draw else "",
                duplicate_of=first.get(canonical),
            )
            first.setdefault(canonical, index)
        except InputError as exc:
            row["error"] = str(exc)
        except (ValueError, RuntimeError, OverflowError):
            row["error"] = "RDKit could not process this molecule."
        rows.append(row)
    return {"rows": rows}


def _conformers(request: Any) -> dict:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    source = _parse(request.smiles)
    if len(Chem.GetMolFrags(source)) != 1:
        raise InputError("Choose one connected component for 3D generation.")
    mol = Chem.AddHs(source)
    if mol.GetNumAtoms() > 120:
        raise InputError("3D generation supports up to 120 atoms including hydrogen.")
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    params.numThreads = 1
    params.maxIterations = 100
    params.pruneRmsThresh = 0.25
    params.onlyHeavyAtomsForRMS = True
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=request.count, params=params)
    if not ids:
        raise InputError("ETKDGv3 could not embed this structure.")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        method = "MMFF94s"
        fitted = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500, mmffVariant=method)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        method = "UFF"
        fitted = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
    else:
        raise InputError("Neither MMFF94s nor UFF covers all atoms in this structure.")
    results = [
        {"molblock": Chem.MolToMolBlock(mol, confId=cid), "energy": energy, "converged": flag == 0}
        for cid, (flag, energy) in zip(ids, fitted, strict=True) if flag >= 0 and math.isfinite(energy)
    ]
    if not results:
        raise InputError("No finite conformer energies were obtained.")
    results.sort(key=lambda row: row["energy"])
    for result in results:
        result["relative_energy"] = result["energy"] - results[0]["energy"]
    return {
        "method": method, "energy_unit": "kcal/mol", "seed": SEED, "canonical": Chem.MolToSmiles(source),
        "charge": Chem.GetFormalCharge(mol),
        "radical_electrons": sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),
        "unspecified_stereo": _unspecified(source), "conformers": results,
    }


def _preflight(request: Any) -> dict:
    from rdkit import Chem
    from app import quantum

    basis = getattr(request, "basis", "6-31g*")
    if basis not in quantum.BASES:
        raise InputError("Unsupported basis for preflight.")
    rows = []
    for index, item in enumerate(request.molecules):
        row: dict[str, Any] = {
            "index": index,
            "name": item.name.strip() or f"Mol_{index + 1}",
            "smiles": item.smiles,
            "canonical": "",
            "eligible": False,
            "atoms": 0,
            "electrons": 0,
            "charge": 0,
            "radical_electrons": 0,
            "unspecified_stereo": 0,
            "unsupported_elements": [],
            "ao_count": None,
            "ao_by_basis": {},
            "reasons": [],
            "error": None,
        }
        try:
            source = _parse(item.smiles)
            row["canonical"] = Chem.MolToSmiles(source, isomericSmiles=True)
            reasons: list[str] = []
            if len(Chem.GetMolFrags(source)) != 1:
                reasons.append("disconnected")
            mol = Chem.AddHs(source)
            atoms = mol.GetNumAtoms()
            charge = int(Chem.GetFormalCharge(mol))
            radicals = int(sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()))
            stereo = int(_unspecified(source))
            atomic_nums = [int(a.GetAtomicNum()) for a in mol.GetAtoms()]
            electrons = sum(atomic_nums) - charge
            unsupported = sorted({a.GetSymbol() for a in mol.GetAtoms() if not 1 <= a.GetAtomicNum() <= len(quantum.ELEMENTS)})
            ao_by_basis = {b: quantum.estimate_ao_count(atomic_nums, b) for b in quantum.BASES}
            ao_count = ao_by_basis.get(basis)

            if stereo > 0:
                reasons.append("unspecified_stereo")
            if charge != 0:
                reasons.append("non_neutral")
            if radicals > 0:
                reasons.append("radical")
            if unsupported:
                reasons.append("unsupported_element")
            if atoms > quantum.MAX_ATOMS:
                reasons.append("atom_limit")
            if electrons < 1 or electrons > quantum.MAX_ELECTRONS:
                reasons.append("electron_limit")
            elif electrons % 2 != 0:
                reasons.append("odd_electrons")
            if ao_count is not None:
                if ao_count > quantum.MAX_AO:
                    reasons.append("ao_limit")
                elif electrons > 0 and electrons % 2 == 0 and electrons // 2 >= ao_count:
                    reasons.append("no_virtual_orbitals")

            row.update(
                eligible=not reasons,
                atoms=atoms,
                electrons=electrons,
                charge=charge,
                radical_electrons=radicals,
                unspecified_stereo=stereo,
                unsupported_elements=unsupported,
                ao_count=ao_count,
                ao_by_basis=ao_by_basis,
                reasons=reasons,
            )
        except InputError as exc:
            row["reasons"] = ["invalid_smiles"]
            row["error"] = str(exc)
        except (ValueError, RuntimeError, OverflowError):
            row["reasons"] = ["invalid_smiles"]
            row["error"] = "RDKit could not process this molecule."
        rows.append(row)
    return {"basis": basis, "rows": rows}


def _largest_fragment(request: Any) -> dict:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    rows = []
    for index, item in enumerate(request.molecules):
        row: dict[str, Any] = {
            "index": index,
            "name": item.name,
            "smiles": item.smiles,
            "valid": False,
            "changed": False,
        }
        try:
            source = _parse(item.smiles)
            original = Chem.MolToSmiles(source, isomericSmiles=True)
            if len(Chem.GetMolFrags(source)) > 1:
                largest = _check_mol(chooser.choose(source))
                stripped = Chem.MolToSmiles(largest, isomericSmiles=True)
            else:
                stripped = original
            if len(stripped) > MAX_SMILES:
                raise InputError("SMILES too long.")
            row.update(
                valid=True,
                smiles=stripped,
                canonical=stripped,
                changed=stripped != original,
            )
        except InputError as exc:
            row["error"] = str(exc)
        except (ValueError, RuntimeError, OverflowError):
            row["error"] = "RDKit could not process this molecule."
        rows.append(row)
    return {"rows": rows}


def _standardize(request: Any) -> dict:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    strip_salts = bool(getattr(request, "strip_salts", True))
    neutralize = bool(getattr(request, "neutralize", True))
    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True) if strip_salts else None
    uncharger = rdMolStandardize.Uncharger() if neutralize else None
    rows = []
    for index, item in enumerate(request.molecules):
        row: dict[str, Any] = {
            "index": index,
            "name": item.name,
            "smiles": item.smiles,
            "valid": False,
            "changed": False,
            "charge_before": None,
            "charge_after": None,
            "neutralized": False,
            "permanently_charged": False,
        }
        try:
            source = _parse(item.smiles)
            original = Chem.MolToSmiles(source, isomericSmiles=True)
            charge_before = int(Chem.GetFormalCharge(source))
            mol = source
            if chooser is not None and len(Chem.GetMolFrags(mol)) > 1:
                mol = _check_mol(chooser.choose(mol))
            fragment_charge = int(Chem.GetFormalCharge(mol))
            if uncharger is not None:
                mol = _check_mol(uncharger.uncharge(mol))
            canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
            if len(canonical) > MAX_SMILES:
                raise InputError("SMILES too long.")
            charge_after = int(Chem.GetFormalCharge(mol))
            changed = canonical != original
            neutralized = bool(neutralize and fragment_charge != 0 and charge_after == 0)
            permanently_charged = bool(neutralize and charge_after != 0)
            row.update(
                valid=True,
                smiles=canonical,
                canonical=canonical,
                changed=changed,
                charge_before=charge_before,
                charge_after=charge_after,
                neutralized=neutralized,
                permanently_charged=permanently_charged,
            )
        except InputError as exc:
            row["error"] = str(exc)
        except (ValueError, RuntimeError, OverflowError):
            row["error"] = "RDKit could not process this molecule."
        rows.append(row)
    return {"rows": rows}


def _export(request: Any) -> str:
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    records = []
    for n, item in enumerate(request.molecules, 1):
        title = item.name.strip() or f"Mol_{n}"
        if not title.isprintable() or "$$$$" in title:
            raise InputError(f"Record {n} has an invalid SDF title.")
        try:
            mol = _parse(item.smiles)
            rdDepictor.Compute2DCoords(mol)
            mol.SetProp("_Name", title)
            props = _properties(mol)
            for key, value in props.items():
                tag = "SMILES" if key == "canonical" else key.upper()
                if key == "alerts":
                    value = "; ".join(value)
                if value != "":
                    mol.SetProp(tag, str(value))
            records.append(Chem.SDWriter.GetText(mol))
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise InputError(f"Cannot export record {n}. Check its SMILES.") from exc
    return "".join(records)


def _import(data: bytes, suffix: str, *, truncate: bool = False) -> dict:
    from rdkit import Chem
    from rdkit.Chem import inchi

    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise InputError("Use a UTF-8 structure file.") from exc
    if "\0" in text:
        raise InputError("The structure file contains binary data.")
    lines = suffix in {".selfies", ".inchi"}
    if lines:
        records = []
        total_records = 0
        for line in io.StringIO(text):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                total_records += 1
                if len(records) < MAX_ROWS:
                    records.append(stripped)
                elif not truncate:
                    break
    else:
        # Keep the title line even when empty. Splitting records before RDKit
        # parsing lets the next valid record survive a malformed mol block.
        if suffix == ".mol":
            records = re.split(r"(?m)^\$\$\$\$[ \t]*(?:\n|$)", text, maxsplit=2)
            if records and not records[-1].strip():
                records.pop()
            if len(records) > 1:
                raise InputError("A MOL file must contain only one record. Use SDF for multiple records.")
            total_records = len(records)
        else:
            all_records = (
                re.split(r"(?m)^\$\$\$\$[ \t]*(?:\n|$)", text)
                if truncate
                else re.split(r"(?m)^\$\$\$\$[ \t]*(?:\n|$)", text, maxsplit=MAX_ROWS + 1)
            )
            if all_records and not all_records[-1].strip():
                all_records.pop()
            total_records = len(all_records)
            records = all_records[:MAX_ROWS] if truncate else all_records
    truncated = total_records > MAX_ROWS
    if truncated and not truncate:
        raise InputError(f"Import up to {MAX_ROWS} records at a time.")
    if suffix == ".inchi" and not inchi.INCHI_AVAILABLE:
        raise InputError("This RDKit build lacks InChI support.")
    if suffix == ".selfies":
        try:
            import selfies
        except ImportError as exc:
            raise InputError("Install the selfies package to read this file.") from exc

    molecules, warnings = [], []
    for n, record in enumerate(records, 1):
        try:
            if lines:
                code, *rest = record.split(maxsplit=1)
                title = rest[0] if rest else ""
                if len(code) > 8192:
                    raise InputError("Structure too long.")
                if suffix == ".inchi":
                    mol = inchi.MolFromInchi(code) if code.startswith("InChI=") else None
                else:
                    if "".join(selfies.split_selfies(code)) != code:
                        raise InputError("Invalid SELFIES.")
                    try:
                        mol = _parse(selfies.decoder(code))
                    except selfies.DecoderError as exc:
                        raise InputError("Invalid SELFIES.") from exc
            else:
                mol = Chem.MolFromMolBlock(record, strictParsing=True)
                title = record.partition("\n")[0].strip()
            canonical = Chem.MolToSmiles(_check_mol(mol), isomericSmiles=True)
            if len(canonical) > MAX_SMILES:
                raise InputError("SMILES too long.")
            if not title.isprintable() or len(title) > 256 or "$$$$" in title:
                warnings.append(f"Record {n} has an invalid name. A default name was used.")
                title = ""
            molecules.append({"name": title or f"Mol_{n}", "smiles": canonical})
        except (ValueError, RuntimeError, OverflowError, IndexError, KeyError, inchi.InchiReadWriteError):
            warnings.append(f"Record {n} could not be read as a small molecule.")
    if not molecules:
        raise InputError("No valid molecules were found in the file.")
    result: dict[str, Any] = {"molecules": molecules, "warnings": warnings}
    if truncate:
        result["total_records"] = total_records
        result["truncated"] = truncated
    return result


def _inspect_chemistry(obj: dict[str, Any]) -> dict:
    smiles = obj.get("smiles")
    if not isinstance(smiles, str) or not 1 <= len(smiles) <= MAX_SMILES:
        raise InputError("Invalid molecule SMILES.")
    low, high = obj.get("ph_min", 6.4), obj.get("ph_max", 8.4)
    if any(type(v) not in (int, float) for v in (low, high)) or not 0 <= low <= high <= 14:
        raise InputError("Expected 0 ≤ minimum pH ≤ maximum pH ≤ 14.")

    try:
        from dimorphite_dl import protonate_smiles
        from molmass import Formula
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError as exc:
        raise InputError("Install the updated requirements.txt and restart the workbench.") from exc

    mol = _parse(smiles)
    if len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
        raise InputError("Choose one neutral molecule without counterions.")
    if any(atom.GetIsotope() for atom in mol.GetAtoms()):
        raise InputError("Natural-abundance peaks require a molecule without isotope labels.")
    # A representative mass for a synthetic element is not a natural distribution.
    table = Chem.GetPeriodicTable()
    for number in {atom.GetAtomicNum() for atom in mol.GetAtoms()}:
        if not table.GetAbundanceForIsotope(number, table.GetMostCommonIsotope(number)):
            raise InputError("No natural isotopic abundance data for an element in this molecule.")

    # RDKit's formula is already elemental. Interpreting it as peptide or
    # chemical shorthand would silently change some compositions.
    formula = CalcMolFormula(mol)
    try:
        distribution = Formula(formula, parse_groups=False, parse_oligos=False).spectrum(min_intensity=0.01)
        strongest = sorted(distribution.values(), key=lambda peak: -peak.intensity)[:12]
        peaks = [
            {"nominal": peak.massnumber, "mass": peak.mass, "intensity": min(100.0, peak.intensity)}
            for peak in sorted(strongest, key=lambda peak: peak.mass)
        ]
    except (ValueError, ArithmeticError, LookupError) as exc:
        raise InputError("Could not calculate natural isotope peaks for this composition.") from exc

    # A bare string can also name a file in Dimorphite-DL. Supply a sequence
    # of parsed, canonical structures to keep this operation in memory.
    try:
        states = protonate_smiles([Chem.MolToSmiles(mol)], ph_min=low, ph_max=high, max_variants=16)
    except Exception as exc:
        raise InputError("Could not enumerate protonation states for this structure.") from exc
    variants = []
    for state in states:
        candidate = _parse(state)
        variants.append({
            "smiles": Chem.MolToSmiles(candidate), "charge": Chem.GetFormalCharge(candidate),
            "formula": CalcMolFormula(candidate),
        })
    if not variants:
        raise InputError("No valid protonation candidates were found for this structure.")
    return {"formula": formula, "ph_min": low, "ph_max": high, "peaks": peaks, "variants": variants}


def _worker(operation: str, data: bytes) -> bytes:
    if operation == "analyze":
        result = _analyze(_parse_analysis(data))
    elif operation == "draw":
        obj = _load_json_object(data)
        smiles, smarts = obj.get("smiles"), obj.get("smarts")
        if not isinstance(smiles, str) or not 1 <= len(smiles) <= MAX_SMILES:
            raise InputError("Invalid molecule SMILES.")
        if smarts is not None and (not isinstance(smarts, str) or len(smarts) > 256):
            raise InputError("Invalid SMARTS query.")
        result = _draw(_DrawData(smiles, smarts))
    elif operation == "match":
        result = _match(_parse_analysis(data))
    elif operation == "conformers":
        result = _conformers(_parse_conformers(data))
    elif operation == "inspect":
        result = _inspect_chemistry(_load_json_object(data))
    elif operation == "preflight":
        result = _preflight(_parse_preflight(data))
    elif operation == "largest_fragment":
        result = _largest_fragment(_parse_batch(data))
    elif operation == "standardize":
        result = _standardize(_parse_standardize(data))
    elif operation == "export":
        return _export(_parse_batch(data)).encode("utf-8")
    elif operation in FORMATS:
        result = _import(data, operation)
    elif operation.endswith(":truncate") and operation.removesuffix(":truncate") in FORMATS:
        result = _import(data, operation.removesuffix(":truncate"), truncate=True)
    else:
        raise InputError("Unknown structure operation.")
    return json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _serve(stdin: Any = None, stdout: Any = None) -> int:
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            frame = read_request(in_stream)
        except EOFError:
            return 1
        if frame is None:
            return 0
        operation, data = frame
        try:
            payload = _worker(operation, data)
            status = _STATUS_OK
        except InputError as exc:
            payload = str(exc).encode("utf-8")
            status = _STATUS_INPUT_ERROR
        except (ValueError, RuntimeError, OverflowError):
            payload = b"Could not process this structure. Check your input."
            status = _STATUS_INPUT_ERROR
        write_response(out_stream, status, payload)


if __name__ == "__main__":
    raise SystemExit(_serve())
